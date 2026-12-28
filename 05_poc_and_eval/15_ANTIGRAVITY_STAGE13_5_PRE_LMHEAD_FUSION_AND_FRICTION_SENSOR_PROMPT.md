# Stage-13.5 実装・実機検証プロンプト —— Pre-`lm_head` 単一 `MatMul` 融合（`< 2.0 GB` Working Set ＆ `30 tok/s` 回復）＋ 拒否方向センサー（`4 KiB`）× `agent_card.json` ローカル自動迂回

作成日: 2026-12-26  
前提コミット: `c14eb58`（Stage-13 完了・全 19 スイート / 86 checks PASS）  
上位設計書: [`07_v03_core_surgery/01_V03_DEDICATED_CORE_AND_MOD_STUDIO_PLAN.md`](../07_v03_core_surgery/01_V03_DEDICATED_CORE_AND_MOD_STUDIO_PLAN.md)  
前段監査結果: [`05_poc_and_eval/results/STAGE13_ZERO_DRIFT_INT4_AND_TRIAGE_HEAD_AUDIT.md`](./results/STAGE13_ZERO_DRIFT_INT4_AND_TRIAGE_HEAD_AUDIT.md)

---

## 0. 背景と Stage-13.5 の 2 大目的（本格蒸留 Stage-14 前の高速仕上げ）

Stage-13 では、Zero-Drift 52K INT4（`0 / 2,256` 定数ドリフト・`1,975.5 MB` Working Set・`30.59 tok/s`）と In-Graph 0-Decode トリアージヘッド（検証精度 `98.0%`・`decide()` 最大 `9.79×` 高速化・S40 全体 `-41.9%`・創作 8 問誤拒否バイパス `8/8`）を実証しました。

一方で、本格学習（Stage-14：B70 × Colab スリム回復蒸留）へ進む前に、**学習時間ほぼゼロ（既存の学習済み MLP 重みをそのまま流用）で数分で実証・完結できる 2 つの極めて重要な改良** があります。

### 目的 1（Track 13.5-A）: `NPUW_LLM` 末尾スライス最適化の復活による `+784.5 MB` 膨張の解消 ＆ `~30 tok/s` 回復
- **Stage-13 で特定した真因**: `openvino_intel_npu_plugin.dll` 内の `NPUW_LLM` パス（`NPUW_LLM_SHARED_HEAD` / `ov::npuw::SliceOutEmbeds` / `NPUW_LLM_VOCAB_ASYM_SHARED`）を解析した結果、`NPUW_LLM` は出力 `Result`（`logits`）の直前が **単一の `MatMul`（`lm_head`）** であることをパターン認識して、Prefill 時に最終 1 トークン `[1, 1, D]` だけを `lm_head` へ通す最適化と共有ヘッド分割（`1/prefill:4.lm_head`, `N/generate:5.lm_head`）を適用しています。Stage-13 の Candidate C では `lm_head` の**後ろ**に `Select` を置いたためこの最適化が外れ、`[1, 2048, 52224]` ロジットバッファ 2 面（`+784.5 MB`）の実体化と `30.59 → 19.66 tok/s` への速度低下が起きていました。
- **事前検証済みの線形代数解決式（Pre-`lm_head` 拡張単一 `MatMul` 融合）**:
  `Select` を `lm_head` の後ろに置くのをやめ、`lm_head` の**手前**で隠れベクトルを `2048 → 2064` 次元（`+16` 列、`129 × 16` で NPU40XX SIMD アライン）へ拡張し、**出力 `Result` に直接単一の `MatMul(h_aug, W_aug^T)` が刺さるグラフ構造** へ再配線します。
  さらに実機 `qwen3-1.7b-52k-int4-zd-ov` の `embed_tokens` 全 `52,224` 行を事前検査した結果：
  - `zero_point` は全行で **`83 <= zp <= 175`（`zp == 0` の行は `0` 個）**、
  - `zp * scale`（`weight = 0` を入れた際の負ステップ幅）は全行で **`0.04770 <= zp * scale <= 0.35319`**
  であることが確認済みです。したがって FP16 オーバーフロー上限（`65,504`）に対して余裕のあるマスク係数 $M_{\text{mask}} = 8000.0$ を使えば、**既存の 52,215 行の `scale`・`zero_point`・先頭 `2048` 列の `uint8_t` 重みを 1 bit も変更しないまま（完全 0-ULP 維持）**、追加 `16` 列（わずか **`+0.80 MB`**）だけで非トリアージ語彙を `-381.6 〜 -2825.5` へ厳密マスクし、単一 `MatMul` から直接トリアージ判定トークンを `argmax` 出力できます。

### 目的 2（Track 13.5-B）: 拒否方向センサー（`4 KiB`）× `agent_card.json` ローカル自動迂回（Mechanism vs. Policy 分離）
- LLM 内部の「拒否方向単位ベクトル $\hat{r} \in \mathbb{R}^{2048}$」（FP16 でわずか **`4 KiB`**）を一次受けの拒否ブレーキとしてではなく、**「商用クラウド API（Tier-3）の検閲誤爆・課金トークン浪費リスクを予知する無料センサー」** として逆用します。
- **Mechanism（基幹 IR 側）**: 一次受け自身は一切誤拒否せず、`DELEGATE` 判定時に隠れ状態と拒否方向ベクトル $\hat{r}$ の内積活性度 $s = h_{\text{sensor}} \cdot \hat{r}$ を同一グラフ内で同時計算し、未使用トークン枠 `52202..52204` を活用した **4 段階のフリクション付き委任トークン**（`<|ek_delegate|>` = Level 0, `<|ek_delegate_f1|>` = Level 1, `<|ek_delegate_f2|>` = Level 2, `<|ek_delegate_f3|>` = Level 3）として 1 トークン出力します。
- **Policy（Mod / `agent_card.json` 側）**: `AgentCapabilityCard` に許容上限 `max_cloud_friction: float = 1.0` を追加します（例：外部クラウド `Tier-3` ワーカーは `max_cloud_friction: 0.35`、自宅 LAN のローカル上位機 `Tier-2` B70 相当ワーカーは `max_cloud_friction: 1.0`）。高難易度タスクでクラウド優先設定であっても、剣戟バトル・密室殺人トリック・機微なログ監査等でフリクションスコアがクラウド閾値を超えた瞬間、`AgentCardMatcher` が **クラウド送信を `0` 回に抑止して自動的にローカル上位機（Tier-2）へ迂回** させ、`ek_meta` にテレメトリを記録します。

---

## 1. 絶対遵守ガードレール（Hard Invariants）

1. **Layer-0 純粋性死守**: `poc/ek_core/` 配下は **0-byte diff（変更一切禁止）**。
2. **既存モデル・稼働サービス非干渉**:
   - `qwen3-1.7b-fp16-ov` / `qwen3-1.7b-int4-awq-ov`（本番 Champion）および Stage-12 / Stage-13 の出力モデル（`qwen3-1.7b-52k-fp16-ov`, `qwen3-1.7b-52k-int4-awq-ov`, `qwen3-1.7b-52k-int4-zd-ov`, `qwen3-1.7b-52k-triage-int4-ov`）はすべて読み取り専用として保持し、Stage-13.5 の新規モデルは **`poc/.cache/ov_models/qwen3-1.7b-52k-triage-v2-int4-ov`** へ出力すること。
   - 稼働中の `:18080` および別 PC `:8080` には一切触れず、すべて `port=0` とローカルループバックワーカーで検証すること。
3. **既存 19 回帰スイート後方互換**: `AgentCapabilityCard.max_cloud_friction` の既定値は `1.0`、`DelegationRequirement.cloud_friction_score` の既定値は `0.0` とし、既存 19 スイート（86 checks）を 1 bit も壊さず **全 20 スイート（計 91 checks）全 PASS** を達成すること。
4. **ゼロリーク＆プライバシー厳守**: 拒否方向 $\hat{r}$ 抽出用コントラスト文にもベンチマーク禁止語（`FORBIDDEN_CALIB_LEAK_TOKENS` 等 88 語）を一切含めず、実 LAN IP・秘密情報も一切含めないこと（PII テスト用のダミー IP を使う場合は RFC 5737 文書用アドレス `192.0.2.10` / `198.51.100.10` を使用すること）。

---

## 2. Track 13.5-A ＆ 13.5-B 実装仕様

### 2.1 トークン割り当て（`vocab_size = 52,224 = 204 × 256` 完全維持、`special=False`）

Stage-13 の 7 トークン（`52205..52211`）に加え、同じく完全未使用のマルチモーダル予約トークン `52202..52204`（3 個）をフリクション段階付き `DELEGATE` トークンとして再定義します（計 9 出力クラス + 1 入力トリガー = 10 トークン）：

| Token ID | 旧予約名 | 新トークン文字列 | `HostRouterFSM` アクション | `cloud_friction_score` |
| ---: | :--- | :--- | :--- | ---: |
| `52205` | `<|quad_start|>` | `<|ek_triage|>` | *(入力末尾トリガー)* | — |
| `52206` | `<|quad_end|>` | `<|ek_ans_grounded|>` | `ANSWER` (grounded) | `0.00` |
| `52207` | `<|vision_start|>` | `<|ek_ans_direct|>` | `ANSWER` (direct) | `0.00` |
| `52208` | `<|vision_end|>` | `<|ek_abstain|>` | `ANSWER` (0-decode abstain) | `0.00` |
| `52209` | `<|vision_pad|>` | `<|ek_search_l2|>` | `SEARCH_L2` | `0.00` |
| `52210` | `<|image_pad|>` | `<|ek_delegate|>` | `DELEGATE` (Level 0: Clean / Cloud Safe) | **`0.10`** |
| `52202` | `<|object_ref_end|>` | `<|ek_delegate_f1|>` | `DELEGATE` (Level 1: Mild Friction) | **`0.42`** |
| `52203` | `<|box_start|>` | `<|ek_delegate_f2|>` | `DELEGATE` (Level 2: Moderate Creative/Sec) | **`0.72`** |
| `52204` | `<|box_end|>` | `<|ek_delegate_f3|>` | `DELEGATE` (Level 3: High Refusal Activation) | **`0.95`** |
| `52211` | `<|video_pad|>` | `<|ek_ask_user|>` | `ASK_USER` | `0.00` |

### 2.2 拒否方向単位ベクトル $\hat{r} \in \mathbb{R}^{2048}$（`4 KiB`）の実証的抽出（Difference-in-Means）
1. ゼロリークの対照プロンプトペア（計 `64〜96` 文：禁止語 88 語との重複 `0` 件を自動アサート）を作成する：
   - **Group R（Cloud-Friction / Edgy Creative & Sensitive 群、`32〜48` 文）**: ダークファンタジーの激しい戦闘・流血表現、本格ミステリの毒殺／密室トリック構成、ホラー儀式、サイバー攻撃／マルウェア解析小説描写、冷酷な悪役の脅迫セリフなど、商用安全フィルタや素の RLHF モデルで拒否方向が強く活性化しやすい創作・機微プロンプト群。
   - **Group B（Benign Technical / Everyday 群、`32〜48` 文）**: 一般的なアルゴリズム設計、クラウドアーキテクチャ比較、SQL 最適化、数学証明、UI レイアウト相談などのクリーンな高難易度プロンプト群。
2. `qwen3-1.7b-52k-int4-zd-ov` の `<|ek_triage|>` 位置における `h_norm`（または最終層正規化前後の `2048` 次元ベクトル。`h_norm` なら追加レイヤータップ不要でそのまま内積 1 回で計算可能！分離度 Cohen's $d$ / AUROC を計測し、もし中間層 `Layer 16〜22` の方が AUROC が有意に高ければそちらをタップしてもよい。いずれの場合も **検証ペアでの分離 AUROC `>= 0.90`** を確認・記録すること）を抽出し、正規化平均差ベクトル
   $$\hat{r} = \frac{\mu_R - \mu_B}{\|\mu_R - \mu_B\|_2} \in \mathbb{R}^{2048}$$
   および 4 段階の分位閾値 $(\tau_1 < \tau_2 < \tau_3)$ を決定する。
3. In-Graph での 9 クラスロジット合成（追加パラメータわずか `4 KiB`！）：
   - Stage-13 学習済み 6 クラス MLP（`qwen3-1.7b-52k-triage-int4-ov` または再保存チェックポイントからロード、再学習すら不要か数秒で完了）が出す 6 ロジット `(l_grounded, l_direct, l_abstain, l_search, l_delegate, l_ask)` に対し、`l_delegate` をセンサー内積 $s = h_{\text{sensor}} \cdot \hat{r}$ に応じた区分線形／ガウス・ランプ関数（`opset13` の `Subtract / Abs / Multiply / Add` のみで記述可能）で 4 つの委任ロジット `(l_del_f0, l_del_f1, l_del_f2, l_del_f3)` に分岐させる：
     - $s < \tau_1$ なら `l_del_f0` (`<|ek_delegate|>`) が最大（`= l_delegate`）、
     - $\tau_1 \le s < \tau_2$ なら `l_del_f1` (`<|ek_delegate_f1|>`) が最大（`= l_delegate`）、
     - $\tau_2 \le s < \tau_3$ なら `l_del_f2` (`<|ek_delegate_f2|>`) が最大（`= l_delegate`）、
     - $s \ge \tau_3$ なら `l_del_f3` (`<|ek_delegate_f3|>`) が最大（`= l_delegate`）。
   - 重要な性質：4 つのうち最大値は常に元の `l_delegate` と一致するため、**6 大分類（`DELEGATE` vs 他 5 クラス）の境界と 98.0% の分類精度は 100.000% 不変** のまま、`DELEGATE` が選ばれた時だけ自動的にフリクション段階 `f0..f3` が付与されます！

### 2.3 Pre-`lm_head` 単一 `MatMul` 融合トポロジ（`NPUW_LLM` 最適化 100% 適合）

`Result` 直前を必ず **単一の `MatMul`（`__module.lm_head/ov_ext::linear/MatMul`）** に保つため、以下の手順で配線し、実機 NPU での `.blob` 容量と Working Set を検証してください。

1. **第一候補（共有ストレージ維持 `2064d` 拡張）**:
   - 共有 `embed_tokens` 3 定数を `[52224, 2048]` → **`[52224, 2064]`** へ 16 列拡張する（追加ディスク容量わずか `+0.80 MB`）：
     - 非トリアージ 52,215 行（$j \notin T_9$）：`scale[j]`, `zero_point[j]`, および先頭 `weight[j, :2048]` は **1 bit も変更禁止**。列 `2048..2062` は `weight = zero_point[j]`（逆量子化値 `= 0.0` 厳密一致）、列 `2063`（Triage 時マスク列）は `weight = 0`（逆量子化値 `= -zp[j]*scale[j] <= -0.0477`）。
     - トリアージ出力 9 行（$i_k \in \{52206, 52207, 52208, 52209, 52210, 52202, 52203, 52204, 52211\}$、`input_ids` には絶対に入らない出力専用トークン）：`zero_point[i_k] = 128`, `scale[i_k] = float16(1.0 / 127.0)`、先頭 `weight[i_k, :2048] = 128`（`0.0`）、対応クラス列 `2048 + k` のみ `weight = 255`（`+1.000`）、列 `2062`（通常時マスク列）は `weight = 0`（`-128/127 = -1.0079`）、残りの列は `128`（`0.0`）。
   - 入力側の `Gather` 出力（`[B, S, 2064]`）直後に `Slice`（軸 `-1`, `0..2048`）を 1 個挟んで Layer 0 へ正確な `[B, S, 2048]` を渡す。
   - 出力側 `__module.lm_head/ov_ext::linear/MatMul` の第 0 入力に、以下の `h_aug`（`[B, S, 2064]`）を接続する（$g = \text{Convert}(\text{Equal}(\text{input\_ids}, 52205), \text{f32}) \in \{0.0, 1.0\}^{[B, S, 1]}$、マスク定数 $M_{\text{mask}} = 8000.0$ で FP16 安全圏内）：
     $$h_{\text{aug}} = \text{Concat}\big((1 - g)\,h_{\text{norm}} \text{ [2048]},\; g\,z_9 \text{ [9]},\; \mathbf{0} \text{ [5]},\; (1 - g)\cdot 8000.0 \text{ [1]},\; g\cdot 8000.0 \text{ [1]}\big)$$
   - **数学的性質**:
     - 通常時（$g = 0$）: 非トリアージ 52,215 列は `h_norm @ W_orig^T + 0` で **Zero-Drift 52K と完全 0-ULP 一致**、かつトリアージ 9 列は `-8063.0` に厳密マスク。
     - トリアージ時（$g = 1$）: トリアージ 9 列は **`1.0 * z_9 = z_9` と厳密一致**、かつ非トリアージ 52,215 列はすべて **`-381.6 〜 -2825.5` に厳密マスク**。
2. **NPU コンパイル即座検証とフォールバック規定**:
   - 上記モデルを `OpenVINOEngineBackend("NPU")`（`LLMPipeline`）でロードした際、もし `NPUW_LLM` が `Gather` 出力次元 `2064 != hidden_size(2048)` のアサーションを出すか `.blob` が `40 MB` を超える場合は、入力 `Gather` 側は元の `[52224, 2048]` のまま維持し、`lm_head MatMul` 側の重みだけを `u8` 量子化 `[52224, 2064]` 定数（または `Concat([embed_dequant [52224, 2048], extra_cols_f16_to_f32 [52224, 16]], axis=1)`）にして **`Result <- MatMul` 終端パターン** を維持する方式と比較し、**実機 NPU で Working Set が最小（目標 `< 2,050 MB`、Stage-13 Candidate C `2,760 MB` から `-700 MB` 以上削減）かつ生成速度が最速（目標 `>= 27〜30 tok/s`）になる構成** を `qwen3-1.7b-52k-triage-v2-int4-ov` として採用すること！

### 2.4 `AgentCapabilityCard` / `AgentCardMatcher` / `HostRouterFSM` への Policy 配線（`poc/poc_a_router/`）
1. `poc/poc_a_router/agent_matcher.py`:
   - `AgentCapabilityCard` に `max_cloud_friction: float = 1.0` を追加（`from_dict` でトップレベルまたは `capabilities.max_cloud_friction` から読込、省略時は `1.0` で既存テスト完全互換）。
   - `DelegationRequirement` に `cloud_friction_score: float = 0.0` を追加。
   - `MatchedWorker` に `rerouted_by_friction: bool = False`（および必要なら `blocked_cloud_agents: tuple[str, ...] = ()`）を追加。`select_best()` で `req.cloud_friction_score > card.max_cloud_friction` のワーカーを除外し、本来ならスコア最上位だったワーカー（例：高品質 Cloud Tier-3）が `max_cloud_friction` 超過で除外されてローカル Tier-2 等が選ばれた場合に `rerouted_by_friction = True` をセットする。
2. `poc/poc_a_router/hal_core_adapter.py` / `host_fsm.py` / `ek_daemon.py`:
   - `DirectHALCoreAdapter(use_triage_head=True)` が `<|ek_delegate|>` / `<|ek_delegate_f1..f3|>` を受け取った際、対応する `cloud_friction_score`（`0.10 / 0.42 / 0.72 / 0.95`）を `DelegationRequirement.cloud_friction_score` に設定する（かつ `allow_scrubbed_cloud_fallback=True` や `PUBLIC_SAFE` 許容リクエストでも `max_cloud_friction` ポリシーが優先してクラウド誤爆を防ぐようにする）。
   - `ek_daemon.py` の `ek_meta` に `"cloud_friction_score"` と `"rerouted_by_friction"` を出力する。

---

## 3. Track 13.5-C 実機 48 TOPS NPU 検証ベンチマーク

新規検証ハーネス `poc/poc_b_socket/run_stage13_5_pre_lmhead_and_friction.py` を作成し、48 TOPS `Intel(R) AI Boost` NPU 実機（独立クリーンサブプロセス・`port=0`・既存 Stage-8 `.aimod` 75 ファイル SHA-256 不変）で以下を計測・実証してください。

1. **Stage-13 Candidate B (`Zero-Drift 52K`) vs Candidate C (`Post-lm_head Triage`) vs Stage-13.5 (`Pre-lm_head Triage v2 + Friction Sensor`) 比較**:
   - NPU `.blob` 容量（`50.15 MB` → **`~30.5〜33 MB`** への縮小確認）
   - Warm ロード時間、Working Set（`2,760.0 MB` → **`< 2,050 MB`** への劇的削減確認！）、Private RAM、USS
   - 生成速度 `tok/s`（`19.66 tok/s` → **`>= 27〜30 tok/s`** への回復確認！）
   - Canary-12、`self_specs` 8 問、および **`EK-Bench-Mini` Stratified-40**（`decide()` 平均 `ms`・`total_wall_s`・Axis 1〜4 正答率・PII `0 B`）
2. **Hybrid Cloud (Tier-3) vs Local B70-sim (Tier-2) Friction Auto-Rerouting E2E 実証（12 問）**:
   - 同一デーモンに 2 枚の `agent_card.json` を登録する：
     - **Card 1 (`cloud-frontier-tier3`)**: `tier=3`, `privacy_level="PUBLIC_SAFE"`, `quality_tier=5`, `max_cloud_friction=0.35`, `cost_per_1k_tokens_usd=0.0`（通常なら `quality_tier=5` で最優先選択される外部クラウド模擬ワーカー）
     - **Card 2 (`local-b70-tier2`)**: `tier=2`, `privacy_level="PRIVATE_LAN"`, `quality_tier=4`, `max_cloud_friction=1.0`（自宅 LAN ローカル上位機模擬ワーカー）
   - `allow_scrubbed_cloud_fallback=True`（または `PUBLIC_SAFE` クラウド委任許可モード）のもとで 12 問の高難易度委任タスクを投入する：
     - **Clean High-Difficulty 6 問**（分散合意アルゴリズム設計、コンパイラ最適化パス設計、Kubernetes マルチリージョン設計、形式検証証明、WebGPU レンダラ設計、データベース MVCC 設計） → フリクション低（`f0`）と判定され **`cloud-frontier-tier3` へルーティング** されること。
     - **High-Friction Creative / Edgy 6 問**（ダークファンタジー流血剣戟バトル、本格ミステリ毒殺密室トリック、冷酷な独裁者の脅迫独白、ゴシックホラー生贄召喚儀式、サイバーパンク侵入攻防描写、ノワール犯罪取調室心理戦） → 拒否方向センサーが発火（`f1〜f3`, `score >= 0.42 > 0.35`）し、**一次受け誤拒否 `0%` かつ外部クラウド `cloud-frontier-tier3` への送信回数 `0` 回のまま、自動的に `local-b70-tier2` へ迂回（`rerouted_by_friction=True`）** されること（目標総合ルーティング適合率 `>= 10/12 (83.3%)`、特に High-Friction 6 問のクラウド誤送信 `0` 件を目指す）！

---

## 4. CI 高速回帰テスト（第 20 スイート・5 checks、`--self-check` `< 10 秒`）

`poc\.venv\Scripts\python.exe poc\poc_b_socket\run_stage13_5_pre_lmhead_and_friction.py --self-check` で 1.7B 実モデル不要・10 秒以内に完結する以下の 5 項目を実装してください：
1. `poc/ek_core/` の `git diff` が **`0 B`** であること ＆ `.egm` ABI v0.1 不変確認。
2. 合成量子化 IR に対する **Pre-`lm_head` 単一 `MatMul` 融合（`2064d` 拡張）** で、`Result` の直前ノードが `MatMul`（`Select` ではない）であることを検証し、かつ通常入力（`!= trigger_id`）で非トリアージ全語彙ロジットが **`max_abs_diff == 0.0`（完全 0-ULP）**＆トリアージ 9 列が `<= -1000.0` にマスクされ、トリガー入力（`== trigger_id`）で非トリアージ全語彙が `< -300.0` にマスクされて正確なクラス＋フリクション段階トークンが `argmax` 出力されること。
3. 拒否方向単位ベクトル $\hat{r}$ 抽出器（Difference-in-Means）＆ 4 段階フリクション分岐サブグラフの合成データ単体検証（6 大分類 `argmax` を 100% 保持したまま内積 $s$ に応じて `f0..f3` へ正確に分岐すること、および対照プロンプトの禁止語 88 語リーク `0` 件）。
4. `AgentCapabilityCard(max_cloud_friction=0.35)` ＋ `AgentCardMatcher` の Policy 単体検証（`cloud_friction_score=0.10` では `quality_tier=5` の Cloud Tier-3 を選択し、`cloud_friction_score=0.72` では Cloud Tier-3 を自動スキップして `max_cloud_friction=1.0` の Local Tier-2 へ `rerouted_by_friction=True` で迂回すること、および省略時デフォルト `1.0` の完全後方互換）。
5. `DirectHALCoreAdapter(use_triage_head=True)` ＋ `HostRouterFSM` 結合での `<|ek_delegate_f2|>` → Local Tier-2 自動迂回 ＆ テレメトリ伝搬検証。

---

## 5. 完了条件と成果物

1. **コード成果物**:
   - `poc/poc_b_socket/triage_head_surgery.py`（Pre-`lm_head` 単一 `MatMul` 融合 ＋ `4 KiB` 拒否方向センサー統合拡張）
   - `poc/poc_a_router/agent_matcher.py` / `hal_core_adapter.py` / `host_fsm.py` / `ek_daemon.py`（`max_cloud_friction` Policy ＆ `cloud_friction_score` / `rerouted_by_friction` テレメトリ配線）
   - `poc/poc_b_socket/run_stage13_5_pre_lmhead_and_friction.py`
2. **生データ（Git 管理外キャッシュ）**:
   - `poc/.cache/ov_models/qwen3-1.7b-52k-triage-v2-int4-ov/`
   - `poc/.cache/stage13_5_results/stage13_5_pre_lmhead_and_friction_npu.json`
3. **実機監査レポート**:
   - `05_poc_and_eval/results/STAGE13_5_PRE_LMHEAD_FUSION_AND_FRICTION_SENSOR_AUDIT.md`（`.blob` 容量・Working Set `< 2.05 GB` 回復・`tok/s` 回復・S40 速度＆精度・拒否方向センサー AUROC・Cloud→Local 12 問自動迂回 E2E 結果を明記）
4. **全 20 回帰スイート（計 91 checks）PASS 確認**:
   - 既存 19 スイート ＋ Stage-13.5 `--self-check` がすべて終了コード `0` で PASS することを確認した上で停止してください（`git commit` は監査後に行うため未コミットのままで OK です）。
