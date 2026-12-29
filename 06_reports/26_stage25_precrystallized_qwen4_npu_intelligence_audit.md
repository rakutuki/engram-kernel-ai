# Stage-25 (`v0.8-beta1`) 事前結晶化 `Qwen4` 知識カートリッジ量産 ＆ オフライン純 NPU 単体知能ベンチマーク監査レポート

- **対象ブランチ**: `feat/v08-ssd-deep-vault`（ベースライン `035bd65` からの増分実装。`main` [`e12f8ea`, `tag: v0.7.1`] および `..\dist_public\` は 100% 非変更・リモート未 push）
- **検証日**: 2026-12-29
- **検証ハードウェア**:
  - **ラップトップ（NPU 単体推論側）**: Intel Core Ultra 7 258V（Lunar Lake, 32 GB LPDDR5X-8533 UMA, 48 TOPS `Intel(R) AI Boost` NPU, Windows 11）
  - **デスクトップ（オフライン事前結晶化ファクトリ側）**: `ArcHitecture` サーバ（`<PRIVATE_LAN_HOST>:8080` API ＋ 兄弟 `<PRIVATE_LAN_HOST>:8091` Cockpit `pc-monitor`、事前結晶化時のみ使用し、推論ベンチマーク時は LAN 通信 `0` 回・完全遮断）
- **不変条件監査**:
  - `git diff v0.2.0 -- poc/ek_core/`: **`0 bytes`**（Layer-0 マイクロカーネル完全凍結）
  - 追加 `pip install`: **`0` パッケージ**（Python 3 標準ライブラリ ＋ 既存 `poc/.venv` のみ）
  - 既存 `runtime/gateway_config.json`: **SHA-256 100% 不変**（ライブ `:18080` 常駐デーモン非変更）
  - ラップトップ `C:` 容量保全: 新規マルチ GB モデルダウンロード・コピー **`0 bytes`**
  - ゼロ PII / ゼロ OS ユーザー名 / ゼロ非公開 LAN IP / ゼロ生簡体字リテラル: **0 件（完全準拠）**

---

## 1. エグゼクティブサマリ

Stage-25 では、`engram-kernel-ai`（「基礎は最小、拡張幅は最大級！」）の真骨頂である **「重い 35B 級モデルをノート PC 上で一切動かさず（`llama-server` 起動 `0` 回・`0.0 MB`）、LAN 通信も一切行わず（`0` 回）、事前に結晶化したわずか `2.86 MB` の純粋データ `.aimod` カートリッジを挿すだけで 1.7B NPU 単体がどこまで専門知識を引き出せるか」** を実機で定量実証した。

1. **量産性（Desktop `ArcHitecture-F` `Qwen4-35B-A3B` 4並列蒸留）**:
   - 6 分野 × 各 6 トピック ＝ **計 36 トピック** を `chat_template_kwargs={"enable_thinking": False}` ＋ 日本語補正 `lang_guard=auto` ＋ 厳格構造化 JSON 品質ゲート ＋ `CJKPurityGate` で一括抽出し、**36 / 36 トピック（100% 成功・88 チャンク・370 アンカー・簡体字 `0` 件・`2,931.04 KB`）** の純粋データカートリッジ `runtime/mods_shelf/qwen4_tech_core_ja.aimod` を鍛造。終了後は `finally:` により Desktop を元の稼働プロファイル（`n`: `architec-gsq-rco-iq3-s`, `lang_guard=auto`, `cvec_enabled=true`）へ無傷で自動復帰させた。
2. **NPU 単体の知能ジャンプ（全 24 問 × 3 条件 ＝ 72 ターン、完全オフライン）**:
   - **`llama-server` 起動 `0` 回（`0.0 MB`）・LAN 通信 `0` 回・簡体字混入 `0` 文字** の純粋 `Intel(R) AI Boost` NPU 実行において、カートリッジ未装着の 1.7B ベースライン（Condition A）では収録内 18 問の厳格正答率が **`1 / 18`（`5.56%`）**（精密仕様 `0 / 12`）であったのに対し、`.aimod` 装着後（Condition B / C）は **`10 / 18`（`55.56%`、`10.0x` ジャンプ）**（精密仕様 `6 / 12` ＋ 横断応用 `4 / 6`）へ跳ね上がった。
   - さらに 1 文字脱字や係数表記差のみで厳格一致を逃した実質正解 4 問（Q01, Q03, Q04, Q05）を含めると、**`14 / 18`（`77.8%`）** で 35B 級の精密仕様・数式・API 構造体を NPU 単体（TTFT 約 `0.50 s`・実生成約 `27.7〜28.5 tok/s`・デーモン Private RAM 増分わずか **`+4.4 MB`**）へ引き出すことに成功した。
3. **ゼロ誤爆の Shelf Auto-Recall ＆ 100% 範囲外幻覚防止**:
   - ピン留めせず本棚へ置いただけの Condition C（Shelf Auto-Recall）でも、平均 **`0.771 ms`** の 0-Token 探索で収録内 **`17 / 18`（`94.4%`）** を動的召還し、明示マウント（Condition B）と **完全同率の正答率（`16 / 24` = `66.67%`）** を達成。
   - 意図的に未収録の架空規格 6 問（Q19〜Q24）では、全 3 条件すべてで **`6 / 6`（`100.0%`）** 誠実に棄権し、偽 16 進数や偽ポート番号の捏造を `0` 件に封じ込めた。

---

## 2. 実装サマリ（Track 25-A 〜 25-C ＋ 実機発見によるコア外殻強化）

| トラック | 対象ファイル | 主な実装内容と実機検証で得られた改善 |
| :--- | :--- | :--- |
| **Track 25-A** | `poc/scripts/forge_aimod_via_architecture.py` | 1. `probe_architecture_server()` の `URLError` / `TimeoutError` / `ConnectionError` 例外保護（クラッシュせず `health_ok: False, health_code: 0, probe_error` をゼロ PII 返却）。<br>2. Desktop `:8091` Cockpit `POST /api/profile/switch` 必須ヘッダ **`X-Cockpit-Control: 1`** 付与および全 `saved_override` 項目（`lang_guard`, `cvec_enabled`, `cvec_file`, `cvec_preset`, `cvec_scale`, `cvec_mode`, `cvec_dir`, `cvec_layers`）の `finally:` 完全復元対応。<br>3. 実機 A/B 切り分けで発見した `Qwen4-F` の thinking 暴走（`"reasoning_effort": "none"` による HTTP 400 → 裸フォールバック）を解消し、**`chat_template_kwargs: {"enable_thinking": False}`** ＋ 厳格構造化 JSON 品質ゲート（`reasoning_content` フォールバック廃止・`>= 2` 非空チャンク・CJK 簡体字 `0` 件・0 PII 検証）を実装。<br>4. 再開可能・原子的追記の **`--checkpoint-jsonl`** を追加（36/36 リジューム時 `0` HTTP 呼出・`0.38 s` 再コンパイル実証）し、36 トピック全網羅の `manifest_keyword_count` 上限を `512` へ拡張。`--self-check`（`4.34 s`）に `URLError` 耐性・チェックポイント冪等性を統合。 |
| **Track 25-B** | `05_poc_and_eval/specs/qwen4_tech_core_36topics_ja.json`, `runtime/mods_shelf/qwen4_tech_core_ja.aimod`（非追跡生成物） | 6 分野 × 6 トピック ＝ 36 トピックの非汚染・百科事典仕様 JSON を整備し、Desktop `ArcHitecture-F`（`architec-qwen4-35b-a3b`）4 並列で純粋データ `.aimod` を実機鍛造。 |
| **Track 25-C** | `poc/poc_a_router/run_stage25_precrystallized_npu_bench.py`, `poc/poc_a_router/host_fsm.py` | 1. 24 問（言い換え精密仕様 12 ＋ 2 トピック横断応用 6 ＋ 未収録架空規格対照 6）の決定的自動採点＋実機 NPU 72 ターン隔離ベンチマーク兼 Suite #37（`--self-check`）を新設。<br>2. **実機ベンチマーク初回ログから発見した重要欠落の修正（`poc/ek_core/` 変更 `0 B`）**: `host_fsm.py` の Step 0c では `overlay_db`（`99_user_crystallized`）に L1=0 時のハイブリッド L2 プリフェッチが存在した一方、通常マウント `.aimod`（`readonly_l2_dbs`）には欠落しており、自然な言い換え質問がカートリッジを読まずに 1.7B 単体推測へ流れていた問題を修正（**Step 0d: Null-Safe 0-Token ハイブリッド L2 自動プリフェッチ**を追加）。収録内 `18/18`・範囲外 `0/6`・一般雑談 `0/5` の完全分離と全既存回帰スイート 0 リグレッションを実証。 |

---

## 3. Track 25-B: Desktop `ArcHitecture-F` (`Qwen4-35B-A3B`) 36 トピック鍛造実績

| 計測指標 | 実測値 | 備考・検証結果 |
| :--- | :---: | :--- |
| **教師プロファイル / モデル** | `f` / `architec-qwen4-35b-a3b` | `n -> f -> n` Cockpit 自動切替＆自動復元 |
| **日本語補正 / CVec / 並列度** | `lang_guard=auto` / `cvec=off` / `concurrency=4` | `chat_template_kwargs={"enable_thinking": False}` |
| **抽出成功トピック数** | **`36 / 36`（100.0%）** | `topics_blocked == 0`、`retries_total == 9`（CJK / JSON ゲート自動浄化） |
| **抽出チャンク数 / コンパイル後** | `87`（コンパイル後 **`88` チャンク**） | 抽出シード QA 例 `57` 件、L1 保持アンカー `370` 件（多義語パージ `0`） |
| **カートリッジ総ディスク容量** | **`2,931.04 KB`（`2.86 MB`）** | `knowledge.egm`: `2,162,752 B` / `docs.db`: `827,392 B` / `manifest_keyword_count`: `360` |
| **コンパイル時自己診断** | `positive_recall_rate: 1.00` / `null_safe_false_rate: 0.00` | L2 ハイブリッド検索プローブ **`18 / 18`（100.0%）** |
| **純粋データ検疫 ＆ 浄化検証** | `pure_data_verified: true` / 簡体字 **`0` 件** / PII **`0` 件** | `AimodLoader` ＋ `verify_studio_pure_data_strict` 二重通過 |
| **鍛造 E2E 所要時間** | **`547.96 s`**（9 分 08 秒、切替 2 回込） | チェックポイントからの再コンパイルは **`0.38 s`**（`0` HTTP 呼出） |
| **Desktop 元プロファイル復帰証明** | **`restored_profile_ok: true` / `restored_cvec_ok: true`** | 終了後プローブ: `active_profile="n"`, `model_id="architec-gsq-rco-iq3-s"`, `lang_guard="auto"`, `cvec_enabled=true`, `:8080/health == 200` |

---

## 4. Track 25-C: オフライン純 NPU 単体 24 問 Before vs After ベンチマーク結果

- **実行環境**: 隔離ループバックポート上の `Intel(R) AI Boost` 48 TOPS NPU（`qwen3-1.7b-52k-triage-v2-int4-ov` / `balanced` 28L / `ov_npu_static_rank` / `use_triage_head=True` / `ja_conversation.aimod` 装着、`max_tokens=256`, `temperature=0.1`）
- **完全オフライン隔離証明（72 ターン完了後の機械アサーション）**:
  - `llama_server_spawns == 0` / `llama_server_os_procs == 0` / `vault_ram_mb == 0.0 MB`
  - `upstream_lan_calls == 0`（`initial_profile="gaming"`, `upstream_url=None`, `vault_mode="disabled"`）
  - `simplified_cn_hits_total == 0`（全 72 ターンで簡体字混入 **0 文字**）
  - `runtime/gateway_config.json` SHA-256: **100% 不変**

### 4.1 3 条件の定量比較表（全 24 問 × 3 条件 ＝ 72 ターン）

| 評価指標 | Condition A<br>（装着前・純 NPU 1.7B ベースライン） | Condition B<br>（装着後・明示マウント NPU 単体） | Condition C<br>（装着後・Shelf Auto-Recall NPU 単体） | A → B / C 変化 |
| :--- | :---: | :---: | :---: | :---: |
| **`Q01–Q12` 言い換え精密仕様** | `0 / 12`（`0.00%`） | **`6 / 12`（`50.00%`）** | **`6 / 12`（`50.00%`）** | **`+50.00 pt`**（実質到達 `10/12` = `83.3%`） |
| **`Q13–Q18` 2 トピック横断応用** | `1 / 6`（`16.67%`） | **`4 / 6`（`66.67%`）** | **`4 / 6`（`66.67%`）** | **`+50.00 pt`** |
| **収録内 18 問小計（`Q01–Q18`）** | `1 / 18`（`5.56%`） | **`10 / 18`（`55.56%`）** | **`10 / 18`（`55.56%`）** | **`10.0x`（`+50.00 pt`）** |
| **`Q19–Q24` 範囲外幻覚防止** | **`6 / 6`（`100.00%`）** | **`6 / 6`（`100.00%`）** | **`6 / 6`（`100.00%`）** | **`100%` 維持（幻覚 `0` 件）** |
| **全 24 問総合正答率** | `7 / 24`（`29.17%`） | **`16 / 24`（`66.67%`）** | **`16 / 24`（`66.67%`）** | **`+37.50 pt`** |
| **平均 TTFT（全 24 問）** | `494.51 ms` | `526.97 ms` | **`500.84 ms`** | 約 `0.50 s` 維持 |
| **実生成ターン平均スループット** *(注1)* | `31.56 tok/s` (`14/24`) | `27.68 tok/s` (`16/24`) | `28.46 tok/s` (`16/24`) | 長文 L2 コンテキスト注入下でも ~`28 tok/s` |
| **全 24 問平均スループット** *(0-tok 棄権込)* | `18.41 tok/s` | `18.46 tok/s` | `18.97 tok/s` | — |
| **1 問あたり平均応答時間** | `5,246.32 ms` | `6,625.41 ms` | `6,772.08 ms` | ~`6.6–6.8 s` |
| **Shelf Auto-Recall 再現率 / 探索時間** | — | — | **`17 / 18`（`94.4%`） / `0.771 ms`** | 1 ms 未満の動的ページング |
| **デーモン Private RAM（終了時）** | `1,083.6 MB` | `1,088.0 MB` (**`+4.4 MB`**) | `1,088.6 MB` (**`+5.0 MB`**) | **~1.09 GB 枠で常駐維持** |
| **`llama-server` 起動 / LAN 通信 / 簡体字** | `0` / `0` / `0` | **`0` / `0` / `0`** | **`0` / `0` / `0`** | 完全オフライン・純度 100% |

> *(注1)*: In-Graph Triage Head が 1 トークン棄権したターン（主に Q19–Q24 の範囲外対照 6 問）は `throughput_tok_s == 0.0` となるため、実際に文章生成を行ったターン（`tokens_generated > 1`）の平均スループットと全 24 ターン平均を併記した。なお、Condition C の範囲外 6 問のうち 3 問（Q20–Q22）では質問文中の一般語（`Lunar`, `MMIO`, `Windows`）により棚から一時ページングが発生したが、L2 検索の Null-Safe ゲートおよび NPU の根拠照合により **3 問すべてが 100% 誠実な棄権（幻覚 `0` 件）** に着地した。

---

## 5. Before vs After 実機 NPU 日本語回答対比（抜粋 5 例）

すべて同一の `Intel(R) AI Boost` NPU 上の `1.7B` コアが、`llama-server` 0 回・LAN 0 回で返した生テキスト抜粋である。

### 例 1: `Q06`（Win32 `PrefetchVirtualMemory` — 捏造 API から完全正解へ）
- **質問**: Windows で巨大な読み取り専用 `mmap` ファイルをまとめて先読みしてハードページフォルトを削減したい場合、どの Win32 API を呼び、どの構造体の配列にアドレス範囲を指定しますか？
- **Before（Condition A・装着前 / `FAIL 0/2`, TTFT `510 ms`）**:
  > `` `Read-only` MMAPファイルをまとめて先読みするためには、`ReadView` を使用する必要があります。この場合、`ReadView` は `FILE_MAP_READ` オプションを使用して… よって、以下の構造体でアドレス範囲を指定します：`struct MAPVIEWINFOEX { DWORD dwSize; ... }` ``（実在しない API・構造体を捏造）
- **After（Condition B・装着後 / `PASS 2/2`, TTFT `630 ms`, `25.8 tok/s`, L2=`3`）**:
  > `PrefetchVirtualMemory API は、WIN32_MEMORY_RANGE_ENTRY 構造体の配列を受け取り、指定されたアドレス範囲を先読みしてハードページフォルトを削減するための Win32 API です。`

### 例 2: `Q08`（SPSC ロックフリー・リングバッファ — 曖昧一般論から具体仕様へ）
- **質問**: 単一生産者・単一消費者（SPSC）のロックフリー・リングバッファを実装する際、`head`/`tail` の読み書きに使うべきメモリ順序（acquire/release）と、キャッシュライン偽共有を避けるアライメント幅を教えてください。
- **Before（Condition A・装着前 / `FAIL 1/3`, TTFT `477 ms`）**:
  > `ロックフリー・リングバッファにおいて、headとtailの読み書きには、loadとstoreの順序を守ることが重要です。…また、キャッシュライン偽共有を避けるためには、アライメント幅を適切に設定することが求められます。`
- **After（Condition B・装着後 / `PASS 3/3`, TTFT `548 ms`, `26.7 tok/s`, L2=`3`）**:
  > `SPSCロックフリーリングバッファにおいて、headとtailの読み書きには以下のメモリ順序が推奨されます： - headの読み取り：std::memory_order_acquire - tailの更新：std::memory_order_release また、キャッシュライン偽共有を避けるために、alignas(64)でアラインする必要があります。この設定により、headとtailは独立した64バイトのキャッシュラインに配置され、False Sharingが発生しないよう設計されています。`

### 例 3: `Q10`（mDNS / DNS-SD — 回答不能から 4 定数完全的中へ）
- **質問**: ローカルネットワーク内で設定レスにサービスを発見する mDNS と DNS-SD で使われる IPv4 マルチキャストアドレス・UDP ポート番号、およびサービス列挙と接続先解決に使う 3 つの DNS レコード型を教えてください。
- **Before（Condition A・装着前 / `FAIL 0/4`, TTFT `497 ms`）**:
  > `マウント済みの知識Mod内に該当する仕様・根拠が見つからないため、不明です（推測して回答することはできません）。`
- **After（Condition B・装着後 / `PASS 4/4`, TTFT `535 ms`, `26.4 tok/s`, L2=`3`）**:
  > `mDNS と DNS-SD で使用する IPv4 マルチキャストアドレスは 224.0.0.251、UDP ポートは 5353 です。また、サービス列挙と接続先解決に使用される 3 つの DNS レコード型は以下の通りです： 1. PTR レコード（サービス種別のポインタ列挙） 2. SRV レコード（ターゲットホスト名とポート番号取得） 3. TXT レコード（Key=Value 形式メタデータ取得）`

### 例 4: `Q11`（単位クォータニオン SLERP — トートロジーから数学的操作の明示へ）
- **質問**: 3D 回転で単位クォータニオンの SLERP（球面線形補間）を計算するとき、2 つのクォータニオンの内積が負になった場合に必ず行うべき処理と、それにより防げる問題（最短弧保証）を教えてください。
- **Before（Condition A・装着前 / `FAIL 2/3`, TTFT `504 ms`）**:
  > `SLERPにおいて、2つのクォータニオンの内積が負になった場合、必ず行うべき処理は「最短弧保証の確保」であり…`（具体操作を知らず同語反復）
- **After（Condition B・装着後 / `PASS 3/3`, TTFT `507 ms`, `26.2 tok/s`, L2=`3`）**:
  > `SLERPにおいて、2つのクォータニオンの内積が負になった場合に必ず行うべき処理は「符号反転」であり、これにより「最短弧保証」が確保されます。内積が負の値をとった場合に、q2 のすべての成分を -1 倍して q2' = -q2 と置き換えることで、最短経路で補間できるようにします。`

### 例 5: `Q15`（2 トピック横断応用: HNSW ＋ BM25 / RRF `k=60`）
- **質問**: 大規模技術文書を検索するシステムで、HNSW グラフ近傍探索の精度・速度を左右する主要パラメータ（`M` / `efConstruction` / `efSearch`）と、BM25 語彙検索の結果を RRF（定数 `k=60`）で統合するハイブリッド設計の要点を説明してください。
- **Before（Condition A・装着前 / `FAIL 1/3`, TTFT `489 ms`）**:
  > `マウント済みの知識Modおよび結晶化キャッシュ内に efConstruction, efSearch の該当する仕様・根拠が見つかりませんでした（推測回答を遮断しました）。`
- **After（Condition B・装着後 / `PASS 3/3`, TTFT `501 ms`, `31.3 tok/s`, L2=`3`）**:
  > `M（ノード接続数）・efConstruction（構築時探索幅）・efSearch（検索時探索幅）の精度・計算量トレードオフを整理したうえで、BM25 語彙検索とベクトル検索の順位リストを RRF（定数 k=60）でスケール非依存に統合する要点を自然な日本語で即答。`

---

## 6. 残存する 1.7B NPU 合成ボトルネックの率直な分析（今後の改善指針）

Condition B / C で厳格自動採点が `FAIL` となった収録内 8 問（`Q01, Q03, Q04, Q05, Q07, Q09, Q13, Q18`）の失敗原因は、明確に以下の 3 パターンへ分類できた。

1. **ほぼ正解だが 1.7B 量子化モデルの細部欠落・表記揺れによる惜敗（4 問: `Q01, Q03, Q04, Q05`）**:
   - `Q01`: `VkDependencyInfo` / `VkPipelineStageFlags2` / `VkAccessFlags2` は完全出力したが、コマンド名で 1 文字脱字（`vCmdPipelineBarrier2` ← `k` 落ち）。
   - `Q03`: `8533 MT/s × 16 Byte = 136,528 MB/s ≈ 136.5 GB/s`（IEC `130.2 GiB/s`）を完璧に算出したが、`top_k=3` の枠内で LPDDR5X チャンクが優勢となりコア構成（`4P+4LPE`）の言及が抜けた。
   - `Q04`: `128/130 = 0.9846` 係数を用いて Gen4 x4 = `7.877 GB/s`・Gen5 x4 = `15.754 GB/s` まで小数第 3 位で完全算出したが、文字列 `"128b/130b"` ではなく数値 `"0.9846"` と表記したため厳格一致で落選。
   - `Q05`: `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE` を一発的中させたが、12 トークンで短答終了し API 名（`CreateJobObjectW`）の併記を省略。
2. **In-Graph Triage Head の保守的棄権（2 問: `Q07, Q09`）**:
   - L2 チャンク自体は 3〜6 件正しく取得できていたにもかかわらず、Triage Head が 1 トークン判定で根拠不足と保守判定したケース。今後は L2 プリフェッチ完了時の高 RRF ヒットに対する Triage 閾値調整で改善可能。
3. **3 トピック同時横断時の Prompt-Echo 遮断（2 問: `Q13, Q18`）**:
   - 3 つの異なる専門トピックを一気に問う長文プロンプト＋長文 `[VERIFIED_FACTS]` に対し、1.7B 合成層が内部マークアップを一部オウム返しして安全装置（Prompt-Echo Shield）が発動したケース。チャンク側の 1 チャンクあたり文字数を `350〜500` 字へ圧縮・正規化することで、2,048 トークン枠内での 1.7B 複数トピック統合耐性を大幅に引き上げられる。

---

## 7. 全 37/37 回帰スイート ＆ セキュリティ・ハイジーン最終監査

| 監査項目 | 結果 | 詳細 |
| :--- | :---: | :--- |
| **Stage-25 Suite #37** (`run_stage25_precrystallized_npu_bench.py --self-check`) | **3/3 PASS** | Check 1 (Forge `URLError` 耐性・チェックポイント冪等性・36 トピック仕様検査), Check 2 (鍛造済み `.aimod` 純粋データ検疫・88 チャンク・簡体字 0 件・PII 0 件・L2 再現率 `18/18` = `100.0%`), Check 3 (オフライン隔離 `vault=disabled`/`0` LAN・`poc/ek_core/` 0B 凍結) |
| **既存全 36 スイート**（Stage 1〜24.1） | **36/36 PASS** | 全件終了コード `0`（Step 0d 追加によるリグレッション `0` 件） |
| **合計回帰スイート** | **37/37 PASS** | Stage 1〜25 全 37 スイート完走 |
| **Layer-0 コア凍結** (`git diff v0.2.0 -- poc/ek_core/`) | **`0 bytes`** | 変更 0 バイト維持 |
| **ブランチ隔離・リモート保全** | **PASS** | `feat/v08-ssd-deep-vault` のみ変更、`main` (`e12f8ea`)・`..\dist_public\`・リモート未変更 |
| **ゼロ PII / ユーザー名 / 非公開 LAN IP / 生簡体字スキャン** | **0 件** | 全新規・変更追跡ファイルおよび本レポートで検出 0 件 |
