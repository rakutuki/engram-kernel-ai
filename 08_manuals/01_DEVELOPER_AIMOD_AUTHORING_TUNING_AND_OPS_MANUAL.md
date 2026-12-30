# 開発者向け `.aimod` 実践作成・調整・運用マニュアル（v0.8.0 対応）

本マニュアルは、`engram-kernel-ai`（v0.8.0）において知識・人格（口調）・専門ドメインスキル・外部委任ルールを純粋データカートリッジ（`.aimod`）として作成・微調整・バッチ鍛造・本番運用し、さらにオンデマンド SSD Deep Vault（`Qwen4` `mmap` ＋ 自動結晶化）・ネイティブデスクトップ GUI（`OPEN-ENGRAM-GUI.bat`）・空間画面認識（OCR）・透過オーバーレイ HUD・ローカル音声同時通訳・文単位ストリーミング発話＆ 50 Hz 連続 3D リップシンクバス・単一 NPU `P0/P1/P2` 1 トークン境界プリエンプションと連携させるための実践ガイドです。

> **設計原則（Pure-Data Cartridge & One Cartridge, Any Engine Tier）**
> `.aimod` カートリッジには実行コード（`.py`, `.dll`, `.exe`, `.bat`, `.pkl` 等）を一切含めず、純粋データ（`.safetensors`, `.egm`, `.db`, `.json`, `.vec`）のみを格納します。1 つの `.aimod` を作成すれば、**28 層万能標準コア（`balanced`）**・**24 層超軽量ゲーム共存コア（`ultra-slim`）**・**iGPU / dGPU（`Arc 140V` 等）** の全環境で再変換なしにそのまま動作します。

---

## 1. どの `.aimod` を作るべきか？（4 パターン設計判断ツリー）

目的に応じて以下の 4 パターンから最小構成を選択してください。不要な LoRA を学習させず知識 Mod だけで済むケースを切り分けるのが最短ルートです。

| パターン | 主用途 | 含まれるコンポーネント | ビルド手段・所要時間 | `slot_role` |
| :--- | :--- | :--- | :--- | :--- |
| **A. 知識専用 Mod** | 社内仕様書、SDK API、世界観設定、パッチ差分の即時記憶化 | `memory/knowledge.egm` (L1) + `memory/docs.db` (L2) + `trigger.vec` | `ek_cli.py compile` または Cockpit GUI（**学習ゼロ・CPU `< 1 秒`**） | `"none"` |
| **B. 人格・口調 Mod** | キャラクター口調、戦術オペレーター、親しみやすい相棒文体 | `adapters/<core_family>/{peft_lora,sidecar_lora,persona_cvec}.safetensors` + `voice_contract.json` | `ek_cli.py studio build`（Desktop B70 で **約 50 秒**）または Colab `.ipynb` | `"base_lang"` (Slot-A) |
| **C. 専門構造スキル Mod** | 根本原因＋トレードオフ＋検証チェックリスト等の出力構造定型化 | 上記デュアルコア Top-4 `r=16` LoRA + `4 KiB` CVec + `voice_contract.json` | `ek_cli.py studio build`（Slot-A 人格と同時に 2-Slot 重ね掛け可能） | `"domain"` (Slot-B) |
| **D. 知識＋人格ハイブリッド** | 固有メカ/製品仕様（L1/L2）と専用オペレーター人格（LoRA+CVec）の一体配布 | L1 `.egm` + L2 `.db` + デュアルコア LoRA + CVec（＋任意で `agent_cards/`） | `ek_cli.py studio build`（レシピの `knowledge_docs` に文書を指定） | `"base_lang"` または `"domain"` |

---

## 2. パターン A：知識専用 `.aimod` を 5 分で作る（学習ゼロ）

Markdown（`.md`）、テキスト、ソースコード群から 64B アラインの L1 Pluggable Engram（`knowledge.egm`）と単一 SQLite ハイブリッド検索 DB（`docs.db`: contentless FTS5 + 256d INT8 量子化ベクトル、`PRAGMA journal_mode=DELETE` 読み取り専用安全化済み）を一発生成します。

### 2.1 CLI からコンパイルする

リポジトリルート（`<REPO_ROOT>`）で以下を実行します。

```powershell
# 基本（複数フォルダ・ファイルをまとめて blend モードでコンパイル）
poc\.venv\Scripts\python.exe poc\ek_cli.py compile ^
  00_vision 01_memory_engram ^
  --out runtime\mods_shelf\my_project_specs.aimod ^
  --mod-id user.docs.my_project_specs ^
  --name "My Project Architecture Specs" ^
  --override blend
```

### 2.2 `blend` と `replace`（ホットフィックス上書き）の使い分け

- **`--override blend`（既定・推奨）**: 複数 Mod の知識を RRF（Reciprocal Rank Fusion）および Engram 重み付き平均で協調合流させます。独立した複数分野のドキュメントを本棚（`ModShelf`）に並べる場合は常に `blend` を選びます。
- **`--override replace`（仕様改訂パッチ・反事実ワールド設定用）**: Load Order（マウント順）で**後ろ（上位）**に置かれた `replace` Mod が、同一エンティティ・同一スパンに関する下位 Mod の古い値をマスクし、`priority_boost: 1.15` で優先採用させます。旧バージョンの API 仕様を新パッチ Mod で無停止上書きしたい場合に使用します。

### 2.3 常駐デーモン稼働中に GUI / HTTP / MCP から即座に Forge する

`START-ENGRAM-GATEWAY.bat`（`:18080`）稼働中は、CLI を開かずに以下 3 通りでもコンパイル＆本棚登録が可能です。

1. **Cockpit GUI（`http://127.0.0.1:18080/ui`）**: 画面右下の **Quick Forge Knowledge `.aimod`** 欄にローカルフォルダパスと Mod 名を入力してクリック。
2. **REST API（`POST /v1/mods/compile`）**:
   ```powershell
   curl.exe -s -X POST http://127.0.0.1:18080/v1/mods/compile ^
     -H "Content-Type: application/json" ^
     -d "{\"input_paths\":[\"sdk/godot_csharp\"],\"mod_id\":\"user.sdk.godot\",\"display_name\":\"Godot C# SDK\",\"override_mode\":\"blend\",\"register_to_shelf\":true,\"mount\":true}"
   ```
3. **MCP ツール**: 接続済み IDE / エージェントから `ek_compile_mod` を呼び出し。

### 2.4 バッチ `.aimod` 知識パック鍛造（任意の OpenAI 互換 `/v1` サーバー ＆ `ArcHitecture` 連携）

`v0.8.0` で追加された `poc/scripts/forge_aimod_via_architecture.py` は、トピック一覧仕様（同梱サンプル：`05_poc_and_eval/specs/qwen4_tech_core_36topics_ja.json`）を入力とし、教師 LLM から多チャンク知識を一括蒸留して **`CJKPurityGate`（簡体字 `0`）＋ 純粋データ検疫済みの `.aimod` カートリッジ** をバッチ生成します。`--checkpoint-jsonl` を指定すれば中断後も重複 HTTP 呼び出し `0` 回で途中再開できます。

- **任意の OpenAI 互換 `/v1` サーバーから鍛造（既定 `--teacher-profile current`）**: `llama-server`, `vLLM`, `LM Studio` などの一般的な OpenAI 互換 `/v1` エンドポイント（ローカル `127.0.0.1` または `<PRIVATE_LAN_HOST>`）に対してそのまま利用できます。

```powershell
# 任意の OpenAI 互換 /v1 サーバー（llama-server / vLLM / LM Studio 等）から 36 トピック知識パックを一括鍛造
poc\.venv\Scripts\python.exe poc\scripts\forge_aimod_via_architecture.py ^
  --architecture-url http://127.0.0.1:8080/v1 ^
  --teacher-profile current ^
  --topics-file 05_poc_and_eval\specs\qwen4_tech_core_36topics_ja.json ^
  --mod-id user.knowledge.tech_core_ja ^
  --display-name "Tech Core 36-Topic Pack (JA)" ^
  --out-aimod runtime\mods_shelf\tech_core_ja.aimod ^
  --checkpoint-jsonl poc\.cache\batch_forge\tech_core_ckpt.jsonl ^
  --ja-correction auto ^
  --cvec-mode off ^
  --concurrency 2
```

- **Desktop `ArcHitecture` 連携プロファイル自動切替**: `ArcHitecture`（`:8080` API ＋ `:8091` Cockpit）環境では `--teacher-profile qwen4_f --auto-switch-profile` を指定すると、バッチ開始時に自動で `F` プロファイルへ切り替え、`try ... finally:` により終了・例外発生時を問わず元のプロファイルと `ControlVector` 設定へ自動復元します。

```powershell
# Desktop ArcHitecture 連携例（<PRIVATE_LAN_HOST> は環境に合わせて置換）
poc\.venv\Scripts\python.exe poc\scripts\forge_aimod_via_architecture.py ^
  --architecture-url http://<PRIVATE_LAN_HOST>:8080/v1 ^
  --teacher-profile qwen4_f ^
  --auto-switch-profile ^
  --topics-file 05_poc_and_eval\specs\qwen4_tech_core_36topics_ja.json ^
  --mod-id user.knowledge.qwen4_tech_core_ja ^
  --display-name "Qwen4 Tech Core Pack (JA)" ^
  --out-aimod runtime\mods_shelf\qwen4_tech_core_ja.aimod ^
  --checkpoint-jsonl poc\.cache\batch_forge\qwen4_tech_core_ckpt.jsonl ^
  --ja-correction auto ^
  --cvec-mode auto ^
  --slot-role domain ^
  --concurrency 2
```

---

## 3. パターン B/C/D：Mod Studio で人格・スキル `.aimod` を鍛造する

Stage-15 で導入された **Mod Studio**（`ek_cli.py studio build` / `poc/scripts/mod_studio.py`）は、1 枚の JSON レシピから以下の 3 工程を全自動実行します。

1. **ゼロリーク学習ペア拡張**: シード例（最低 4 件、推奨 8〜12 件）を検証し、`--expand-count 180` 指定時は Desktop `:8080` 教師モデルで 160〜240 ペアへ自動拡張（数値・型番脱落、簡体字混入、PII/LAN IP、ベンチ語彙重複を全件自動フィルタ）。
2. **2 コア同時 Top-4 `r=16` LoRA ＋ `4 KiB` Control Vector 鍛造**:
   - `qwen3-1.7b-52k`（28L `balanced`: 終盤層 `24..27` LoRA ＋ `20..26` CVec）
   - `ek-1.16b-52k`（24L `ultra-slim`: 終盤層 `20..23` LoRA ＋ `16..22` CVec）
   の両プロファイル用アダプタを同時生成（Desktop `Arc Pro B70` 使用時は `:8080` を自動一時停止し、`finally:` で `START-HERE59.bat` をデタッチ復旧＋`/health == 200` 確認まで保証）。
3. **純粋データ `.aimod` パッケージング＆セキュリティ監査**: OpenVINO GenAI ネイティブ `peft_lora.safetensors` と `EngineHAL` 互換 `sidecar_lora.safetensors` の双方を同梱し、SHA-256 記録と純粋データ拡張子ホワイトリスト検査を実施します。

### 3.1 レシピ JSON 完全スキーマ（`poc/studio_recipes/*.json` 準拠）

レシピファイル内にプライベート IP（`192.168.*`, `10.*`, `172.16-31.*`）や OS ユーザーパス（`C:\Users\<Name>\...`）を含めるとバリデータ（`validate_studio_recipe`）が即座にエラーで遮断します。`knowledge_docs` はレシピ JSON からの相対パスで記述してください。

```json
{
  "schema_version": "1.0",
  "mod_id": "user.studio.my_operator",
  "version": "1.0.0",
  "display_name": "My Field Operator",
  "description": "現場機器の定格値と異常コードを簡潔・正確に報告するオペレーターMod。",
  "slot_role": "base_lang",
  "default_alpha": 0.80,
  "cvec_weight": 0.06,
  "override_mode": "blend",
  "activation": {
    "keywords": ["状況報告", "定格値", "フィールド監視", "CryoUnit"],
    "min_cosine_sim": 0.25
  },
  "knowledge_docs": [
    "assets/my_device_spec.md"
  ],
  "voice_guidelines": {
    "style_name": "Concise Field Operator (Japanese)",
    "opening_anchors": ["確認。", "状況報告。"],
    "closing_anchors": ["以上。", "監視を継続する。"],
    "rules": [
      "冒頭は『確認。』または『状況報告。』で始め、結論と数値を最短で述べる。",
      "文末は『以上。』または『監視を継続する。』で締める。",
      "[VERIFIED_FACTS] に含まれる型番・エラーコード・数値・単位は1文字も改変・省略しない。",
      "簡体字中国語を一切混入させない。"
    ],
    "compact_header": "【現場オペレーター規約】冒頭は「確認。」等で始め、結論を簡潔に述べ末尾は「以上。」で締めよ。事実数値・型番は完全維持。"
  },
  "seed_examples": [
    {
      "user": "冷却ユニット CryoUnit-B7 の定格流量と圧力上限異常コードを報告せよ。",
      "verified_facts": [
        "CryoUnit-B7 の定格流量は 45.2 L/min、圧力上限異常コードは ERR_CRYO_204。"
      ],
      "assistant_target": "確認。CryoUnit-B7 の定格流量は 45.2 L/min、圧力上限異常コードは ERR_CRYO_204 である。以上。",
      "assistant_neutral_contrast": "CryoUnit-B7 の定格流量は 45.2 L/min で、圧力上限の異常コードは ERR_CRYO_204 となっています。"
    }
  ]
}
```

> **必須キー条件**: `mod_id`, `display_name`, `slot_role` (`"base_lang"` | `"domain"` | `"none"`), `seed_examples`（`slot_role != "none"` の場合は **最低 4 件以上**、実運用では事実あり 4〜6 件＋一般応答 4〜6 件の計 8〜12 件を推奨）。

### 3.2 Mod Studio ビルド手順（GUI ルート ＆ CLI / Colab 3 ルート）

#### ルート 0：Cockpit v2.1 の `Mod Studio` タブ（JSON 手書き不要・ブラウザ GUI 鍛造）
`START-ENGRAM-TRAY.bat` 起動後、`http://127.0.0.1:18080/ui` の **`Mod Studio` タブ** を開くと、スターターレシピ読込、インライン Markdown 知識直貼り、シード例の事実トークン欠落リアルタイム検証（`_FACT_TOKEN_RE` 赤/緑ハイライト）、バックグラウンド鍛造（`Forge Dual-Core on B70` または `Quick Test Build (cpu-fast)` ＋ 鍛造後 4 ゲート自動監査＆本棚自動登録）、および **`Export Colab Forge Bundle (.zip)` ワンクリック書き出し** まで GUI だけで完結します。

#### ルート 1：CLI × Desktop `Arc Pro B70`（高速本番鍛造・バッチ対応）
```powershell
# 単一レシピを鍛造し、検証後に runtime\mods_shelf\ へ自動インストール
poc\.venv\Scripts\python.exe poc\ek_cli.py studio build ^
  --recipe poc\studio_recipes\persona_tactical_navigator.json ^
  --out poc\.cache\mod_studio\out\persona_tactical_navigator.aimod ^
  --backend b70-ssh ^
  --expand-count 180 ^
  --install-shelf
```

複数のレシピをまとめて鍛造する場合は、`poc\scripts\mod_studio.py` を直接呼び出すと Desktop `:8080` の一時退避・復旧が **全レシピ通して 1 回だけ** で完了します（3 カートリッジ＝計 6 本の LoRA 鍛造で約 150 秒）。

```powershell
poc\.venv\Scripts\python.exe poc\scripts\mod_studio.py ^
  --recipe poc\studio_recipes\persona_tactical_navigator.json --out runtime\mods_shelf\persona_tactical_navigator.aimod ^
  --recipe poc\studio_recipes\persona_warm_partner.json --out runtime\mods_shelf\persona_warm_partner.aimod ^
  --recipe poc\studio_recipes\skill_structured_analyst.json --out runtime\mods_shelf\skill_structured_analyst.aimod ^
  --backend b70-ssh --expand-count 180 --train-steps 320
```

#### ルート 2：オフライン高速構造テスト（`--backend cpu-fast`）
レシピ JSON の構文検証、ゼロリーク検査、`.egm`/`.db` コンパイル、`manifest.json` 生成、ローダー装着確認だけを数秒で回したい場合（CI やレシピ下書き確認）に使用します。

```powershell
poc\.venv\Scripts\python.exe poc\ek_cli.py studio build ^
  --recipe poc\studio_recipes\my_recipe.json ^
  --out poc\.cache\mod_studio\test_my_recipe.aimod ^
  --backend cpu-fast ^
  --expand-count 0
```
※ `cpu-fast` は決定論的な軽量アダプタ骨格を生成する検証モードです。実機での高い純ニューラル文体移転リフトを得る本番配布用には `b70-ssh` または下記 Colab ルートを使用してください。

#### ルート 3：Google Colab GPU ノートブック（ローカル dGPU 非保有環境向け）
`notebooks/Stage15_Aimod_Mod_Studio_Colab.ipynb` を開き、作成したレシピ JSON（と `knowledge_docs`）を読み込ませて実行します。学習完了後に純粋データ `.aimod` がパッケージングされ、末尾セルの `runtime.unassign()` により Colab セッションが自動切断され CU 浪費を防ぎます。

### 3.3 生成されるデュアルコア `.aimod` の内部構造

```text
<mod_name>.aimod/
├── manifest.json                 # multi-tier ABI 宣言・slot_role・default_alpha・cvec_weight
├── compile_report.json           # knowledge_docs 指定時のみ生成（チャンク数・ハッシュ統計）
├── trigger.vec                   # 258 B（ModShelf 高速オンデマンド想起用 256d INT8 ベクトル）
├── memory/                       # knowledge_docs 指定時のみ生成
│   ├── knowledge.egm             # 64B EGM1 ヘッダ + 264B スロット（ゼロコピー mmap 用）
│   └── docs.db                   # 単一 SQLite ハイブリッド検索（journal_mode=DELETE）
└── adapters/
    ├── qwen3-1.7b-52k/           # balanced (28L) コア用
    │   ├── adapter_config.json
    │   ├── peft_lora.safetensors     # OpenVINO GenAI MODE_STATIC_RANK ゼロ再コンパイル用
    │   ├── sidecar_lora.safetensors  # EngineHAL PyTorch 接ぎ木互換用
    │   ├── persona_cvec.safetensors  # 4 KiB/layer 対照 Control Vector
    │   └── voice_contract.json       # フェーズゲート連動コンパクトヘッダ
    └── ek-1.16b-52k/             # ultra-slim (24L) コア用（同一構成）
        └── ...
```

---

## 4. 実践チューニングガイド（精度を壊さず文体・スキルを効かせる黄金律）

Stage-15 実機監査（28L NPU・24L NPU・`Arc 140V` GPU の 3 層横断計測）で判明した実践パラメータ指針です。

### 4.1 `seed_examples` 執筆の 3 原則（事実破壊ゼロの秘訣）

1. **`verified_facts` の英数識別子・数値は 1 文字も変えずに `assistant_target` に入れる**
   Mod Studio の品質ゲート（`_item_passes_quality_and_zero_leak`）は、`verified_facts` 内のすべての数値および型番・エラーコード（例：`78.5`, `480`, `ERR_VALK_409`, `CryoUnit-B7`）を正規表現抽出し、`assistant_target` に完全一致で残っていないペアを自動棄却します（`60.0` と `60` のみ等価許容）。単位の勝手な換算や丸めを行わないでください。
2. **`assistant_neutral_contrast` は「同じ事実を標準的な丁寧語で述べた文」にする**
   Control Vector（`persona_cvec.safetensors`）は `assistant_target` と `assistant_neutral_contrast` の隠れ状態差分から抽出されます。両者の**事実内容・情報量を完全に揃えて文体・構造だけを変える**ことで、事実知識を歪めない純粋な文体方向ベクトルが得られます。
3. **「事実付きシード」と「事実なし（`verified_facts: []`）シード」を半々で混ぜる**
   全シードを型番レポートばかりにすると日常会話や設計相談で硬直し、逆に雑談ばかりにすると L1/L2 知識注入時のコピー精度が落ちます。`4〜6 件` を `verified_facts` 付き、`4〜6 件` を `verified_facts: []` の一般質問にする構成が最も安定します。

### 4.2 `default_alpha` と 2-Slot 同時装着バジェット法則（重要）

OpenVINO NPU ランタイムは **Slot-A（`base_lang`：言語・人格）** と **Slot-B（`domain`：構造化スキル等）** の 2 スロットを `compile_count=1`（再コンパイル 0 回・切替 `0.013 ms`）で同時適用できます。

| 運用形態 | 推奨 `default_alpha` | 推奨 `cvec_weight` | 実機挙動と注意点 |
| :--- | :--- | :--- | :--- |
| **単独スロット装着**（Slot-A のみ、または Slot-B のみ） | **`0.75 〜 0.85`** | **`0.05 〜 0.06`** | プロンプトヒント無しでも `+50〜+66.7pp` の強い純ニューラル文体移転と高い事実保持（`4/6〜5/6`）を両立。 |
| **2-Slot 同時重ね掛け**（Slot-A 人格 ＋ Slot-B スキル） | **合計 `alpha_A + alpha_B <= 1.0 〜 1.05`**（例：主役 `0.65` + 補助 `0.35`、または `0.55 + 0.45`） | 各 **`0.04 〜 0.05`** | 両方を `0.85 + 0.85 = 1.70` のまま重ねると終盤 4 層の残差ノルムが過増幅して語彙崩壊を起こしますが、**Cockpit v2 の `Auto-Normalize (Σα=1.00)` ボタン（`0.13 ms` ライブ反映）** で即座に解消できます。口調を優先するか構造テンプレートを優先するかに応じて `0.65 + 0.35` のように主従差を付けるのが最も綺麗に出力されます。 |

### 4.3 フェーズゲート不変条件（ルーティング・JSON 出力が壊れない理由）

「口調 LoRA を挿すとトリアージ判定や JSON ツール呼び出しまでキャラ口調になって壊れるのではないか？」と心配する必要はありません。
`DirectHALCoreAdapter` と `OpenVINOLoRARuntimeBridge` はターン種別ごとに**フェーズゲート（`cvec_phase_gate`）**を自動制御しています。

- **`0-Decode Triage`（`decide()`）および Strict JSON / ツール判定ターン**: 自動的に `cvec_phase_gate=False` となり、NPU 上の同ランク全ゼロ FP16 プレースホルダ（`alpha = 0.0`）へ `0.01 ms` で退避するため、ベースコアと **完全 `0-ULP` 一致** のルーティング精度が保たれます。
- **ユーザー向け自然言語応答生成ターン**: 自動的に `cvec_phase_gate=True` となり、実アダプタ重み・Control Vector・`voice_contract.json` が有効化されます。

### 4.4 `ModShelf` オンデマンド想起感度と `agent_card.json` 摩擦閾値

- **`activation.keywords` & `min_cosine_sim`**:
  - 特定製品・固有名詞 Mod は `min_cosine_sim: 0.25〜0.28` ＋ 固有名詞キーワード 4〜8 個で誤マウント `0.0%` と即時想起を両立できます。
  - 汎用スキル Mod（どの話題でも呼ばれてよい構造化スキル等）を常時効かせたい場合は、自動想起に頼らず Cockpit GUI または `POST /v1/mods/pin` で **Pinned（常時固定）** に設定してください。
- **外部モデル委任カード（`agent_cards/*.json`）の `max_cloud_friction`**:
  - コア内蔵の `4 KiB` 拒否方向センサー（28L: `layer_18`, 24L: `layer_16`）が入力プロンプトのクラウド拒否摩擦スコア $s_{\text{fric}} \in [0, 1]$ を 1 Prefill で計測します。
  - Cloud Tier-3 ワーカーカードの `max_cloud_friction`（標準目安 `0.50` 前後）を超えた創作・センシティブ文脈は、外部クラウドへ 1 バイトも送信せず自動的に同一 PC / LAN Tier-2 ローカルワーカーへ迂回されます。

---

## 5. 日常運用・コアプロファイル切替・管理 API リファレンス

### 5.1 タスクトレイ常駐起動（コンソール窓ゼロ）と Cockpit（4 タブ統合 GUI）

```powershell
# 【推奨】コンソール窓を残さず Windows 11 タスクトレイへ常駐起動（2 MiB×2 ローテーションログ出力）
.\START-ENGRAM-TRAY.bat

# （開発デバッグ用）従来のコンソール直視ランチャー
.\START-ENGRAM-GATEWAY.bat
```
トレイアイコンのダブルクリック（または右クリックメニュー **`Open Engram Cockpit (/ui)`**）で、Edge アプリ窓として `http://127.0.0.1:18080/ui`（**Engram Kernel Cockpit**）が開き、4 つのタブとヘッダから全運用を GUI で完結できます。
- **ヘッダ（常時表示）**: `[ Balanced 28L | Ultra-Slim 24L ]` ワンクリック NPU ホット切替、**`[ ⚡ Turbo ]` 投機的デコード切替**（`0.015 ms` ライブ反映、NPU 上では `+0 MB` RAM の `prompt_lookup` を自動選択）、および **`Auto-Game` トグル**（`Godot*.exe` 等の 3D ゲーム起動を 2 ポール連続検知すると自動で `ultra-slim` へ省メモリ退避し、Godot F5 再起動の瞬断ではバタつかず終了後 3 ポールクールダウンで `balanced` へ自動復帰、`gateway_config.json` は無変更保持）。
- **`Operations & Mixer` タブ**: `0.13 ms` 即時反映の **2-Slot LoRA & CVec ライブミキサー**（`[ Auto-Normalize Σα=1.00 ]` 付き）、**`.aimod.zip` ドラッグ＆ドロップ純粋データ検疫インストーラ**、ModShelf 3 階層操作（`Pinned` / `Auto-Paged` / `Shelf`）、Crystallized Vault 管理、およびライブ試射チャット。
- **`Translate & Glossary` タブ**: Triage バイパス **`~45 tok/s` 高速日⇄英単発翻訳**（`Clean` 単体翻訳 ／ `Persona Explain` 相棒口調解説）、**会議・生放送向け 4 チャンク同時通訳シミュレータ**（確定字幕 `committed_text` ＋ 累積改訂仮訳 `provisional_text` ＋ 重複ゼロ `TTS Queue`）、**`0%`-GPU 空間画面認識 OCR ＆ 透過 HUD クエリ試射**（ウィンドウ／領域 `region_hint`・話者 `speaker_hint` 指定翻訳）、**ローカル音声 I/O ＆ v0.6 文単位ストリーミング発話／`P0/P2` プリエンプションモニター**（STT/TTS・同時音声通訳 `duplex_step`・`speak_stream` 初回発話 `first_audio_ready_ms` 試射・`preempt_count` / `last_preempt_latency_ms` 表示・50 Hz リップシンク包絡モニター）、および `< 0.05 ms` 動的自律用語集の登録・純粋データ `glossary_<scope>.aimod` 書き出し。
- **`Mod Studio` タブ**: スターターレシピ読込、インライン Markdown 知識同梱、`_FACT_TOKEN_RE` 事実トークン欠落ハイライト検証、直列バックグラウンド鍛造（`b70-ssh` / `cpu-fast` ＋ 4 ゲート自動監査）、および Colab 鍛造バンドル `.zip` 1 クリック出力。
- **`Setup Doctor` タブ**: NPU デバイス認識・両コア IR ＆ NTFS ACL ＆ `.blob` キャッシュ・ModShelf/Vault・上位疎通（`<LAN_HOST>` 自動ゼロ PII マスク）・外部連携準備の **6 項目ワンクリック非破壊診断**、および OpenAI SDK / MCP `stdio` / Hermes CLI / Godot 4 C# 用接続スニペットの 1 クリックコピー。
- **タスクトレイ常駐グローバルホットキー（フォーカス非奪取・フルスクリーン 3D ゲーム共存）**:
  - **`Alt+Shift+T`**: フォアグラウンド窓の高速空間画面 OCR → NPU 翻訳 → クリックスルー透過オーバーレイ HUD ＆ `/v1/hud/events` SSE 配信をワンショット実行
  - **`Alt+Shift+H`**: クリックスルー透過オーバーレイ HUD の表示／非表示トグル
  - **`Alt+Shift+V`**: ローカル音声同時通訳キャプチャ（マイク / WASAPI Loopback → VAD → STT → NPU 累積翻訳 → 重複ゼロ TTS）の開始／停止トグル
  - **`Alt+Shift+M`**: 上流 NPU 連動 Barge-In 即時停止（未再生キュー一括破棄＋走行中 `utterance_id` の NPU デコードを 1 トークン境界で即停止）＆ TTS 読み上げミュート切替

### 5.2 公式 2 コアプロファイルの切替（手動ホット切替 ＆ 3D ゲーム自動連動）

**トレイアイコン右クリック** または **Cockpit v2.1 ヘッダボタン**（内部で `POST /v1/core/switch_profile` を呼び出し）から無停止で切り替えられるほか、トレイメニューの **`Auto Game-Mode (3D -> Ultra-Slim)`** を ON にすれば 3D ゲーム起動・終了に合わせて自動連動します。

| プロファイル名 | コアファミリ / 構造 | 特徴・推奨シーン | NPU 実測目安（Core Ultra 7 258V） |
| :--- | :--- | :--- | :--- |
| **`balanced`（既定）** | `qwen3-1.7b-52k`（28L / 1.52B / `INT4_SYM`） | 多桁暗算・基礎コード・厳密コピー・汎用 QA を網羅する日常万能コア | `~28.4〜30.6 tok/s`, WS `~1.71〜1.99 GB` |
| **`ultra-slim`** | `ek-1.16b-52k`（24L / 1.16B `v3` / `INT4_SYM g=64`） | **3D ゲーム（Godot 4 等）同時起動時**の省メモリ・最高速応答プロファイル | **`~39.4 tok/s`**, `decide() ~300 ms`, WS **`~1.50〜1.74 GB`** |

```powershell
# A. 稼働中デーモンのライブホット切替（Cockpit v2.1 / トレイメニューと同一 API）
curl.exe -s -X POST http://127.0.0.1:18080/v1/core/switch_profile -H "Content-Type: application/json" -d "{\"core_profile\":\"ultra-slim\",\"persist_config\":true}"

# B. オフラインでの gateway_config.json 事前切替（--rollback で直前バックアップへ 1 秒復元）
poc\.venv\Scripts\python.exe poc\scripts\promote_gateway_model.py --set-profile balanced --smoke-test
```

### 5.3 オンデマンド SSD Deep Vault の設定と運用（v0.8.0）

**SSD Deep Vault** は、NVMe SSD 上の大型スパース MoE GGUF（例：`30.5 GB` `Qwen4-35B-A3B`）を通常時は **RAM `0.0 MB`（未起動／解放済み）** に保ち、NPU 上の知識 `.aimod` に未収録の専門質問が来た初回のみオンデマンド起動して知識抽出 → `CJKPurityGate` 簡体字ゼロ浄化 → `.aimod` 自動結晶化を行い、2 回目以降は純 NPU 単体（TTFT `~0.51 s`）で即答させる仕組みです。

1. **ネイティブデスクトップ GUI（`OPEN-ENGRAM-GUI.bat`）から設定する**:
   - `OPEN-ENGRAM-GUI.bat`（またはトレイメニュー）からネイティブ管理画面を開き、**`SSD書庫 (Deep Vault)` タブ** を選択します。
   - **モード**: `local_ssd_mmap`（ローカル NVMe SSD 読み取り専用 `mmap`）または `lan_architecture_oracle`（信頼 LAN 上の OpenAI 互換教師サーバー）を選択します。
   - **アクセラレーション（`desktop_accel_mode`）**: 通常デスクトップ作業時は **`hybrid_cmoe`**（`--cpu-moe` Vulkan Hybrid：CPU のみ比 `4.04×` 高速、Private RAM 約 `3.46 GB`）を推奨します。
   - **プロファイル（`profile`）**: **`auto`** を選ぶと、`AutoGameWatcher` が 3D ゲーム起動を検知した際に自動で **`game_safe_coexist`**（`-ngl 0` iGPU 負荷 `0%`、`3,584 MB` Win32 ハード Working Set 制限、`BELOW_NORMAL_PRIORITY_CLASS`、応答直後 `idle_ttl_sec=0.0` 即時解放）へ退避します。
   - 結晶化済みトピックは同タブの一覧から確認・不要トピック削除（`Forget`）・独立 `.aimod` 書き出し（`Export`）・手動即時解放（`Evict Now`）が可能です。
2. **HTTP API（`POST /v1/vault/config`）から設定する**:

```powershell
# local_ssd_mmap + hybrid_cmoe + auto（3D ゲーム起動時は game_safe_coexist へ自動退避）
curl.exe -s -X POST http://127.0.0.1:18080/v1/vault/config ^
  -H "Content-Type: application/json" ^
  -d "{\"enabled\":true,\"vault_mode\":\"local_ssd_mmap\",\"preset\":\"qwen4_35b_a3b\",\"model_path\":\"<PATH_TO_GGUF>\",\"llama_server_path\":\"<PATH_TO_LLAMA_SERVER_EXE>\",\"desktop_accel_mode\":\"hybrid_cmoe\",\"profile\":\"auto\",\"reasoning_effort\":\"off\"}"

# 状態確認 / 即時プロセス解放（RAM 0.0 MB へ復帰）
curl.exe -s http://127.0.0.1:18080/v1/vault/status
curl.exe -s -X POST http://127.0.0.1:18080/v1/vault/evict -H "Content-Type: application/json" -d "{}"
```

### 5.4 常駐マイクロデーモン 主要 HTTP API 一覧（既定 `http://127.0.0.1:18080`）

※ 管理・診断・鍛造・書庫・感覚器・スケジューラ系 API（`/v1/core/*`, `/v1/mods/tune`, `/v1/mods/import`, `/v1/vault/*`, `/v1/system/doctor*`, `/v1/studio/*`, `/v1/perception/*`, `/v1/hud/*`, `/v1/voice/*`, `/v1/scheduler/*`）はすべてループバック（`127.0.0.1` / `::1`）限定で保護されています。推論系エンドポイントは HTTP ヘッダ `X-Engram-Priority: p0 | p1 | p2` または JSON `"priority"` を受理し、`p2` 背景推論中に `p0` が到着すると `< 60 ms`（実測 `41.88 ms`、再コンパイル `0` 回）で安全中断して `{"status": "preempted", "preempted": true, "partial_text": "..."}` を返します。

| メソッド & パス | 用途 | 主な JSON リクエストキー |
| :--- | :--- | :--- |
| `GET /health` | 死活監視（`< 5 ms`） | なし（`{"loaded": true, "status": "ok"}`） |
| `GET /v1/status` | コア・マウント中 Mod・LoRA `Σα`・Auto-Game・`scheduler` 要約状態取得 | なし |
| `GET /v1/scheduler/status` | 単一 NPU `P0/P1/P2` プリエンプション統計・最終割り込み遅延・待機キュー照会 | なし |
| `POST /v1/chat/completions` | OpenAI 互換チャット＆一次受けトリアージ（SSE `stream:true`・`priority` 対応） | `model`, `messages`, `tools`, `stream`, `priority` |
| `POST /v1/core/switch_profile` | 28L `balanced` ⇄ 24L `ultra-slim` インプロセス NPU ホット切替 | `{"core_profile": "balanced"\|"ultra-slim", "persist_config": true}` |
| `GET/POST /v1/core/turbo_config` | オプトイン投機的デコード（Turbo Booster）`< 0.05 ms` ライブ切替 | `{"speculative_mode": "off"\|"auto"\|"prompt_lookup", "persist_config": false}` |
| `GET/POST /v1/core/auto_game_config` | 3D ゲーム起動自動共存モード設定・監視パターン更新 | `{"enabled": true, "watch_patterns": ["Godot*.exe", ...]}` |
| `POST /v1/translate` | Triage バイパス `~45 tok/s` 日⇄英直接翻訳（単体 Clean / 相棒合成・`stream_tts` 対応） | `{"text": "...", "target_lang": "ja"\|"en", "scopes": ["global"], "style_mode": "literal_clean"\|"persona_explain", "priority": "p1", "stream_tts": false}` |
| `POST /v1/translate/session` | 会議・生放送向け逐次累積改訂翻訳（確定字幕・仮訳・重複ゼロ TTS 差分） | `{"session_id": "...", "chunk_text": "...", "target_lang": "ja", "is_utterance_end": false, "priority": "p0"}` |
| `GET /v1/glossary` & `POST /v1/glossary/*` | ゼロ学習動的自律用語集の照会・`upsert`・`delete`・`export_aimod` | `{"source_term": "...", "target_term": "...", "scope": "global"}` |
| `GET /v1/perception/windows` | 可視トップレベルウィンドウ一覧取得（ゼロ PII 赤塗り済み） | なし（クエリ `?exclude_self=true`） |
| `POST /v1/perception/screen` | `0%`-GPU Win32 GDI キャプチャ × 常駐 WinRT `~55 ms` 空間画面 OCR | `{"window_query": "foreground", "crop_bbox": [x,y,w,h], "ocr_lang": "auto"}` |
| `POST /v1/perception/translate_query` | 画面内の領域・話者指定 OCR ＋ 自動用語集推論 ＋ NPU 翻訳＆HUD/ストリーム音声配信 | `{"window_query": "...", "region_hint": "bottom-right", "speaker_hint": "...", "style_mode": "persona_explain", "priority": "p0", "stream_tts": false}` |
| `GET /v1/hud/events` & `GET /v1/hud/recent` | 透過 HUD ＆ 3D アバター向け共通 SSE（視線 `gaze_target_xy`・感情・`tts_speech_chunk` 50 Hz 連続口パク付き）＆履歴取得 | なし（`GET /v1/hud/recent?limit=20`） |
| `POST /v1/hud/publish` & `POST /v1/hud/clear` | 外部パートナー（`reverie-core` 等）からの HUD / 吹き出しイベント送出・クリア | `{"event_type": "...", "committed_text": "...", "emotion_hint": "..."}` |
| `GET /v1/voice/status` | ローカル STT/TTS バックエンド・再生キュー・アクティブ発話・0-PII 状態照会 | なし（クエリ `?probe_voices=true`） |
| `POST /v1/voice/stt/transcribe` | オフライン音声認識（Tier-1 OpenVINO Whisper / Tier-2 常駐 `System.Speech`） | `{"audio_wav_base64": "...", "lang": "auto"\|"ja-JP"\|"en-US"}` |
| `POST /v1/voice/tts/speak` | `~16 ms` 常駐 WinRT（または外部 `VOICEVOX`/OpenAI 互換）単発音声合成 ＋ 50 Hz 口パク SSE 配信 | `{"text": "...", "lang": "auto", "play_audio": false, "emit_hud": true, "emotion_hint": "..."}` |
| `POST /v1/voice/speak_stream` | **v0.6 文単位ストリーミング NPU 生成 × 非同期 TTS ＆ `tts_speech_chunk` 50 Hz 連続口パク配信（平均 `3.39×` 初回発話高速化）** | `{"prompt": "...", "priority": "p0", "max_new_tokens": 160, "play_audio": false, "emit_hud": true, "emotion_hint": "...", "gaze_target_xy": [0.5,0.5]}` |
| `POST /v1/voice/tts/stop` | 上流 NPU 連動 Barge-In 即時停止（再生キュー破棄＋アクティブ NPU 生成 1 トークン境界停止）・ミュート更新 | `{"muted": true}`（省略時は即時フラッシュ＆NPU 中断のみ） |
| `POST /v1/voice/duplex_step` | 音声 WAV → STT → NPU 累積/単発翻訳 → `tts_commit_delta` 重複ゼロ TTS ＆ 50 Hz リップシンク一気通貫実行 | `{"session_id": "...", "mode": "session"\|"oneshot", "audio_wav_base64": "...", "target_lang": "ja", "is_utterance_end": false, "style_mode": "literal_clean"\|"persona_explain", "priority": "p0"}` |
| `POST /v1/voice/capture/start` / `stop` | マイクまたは WASAPI Loopback 常駐 VAD ストリーム捕捉の開始・停止 | `{"source": "mic"\|"loopback", "source_lang": "en-US", "target_lang": "ja", "play_audio": true}` |
| `POST /v1/mods/tune` | 2-Slot LoRA `alpha` / CVec `< 0.2 ms` ライブ調整・`Σα=1.00` 正規化・保存 | `{"mod_id": "...", "alpha": 0.65, "cvec_weight": 0.05, "persist": false, "normalize_two_slot_budget": false}` |
| `POST /v1/mods/import` | `.aimod.zip` 純粋データ展開前検疫インポート（不正拡張子は `HTTP 403`） | `{"filename": "x.aimod.zip", "zip_base64": "...", "overwrite": true, "mount": false}` |
| `GET /v1/system/doctor` | ゼロ PII 自動赤塗り付き 6 項目環境診断 ＆ 5 種接続スニペット取得 | なし |
| `POST /v1/system/doctor/action` | 本棚再スキャンまたは隔離 Hermes `engram-local` 非破壊同期 | `{"action": "rescan_shelf"\|"ensure_hermes_profile"}` |
| `POST /v1/studio/validate` | レシピ下書き ＆ `_FACT_TOKEN_RE` 欠落トークン `< 20 ms` 検証 | `{"recipe": {...}}` |
| `GET/POST /v1/studio/jobs` | 非同期 Mod Studio 鍛造ジョブ投入（重複時 `HTTP 409`）＆進捗取得 | `{"recipe": {...}, "backend": "b70-ssh"\|"cpu-fast", "knowledge_markdown": "..."}` |
| `POST /v1/studio/export_colab_bundle` | B70 非保有環境向けゼロ PII Colab 鍛造バンドル `.zip` 生成 | `{"recipe": {...}, "knowledge_markdown": "..."}` |
| `POST /v1/mods/mount` / `unmount` | `.aimod` を `< 5 ms` でホットマウント／アンマウント | `{"path": "...", "activate": true}` / `{"mod_id": "..."}` |
| `POST /v1/mods/pin` / `profile` | Pinned 固定・順序変更／ルーティングプロファイル切替 | `{"mod_id": "...", "pinned": true}` / `{"profile": "..."}` |
| `POST /v1/mods/compile` | ローカル文書フォルダから知識 `.aimod` 即時ビルド | `{"input_paths": [...], "mod_id": "...", "display_name": "...", "override_mode": "blend"}` |
| `POST /v1/crystallized/export` | 結晶化キャッシュから配布可能な単体 `.aimod` を書き出し | `{"domain_or_tag": "*", "new_mod_id": "...", "display_name": "..."}` |
| `GET /v1/vault/status` | SSD Deep Vault の稼働状態・プロファイル・プロセス RAM・結晶化件数照会 | なし |
| `POST /v1/vault/config` | SSD Deep Vault のモード（`local_ssd_mmap` / `lan_architecture_oracle`）・`desktop_accel_mode`（`hybrid_cmoe`）・`profile`（`auto` / `game_safe_coexist`）設定 | `{"enabled": true, "vault_mode": "local_ssd_mmap", "desktop_accel_mode": "hybrid_cmoe", "profile": "auto"}` |
| `GET /v1/vault/topics` | Deep Vault で自動結晶化されたトピック一覧取得 | なし |
| `POST /v1/vault/evict` | 待機中のローカル `llama-server` ワーカーを即時終了し RAM を `0.0 MB` へ解放 | `{}` |
| `POST /v1/vault/forget` | 指定トピック（`topic_slug`）を結晶化キャッシュから削除 | `{"topic_slug": "..."}` |
| `POST /v1/vault/export_aimod` | Deep Vault 結晶化トピックを独立純粋データ `.aimod` カートリッジへ書き出し | `{"new_mod_id": "...", "display_name": "..."}` |

---

## 6. 同梱済み `.aimod` カタログ（`runtime/mods_shelf/`）

リポジトリには検証済みの以下 7 カートリッジ＋自動結晶化オーバーレイが標準用意されています。レシピ作成時の手本として `poc/studio_recipes/*.json` も参照してください。

1. **`persona_tactical_navigator.aimod`**（Slot-A `base_lang` + 知識ハイブリッド）：架空機動ユニット `TSF-Valkyrie Mk-IV` 仕様（`.egm`/`.db`）＋戦術ナビゲーター口調 LoRA/CVec。
2. **`persona_warm_partner.aimod`**（Slot-A `base_lang`）：硬い官僚調を排した自然な日本語技術パートナー口調 LoRA/CVec。
3. **`skill_structured_analyst.aimod`**（Slot-B `domain`）：回答を「■ 要点 / Root-Cause」「■ トレードオフ / Trade-off」「■ 検証チェックリスト（`- [ ]`）」へ構造化するドメインスキル LoRA/CVec（Slot-A 人格と同時装着可能）。
4. **`skill_translate_ja_en.aimod`**（Slot-B `domain`）：前置きゼロ・UI プレースホルダ（`{0}`, `%s`, `%d`）100% 保持の双方向日⇄英高速翻訳 LoRA/CVec（単体クリーン翻訳にも、Slot-A 相棒口調との同時装着にも両対応）。
5. **`engram_kernel_specs.aimod`**（知識専用）：`engram-kernel-ai` 自身の設計仕様一式。
6. **`godot_csharp_sdk.aimod`**（知識専用）：`sdk/godot_csharp/EngramKernelClient.cs` 非同期 API 知識パック。
7. **`architecture_core_docs.aimod`**（知識専用）：ローカル推論エンジン設計知識パック。

---

## 7. トラブルシューティング

- **`HTTP 403 mod_security_violation` が出る**
  `.aimod` フォルダ内に `.py`, `.bat`, `.dll`, `.pkl`, `.md`, `.DS_Store`, または SQLite の `-wal` / `-shm` 一時ファイルが混入しています。Mod Studio または `ek_cli.py compile` で出力し直し、許可拡張子（`.safetensors`, `.egm`, `.db`, `.json`, `.vec`）のみであることを確認してください。
- **`PermissionError: Cannot read openvino_model.xml (NTFS ACL denied)` が出る**
  Windows の `%TEMP%` フォルダで生成したファイルを `Move-Item` でワークスペースへ移動すると、`%TEMP%` の制限付き NTFS ACL が引き継がれます。必ず `Copy-Item` または Python `shutil.copytree` / `shutil.copyfile` でコピーして親フォルダの ACL を継承させてください。
- **`fact_token_dropped:<TOKEN>` でシード例が弾かれる**
  `seed_examples` の `verified_facts` に書いた数値や型番が `assistant_target` 内にそのままの表記で含まれていません。表記揺れ（例：`ERR-409` と `ERR_409`）を統一してください。
- **2 つの LoRA Mod を同時装着したら数値の正確さが落ちた**
  第 4.2 節の **2-Slot バジェット法則** に従い、`manifest.json`（またはレシピの `default_alpha`）で `alpha_A + alpha_B <= 1.0〜1.1`（例：`0.55` と `0.45`）へ下げてください。`manifest.json` の `default_alpha` と `persona_cvec.weight` は JSON を編集して再マウントするだけで再学習なしに即時反映されます！
