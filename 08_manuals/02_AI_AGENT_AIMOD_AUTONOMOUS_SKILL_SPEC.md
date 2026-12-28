# AIエージェント向け `.aimod` 自律鍛造・検証スキル仕様書（v0.3.0 / v0.4.0 対応）

> **自動ロード用ワークスペーススキル実体**: [`.agents/skills/aimod-studio/SKILL.md`](../.agents/skills/aimod-studio/SKILL.md)
> 本書は、Google Antigravity・Hermes Agent・MCP 接続エージェント等の自律型コーディング／運用エージェントが、人間の手直しなしで **レシピ設計 → ゼロリーク検証 → デュアルコア LoRA / CVec / `.egm` / `.db` 鍛造 → 6 ゲート実機監査 → 本棚登録** までを一気通貫で完遂するための実行仕様書です。

---

## 1. AIエージェントへの起動指示例（そのまま使えるプロンプト雛形）

開発者が AI エージェントに `.aimod` の新規作成を依頼する際は、以下のように指示するだけで本仕様書および `.agents/skills/aimod-studio/SKILL.md` が適用されます。

```text
.agents/skills/aimod-studio/SKILL.md（および 08_manuals/02_AI_AGENT_AIMOD_AUTONOMOUS_SKILL_SPEC.md）の手順に従い、
以下の要件を満たす .aimod カートリッジを自律鍛造・6ゲート実機検証して runtime/mods_shelf/ に登録してください。

- 用途: <例: Godot 4 C# パフォーマンス監査スキル（Slot-B domain） / あるいはキャラクター人格（Slot-A base_lang）>
- 参照知識ドキュメント: <例: なし / または docs/xxx.md>
- 出力スタイル要件: <例: 冒頭結論、計測ボトルネック分類、C# 修正指針チェックリスト付き>
```

---

## 2. 絶対不変ガードレール（Agent Hard Invariants）

エージェントは作業開始から完了まで、以下の 6 項目を絶対に破ってはならない（違反時は即座にビルド失敗とみなす）。

1. **Layer-0 完全凍結**: `poc/ek_core/` 配下のファイルは 1 バイトたりとも変更禁止（`git diff -- poc/ek_core/` が常に `0 bytes` であること）。
2. **仮想環境凍結**: Python 実行は必ず `poc\.venv\Scripts\python.exe` を使用し、`pip install` 等による新規パッケージ追加を一切行わない。
3. **純粋データ拡張子ホワイトリスト**: 生成された `<name>.aimod/` 内に存在してよいファイル拡張子は **`.safetensors`, `.egm`, `.db`, `.json`, `.vec` の 5 種のみ**。`.py`, `.bat`, `.ps1`, `.dll`, `.exe`, `.pkl`, `.md` や SQLite の `-wal` / `-shm` が 1 つでも残っていれば `ModSecurityViolationError`（HTTP 403）となる。
4. **ゼロリーク・ゼロ PII 鉄則**: レシピ JSON・合成データセット・`manifest.json`・監査ログに以下を含めてはならない。
   - プライベート IPv4 アドレス（`10.*`, `192.168.*`, `172.16-31.*`）
   - OS ユーザー名を含むローカル絶対パス（`C:\Users\<Name>\...`）や実在メールアドレス
   - 簡体字専用漢字（`PURE_SIMPLIFIED_CN_CHARS`）
   - 評価ベンチマーク予約語（`aetherflux`, `err_afx`, `zephyrmesh`, `veloxswarm`, `orbitalcore`, `aetherbus`, `quantum_lock_v9`, `ek-bench`）
5. **Windows `%TEMP%` NTFS ACL 罠の回避**: `%TEMP%` 上に生成した一時ファイル・フォルダを `Move-Item` でリポジトリや `runtime\mods_shelf\` へ移動してはならない（制限付き ACL が残り OpenVINO / SQLite が `PermissionError` で読めなくなるため）。必ず `poc\.cache\mod_studio\` 配下で作業するか `shutil.copyfile` / `shutil.copytree` を使用する。
6. **Desktop `:8080` サービス連続性保証**: `--backend b70-ssh` 使用時は `mod_studio.py` の `finally:` 自動復旧が完了し、Desktop `:8080 /health` が `HTTP 200 OK` に戻っていることを確認してからタスクを完了する。

---

## 3. 自律意思決定マトリクス（Step-1: アーキテクチャ選択）

エージェントはユーザーの要求を解析し、以下の決定表から最適なカートリッジ構成とハイパーパラメータを決定する。

| 判定条件 | 選択パターン | 実行ツール | `slot_role` | `default_alpha` 設定基準 | `cvec_weight` |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 文体変更なし・仕様書やコードの記憶追加のみ | **Pattern A (Knowledge)** | `ek_cli.py compile` | `"none"` | なし | なし |
| 既存知識の数値・仕様を新バージョンで上書き | **Pattern A-Patch** | `ek_cli.py compile --override replace` | `"none"` | なし（Load Order 上位配置） | なし |
| キャラクター口調・会話トーン・一人称/語尾の付与 | **Pattern B (Persona)** | `ek_cli.py studio build` | `"base_lang"` (Slot-A) | 単独運用 `0.80` / Slot-B 併用前提 `0.55` | `0.06` |
| 回答テンプレート・思考フレームワーク・出力構造強制 | **Pattern C (Skill)** | `ek_cli.py studio build` | `"domain"` (Slot-B) | 単独運用 `0.80` / **Slot-A 重ね掛け前提 `0.50`** | `0.045` |
| 固有仕様ドキュメント＋専用オペレーター口調の同梱 | **Pattern D (Hybrid)** | `ek_cli.py studio build` (`knowledge_docs` 指定) | `"base_lang"` または `"domain"` | 上記 B または C に準拠 | `0.055` |

> **2-Slot 同時装着ノルム制約**: `openvino_genai` 2-Slot LoRA ブリッジで Slot-A と Slot-B を同時に有効化する際、`alpha_A + alpha_B > 1.15` になると終盤 4 層の残差加算が大きくなり事実数値の複写精度が低下する。他のペルソナ Mod と同時装着される `domain` スキル Mod を鍛造する場合は、`default_alpha` を **`0.45 〜 0.55`** に設定し、`voice_guidelines.rules` に「語尾は装着中ペルソナを尊重し構造と事実数値を維持する」と明記すること。

---

## 4. ゼロリーク・レシピ自動生成規約（Step-2: `poc/studio_recipes/<slug>.json`）

### 4.1 フィールド契約
- `mod_id`: `"user.studio.<slug>"`（英小文字・数字・アンダースコア・ドットのみ）
- `slot_role`: `"base_lang"` | `"domain"` | `"none"`
- `knowledge_docs`: レシピ JSON が置かれたディレクトリからの**相対パス配列**（例：`["assets/<slug>_spec.md"]`）。知識不要なら `[]`。
- `activation`: `{"keywords": ["<特徴語1>", ...], "min_cosine_sim": 0.25}`（`domain` スキルで誤発火を抑える場合は `0.28`）。
- `voice_guidelines`:
  - `opening_anchors` / `closing_anchors`: 自動採点および品質フィルタが検査可能な定型アンカー文字列配列（自由会話トーンの場合は空配列 `[]` も可）。
  - `compact_header`: `cvec_phase_gate=True`（自然言語応答フェーズ）のときのみ注入される 1〜2 行の圧縮ヘッダ。**必ず 120 文字以内**に収め、コンテキスト窓を圧迫しないこと。

### 4.2 `seed_examples` 品質ゲート通過アルゴリズム
エージェントは最低 8 件（推奨 10〜12 件）の `seed_examples` を以下の比率と制約で作成する。

1. **構成比率（50% / 50%）**:
   - 前半 5 件：`verified_facts` に具体的な架空または対象ドメインの型番・エラーコード・小数点付き定格値を含めた**事実接地シード**。
   - 後半 5 件：`verified_facts: []` とし、設計相談・手順説明・要約・トラブルシュートを扱う**汎用応答シード**。
2. **事実トークン 100% 保存則（`_FACT_TOKEN_RE`）**:
   `mod_studio.py` は `verified_facts` から正規表現 `\b(?:[A-Z]{2,}[A-Z0-9_-]*\d[A-Z0-9_-]*|\d+(?:\.\d+)?)\b` に一致する全トークンを抽出し、`assistant_target`（カンマ除去後）に完全一致で存在しない場合 `fact_token_dropped:<TOKEN>` として即棄却する。
   - **禁止例**: `verified_facts` に `"定格 45.2 L/min, ERR_CRYO_204"` と書いたのに、`assistant_target` で `"約45リットル"` や `"エラー204"` に省略する行為。
3. **対照文（`assistant_neutral_contrast`）の情報同値則**:
   `assistant_neutral_contrast` には、`assistant_target` と**全く同じ事実・数値トークン**を含めつつ、装飾のない標準的な丁寧語（です・ます調）で記述する。これにより `4 KiB` Control Vector が事実成分を含まず純粋な文体・構造軸のみを抽出できる。

### 4.3 学習実行前の高速プリフライト検証コマンド（`< 1 秒`）
GPU ジョブを投げる前に必ず以下を実行し、全シードが `ok` であることを確認せよ。

```powershell
poc\.venv\Scripts\python.exe -c "import sys; sys.path.insert(0,'poc'); from scripts.mod_studio import validate_studio_recipe, _item_passes_quality_and_zero_leak; r=validate_studio_recipe('poc/studio_recipes/<slug>.json'); chk=[_item_passes_quality_and_zero_leak(s, recipe_mod_id=r['mod_id']) for s in r['seed_examples']]; print(chk); assert all(ok for ok,_ in chk), f'Seed validation failed: {chk}'"
```

---

## 5. 自律ビルド＆デュアルコア鍛造（Step-3: Execution）

### 5.1 知識専用カートリッジ（Pattern A）
```powershell
poc\.venv\Scripts\python.exe poc\ek_cli.py compile <input_dir_or_file> --out runtime\mods_shelf\<slug>.aimod --mod-id user.docs.<slug> --name "<Display Name>" --override blend
```

### 5.2 デュアルコア LoRA + CVec カートリッジ（Pattern B / C / D）
Desktop `Arc Pro B70` が接続されている標準環境では `--backend b70-ssh` を使用する。1 回のコマンドで `qwen3-1.7b-52k`（28L `balanced`）と `ek-1.16b-52k`（24L `ultra-slim`）の双方が鍛造され、`--install-shelf` により `runtime\mods_shelf\<slug>.aimod` へ安全コピーされる。

```powershell
poc\.venv\Scripts\python.exe poc\ek_cli.py studio build --recipe poc\studio_recipes\<slug>.json --out poc\.cache\mod_studio\out\<slug>.aimod --backend b70-ssh --expand-count 180 --install-shelf
```

- **複数カートリッジ同時依頼時**: `poc\scripts\mod_studio.py --recipe r1.json --out o1.aimod --recipe r2.json --out o2.aimod --backend b70-ssh --expand-count 180 --train-steps 320 --install-shelf` を使用し、Desktop `:8080` の一時停止・再起動を 1 サイクルにまとめること。
- **オフライン CI / パイプライン単体テスト時**: `--backend cpu-fast --expand-count 0` を使用する（高速構造検証用）。

---

## 6. 必須 6 ゲート事後監査プロトコル（Step-4: Autonomous Verification）

ビルドコマンドが終了コード `0` を返しただけで完了報告してはならない。以下の 6 ゲートをすべてプログラム的に検証すること。

| Gate | 検証項目 | 合格条件（Pass Criteria） |
| :--- | :--- | :--- |
| **Gate 1** | 純粋データ安全性 & SQLite ジャーナル | `verify_studio_pure_data_strict()` が `pure_data_ok: True` を返し、`*-wal` / `*-shm` が `0` 件 |
| **Gate 2** | デュアルコア ABI & テンソル有限性 | `slot_role != "none"` の場合、`adapters/qwen3-1.7b-52k/` と `adapters/ek-1.16b-52k/` の全 `.safetensors` に `NaN` / `Inf` が `0` 個 |
| **Gate 3** | プライバシー & ベンチマーク・ゼロリーク | カートリッジ内全 `.json` とレシピに LAN IP・OS ユーザー名・簡体字・ベンチ予約語が `0` ヒット |
| **Gate 4** | 実機 NPU マウント・応答・アンマウント実証 | `:18080` 常駐デーモン（または `ek_cli.py chat --core-profile balanced --ov-device NPU`）でマウント成功、目標文体/知識想起を確認、不要時アンマウント正常復帰 |
| **Gate 5** | Layer-0 カーネル不変性 | `git diff -- poc/ek_core/` の出力が `0 bytes` |
| **Gate 6** | 上位サービス死活確認 | `--backend b70-ssh` 実行時、出力 JSON 内の `:8080` リストア結果が HTTP `200 OK` |

### ワンライナー自動監査コマンド（Gate 1 / 2 / 3 / 5 一括検証）
```powershell
poc\.venv\Scripts\python.exe -c "import sys, json, pathlib, subprocess; sys.path.insert(0,'poc'); import numpy as np; from safetensors.numpy import load_file; from scripts.mod_studio import verify_studio_pure_data_strict, _PRIVATE_IP_RE, _WIN_USER_PATH_RE; p=pathlib.Path('runtime/mods_shelf/<slug>.aimod'); sec=verify_studio_pure_data_strict(p); assert not list(p.rglob('*-wal')) and not list(p.rglob('*-shm')); txt=(p/'manifest.json').read_text(encoding='utf-8'); assert not _PRIVATE_IP_RE.search(txt) and not _WIN_USER_PATH_RE.search(txt); mf=json.loads(txt); fams=(mf.get('components',{}).get('sidecar_lora') or {}).get('supported_core_families',[]); [ [ (lambda a: [(_ for _ in ()).throw(AssertionError('non-finite')) for v in a.values() if not np.all(np.isfinite(v))])(load_file(str(p/'adapters'/f/fn))) for fn in ('peft_lora.safetensors','sidecar_lora.safetensors','persona_cvec.safetensors') ] for f in fams ]; assert len(subprocess.check_output(['git','diff','--','poc/ek_core/']))==0; print('AUDIT_OK:', sec['file_count'], 'files, families=', fams)"
```

---

## 7. MCP ブリッジ経由での自律操作リファレンス（`ek_cli.py mcp`）

エージェント自身が `engram-kernel-ai` の MCP サーバーに接続している場合、以下の 6 ツールで稼働中カーネルを直接制御できる。

| MCP ツール名 | 主用途 | 主な引数 |
| :--- | :--- | :--- |
| `ek_status` | 現在稼働中のコア、マウント中 Mod、LoRA 状態、本棚統計の確認 | なし |
| `ek_triage_query` | 上位クラウド消費前のローカル NPU 一次相談・記憶照会 | `query`, `allow_upstream` (`false` で完全ローカル限定照会) |
| `ek_ask` | 指定プロンプトでの NPU 応答生成＆`ek_meta`（採用アクション・Mod 情報）取得 | `prompt`, `system_prompt` (任意) |
| `ek_compile_mod` | ローカルフォルダから知識 `.aimod` を即時コンパイル | `input_paths`, `out_dir`, `mod_id`, `display_name`, `override_mode`, `mount` |
| `ek_mount_mod` | 鍛造完了した `.aimod` を `< 5 ms` でホットマウント | `path`, `activate` (`true`) |
| `ek_switch_profile` | ルーティングプロファイル（`gaming`, `dev_lan`, `cloud_max`）や Load Order の切替 | `profile`, `persona`, `load_order` |

---

## 8. 失敗時の自律リカバリ判断表

| 発生事象 / エラー | 原因 | エージェントの自律対処手順 |
| :--- | :--- | :--- |
| `fact_token_dropped:<TOK>` | `verified_facts` 内の数値・型番が `assistant_target` から欠落 | 該当シードの `assistant_target` と `assistant_neutral_contrast` に `<TOK>` を完全一致で補完し再検証 |
| `simplified_cn` | 教師モデル拡張またはシードに簡体字専用漢字が混入 | シード文中の簡体字を日本の常用漢字へ修正（教師拡張分は自動フィルタで除外済み） |
| `bench_token_leak` / `bench_5gram_overlap` | `EK-Bench-Mini` 等の評価問題と語彙が重複 | 架空製品名や質問文を全く別の独自ドメイン名称へ変更 |
| 実機スモークで口調が弱い | `default_alpha` が低すぎる、または `opening_anchors` が多様すぎて分散 | `manifest.json` の `sidecar_lora.default_alpha` を `+0.10`（上限 `0.90`）へ引き上げて再マウント（再学習不要） |
| 実機スモークで数値誤り・反復が出る | `default_alpha` または 2-Slot 合計 `alpha` が過大 | `manifest.json` の `default_alpha` を `0.55〜0.65`、`persona_cvec.weight` を `0.04` へ下げて再マウント（再学習不要） |
