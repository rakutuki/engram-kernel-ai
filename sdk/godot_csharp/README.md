# engram-kernel-ai Godot 4 (.NET 8 / C# 12) クライアント SDK

重い 3D ゲームの裏で **GPU 負荷 0%（NPU 物理分離）** のまま常駐する `engram-kernel-ai` マイクロデーモン（`ek_cli.py serve`）を、Godot 4 (.NET / C#) プロジェクトから非同期で即利用できる **単一ファイル・外部 NuGet 依存ゼロ** のクライアント SDK です。

## 特徴
- **単一ファイル完結**: [`EngramKernelClient.cs`](./EngramKernelClient.cs) を 1 つプロジェクトへコピーするだけで即動作します（外部 NuGet パッケージ不要・`System.Net.Http` と `System.Text.Json` のみ使用）。
- **描画スレッド非ブロッキング**: 内部の非同期通信はすべて `ConfigureAwait(false)` を付与しており、Godot 4 のメイン描画スレッドでのデッドロックやフレーム落ちを防ぎます。
- **型安全な API ＆ セキュリティ例外**: OpenAI 互換チャット応答に加えて `ek_meta`（`Action`, `FsmSteps`, `L1EngramHits`, `L2ChunksUsed`, `TtftMs`, `ThroughputTokS` 等）を構造化取得でき、不正な実行可能バイナリ混入 Mod に対する HTTP `403`（`mod_security_violation`）は `EngramKernelApiException` として捕捉できます。

## 1. 常駐 NPU マイクロデーモンの起動

ワークスペース直下で、Champion 2K NPU モデル（`qwen3-1.7b-int4-awq-ov`）を用いた常駐デーモンを起動します（既定エンドポイント: `http://127.0.0.1:18080`）。

```powershell
poc\.venv\Scripts\python.exe poc\ek_cli.py serve `
  --ov-model poc\.cache\ov_models\qwen3-1.7b-int4-awq-ov `
  --ov-device NPU `
  --profile gaming `
  --host 127.0.0.1 `
  --port 18080
```

## 2. Godot 4 (.NET 8) プロジェクトへの導入

1. `sdk/godot_csharp/EngramKernelClient.cs` を Godot 4 C# プロジェクトの任意のフォルダ（例: `Scripts/AI/EngramKernelClient.cs`）へコピーします。
2. `using EngramKernel.Client;` を追加し、ゲームシーンや NPC ノードから非同期メソッドを呼び出します。

## 3. 最小サンプルコード（シーン／NPC 切替 ＆ `< 2 ms` ホットスワップ）

```csharp
using System;
using System.Threading;
using System.Threading.Tasks;
using Godot;
using EngramKernel.Client;

public partial class TacticalNpcBridge : Node
{
    private readonly EngramKernelClient _kernel = new("http://127.0.0.1:18080");
    private readonly CancellationTokenSource _cts = new();

    public override void _Ready()
    {
        // メインスレッドをブロックせずに NPU デーモン確認と初期 Mod マウントを実行
        _ = InitializeAndAskAsync(_cts.Token);
    }

    private async Task InitializeAndAskAsync(CancellationToken ct)
    {
        try
        {
            KernelStatusResponse status = await _kernel.GetStatusAsync(ct);
            GD.Print($"[EK] Connected: device={status.Device}, privateRAM={status.PrivateMb:F1} MB");

            // シーン遷移に合わせてドメイン知識 .aimod を動的マウント
            ModMountResponse mounted = await _kernel.MountModAsync(
                @"C:\path\to\world_lore.aimod",
                activate: true,
                ct: ct);
            GD.Print($"[EK] Mounted {mounted.ModId} in {mounted.SwitchElapsedMs:F2} ms");

            // NPC や状況に合わせて < 2 ms でプロファイル／口調をホットスイッチ
            ProfileSwitchResponse swapped = await _kernel.SwitchProfileAsync(
                profile: "gaming",
                persona: "concise_tech_ja",
                ct: ct);
            GD.Print($"[EK] Hot-swapped persona={swapped.Persona} in {swapped.SwitchElapsedMs:F2} ms");

            // NPU 常駐コアへ質問（モデル再ロード 0 ms）
            KernelChatResponse reply = await _kernel.ChatAsync(
                userPrompt: "現在のエリアの戦術ギミックと推奨装備を教えて。",
                ct: ct);

            // UI 更新は Godot メインスレッドへ戻して安全に反映
            Callable.From(() => OnNpcReplyReady(reply)).CallDeferred();
        }
        catch (EngramKernelApiException ex)
        {
            GD.PushError($"[EK] API rejected request (HTTP {ex.StatusCode}, {ex.ErrorCode}): {ex.Message}");
        }
        catch (OperationCanceledException)
        {
            // シーン終了時の正常キャンセル
        }
    }

    private void OnNpcReplyReady(KernelChatResponse reply)
    {
        GD.Print($"[NPC | L1={reply.L1EngramHits} | {reply.ThroughputTokS:F1} tok/s] {reply.Content}");
    }

    public override void _ExitTree()
    {
        _cts.Cancel();
        _cts.Dispose();
        _kernel.Dispose();
    }
}
```

## 4. 提供 API 一覧（`v0.15.0` SDK v1 拡張・後方互換維持）

| メソッド | HTTP エンドポイント | 主な用途 |
| :--- | :--- | :--- |
| `GetHealthAsync(ct)` / `VerifyStartupNonceAsync(nonce, ct)` | `GET /health` | `:18080` / `:18088` 起動オーナー確認（`service_id` & `--startup-nonce` ハンドシェイク） |
| `GetStatusAsync(ct)` | `GET /v1/status` | NPU デバイス名・装着中 Mod・プロファイル・RAM・累計ターン数取得 |
| `ChatAsync(userPrompt, ...)` / `ChatAsync(KernelChatOptions, ct)` | `POST /v1/chat/completions` | OpenAI 互換チャット＋`X-Engram-Priority`/`X-Engram-NPC-ID`・`roleplay_world` メタデータ（`MoodTag`, `DialogueSource`, `DialogueBankMode`）・Track C 非同期投入 |
| `StreamHudEventsAsync(replay, maxEvents, timeoutSec, ct)` | `GET /v1/hud/events` | 50 Hz 口パク SSE（`rms_envelope_50hz`, `viseme_peaks`）＆ Track C ジョブカード購読 |
| `SubmitJobAsync` / `ListJobsAsync` / `GetJobAsync` / `CancelJobAsync` / `WaitForJobAsync` | `/v1/jobs/*` | Track C 非同期デュアルブレイン・ジョブチケット管理 |
| `UpdateTurnTakingStateAsync` / `GetReadyNotificationsAsync` | `/v1/jobs/turn_taking`, `/v1/jobs/ready_notifications` | VAD / TTS / `strict_silence` Turn-Taking Gate 制御＆完了通知取得 |
| `SwitchProfileAsync(profile, persona, loadOrder, ct)` | `POST /v1/mods/profile` | `< 5 ms` プロファイル・口調・Mod ロードオーダー切替 |
| `MountModAsync(modPath, activate, ct)` | `POST /v1/mods/mount` | `.aimod` 動的マウント（不正バイナリ混入時は `EngramKernelApiException` HTTP `403`） |
| `UnmountModAsync(modId, ct)` | `POST /v1/mods/unmount` | 指定 Mod または全 Mod（`"*"`）の動的アンマウント |
| `IntrospectModsAsync(modId, includeShelf, ct)` | `GET /v1/mods/introspect` | 純粋データ `.aimod` カートリッジ構造・コンポーネント内省 |
