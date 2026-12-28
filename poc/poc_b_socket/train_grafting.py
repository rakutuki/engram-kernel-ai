"""Socket Grafting Training Loop & Orthogonal 256d TinyEnc Projector (PoC-B).

Stage-1 Track B Verified Upgrades integrated:
- Permanent backbone.eval() mode (never toggles frozen HF v5 backbone into .train(),
  avoiding per-step kernel re-initialization & HF Hub checks).
- Built-in Two-Phase Grafting Schedule (`warmup_steps` + `pos_gate_margin`):
    * Phase 1 (step <= warmup_steps): freezes bilinear gate open so W_proj &
      TinyEncProjector learn useful recall representations without Dead-Gate Collapse.
    * Phase 2 (step > warmup_steps): unfreezes bilinear cosine gate and jointly
      optimizes LM loss + positive survival margin ReLU(m - pos_gate) + distractor
      gate-closing penalty.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .socket_hook import D_ENGRAM, EngramKernelGraft


def ste_int8_quantize(vec: torch.Tensor) -> torch.Tensor:
    """Straight-Through Estimator simulating .egm per-slot symmetric INT8 + FP16 scale."""
    max_abs = vec.detach().abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)
    scale = (max_abs / 127.0).to(torch.float16).to(vec.dtype).clamp(min=1e-6)
    q = torch.clamp(torch.round(vec / scale), -127.0, 127.0)
    deq = q * scale
    return vec + (deq - vec).detach()


class TinyEncProjector(nn.Module):
    """Projects (anchor_repr, context_repr) into canonical 256d [Lex(128) || Rel(128)].

    Includes persistent All-but-the-Top anisotropy centering buffers (`anchor_mean`,
    `context_mean`, `has_centering_stats`) so saved `.safetensors` / `state_dict`
    weights carry training-set mean centering automatically for zero-shot `.egm` builds.
    """

    def __init__(self, d_enc: int, d_engram: int = D_ENGRAM) -> None:
        super().__init__()
        if d_engram != 256:
            raise ValueError("ABI v0.1 requires d_engram == 256")
        self.d_enc = int(d_enc)
        half = d_engram // 2
        self.lex_head = nn.Sequential(
            nn.Linear(d_enc * 2, d_enc),
            nn.SiLU(),
            nn.Linear(d_enc, half),
        )
        self.rel_head = nn.Sequential(
            nn.Linear(d_enc * 2, d_enc),
            nn.SiLU(),
            nn.Linear(d_enc, half),
        )
        self.register_buffer("anchor_mean", torch.zeros(1, self.d_enc, dtype=torch.float32))
        self.register_buffer("context_mean", torch.zeros(1, self.d_enc, dtype=torch.float32))
        self.register_buffer("has_centering_stats", torch.tensor(False, dtype=torch.bool))

    @torch.no_grad()
    def fit_centering_stats(
        self,
        raw_anchor_feats: torch.Tensor,
        raw_context_feats: torch.Tensor,
    ) -> None:
        """Fit All-but-the-Top mean centering vectors strictly from training features."""
        dev = self.anchor_mean.device
        self.anchor_mean.copy_(raw_anchor_feats.detach().float().mean(dim=0, keepdim=True).to(dev))
        self.context_mean.copy_(raw_context_feats.detach().float().mean(dim=0, keepdim=True).to(dev))
        self.has_centering_stats.fill_(True)

    def center_and_normalize(
        self,
        anchor_feat: torch.Tensor,
        context_feat: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Subtract stored training mean vectors and L2-normalize when centering is active."""
        if not bool(self.has_centering_stats.item()):
            return anchor_feat, context_feat
        a_mean = self.anchor_mean.to(device=anchor_feat.device, dtype=anchor_feat.dtype)
        c_mean = self.context_mean.to(device=context_feat.device, dtype=context_feat.dtype)
        a_out = F.normalize(anchor_feat - a_mean, p=2, dim=-1)
        c_out = F.normalize(context_feat - c_mean, p=2, dim=-1)
        return a_out, c_out

    def encode_to_256d(
        self,
        anchor_feat: torch.Tensor,
        context_feat: torch.Tensor,
        simulate_int8: bool = True,
        apply_centering: bool = True,
    ) -> torch.Tensor:
        if apply_centering and bool(self.has_centering_stats.item()):
            anchor_feat, context_feat = self.center_and_normalize(anchor_feat, context_feat)
        paired = torch.cat([anchor_feat, context_feat], dim=-1)
        z_lex = F.normalize(self.lex_head(paired), p=2, dim=-1) * (1.0 / math.sqrt(2.0))
        z_rel = F.normalize(self.rel_head(paired), p=2, dim=-1) * (1.0 / math.sqrt(2.0))
        z = torch.cat([z_lex, z_rel], dim=-1)
        if simulate_int8:
            z = ste_int8_quantize(z)
        return z


@dataclass(frozen=True)
class GraftStepMetrics:
    step: int
    in_warmup: bool
    total_loss: float
    lm_loss: float
    null_gate_loss: float
    pos_gate_mean: float
    neg_gate_mean: float


class SocketGraftTrainer:
    """Episodic Two-Phase Socket Grafting optimizer with strict frozen-backbone enforcement."""

    def __init__(
        self,
        graft: EngramKernelGraft,
        projector: TinyEncProjector,
        lr: float = 3e-3,
        weight_decay: float = 1e-4,
        null_gate_penalty: float = 2.5,
        warmup_steps: int = 0,
        pos_gate_margin: float = 0.55,
        pos_margin_weight: float = 1.5,
    ) -> None:
        self.graft = graft
        self.projector = projector
        self.null_gate_penalty = float(null_gate_penalty)
        self.warmup_steps = int(warmup_steps)
        self.pos_gate_margin = float(pos_gate_margin)
        self.pos_margin_weight = float(pos_margin_weight)
        self.step_count: int = 0

        leaked = [n for n, p in self.graft.backbone.named_parameters() if p.requires_grad]
        if leaked:
            raise RuntimeError(f"Backbone freeze violation! Trainable base params found: {leaked[:5]}")

        # Permanently lock frozen backbone in .eval() mode
        self.graft.backbone.eval()

        self._gate_params: list[nn.Parameter] = [
            p
            for sock in (self.graft.hook1_socket, self.graft.hook2_socket)
            for name, p in sock.named_parameters()
            if name.startswith("gate_")
        ]
        self.trainable_params = self.graft.trainable_socket_parameters() + list(self.projector.parameters())
        use_foreach = any(p.device.type != "cpu" for p in self.trainable_params)
        self.optimizer = torch.optim.AdamW(
            self.trainable_params, lr=lr, weight_decay=weight_decay, foreach=use_foreach
        )

    def _set_socket_only_train(self, mode: bool) -> None:
        """Toggle training mode ONLY on external socket modules, keeping backbone in .eval()."""
        self.graft.training = mode
        self.graft.hook1_socket.train(mode)
        self.graft.hook2_socket.train(mode)
        self.projector.train(mode)

    def count_trainable_parameters(self) -> int:
        return sum(p.numel() for p in self.trainable_params)

    def train_step(
        self,
        input_ids: torch.Tensor,
        target_ids: torch.Tensor,
        inject_pos_mask: torch.Tensor,
        anchor_feat: torch.Tensor,
        context_feat: torch.Tensor,
        distractor_feat: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
    ) -> GraftStepMetrics:
        """Run one positive (+ Phase-2 distractor & survival margin) grafting update step."""
        self.step_count += 1
        in_warmup = self.step_count <= self.warmup_steps
        for gp in self._gate_params:
            gp.requires_grad_(not in_warmup)

        self._set_socket_only_train(True)
        self.optimizer.zero_grad(set_to_none=True)

        bsz, seq_len = input_ids.shape
        device = input_ids.device
        fwd_kwargs = {"attention_mask": attention_mask} if attention_mask is not None else {}

        # 1. Positive pass: inject true 256d memory vector at anchor positions
        z_pos = self.projector.encode_to_256d(anchor_feat, context_feat, simulate_int8=True)
        pos_mask_3d = inject_pos_mask.unsqueeze(-1).to(z_pos.dtype)
        engram_stream = pos_mask_3d * z_pos.unsqueeze(1)
        zero_mask = ~inject_pos_mask

        out = self.graft(input_ids=input_ids, engram_vecs=engram_stream, zero_mask=zero_mask, **fwd_kwargs)
        logits = out.logits if hasattr(out, "logits") else out
        lm_loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), target_ids.reshape(-1), ignore_index=-100)

        pos_gates = []
        for g in (self.graft.last_hook1_gate, self.graft.last_hook2_gate):
            if g is not None:
                active_vals = g.squeeze(-1)[inject_pos_mask]
                if active_vals.numel() > 0:
                    pos_gates.append(active_vals.mean())
        pos_gate_tensor = torch.stack(pos_gates).mean() if pos_gates else torch.tensor(0.0, device=device)
        pos_gate_mean = float(pos_gate_tensor.detach().item())

        # 2. Phase-2 Distractor pass & positive survival margin
        null_loss = torch.tensor(0.0, device=device)
        pos_margin_loss = torch.tensor(0.0, device=device)
        neg_gate_mean = 0.0

        if not in_warmup:
            if self.pos_margin_weight > 0.0:
                pos_margin_loss = F.relu(self.pos_gate_margin - pos_gate_tensor)

            if distractor_feat is not None:
                z_neg = self.projector.encode_to_256d(
                    anchor_feat.roll(shifts=1, dims=0),
                    distractor_feat,
                    simulate_int8=True,
                )
                neg_stream = pos_mask_3d * z_neg.unsqueeze(1)
                _ = self.graft(input_ids=input_ids, engram_vecs=neg_stream, zero_mask=zero_mask, **fwd_kwargs)

                neg_penalties = []
                for g in (self.graft.last_hook1_gate, self.graft.last_hook2_gate):
                    if g is not None:
                        neg_vals = g.squeeze(-1)[inject_pos_mask]
                        if neg_vals.numel() > 0:
                            neg_penalties.append((neg_vals ** 2).mean())
                if neg_penalties:
                    null_loss = torch.stack(neg_penalties).mean()
                    neg_gate_mean = float(
                        torch.cat(
                            [
                                g.squeeze(-1)[inject_pos_mask].detach()
                                for g in (self.graft.last_hook1_gate, self.graft.last_hook2_gate)
                                if g is not None
                            ]
                        )
                        .mean()
                        .item()
                    )

        total_loss = lm_loss + self.pos_margin_weight * pos_margin_loss + self.null_gate_penalty * null_loss
        total_loss.backward()

        # Restore requires_grad=True on gate params so external inspections always see full socket param set
        if in_warmup:
            for gp in self._gate_params:
                gp.requires_grad_(True)

        torch.nn.utils.clip_grad_norm_(self.trainable_params, max_norm=1.0)
        self.optimizer.step()

        return GraftStepMetrics(
            step=self.step_count,
            in_warmup=in_warmup,
            total_loss=float(total_loss.item()),
            lm_loss=float(lm_loss.item()),
            null_gate_loss=float(null_loss.item()),
            pos_gate_mean=pos_gate_mean,
            neg_gate_mean=neg_gate_mean,
        )
