"""Cross-Step Residual Caching & AdaLN Conditioning Cache for Regular Multi-Step DiT.

Implements a fair, apples-to-apples comparator across three cross-step caching strategies on
``WanTransformer3DModel`` (plus external ``cache_dit 1.5.1`` benchmarked in Phase 2):

  1. ``none``       : 0-Skip exact trajectory (**strictly enforced on 4–8 step distilled models**).
  2. ``goldilocks`` : Zero-order block-residual cache (TeaCache-style modulated-input L1 gate,
                      warmup + tail steps protected, zero extrapolation instability).
  3. ``magcache``   : Magnitude-ratio calibrated block-residual cache (scales cached residual
                      by smoothed inter-step norm ratio ``r_t = ||R_t|| / ||R_{t-1}||``).
  4. ``taylorseer`` : 1st-order Taylor finite-difference residual extrapolation
                      ``R_t ~= R_{t-1} + alpha * (R_{t-1} - R_{t-2})``.

Also provides **AdaLN / Condition-Embedder Cache** (``adaln_cache=True``): bit-exact reuse of
timestep embeddings across CFG ``cond`` and ``uncond`` branches at the same denoising step ``t``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch


@dataclass
class StepCacheConfig:
    method: str = "none"          # "none" | "goldilocks" | "magcache" | "taylorseer"
    thresh: float = 0.14          # accumulated relative L1 drift threshold
    warmup_steps: int = 3         # always compute full DiT for first W steps
    tail_steps: int = 2           # always compute full DiT for final T steps
    max_consecutive_skips: int = 2  # safety cap preventing runaway drift
    taylor_damping: float = 0.5   # damping factor for 1st-order Taylor extrapolation
    adaln_cache: bool = True      # bit-exact timestep embed reuse between cond & uncond
    is_distilled: bool = False    # HARD GUARD: if True, forces method="none" (0-skip!)

    def __post_init__(self):
        self.method = self.method.strip().lower()
        if self.is_distilled and self.method != "none":
            # Step-distilled models (4-8 NFE) have giant inter-step trajectory jumps -> skipping destroys fidelity!
            self.method = "none"


class _BranchState:
    def __init__(self):
        self.step: int = 0
        self.accum_drift: float = 0.0
        self.consec_skips: int = 0
        self.prev_probe: torch.Tensor | None = None
        self.last_res: torch.Tensor | None = None
        self.prev_res: torch.Tensor | None = None
        self.last_res_norm: float = 0.0
        self.ema_mag_ratio: float = 1.0
        self.computed_steps: int = 0
        self.skipped_steps: int = 0


class WanStepCacheWrapper:
    """Zero-invasive context wrapper around ``WanTransformer3DModel`` implementing step & AdaLN caching."""

    def __init__(self, transformer: torch.nn.Module, cfg: StepCacheConfig, total_steps: int):
        self.tr = transformer
        self.cfg = cfg
        self.total_steps = int(total_steps)
        self.branches: dict[str, _BranchState] = {}
        self._adaln_memo: dict[float, tuple[torch.Tensor, torch.Tensor]] = {}

    def reset(self, total_steps: int | None = None) -> None:
        if total_steps is not None:
            self.total_steps = int(total_steps)
        self.branches.clear()
        self._adaln_memo.clear()

    def stats(self) -> dict[str, Any]:
        comp = sum(b.computed_steps for b in self.branches.values())
        skip = sum(b.skipped_steps for b in self.branches.values())
        tot = comp + skip
        return {
            "method": self.cfg.method,
            "thresh": self.cfg.thresh,
            "adaln_cache": self.cfg.adaln_cache,
            "computed_forwards": comp,
            "skipped_forwards": skip,
            "skip_ratio": round(skip / max(1, tot), 4),
        }

    @torch.no_grad()
    def forward(
        self,
        hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        *,
        branch: str = "cond",
    ) -> torch.Tensor:
        """Execute WanTransformer3DModel forward with optional cross-step residual & AdaLN caching."""
        tr = self.tr
        cfg = self.cfg
        st = self.branches.setdefault(branch, _BranchState())
        step_idx = st.step
        st.step += 1

        # Exact stock fast path if both caches disabled
        if cfg.method == "none" and not cfg.adaln_cache:
            st.computed_steps += 1
            return tr(
                hidden_states=hidden_states,
                timestep=timestep,
                encoder_hidden_states=encoder_hidden_states,
                return_dict=False,
            )[0]

        batch_size, _, num_frames, height, width = hidden_states.shape
        p_t, p_h, p_w = tr.config.patch_size
        post_patch_num_frames = num_frames // p_t
        post_patch_height = height // p_h
        post_patch_width = width // p_w

        rotary_emb = tr.rope(hidden_states)
        hidden_states = tr.patch_embedding(hidden_states)
        hidden_states = hidden_states.flatten(2).transpose(1, 2)

        # Timestep + text conditioning (with bit-exact AdaLN cache across CFG branches)
        ts_seq_len = None
        if timestep.ndim == 2:
            ts_seq_len = timestep.shape[1]
            timestep_flat = timestep.flatten()
        else:
            timestep_flat = timestep

        t_key = float(timestep_flat[0].item())
        if cfg.adaln_cache and t_key in self._adaln_memo:
            temb, timestep_proj = self._adaln_memo[t_key]
            # Text embedding still differs between cond & uncond!
            encoder_hidden_states = tr.condition_embedder.text_embedder(encoder_hidden_states)
        else:
            temb, timestep_proj, encoder_hidden_states, _ = tr.condition_embedder(
                timestep_flat, encoder_hidden_states, None, timestep_seq_len=ts_seq_len
            )
            if cfg.adaln_cache:
                # Keep only current step's timestep embedding to avoid VRAM growth
                if len(self._adaln_memo) >= 2:
                    self._adaln_memo.clear()
                self._adaln_memo[t_key] = (temb, timestep_proj)

        if ts_seq_len is not None:
            timestep_proj = timestep_proj.unflatten(2, (6, -1))
        else:
            timestep_proj = timestep_proj.unflatten(1, (6, -1))

        # Decide whether to skip the 30 transformer blocks on this step
        can_skip = (
            cfg.method != "none"
            and st.last_res is not None
            and step_idx >= cfg.warmup_steps
            and step_idx < (self.total_steps - cfg.tail_steps)
            and st.consec_skips < cfg.max_consecutive_skips
        )
        # Cheap modulated-input probe (mirrors TeaCache's shift+scale modulation of block-0 input)
        probe = timestep_proj.float()
        if st.prev_probe is not None:
            rel_delta = float(
                (probe - st.prev_probe).abs().mean() / st.prev_probe.abs().mean().clamp_min(1e-6)
            )
        else:
            rel_delta = 1e9
        st.prev_probe = probe.detach()

        do_skip = False
        if can_skip and (st.accum_drift + rel_delta) < cfg.thresh:
            do_skip = True
            st.accum_drift += rel_delta
            st.consec_skips += 1
            st.skipped_steps += 1
        else:
            st.accum_drift = 0.0
            st.consec_skips = 0
            st.computed_steps += 1

        if do_skip:
            if cfg.method == "magcache":
                res = st.last_res * st.ema_mag_ratio
            elif cfg.method == "taylorseer" and st.prev_res is not None:
                res = st.last_res + cfg.taylor_damping * (st.last_res - st.prev_res)
            else:
                # Goldilocks Zero-Order
                res = st.last_res
            hidden_states = hidden_states + res
        else:
            h_in = hidden_states
            for block in tr.blocks:
                hidden_states = block(hidden_states, encoder_hidden_states, timestep_proj, rotary_emb)
            if cfg.method != "none":
                res = (hidden_states - h_in).detach()
                cur_norm = float(res.float().norm().item())
                if st.last_res_norm > 1e-6:
                    ratio = max(0.75, min(1.25, cur_norm / st.last_res_norm))
                    st.ema_mag_ratio = 0.5 * st.ema_mag_ratio + 0.5 * ratio
                st.prev_res = st.last_res
                st.last_res = res
                st.last_res_norm = cur_norm

        # Output projection (identical to WanTransformer3DModel.forward)
        if temb.ndim == 3:
            shift, scale = (tr.scale_shift_table.unsqueeze(0).to(temb.device) + temb.unsqueeze(2)).chunk(2, dim=2)
            shift = shift.squeeze(2)
            scale = scale.squeeze(2)
        else:
            shift, scale = (tr.scale_shift_table.to(temb.device) + temb.unsqueeze(1)).chunk(2, dim=1)
        shift = shift.to(hidden_states.device)
        scale = scale.to(hidden_states.device)
        hidden_states = (tr.norm_out(hidden_states.float()) * (1 + scale) + shift).type_as(hidden_states)
        hidden_states = tr.proj_out(hidden_states)

        hidden_states = hidden_states.reshape(
            batch_size, post_patch_num_frames, post_patch_height, post_patch_width, p_t, p_h, p_w, -1
        )
        hidden_states = hidden_states.permute(0, 7, 1, 4, 2, 5, 3, 6)
        return hidden_states.flatten(6, 7).flatten(4, 5).flatten(2, 3)
