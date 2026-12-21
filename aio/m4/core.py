"""Core pure-neural architecture for AIO M.4 (`DirectPolicy`).

Direct history-conditioned multi-variable industrial controller:
  - Temporal Transformer over causal `(W // P)` patches per channel (shared weights,
    CV/MV role embedding + `log(dt)` clock embedding).
  - Spatial/Channel Transformer across all `C + M` channels (strictly permutation-equivariant
    under `S_C x S_M`, ZERO absolute channel index embeddings).
  - Multi-lag historical CV-MV co-movement encoder + 3-field qualitative edge prior
    `(possible_link, signed_dir, dir_known)` + prior skip + arbitrary-`K` archive recall gate.
  - Stateless fast 5-tick readout (`act(ctx, fast)`) with `2.5 * tanh(mu / 2.5)` logits
    and exact-zero deadband decoding (`decode`).

Constitutional deployment guarantee:
  - 100% pure neural network. ZERO PID/MPC/Smith/QP formulas, ZERO value/world decoders,
    ZERO references to simulator internals (`ProcessBatch`, `SimState`, `ExternalPlantSpec`).
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, Union

import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

# Last dimension of each instrument record, in common coordinates. Time proceeds to the right:
#   0: level (PV or last accepted u)
#   1: valid (0/1)
#   2: age in seconds (>= 0)
#   3: reference (CV) or previous requested fraction (MV)
#   4: (accepted - achieved) in units of full half-span (MV), 0 for CV
#   5: readback-valid (0/1)
#   6: directional saturation (-1/0/+1)
#   7: ack / confirmation (0/1)
#   8: write authority (0/1)
#   9: execution role (0=CV, 0.5=cascade inner SP, 1.0=direct valve)
F_REC: int = 10

# Static per-channel specification fields (`F_SPEC = 6`, legacy v4.0-v4.3):
#   CV: lo, hi, tolerance, weight, zone (0/1), linear economic price
#   MV: lo, hi, nominal stroke, movement weight, reserved=0, linear economic price
# Opt-in versioned work-order schema (`F_SPEC_V2 = 7` when `M4Config.work_order_input=True`, #486):
#   col 6: strict_band (0.0=soft_tradeoff, 1.0=strict_delivery immediate in-band compliance from t=0;
#          strictly separate from col 5 linear economic price; no future deadline/due-date field).
# Opt-in one-sided work-order schema (`F_SPEC_V3 = 9` when `M4Config.bound_active_input=True`, #508):
#   col 7: lo_active (+1.0=active lower limit, -1.0=explicitly unbounded lower, 0.0=unknown or MV)
#   col 8: hi_active (+1.0=active upper limit, -1.0=explicitly unbounded upper, 0.0=unknown or MV)
#          Under coordinate sign-flip (y -> -y), lo_active and hi_active swap symmetrically.
F_SPEC: int = 6
F_SPEC_V2: int = 7
F_SPEC_V3: int = 9

# Edge prior fields `prior[..., 0:3]`: (possible_link, signed_dir, dir_known).
# Valid encodings:
#   [1, +1, 1] known positive edge
#   [1, -1, 1] known negative edge
#   [1,  0, 0] unknown link / direction
#   [0,  0, 1] confirmed no direct link

# Named model tiers: (width D, temporal blocks, channel blocks, attention heads).
SIZES: dict[str, tuple[int, int, int, int]] = {
    "tiny": (48, 1, 1, 3),
    "pilot": (128, 2, 2, 4),
    "small": (256, 3, 3, 4),
    "base": (448, 4, 4, 7),
    "large": (640, 6, 6, 10),
    "xl": (896, 8, 8, 14),
}

_LAG_LADDER: tuple[int, ...] = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512)
ARCHIVE_ORDERS: tuple[str, ...] = ("none", "last", "age_gate", "age_scan")
CROSS_LOOP_MODES: tuple[str, ...] = ("none", "context_hop", "act_hop")


@dataclass(frozen=True)
class M4Config:
    """Immutable architectural and inference-cadence configuration for AIO M.4."""

    size: str = "small"
    window: int = 128
    patch: int = 8
    refresh: int = 8
    fast: int = 5
    deadband: float = 0.10
    archive: int = 1
    r_dim: Optional[int] = None
    grad_ckpt: bool = False
    dv_fast_path: bool = False
    archive_order: str = "none"
    cross_loop: str = "none"
    work_order_input: bool = False
    bound_active_input: bool = False
    rel_cv_encode: bool = False

    def __post_init__(self) -> None:
        if self.size not in SIZES:
            raise ValueError(f"Unsupported size={self.size!r}; expected one of {tuple(SIZES)}")
        for name in ("window", "patch", "refresh", "fast", "archive"):
            val = getattr(self, name)
            if not isinstance(val, int) or isinstance(val, bool):
                raise ValueError(f"{name} must be an int, got {val!r}")
        if self.r_dim is not None:
            if not isinstance(self.r_dim, int) or isinstance(self.r_dim, bool) or self.r_dim < 1:
                raise ValueError(f"r_dim must be None or a positive int, got {self.r_dim!r}")
        if not isinstance(self.grad_ckpt, bool):
            raise ValueError(f"grad_ckpt must be a bool, got {self.grad_ckpt!r}")
        if not isinstance(self.dv_fast_path, bool):
            raise ValueError(f"dv_fast_path must be a bool, got {self.dv_fast_path!r}")
        if not isinstance(self.archive_order, str) or self.archive_order not in ARCHIVE_ORDERS:
            raise ValueError(
                f"archive_order must be one of {ARCHIVE_ORDERS}, got {self.archive_order!r}"
            )
        if not isinstance(self.cross_loop, str) or self.cross_loop not in CROSS_LOOP_MODES:
            raise ValueError(
                f"cross_loop must be one of {CROSS_LOOP_MODES}, got {self.cross_loop!r}"
            )
        if not isinstance(self.work_order_input, bool):
            raise ValueError(f"work_order_input must be a bool, got {self.work_order_input!r}")
        if not isinstance(self.bound_active_input, bool):
            raise ValueError(f"bound_active_input must be a bool, got {self.bound_active_input!r}")
        if not isinstance(self.rel_cv_encode, bool):
            raise ValueError(f"rel_cv_encode must be a bool, got {self.rel_cv_encode!r}")
        if not (
            math.isfinite(self.deadband)
            and 0.0 <= self.deadband < 0.8
            and self.archive >= 0
            and self.window >= 16
            and self.patch > 0
            and self.window % self.patch == 0
            and 0 < self.fast <= self.window
            and self.refresh >= 1
        ):
            raise ValueError(
                f"Invalid M4Config(size={self.size!r}, window={self.window}, patch={self.patch}, "
                f"refresh={self.refresh}, fast={self.fast}, deadband={self.deadband}, archive={self.archive}, "
                f"r_dim={self.r_dim!r}, grad_ckpt={self.grad_ckpt!r}, archive_order={self.archive_order!r})"
            )

    @property
    def effective_r(self) -> int:
        """Resolved edge/readout latent width `r` (`min(128, d)` when `r_dim is None`)."""
        d = SIZES[self.size][0]
        return min(128, d) if self.r_dim is None else self.r_dim

    @property
    def spec_dim(self) -> int:
        """Per-channel static spec width (`9` when `bound_active_input=True`, `7` when `work_order_input=True`, else `6`)."""
        if self.bound_active_input:
            return F_SPEC_V3
        return F_SPEC_V2 if self.work_order_input else F_SPEC

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a plain JSON-safe dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Union[Mapping[str, Any], M4Config]) -> M4Config:
        """Construct a validated `M4Config` from a dictionary or existing `M4Config`.

        Missing v4.2/v4.3/v4.4 fields (`r_dim`, `grad_ckpt`, `dv_fast_path`, `archive_order`)
        cleanly default to `(None, False, False, 'none')` for 100% backward compatibility with
        earlier checkpoints.
        """
        if isinstance(data, cls):
            return data
        if not isinstance(data, Mapping):
            raise TypeError(f"Expected Mapping or M4Config, got {type(data).__name__}")
        raw_r = data.get("r_dim", None)
        if raw_r is None:
            r_dim: Optional[int] = None
        elif isinstance(raw_r, bool):
            raise ValueError(f"r_dim must be None or a positive int, got {raw_r!r}")
        else:
            r_dim = int(raw_r)
        raw_gc = data.get("grad_ckpt", False)
        if raw_gc is None:
            grad_ckpt = False
        elif isinstance(raw_gc, bool):
            grad_ckpt = raw_gc
        else:
            raise ValueError(f"grad_ckpt must be a bool, got {raw_gc!r}")
        raw_dv = data.get("dv_fast_path", False)
        if raw_dv is None:
            dv_fast_path = False
        elif isinstance(raw_dv, bool):
            dv_fast_path = raw_dv
        else:
            raise ValueError(f"dv_fast_path must be a bool, got {raw_dv!r}")
        raw_ao = data.get("archive_order", "none")
        if raw_ao is None:
            archive_order = "none"
        elif isinstance(raw_ao, str):
            archive_order = raw_ao
        else:
            raise ValueError(f"archive_order must be a str, got {raw_ao!r}")
        raw_cl = data.get("cross_loop", "none")
        if raw_cl is None:
            cross_loop = "none"
        elif isinstance(raw_cl, str):
            cross_loop = raw_cl
        else:
            raise ValueError(f"cross_loop must be a str, got {raw_cl!r}")
        raw_wo = data.get("work_order_input", False)
        if raw_wo is None:
            work_order_input = False
        elif isinstance(raw_wo, bool):
            work_order_input = raw_wo
        else:
            raise ValueError(f"work_order_input must be a bool, got {raw_wo!r}")
        raw_ba = data.get("bound_active_input", False)
        if raw_ba is None:
            bound_active_input = False
        elif isinstance(raw_ba, bool):
            bound_active_input = raw_ba
        else:
            raise ValueError(f"bound_active_input must be a bool, got {raw_ba!r}")
        raw_rce = data.get("rel_cv_encode", False)
        if raw_rce is None:
            rel_cv_encode = False
        elif isinstance(raw_rce, bool):
            rel_cv_encode = raw_rce
        else:
            raise ValueError(f"rel_cv_encode must be a bool, got {raw_rce!r}")
        return cls(
            size=str(data.get("size", cls.size)),
            window=int(data.get("window", cls.window)),
            patch=int(data.get("patch", cls.patch)),
            refresh=int(data.get("refresh", cls.refresh)),
            fast=int(data.get("fast", cls.fast)),
            deadband=float(data.get("deadband", cls.deadband)),
            archive=int(data.get("archive", cls.archive)),
            r_dim=r_dim,
            grad_ckpt=grad_ckpt,
            dv_fast_path=dv_fast_path,
            archive_order=archive_order,
            cross_loop=cross_loop,
            work_order_input=work_order_input,
            bound_active_input=bound_active_input,
            rel_cv_encode=rel_cv_encode,
        )


class Block(nn.Module):
    """Pre-norm multi-head self-attention + 4x GELU feed-forward residual block."""

    def __init__(self, d: int, a: int) -> None:
        super().__init__()
        if d % a != 0:
            raise ValueError(f"Block width d={d} must be divisible by heads a={a}")
        self.a = a
        self.n = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, d * 3, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        self.ff = nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, 4 * d),
            nn.GELU(),
            nn.Linear(4 * d, d),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, l, d = x.shape
        q, k, v = (
            self.qkv(self.n(x))
            .view(b, l, 3, self.a, d // self.a)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        h = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, l, d)
        x = x + self.out(h)
        return x + self.ff(x)


def decode(z: torch.Tensor, deadband: float) -> torch.Tensor:
    """Map latent action score `z` to bounded move fraction in `[-1, 1]` with exact deadband zero."""
    a = z.tanh()
    return a.sign() * (a.abs() - deadband).relu() / (1.0 - deadband)


def fast_inputs(
    hist: torch.Tensor,
    spec: torch.Tensor,
    nc: int,
    *,
    spec_dim: Optional[int] = None,
) -> torch.Tensor:
    """Build strictly causal stateless fast-path features from the recent suffix + 1 predecessor.

    Args:
        hist: `(B, F + 1, C + M, F_REC)` finite as-of causal records (time proceeds to the right).
        spec: `(B, C + M, 6|7)` static channel specifications (`col 5 = price`, optional `col 6 = strict_band`).
        nc: number of CV channels `C`.
        spec_dim: optional target spec width (`6` or `7`). Zero-pads `strict_band=0.0` (`soft_tradeoff`)
            when adapting a 6-column environment to a 7-column `work_order_input=True` policy, and
            rejects non-zero `col 6` when adapting to a legacy 6-column policy (#486).

    Returns:
        `(B, C + M, F * (F_REC + 1) + spec_d)` clamped to `[-16, 16]`.
    """
    sp = spec
    if spec_dim is not None:
        sd = int(spec_dim)
        cur_sd = int(sp.shape[-1])
        valid_sds = (F_SPEC, F_SPEC_V2, F_SPEC_V3)
        if cur_sd in valid_sds and sd in valid_sds:
            if cur_sd < sd:
                sp = torch.cat((sp, torch.zeros((*sp.shape[:-1], sd - cur_sd), device=sp.device, dtype=sp.dtype)), dim=-1)
            elif cur_sd > sd:
                if bool((sp[..., sd:] != 0.0).any().item()):
                    raise ValueError(
                        f"Non-zero extended spec clause (spec[..., {sd}:]) is unsupported when spec_dim={sd} (#486/#508)"
                    )
                sp = sp[..., :sd]
        elif cur_sd != sd:
            raise ValueError(f"Expected spec last dim {sd}, got {cur_sd}")
    z = hist[:, 1:]
    val = z[..., 0]
    ok = z[..., 1]
    diff = (val - hist[:, :-1, :, 0]) * ok * hist[:, :-1, :, 1]
    err = torch.cat((z[:, :, :nc, 3] - val[:, :, :nc], z[:, :, nc:, 3]), dim=-1)
    ctx = torch.cat(
        (
            val[..., None],
            diff[..., None],
            err[..., None],
            ok[..., None],
            torch.log1p(z[..., 2:3].clamp_min(0.0)),
            z[..., 4:],
        ),
        dim=-1,
    )
    return torch.cat((ctx.transpose(1, 2).flatten(2), sp), dim=-1).clamp(-16.0, 16.0)


class DirectPolicy(nn.Module):
    """Single pure-neural direct-control actor.

    Slow temporal/channel/edge context updates every `cfg.refresh` ticks; stateless fast
    readout executes every tick. No learnable process simulator, no value network, no
    auxiliary decoders, and no absolute channel index embeddings.
    """

    def __init__(self, cfg: M4Config) -> None:
        super().__init__()
        self.cfg = cfg
        d, nt, ns, heads = SIZES[cfg.size]
        r = cfg.effective_r
        self.r = r

        self.patch = nn.Linear(cfg.patch * (F_REC + 1), d)
        self.pos = nn.Parameter(torch.randn(1, cfg.window // cfg.patch, d) * 0.03)
        self.role = nn.Parameter(torch.randn(2, d) * 0.04)
        self.clock = nn.Linear(1, d)
        self.time = nn.Sequential(*[Block(d, heads) for _ in range(nt)], nn.LayerNorm(d))
        self.space = nn.Sequential(*[Block(d, heads) for _ in range(ns)], nn.LayerNorm(d))
        self.node = nn.Linear(d, r)

        # Historical multi-lag CV-MV co-movement intervals (strictly causal).
        ends = [k for k in _LAG_LADDER if k <= cfg.window // 2]
        grid = torch.arange(1, cfg.window + 1)[None, :]
        cuts = torch.tensor([0] + ends)
        self.register_buffer("i1", (grid - cuts[:-1, None]).clamp_min(0))
        self.register_buffer("i0", (grid - cuts[1:, None]).clamp_min(0))

        self.edge = nn.Sequential(
            nn.Linear(2 * r + len(ends) + 3, r),
            nn.SiLU(),
            nn.Linear(r, r),
        )
        self.prior_skip = nn.Linear(3, r, bias=False)
        self.link = nn.Linear(r, r, bias=False)
        self.recall = nn.Linear(r, 1, bias=False)
        self.recent = nn.Parameter(torch.tensor(0.0))

        spec_d = cfg.spec_dim
        self.cv = nn.Sequential(
            nn.Linear(cfg.fast * (F_REC + 1) + spec_d, r),
            nn.SiLU(),
            nn.Linear(r, r),
        )
        self.mv = nn.Sequential(
            nn.Linear(cfg.fast * (F_REC + 1) + spec_d, r),
            nn.SiLU(),
            nn.Linear(r, r),
        )
        self.mix = nn.Sequential(nn.Linear(2 * r, r), nn.SiLU(), nn.Linear(r, r))
        self.out = nn.Sequential(nn.Linear(2 * r, r), nn.SiLU(), nn.Linear(r, 1, bias=False))

        # Shared skip connections so fast tracking-error changes are not buried under static memory.
        self.intent = nn.Linear(3, r, bias=False)
        self.read = nn.Linear(r, 1, bias=False)
        nn.init.normal_(self.read.weight, std=0.012)
        nn.init.normal_(self.out[-1].weight, std=0.008)

        # Optional narrow read-only DV feedforward fast path (#453):
        # Keeps `prior[..., 0] = 0` strictly masked on controlled CV-MV edges (`ec`, `em`) while
        # allowing read-only DV rows (`possible_link == 0`, `weight == 0`) to route fresh per-tick
        # `(val, diff, ok, log1p(age))` signals into MVs across all `refresh` arrival phases
        # with zero extra slow refreshes and zero batchmate coupling.
        if cfg.dv_fast_path:
            self.dv_edge: Optional[nn.Linear] = nn.Linear(r, r, bias=False)
            self.dv_fast: Optional[nn.Sequential] = nn.Sequential(
                nn.Linear(4, r),
                nn.SiLU(),
                nn.Linear(r, r),
            )
            nn.init.normal_(self.dv_fast[-1].weight, std=0.05)
            nn.init.zeros_(self.dv_fast[-1].bias)
        else:
            self.dv_edge = None
            self.dv_fast = None

        # Optional order- and recency-aware multi-chunk archive aggregation (#472):
        # Strictly decoupled from signal quality (`self.recall(E_i)`), preserving S_C x S_M
        # equivariance and 100% backward compatibility when `archive_order == "none"`.
        if cfg.archive_order in ("age_gate", "age_scan"):
            self.archive_age_bias: Optional[nn.Sequential] = nn.Sequential(
                nn.Linear(2, 16),
                nn.SiLU(),
                nn.Linear(16, 1),
            )
            self.archive_age_slope: Optional[nn.Parameter] = nn.Parameter(torch.tensor(-0.5))
        else:
            self.archive_age_bias = None
            self.archive_age_slope = None
        if cfg.archive_order == "age_scan":
            self.archive_scan_gate: Optional[nn.Linear] = nn.Linear(2 * r + 2, r)
            self.archive_scan_cand: Optional[nn.Linear] = nn.Linear(2 * r + 2, r)
        else:
            self.archive_scan_gate = None
            self.archive_scan_cand = None

        # Optional 2-hop sparse-graph cross-loop coordination (#477):
        # Strictly preserves the physical sparsity mask `prior[..., 0] == 0` and S_C x S_M
        # equivariance while allowing branch archive/intent evidence to reach header master
        # valves along true 2-hop physical paths (`Y_branch -> V_branch -> Y_header -> V_master`).
        if cfg.cross_loop == "context_hop":
            self.ctx_hop_mv: Optional[nn.Sequential] = nn.Sequential(nn.Linear(r, r), nn.SiLU(), nn.Linear(r, r))
            self.ctx_hop_cv: Optional[nn.Sequential] = nn.Sequential(nn.Linear(r, r), nn.SiLU(), nn.Linear(r, r))
        else:
            self.ctx_hop_mv = None
            self.ctx_hop_cv = None
        if cfg.cross_loop == "act_hop":
            self.act_hop_intent: Optional[nn.Sequential] = nn.Sequential(nn.Linear(2 * r, r), nn.SiLU(), nn.Linear(r, r))
            self.act_hop_cv: Optional[nn.Sequential] = nn.Sequential(nn.Linear(2 * r, r), nn.SiLU(), nn.Linear(r, r))
        else:
            self.act_hop_intent = None
            self.act_hop_cv = None

    def archive_edges(
        self,
        archive: torch.Tensor,
        dt: torch.Tensor,
        prior: torch.Tensor,
    ) -> Optional[torch.Tensor]:
        """Encode `K` archived prehistory chunks `(B, K, W+1, C+M, F_REC)` -> `(B, K, C, M, r)`.

        Computed once per archive version; never differences across chunk boundaries.
        Handles arbitrary `K >= 1` cleanly (returns `None` when `K == 0`).
        """
        if archive.ndim != 5:
            raise ValueError(
                f"Expected archive of shape (B, K, W+1, C+M, {F_REC}), got {tuple(archive.shape)}"
            )
        b, k = archive.shape[:2]
        if k == 0:
            return None
        if k == 1:
            e = self.encode(archive[:, 0], dt, prior)[-1]
            return e.unsqueeze(1)
        e = self.encode(
            archive.reshape(b * k, *archive.shape[2:]),
            dt.repeat_interleave(k, dim=0),
            prior.repeat_interleave(k, dim=0),
        )[-1]
        return e.view(b, k, *e.shape[1:])

    def _resolve_archive_meta(
        self,
        b: int,
        k: int,
        dt: torch.Tensor,
        device: torch.device,
        archive_age_s: Optional[torch.Tensor],
        archive_valid: Optional[torch.Tensor],
        *,
        validate_archive_meta: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Resolve per-chunk physical elapsed seconds `(B, K)`, validity `(B, K)`, and `age_feat (B, K, 2)`."""
        dt_f = dt.to(device=device, dtype=torch.float32)
        if archive_age_s is None:
            age_s = archive_ages_at_tick(k, self.cfg.window, dt_f, elapsed_steps=0).to(device=device)
        else:
            age_s = torch.as_tensor(archive_age_s, device=device, dtype=torch.float32)
            if age_s.ndim == 1:
                age_s = age_s[None].expand(b, -1)
            if age_s.shape != (b, k):
                raise ValueError(f"Expected archive_age_s shape {(b, k)}, got {tuple(age_s.shape)}")
            if validate_archive_meta:
                if not torch.isfinite(age_s).all() or bool((age_s < 0.0).any().item()):
                    raise ValueError("archive_age_s must be finite and non-negative")
            else:
                age_s = age_s.clamp_min(0.0)

        if archive_valid is None:
            valid = torch.ones((b, k), device=device, dtype=torch.float32)
        else:
            valid = torch.as_tensor(archive_valid, device=device, dtype=torch.float32)
            if valid.ndim == 1:
                valid = valid[None].expand(b, -1)
            if valid.shape != (b, k):
                raise ValueError(f"Expected archive_valid shape {(b, k)}, got {tuple(valid.shape)}")
            if validate_archive_meta and not torch.isfinite(valid).all():
                raise ValueError("archive_valid must be finite")
            valid = (valid > 0.5).float()

        age_feat = torch.stack(
            (
                torch.log1p(age_s.clamp_min(0.0)),
                torch.log1p((age_s / dt_f[:, None].clamp_min(1e-4)).clamp_min(0.0)),
            ),
            dim=-1,
        )
        return age_s, valid, age_feat

    def context(
        self,
        hist: torch.Tensor,
        dt: torch.Tensor,
        prior: torch.Tensor,
        archive_edges: Optional[torch.Tensor] = None,
        *,
        archive_age_s: Optional[torch.Tensor] = None,
        archive_valid: Optional[torch.Tensor] = None,
        archive_order_override: Optional[str] = None,
        validate_archive_meta: bool = True,
    ) -> tuple[torch.Tensor, ...]:
        """Compute slow context `(xc, xm, ec, em[, em_dv])` combining recent history and optional archive."""
        xc, xm, gate = self.encode(hist, dt, prior)
        if archive_edges is not None and archive_edges.shape[1] > 0:
            mode = self.cfg.archive_order if archive_order_override is None else str(archive_order_override)
            if mode not in ARCHIVE_ORDERS:
                raise ValueError(f"Unsupported archive_order={mode!r}")
            b, k, c, m, _ = archive_edges.shape
            if mode == "none" and archive_valid is None:
                # 100% bit-exact v4.0-v4.3 legacy archive aggregation.
                cur_logit = self.recall(gate).float()
                if k == 1:
                    remote = archive_edges[:, 0]
                    rem_logit = self.recall(remote).float()
                else:
                    arc_logits = self.recall(archive_edges).float()
                    opt = torch.softmax(arc_logits, dim=1).to(gate.dtype)
                    remote = (opt * archive_edges).sum(dim=1)
                    rem_logit = self.recall(remote).float()
                w = torch.sigmoid(cur_logit + self.recent - rem_logit).to(gate.dtype)
                gate = w * gate + (1.0 - w) * remote
            else:
                ac_type = hist.device.type if hist.device.type in ("cuda", "cpu", "xpu", "hpu", "mps") else "cpu"
                with torch.autocast(ac_type, enabled=False):
                    age_s, valid, age_feat = self._resolve_archive_meta(
                        b,
                        k,
                        dt,
                        gate.device,
                        archive_age_s,
                        archive_valid,
                        validate_archive_meta=validate_archive_meta,
                    )
                    has_valid = (valid.sum(dim=1) > 0.5)[:, None, None, None]
                    v_mask = valid[:, :, None, None, None]
                    w_dt = self.recall.weight.dtype
                    gate_f = gate.float()
                    arc_f = archive_edges.float()
                    cur_logit = self.recall(gate_f.to(w_dt)).float()
                    rec_bias = self.recent.float()

                    if mode == "none":
                        arc_logits = self.recall(arc_f.to(w_dt)).float()
                        masked_logits = arc_logits.masked_fill(v_mask <= 0.5, -1e9)
                        opt = torch.softmax(masked_logits, dim=1) * v_mask
                        opt = opt / opt.sum(dim=1, keepdim=True).clamp_min(1e-12)
                        remote = (opt * arc_f).sum(dim=1)
                        rem_logit = self.recall(remote.to(w_dt)).float()
                    elif mode == "last":
                        # Pick the newest valid chunk (smallest age_s; rightmost index breaks ties).
                        tie = torch.arange(k, device=gate.device, dtype=torch.float32)[None, :] * (1e-6 / max(1, k))
                        pick_score = (-age_s + tie).masked_fill(valid <= 0.5, -1e30)
                        idx = pick_score.argmax(dim=1)
                        batch_ix = torch.arange(b, device=gate.device)
                        remote = arc_f[batch_ix, idx]
                        rem_logit = self.recall(remote.to(w_dt)).float()
                    elif mode == "age_gate":
                        if self.archive_age_bias is None or self.archive_age_slope is None:
                            raise RuntimeError("archive_order='age_gate' requires model built with archive_order='age_gate'")
                        q_logits = self.recall(arc_f.to(w_dt)).float()
                        a_raw = (
                            self.archive_age_bias(age_feat.to(w_dt)).float()
                            + self.archive_age_slope.float() * age_feat[..., 1:2]
                        )
                        a_bias = a_raw[:, :, None, None, :]
                        masked_logits = (q_logits + a_bias).masked_fill(v_mask <= 0.5, -1e9)
                        opt = torch.softmax(masked_logits, dim=1) * v_mask
                        opt = opt / opt.sum(dim=1, keepdim=True).clamp_min(1e-12)
                        remote = (opt * arc_f).sum(dim=1)
                        eff_age = (opt * age_feat[:, :, None, None, :]).sum(dim=1)
                        rem_bias = (
                            self.archive_age_bias(eff_age.to(w_dt)).float()
                            + self.archive_age_slope.float() * eff_age[..., 1:2]
                        )
                        rem_logit = self.recall(remote.to(w_dt)).float() + rem_bias
                    else:  # "age_scan"
                        if (
                            self.archive_age_bias is None
                            or self.archive_age_slope is None
                            or self.archive_scan_gate is None
                            or self.archive_scan_cand is None
                        ):
                            raise RuntimeError("archive_order='age_scan' requires model built with archive_order='age_scan'")
                        # Chronological order: oldest (largest age_s) -> newest (smallest age_s).
                        order = torch.argsort(-age_s, dim=1, stable=True)
                        b_ix = torch.arange(b, device=gate.device)[:, None]
                        arc_ord = arc_f[b_ix, order]
                        af_ord = age_feat[b_ix, order]
                        val_ord = valid[b_ix, order]
                        h_state = torch.zeros((b, c, m, self.r), device=gate.device, dtype=torch.float32)
                        last_af = torch.zeros((b, 2), device=gate.device, dtype=torch.float32)
                        for step_j in range(k):
                            e_j = arc_ord[:, step_j]
                            af_j = af_ord[:, step_j]
                            v_j = val_ord[:, step_j]
                            inp_j = torch.cat(
                                (h_state, e_j, af_j[:, None, None, :].expand(-1, c, m, -1)),
                                dim=-1,
                            ).to(w_dt)
                            z_g = torch.sigmoid(self.archive_scan_gate(inp_j).float())
                            cand = torch.tanh(self.archive_scan_cand(inp_j).float())
                            h_next = (1.0 - z_g) * h_state + z_g * cand
                            h_state = torch.where(v_j[:, None, None, None] > 0.5, h_next, h_state)
                            last_af = torch.where(v_j[:, None] > 0.5, af_j, last_af)
                        remote = h_state
                        rem_bias = (
                            self.archive_age_bias(last_af.to(w_dt)).float()
                            + self.archive_age_slope.float() * last_af[..., 1:2]
                        )[:, None, None, :]
                        rem_logit = self.recall(remote.to(w_dt)).float() + rem_bias

                    w = torch.sigmoid(cur_logit + rec_bias - rem_logit)
                    w = torch.where(has_valid, w, torch.ones_like(w))
                    gate = torch.where(has_valid, w * gate_f + (1.0 - w) * remote, gate_f).to(gate.dtype)
        mask = prior[..., 0].float()
        gc = mask / mask.sum(dim=-1, keepdim=True).clamp_min(1.0).sqrt()
        gm = mask / mask.sum(dim=-2, keepdim=True).clamp_min(1.0).sqrt()
        ec = gate * gc[..., None].to(gate.dtype)
        em = gate * gm[..., None].to(gate.dtype)
        if self.ctx_hop_mv is not None and self.ctx_hop_cv is not None:
            # Refresh-cadence sparse 2-hop propagation (#477):
            # 1) MVs aggregate incoming branch edge evidence along sparse `em`,
            # 2) CVs pair adjacent MV evidence elementwise with coupling edges `ec`.
            ac_type = hist.device.type if hist.device.type in ("cuda", "cpu", "xpu", "hpu", "mps") else "cpu"
            with torch.autocast(ac_type, enabled=False):
                mv_ev = self.ctx_hop_mv(em.float().sum(dim=1))
                cv_ev = self.ctx_hop_cv((ec.float() * mv_ev[:, None, :, :]).sum(dim=2))
                xc = (xc.float() + cv_ev).to(xc.dtype)
                xm = (xm.float() + mv_ev).to(xm.dtype)
        if self.dv_edge is None:
            return xc, xm, ec, em
        # Read-only DV rows have zero manipulation link from all MVs (`prior[..., 0].sum(-1) == 0`).
        ro = (mask.sum(dim=-1) <= 0.5).float()
        g_dv = ro / ro.sum(dim=-1, keepdim=True).clamp_min(1.0).sqrt()
        em_dv = self.dv_edge(gate) * g_dv[:, :, None, None].to(gate.dtype)
        return xc, xm, ec, em, em_dv

    def _edge_mlp(
        self,
        xc: torch.Tensor,
        xm: torch.Tensor,
        corr_x: torch.Tensor,
        prior_x: torch.Tensor,
    ) -> torch.Tensor:
        c = xc.shape[1]
        m = xm.shape[1]
        inputs = torch.cat(
            (
                xc[:, :, None, :].expand(-1, -1, m, -1),
                xm[:, None, :, :].expand(-1, c, -1, -1),
                corr_x,
                prior_x,
            ),
            dim=-1,
        )
        return self.edge(inputs)

    def encode(
        self,
        hist: torch.Tensor,
        dt: torch.Tensor,
        prior: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode one causal history window `(B, W+1, C+M, F_REC)` into node and edge gates."""
        b, c, m = prior.shape[:3]
        w, n = self.cfg.window, c + m
        if hist.shape != (b, w + 1, n, F_REC):
            raise ValueError(f"Expected hist shape {(b, w + 1, n, F_REC)}, got {tuple(hist.shape)}")
        z = hist[:, 1:]
        if self.cfg.rel_cv_encode:
            # Causal window-end reference centering + instantaneous tracking error for CV channels:
            # eliminates ±16 clamping blindness across large grade shifts while preserving exact diff
            # and leaving MV channels untouched.
            ref_anchor = z[:, -1:, :c, 3]
            val_cv_full = hist[..., :c, 0] - ref_anchor
            val_rel = torch.cat((val_cv_full[:, 1:], z[:, :, c:, 0]), dim=-1)
            ref_rel = torch.cat((z[:, :, :c, 3] - z[:, :, :c, 0], z[:, :, c:, 3]), dim=-1)
            val_full = torch.cat((val_cv_full, hist[..., c:, 0]), dim=-1)
            diff = val_full.diff(dim=1) * hist[:, 1:, :, 1] * hist[:, :-1, :, 1]
            raw = torch.cat(
                (
                    val_rel[..., None],
                    z[..., 1:2],
                    torch.log1p(z[..., 2:3].clamp_min(0.0)),
                    ref_rel[..., None],
                    z[..., 4:],
                    diff[..., None],
                ),
                dim=-1,
            )
        else:
            val = hist[..., 0]
            diff = val.diff(dim=1) * hist[:, 1:, :, 1] * hist[:, :-1, :, 1]
            raw = torch.cat(
                (z[..., :2], torch.log1p(z[..., 2:3].clamp_min(0.0)), z[..., 3:], diff[..., None]),
                dim=-1,
            )
        patches = raw.transpose(1, 2).reshape(b * n, w // self.cfg.patch, -1)
        add = torch.cat((self.role[0].expand(b, c, -1), self.role[1].expand(b, m, -1)), dim=1)
        add = add + self.clock(torch.log(dt[:, None].to(hist.dtype).clamp_min(1e-4)))[:, None]
        tok = self.patch(patches.clamp(-16.0, 16.0)) + self.pos + add.reshape(b * n, 1, -1)

        use_ckpt = bool(self.cfg.grad_ckpt and self.training and torch.is_grad_enabled())
        if use_ckpt:
            x_t = tok
            for mod in self.time:
                if isinstance(mod, Block):
                    x_t = checkpoint(mod, x_t, use_reentrant=False)
                else:
                    x_t = mod(x_t)
            x_s = x_t[:, -1].reshape(b, n, -1)
            for mod in self.space:
                if isinstance(mod, Block):
                    x_s = checkpoint(mod, x_s, use_reentrant=False)
                else:
                    x_s = mod(x_s)
            x = self.node(x_s)
        else:
            x = self.space(self.time(tok)[:, -1].reshape(b, n, -1))
            x = self.node(x)
        xc = x[:, :c]
        xm = x[:, c:]

        ac_type = hist.device.type if hist.device.type in ("cuda", "cpu", "xpu", "hpu", "mps") else "cpu"
        with torch.autocast(ac_type, enabled=False):
            p = F.pad(diff[:, :, c:].float().cumsum(1), (0, 0, 1, 0))
            actions = (p[:, self.i1, :] - p[:, self.i0, :]).permute(0, 3, 1, 2).flatten(1, 2)
            changes = diff[:, :, :c].float().transpose(1, 2)
            gram = torch.bmm(
                F.normalize(changes, dim=-1, eps=0.01),
                F.normalize(actions, dim=-1, eps=0.01).transpose(1, 2),
            )
            corr = gram.view(b, c, m, -1)

        corr_x = corr.to(x.dtype)
        prior_x = prior.to(x.dtype)
        if use_ckpt:
            edge_out = checkpoint(self._edge_mlp, xc, xm, corr_x, prior_x, use_reentrant=False)
        else:
            edge_out = self._edge_mlp(xc, xm, corr_x, prior_x)
        gate = torch.tanh(edge_out + self.prior_skip(prior_x))
        return xc, xm, gate

    def act(
        self,
        ctx: tuple[torch.Tensor, ...],
        fast: torch.Tensor,
    ) -> torch.Tensor:
        """Stateless fast readout over `S` parallel ticks (or `S=1` online) -> `(B, S, M)` logits.

        Executes strictly in FP32 even under CUDA BF16 autocast so high-magnitude process
        signals (`|fast| <= 16`, `|intent_in| > 20`) never suffer BF16 `S=1` vs `S=refresh`
        rounding amplification during rollout/replay verification (#441). Heavy temporal and
        channel Transformers in `encode()` remain in BF16.
        """
        ac_type = fast.device.type if fast.device.type in ("cuda", "cpu", "xpu", "hpu", "mps") else "cpu"
        with torch.autocast(ac_type, enabled=False):
            if len(ctx) == 5:
                xc, xm, ec, em, em_dv = (t.float() for t in ctx)
            else:
                xc, xm, ec, em = (t.float() for t in ctx)
                em_dv = None
            fast_f = fast.float()
            sd = self.cfg.spec_dim
            base_fast_d = self.cfg.fast * (F_REC + 1)
            exp_dim = base_fast_d + sd
            in_sd = int(fast_f.shape[-1]) - base_fast_d
            if in_sd in (F_SPEC, F_SPEC_V2, F_SPEC_V3) and in_sd != sd:
                if in_sd < sd:
                    fast_f = torch.cat(
                        (fast_f, torch.zeros((*fast_f.shape[:-1], sd - in_sd), device=fast_f.device, dtype=fast_f.dtype)),
                        dim=-1,
                    )
                else:
                    if bool((fast_f[..., exp_dim:] != 0.0).any().item()):
                        raise ValueError(
                            f"Non-zero extended spec clause passed to policy with spec_dim={sd} (#486/#508)"
                        )
                    fast_f = fast_f[..., :exp_dim]
            c = xc.shape[1]
            cv, mv = fast_f[:, :, :c], fast_f[:, :, c:]
            # Last record fields in fast suffix: [val, diff, err, ok, log1p(age), z4..z9].
            # Weight sits at `spec[..., 3]`, i.e. offset `-sd + 3` from the end (`-3` for F_SPEC=6, `-4` for F_SPEC_V2=7).
            last = cv[..., -sd - (F_REC + 1) : -sd]
            w_idx = -sd + 3
            urge = self.intent(torch.stack((last[..., 2], last[..., 1], last[..., 2] * cv[..., w_idx]), dim=-1))
            local = self.cv(cv) + 0.15 * xc[:, None]
            drive = self.mv(mv) + 0.15 * xm[:, None]
            feedback = torch.einsum("bcmr,bsmr->bscr", ec, self.link(drive))
            msg = urge + local + self.mix(torch.cat((local, feedback), dim=-1))
            result = torch.einsum("bcmr,bscr->bsmr", em, msg)
            if em_dv is not None and self.dv_fast is not None:
                # Narrow read-only DV fast path (#453): gated strictly by sample validity (`ok`)
                # and zero controlled tracking weight (`spec[..., 3] == 0`), so padded/stale/missing
                # DV readings and controlled CVs contribute exact zero.
                ok_dv = last[..., 3:4]
                is_zero_w = (cv[..., w_idx : w_idx + 1] <= 1e-6).float()
                dv_in = torch.stack((last[..., 0], last[..., 1], last[..., 3], last[..., 4]), dim=-1)
                dv_msg = self.dv_fast(dv_in) * ok_dv * is_zero_w
                result = result + torch.einsum("bcmr,bscr->bsmr", em_dv, dv_msg)
            if self.act_hop_intent is not None and self.act_hop_cv is not None:
                # Fast-tick latent valve-intent coordination strictly on sparse `(ec, em)` (#477).
                # Latent intent is internal only (never written to equipment); all MVs still emit
                # one simultaneous action vector at the end of `act()`.
                mv_intent = self.act_hop_intent(torch.cat((drive, result), dim=-1))
                cv_coord = torch.einsum("bcmr,bsmr->bscr", ec, mv_intent)
                msg_coord = self.act_hop_cv(torch.cat((msg, cv_coord), dim=-1))
                result = result + torch.einsum("bcmr,bscr->bsmr", em, msg_coord)
            mu = self.read(result) + self.out(torch.cat((drive, result), dim=-1))
            return 2.5 * torch.tanh(mu[..., 0] / 2.5)

    def forward(
        self,
        hist: torch.Tensor,
        dt: torch.Tensor,
        prior: torch.Tensor,
        fast: torch.Tensor,
        archive: Optional[torch.Tensor] = None,
        *,
        archive_age_s: Optional[torch.Tensor] = None,
        archive_valid: Optional[torch.Tensor] = None,
        archive_order_override: Optional[str] = None,
        validate_archive_meta: bool = True,
    ) -> torch.Tensor:
        old = self.archive_edges(archive, dt, prior) if archive is not None else None
        return self.act(
            self.context(
                hist,
                dt,
                prior,
                old,
                archive_age_s=archive_age_s,
                archive_valid=archive_valid,
                archive_order_override=archive_order_override,
                validate_archive_meta=validate_archive_meta,
            ),
            fast,
        )


def archive_ages_at_tick(
    k_chunks: int,
    window: int,
    dt: torch.Tensor,
    elapsed_steps: Union[int, float, torch.Tensor] = 0,
    *,
    base_age_s: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Canonical physical elapsed age `(B, K)` (FP64 arithmetic -> FP32) at refresh tick `elapsed_steps`.

    Shared identically across `rl.roll`, `rl.update`, `rl.shared_update`, `offline_layer_replay_audit`,
    `archive_order_audit`, `cross_loop_audit`, `hflash_controller`, and live `AIO.act` handoff (#475, #481):
      - For contiguous pre-handover archive chunks `[0 .. K-1]` (oldest -> newest) before a recent
        window of `window` intervals, chunk `j` ended `(K - j) * window` intervals before handover.
      - At refresh tick `elapsed_steps` after handover, chunk `j` has physical age
        `((K - j) * window + elapsed_steps) * dt` (or `base_age_s + elapsed_steps * dt` when
        an explicit handover-time `base_age_s` is provided).
    """
    dt64 = torch.as_tensor(dt, dtype=torch.float64)
    if dt64.ndim == 0:
        dt64 = dt64.unsqueeze(0)
    b = int(dt64.shape[0])
    k = int(k_chunks)
    dev = dt64.device
    if k <= 0:
        return torch.zeros((b, 0), device=dev, dtype=torch.float32)
    if torch.is_tensor(elapsed_steps):
        el64 = elapsed_steps.to(device=dev, dtype=torch.float64)
        if el64.ndim == 0:
            el64 = el64.expand(b)
        el64 = el64.reshape(b, 1)
    else:
        el64 = torch.full((b, 1), float(elapsed_steps), device=dev, dtype=torch.float64)
    if base_age_s is not None:
        base64 = torch.as_tensor(base_age_s, device=dev, dtype=torch.float64)
        if base64.ndim == 1:
            base64 = base64.unsqueeze(0).expand(b, k)
        if base64.shape != (b, k):
            raise ValueError(f"Expected base_age_s shape {(b, k)}, got {tuple(base64.shape)}")
        age64 = base64 + el64 * dt64[:, None]
    else:
        steps_ago = torch.arange(k, 0, -1, device=dev, dtype=torch.float64)[None, :]
        age64 = (steps_ago * float(window) + el64) * dt64[:, None]
    return age64.clamp_min(0.0).to(dtype=torch.float32)


def model_size(cfg: Union[M4Config, DirectPolicy]) -> int:
    """Return exact trainable parameter count for `cfg` without allocating real weights."""
    if isinstance(cfg, DirectPolicy):
        return sum(p.numel() for p in cfg.parameters())
    with torch.device("meta"):
        net = DirectPolicy(cfg)
    return sum(p.numel() for p in net.parameters())


def model_name(cfg: Union[M4Config, DirectPolicy]) -> str:
    """Return canonical AIO naming-constitution identifier `AIO M.4.<params>.DirectRL`."""
    n = model_size(cfg)
    if n >= 999_500_000:
        tag = f"{round(n / 1_000_000_000)}B"
    elif n >= 999_500:
        tag = f"{round(n / 1_000_000)}M"
    elif n >= 1_000:
        tag = f"{round(n / 1_000)}K"
    else:
        tag = str(n)
    return f"AIO M.4.{tag}.DirectRL"


def _strip_compile_prefix(state_dict: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    prefix = "_orig_mod."
    if any(k.startswith(prefix) for k in state_dict):
        return {
            (k[len(prefix) :] if k.startswith(prefix) else k): v
            for k, v in state_dict.items()
        }
    return dict(state_dict)


def load_m4_actor(path: Union[str, Path], device: Union[str, torch.device] = "cpu") -> DirectPolicy:
    """Load an AIO M.4 `DirectPolicy` checkpoint (`actor.pt`, `best.pt`, or `last.pt`).

    Uses `weights_only=True` for safe deserialization, reads `ck["config"]` and `ck["policy"]`,
    and returns the actor in `.eval()` mode on `device`.
    """
    ck = torch.load(Path(path), map_location="cpu", weights_only=True)
    if not isinstance(ck, Mapping) or "policy" not in ck:
        raise ValueError(f"Invalid M.4 checkpoint at {path!s}: missing 'policy' state_dict")
    cfg_raw = ck.get("config")
    if cfg_raw is None:
        cfg_raw = ck.get("policy_cfg")
    if cfg_raw is None:
        raise ValueError(f"Invalid M.4 checkpoint at {path!s}: missing 'config'")
    cfg = M4Config.from_dict(cfg_raw)
    net = DirectPolicy(cfg)
    net.load_state_dict(_strip_compile_prefix(ck["policy"]), strict=True)
    return net.to(device).eval()


__all__ = [
    "F_REC",
    "F_SPEC",
    "F_SPEC_V2",
    "F_SPEC_V3",
    "SIZES",
    "ARCHIVE_ORDERS",
    "CROSS_LOOP_MODES",
    "M4Config",
    "Block",
    "decode",
    "fast_inputs",
    "DirectPolicy",
    "archive_ages_at_tick",
    "model_size",
    "model_name",
    "load_m4_actor",
]
