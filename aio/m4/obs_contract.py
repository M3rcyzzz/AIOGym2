"""Shared versioned input-transformation & causal memory-refresh contract for AIO M.4 (#554).

Single source of truth locking coordinate framing, MV mode encoding, dynamic CV/MV limit
normalization, archive window layout, and slow-context refresh cadence identically across:
  - M.4 checkpoint metadata (`obs_contract`)
  - `AIOM4PublicController` (`units="normalized"` and `units="physical"`)
  - `ControlV1Session` (`aio.control/v1`)
  - Hflash training/replay verification

Constitutional guarantees:
  - Purely causal fixed-initial-frame coordinate transforms (later SP/zone/limit changes
    NEVER rewrite historical frames).
  - Zero privileged simulator references, zero control-law formulas.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping, Optional, Sequence, Union

import torch

from aio.m4.core import DirectPolicy, F_REC, F_SPEC, F_SPEC_V2, F_SPEC_V3, M4Config, fast_inputs

OBS_CONTRACT_VERSION: str = "aio.m4.obs_contract/v1"
CV_COORD_RULE: str = "fixed_initial_target_tol_and_zone_mid_half"
LEGACY_CV_COORD_RULE: str = "legacy_range_mid_half"
CV_COORD_RULES: tuple[str, ...] = (CV_COORD_RULE, LEGACY_CV_COORD_RULE)
MV_COORD_RULE: str = "fixed_initial_limits_mid_half"
MV_MODE_ENCODINGS: tuple[str, ...] = ("unified_active_1.0", "per_channel_kind")
MISSING_MASK_SEMANTICS: str = "ok_col1_zero_fills_ref_or_center"
PREV_REQ_SEMANTICS: str = "sent_clipped_norm_delta"
ACK_VERIFICATION_MODES: tuple[str, ...] = ("verified", "unconfigured_degraded")
ACTUAL_SOURCES: tuple[str, ...] = (
    "valve_position",
    "inner_loop_pv",
    "setpoint_channel_readback",
    "none_unobserved",
)
DEFAULT_MAX_AGE_MIN_S: float = 30.0
DEFAULT_MAX_AGE_DT_MULT: float = 2.0


def default_max_age_s(dt_s: float) -> float:
    """Single-source default observation freshness window (`max(2 * dt_s, 30.0)`) shared across v1 & public obs."""
    return max(DEFAULT_MAX_AGE_DT_MULT * float(dt_s), DEFAULT_MAX_AGE_MIN_S)


def validate_actual_source(source: str, *, context: str = "actual_source") -> str:
    """Validate that a per-port MV `actual_source` tag belongs to canonical `ACTUAL_SOURCES` (#554)."""
    val = str(source).strip()
    if val not in ACTUAL_SOURCES:
        raise ValueError(f"Unsupported {context}={source!r}; expected one of {ACTUAL_SOURCES}")
    return val


@dataclass(frozen=True)
class ObsContract:
    """Locked versioned observation-encoding and causal memory-refresh contract."""

    version: str = OBS_CONTRACT_VERSION
    cv_coord_rule: str = CV_COORD_RULE
    mv_coord_rule: str = MV_COORD_RULE
    mv_mode_encoding: str = "unified_active_1.0"
    window: int = 128
    max_archive_k: int = 1
    refresh_every: int = 8
    fast: int = 5
    rel_cv_encode: bool = False
    spec_dim: int = F_SPEC
    missing_mask_semantics: str = MISSING_MASK_SEMANTICS
    prev_req_semantics: str = PREV_REQ_SEMANTICS
    supports_dynamic_cv_limits: bool = True
    use_archive_after_warmup: bool = True

    def __post_init__(self) -> None:
        if self.version != OBS_CONTRACT_VERSION:
            raise ValueError(
                f"Unsupported obs_contract version={self.version!r}; expected {OBS_CONTRACT_VERSION!r}"
            )
        if self.cv_coord_rule not in CV_COORD_RULES:
            raise ValueError(
                f"Unsupported cv_coord_rule={self.cv_coord_rule!r}; expected one of {CV_COORD_RULES}"
            )
        if self.mv_coord_rule != MV_COORD_RULE:
            raise ValueError(
                f"Unsupported mv_coord_rule={self.mv_coord_rule!r}; expected {MV_COORD_RULE!r}"
            )
        if self.mv_mode_encoding not in MV_MODE_ENCODINGS:
            raise ValueError(
                f"Unsupported mv_mode_encoding={self.mv_mode_encoding!r}; expected one of {MV_MODE_ENCODINGS}"
            )
        if not isinstance(self.window, int) or isinstance(self.window, bool) or self.window < 16:
            raise ValueError(f"window must be an int >= 16, got {self.window!r}")
        if not isinstance(self.max_archive_k, int) or isinstance(self.max_archive_k, bool) or self.max_archive_k < 0:
            raise ValueError(f"max_archive_k must be an int >= 0, got {self.max_archive_k!r}")
        if not isinstance(self.refresh_every, int) or isinstance(self.refresh_every, bool) or self.refresh_every < 1:
            raise ValueError(f"refresh_every must be an int >= 1, got {self.refresh_every!r}")
        if not isinstance(self.fast, int) or isinstance(self.fast, bool) or not (1 <= self.fast <= self.window):
            raise ValueError(f"fast must be an int in [1, {self.window}], got {self.fast!r}")
        if not isinstance(self.rel_cv_encode, bool):
            raise ValueError(f"rel_cv_encode must be a bool, got {self.rel_cv_encode!r}")
        if self.spec_dim not in (F_SPEC, F_SPEC_V2, F_SPEC_V3):
            raise ValueError(
                f"spec_dim must be one of {(F_SPEC, F_SPEC_V2, F_SPEC_V3)}, got {self.spec_dim!r}"
            )
        if self.missing_mask_semantics != MISSING_MASK_SEMANTICS:
            raise ValueError(
                f"Unsupported missing_mask_semantics={self.missing_mask_semantics!r}; expected {MISSING_MASK_SEMANTICS!r}"
            )
        if self.prev_req_semantics != PREV_REQ_SEMANTICS:
            raise ValueError(
                f"Unsupported prev_req_semantics={self.prev_req_semantics!r}; expected {PREV_REQ_SEMANTICS!r}"
            )
        if not isinstance(self.supports_dynamic_cv_limits, bool):
            raise ValueError(
                f"supports_dynamic_cv_limits must be a bool, got {self.supports_dynamic_cv_limits!r}"
            )
        if not isinstance(self.use_archive_after_warmup, bool):
            raise ValueError(
                f"use_archive_after_warmup must be a bool, got {self.use_archive_after_warmup!r}"
            )

    def to_dict(self) -> dict[str, Any]:
        """Serialize contract to a plain JSON-safe dictionary."""
        return asdict(self)

    def mv_role_code(self, kind: str) -> float:
        """Return record column 9 MV mode code under this contract (engineering metadata stays separate)."""
        if self.mv_mode_encoding == "unified_active_1.0":
            return 1.0
        return 1.0 if str(kind) == "direct" else 0.5


def build_obs_contract(
    cfg: M4Config,
    *,
    mv_mode_encoding: str = "unified_active_1.0",
    use_archive_after_warmup: bool = True,
    cv_coord_rule: str = CV_COORD_RULE,
    prev_req_semantics: str = PREV_REQ_SEMANTICS,
) -> dict[str, Any]:
    """Construct the canonical JSON-safe `obs_contract` dict locked into checkpoints & capabilities."""
    contract = ObsContract(
        version=OBS_CONTRACT_VERSION,
        cv_coord_rule=str(cv_coord_rule),
        mv_coord_rule=MV_COORD_RULE,
        mv_mode_encoding=str(mv_mode_encoding),
        window=int(cfg.window),
        max_archive_k=int(cfg.archive),
        refresh_every=int(cfg.refresh),
        fast=int(cfg.fast),
        rel_cv_encode=bool(cfg.rel_cv_encode),
        spec_dim=int(cfg.spec_dim),
        missing_mask_semantics=MISSING_MASK_SEMANTICS,
        prev_req_semantics=str(prev_req_semantics),
        supports_dynamic_cv_limits=True,
        use_archive_after_warmup=bool(use_archive_after_warmup),
    )
    return contract.to_dict()


def parse_obs_contract(
    raw: Optional[Union[ObsContract, Mapping[str, Any]]],
    cfg: Optional[M4Config] = None,
    *,
    default_use_archive_after_warmup: bool = True,
) -> ObsContract:
    """Parse and validate an `ObsContract` from checkpoint metadata / dict, checking structural parity vs `cfg`."""
    base_cfg = cfg if cfg is not None else M4Config()
    if raw is None:
        return ObsContract(
            version=OBS_CONTRACT_VERSION,
            cv_coord_rule=CV_COORD_RULE,
            mv_coord_rule=MV_COORD_RULE,
            mv_mode_encoding="unified_active_1.0",
            window=int(base_cfg.window),
            max_archive_k=int(base_cfg.archive),
            refresh_every=int(base_cfg.refresh),
            fast=int(base_cfg.fast),
            rel_cv_encode=bool(base_cfg.rel_cv_encode),
            spec_dim=int(base_cfg.spec_dim),
            missing_mask_semantics=MISSING_MASK_SEMANTICS,
            prev_req_semantics=PREV_REQ_SEMANTICS,
            supports_dynamic_cv_limits=True,
            use_archive_after_warmup=bool(default_use_archive_after_warmup),
        )
    if isinstance(raw, ObsContract):
        parsed = raw
    elif isinstance(raw, Mapping):
        parsed = ObsContract(
            version=str(raw.get("version", OBS_CONTRACT_VERSION)),
            cv_coord_rule=str(raw.get("cv_coord_rule", CV_COORD_RULE)),
            mv_coord_rule=str(raw.get("mv_coord_rule", MV_COORD_RULE)),
            mv_mode_encoding=str(raw.get("mv_mode_encoding", "unified_active_1.0")),
            window=int(raw.get("window", base_cfg.window)),
            max_archive_k=int(raw.get("max_archive_k", base_cfg.archive)),
            refresh_every=int(raw.get("refresh_every", base_cfg.refresh)),
            fast=int(raw.get("fast", base_cfg.fast)),
            rel_cv_encode=bool(raw.get("rel_cv_encode", base_cfg.rel_cv_encode)),
            spec_dim=int(raw.get("spec_dim", base_cfg.spec_dim)),
            missing_mask_semantics=str(raw.get("missing_mask_semantics", MISSING_MASK_SEMANTICS)),
            prev_req_semantics=str(raw.get("prev_req_semantics", PREV_REQ_SEMANTICS)),
            supports_dynamic_cv_limits=bool(raw.get("supports_dynamic_cv_limits", True)),
            use_archive_after_warmup=bool(
                raw.get("use_archive_after_warmup", default_use_archive_after_warmup)
            ),
        )
    else:
        raise TypeError(f"Expected ObsContract, Mapping, or None; got {type(raw).__name__}")

    if cfg is not None:
        if parsed.window != int(cfg.window):
            raise ValueError(
                f"obs_contract.window ({parsed.window}) conflicts with policy cfg.window ({cfg.window})"
            )
        if parsed.fast != int(cfg.fast):
            raise ValueError(
                f"obs_contract.fast ({parsed.fast}) conflicts with policy cfg.fast ({cfg.fast})"
            )
        if parsed.rel_cv_encode != bool(cfg.rel_cv_encode):
            raise ValueError(
                f"obs_contract.rel_cv_encode ({parsed.rel_cv_encode}) conflicts with policy cfg.rel_cv_encode ({cfg.rel_cv_encode})"
            )
        if parsed.spec_dim != int(cfg.spec_dim):
            raise ValueError(
                f"obs_contract.spec_dim ({parsed.spec_dim}) conflicts with policy cfg.spec_dim ({cfg.spec_dim})"
            )
    return parsed


class M4CausalContextEngine:
    """Shared causal sliding-window, archive-edge, and refresh-cadence engine for `DirectPolicy`.

    Matches `AIOM4PublicController.act()` and `HflashPretrainArena` bit-for-bit:
      - `recent` window of length `W + 1` (left-padded with `rows[0]` when shorter than `W + 1`).
      - Up to `max_archive_k` older contiguous chunks of length `W + 1` promoted on exact
        `p * W` chunk boundaries (`rows[(p - 1) * W : p * W + 1]`, oldest first) with exact
        physical elapsed `age_s = (end_tick_now - p * W) * period_s` in FP64 -> FP32.
        Specifically, when `len(rows) == W * (1 + K) + 1`, chunk `0` is `rows[0 : W + 1]`,
        chunk `1` is `rows[W : 2 * W + 1]`, ..., and `recent` is `rows[K * W : (K + 1) * W + 1]`.
      - Slow `policy.context()` cached and refreshed ONLY on cold start (`_ctx is None`),
        archive chunk updates, prior/dt changes, or `end_tick % refresh_every == 0`.
      - Fast stateless `policy.act(_ctx, fast_feat)` executed every tick.
    """

    def __init__(
        self,
        policy: DirectPolicy,
        contract: Optional[ObsContract] = None,
        *,
        use_archive: Optional[bool] = None,
        refresh_every: Optional[int] = None,
    ) -> None:
        self.policy = policy.eval()
        self.cfg = policy.cfg
        self.contract = contract if contract is not None else parse_obs_contract(None, policy.cfg)
        self.use_archive = bool(
            self.contract.use_archive_after_warmup if use_archive is None else use_archive
        )
        eff_refresh = int(self.contract.refresh_every if refresh_every is None else refresh_every)
        if eff_refresh < 1:
            raise ValueError(f"refresh_every must be >= 1, got {eff_refresh}")
        self.refresh_every = eff_refresh
        self.reset()

    def reset(self) -> None:
        """Clear cached slow context and archive edge embeddings."""
        self._ctx: Optional[tuple[torch.Tensor, ...]] = None
        self._archive_edges: Optional[torch.Tensor] = None
        self._archive_end_ticks: tuple[int, ...] = ()
        self._last_ctx_tick: Optional[int] = None
        self._last_prior_dt_sig: Optional[tuple[float, bytes]] = None

    def slice_windows(
        self,
        rows: Sequence[Sequence[Sequence[float]]],
        *,
        base_tick: int = 0,
    ) -> tuple[list[list[list[float]]], list[list[list[list[float]]]], tuple[int, ...], int]:
        """Extract causal `(recent, archive_chunks, archive_end_ticks, end_tick)` from `rows`."""
        n_rows = len(rows)
        if n_rows < 1:
            raise ValueError("M4CausalContextEngine requires at least 1 history row")
        w = int(self.cfg.window)
        hist_len = w + 1
        end_tick = int(base_tick) + n_rows - 1

        if n_rows >= hist_len:
            recent = [list(r) for r in rows[-hist_len:]]
        else:
            first_row = list(rows[0])
            recent = [first_row] * (hist_len - n_rows) + [list(r) for r in rows]

        arc_chunks: list[list[list[list[float]]]] = []
        arc_end_ticks: list[int] = []
        k_max = int(self.contract.max_archive_k)
        if self.use_archive and k_max > 0:
            # Exact match with AIOM4PublicController & HflashPretrainArena chunk layout:
            # At end_tick with m = end_tick // w >= 2, promoted chunks are p = max(1, m - k_max) .. m - 1,
            # each covering logical ticks [(p - 1) * w .. p * w] (length w + 1).
            m_blocks = end_tick // w
            if m_blocks >= 2:
                p_start = max(1, m_blocks - k_max)
                for p in range(p_start, m_blocks):
                    lo_idx = (p - 1) * w - int(base_tick)
                    hi_idx = p * w + 1 - int(base_tick)
                    if lo_idx >= 0 and hi_idx <= n_rows and (hi_idx - lo_idx) == hist_len:
                        arc_chunks.append([list(r) for r in rows[lo_idx:hi_idx]])
                        arc_end_ticks.append(p * w)

        return recent, arc_chunks, tuple(arc_end_ticks), end_tick

    @torch.no_grad()
    def infer(
        self,
        rows: Sequence[Sequence[Sequence[float]]],
        spec_enc: Sequence[Sequence[float]],
        prior: torch.Tensor,
        period_s: float,
        *,
        nc: int,
        base_tick: int = 0,
        force_refresh: bool = False,
    ) -> tuple[list[float], dict[str, Any]]:
        """Run strictly causal cached-context + fast-readout inference on `DirectPolicy`."""
        dev = next(self.policy.parameters()).device
        recent, arc_chunks, arc_end_ticks, end_tick = self.slice_windows(rows, base_tick=base_tick)

        h_t = torch.tensor(recent, dtype=torch.float32, device=dev).unsqueeze(0)
        h_t = torch.nan_to_num(h_t, nan=0.0, posinf=16.0, neginf=-16.0)
        spec_t = torch.tensor(spec_enc, dtype=torch.float32, device=dev).unsqueeze(0)
        spec_t = torch.nan_to_num(spec_t, nan=0.0, posinf=16.0, neginf=-16.0)
        prior_t = prior.to(device=dev, dtype=torch.float32)
        if prior_t.ndim == 3:
            prior_t = prior_t.unsqueeze(0)
        dt_val = max(1e-4, float(period_s))
        dt_t = torch.tensor([dt_val], dtype=torch.float32, device=dev)

        prior_sig = (round(dt_val, 9), prior_t.detach().cpu().numpy().tobytes())
        prior_dt_changed = self._last_prior_dt_sig != prior_sig
        if prior_dt_changed:
            self._last_prior_dt_sig = prior_sig
            self._archive_edges = None
            self._archive_end_ticks = ()
            self._ctx = None

        archive_updated = False
        if arc_chunks:
            if arc_end_ticks != self._archive_end_ticks or self._archive_edges is None:
                arc_t = torch.tensor(arc_chunks, dtype=torch.float32, device=dev).unsqueeze(0)
                arc_t = torch.nan_to_num(arc_t, nan=0.0, posinf=16.0, neginf=-16.0)
                self._archive_edges = self.policy.archive_edges(arc_t, dt_t, prior_t)
                self._archive_end_ticks = arc_end_ticks
                self._ctx = None
                archive_updated = True
            end_t = torch.tensor([list(arc_end_ticks)], device=dev, dtype=torch.float64)
            age_s: Optional[torch.Tensor] = (
                (float(end_tick) - end_t).clamp_min(0.0) * torch.tensor([[dt_val]], device=dev, dtype=torch.float64)
            ).to(dtype=torch.float32)
            arc_valid: Optional[torch.Tensor] = torch.ones((1, len(arc_end_ticks)), device=dev, dtype=torch.bool)
        else:
            if self._archive_edges is not None:
                self._archive_edges = None
                self._archive_end_ticks = ()
                self._ctx = None
                archive_updated = True
            age_s = None
            arc_valid = None

        is_cadence_tick = (self._last_ctx_tick != end_tick) and (end_tick % self.refresh_every == 0)
        need_refresh = bool(force_refresh or (self._ctx is None) or is_cadence_tick)
        if need_refresh:
            self._ctx = self.policy.context(
                h_t,
                dt_t,
                prior_t,
                self._archive_edges,
                archive_age_s=age_s,
                archive_valid=arc_valid,
            )
            self._last_ctx_tick = end_tick

        fast_seq = h_t[:, -int(self.cfg.fast) - 1 :]
        fast_feat = fast_inputs(fast_seq, spec_t, int(nc), spec_dim=int(self.cfg.spec_dim))
        mu = self.policy.act(self._ctx, fast_feat[:, None])[:, 0]
        mu_list = [float(x) for x in mu[0].detach().cpu().tolist()]
        meta = dict(
            end_tick=end_tick,
            refreshed=need_refresh,
            archive_updated=archive_updated,
            archive_k=len(arc_end_ticks),
            archive_end_ticks=arc_end_ticks,
            archive_age_s=None if age_s is None else [float(x) for x in age_s[0].detach().cpu().tolist()],
            archive_edges=None if self._archive_edges is None else self._archive_edges.detach().clone(),
            row_tensor=h_t[:, -1].detach().clone(),
            hist_tensor=h_t.detach().clone(),
            spec_tensor=spec_t.detach().clone(),
            prior_tensor=prior_t.detach().clone(),
            fast_tensor=fast_feat.detach().clone(),
            mu_tensor=mu.detach().clone(),
        )
        return mu_list, meta


__all__ = [
    "OBS_CONTRACT_VERSION",
    "CV_COORD_RULE",
    "LEGACY_CV_COORD_RULE",
    "CV_COORD_RULES",
    "MV_COORD_RULE",
    "MV_MODE_ENCODINGS",
    "MISSING_MASK_SEMANTICS",
    "PREV_REQ_SEMANTICS",
    "ACK_VERIFICATION_MODES",
    "ACTUAL_SOURCES",
    "validate_actual_source",
    "ObsContract",
    "build_obs_contract",
    "parse_obs_contract",
    "M4CausalContextEngine",
]
