"""Device-independent stateless SplitMix64 PRNG for hflash.

Provides:
  1. `rand_stateless` / `randn_stateless` / `step_noise_stateless`: pure-tensor stateless
     noise keyed by `(seed, step_k, salt, index)`. Zero host-to-device sync, bit-for-bit
     identical across CPU and CUDA for integer/uniform draws, naturally supports counterfactual
     branching (`step_pure`), and `torch.compile`-friendly.
  2. `Rng`: deterministic per-episode construction-time stream (one independent counter per
     episode, supporting `.sub()`, `.fork()`, `.only()`).
"""
from __future__ import annotations

import contextlib
import math
from typing import Optional, Sequence, Union

import torch

_M64 = 1 << 64


def _s64(c: int) -> int:
    """Convert an unsigned 64-bit integer constant to signed int64."""
    c = int(c) % _M64
    return c - _M64 if c >= (1 << 63) else c


_C1 = _s64(0x9E3779B97F4A7C15)
_C2 = _s64(0xBF58476D1CE4E5B9)
_C3 = _s64(0x94D049BB133111EB)
_SALT_STEP = _s64(0xD1B54A32D192ED03)
_SALT_NORM0 = _s64(0x94D049BB133111EB)
_SALT_NORM1 = _s64(0x2545F4914F6CDD1D)
_SALT_UNI = _s64(0x369DEA0F31A53F85)


def _shr(x: torch.Tensor, k: int) -> torch.Tensor:
    """Logical right shift on signed int64 tensors (identical across CPU and CUDA)."""
    return (x >> k) & ((1 << (64 - k)) - 1)


def _mix(x: torch.Tensor) -> torch.Tensor:
    """SplitMix64 finalizer using wrapping int64 arithmetic."""
    x = x + _C1
    x = (x ^ _shr(x, 30)) * _C2
    x = (x ^ _shr(x, 27)) * _C3
    return x ^ _shr(x, 31)


def expand_unit_seeds(seed: Union[int, torch.Tensor], b: int, device: Union[str, torch.device]) -> torch.Tensor:
    """Resolve a batch `seed` (scalar int, 1-element tensor, or per-unit vector) into per-unit `(b,)` int64 seeds.

    Canonical expansion shared by `compute_row_key` and `ProcessBatch.select_units`:
      - Scalar `int` seed expands to `seed + _mix(0..b-1)` for any `b >= 1`.
      - 1-element `Tensor` seed expands to `seed[0] + _mix(0..b-1)` only when `b > 1`.
      - 1-element `Tensor` seed on `b == 1` is already a per-unit seed and is preserved verbatim.
      - Length-`b` `Tensor` seed is preserved verbatim.
    """
    dev = torch.device(device)
    b = int(b)
    if isinstance(seed, torch.Tensor):
        s_vec = seed.to(dev, torch.int64).reshape(-1)
        if s_vec.numel() == 1 and b > 1:
            rows = torch.arange(b, dtype=torch.int64, device=dev)
            return s_vec.expand(b) + _mix(rows)
        if s_vec.numel() != b:
            raise ValueError(f"seed tensor has {s_vec.numel()} elements, expected 1 or {b}")
        return s_vec
    s_scalar = _s64(int(seed))
    rows = torch.arange(b, dtype=torch.int64, device=dev)
    return torch.full((b,), s_scalar, dtype=torch.int64, device=dev) + _mix(rows)


def compute_row_key(seed: Union[int, torch.Tensor], b: int, device: Union[str, torch.device]) -> torch.Tensor:
    """Precompute per-episode SplitMix64 row keys `(b,)` int64 on `device` (cached on `ProcessBatch`)."""
    return _mix(expand_unit_seeds(seed, b, device))


def _hash_coords(
    seed: Union[int, torch.Tensor],
    step_k: Union[int, torch.Tensor],
    shape: Sequence[int],
    device: Union[str, torch.device],
    salt: int = 0,
    row_key: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Generate SplitMix64 int64 hashes of `shape` on `device`.

    If `shape` has >= 1 dimension and `seed` is 1D of length `shape[0]` (per-episode seeds),
    or if `seed` is scalar int, episode `b` is always hashed using `(seed[b], b, step_k, salt, j)`
    so episode draws are invariant to batch slicing when per-episode seeds are used.
    """
    dev = torch.device(device)
    shape = tuple(int(s) for s in shape)
    if len(shape) == 0:
        s_t = torch.tensor(_s64(int(seed)), dtype=torch.int64, device=dev) if not isinstance(seed, torch.Tensor) else seed.to(dev, torch.int64)
        k_t = torch.tensor(_s64(int(step_k)), dtype=torch.int64, device=dev) if not isinstance(step_k, torch.Tensor) else step_k.to(dev, torch.int64)
        return _mix(_mix(s_t + _mix(k_t + _SALT_STEP)) + _s64(salt))

    b = shape[0]
    tail = math.prod(shape[1:]) if len(shape) > 1 else 1
    rk = compute_row_key(seed, b, dev) if row_key is None else row_key

    if isinstance(step_k, torch.Tensor):
        k_vec = step_k.to(dev, torch.int64).reshape(-1)
        if k_vec.numel() == 1:
            k_vec = k_vec.expand(b)
        k_mix = _mix(k_vec + _SALT_STEP)
    else:
        k_mix = _mix(torch.tensor(_s64(int(step_k)) + _SALT_STEP, dtype=torch.int64, device=dev))

    base = _mix(rk + k_mix + _s64(salt))
    j = torch.arange(tail, dtype=torch.int64, device=dev)
    z = _mix(base[:, None] + _mix(j[None, :]))
    return z.view(*shape)


def _bits_to_uniform(z: torch.Tensor, dtype: torch.dtype, open_interval: bool = False) -> torch.Tensor:
    """Convert int64 hash bits to uniform floats in [0, 1) (or strictly (0, 1) if open_interval)."""
    if dtype == torch.float64:
        u_int = _shr(z, 11).to(torch.float64)
        if open_interval:
            return (u_int + 0.5) * (1.0 / (1 << 53))
        return u_int * (1.0 / (1 << 53))
    # 24-bit mantissa guarantees max float32 value < 1.0 (never rounds up to 1.0)
    u_int = _shr(z, 40).to(torch.float32)
    if open_interval:
        out = (u_int + 0.5) * (1.0 / (1 << 24))
        if dtype != torch.float32:
            eps = float(torch.finfo(dtype).tiny) * 16.0
            out = out.to(dtype).clamp(min=max(eps, 1e-4 if dtype == torch.float16 else eps), max=1.0 - float(torch.finfo(dtype).eps))
            return out
        return out
    out = u_int * (1.0 / (1 << 24))
    return out.to(dtype)


def rand_stateless(
    seed: Union[int, torch.Tensor],
    step_k: Union[int, torch.Tensor],
    shape: Sequence[int],
    device: Union[str, torch.device] = "cpu",
    dtype: torch.dtype = torch.float32,
    salt: int = 0,
    row_key: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Stateless uniform draws in [0, 1), pure tensor ops on `device` (zero H2D sync)."""
    z = _hash_coords(seed, step_k, shape, device=device, salt=salt, row_key=row_key)
    return _bits_to_uniform(z, dtype=dtype, open_interval=False)


def randn_stateless(
    seed: Union[int, torch.Tensor],
    step_k: Union[int, torch.Tensor],
    shape: Sequence[int],
    device: Union[str, torch.device] = "cpu",
    dtype: torch.dtype = torch.float32,
    salt: int = 0,
    row_key: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Stateless standard normal draws via Box-Muller on two SplitMix64 streams (zero H2D sync)."""
    z0 = _hash_coords(seed, step_k, shape, device=device, salt=_s64(salt) ^ _SALT_NORM0, row_key=row_key)
    z1 = _hash_coords(seed, step_k, shape, device=device, salt=_s64(salt) ^ _SALT_NORM1, row_key=row_key)
    u0 = _bits_to_uniform(z0, dtype=dtype, open_interval=True)
    u1 = _bits_to_uniform(z1, dtype=dtype, open_interval=False)
    return torch.sqrt(-2.0 * torch.log(u0)) * torch.cos((2.0 * math.pi) * u1)


def step_noise_stateless(
    seed: Union[int, torch.Tensor],
    step_k: Union[int, torch.Tensor],
    batch_size: int,
    n_norm: int,
    n_uni: int,
    device: Union[str, torch.device] = "cpu",
    dtype: torch.dtype = torch.float32,
    *,
    row_key: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate `(z_norm, u_uni)` for one simulation step `(B, n_norm)` and `(B, n_uni)` statelessly.

    Bit-exact with calling `randn_stateless(..., salt=101)` and `rand_stateless(..., salt=_SALT_UNI)`
    separately, while sharing `row_key`, `k_mix`, and `j_mix` across all 3 hash streams.
    """
    dev = torch.device(device)
    rk = compute_row_key(seed, batch_size, dev) if row_key is None else row_key
    if isinstance(step_k, torch.Tensor):
        k_vec = step_k.to(dev, torch.int64).reshape(-1)
        if k_vec.numel() == 1:
            k_vec = k_vec.expand(batch_size)
        k_mix = _mix(k_vec + _SALT_STEP)
    else:
        k_mix = _mix(torch.tensor(_s64(int(step_k)) + _SALT_STEP, dtype=torch.int64, device=dev))
    rk_k = rk + k_mix

    j_max = max(int(n_norm), int(n_uni), 1)
    j_mix = _mix(torch.arange(j_max, dtype=torch.int64, device=dev))[None, :]
    jn = j_mix[:, :n_norm]
    ju = j_mix[:, :n_uni]

    b0 = _mix(rk_k + (_s64(101) ^ _SALT_NORM0))
    b1 = _mix(rk_k + (_s64(101) ^ _SALT_NORM1))
    bu = _mix(rk_k + _SALT_UNI)

    u0 = _bits_to_uniform(_mix(b0[:, None] + jn), dtype=dtype, open_interval=True)
    u1 = _bits_to_uniform(_mix(b1[:, None] + jn), dtype=dtype, open_interval=False)
    z = torch.sqrt(-2.0 * torch.log(u0)) * torch.cos((2.0 * math.pi) * u1)
    u = _bits_to_uniform(_mix(bu[:, None] + ju), dtype=dtype, open_interval=False)
    return z, u


class Rng:
    """Deterministic per-episode SplitMix64 stream for construction-time sampling (CPU/CUDA identical)."""

    def __init__(self, seed: int, device: Union[str, torch.device] = "cpu", dtype: torch.dtype = torch.float64):
        self.dev = torch.device(device)
        self.dtype = dtype
        self.seed = int(seed) % _M64
        self.rows: torch.Tensor | None = None
        self.lane: torch.Tensor | None = None
        self.ctr: torch.Tensor | None = None
        self.live: torch.Tensor | None = None
        self.forks = 0
        self._has_dup_rows = False

    def bind(self, n: int) -> "Rng":
        if self.rows is None:
            self.rows = torch.arange(n, dtype=torch.int64, device=self.dev)
            self.lane = torch.zeros(n, dtype=torch.int64, device=self.dev)
            self.ctr = torch.zeros(n, dtype=torch.int64, device=self.dev)
        assert self.rows.numel() == n, f"Rng bound to {self.rows.numel()} episodes, asked for {n}"
        return self

    def sub(self, idx: torch.Tensor, repeat: int = 1) -> "Rng":
        assert self.rows is not None and self.lane is not None and self.ctr is not None
        v = Rng.__new__(Rng)
        v.dev, v.dtype, v.seed, v.ctr, v.forks, v.live = self.dev, self.dtype, self.seed, self.ctr, 0, None
        v._has_dup_rows = self._has_dup_rows or (repeat > 1)
        idx_d = idx.to(self.dev, torch.int64)
        v.rows = self.rows[idx_d].repeat_interleave(repeat)
        lane = self.lane[idx_d].repeat_interleave(repeat)
        if repeat > 1:
            v.lane = lane * repeat + torch.arange(repeat, dtype=torch.int64, device=self.dev).repeat(idx_d.numel())
        else:
            v.lane = lane
        return v

    def fork(self, device: Union[str, torch.device, None] = None) -> "Rng":
        self.forks += 1
        new_seed = int(_mix(torch.tensor(_s64(self.seed), dtype=torch.int64) + _mix(torch.tensor(-self.forks, dtype=torch.int64)))) % _M64
        return Rng(new_seed, device or self.dev, dtype=self.dtype)

    @contextlib.contextmanager
    def only(self, mask: torch.Tensor):
        old = self.live
        m = mask.to(self.dev, torch.bool)
        self.live = m if self.live is None else (self.live & m)
        try:
            yield self
        finally:
            self.live = old

    def _next(self, shape: Sequence[int]) -> torch.Tensor:
        m = int(shape[0])
        self.bind(m)
        assert self.rows is not None and self.lane is not None and self.ctr is not None
        k = math.prod(int(s) for s in shape[1:])
        key = _mix(_mix(_mix(torch.full_like(self.rows, _s64(self.seed))) + self.rows) + self.lane)
        j = self.ctr[self.rows][:, None] + torch.arange(k, dtype=torch.int64, device=self.dev)[None]
        z = _mix(key[:, None] + _mix(j))
        step_inc = torch.full_like(self.rows, k) if self.live is None else k * self.live.long()
        if self._has_dup_rows:
            self.ctr.scatter_reduce_(0, self.rows, self.ctr[self.rows] + step_inc, reduce="amax", include_self=True)
        else:
            self.ctr[self.rows] = self.ctr[self.rows] + step_inc
        return _bits_to_uniform(z, dtype=self.dtype, open_interval=False).view(*shape)

    def u(self, *shape: int, lo: float = 0.0, hi: float = 1.0) -> torch.Tensor:
        return lo + (hi - lo) * self._next(shape)

    def logu(self, *shape: int, lo: float, hi: float) -> torch.Tensor:
        return torch.exp(self.u(*shape, lo=math.log(lo), hi=math.log(hi)))

    def bern(self, p: float, *shape: int) -> torch.Tensor:
        return self.u(*shape) < p

    def sign(self, *shape: int) -> torch.Tensor:
        return torch.where(self.u(*shape) < 0.5, -1.0, 1.0).to(self.dtype)

    def cat(self, m: int, probs: Sequence[float], *more: int) -> torch.Tensor:
        if len(probs) == 0:
            raise ValueError("Rng.cat requires non-empty probs")
        vals: list[float] = []
        for p in probs:
            if isinstance(p, bool):
                raise ValueError(f"Rng.cat weights must be numeric, got bool {p!r}")
            pf = float(p)
            if not math.isfinite(pf) or pf < 0.0:
                raise ValueError(f"Rng.cat weights must be finite and >= 0, got {p!r}")
            vals.append(pf)
        if sum(vals) <= 0.0:
            raise ValueError(f"Rng.cat weights must sum to > 0, got {list(probs)!r}")
        c = torch.tensor(vals, dtype=self.dtype, device=self.dev).cumsum(0)
        return torch.searchsorted(c / c[-1], self.u(m, *more).contiguous(), right=True).clamp_max(len(vals) - 1)

    def cat_rows(self, probs: torch.Tensor) -> torch.Tensor:
        c = probs.to(self.dev, self.dtype).cumsum(-1)
        return torch.searchsorted((c / c[:, -1:]).contiguous(), self.u(probs.shape[0], 1), right=True)[:, 0].clamp_max(probs.shape[1] - 1)

    def randint(self, lo: int, hi: int, *shape: int) -> torch.Tensor:
        return (lo + (self.u(*shape) * (hi - lo + 1)).floor().long()).clamp_max(hi)

    def normal(self, *shape: int) -> torch.Tensor:
        a = self._next((*shape, 2))
        u0 = a[..., 0].clamp_max(1.0 - 1e-12) if self.dtype == torch.float64 else a[..., 0].clamp_max(1.0 - 1e-7)
        return torch.sqrt(-2.0 * torch.log1p(-u0)) * torch.cos((2.0 * math.pi) * a[..., 1])

    def one_of(self, mask: torch.Tensor) -> torch.Tensor:
        mask_d = mask.to(self.dev, torch.bool)
        j = (self.u(*mask_d.shape) + mask_d.to(self.dtype)).argmax(-1)
        return torch.nn.functional.one_hot(j, mask_d.shape[-1]).bool() & mask_d
