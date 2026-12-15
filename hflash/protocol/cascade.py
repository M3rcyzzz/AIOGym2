"""Multi-rate cascade scheduling and limit-narrowing protocol (zero hard torch dependency).

One controller interface per time scale, joined through the semantic public observation
(`hflash.protocol.obs.build_obs`) alone:

  target   an MV of a slower tier may be the target of a row of a faster one (a flow, a pressure):
           the slow tier writes the target, the fast tier writes the valve.
  limits   when the valves paired with that row are at their limits on the side the target asks for,
           the slow tier's limit of that MV comes in to one band beyond the row's measurement (`narrow`):
           the target stops where the plant can follow and comes back at the slew limit.
  loads    what one tier measures and another moves can be a measured-disturbance row (dv) of the first.

`Tiers` runs one plant across multiple decision periods using `hflash.protocol.obs`.
`Pair` joins two tiers of a batched controller (slow and fast) sharing weights and nothing else.
"""
from __future__ import annotations

from typing import Any, Callable, Optional

import numpy as np

from hflash.protocol import obs as O

ROOM: float = 0.01  # minimum fraction of the MV's span retained by a narrowed limit


def _clip(x: Any, lo: Any, hi: Any) -> Any:
    if type(x).__module__.startswith("torch"):
        import torch

        return torch.minimum(torch.maximum(x, lo), hi)
    return np.clip(x, lo, hi)


def narrow(lo: Any, hi: Any, y: Any, band: Any, sat: Any) -> tuple[Any, Any]:
    """Narrow limits (lo, hi) of an MV that is the target of a faster row.

    Args:
        lo, hi: current MV bounds.
        y: faster row's current measurement.
        band: faster row's tracking band.
        sat: +1 where the row cannot be raised further (paired valves saturated high),
             -1 where it cannot be lowered further, 0 elsewhere.

    Works with Python floats, NumPy arrays, or PyTorch tensors.
    """
    room = ROOM * (hi - lo)
    up, dn = (sat > 0), (sat < 0)
    new_lo = lo + dn * (_clip(y - band, lo, hi - room) - lo)
    new_hi = hi + up * (_clip(y + band, lo + room, hi) - hi)
    return new_lo, new_hi


class Tiers:
    """Multi-rate cascade coordinator built strictly on semantic `Obs` dicts.

    `tiers`: list of dicts (in any order), each with:
      - every: base ticks per decision; dt: period in seconds
      - rows: dicts with name, band, lo, hi, and optional track (1), dv (0), weight (1)
      - mvs: dicts with name, lo, hi, slew (per decision of this tier), pair (row name), sign (+1)

    An MV named like a row of a faster tier writes that row's target; every other MV is a valve.
    `make()` returns a controller implementing `.step(obs) -> moves in [-1, 1]` of the slew limit.
    """

    def __init__(
        self,
        tiers: list[dict[str, Any]],
        make: Callable[[], Any],
        *,
        units: str = "normalized",
        unpaired: bool = False,
    ) -> None:
        self.tiers = sorted(tiers, key=lambda t: -t["every"])
        self.units = units
        self.unpaired = unpaired
        home = {r["name"]: t for t in self.tiers for r in t["rows"]}
        self.writer: dict[str, dict[str, Any]] = {}
        for t in self.tiers:
            if t["every"] % self.tiers[-1]["every"]:
                raise ValueError("every period must be a multiple of the fastest tier")
            for m in t["mvs"]:
                if m["name"] in home:
                    if home[m["name"]]["every"] >= t["every"] or m["name"] in self.writer:
                        raise ValueError(f"the target of {m['name']} must be written by one slower tier")
                    self.writer[m["name"]] = t
        self.band = {r["name"]: float(r["band"]) for t in self.tiers for r in t["rows"]}
        self.pairs: dict[str, list[tuple[str, float]]] = {}
        for t in self.tiers:
            for m in t["mvs"]:
                self.pairs.setdefault(m["pair"], []).append((m["name"], float(m.get("sign", 1.0))))
        self.valves = [m["name"] for t in self.tiers for m in t["mvs"] if m["name"] not in home]
        self.ctl = [make() for _ in self.tiers]
        self.reset({})

    def reset(self, u: dict[str, float]) -> None:
        """Reset cascade state. `u`: {valve: position} initial plant valve positions."""
        self.cmd: dict[str, float] = {k: float(v) for k, v in u.items()}
        self.at: dict[str, int] = {}
        self.last: list[Optional[tuple[np.ndarray, np.ndarray, np.ndarray]]] = [None] * len(self.tiers)
        for c in self.ctl:
            if hasattr(c, "reset"):
                c.reset()

    def _sat(self, row: str) -> int:
        s = [self.at.get(n, 0) * g for n, g in self.pairs.get(row, ())]
        if not s:
            return 0
        if min(s) > 0:
            return 1
        if max(s) < 0:
            return -1
        return 0

    def step(self, k: int, y: dict[str, float], sp: dict[str, float]) -> dict[str, float]:
        """Advance one base tick `k` given measurements `y` and top-level setpoints `sp`."""
        for n, (t, c) in enumerate(zip(self.tiers, self.ctl)):
            if k % t["every"]:
                continue
            rows, mvs = t["rows"], t["mvs"]
            names = [r["name"] for r in rows]
            for m in mvs:
                if m["name"] in self.writer:
                    self.cmd.setdefault(m["name"], float(y[m["name"]]))
            v = np.array([y[q] for q in names], dtype=np.float64)
            tg = np.array([self.cmd[q] if q in self.writer else sp.get(q, y[q]) for q in names], dtype=np.float64)
            u = np.array([self.cmd[m["name"]] for m in mvs], dtype=np.float64)
            lo = np.array([m["lo"] for m in mvs], dtype=np.float64)
            hi = np.array([m["hi"] for m in mvs], dtype=np.float64)
            for j, m in enumerate(mvs):
                if m["name"] in self.writer:
                    lo[j], hi[j] = narrow(
                        lo[j],
                        hi[j],
                        np.float64(y[m["name"]]),
                        self.band[m["name"]],
                        self._sat(m["name"]),
                    )
            slew = np.array([m["slew"] for m in mvs], dtype=np.float64)
            pv, ptg, pu = self.last[n] if self.last[n] is not None else (v, tg, u)
            self.last[n] = (v, tg, u)

            ncv, nmv = len(rows), len(mvs)
            trk = np.array([float(r.get("track", 1.0)) for r in rows], dtype=np.float64)
            dv = np.array([float(r.get("dv", 0.0)) for r in rows], dtype=np.float64)
            zon = np.clip(1.0 - trk - dv, 0.0, 1.0)
            rlo = np.array([float(r["lo"]) for r in rows], dtype=np.float64)
            rhi = np.array([float(r["hi"]) for r in rows], dtype=np.float64)
            rband = np.array([float(r["band"]) for r in rows], dtype=np.float64)
            scale = np.where(trk > 0, rband, np.maximum((rhi - rlo) / 2.0, 1e-12))
            pairing = np.zeros((ncv, nmv), dtype=np.float64)
            for j, m in enumerate(mvs):
                p_name = m.get("pair")
                if p_name is not None and p_name in names:
                    pairing[names.index(p_name), j] = 1.0

            obs = O.build_obs(
                y=v,
                prev_y=pv,
                target=tg,
                prev_target=ptg,
                lo=rlo,
                hi=rhi,
                scale=scale,
                cv_mask=np.ones(ncv, dtype=np.float64),
                cv_is_tracked=trk,
                cv_is_zone=zon,
                cv_is_dv=dv,
                cv_known=np.ones(ncv, dtype=np.float64),
                cv_age=np.zeros(ncv, dtype=np.float64),
                cv_priority=np.array([float(r.get("weight", 1.0)) for r in rows], dtype=np.float64),
                cv_zone_weight=np.array(
                    [float(r.get("zone_weight", r.get("weight", 1.0))) for r in rows], dtype=np.float64
                ),
                u=u,
                prev_u=pu,
                u_lo=lo,
                u_hi=hi,
                slew=slew,
                mv_mask=np.ones(nmv, dtype=np.float64),
                pairing=pairing,
                gain_sign=np.array([float(m.get("sign", 1.0)) for m in mvs], dtype=np.float64),
                dt=np.float64(t["dt"]),
                units=self.units,  # type: ignore[arg-type]
                unpaired=self.unpaired,
            )
            a = np.asarray(c.step(obs), dtype=np.float64)[:nmv]
            u = u + np.clip(np.clip(u + a * slew, lo, hi) - u, -slew, slew)
            for m, x, l_val, h_val in zip(mvs, u, lo, hi):
                self.cmd[m["name"]] = float(x)
                self.at[m["name"]] = int(x >= h_val - 1e-9) - int(x <= l_val + 1e-9)
        return {q: self.cmd[q] for q in self.valves}


class Pair:
    """Two tiers of a batched controller (slow and fast) joined via the `narrow` limit rule.

    `make()` builds one controller instance (called twice so slow and fast share weights and
    nothing else). `narrow_fn(batch, lo, hi)` optionally returns a view of `batch` with narrowed
    MV bounds; `observe_fn(batch, st, k)` rebuilds the slow tier's observation on that view.
    """

    def __init__(
        self,
        make: Callable[[], Any],
        rule: bool = True,
        fast: Optional[Callable[[], Any]] = None,
        *,
        narrow_fn: Optional[Callable[[Any, Any, Any], Any]] = None,
        observe_fn: Optional[Callable[[Any, Any, int], Any]] = None,
    ) -> None:
        self.rule = bool(rule)
        self.seen: Optional[tuple[Any, Any, Any]] = None
        self.narrow_fn = narrow_fn
        self.observe_fn = observe_fn
        self.slow = _Slow(self, make())
        self.fast = _Fast(self, (fast or make)())


class _Fast:
    def __init__(self, pair: Pair, ctl: Any) -> None:
        self.pair = pair
        self.ctl = ctl

    def reset(self, view: Any) -> None:
        self.pair.seen = None
        if hasattr(self.ctl, "reset"):
            self.ctl.reset(view)

    def __call__(self, view: Any, fst: Any, k: int, obs: Any) -> Any:
        row = view.ex.frow
        y_src = fst["y"] if isinstance(fst, dict) else fst.y
        band_src = fst["band"] if isinstance(fst, dict) else fst.band
        sat_src = fst["sat"] if isinstance(fst, dict) else fst.sat
        if type(y_src).__module__.startswith("torch"):
            import torch

            self.pair.seen = (
                torch.gather(y_src, 1, row),
                torch.gather(band_src, 1, row),
                sat_src.clone(),
            )
        else:
            self.pair.seen = (
                np.take_along_axis(y_src, row, axis=1),
                np.take_along_axis(band_src, row, axis=1),
                np.array(sat_src, copy=True),
            )
        return self.ctl(view, fst, k, obs)


class _Slow:
    def __init__(self, pair: Pair, ctl: Any) -> None:
        self.pair = pair
        self.ctl = ctl

    def reset(self, batch: Any) -> None:
        if hasattr(self.ctl, "reset"):
            self.ctl.reset(batch)

    def __call__(self, batch: Any, st: Any, k: int, obs: Any) -> Any:
        if not self.pair.rule or self.pair.seen is None or self.pair.narrow_fn is None:
            return self.ctl(batch, st, k, obs)
        y, band, sat = self.pair.seen
        t = batch.task(batch.seg_at(k))
        ulo, uhi = t["ulo"], t["uhi"]
        if type(ulo).__module__.startswith("torch"):
            y_c = y.to(ulo.dtype)
            b_c = band.to(ulo.dtype)
        else:
            y_c, b_c = y, band
        nlo, nhi = narrow(ulo, uhi, y_c, b_c, sat)
        px = self.pair.narrow_fn(batch, nlo, nhi)
        obs_n = self.pair.observe_fn(px, st, k) if self.pair.observe_fn is not None else obs
        act = self.ctl(px, st, k, obs_n)
        return px.move(st, act, k) if hasattr(px, "move") else act
