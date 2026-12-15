"""Regression tests for Issue #345: separate tracking priority and zone weight across H-Flash & field_adapt."""
from __future__ import annotations

import json
import numpy as np
import torch

import hflash
from hflash.bench.suites import build_suite_batches
from hflash.protocol.obs import OBS_KEYS, apply_permutation, build_obs
import aio.field_adapt as fa
from aio.field_adapt import (
    FIELD_EPISODE_ARCHIVE_VERSION,
    FIELD_EPISODE_ARCHIVE_VERSION_SCALED,
    FIELD_EPISODE_ARCHIVE_VERSION_ZONE_WEIGHT,
    FieldEpisode,
    FieldTelemetryRecorder,
    OnlineFieldLearner,
    PublicWorldTTTHead,
    audit_world_pred_scale_evidence,
    load_field_episode,
    public_step_cost,
    save_field_episode,
)
from aio.m2_net import AIOM2Net, encode_public_obs_m2


def _rewrite_archive(src_path, dst_path, mutate_fn):
    with np.load(src_path, allow_pickle=False) as orig:
        arrs = {k: orig[k].copy() for k in orig.files}
    meta = json.loads(arrs["__meta_utf8__"].tobytes().decode("utf-8"))
    meta.pop("payload_sha256", None)
    mutate_fn(meta, arrs)
    sha = fa._archive_payload_sha256(meta, {k: v for k, v in arrs.items() if k != "__meta_utf8__"})
    meta_full = {**meta, "payload_sha256": sha}
    arrs["__meta_utf8__"] = np.frombuffer(
        json.dumps(meta_full, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8"),
        dtype=np.uint8,
    ).copy()
    np.savez(dst_path, **arrs)


def test_345_verbatim_synth12x5_zone_cost_and_zero_net_input_drift():
    """Exact #345 reproducer: all 6,700 live known zones carry weight 1.0, 305 spills affect cost, and NN inputs stay bit-identical."""
    torch.set_num_threads(1)
    (b,) = build_suite_batches("synth-12x5", n_units=32, n_windows=1, seed=57888101, device="cpu")
    s = hflash.reset(b)
    rec = FieldTelemetryRecorder(units="physical", action_source="confirmed_command")
    seen = paid_prio = paid_zw = outside = 0
    max_spill_gap = 0.0
    max_hi_gap = 0.0
    first_gap = None
    spill_steps = 0

    for t in range(96):
        o = hflash.observe(b, s, t, units="physical", apply_phys_map=False)
        assert "cv_zone_weight" in OBS_KEYS and "cv_zone_weight" in o
        if t == 0:
            # Neural network input encoder must remain 100% bit-identical to pre-#345 obs without cv_zone_weight
            o_no_zw = {k: v for k, v in o.items() if k != "cv_zone_weight"}
            enc0 = encode_public_obs_m2(o, units="physical")
            enc1 = encode_public_obs_m2(o_no_zw, units="physical")
            for a0, a1 in zip(enc0, enc1):
                assert torch.equal(a0, a1)

        a = torch.zeros_like(o["mv_mask"])
        z = (o["cv_mask"] > 0.5) & (o["cv_is_zone"] > 0.5) & (o["cv_known"] > 0.5)
        live = ~(s.tripped | s.fail)
        known = z & live[:, None]
        seen += int(known.sum())
        paid_prio += int((known & (o["cv_priority"] > 0)).sum())
        paid_zw += int((known & (o["cv_zone_weight"] > 0)).sum())

        y = o["cv_value"]
        proj = y.clamp(min=o["cv_lo"], max=o["cv_hi"])
        spill = known & (y != proj)
        outside += int(spill.sum())
        inside = {**o, "cv_value": torch.where(spill, proj, y)}
        c = public_step_cost(o, a)
        assert torch.isfinite(c).all()
        if spill.any():
            spill_steps += 1
            diff = c - public_step_cost(inside, a)
            hi = public_step_cost(o, a, zone_weight=1000.0) - c
            if first_gap is None:
                i, j = spill.nonzero()[0].tolist()
                assert (t, i, j) == (0, 30, 8)
                first_gap = float(diff[i])
            max_spill_gap = max(max_spill_gap, float(diff.abs().max()))
            max_hi_gap = max(max_hi_gap, float(hi.abs().max()))
        rec.record(o, a, step_index=t)
        s, _ = hflash.step(b, s, a, t)

    assert seen == 6700
    assert paid_prio == 0
    assert paid_zw == 6700
    assert outside == 305
    assert spill_steps == 94
    assert first_gap is not None and abs(first_gap - 0.20156221) < 1e-5
    assert abs(max_spill_gap - 2662.2041) < 1e-2
    assert max_hi_gap > 1e5

    ep = rec.build_episode()
    assert ep.zone_weight_source == "explicit"
    assert ep.has_ambiguous_zone_weights() is False
    zw, ambig, src = ep.resolve_zone_weights()
    assert src == "explicit" and ambig is False
    assert float((ep.cm * ep.is_zon * ep.known * zw).sum().item()) == 6700.0


def test_345_zone_cost_semantics_and_external_zero_preservation():
    """Verify inside-zone=0, +1 tol violation > 0, disabled/missing/padding/DV=0, and external 0 never coerced to 1."""
    torch.set_num_threads(1)

    def _make_obs(y_vals, *, prio=(1.0, 0.0, 0.0, 0.0), zw=(0.0, 1.0, 0.0, 1.0), known=(1.0, 1.0, 1.0, 1.0), mask=(1.0, 1.0, 1.0, 1.0), is_dv=(0.0, 0.0, 0.0, 1.0), pass_zw=True):
        kw = dict(
            y=torch.tensor([y_vals], dtype=torch.float32),
            prev_y=torch.tensor([y_vals], dtype=torch.float32),
            target=torch.tensor([[0.5, 0.5, 0.5, 0.5]], dtype=torch.float32),
            prev_target=torch.tensor([[0.5, 0.5, 0.5, 0.5]], dtype=torch.float32),
            lo=torch.tensor([[0.0, 0.2, 0.2, 0.2]], dtype=torch.float32),
            hi=torch.tensor([[1.0, 0.8, 0.8, 0.8]], dtype=torch.float32),
            scale=torch.tensor([[0.1, 0.3, 0.3, 0.3]], dtype=torch.float32),
            tol=torch.tensor([[0.1, 0.1, 0.1, 0.1]], dtype=torch.float32),
            cv_mask=torch.tensor([mask], dtype=torch.float32),
            cv_is_tracked=torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float32),
            cv_is_zone=torch.tensor([[0.0, 1.0, 1.0, 0.0]], dtype=torch.float32),
            cv_is_dv=torch.tensor([is_dv], dtype=torch.float32),
            cv_known=torch.tensor([known], dtype=torch.float32),
            cv_age=torch.zeros((1, 4), dtype=torch.float32),
            cv_priority=torch.tensor([prio], dtype=torch.float32),
            u=torch.tensor([[0.5]], dtype=torch.float32),
            prev_u=torch.tensor([[0.5]], dtype=torch.float32),
            u_lo=torch.tensor([[0.0]], dtype=torch.float32),
            u_hi=torch.tensor([[1.0]], dtype=torch.float32),
            slew=torch.tensor([[0.1]], dtype=torch.float32),
            mv_mask=torch.tensor([[1.0]], dtype=torch.float32),
            pairing=torch.tensor([[[1.0], [0.0], [0.0], [0.0]]], dtype=torch.float32),
            gain_sign=torch.tensor([[1.0]], dtype=torch.float32),
            dt=torch.tensor([1.0], dtype=torch.float32),
            units="physical",
        )
        if pass_zw:
            kw["cv_zone_weight"] = torch.tensor([zw], dtype=torch.float32)
        return build_obs(**kw)

    a0 = torch.zeros((1, 1), dtype=torch.float32)
    # 1. Moving inside [0.2, 0.8] on active zone CV 1 pays 0 zone penalty
    o_in1 = _make_obs([0.5, 0.30, 0.95, 0.95])  # CV2 disabled (zw=0), CV3 is DV
    o_in2 = _make_obs([0.5, 0.70, 0.95, 0.95])
    c_in1 = float(public_step_cost(o_in1, a0).item())
    c_in2 = float(public_step_cost(o_in2, a0).item())
    assert c_in1 == 0.0 and c_in2 == 0.0

    # 2. Violating outside by +1 tol vs +2 tol strictly increases cost
    o_out1 = _make_obs([0.5, 0.90, 0.95, 0.95])  # +1 tol outside 0.8
    o_out2 = _make_obs([0.5, 1.00, 0.95, 0.95])  # +2 tol outside 0.8
    c_out1 = float(public_step_cost(o_out1, a0).item())
    c_out2 = float(public_step_cost(o_out2, a0).item())
    assert 0.0 < c_out1 < c_out2

    # 3. Missing (cv_known=0), padded (cv_mask=0), disabled (cv_zone_weight=0), and DV (cv_is_dv=1) pay 0
    o_miss = _make_obs([0.5, 1.00, 1.00, 1.00], known=(1.0, 0.0, 1.0, 1.0))
    o_pad = _make_obs([0.5, 1.00, 1.00, 1.00], mask=(1.0, 0.0, 1.0, 1.0))
    o_dis = _make_obs([0.5, 1.00, 1.00, 1.00], zw=(0.0, 0.0, 0.0, 1.0))
    assert float(public_step_cost(o_miss, a0).item()) == 0.0
    assert float(public_step_cost(o_pad, a0).item()) == 0.0
    assert float(public_step_cost(o_dis, a0).item()) == 0.0

    # 4. External site omitting cv_zone_weight with explicit prio=0 MUST NOT coerce 0 to 1!
    o_ext_build = _make_obs([0.5, 1.00, 1.00, 1.00], prio=(1.0, 0.0, 0.0, 0.0), pass_zw=False)
    assert float(o_ext_build["cv_zone_weight"][0, 1].item()) == 0.0
    assert float(public_step_cost(o_ext_build, a0).item()) == 0.0
    o_ext_raw = {k: v for k, v in o_ext_build.items() if k != "cv_zone_weight"}
    assert float(public_step_cost(o_ext_raw, a0).item()) == 0.0

    # 5. Permutation preserves cv_zone_weight alignment
    op = apply_permutation(o_in1, row_perm=torch.tensor([1, 2, 3, 0]))
    assert torch.allclose(op["cv_zone_weight"], torch.tensor([[1.0, 0.0, 0.0, 0.0]]))


def test_345_archive_v3_legacy_disambiguation_and_269_scale_audit(tmp_path):
    """Verify v3 archive gating, legacy ambiguous rejection vs certified upgrade, and #265/#269 zone scale audit."""
    torch.set_num_threads(1)
    dev = torch.device("cpu")
    (b,) = build_suite_batches("synth-12x5", n_units=32, n_windows=1, seed=57888101, device="cpu")
    q = b.select_units([30])  # unit 30 has active zone CVs (including violating CV 8)
    st = hflash.reset(q)
    rec = FieldTelemetryRecorder(units="physical", source_id="s-zone30", unit_ids=["u30"])
    rec_conv = FieldTelemetryRecorder(
        units="normalized", source_id="s-zone30", unit_ids=["u30"], constant_physical_tol=True
    )
    for k in range(65):
        o_p = hflash.observe(q, st, k, units="physical", apply_phys_map=False)
        o_n = hflash.observe(q, st, k, units="normalized", apply_phys_map=False)
        a = torch.full((1, q.nmv), 0.10 if (k % 20 < 10) else -0.10, dtype=torch.float32)
        rec.record(o_p, a, step_index=k)
        rec_conv.record(o_n, a, step_index=k)
        st, out = hflash.step(q, st, a.to(dtype=q.dtype), k)
        if bool((out.trip | out.fail).any()):
            st = hflash.resume(q, st)

    ep = rec.build_episode()
    ep_conv = rec_conv.build_episode()
    assert ep.zone_weight is not None and ep.zone_weight_source == "explicit"

    # 1. v3 archive gating for active zone weights (and combined coord_scale + zone_weight)
    p_v3 = tmp_path / "ep_v3.npz"
    m_v3 = save_field_episode(p_v3, ep)
    assert m_v3["schema_version"] == FIELD_EPISODE_ARCHIVE_VERSION_ZONE_WEIGHT == 3
    assert m_v3.get("required_capabilities") == ["zone_weight"]
    ld_v3 = load_field_episode(p_v3)
    assert ld_v3.zone_weight_source == "explicit"
    assert ld_v3.zone_weight is not None and torch.equal(ld_v3.zone_weight, ep.zone_weight)

    p_v3c = tmp_path / "ep_v3_conv.npz"
    m_v3c = save_field_episode(p_v3c, ep_conv)
    assert m_v3c["schema_version"] == FIELD_EPISODE_ARCHIVE_VERSION_ZONE_WEIGHT == 3
    assert m_v3c.get("required_capabilities") == ["coord_scale", "zone_weight"]

    # 2. Simulated pre-#345 v1 archive (no zone_weight tensor, no zone_weight_source, active zones with prio=0)
    p_leg = tmp_path / "ep_legacy_v1.npz"

    def _strip_zw(m, arrs):
        m["schema_version"] = FIELD_EPISODE_ARCHIVE_VERSION
        m.pop("required_capabilities", None)
        m["episode"].pop("zone_weight_source", None)
        m["episode"]["tensors"].pop("zone_weight", None)
        arrs.pop("t_zone_weight", None)

    _rewrite_archive(p_v3, p_leg, _strip_zw)
    ld_leg = load_field_episode(p_leg)
    assert ld_leg.zone_weight is None
    assert ld_leg.zone_weight_source == "legacy_ambiguous"
    assert ld_leg.has_ambiguous_zone_weights() is True
    # Must NOT silently coerce unknown zeros to 1.0!
    zw_leg, ambig_leg, _ = ld_leg.resolve_zone_weights()
    assert ambig_leg is True and float(zw_leg.sum().item()) == 0.0

    # OnlineFieldLearner refuses silent promotion on ambiguous legacy zero-prio zone episode
    torch.manual_seed(929)
    net = AIOM2Net(d=32, n_layers=2, n_heads=4, d_pair=16, n_plan_iters=2, window=64, lags=(1, 2, 4, 8, 12), max_lag=12).to(dev)
    lrn = OnlineFieldLearner(net, rank=4, device=dev, amp=False)
    rep_ambig = lrn.adapt_from_episodes([ld_leg], ttt_steps=2, policy_steps=1, val_frac=20 / 65)
    assert rep_ambig.promoted is False and rep_ambig.holdout_verified is False
    assert rep_ambig.reason == "unverifiable:ambiguous_legacy_zone_weight"

    # Explicit disambiguation: hflash_tracking_only restores active zone weights & updates step_cost!
    ep_hf = ld_leg.with_zone_weights(source="hflash_tracking_only")
    assert ep_hf.zone_weight_source == "hflash_tracking_only"
    assert ep_hf.has_ambiguous_zone_weights() is False
    assert torch.equal(ep_hf.zone_weight, ep.zone_weight)
    assert torch.allclose(ep_hf.step_cost, ep.step_cost, atol=1e-5)

    # Explicit disambiguation: shared_priority keeps external explicit 0 as intentionally disabled
    ep_ext = ld_leg.with_zone_weights(source="shared_priority")
    assert ep_ext.zone_weight_source == "shared_priority"
    assert ep_ext.has_ambiguous_zone_weights() is False
    assert float(ep_ext.zone_weight.sum().item()) == 0.0

    # 3. #265/#269 scale audit now catches boundary-clamped zone CVs on legacy 'tol'-unit heads!
    tol_head = PublicWorldTTTHead(d=32, d_pair=16, output_units="tol")
    ep_zone_clamped = FieldEpisode(
        **{f: getattr(ep, f).clone() if torch.is_tensor(getattr(ep, f)) else getattr(ep, f) for f in fa._FIELD_EPISODE_TENSOR_FIELDS},
        units=ep.units,
        raw_band_over_tol=None,
        zone_weight=ep.zone_weight.clone(),
        zone_weight_source="explicit",
        scale_mode=ep.scale_mode,
        scale_verifiable=ep.scale_verifiable,
    )
    # Set all tracked rows to strictly interior band_over_tol=5.0, and active zone rows to clamped boundary 200.0
    ep_zone_clamped.band_over_tol = torch.where(
        ep_zone_clamped.is_zon > 0.5,
        torch.full_like(ep_zone_clamped.band_over_tol, 200.0),
        torch.full_like(ep_zone_clamped.band_over_tol, 5.0),
    )
    ev_zone = audit_world_pred_scale_evidence(tol_head, ep_zone_clamped)
    assert ev_zone["priceable"] is False and ev_zone["ambiguous_cost_entries"] > 0

    # If those zones are explicitly disabled (zone_weight=0), tracked rows are interior -> priceable=True!
    ep_zone_dis = ep_zone_clamped.with_zone_weights(zone_weight=torch.zeros_like(ep_zone_clamped.prio), recompute_step_cost=False)
    ev_dis = audit_world_pred_scale_evidence(tol_head, ep_zone_dis)
    assert ev_dis["priceable"] is True and ev_dis["ambiguous_cost_entries"] == 0


def test_345_imagined_cost_candidate_flip_and_real_hflash_rollout_check():
    """Verify pricing active zones flips imagined candidate preference AND check real H-Flash rollout consequences."""
    torch.set_num_threads(1)
    dev = torch.device("cpu")
    (b,) = build_suite_batches("synth-12x5", n_units=32, n_windows=1, seed=57888101, device="cpu")
    q = b.select_units([0])
    st = hflash.reset(q)
    # Advance unit 0 with zero moves to t=30 where zone CV 4 violates its lower limit (y < lo)
    t_eval = 30
    z_cv = 4
    for k in range(t_eval):
        st, _ = hflash.step(q, st, torch.zeros((1, q.nmv), dtype=q.dtype), k)
    st_eval = st.clone()
    o_eval = hflash.observe(q, st_eval, t_eval, units="physical", apply_phys_map=False)
    assert float(o_eval["cv_is_zone"][0, z_cv].item()) > 0.5
    assert float(o_eval["cv_zone_weight"][0, z_cv].item()) == 1.0
    assert float(o_eval["cv_value"][0, z_cv].item()) < float(o_eval["cv_lo"][0, z_cv].item())

    # Record a 4-step snippet starting at t_eval under zero moves
    rec = FieldTelemetryRecorder(units="physical", source_id="s-cand-u0", unit_ids=["u0"])
    st_rec = st_eval.clone()
    for dk in range(4):
        ok = hflash.observe(q, st_rec, t_eval + dk, units="physical", apply_phys_map=False)
        a_zero = torch.zeros((1, q.nmv), dtype=torch.float32)
        rec.record(ok, a_zero, step_index=t_eval + dk)
        st_rec, _ = hflash.step(q, st_rec, a_zero.to(dtype=q.dtype), t_eval + dk)
    ep_on = rec.build_episode()
    ep_off = ep_on.with_zone_weights(zone_weight=torch.zeros_like(ep_on.prio), recompute_step_cost=True)

    # Measure true multi-horizon [H=1, 4, 16] calm step sensitivities + baseline drift at t_eval (test probe only)
    horizons = (1, 4, 16)
    band_eval = o_eval["cv_band"][0].clamp_min(1e-12)
    base_y = {}
    s_b = st_eval.clone()
    for h in range(1, max(horizons) + 1):
        s_b, _ = hflash.step(q, s_b, torch.zeros((1, q.nmv), dtype=q.dtype), t_eval + h - 1, calm=True)
        if h in horizons:
            base_y[h] = s_b.yt[0].clone()
    drift = torch.stack([(base_y[h] - st_eval.yt[0]) / band_eval for h in horizons], dim=-1).float()  # (ncv, 3)
    sens = torch.zeros((q.ncv, q.nmv, len(horizons)), dtype=torch.float32)
    for m_i in range(q.nmv):
        sm = st_eval.clone()
        ap = torch.zeros((1, q.nmv), dtype=q.dtype)
        ap[0, m_i] = 1.0
        for h in range(1, max(horizons) + 1):
            sm, _ = hflash.step(q, sm, ap if h == 1 else torch.zeros_like(ap), t_eval + h - 1, calm=True)
            if h in horizons:
                hi = horizons.index(h)
                sens[:, m_i, hi] = ((sm.yt[0] - base_y[h]) / band_eval).float()

    # Pick the MV with strongest 16-step sensitivity on zone CV 4 (y < lo -> positive dy relieves violation!)
    m_best = int(sens[z_cv, :, 2].abs().argmax().item())
    sign_relief = 1.0 if float(sens[z_cv, m_best, 2].item()) > 0.0 else -1.0
    assert abs(float(sens[z_cv, m_best, 2].item())) > 0.05

    # Convert physical-MV sensitivity into canonical action frame (s_sign) used by _compute_imagined_cost
    gs = o_eval["gain_sign"][0].float()
    s_sign = torch.where(gs < -0.5, -torch.ones_like(gs), torch.ones_like(gs))
    sens_can = sens * s_sign[None, :, None]

    class _ExactLinearProbeHead(torch.nn.Module):
        output_units = "band"

        def __init__(self, d0: torch.Tensor, S: torch.Tensor):
            super().__init__()
            self.register_buffer("d0", d0)
            self.register_buffer("S", S)

        def forward(self, h_cv, z_pair, a_in, cm, mm):
            return self.d0[None, None, :, :] + torch.einsum("ijk,btj->btik", self.S, a_in)

    torch.manual_seed(7)
    net = AIOM2Net(d=16, n_layers=1, n_heads=2, d_pair=8, n_plan_iters=1, window=8, lags=(1, 2), max_lag=2).to(dev)
    lrn = OnlineFieldLearner(net, rank=2, device=dev, amp=False)
    head = _ExactLinearProbeHead(drift, sens_can)
    h_dummy = torch.zeros((1, 4, q.ncv, 16), dtype=torch.float32)
    z_dummy = torch.zeros((1, 4, q.ncv, q.nmv, 8), dtype=torch.float32)

    a_pub_hold = torch.zeros((1, q.nmv), dtype=torch.float32)
    a_pub_relief = torch.zeros((1, q.nmv), dtype=torch.float32)
    a_pub_relief[0, m_best] = sign_relief * 1.0
    a_pub_worse = -a_pub_relief

    def _to_can_seq(a_pub):
        return (a_pub * s_sign[None, :])[:, None, :].expand(1, 4, q.nmv).contiguous()

    cands_pub = {"hold": a_pub_hold, "relief": a_pub_relief, "worse": a_pub_worse}
    j_off = {
        name: float(lrn._compute_imagined_cost(ep_off, h_dummy, z_dummy, _to_can_seq(ap), 0, 4, ttt_head=head).item())
        for name, ap in cands_pub.items()
    }
    j_on = {
        name: float(lrn._compute_imagined_cost(ep_on, h_dummy, z_dummy, _to_can_seq(ap), 0, 4, ttt_head=head).item())
        for name, ap in cands_pub.items()
    }
    # Pricing active zones flips preferred candidate from `hold` (when zones are invisible) to `relief`!
    assert j_off["hold"] < j_off["relief"] < j_off["worse"]
    assert j_on["relief"] < j_on["hold"] < j_on["worse"]
    assert (j_on["worse"] - j_on["relief"]) > (j_off["worse"] - j_off["relief"]) + 0.1

    # Roll out ALL candidate actions in real H-Flash from st_eval and record real trips, zone violation, and loss
    def _rollout_real(act_vec):
        s_r = st_eval.clone()
        tot_viol = 0.0
        tot_loss = 0.0
        tripped = False
        for dk in range(16):
            s_r, out_r = hflash.step(q, s_r, act_vec if dk == 0 else torch.zeros_like(act_vec), t_eval + dk)
            tripped = tripped or bool((out_r.trip | out_r.fail).any().item())
            tot_viol += float(out_r.viol[0, z_cv].item())
            tot_loss += float(out_r.loss[0].item())
        return tripped, tot_viol, tot_loss

    tr_rel, viol_rel, loss_rel = _rollout_real(a_pub_relief.to(dtype=q.dtype))
    tr_hold, viol_hold, loss_hold = _rollout_real(a_pub_hold.to(dtype=q.dtype))
    tr_wrs, viol_wrs, loss_wrs = _rollout_real(a_pub_worse.to(dtype=q.dtype))
    assert not tr_rel and not tr_hold and not tr_wrs
    assert viol_rel < viol_hold < viol_wrs
    assert loss_rel < loss_hold < loss_wrs
