"""Regression tests for M.2/M.3 teacher supervision, termination masking, and chunk invariance.

Covers:
  - #226: Decoupled fixed-horizon dynamic supervision invariant to batch-neighbor planning horizon.
  - #227: Global-batch denominators & per-unit active-branch masking in `train_tree_rl_step_m2`.
  - #228: Safe-first AWR winner selection & alive-only PPO advantages / post-termination masking.
  - #233: Explicit `alive_before` / `first_term_k` / `term_cause`, NaN-safe dead-suffix masking,
          future-endpoint masking across terminations, and empty-step optimizer skip in base training.
  - #234: Exact global-batch denominators & permutation/micro-batch invariance in `train_base_step_m2`.
  - #239: Unclamped matched-horizon matched-start Hold verification & separated post-probe eligibility.
  - #246: Scale-consistent DMC query bound to linearization `sr.scale0` metadata.
"""
from __future__ import annotations

import copy
import math
from copy import deepcopy

import pytest
import torch

import hflash
import aio.m2_env as m2_env
import aio.m2_train as m2_train
from aio.m2_env import AdaptiveCausalOracleM2
from aio.m2_net import AIOM2Net, AuxWorldHeadsM2, CF_M2, MF_M2, encode_public_obs_m2
from aio.m3_net import AIOM3Net
from aio.m2_train import (
    ReadyBatch,
    _score_and_select_tree_branches_m2,
    collect_base_and_tree_m2,
    train_base_step_m2,
    train_tree_rl_step_m2,
)
from hflash.bench.suites import build_suite_batches
from hflash.control.dmc import step_responses
from hflash.core.types import L_FAIL
from hflash.plants.mech_builder import build_mech


def _tiny_m2(seed: int = 32791) -> AIOM2Net:
    torch.manual_seed(seed)
    return AIOM2Net(
        d=48, n_layers=4, n_heads=4, d_pair=16, n_plan_iters=2, window=96, lags=(1, 2, 4, 8, 16), max_lag=16
    ).eval()


def _tiny_m3(seed: int = 32791) -> AIOM3Net:
    torch.manual_seed(seed)
    return AIOM3Net(
        d=48, n_layers=2, n_heads=4, d_pair=16, n_plan_iters=2, window=96, lags=(1, 2, 4, 8, 16), max_lag=16
    ).eval()


def _flat_grads(module: torch.nn.Module) -> torch.Tensor:
    return torch.cat([
        (p.grad.detach().reshape(-1) if p.grad is not None else torch.zeros_like(p).reshape(-1))
        for p in module.parameters()
    ])


def test_226_dynamic_supervision_invariant_to_neighbor_horizon() -> None:
    """#226: Switching a batch neighbor from short to long dead-time must not alter unit 0 targets."""
    torch.set_num_threads(1)
    cpu = torch.device("cpu")
    b, = build_suite_batches("synth-48x20", n_units=16, n_windows=1, seed=503001, device="cpu")

    def run(neighbor: int):
        q = b.select_units(torch.tensor([2, neighbor]))
        s = hflash.reset(q)
        teacher = AdaptiveCausalOracleM2(horizon=80)
        fixed = AdaptiveCausalOracleM2(horizon=128)
        fixed.reset(q)
        fixed._sr = step_responses(q.freeze_at(0), seg=0, k=0, horizon=128, state=s, apply_public_perm=False)
        z = torch.zeros(2, q.nmv, dtype=q.dtype)
        for t in range(13):
            obs = hflash.observe(q, s, t, units="normalized", unpaired=False)
            teacher.ensure_linearized(q, s, t)
            if t < 12:
                s, _ = hflash.step(q, s, z, t, guard_mode="fixed")
        _, _, _, cm, mm, sign = encode_public_obs_m2(obs, z, device=cpu, dtype=torch.float32, units="normalized")
        assert cm[0, 41] * mm[0, 5] == 1
        g_t, p_t, r_t = teacher.extract_step_response_targets(q, sign, mm, 12)
        g_f, p_f, r_f = fixed.extract_step_response_targets(q, sign, mm, 12)
        return (g_t[0], p_t[0], r_t[0]), (g_f[0], p_f[0], r_f[0])

    (g1, p1, r1), (gf1, pf1, rf1) = run(1)
    (g0, p0, r0), (gf0, pf0, rf0) = run(0)

    # Full unit-0 tensors must agree across neighbor [2,1] vs [2,0] and match fixed L=128
    torch.testing.assert_close(g1, g0, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(p1, p0, atol=1e-4, rtol=1e-4)
    assert torch.equal(r1, r0)
    torch.testing.assert_close(g1, gf1, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(p1, pf1, atol=1e-4, rtol=1e-4)
    assert torch.equal(r1, rf1)
    # Exact channel from #226
    assert abs(g1[41, 5].item() - g0[41, 5].item()) < 1e-5
    assert r1[41, 5].item() == 0.0 and r0[41, 5].item() == 0.0


def test_227_tree_rl_micro_units_permutation_and_active_branch_isolation() -> None:
    """#227: Tree RL gradients and losses must be invariant to micro_units, branch chunking, and unit order."""
    torch.set_num_threads(1)
    cpu = torch.device("cpu")

    class Scalar(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.theta = torch.nn.Parameter(torch.zeros(()))

        def forward_seq(self, cv, mv, pair, cm, mm, **kw):
            return self.theta.expand_as(mm), torch.zeros_like(mm), None, None, None, None

    class NoUpdate:
        def zero_grad(self, **kw) -> None:
            pass

        def step(self) -> None:
            pass

    def grad_scalar(chunk: int, ppo: bool, gap: float, awr: float) -> float:
        p = Scalar()
        B, K, T = 2, 7, 16
        d = (B, K, T)
        x = torch.zeros(*d, 1)
        x[:, 1, :, 0] = torch.tensor([[0.06], [-0.03]])
        adv = torch.zeros(*d)
        adv[:, 1], adv[:, 2] = 1.0, -1.0
        rec = dict(
            k0=0, H=T, credit_len=T, t_credit_w=torch.ones(T),
            Bf=B, K_pol=K, n_ppo_br=4, idx_b=torch.arange(B),
            cv_obs=torch.zeros(*d, 1, CF_M2), mv_obs=torch.zeros(*d, 1, MF_M2),
            pair=torch.ones(*d, 1, 1), cm=torch.ones(*d, 1), mm=torch.ones(*d, 1),
            a_raw=x, a_exec=x.tanh(), old_lp=torch.zeros(*d), adv=adv,
            best_g=torch.ones(B, dtype=torch.long),
            gap_w=torch.tensor([1.0, gap]), awr_w=torch.tensor([1.0, awr]),
        )
        train_tree_rl_step_m2(
            p, Scalar(), NoUpdate(), dict(ncv=1, nmv=1), rec,
            micro_units=chunk, ppo_coef=float(ppo), awr_coef=float(not ppo),
            kl_coef=0.0, std_anchor_coef=0.0, snap_old_lp=True, cache_ema=False,
            amp=False, device=cpu,
        )
        return float(p.theta.grad.item())

    for ppo, gap, awr in [(True, 1.0, 1.0), (True, 6.0, 1.0), (False, 1.0, 1.0), (False, 6.0, 1.0), (False, 1.0, 2.2)]:
        g1 = grad_scalar(1, ppo, gap, awr)
        g2 = grad_scalar(2, ppo, gap, awr)
        assert abs(g1 - g2) < 1e-6, f"Mismatch for ppo={ppo}, gap={gap}, awr={awr}: {g1} vs {g2}"

    # Full AIOM2Net test: distinct winning branches per unit, KL + std_anchor enabled, uneven chunks & permutation
    B, K, T, ncv, nmv = 5, 7, 16, 4, 2
    g_rng = torch.Generator().manual_seed(12345)
    base_pol = _tiny_m2(77)
    base_ema = _tiny_m2(88)
    mm = torch.ones(B, K, T, nmv)
    mm[0, :, :, 1] = 0.0  # different active MV counts
    alive = torch.ones(B, K, T, dtype=torch.bool)
    alive[2, 1, 9:] = False  # early termination on unit 2 branch 1
    alive[4, 4, 12:] = False  # early termination on unit 4 branch 4
    a_raw = torch.randn(B, K, T, nmv, generator=g_rng) * 0.3
    adv = torch.randn(B, K, T, generator=g_rng)
    adv[:, 0, :] = 0.0
    adv[:, 4:, :] = 0.0
    adv = torch.where(alive, adv, torch.zeros_like(adv))
    rec_full = dict(
        k0=0, H=T, credit_len=T, t_credit_w=torch.linspace(1.0, 0.5, T),
        Bf=B, K_pol=K, n_ppo_br=4, idx_b=torch.arange(B),
        cv_obs=torch.randn(B, K, T, ncv, CF_M2, generator=g_rng) * 0.2,
        mv_obs=torch.randn(B, K, T, nmv, MF_M2, generator=g_rng) * 0.2,
        pair=torch.ones(B, K, T, ncv, nmv),
        cm=torch.ones(B, K, T, ncv),
        mm=mm,
        a_raw=a_raw,
        a_exec=a_raw.tanh() * mm,
        old_lp=torch.zeros(B, K, T),
        alive_before=alive,
        adv=adv,
        best_g=torch.tensor([4, 5, 1, 6, 0], dtype=torch.long),
        gap_w=torch.tensor([1.0, 4.5, 2.2, 6.0, 1.3]),
        awr_w=torch.tensor([1.8, 0.0, 2.2, 0.7, 0.0]),
    )
    perm = [3, 0, 4, 1, 2]

    def run_tree(ids: list[int], mu: int, br_chunk: int, poison_dead_nan: bool = False):
        rec_p = {}
        for k, v in rec_full.items():
            if torch.is_tensor(v) and v.ndim >= 1 and v.shape[0] == B:
                rec_p[k] = v[ids].clone()
            else:
                rec_p[k] = v.clone() if torch.is_tensor(v) else v
        if poison_dead_nan:
            dead_m = ~rec_p["alive_before"]
            rec_p["cv_obs"] = torch.where(dead_m[..., None, None], torch.full_like(rec_p["cv_obs"], float("nan")), rec_p["cv_obs"])
            rec_p["a_raw"] = torch.where(dead_m[..., None], torch.full_like(rec_p["a_raw"], float("nan")), rec_p["a_raw"])
            rec_p["a_exec"] = torch.where(dead_m[..., None], torch.full_like(rec_p["a_exec"], float("nan")), rec_p["a_exec"])
            rec_p["adv"] = torch.where(dead_m, torch.full_like(rec_p["adv"], float("nan")), rec_p["adv"])
        pol = copy.deepcopy(base_pol)
        ema = copy.deepcopy(base_ema)
        opt = torch.optim.SGD(pol.parameters(), lr=0.0)
        stats = train_tree_rl_step_m2(
            pol, ema, opt, dict(ncv=ncv, nmv=nmv), rec_p,
            micro_units=mu, max_branch_chunk=br_chunk,
            ppo_coef=0.45, awr_coef=0.65, kl_coef=0.22, std_anchor_coef=0.06,
            snap_old_lp=True, active_branches_only=True, cache_ema=False,
            amp=False, device=cpu,
        )
        return stats, _flat_grads(pol)

    ref_s, ref_g = run_tree(list(range(B)), mu=5, br_chunk=7)
    for ids, mu, bc, pnan in [
        (list(range(B)), 1, 2, False),
        (list(range(B)), 2, 1, False),
        (list(range(B)), 3, 4, False),
        (perm, 1, 2, False),
        (perm, 2, 3, False),
        (list(range(B)), 2, 2, True),
    ]:
        s, g = run_tree(ids, mu=mu, br_chunk=bc, poison_dead_nan=pnan)
        assert torch.isfinite(g).all()
        rel = float((g - ref_g).norm().item() / max(1e-8, float(ref_g.norm().item())))
        assert rel < 1e-5, f"Tree grad mismatch (mu={mu}, bc={bc}, nan={pnan}): rel={rel}"
        for k in ("l_ppo", "l_awr", "l_kl", "rl_gn"):
            assert abs(s[k] - ref_s[k]) < 1e-4, f"{k} mismatch: {s[k]} vs {ref_s[k]}"

    # All-dead tree record must skip opt.step() completely (even under AdamW with weight_decay!)
    rec_dead = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in rec_full.items()}
    rec_dead["alive_before"] = torch.zeros_like(alive)
    pol_d = copy.deepcopy(base_pol)
    before_w = [p.detach().clone() for p in pol_d.parameters()]
    opt_d = torch.optim.AdamW(pol_d.parameters(), lr=1e-2, weight_decay=0.1)
    st_d = train_tree_rl_step_m2(
        pol_d, copy.deepcopy(base_ema), opt_d, dict(ncv=ncv, nmv=nmv), rec_dead,
        micro_units=1, snap_old_lp=True, cache_ema=False, amp=False, device=cpu,
    )
    assert st_d["rl_gn"] == 0.0 and st_d["skipped_step"] == 1.0
    for b_p, a_p in zip(before_w, pol_d.parameters()):
        assert torch.equal(b_p, a_p)


def test_228_safe_first_winner_and_post_termination_advantage_masking() -> None:
    """#228: Tripped branches never win AWR; post-termination actions receive zero PPO advantage."""
    Bf, K, K_pol, H_f = 4, 8, 7, 160
    br_losses = torch.full((Bf, K, H_f), 7.0)
    br_losses[:, 0] = 4.0
    br_losses[:, 7] = 1.0
    br_dead = torch.zeros(Bf, K, dtype=torch.float32)
    alive_pol = torch.ones(Bf, K_pol, H_f, dtype=torch.bool)

    # Unit 0: late trip on branch 1 at t=159 (lower mean loss 3.22 < 4.0), det is safe -> must NOT win!
    br_dead[0, 1] = 1.0
    br_losses[0, 1, :159] = 0.1
    br_losses[0, 1, 159:] = L_FAIL

    # Unit 1: early trip on branch 1 at t=20 -> t=20 gets negative adv, t=21..credit_len get exact 0.0
    br_dead[1, 1] = 1.0
    br_losses[1, 1, :20] = 0.1
    br_losses[1, 1, 20:] = L_FAIL
    alive_pol[1, 1, 21:] = False
    # Make branch 2 slightly better than branch 3 after t=20 so living-branch PPO contrast is verified
    br_losses[1, 2, :] = 6.0
    br_losses[1, 3, :] = 8.0

    # Unit 2: ALL policy branches trip -> won=False, awr_w=0.0
    br_dead[2, :K_pol] = 1.0
    br_losses[2, :K_pol, 40:] = L_FAIL
    alive_pol[2, :K_pol, 41:] = False

    # Unit 3: det trips late (mean 3.22), Safe-Hold (g=5) stays safe (mean 4.0) -> Safe-Hold rescues!
    br_dead[3, 0] = 1.0
    br_losses[3, 0, :159] = 0.1
    br_losses[3, 0, 159:] = L_FAIL
    br_dead[3, 1:5] = 1.0
    br_losses[3, 1:5, 50:] = L_FAIL
    alive_pol[3, 1:5, 51:] = False
    br_losses[3, 5, :] = 4.0
    br_dead[3, 6] = 1.0
    br_losses[3, 6, 50:] = L_FAIL

    sel = _score_and_select_tree_branches_m2(
        br_losses, br_dead, alive_pol,
        hs_f=torch.full((Bf,), 10.0),
        hold_fork_raw=torch.full((Bf,), 10.0),
        told_bf=torch.ones(Bf, dtype=torch.bool),
        K_pol=K_pol, n_ppo_br=4, gentle_g=4, hold_g=5, hyb_g=6,
        tail_mask_steps=64, gamma=0.992,
    )
    # Unit 0: late-tripping branch 1 rejected
    assert sel["best_g"][0].item() == 0
    assert sel["trip_best"][0].item() == 0.0
    assert not bool(sel["won"][0].item())
    assert sel["awr_w"][0].item() == 0.0

    # Unit 1: action 20 receives negative adv, t=21..credit_len-1 are identically 0, living branches 2 & 3 still contrast
    cl = sel["credit_len"]
    assert cl == 107
    assert sel["adv_full"][1, 1, 20].item() < -0.5
    assert int(torch.count_nonzero(sel["adv_full"][1, 1, 21:cl]).item()) == 0
    assert sel["adv_full"][1, 2, 25].item() > 0.0 and sel["adv_full"][1, 3, 25].item() < 0.0

    # Unit 2: all-failed -> no AWR winner
    assert not bool(sel["won"][2].item()) and sel["awr_w"][2].item() == 0.0

    # Unit 3: Safe-Hold rescues late-tripping det
    assert sel["best_g"][3].item() == 5
    assert bool(sel["won"][3].item()) and bool(sel["saved_trip"][3].item())
    assert sel["awr_w"][3].item() == pytest.approx(2.2)


def test_233_base_training_dead_suffix_nan_masking_and_empty_chunk_skip() -> None:
    """#233: Perturbing/NaN-ing post-trip suffix leaves gradients identical; all-dead chunk skips opt.step()."""
    torch.set_num_threads(1)
    cpu = torch.device("cpu")
    B, T, seed = 8, 160, 51170920
    p = _tiny_m2(32791)
    with torch.no_grad():
        p.planner.delta_mu[-1][-1].bias.fill_(1.0)
    q = build_mech(B, seed=seed, plants=("excstr",), dims=(12, 5, 2, 2), device="cpu", permute_slots=True, stratified=True)
    batch = ReadyBatch(batch=q, teacher=None, dims=(12, 5), is_mech=True, seed=seed, stay_windows=1, unpaired=torch.zeros(B, dtype=torch.bool))
    torch.manual_seed(seed + 9933)
    ep = collect_base_and_tree_m2(
        batch, p, steps=T, device=cpu, amp=False, mode="policy", pair_drop_prob=0.0,
        do_tree=False, rng=torch.Generator().manual_seed(seed + 9936), sim_device="cpu",
    )
    first = ep["first_term_k"]
    assert first.tolist() == [160, 160, 79, 160, 66, 160, 153, 160]
    assert ep["term_cause"].tolist() == [0, 0, 1, 0, 1, 0, 1, 0]
    t_ar = torch.arange(T)
    post = t_ar[None, :] > first[:, None]
    assert torch.equal(ep["alive_before"], ~post)

    width = 24
    s_pick = next(s for s in range(200) if (torch.manual_seed(s) and int(torch.randint(0, T - width + 1, (1,))) >= 80))

    def run_grad(policy_proto: torch.nn.Module, edit_mode: str):
        torch.manual_seed(91)
        net = copy.deepcopy(policy_proto)
        aux = AuxWorldHeadsM2(d=48, d_pair_in=16)
        opt = torch.optim.SGD([*net.parameters(), *aux.parameters()], lr=0.0)
        z = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in ep.items()}
        if edit_mode == "ones":
            z["oracle_can"] = torch.where(post[..., None], torch.ones_like(ep["oracle_can"]), ep["oracle_can"])
            z["yt_bandf"] = torch.where(post[..., None], torch.full_like(ep["yt_bandf"], 999.0), ep["yt_bandf"])
        elif edit_mode == "nan":
            for key in ("oracle_can", "oracle_plan", "cv_obs", "mv_obs", "err_true", "dy_true", "yt_bandf", "keff", "sprof"):
                t_v = ep[key]
                m = post.view(B, T, *([1] * (t_v.ndim - 2)))
                z[key] = torch.where(m, torch.full_like(t_v, float("nan")), t_v)
        torch.manual_seed(s_pick)
        r = train_base_step_m2(
            net, copy.deepcopy(policy_proto), aux, opt, z,
            chunk_len=width, micro_batch=B, oracle_coef=1.0, world_coef=1.0, tr_coef=0.0,
            amp=False, device=cpu,
        )
        return r, _flat_grads(net), _flat_grads(aux)

    # Verify both AIOM2Net and AIOM3Net (covers M.3 surprise & predict_public_world endpoint masking)
    for proto in (p, _tiny_m3(32791)):
        r0, gn0, ga0 = run_grad(proto, "orig")
        r1, gn1, ga1 = run_grad(proto, "ones")
        rn, gnn, gan = run_grad(proto, "nan")
        assert torch.isfinite(gnn).all() and torch.isfinite(gan).all()
        torch.testing.assert_close(gn0, gn1, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(gn0, gnn, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(ga0, ga1, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(ga0, gan, atol=1e-6, rtol=1e-6)
        assert abs(r0["l_orc"] - rn["l_orc"]) < 1e-6 and abs(r0["l_world"] - rn["l_world"]) < 1e-6

    # All-dead chunk must skip opt.step() so AdamW momentum & weight decay never touch weights!
    z_dead = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in ep.items()}
    z_dead["alive_before"] = torch.zeros_like(ep["alive_before"])
    net_d = copy.deepcopy(p)
    aux_d = AuxWorldHeadsM2(d=48, d_pair_in=16)
    opt_d = torch.optim.AdamW([*net_d.parameters(), *aux_d.parameters()], lr=1e-2, weight_decay=0.1)
    before_w = [q_p.detach().clone() for q_p in [*net_d.parameters(), *aux_d.parameters()]]
    r_d = train_base_step_m2(
        net_d, copy.deepcopy(p), aux_d, opt_d, z_dead,
        chunk_len=width, micro_batch=2, oracle_coef=1.0, world_coef=1.0, tr_coef=0.1,
        amp=False, device=cpu,
    )
    assert r_d["gn"] == 0.0 and r_d["skipped_step"] == 1.0
    for b_p, a_p in zip(before_w, [*net_d.parameters(), *aux_d.parameters()]):
        assert torch.equal(b_p, a_p)


def test_234_base_training_micro_batch_and_permutation_invariance() -> None:
    """#234: Base training gradients and logged losses must match across micro_batch 1/2/3/8 and permutations."""
    torch.set_num_threads(1)
    cpu = torch.device("cpu")
    p = _tiny_m2(32791)
    seed = 51170821
    q, = build_suite_batches("synth-12x5", n_units=8, n_windows=1, seed=seed, device="cpu")
    b = ReadyBatch(batch=q, teacher=None, dims=(12, 5), is_mech=False, seed=seed, stay_windows=1, unpaired=torch.zeros(8, dtype=torch.bool))
    torch.manual_seed(seed + 9933)
    ep = collect_base_and_tree_m2(
        b, p, steps=160, device=cpu, amp=False, mode="policy", pair_drop_prob=0.0,
        do_tree=True, n_forks=1, fork_batch=8, fork_horizon=160, fork_k=8, gamma=0.992,
        skip_easy_tree_thresh=0.0, rng=torch.Generator().manual_seed(seed + 9936), sim_device="cpu",
    )
    # Also force an empty tail micro-batch scenario by zeroing one unit's gate
    ep["oracle_gate"] = ep["oracle_gate"].clone()
    ep["oracle_gate"][3] = 0.0

    def run(ids: list[int], mb: int, orc_c: float, w_c: float):
        z = {
            k: (v[ids] if torch.is_tensor(v) and v.ndim and v.shape[0] == 8 else v)
            for k, v in ep.items()
            if k != "tree_records"
        }
        torch.manual_seed(8181)
        net = copy.deepcopy(p)
        aux = AuxWorldHeadsM2(d=48, d_pair_in=16)
        opt = torch.optim.SGD([*net.parameters(), *aux.parameters()], lr=0.0)
        torch.manual_seed(9872)
        r = train_base_step_m2(
            net, copy.deepcopy(p), aux, opt, z,
            chunk_len=24, micro_batch=mb, oracle_coef=orc_c, world_coef=w_c, tr_coef=0.0,
            amp=False, device=cpu,
        )
        return r, _flat_grads(net), _flat_grads(aux)

    a = list(range(8))
    b_perm = [0, 2, 4, 6, 1, 3, 5, 7]
    for orc_c, w_c in ((1.0, 0.0), (0.0, 1.0), (1.0, 1.0)):
        r_ref, gn_ref, ga_ref = run(a, 8, orc_c, w_c)
        for ids, mb in [(a, 1), (a, 2), (a, 3), (b_perm, 2), (b_perm, 3), (b_perm, 8)]:
            r, gn, ga = run(ids, mb, orc_c, w_c)
            rel_n = float((gn - gn_ref).norm().item() / max(1e-8, float(gn_ref.norm().item())))
            rel_a = float((ga - ga_ref).norm().item() / max(1e-8, float(ga_ref.norm().item()))) if w_c > 0 else 0.0
            assert rel_n < 1e-5, f"net grad drift (orc={orc_c}, w={w_c}, mb={mb}): {rel_n}"
            assert rel_a < 1e-5, f"aux grad drift (orc={orc_c}, w={w_c}, mb={mb}): {rel_a}"
            for key in ("gn", "l_orc", "l_world", "l_plan", "l_sprof", "l_rhp", "act_rms", "std_mean"):
                assert abs(r[key] - r_ref[key]) < 1e-4, f"{key} mismatch: {r[key]} vs {r_ref[key]}"


def test_239_unclamped_matched_horizon_hold_verification() -> None:
    """#239: Teacher verification uses unclamped matched-horizon Hold & matched-state post-probe Hold."""
    torch.set_num_threads(1)
    cpu = torch.device("cpu")
    B, T, seed = 32, 360, 54001000
    b = hflash.build(B, seed=seed, dims="12x5", family="standard_v2", device="cpu")
    blind = torch.arange(B) % 2 == 1
    q = ReadyBatch(b, None, (12, 5), False, seed, 1, blind)
    torch.manual_seed(1751)
    ep = collect_base_and_tree_m2(
        q, torch.nn.Identity(), device=cpu, steps=T, amp=False,
        mode="oracle_noisy", do_tree=False, sim_device="cpu",
        rng=torch.Generator().manual_seed(2386),
    )
    # Unit 2 (told): true 360-step Hold is ~0.08151 (< 0.5 clamp floor); worse-than-Hold noisy teacher must FAIL!
    assert float(ep["hold_full_raw"][2].item()) < 0.10
    assert not bool(ep["oracle_verified"][2].item())
    assert not bool(ep["oracle_full_verified"][2].item())
    assert float(ep["oracle_gate"][2].item()) == 0.0

    # Unit 13 (blind): true 360-step Hold ~5.496 and matched-state post-probe Hold differs from full Hold -> must PASS!
    assert float(ep["hold_full_raw"][13].item()) > 5.0
    assert float(ep["hold_post_cont_raw"][13].item()) > 5.0
    assert abs(float(ep["hold_post_cont_raw"][13].item()) - float(ep["hold_full_raw"][13].item())) > 0.1
    assert bool(ep["oracle_verified"][13].item())
    assert bool(ep["oracle_post_verified"][13].item())
    assert bool(ep["oracle_full_verified"][13].item())
    assert float(ep["oracle_gate"][13].item()) == 1.0


def test_246_scale_consistent_oracle_query_on_zone_width_change() -> None:
    """#246: Reused DMC solver must divide free response and bounds by linearization scale0, not live scale."""
    torch.set_num_threads(1)
    cpu = torch.device("cpu")
    seed, B, i_u = 54088700, 8, 3
    b = hflash.build(B, seed=seed, dims="12x5", family="safety_trip_unstable", device="cpu", permute_slots=True)
    mask = torch.zeros(B, dtype=torch.bool)
    mask[torch.randperm(B, generator=torch.Generator().manual_seed(seed + 311031))[:2]] = True
    data = ReadyBatch(batch=b, teacher=None, dims=(12, 5), is_mech=False, seed=seed, stay_windows=1, unpaired=mask)

    checked: list[tuple[int, float]] = []

    class Inspect(AdaptiveCausalOracleM2):
        @torch.no_grad()
        def query(self, batch, x, k, sign, mm):
            a, plan = super().query(batch, x, k, sign, mm)
            f = batch.freeze_at(k)
            t = f.task(torch.zeros(B, dtype=torch.long))
            ref = self._sr.scale0
            ratio = (t["scale"] / ref).abs()
            if (
                int(self._last_plan_k_vec[i_u].item()) == k
                and not bool((x.fail | x.tripped)[i_u].item())
                and float((ratio[i_u] - 1.0).abs().max().item()) > 1e-3
            ):
                c, goal = f.c, x.target
                s = c["slew"].clamp_min(1e-12)
                stuck, rate = m2_env._active_actuator_faults(f)
                active = c["mvm"] * (~stuck)
                r = ref.clamp_min(1e-12)
                s_i, bkt_idx, slv_u = next(
                    (si, idx_g, slv_g)
                    for si, (idx_g, slv_g) in enumerate(self._solvers)
                    if i_u in idx_g.tolist()
                )
                yf_u = self._gather_solver_y_free(s_i, [bkt["yf"][:, 1:] for bkt in self._bucket_free])
                loc_u = bkt_idx.tolist().index(i_u)
                z = deepcopy(slv_u).solve(
                    (yf_u - goal[bkt_idx, None]) / r[bkt_idx, None],
                    y_target=torch.zeros_like(goal[bkt_idx]),
                    cv_is_tracked=c["trk"][bkt_idx],
                    cv_is_zone=c["zon"][bkt_idx],
                    cv_priority=t["cvw"][bkt_idx],
                    cv_mask=c["rowm"][bkt_idx],
                    z_lo=(t["lo"][bkt_idx] - goal[bkt_idx]) / r[bkt_idx],
                    z_hi=(t["hi"][bkt_idx] - goal[bkt_idx]) / r[bkt_idx],
                    u_lo_rel=(t["ulo"][bkt_idx] - x.u[bkt_idx]) / s[bkt_idx],
                    u_hi_rel=(t["uhi"][bkt_idx] - x.u[bkt_idx]) / s[bkt_idx],
                    mv_mask=active[bkt_idx],
                    slew_scale=rate[bkt_idx],
                    full_plan=True,
                )
                u = (x.u[bkt_idx] + z[:, 0] * s[bkt_idx]).clamp(t["ulo"][bkt_idx], t["uhi"][bkt_idx])
                v = ((u - x.u[bkt_idx]) / (s[bkt_idx] * rate[bkt_idx]).clamp_min(1e-12)).clamp(-1, 1) * active[bkt_idx]
                if batch.mv_perm is not None:
                    v = m2_env.permute_action(v, batch.mv_perm[bkt_idx])
                consistent = (v.float() * sign[bkt_idx] * mm[bkt_idx]).nan_to_num().clamp(-1, 1)
                diff = float((a[i_u] - consistent[loc_u]).abs().max().item())
                checked.append((k, diff))
                assert diff < 1e-5
            return a, plan

    torch.manual_seed(seed + 700701)
    m2_train.AdaptiveCausalOracleM2 = Inspect
    try:
        collect_base_and_tree_m2(
            data, torch.nn.Identity(), steps=160, device=cpu, amp=False,
            mode="oracle_noisy", pair_drop_prob=0.25, do_tree=False,
            rng=torch.Generator().manual_seed(seed + 700081), sim_device="cpu",
        )
    finally:
        m2_train.AdaptiveCausalOracleM2 = AdaptiveCausalOracleM2
    assert len(checked) > 0


def test_167_equivariant_unpaired_probe_and_tied_symmetry_awr_masking() -> None:
    """#167: Distinct-feature unpaired probes are MV-permutation equivariant; exact ties mask deterministic AWR."""
    torch.set_num_threads(1)
    cpu = torch.device("cpu")
    from aio.m2_train import _equivariant_probe_action, _equivariant_probe_order

    # 1. Distinct-feature 5-active + 2-padded MV case under ALL 5 cyclic permutations + reverse permutation
    nmv = 7
    mv0 = torch.zeros(1, nmv, 12, dtype=torch.float32)
    mm0 = torch.tensor([[1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0]])
    # Give each active MV distinct public slew_norm (idx 3) and u_can (idx 0)
    slews = [0.08, 0.22, 0.14, 0.35, 0.19]
    us = [-0.4, 0.1, 0.5, -0.2, 0.0]
    for m in range(5):
        mv0[0, m, 3] = slews[m]
        mv0[0, m, 0] = us[m]
        mv0[0, m, 7] = 1.0
        mv0[0, m, 10] = math.log1p((1.0 + us[m]) / slews[m])
        mv0[0, m, 11] = math.log1p((1.0 - us[m]) / slews[m])

    ord_ref, nact_ref, tied_ref = _equivariant_probe_order(mv0, mm0)
    assert int(nact_ref[0].item()) == 5
    assert not bool(tied_ref[0, :5].any().item())
    ref_acts = []
    for t in range(20):
        a_t, is_t = _equivariant_probe_action(ord_ref, nact_ref, tied_ref, mm0, t)
        assert not bool(is_t.any().item())
        assert float(a_t[0, 5:].abs().max().item()) == 0.0  # padded slots NEVER probed
        ref_acts.append(a_t)

    perms = [
        [1, 2, 3, 4, 0, 5, 6],
        [2, 3, 4, 0, 1, 5, 6],
        [3, 4, 0, 1, 2, 5, 6],
        [4, 0, 1, 2, 3, 5, 6],
        [6, 4, 2, 5, 0, 3, 1],
    ]
    for perm in perms:
        p_idx = torch.tensor(perm, dtype=torch.long)
        mv_p = mv0[:, p_idx]
        mm_p = mm0[:, p_idx]
        ord_p, nact_p, tied_p = _equivariant_probe_order(mv_p, mm_p)
        assert int(nact_p[0].item()) == 5
        assert not bool(tied_p[0, :5].any().item())
        for t in range(20):
            a_p, _ = _equivariant_probe_action(ord_p, nact_p, tied_p, mm_p, t)
            # Exact equivariance: probe(P z) == P probe(z) bit-for-bit!
            torch.testing.assert_close(a_p, ref_acts[t][:, p_idx], atol=0.0, rtol=0.0)

    # 2. Exact symmetry tie (Pz = z, #167 2-MV counterexample): flagged as tied & zero AWR grad on tied prefix
    mv_tie = torch.zeros(1, 2, 12, dtype=torch.float32)
    mm_tie = torch.ones(1, 2, dtype=torch.float32)
    mv_tie[0, :, 3] = 0.20
    mv_tie[0, :, 7] = 1.0
    mv_tie[0, :, 10] = math.log1p(1.0 / 0.20)
    mv_tie[0, :, 11] = math.log1p(1.0 / 0.20)
    ord_t, nact_t, tied_t = _equivariant_probe_order(mv_tie, mm_tie)
    assert bool(tied_t[0, 0].item()) and bool(tied_t[0, 1].item())
    a_t0, st_t0 = _equivariant_probe_action(ord_t, nact_t, tied_t, mm_tie, 0)
    assert bool(st_t0[0].item()) and float(a_t0.abs().max().item()) == 0.25

    # Verify `awr_t_mask` completely silences deterministic AWR on masked probe steps while preserving unmasked steps
    p_net = _tiny_m2(7711)
    T, H, K_pol = 24, 16, 7
    rec = {
        "k0": 0,
        "H": H,
        "credit_len": H,
        "t_credit_w": torch.ones(H, dtype=torch.float32),
        "Bf": 1,
        "K_pol": K_pol,
        "n_ppo_br": 4,
        "idx_b": torch.tensor([0], dtype=torch.long),
        "cv_obs": torch.randn(1, K_pol, H, 4, 24),
        "mv_obs": mv_tie[:, None, None].expand(1, K_pol, H, 2, 12).clone(),
        "pair": torch.zeros(1, K_pol, H, 4, 2),
        "cm": torch.ones(1, K_pol, H, 4),
        "mm": torch.ones(1, K_pol, H, 2),
        "a_raw": torch.zeros(1, K_pol, H, 2),
        "a_exec": torch.full((1, K_pol, H, 2), 0.25),
        "old_lp": torch.zeros(1, K_pol, H),
        "alive_before": torch.ones(1, K_pol, H, dtype=torch.bool),
        "adv": torch.zeros(1, K_pol, H),
        "best_g": torch.tensor([K_pol - 1], dtype=torch.long),
        "awr_w": torch.tensor([1.0], dtype=torch.float32),
        "awr_t_mask": torch.zeros(1, H, dtype=torch.float32),
        "gap_w": torch.tensor([1.0], dtype=torch.float32),
    }
    ep_stub = {"ncv": 4, "nmv": 2, "tree_records": [rec]}
    net_z = copy.deepcopy(p_net)
    opt_z = torch.optim.SGD(net_z.parameters(), lr=0.0)
    st_z = train_tree_rl_step_m2(
        net_z, copy.deepcopy(p_net), opt_z, ep_stub, [rec],
        ppo_coef=0.0, awr_coef=1.0, kl_coef=0.0, std_anchor_coef=0.0,
        amp=False, device=cpu,
    )
    assert st_z["l_awr"] == 0.0 and st_z["rl_gn"] == 0.0

    # Unmasking post-probe steps [8:16] immediately produces clean finite AWR signal
    rec["awr_t_mask"] = torch.cat([torch.zeros(1, 8), torch.ones(1, 8)], dim=1)
    net_p = copy.deepcopy(p_net)
    opt_p = torch.optim.SGD(net_p.parameters(), lr=0.0)
    st_p = train_tree_rl_step_m2(
        net_p, copy.deepcopy(p_net), opt_p, ep_stub, [rec],
        ppo_coef=0.0, awr_coef=1.0, kl_coef=0.0, std_anchor_coef=0.0,
        amp=False, device=cpu,
    )
    assert st_p["l_awr"] > 0.0 and st_p["rl_gn"] > 0.0


def test_256_per_unit_oracle_horizon_and_free_response_neighbor_invariance() -> None:
    """#256: Oracle action & plan targets for unit i must be invariant to batch neighbors' horizons/warps."""
    from aio.m2_net import encode_public_obs_m2

    torch.set_num_threads(1)
    cpu = torch.device("cpu")
    b, = build_suite_batches("synth-48x20", n_units=16, n_windows=1, seed=503001, device="cpu")

    def _roll_oracle(unit_ids: list[int]):
        q = b.select_units(unit_ids)
        st = hflash.reset(q)
        orc = AdaptiveCausalOracleM2(horizon=80)
        z0 = torch.zeros((q.n, q.nmv), dtype=q.dtype)
        acts, plans = [], []
        for k in range(13):
            obs = hflash.observe(q, st, k, units="normalized", unpaired=False)
            *_, mm, sign = encode_public_obs_m2(obs, z0, device=cpu, dtype=torch.float32, units="normalized")
            a_c, p_c = orc.query(q, st, k, sign, mm)
            acts.append(a_c[0].clone())
            plans.append(p_c[0].clone())
            st, _ = hflash.step(q, st, z0, k)
        return torch.stack(acts), torch.stack(plans), orc._eff_h_vec.tolist()

    a_solo, p_solo, h_solo = _roll_oracle([2])
    a_n1, p_n1, h_n1 = _roll_oracle([2, 1])
    a_n0, p_n0, h_n0 = _roll_oracle([2, 0])
    assert h_solo == [80] and h_n1 == [80, 80] and h_n0 == [80, 160]
    assert float((a_n1 - a_n0).abs().max().item()) < 1e-5
    assert float((p_n1 - p_n0).abs().max().item()) < 1e-5
    assert float((a_solo - a_n0).abs().max().item()) < 1e-5
    assert float((p_solo - p_n0).abs().max().item()) < 1e-5


def test_262_oracle_mid_rollout_bucket_regroup_and_sr_expand_isolation() -> None:
    """#262: Mid-rollout neighbor horizon regrouping (merge, split, round-trip, sr_h expansion,
    and calm_sync_every=0/16) must preserve untouched unit's free response, relin clock, and targets."""
    from hflash.core.types import view_fields
    from aio.m2_net import encode_public_obs_m2

    torch.set_num_threads(1)
    cpu = torch.device("cpu")
    b, = build_suite_batches("synth-48x20", n_units=16, n_windows=1, seed=503001, device="cpu")

    def _make_pair(dead_seq: list[tuple[int, bool]]):
        """Build 2-unit batch [unit 2 (P=80), unit 0] where unit 0 switches dead time per `dead_seq`.

        `dead_seq` is a list of `(seg_k, is_short)` tuples for segments 0, 1, ...
        Note: `q.P[:, 0]` starts from unit 0's original long dead time when `is_short=False`
        or zeroed dead time when `is_short=True`.
        """
        q = b.select_units([2, 0])
        assert q.nseg >= len(dead_seq)
        long_p = q.P[1, 0].clone()
        short_p = long_p.clone()
        # Zero dead-time slice inside unit 1's cloned parameter vector
        tmp_p = q.P[:, 0].clone()
        tmp_p[1] = short_p
        view_fields(tmp_p, q.lay)["dead"][1].zero_()
        short_p = tmp_p[1].clone()
        for s_i, (sk, is_short) in enumerate(dead_seq):
            if s_i > 0:
                q.seg_k[1, s_i] = int(sk)
                q.ramp[1, s_i] = 0
            q.P[1, s_i] = short_p if is_short else long_p
        # Prevent later segments from triggering unintentionally
        for s_i in range(len(dead_seq), q.nseg):
            q.seg_k[1, s_i] = 10**6
        return q

    @torch.no_grad()
    def _roll(q, *, end: int, calm_sync_every: int = 16, move: float = 0.0):
        st = hflash.reset(q)
        z0 = torch.zeros((q.n, q.nmv), dtype=q.dtype)
        orc = AdaptiveCausalOracleM2(horizon=80, calm_sync_every=calm_sync_every)
        acts, plans, targets, yfs, relin_ks = [], [], [], [], []
        for t in range(end + 1):
            obs = hflash.observe(q, st, t, units="normalized", unpaired=False)
            *_, mm, sign = encode_public_obs_m2(obs, z0, device=cpu, dtype=torch.float32, units="normalized")
            a, pl = orc.query(q, st, t, sign, mm)
            g, _, _ = orc.extract_step_response_targets(q, sign, mm, t)
            loc = next(c for c in orc._bucket_free if 0 in c["idx"].tolist())
            yf0 = loc["yf"][loc["idx"].tolist().index(0)]
            assert not bool((st.fail | st.tripped)[0])
            acts.append(a[0].clone())
            plans.append(pl[0].clone())
            targets.append(g[0].clone())
            yfs.append(yf0.clone())
            relin_ks.append(orc._last_relin_k_vec.tolist())
            if t != end:
                u = move * mm * (1.0 if (t % 7 < 3) else -1.0)
                st, _ = hflash.step(q, st, u, t, guard_mode="fixed")
        return {
            "act": torch.stack(acts),
            "plan": torch.stack(plans),
            "tgt": torch.stack(targets),
            "yf": torch.stack(yfs),
            "relin": relin_ks,
            "eff_h": orc._eff_h_vec.tolist(),
            "sr_h": orc._sr.S_pub.shape[1] - 1,
        }

    def _assert_same(ref: dict, alt: dict, *, tol: float = 1e-5) -> None:
        for k in ("act", "plan", "tgt", "yf"):
            gap = float((ref[k] - alt[k]).abs().max().item())
            assert gap < tol, f"{k} drifted by {gap}"
        # Unit 0's relinearization clock must never shift due to neighbor's segment/horizon changes
        assert [r[0] for r in ref["relin"]] == [r[0] for r in alt["relin"]]

    # 1. Exact #262 merge: [80, 160] -> [80, 80] at non-sync step t=24 (both move=0 and excited)
    for mv in (0.0, 0.25):
        r_stay = _roll(_make_pair([(0, False), (24, False)]), end=28, calm_sync_every=16, move=mv)
        r_merge = _roll(_make_pair([(0, False), (24, True)]), end=28, calm_sync_every=16, move=mv)
        assert r_stay["eff_h"] == [80, 160] and r_merge["eff_h"] == [80, 80]
        _assert_same(r_stay, r_merge)

    # 2. Split + sr_h expansion: [80, 80] -> [80, 160] at t=24 (cur_sr_h=128 -> sr_h=160)
    r_short = _roll(_make_pair([(0, True), (24, True)]), end=28, calm_sync_every=16, move=0.20)
    r_split = _roll(_make_pair([(0, True), (24, False)]), end=28, calm_sync_every=16, move=0.20)
    assert r_short["sr_h"] == 128 and r_split["sr_h"] == 160
    assert r_split["eff_h"] == [80, 160]
    assert r_split["relin"][24] == [0, 24], f"sr_h expansion leaked relin clock to unit 0: {r_split['relin'][24]}"
    _assert_same(r_short, r_split)

    # 3. Round-trip return to original group: [80, 80] -> [80, 160] (t=24) -> [80, 80] (t=50, non-sync)
    r_base_rt = _roll(_make_pair([(0, True), (24, True), (50, True)]), end=54, calm_sync_every=16, move=0.15)
    r_trip = _roll(_make_pair([(0, True), (24, False), (50, True)]), end=54, calm_sync_every=16, move=0.15)
    assert r_trip["eff_h"] == [80, 80]
    assert r_trip["relin"][50] == [r_base_rt["relin"][50][0], 50] and r_trip["relin"][50][0] < 50
    _assert_same(r_base_rt, r_trip)

    # 4. Non-sync mode (calm_sync_every=0) across both merge and split
    r_ns_stay = _roll(_make_pair([(0, False), (24, False)]), end=26, calm_sync_every=0, move=0.10)
    r_ns_merge = _roll(_make_pair([(0, False), (24, True)]), end=26, calm_sync_every=0, move=0.10)
    _assert_same(r_ns_stay, r_ns_merge)
    r_ns_short = _roll(_make_pair([(0, True), (24, True)]), end=26, calm_sync_every=0, move=0.10)
    r_ns_split = _roll(_make_pair([(0, True), (24, False)]), end=26, calm_sync_every=0, move=0.10)
    _assert_same(r_ns_short, r_ns_split)


def test_266_oracle_mt_merged_solver_dispatch_reduction_and_parity() -> None:
    """#266: AdaptiveCausalOracleM2 merges DMCSolvers by MT grid (max 2 groups on 12x5/16x7, bounded
    workspace on 48x20) while matching solo per-unit actions & plans and keeping non-replan rows untouched."""
    from aio.m2_env import OmniPathologyEnvFactory
    from aio.m2_net import encode_public_obs_m2

    torch.set_num_threads(1)
    cfg = OmniPathologyEnvFactory(
        batch_by_size={(4, 2): 96, (12, 5): 96, (24, 10): 48, (48, 20): 16},
        mech_batch=8,
        mech_size_weights=((12, 5, 0.45), (24, 10, 0.35), (48, 20, 0.2)),
    )._export_cfg()

    for key in (20261313, 20261351):
        b = OmniPathologyEnvFactory._build_from_cfg(cfg, key).batch
        orc = AdaptiveCausalOracleM2(
            horizon=80, replan_every=4, relinearize_every=48, calm_sync_every=32,
            move_suppression=0.9, damped_move_suppression=2.8,
        )
        orc.reset(b)
        st = hflash.reset(b)
        z0 = torch.zeros_like(st.u)
        acts, plans = [], []
        for k in range(5):
            o = hflash.observe(b, st, k, units="normalized")
            *_, mm, sg = encode_public_obs_m2(o, z0, device=z0.device, units="normalized")
            a, p = orc.query(b, st, k, sg, mm)
            acts.append(a.clone())
            plans.append(p.clone())
            st, _ = hflash.step(b, st, z0, k, guard_mode="fixed")
        assert len(orc._solvers) <= 2 and len(orc._bucket_free) >= 10
        # Spot-check solo parity across distinct (eff_h, eff_ms) units spanning both MT groups
        seen: set[tuple[int, float]] = set()
        picked: list[int] = []
        for ui, (hu, msu) in enumerate(zip(orc._eff_h_vec.tolist(), orc._eff_ms_vec.tolist())):
            tk = (int(hu), round(float(msu), 4))
            if tk not in seen:
                seen.add(tk)
                picked.append(ui)
                if len(picked) >= 6:
                    break
        for ui in picked:
            q1 = b.select_units([ui])
            c1 = AdaptiveCausalOracleM2(
                horizon=80, replan_every=4, relinearize_every=48, calm_sync_every=32,
                move_suppression=0.9, damped_move_suppression=2.8,
            )
            c1.reset(q1)
            s1 = hflash.reset(q1)
            z1 = torch.zeros_like(s1.u)
            for k in range(5):
                o1 = hflash.observe(q1, s1, k, units="normalized")
                *_, m1, sg1 = encode_public_obs_m2(o1, z1, device=z1.device, units="normalized")
                a1, p1 = c1.query(q1, s1, k, sg1, m1)
                assert float((a1[0] - acts[k][ui]).abs().max().item()) < 1e-5
                assert float((p1[0] - plans[k][ui]).abs().max().item()) < 1e-5
                s1, _ = hflash.step(q1, s1, z1, k, guard_mode="fixed")

    # Wide 48x20 workspace cap check: per-solver A_X float64 buffer never exceeds 64 MiB
    b48, = build_suite_batches("synth-48x20", n_units=16, n_windows=1, seed=503001, device="cpu")
    orc48 = AdaptiveCausalOracleM2(horizon=80, replan_every=4)
    orc48.reset(b48)
    s48 = hflash.reset(b48)
    z48 = torch.zeros_like(s48.u)
    o48 = hflash.observe(b48, s48, 0, units="normalized")
    *_, mm48, sg48 = encode_public_obs_m2(o48, z48, device=z48.device, units="normalized")
    a48, p48 = orc48.query(b48, s48, 0, sg48, mm48)
    assert torch.isfinite(a48).all() and torch.isfinite(p48).all()
    for idx_g, slv_g in orc48._solvers:
        ax_bytes = int(slv_g._A_X.numel() * slv_g._A_X.element_size())
        assert ax_bytes <= 64 * 1024 * 1024 or int(idx_g.numel()) == 1




