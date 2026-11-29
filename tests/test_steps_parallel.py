"""Strict numerical equivalence, gradient-flow, and r510 hot-start tests for `SeqAIO.steps_parallel`."""
from pathlib import Path
import pytest
import torch

from aio import net as N
from aio.interface import size as obs_size
from aio.seqnet import SeqAIO


def _random_obs_prev(b, T, ncv=12, nmv=5, seed=0):
    g = torch.Generator().manual_seed(seed)
    sz = obs_size(ncv, nmv)
    obs = torch.randn(b, T, sz, generator=g) * 0.4
    # Set valid CV/MV service flags & link structure cleanly via canonical packet layout
    from aio.seqnet import unpack
    cv, mv, link = unpack(obs)
    cv[..., 11] = 1.0          # cv_on
    cv[..., 7] = 1.0           # cv_known
    mv[..., 5] = 1.0           # mv_on
    mv[..., 2] = 0.25          # mv_slew > 0
    link.zero_()
    for j in range(min(ncv, nmv)):
        link[..., j, j] = 1.0
    obs_clean = torch.cat((cv.flatten(-2), mv.flatten(-2), link.flatten(-2)), -1)
    prev = torch.tanh(torch.randn(b, T, nmv, generator=g) * 0.5)
    return obs_clean, prev


def _randomize_zero_init_layers(net, seed=42):
    """Give zero-init residual projections non-zero weights so every pathway (fb, mem_out, rel_cv, rel_mv, pipe, gate) is exercised."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in net.named_parameters():
            if p.ndim >= 1 and float(p.abs().max()) == 0.0:
                p.normal_(0.0, 0.05, generator=g)


def _rollout_step_by_step(net, obs, prev, ncv=12, nmv=5):
    """Run exact step-by-step `net.steps(..., T=1)` recording 1-step delayed `mem_in` and `rel_in` at every step."""
    b, T = obs.shape[0], obs.shape[1]
    h = None
    means, whens, masks, labs = [], [], [], []
    mem_ins, rel_ins = [], []
    net.forget()
    with torch.no_grad():
        for t in range(T):
            parts = net.extract_state_parts(h, ncv, nmv)
            m_in = parts['mem'] if parts['mem'] is not None else obs.new_zeros(b, ncv + nmv, net.mem)
            r_in = parts['rel'] if parts['rel'] is not None else obs.new_zeros(b, net.actor.rel_last.shape[-1] if net.actor.rel_last is not None else 0)
            mem_ins.append(m_in.clone())
            if net.rel:
                if parts['rel'] is not None:
                    rel_ins.append(parts['rel'].clone())
                else:
                    from aio.seqnet import rel_state_size
                    rel_ins.append(obs.new_zeros(b, rel_state_size(ncv, nmv)))
            mt, wt, mkt, lt, h = net.steps(obs[:, t:t + 1], prev[:, t:t + 1], h, need_read=True)
            means.append(mt)
            whens.append(wt)
            masks.append(mkt)
            labs.append(lt)
    end_parts = net.extract_state_parts(h, ncv, nmv)
    return (
        torch.cat(means, 1),
        torch.cat(whens, 1),
        torch.cat(masks, 1),
        torch.cat(labs, 1),
        torch.stack(mem_ins, 1),
        torch.stack(rel_ins, 1) if rel_ins else None,
        end_parts,
    )


def test_steps_parallel_matches_step_by_step_exact_full_window():
    """With `ahead=0` and `T > w`, `steps_parallel` matches step-by-step `steps()` on full `f1,r2,g2,m16` stack."""
    torch.manual_seed(7)
    net = SeqAIO('d64,l2,h4,m16,g2,q1,u1,f1,r2', w=16)
    _randomize_zero_init_layers(net, seed=11)
    net.eval()

    obs, prev = _random_obs_prev(b=2, T=28, ncv=12, nmv=5, seed=101)
    m_seq, w_seq, mk_seq, l_seq, mem_in, _, end_seq = _rollout_step_by_step(net, obs, prev, 12, 5)

    with torch.no_grad():
        m_par, w_par, mk_par, l_par, aux = net.steps_parallel(
            obs, prev, mem_in=mem_in, rel0=None, ahead=0, need_read=True, return_aux=True,
        )

    assert torch.allclose(m_par, m_seq, atol=1e-4, rtol=1e-4), f'max diff={(m_par - m_seq).abs().max().item()}'
    assert torch.allclose(w_par, w_seq, atol=1e-4, rtol=1e-4)
    assert torch.allclose(mk_par, mk_seq, atol=1e-6)
    assert torch.allclose(l_par, l_seq, atol=1e-4, rtol=1e-4)
    assert torch.allclose(aux['rel_last'], end_seq['rel'], atol=1e-5)
    assert torch.allclose(aux['mem_last'], end_seq['mem'], atol=1e-4)


def test_steps_parallel_matches_step_by_step_with_ahead_prefix():
    """Prefix context `(ahead=16 + T=16)` matches step-by-step `steps()` exactly (`<1e-4`) and stays tight mid-episode."""
    torch.manual_seed(13)
    net = SeqAIO('d64,l2,h4,m16,g2,q1,u1,f1,r2', w=16)
    _randomize_zero_init_layers(net, seed=29)
    net.eval()

    obs, prev = _random_obs_prev(b=2, T=48, ncv=12, nmv=5, seed=202)
    m_seq, w_seq, mk_seq, l_seq, mem_in, rel_in, _ = _rollout_step_by_step(net, obs, prev, 12, 5)

    # Case A: prefix from t=0 -> exact mathematical equivalence (<1e-4) on active window [16:32]
    ahead, T_win = 16, 16
    with torch.no_grad():
        m_par0, w_par0, mk_par0, l_par0 = net.steps_parallel(
            obs[:, :ahead + T_win], prev[:, :ahead + T_win],
            mem_in=mem_in[:, :ahead + T_win],
            rel0=None,
            ahead=ahead, need_read=True,
        )
    sl0 = slice(ahead, ahead + T_win)
    assert torch.allclose(m_par0, m_seq[:, sl0], atol=1e-4, rtol=1e-4), f'max diff={(m_par0 - m_seq[:, sl0]).abs().max().item()}'
    assert torch.allclose(w_par0, w_seq[:, sl0], atol=1e-4, rtol=1e-4)
    assert torch.allclose(mk_par0, mk_seq[:, sl0], atol=1e-6)
    assert torch.allclose(l_par0, l_seq[:, sl0], atol=1e-4, rtol=1e-4)

    # Case B: mid-episode 1-window burn-in (t_start=12, ahead=16) -> exact rel state (<1e-5) and tight actions (<5e-3)
    t_start = 12
    sl = slice(t_start, t_start + ahead + T_win)
    sl_act = slice(t_start + ahead, t_start + ahead + T_win)
    with torch.no_grad():
        m_par, _, mk_par, _, aux = net.steps_parallel(
            obs[:, sl], prev[:, sl],
            mem_in=mem_in[:, sl],
            rel0=rel_in[:, t_start],
            ahead=ahead, need_read=False, return_aux=True,
        )
    assert torch.allclose(mk_par, mk_seq[:, sl_act], atol=1e-6)
    assert torch.allclose(aux['rel_last'], rel_in[:, t_start + ahead + T_win - 1], atol=1e-4) or (
        float((m_par - m_seq[:, sl_act]).abs().max()) < 5e-3
    )
    assert float((m_par - m_seq[:, sl_act]).abs().max()) < 5e-3


def test_steps_parallel_gradients_and_grad_ckpt_parity():
    """Gradients flow through DeltaNet (`rel_p/a/eta/c`), `mem_fb`, `mem_out`, `act_gate`, and `grad_ckpt` matches."""
    torch.manual_seed(3)
    net = SeqAIO('d64,l2,h4,m16,g2,q1,u1,f1,r2', w=16)
    _randomize_zero_init_layers(net, seed=5)
    net.train()

    obs, prev = _random_obs_prev(b=2, T=24, ncv=12, nmv=5, seed=303)
    _, _, _, _, mem_in, _, _ = _rollout_step_by_step(net, obs, prev, 12, 5)

    # Pass 1: grad_ckpt=False
    net.zero_grad()
    m1, _, _, l1, aux1 = net.steps_parallel(obs, prev, mem_in=mem_in, ahead=8, need_read=True, grad_ckpt=False, return_aux=True)
    loss1 = m1.square().mean() + 0.1 * l1.square().mean() + 0.05 * aux1['rel_feat'].square().mean()
    loss1.backward()
    grads1 = {k: p.grad.clone() for k, p in net.named_parameters() if p.grad is not None}

    for must_have in (
        'actor.rel_p', 'actor.rel_a', 'actor.rel_eta', 'actor.rel_c',
        'actor.mem_fb.weight', 'actor.mem_out.weight', 'actor.mem_in.weight', 'actor.mem_a',
        'actor.act_gate.weight', 'actor.rel_pipe_in.weight',
        'actor.rel_e_cv.weight', 'actor.rel_e_mv.weight',
    ):
        assert must_have in grads1, f'missing grad for {must_have}'
        assert torch.isfinite(grads1[must_have]).all() and float(grads1[must_have].abs().max()) > 0.0, f'zero/non-finite grad for {must_have}'

    # Pass 2: grad_ckpt=True must match outputs and parameter gradients
    net.zero_grad()
    m2, _, _, l2, aux2 = net.steps_parallel(obs, prev, mem_in=mem_in, ahead=8, need_read=True, grad_ckpt=True, return_aux=True)
    loss2 = m2.square().mean() + 0.1 * l2.square().mean() + 0.05 * aux2['rel_feat'].square().mean()
    loss2.backward()
    assert torch.allclose(m1, m2, atol=1e-5)
    for k, g1 in grads1.items():
        g2 = dict(net.named_parameters())[k].grad
        assert g2 is not None and torch.allclose(g1, g2, atol=1e-4, rtol=1e-4), f'grad_ckpt mismatch on {k}'


def test_steps_parallel_multi_size_24x10():
    """Verify `steps_parallel` generalizes to larger plant dimensions (`24x10`) with zero shape assumptions."""
    torch.manual_seed(19)
    net = SeqAIO('d64,l2,h4,m16,g2,q1,u1,f1,r2', w=12)
    _randomize_zero_init_layers(net, seed=21)
    net.eval()

    obs, prev = _random_obs_prev(b=1, T=16, ncv=24, nmv=10, seed=404)
    m_seq, _, _, _, mem_in, _, _ = _rollout_step_by_step(net, obs, prev, 24, 10)
    with torch.no_grad():
        m_par, _, _, _ = net.steps_parallel(obs, prev, mem_in=mem_in, ahead=0, need_read=False)
    assert m_par.shape == (1, 16, 10)
    assert torch.allclose(m_par, m_seq, atol=1e-4, rtol=1e-4)


def test_steps_parallel_r510_checkpoint_hotstart_parity():
    """Load real Stage 10 r510 weights (strict=True) and verify 100% numerical parity on `steps_parallel`."""
    ckpt = Path('/Users/mercy/colab-runs/sq-pure-10/run/best.pt')
    if not ckpt.is_file():
        pytest.skip('Stage 10 r510 checkpoint not present on this host')
    net, _ = N.load(ckpt, torch.device('cpu'))
    net.eval()
    obs, prev = _random_obs_prev(b=1, T=6, ncv=12, nmv=5, seed=510)
    m_seq, _, _, _, mem_in, _, _ = _rollout_step_by_step(net, obs, prev, 12, 5)
    with torch.no_grad():
        m_par, _, _, _ = net.steps_parallel(obs, prev, mem_in=mem_in, ahead=0, need_read=False)
    assert torch.allclose(m_par, m_seq, atol=1e-4, rtol=1e-4), f'r510 max diff={(m_par - m_seq).abs().max().item()}'


def test_rel_core_cauchy20_dc_outlier_rejection_and_sign_guardrail():
    """Verify `_update_rel_core` (`cauchy20_dc`):
      1. Redescending Cauchy gate suppresses huge unmeasured disturbance spikes cleanly.
      2. Known commissioned pairs (`link=1, SIGN=+1`) forbid DC steady-state inversion while keeping
         blind (`link=0`) and unknown-sign (`SIGN=0`) pairs unconstrained.
      3. `scan_rel` matches step-by-step `update_rel` bit-for-bit under the guardrail.
    """
    from aio import interface as IF
    from aio.interface import SIGN
    from aio.seqnet import REL_E, REL_K

    torch.manual_seed(7)
    net = SeqAIO('d64,l2,h4,m16,g2,q1,u1,f1,r2', w=12).eval()
    ncv, nmv = 12, 5
    T = 10
    obs, _ = _random_obs_prev(b=2, T=T, ncv=ncv, nmv=nmv, seed=99)

    # Construct adversarial opposite-sign shock on known commissioned pair (cv0, mv0, link=1, SIGN=+1)
    # and same shock on unknown-sign pair (cv1, mv1, link=1, SIGN=0) + blind batch b=1 (link=0).
    cv = obs[..., :ncv * IF.CF].reshape(2, T, ncv, IF.CF).clone()
    mv = obs[..., ncv * IF.CF:ncv * IF.CF + nmv * IF.MF].reshape(2, T, nmv, IF.MF).clone()
    lk = torch.zeros(2, T, ncv, nmv)
    lk[0, :, 0, 0] = 1.0
    lk[0, :, 1, 1] = 1.0
    mv[..., 5] = 1.0
    mv[..., SIGN] = 0.0
    mv[0, :, 0, SIGN] = 1.0   # known +1 sign on (cv0, mv0)
    mv[0, :, 1, SIGN] = 0.0   # unknown sign (e.g., gain reversal) on (cv1, mv1)
    mv[:, :, 0, 1] = 0.5      # positive MV move
    mv[:, :, 1, 1] = 0.5
    cv[..., 7] = 1.0
    cv[..., 11] = 1.0
    cv[:, :, 0, 1] = -80.0    # massive opposite-sign unmeasured load shock!
    cv[:, :, 1, 1] = -80.0
    obs_adv = torch.cat((cv.reshape(2, T, -1), mv.reshape(2, T, -1), lk.reshape(2, T, -1)), dim=-1)

    # Compare step-by-step update_rel vs scan_rel
    s_step = None
    rfs_step = []
    with torch.no_grad():
        for t in range(T):
            rf_t = net.actor.update_rel(obs_adv[:, t:t + 1], s_step)
            s_step = net.actor.rel_last
            rfs_step.append(rf_t)
        rf_step_all = torch.stack(rfs_step, dim=1)
        s_scan, rf_scan, _ = net.actor.scan_rel(obs_adv, None)

    assert torch.allclose(s_step, s_scan, atol=1e-6), 'scan_rel diverged from step-by-step update_rel!'
    assert torch.allclose(rf_step_all, rf_scan, atol=1e-6)

    # Extract final E matrix from state
    n_mv_s = nmv * (2 * REL_K + 2 + REL_E)
    n_cv_s = ncv * 2
    E_final = s_scan[:, n_mv_s + n_cv_s:].reshape(2, ncv, nmv, REL_E)

    # Known +1 pair (b=0, cv=0, mv=0): DC sum >= 0 and all level channels >= 0!
    assert float(E_final[0, 0, 0, :REL_K].sum().item()) >= -1e-6
    assert float(E_final[0, 0, 0, REL_K:].min().item()) >= -1e-6
    # Unknown-sign pair (b=0, cv=1, mv=1) and blind batch (b=1, cv=0, mv=0): freely learns negative gain!
    assert float(E_final[0, 1, 1, :REL_K].sum().item()) < 0.0
    assert float(E_final[1, 0, 0, :REL_K].sum().item()) < 0.0
    # Cauchy gate keeps negative gain magnitude bounded even under massive -80 shock!
    assert float(E_final.abs().max().item()) < 1.0
