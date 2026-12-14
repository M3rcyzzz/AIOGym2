"""Verification & anti-leakage tests for #336 (ticket-digest disjointness & structural holdout)."""
from __future__ import annotations

import math

import pytest
import torch

import hflash
from aio.belief_falsify import (
    SUBSPACE_EVAL_STRUCTURES,
    SUBSPACE_MOTHER_STRUCTURES,
    SUBSPACE_TRAIN_STRUCTURES,
    build_mimo_subspace_pair,
    run_mimo_subspace_falsification,
    sample_subspace_mode_pair,
    subspace_structure_signature,
    subspace_ticket_digest,
)


def _bc_key(spec: dict) -> tuple[tuple[int, ...], tuple[int, ...]]:
    b_t = tuple(int(round(float(v))) for v in spec["b"].tolist())
    c_t = tuple(int(round(float(v))) for v in spec["c"].tolist())
    return (b_t, c_t)


def test_336_verbatim_colliding_pairs_and_seed_sweeps_disjoint() -> None:
    """Verify #336 verbatim colliding seeds and 128/512-seed sweeps have ZERO overlap on final tickets."""
    torch.set_num_threads(1)

    # 1. Exact previously colliding pairs on single_mode with permute_axes=True
    for m, s_tr, s_ev in ((8, 33307, 33301), (12, 33729, 33399)):
        tr = sample_subspace_mode_pair(m, split="train", seed=s_tr, permute_axes=True, flip_signs=False, structure="single_mode")
        ev = sample_subspace_mode_pair(m, split="eval", seed=s_ev, permute_axes=True, flip_signs=False, structure="single_mode")
        assert tr["holdout_level"] == "ticket_only"
        assert ev["holdout_level"] == "ticket_only"
        assert tr["ticket_digest"] != ev["ticket_digest"]
        assert not (torch.equal(tr["H_pos"], ev["H_pos"]) and torch.equal(tr["b"], ev["b"]) and torch.equal(tr["c"], ev["c"]))

    # 2. Exact #336 consecutive seed sweeps: m=8 (128 seeds) and m=12 (512 seeds)
    for m, n_seeds in ((8, 128), (12, 512)):
        tr_digs, ev_digs = set(), set()
        tr_bc, ev_bc = set(), set()
        for offset in range(n_seeds):
            seed = 33300 + offset
            tr = sample_subspace_mode_pair(m, split="train", seed=seed, permute_axes=True, flip_signs=False, structure="single_mode")
            ev = sample_subspace_mode_pair(m, split="eval", seed=seed, permute_axes=True, flip_signs=False, structure="single_mode")
            tr_digs.add(tr["ticket_digest"])
            ev_digs.add(ev["ticket_digest"])
            tr_bc.add(_bc_key(tr))
            ev_bc.add(_bc_key(ev))
        assert tr_digs.isdisjoint(ev_digs), f"m={m} train/eval ticket digests overlapped!"
        assert tr_bc.isdisjoint(ev_bc), f"m={m} train/eval realized (b, c) pairs overlapped!"


def test_336_ticket_digest_ignores_noise_and_random_baseline() -> None:
    spec_a = sample_subspace_mode_pair(8, split="canonical", seed=101, permute_axes=False, flip_signs=False)
    spec_b = sample_subspace_mode_pair(8, split="canonical", seed=999, permute_axes=False, flip_signs=False)
    # Different seeds produce different rand_u, yet identical underlying (H_pos, H_neg, b, c, blind_u, info_u)
    assert not torch.equal(spec_a["rand_u"], spec_b["rand_u"])
    assert spec_a["ticket_digest"] == spec_b["ticket_digest"]
    assert subspace_ticket_digest(spec_a) == subspace_ticket_digest(spec_b)

    # Sensor noise cannot mask identical underlying ticket in falsification metadata
    class _ZeroCtl:
        def reset(self, info: object) -> None: ...
        def act(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
            return torch.zeros_like(obs["mv_pos"])

    r0 = run_mimo_subspace_falsification(_ZeroCtl, m=8, split="canonical", seed=33308, sensor_noise_std=0.0, swap_scope="full")
    r1 = run_mimo_subspace_falsification(_ZeroCtl, m=8, split="canonical", seed=33308, sensor_noise_std=0.05, swap_scope="full")
    assert r0["ticket_digest"] == r1["ticket_digest"]


def test_336_permutation_and_sign_invariant_mother_structure_holdout() -> None:
    """Verify structure='auto' splits hold out provably permutation- & sign-flip-inequivalent mother structures."""
    torch.set_num_threads(1)
    for m in (8, 12, 16, 20):
        tr_sigs, ev_sigs = set(), set()
        tr_structs, ev_structs = set(), set()
        for s in range(16):
            tr = sample_subspace_mode_pair(m, split="train", seed=44000 + s, permute_axes=True, flip_signs=True, structure="auto")
            ev = sample_subspace_mode_pair(m, split="eval", seed=44000 + s, permute_axes=True, flip_signs=True, structure="auto")
            assert tr["holdout_level"] == "mother_structure"
            assert ev["holdout_level"] == "mother_structure"
            tr_structs.add(tr["structure"])
            ev_structs.add(ev["structure"])
            tr_sigs.add(tr["structure_signature"]["signature_key"])
            ev_sigs.add(ev["structure_signature"]["signature_key"])
        assert tr_structs.issubset(set(SUBSPACE_TRAIN_STRUCTURES))
        assert ev_structs.issubset(set(SUBSPACE_EVAL_STRUCTURES))
        assert tr_sigs.isdisjoint(ev_sigs), f"m={m} invariant mother-structure signatures overlapped!"

    # Explicit invariance check: arbitrary permutation P and sign flip D_s preserve signature_key
    for struct in SUBSPACE_MOTHER_STRUCTURES:
        base = sample_subspace_mode_pair(12, split="canonical", seed=1, permute_axes=False, flip_signs=False, structure=struct)
        rand = sample_subspace_mode_pair(12, split="canonical", seed=77, permute_axes=True, flip_signs=True, structure=struct)
        assert base["structure_signature"]["signature_key"] == rand["structure_signature"]["signature_key"]
        sig_check = subspace_structure_signature(rand["H_pos"], rand["H_neg"])
        assert sig_check["signature_key"] == base["structure_signature"]["signature_key"]


@pytest.mark.parametrize("structure", SUBSPACE_MOTHER_STRUCTURES)
def test_336_all_mother_structures_satisfy_identifiability_proof_and_hflash_parity(structure: str) -> None:
    """Every mother structure must independently prove:
    positivity, diagonal dominance, identical RGA pairing, H+^T H+ == H-^T H-,
    rank-(m-1) blind invisibility, opposite optimal actions +-b, matched-budget info separation,
    and real H-Flash causal twin parity."""
    torch.set_num_threads(1)
    for m in (8, 12, 20):
        spec = sample_subspace_mode_pair(m, split="canonical", seed=33600 + m, permute_axes=True, flip_signs=False, structure=structure)
        Hp, Hn = spec["H_pos"], spec["H_neg"]
        b, c = spec["b"], spec["c"]
        x, z = spec["blind_u"], spec["info_u"]
        sig = spec["structure_signature"]

        assert float(Hp.min().item()) > 0.0 and float(Hn.min().item()) > 0.0
        assert torch.equal(Hp.argmax(-1), torch.arange(m))
        assert torch.equal(Hn.argmax(-1), torch.arange(m))
        assert spec["same_default_rga"] is True
        assert float((Hp.T @ Hp - Hn.T @ Hn).abs().max().item()) < 1e-12
        assert float((Hp @ b - 0.5 * b).abs().max().item()) < 1e-12
        assert float((Hn @ b + 0.5 * b).abs().max().item()) < 1e-12
        assert float((Hp @ c - 0.75 * c).abs().max().item()) < 1e-12
        assert float((Hn @ c - 0.75 * c).abs().max().item()) < 1e-12

        # Distinct structural invariant per mother family
        if structure == "single_mode":
            assert sig["asymmetry_fro_pos"] == 0.0
            assert 1.15 not in sig["singular_values_pos"]
        elif structure == "dual_mode_asymmetric_gain":
            assert sig["asymmetry_fro_pos"] == 0.0
            assert 1.15 in sig["singular_values_pos"]
        elif structure == "one_way_cross_block":
            assert abs(sig["asymmetry_fro_pos"] - 0.30 * math.sqrt(2.0)) < 1e-4

        # Blind rank-(m-1) invisibility & informative disambiguation (using physical y = H u)
        assert int(torch.linalg.matrix_rank(x).item()) == m - 1
        assert int(torch.linalg.matrix_rank(z).item()) == m - 1
        y_blind_diff = (torch.einsum("ij,tj->ti", Hp, x) - torch.einsum("ij,tj->ti", Hn, x)).abs().max().item()
        y_info_diff = (torch.einsum("ij,tj->ti", Hp, z) - torch.einsum("ij,tj->ti", Hn, z)).abs().max().item()
        assert y_blind_diff < 1e-12
        assert abs(y_info_diff - (0.5 / m)) < 1e-12

        # Exact optimal costs along +-b on static box [-1, 1]^m
        def _j(H: torch.Tensor, xv: torch.Tensor) -> float:
            err = H @ xv - b
            return float(((err @ err) + 0.25 * (xv @ xv)).item() / (2.0 * m))

        assert abs(_j(Hp, torch.zeros_like(b)) - 0.5) < 1e-12
        assert abs(_j(Hp, b) - 0.25) < 1e-12 and abs(_j(Hn, -b) - 0.25) < 1e-12
        assert abs(_j(Hp, -b) - 1.25) < 1e-12 and abs(_j(Hn, b) - 1.25) < 1e-12

    # Real H-Flash causal lagged twin replay for m=8
    bp, bn, meta = build_mimo_subspace_pair(
        m=8,
        n_units=2,
        seed=33608,
        split="canonical",
        permute_axes=True,
        flip_signs=False,
        structure=structure,
        pole_r=-0.45,
        sensor_noise_std=0.0,
    )
    for traj_name, expect_zero in (("blind_u", True), ("info_u", False)):
        u_seq = meta[traj_name]
        sp, sn = hflash.reset(bp, calm=True), hflash.reset(bn, calm=True)
        max_diff = 0.0
        for k in range(u_seq.shape[0]):
            op, on = hflash.observe(bp, sp, k), hflash.observe(bn, sn, k)
            max_diff = max(max_diff, float((op["cv_value"] - on["cv_value"]).abs().max().item()))
            xc = u_seq[k].float()
            xp = u_seq[k - 1].float() if k > 0 else torch.zeros_like(xc)
            act = ((xc - xp) / 0.5).view(1, 8).expand(2, 8)
            sp, _ = hflash.step(bp, sp, act, k)
            sn, _ = hflash.step(bn, sn, act, k)
        op, on = hflash.observe(bp, sp, u_seq.shape[0]), hflash.observe(bn, sn, u_seq.shape[0])
        max_diff = max(max_diff, float((op["cv_value"] - on["cv_value"]).abs().max().item()))
        if expect_zero:
            assert max_diff < 1e-5, f"{structure}: blind H-Flash replay leaked diff={max_diff}"
        else:
            assert max_diff > 0.2 * (0.5 / 8.0), f"{structure}: info H-Flash replay diff collapsed={max_diff}"
