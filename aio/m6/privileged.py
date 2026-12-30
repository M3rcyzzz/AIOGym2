"""Training-only Privileged Modules for AIO M.6 (Constitution Art. 2 Zero-Leakage):
  - Route 1: Asymmetric Actor-Critic (`M6PrivilegedCritic` + `compute_gae_advantages`)
  - Route 2: RMA Privileged Neural Teacher (`M6PrivTeacher`) & Latent Alignment (`M6LatentAlignHead`)

Strictly training-only: NEVER imported by `aio/m6/model.py` or `aio/m6/controller.py`, NEVER
saved into deploy checkpoints, and `M6PrivTeacher` checkpoints are unconditionally rejected
by `load_deploy_checkpoint`.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import os
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint

from aio.dense_apc import RMSNorm, extract_privileged_snapshot, symlog
from aio.m2_env import extract_fault_targets_m2
from aio.m6.model import CF_M6, LOG_STD_INIT_BIAS, LOG_STD_MAX, LOG_STD_MIN, MF_M6
from hflash.core.types import ProcessBatch, SimState
from hflash.protocol.obs import permute_action

P_CV_DIM, P_MV_DIM, P_EDGE_DIM = 27, 11, 6
PRIV_TEACHER_ARCH: str = "aio.m6.privileged_teacher/1.0"


def symexp_safe(x: torch.Tensor) -> torch.Tensor:
    """Bounded exact inverse of `symlog` (`[-1.2e6, 1.2e6]` via `clamp(-14, 14)`)."""
    x_c = x.float().clamp(-14.0, 14.0)
    return torch.sign(x_c) * torch.expm1(x_c.abs())


@torch.no_grad()
def extract_m6_priv_step_features(
    batch: ProcessBatch, state: SimState, prev_yt: torch.Tensor, k_sim: int, *,
    told_mask: torch.Tensor, s_sign: torch.Tensor, outer_pi_bm: torch.Tensor, device: Union[str, torch.device],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract training-only privileged step features `(priv_cv (B,C,27), priv_mv (B,M,11), priv_edge (B,C,M,6))`."""
    dev = torch.device(device)
    snap = extract_privileged_snapshot(batch, state, prev_yt, int(k_sim), told_mask=told_mask, s_sign=s_sign, device=dev)
    fr_cv, stk_mv = extract_fault_targets_m2(batch, state, int(k_sim), device=dev)
    if batch.cap is not None:
        c_raw = batch.cap.active_at(int(k_sim)).to(torch.float32)
        cap_act = (permute_action(c_raw, batch.mv_perm) if batch.mv_perm is not None else c_raw).to(dev, torch.float32)
    else:
        cap_act = torch.zeros((int(batch.n), int(batch.nmv)), device=dev, dtype=torch.float32)
    cm, mm = snap["cv_mask"].to(dev, torch.float32), snap["mv_mask"].to(dev, torch.float32)
    opi = outer_pi_bm.to(device=dev, dtype=torch.float32)
    priv_cv = torch.cat((snap["p_cv"], fr_cv[..., None]), dim=-1).nan_to_num(0.0, 0.0, 0.0) * cm[..., None]
    priv_mv = torch.cat((snap["p_mv_base"], stk_mv[..., None], cap_act[..., None], opi[..., None]), dim=-1).nan_to_num(0.0, 0.0, 0.0) * mm[..., None]
    priv_edge = snap["p_edge"].nan_to_num(0.0, 0.0, 0.0) * (cm[:, :, None] * mm[:, None, :])[..., None]
    return priv_cv.float(), priv_mv.float(), priv_edge.float()


@dataclass(frozen=True)
class M6PrivConfig:
    """Configuration for the unified lightweight variable-shape privileged graph-recurrent backbone."""

    d_ch: int = 256
    d_edge: int = 64
    n_layers: int = 3
    n_heads: int = 4
    d_z: int = 64
    d_z_edge: int = 32
    mf_dim: int = MF_M6

    def __post_init__(self) -> None:
        if any(int(v) <= 0 for v in (self.d_ch, self.d_edge, self.n_layers, self.n_heads, self.d_z, self.d_z_edge, self.mf_dim)):
            raise ValueError(f"M6PrivConfig dimensions must be positive, got {self}")
        if int(self.d_ch) % int(self.n_heads) != 0:
            raise ValueError(f"d_ch={self.d_ch} must be divisible by n_heads={self.n_heads}")

    @property
    def head_dim(self) -> int:
        return int(self.d_ch) // int(self.n_heads)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "M6PrivConfig":
        return cls(**{k: int(data[k]) for k in cls.__dataclass_fields__ if k in data})


@dataclass
class M6PrivState:
    """Recurrent GRU state `(B, C + M, d_ch)` for `M6PrivBackbone`."""

    gru_h: torch.Tensor

    def detach(self) -> "M6PrivState":
        return M6PrivState(self.gru_h.detach())


def clone_expand_priv_state(state: M6PrivState, k: int) -> M6PrivState:
    return M6PrivState(state.gru_h.repeat_interleave(int(k), dim=0).contiguous())


def select_priv_state(state: M6PrivState, idx: torch.Tensor) -> M6PrivState:
    return M6PrivState(state.gru_h.index_select(0, idx.to(device=state.gru_h.device, dtype=torch.long)).contiguous())


def cat_priv_states(states: Sequence[M6PrivState]) -> M6PrivState:
    return M6PrivState(torch.cat([s.gru_h for s in states], dim=0))


class _PrivGraphBlock(nn.Module):
    """Edge-biased full-node (`C+M`) Graph Transformer block + bipartite message passing + SwiGLU."""

    def __init__(self, d_ch: int, d_edge: int, n_heads: int, *, n_layers: int) -> None:
        super().__init__()
        self.d_ch, self.n_heads, self.head_dim = d_ch, n_heads, d_ch // n_heads
        rs = 1.0 / math.sqrt(2.0 * max(1, int(n_layers)))
        self.norm_attn, self.norm_edge = RMSNorm(d_ch), RMSNorm(d_edge)
        self.qkv_proj, self.out_proj = nn.Linear(d_ch, 3 * d_ch, bias=False), nn.Linear(d_ch, d_ch, bias=False)
        self.q_norm, self.k_norm = RMSNorm(self.head_dim), RMSNorm(self.head_dim)
        self.edge_bias = nn.Linear(d_edge, n_heads, bias=False)
        nn.init.normal_(self.edge_bias.weight, std=0.01)

        self.norm_bi = RMSNorm(d_ch)
        self.v_cv, self.v_mv = nn.Linear(d_ch, d_edge, bias=False), nn.Linear(d_ch, d_edge, bias=False)
        self.msg_m2c_out, self.msg_c2m_out = nn.Linear(d_edge, d_ch, bias=False), nn.Linear(d_edge, d_ch, bias=False)
        nn.init.normal_(self.msg_m2c_out.weight, std=0.02 * rs)
        nn.init.normal_(self.msg_c2m_out.weight, std=0.02 * rs)

        d_ff = 2 * d_ch
        self.norm_ffn = RMSNorm(d_ch)
        self.ffn_gate_up, self.ffn_down = nn.Linear(d_ch, 2 * d_ff, bias=False), nn.Linear(d_ff, d_ch, bias=False)
        with torch.no_grad():
            self.out_proj.weight.mul_(rs)
            self.ffn_down.weight.mul_(rs)

    def forward(
        self, x: torch.Tensor, e_cm: torch.Tensor, cv_mask: torch.Tensor, mv_mask: torch.Tensor,
        on: torch.Tensor, key_mask: torch.Tensor, inv_c: torch.Tensor, inv_m: torch.Tensor,
    ) -> torch.Tensor:
        N_bt, C, M, _ = e_cm.shape
        N, H, dh = C + M, self.n_heads, self.head_dim
        qkv = self.qkv_proj(self.norm_attn(x)).reshape(N_bt, N, 3, H, dh)
        q, k, v = (qkv[:, :, i].transpose(1, 2) for i in range(3))
        q, k = self.q_norm(q), self.k_norm(k)

        en = self.norm_edge(e_cm)
        b_c2m = self.edge_bias(en).permute(0, 3, 1, 2)
        attn_bias = torch.cat((
            torch.cat((b_c2m.new_zeros(N_bt, H, C, C), b_c2m), dim=-1),
            torch.cat((b_c2m.transpose(-2, -1), b_c2m.new_zeros(N_bt, H, M, M)), dim=-1),
        ), dim=-2) + key_mask.to(b_c2m.dtype)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias).transpose(1, 2).reshape(N_bt, N, self.d_ch)
        x = x + self.out_proj(y) * on[..., None]

        xb = self.norm_bi(x)
        msg_m2c = torch.einsum("ncmd,nmd->ncd", en, self.v_mv(xb[:, C:]) * mv_mask[..., None]) * inv_m
        msg_c2m = torch.einsum("ncmd,ncd->nmd", en, self.v_cv(xb[:, :C]) * cv_mask[..., None]) * inv_c
        x = x + torch.cat((self.msg_m2c_out(msg_m2c) * cv_mask[..., None], self.msg_c2m_out(msg_c2m) * mv_mask[..., None]), dim=1)
        gate, up = self.ffn_gate_up(self.norm_ffn(x)).chunk(2, dim=-1)
        return x + self.ffn_down(F.silu(gate) * up) * on[..., None]


class M6PrivBackbone(nn.Module):
    """Variable-shape Graph-Recurrent Backbone shared by `M6PrivilegedCritic` and `M6PrivTeacher`."""

    def __init__(self, cfg: Optional[M6PrivConfig] = None) -> None:
        super().__init__()
        self.cfg = cfg if cfg is not None else M6PrivConfig()
        d, de = self.cfg.d_ch, self.cfg.d_edge
        self.cv_proj, self.mv_proj = nn.Linear(CF_M6 + P_CV_DIM, d), nn.Linear(int(self.cfg.mf_dim) + P_MV_DIM, d)
        self.role_cv, self.role_mv = nn.Parameter(torch.empty(d)), nn.Parameter(torch.empty(d))
        nn.init.normal_(self.role_cv, std=0.02)
        nn.init.normal_(self.role_mv, std=0.02)
        self.edge_proj = nn.Sequential(nn.Linear(3 + P_EDGE_DIM, de), RMSNorm(de), nn.SiLU(), nn.Linear(de, de))
        self.edge_norm = RMSNorm(de)

        self.gru_norm, self.gru = RMSNorm(d), nn.GRU(d, d, batch_first=True)
        self.gru_out = nn.Linear(d, d, bias=False)
        nn.init.zeros_(self.gru_out.weight)

        self.blocks = nn.ModuleList([_PrivGraphBlock(d, de, self.cfg.n_heads, n_layers=self.cfg.n_layers) for _ in range(self.cfg.n_layers)])
        self.final_norm = RMSNorm(d)
        self.z_cv_proj, self.z_cv_norm = nn.Linear(d, self.cfg.d_z, bias=False), RMSNorm(self.cfg.d_z)
        self.z_mv_proj, self.z_mv_norm = nn.Linear(d, self.cfg.d_z, bias=False), RMSNorm(self.cfg.d_z)
        self.z_edge_proj, self.z_edge_norm = nn.Linear(de, self.cfg.d_z_edge, bias=False), RMSNorm(self.cfg.d_z_edge)

    def init_state(self, B: int, C: int, M: int, device: Union[str, torch.device], dtype: torch.dtype = torch.float32) -> M6PrivState:
        return M6PrivState(torch.zeros((B, C + M, self.cfg.d_ch), device=torch.device(device), dtype=dtype))

    def _embed(
        self, cv_feat: torch.Tensor, mv_feat: torch.Tensor, pair_prior: torch.Tensor,
        priv_cv: torch.Tensor, priv_mv: torch.Tensor, priv_edge: torch.Tensor, cv_mask: torch.Tensor, mv_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        dt = cv_feat.dtype
        cm, mm = cv_mask.to(dt), mv_mask.to(dt)
        pm = cm[..., :, None] * mm[..., None, :]
        h_cv0 = (self.cv_proj(torch.cat((cv_feat, priv_cv.to(dt)), dim=-1)) + self.role_cv) * cm[..., None]
        h_mv0 = (self.mv_proj(torch.cat((mv_feat, priv_mv.to(dt)), dim=-1)) + self.role_mv) * mm[..., None]
        e_cm = self.edge_norm(self.edge_proj(torch.cat((pair_prior.to(dt), priv_edge.to(dt)), dim=-1))) * pm[..., None]
        return torch.cat((h_cv0, h_mv0), dim=-2), e_cm, torch.cat((cm, mm), dim=-1), pm

    def _run_blocks(
        self, x: torch.Tensor, e_cm: torch.Tensor, cv_mask: torch.Tensor, mv_mask: torch.Tensor, on: torch.Tensor, *, grad_ckpt: bool = False
    ) -> torch.Tensor:
        dt = x.dtype
        neg = -1e4 if dt == torch.float16 else -1e9
        key_mask = torch.where(on > 0.5, torch.zeros_like(on, dtype=torch.float32), torch.full_like(on, neg, dtype=torch.float32))[:, None, None, :]
        inv_c = cv_mask.float().sum(dim=-1).clamp_min(1.0).reciprocal().to(dt)[:, None, None]
        inv_m = mv_mask.float().sum(dim=-1).clamp_min(1.0).reciprocal().to(dt)[:, None, None]
        use_ckpt = bool(grad_ckpt) and self.training and torch.is_grad_enabled()
        for blk in self.blocks:
            x = torch.utils.checkpoint.checkpoint(blk, x, e_cm, cv_mask, mv_mask, on, key_mask, inv_c, inv_m, use_reentrant=False) if use_ckpt else blk(x, e_cm, cv_mask, mv_mask, on, key_mask, inv_c, inv_m)
        return self.final_norm(x) * on[..., None]

    def _finish(
        self, h_cv: torch.Tensor, h_mv: torch.Tensor, e_cm: torch.Tensor,
        cv_mask: torch.Tensor, mv_mask: torch.Tensor, pm: torch.Tensor, h_n: torch.Tensor, B: int, N: int,
    ) -> dict[str, Any]:
        return {
            "h_cv": h_cv, "h_mv": h_mv, "e_cm": e_cm,
            "z_cv": self.z_cv_norm(self.z_cv_proj(h_cv)) * cv_mask.to(h_cv.dtype)[..., None],
            "z_mv": self.z_mv_norm(self.z_mv_proj(h_mv)) * mv_mask.to(h_mv.dtype)[..., None],
            "z_edge": self.z_edge_norm(self.z_edge_proj(e_cm)) * pm.to(e_cm.dtype)[..., None],
            "state": M6PrivState(h_n.reshape(B, N, self.cfg.d_ch).detach()),
        }

    def forward_seq(
        self, cv_feat: torch.Tensor, mv_feat: torch.Tensor, pair_prior: torch.Tensor,
        priv_cv: torch.Tensor, priv_mv: torch.Tensor, priv_edge: torch.Tensor,
        cv_mask: torch.Tensor, mv_mask: torch.Tensor, state: Optional[M6PrivState] = None, *, grad_ckpt: bool = False,
    ) -> dict[str, Any]:
        B, T, C, _ = cv_feat.shape
        M, dev, dt = mv_feat.shape[2], cv_feat.device, cv_feat.dtype
        N = C + M
        x0, e_cm, on, pm = self._embed(cv_feat, mv_feat, pair_prior, priv_cv, priv_mv, priv_edge, cv_mask, mv_mask)
        h0 = state.gru_h.to(dev, torch.float32).reshape(1, B * N, self.cfg.d_ch).contiguous() if state is not None else torch.zeros(1, B * N, self.cfg.d_ch, device=dev, dtype=torch.float32)
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            g_out, h_n = self.gru(self.gru_norm(x0).transpose(1, 2).reshape(B * N, T, self.cfg.d_ch).float(), h0)
        h = (x0 + self.gru_out(g_out.to(dt).reshape(B, N, T, self.cfg.d_ch).transpose(1, 2))) * on[..., None]
        x_out = self._run_blocks(
            h.reshape(B * T, N, self.cfg.d_ch), e_cm.reshape(B * T, C, M, self.cfg.d_edge),
            cv_mask.to(dt).reshape(B * T, C), mv_mask.to(dt).reshape(B * T, M), on.reshape(B * T, N), grad_ckpt=grad_ckpt,
        ).reshape(B, T, N, self.cfg.d_ch)
        return self._finish(x_out[:, :, :C], x_out[:, :, C:], e_cm, cv_mask, mv_mask, pm, h_n, B, N)

    def step(
        self, cv_feat: torch.Tensor, mv_feat: torch.Tensor, pair_prior: torch.Tensor,
        priv_cv: torch.Tensor, priv_mv: torch.Tensor, priv_edge: torch.Tensor,
        cv_mask: torch.Tensor, mv_mask: torch.Tensor, state: Optional[M6PrivState] = None,
    ) -> dict[str, Any]:
        B, C, _ = cv_feat.shape
        M, dev, dt = mv_feat.shape[1], cv_feat.device, cv_feat.dtype
        N = C + M
        st = state if state is not None else self.init_state(B, C, M, dev, torch.float32)
        x0, e_cm, on, pm = self._embed(cv_feat, mv_feat, pair_prior, priv_cv, priv_mv, priv_edge, cv_mask, mv_mask)
        h0 = st.gru_h.to(dev, torch.float32).reshape(1, B * N, self.cfg.d_ch).contiguous()
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            g_out, h_n = self.gru(self.gru_norm(x0).reshape(B * N, 1, self.cfg.d_ch).float(), h0)
        h = (x0 + self.gru_out(g_out.to(dt).reshape(B, N, self.cfg.d_ch))) * on[..., None]
        x_out = self._run_blocks(h, e_cm, cv_mask.to(dt), mv_mask.to(dt), on, grad_ckpt=False)
        return self._finish(x_out[:, :C], x_out[:, C:], e_cm, cv_mask, mv_mask, pm, h_n, B, N)


class _PrivValueHead(nn.Module):
    """Attention + mean + max masked pooling over `h_cv`/`h_mv` + log-size -> FP32 symlog scalar."""

    def __init__(self, d_ch: int) -> None:
        super().__init__()
        d_h = max(32, d_ch // 2)
        self.cv_attn_q, self.mv_attn_q = nn.Linear(d_ch, 1), nn.Linear(d_ch, 1)
        self.mlp = nn.Sequential(nn.Linear(6 * d_ch + 2, d_ch), RMSNorm(d_ch), nn.SiLU(), nn.Linear(d_ch, d_h), RMSNorm(d_h), nn.SiLU(), nn.Linear(d_h, 1))
        nn.init.orthogonal_(self.mlp[-1].weight, gain=1.0)
        nn.init.constant_(self.mlp[-1].bias, -3.0)

    @staticmethod
    def _pool(h: torch.Tensor, mask: torch.Tensor, q_layer: nn.Linear) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        m_b = mask > 0.5
        m_f = m_b.to(torch.float32)
        cnt = m_f.sum(dim=-1, keepdim=True)
        has, hf = (cnt > 0.5).to(torch.float32), h.float()
        w = torch.softmax(q_layer(hf)[..., 0].float().masked_fill(~m_b, -1e9), dim=-1) * m_f
        return (w[..., None] * hf).sum(dim=-2) * has, (hf * m_f[..., None]).sum(dim=-2) / cnt.clamp_min(1.0), hf.masked_fill(~m_b[..., None], -1e9).amax(dim=-2) * has, cnt.clamp_min(1.0)

    def forward(self, h_cv: torch.Tensor, h_mv: torch.Tensor, cv_mask: torch.Tensor, mv_mask: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=h_cv.device.type, enabled=False):
            ca, cm, cx, c_eff = self._pool(h_cv, cv_mask, self.cv_attn_q)
            ma, mm, mx, m_eff = self._pool(h_mv, mv_mask, self.mv_attn_q)
            x = torch.cat((ca, cm, cx, ma, mm, mx, torch.log(c_eff / 12.0), torch.log(m_eff / 5.0)), dim=-1).float()
            return self.mlp(x)[..., 0].float()


# ==============================================================================
# Route 1: Asymmetric Actor-Critic (`M6PrivilegedCritic` + `compute_gae_advantages`)
# ==============================================================================
class M6PrivilegedCritic(nn.Module):
    """Training-only privileged value function `V_priv(s_t, e_t)` in symlog space (~3M params default)."""

    def __init__(self, cfg: Optional[M6PrivConfig] = None) -> None:
        super().__init__()
        self.cfg = cfg if cfg is not None else M6PrivConfig()
        self.backbone = M6PrivBackbone(self.cfg)
        self.value_head = _PrivValueHead(self.cfg.d_ch)

    def init_state(self, B: int, C: int, M: int, device: Union[str, torch.device], dtype: torch.dtype = torch.float32) -> M6PrivState:
        return self.backbone.init_state(B, C, M, device, dtype)

    def forward_seq(self, cv_feat: torch.Tensor, mv_feat: torch.Tensor, pair_prior: torch.Tensor, priv_cv: torch.Tensor, priv_mv: torch.Tensor, priv_edge: torch.Tensor, cv_mask: torch.Tensor, mv_mask: torch.Tensor, state: Optional[M6PrivState] = None, *, grad_ckpt: bool = False) -> dict[str, Any]:
        out = self.backbone.forward_seq(cv_feat, mv_feat, pair_prior, priv_cv, priv_mv, priv_edge, cv_mask, mv_mask, state=state, grad_ckpt=grad_ckpt)
        return {"v_sym": self.value_head(out["h_cv"], out["h_mv"], cv_mask, mv_mask), "state": out["state"]}

    def step(self, cv_feat: torch.Tensor, mv_feat: torch.Tensor, pair_prior: torch.Tensor, priv_cv: torch.Tensor, priv_mv: torch.Tensor, priv_edge: torch.Tensor, cv_mask: torch.Tensor, mv_mask: torch.Tensor, state: Optional[M6PrivState] = None) -> dict[str, Any]:
        out = self.backbone.step(cv_feat, mv_feat, pair_prior, priv_cv, priv_mv, priv_edge, cv_mask, mv_mask, state=state)
        return {"v_sym": self.value_head(out["h_cv"], out["h_mv"], cv_mask, mv_mask), "state": out["state"]}


@torch.no_grad()
def compute_gae_advantages(
    costs: torch.Tensor, alive_pre: torch.Tensor, v_sym: torch.Tensor, v_boot_sym: torch.Tensor,
    *, alive_end: Optional[torch.Tensor] = None, gamma: float = 0.99, gae_lambda: float = 0.95,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute symlog TD(lambda) targets, unbiased initial-state-scaled GAE advantages, and real returns."""
    B, H = costs.shape
    dev = costs.device
    valid = alive_pre.to(device=dev, dtype=torch.bool)
    v_real, v_boot_real = symexp_safe(v_sym.detach().to(dev)), symexp_safe(v_boot_sym.detach().to(dev))
    ae_raw = alive_end.to(device=dev, dtype=torch.bool) if alive_end is not None else valid[:, -1]
    ae = ae_raw & valid[:, -1]
    v_next_h = torch.where(ae, v_boot_real, torch.zeros_like(v_boot_real))

    gae_seq = torch.zeros((B, H), device=dev, dtype=torch.float32)
    ret_real = torch.zeros((B, H), device=dev, dtype=torch.float32)
    gae = torch.zeros(B, device=dev, dtype=torch.float32)
    g_f, gl_f = float(gamma), float(gamma) * float(gae_lambda)
    next_v = v_next_h
    for t in range(H - 1, -1, -1):
        al_t = valid[:, t]
        # Dead ticks (~alive_pre) are never critic-supervised; replace OOD V(s_dead) with the
        # exact absorbing discounted cost-to-go so dead-state critic values never leak into live TD/GAE.
        v_dead_t = -costs[:, t].float() + g_f * next_v
        v_cur_t = torch.where(al_t, v_real[:, t], v_dead_t)
        delta = -costs[:, t].float() + g_f * next_v - v_cur_t
        gae = torch.where(al_t, delta + gl_f * gae, torch.zeros_like(gae))
        gae_seq[:, t], ret_real[:, t] = gae, gae + v_cur_t
        next_v = v_cur_t

    ret_sym_target = symlog(ret_real)
    # Unbiased initial-state cost-to-go scale (depends strictly on t=0 live state, zero dependence on a_{0..H-1})
    v0_live = torch.where(valid[:, 0], v_real[:, 0], torch.zeros_like(v_real[:, 0]))
    adv_scaled = gae_seq / v0_live.abs().clamp_min(10.0)[:, None]
    if int(valid.sum().item()) >= 2:
        vals = adv_scaled[valid]
        adv_norm = torch.where(valid, ((adv_scaled - vals.mean()) / (vals.std(unbiased=False) + 1e-6)).clamp(-5.0, 5.0), torch.zeros_like(adv_scaled))
    else:
        adv_norm = torch.zeros_like(adv_scaled)
    return ret_sym_target, adv_norm, ret_real


# ==============================================================================
# Route 2: RMA Privileged Neural Teacher (`M6PrivTeacher`) & Latent Align Head
# ==============================================================================
class M6PrivTeacher(nn.Module):
    """Training-only ~10M Privileged Neural Teacher with canonical action, value, and latent heads."""

    def __init__(self, cfg: Optional[M6PrivConfig] = None) -> None:
        super().__init__()
        self.cfg = cfg if cfg is not None else M6PrivConfig(d_ch=384, d_edge=96, n_layers=5, n_heads=6, d_z=64, d_z_edge=32)
        self.backbone = M6PrivBackbone(self.cfg)
        d, d_ro = self.cfg.d_ch, max(32, self.cfg.d_ch // 2)
        self.mu_head = nn.Sequential(nn.Linear(d, d_ro, bias=False), RMSNorm(d_ro), nn.SiLU(), nn.Linear(d_ro, 1))
        nn.init.normal_(self.mu_head[0].weight, std=1.0 / math.sqrt(float(d)))
        nn.init.normal_(self.mu_head[3].weight, std=0.02 / math.sqrt(float(d_ro)))
        nn.init.zeros_(self.mu_head[3].bias)
        self.log_std_head = nn.Linear(d, 1)
        nn.init.normal_(self.log_std_head.weight, std=0.02 / math.sqrt(float(d)))
        nn.init.constant_(self.log_std_head.bias, LOG_STD_INIT_BIAS)
        self.value_head = _PrivValueHead(d)
        # Mask previous-action channels so the Markov privileged teacher cannot short-circuit via prev_act causal confusion.
        mf_dim = int(self.cfg.mf_dim)
        mv_cmask = torch.ones(mf_dim, dtype=torch.float32)
        if mf_dim == 20:
            mv_cmask[[1, 2, 3, 19]] = 0.0
        else:
            mv_cmask[[1, 2, 8, 9]] = 0.0
        self.register_buffer("_mv_causal_mask", mv_cmask, persistent=False)

    def _mask_mv_shortcuts(self, mv_feat: torch.Tensor) -> torch.Tensor:
        return mv_feat * self._mv_causal_mask.to(device=mv_feat.device, dtype=mv_feat.dtype)

    def init_state(self, B: int, C: int, M: int, device: Union[str, torch.device], dtype: torch.dtype = torch.float32) -> M6PrivState:
        return self.backbone.init_state(B, C, M, device, dtype)

    def _pack(
        self, out: dict[str, Any], cv_mask: torch.Tensor, mv_mask: torch.Tensor, s_sign: torch.Tensor,
        *, detach_value: bool = False,
    ) -> dict[str, Any]:
        mm_f = mv_mask.float()
        mu_p = self.mu_head(out["h_mv"])[..., 0].float() * mm_f
        ls_p = self.log_std_head(out["h_mv"])[..., 0].float().clamp(LOG_STD_MIN, LOG_STD_MAX) * mm_f + LOG_STD_INIT_BIAS * (1.0 - mm_f)
        a_can = torch.tanh(mu_p) * mm_f
        h_cv_v = out["h_cv"].detach() if detach_value else out["h_cv"]
        h_mv_v = out["h_mv"].detach() if detach_value else out["h_mv"]
        return {
            "mu_phys": mu_p, "log_std_phys": ls_p, "a_can": a_can, "a_pub": a_can * s_sign.float(),
            "v_sym": self.value_head(h_cv_v, h_mv_v, cv_mask, mv_mask),
            "z_cv": out["z_cv"], "z_mv": out["z_mv"], "z_edge": out["z_edge"], "state": out["state"],
        }

    def forward_seq(self, cv_feat: torch.Tensor, mv_feat: torch.Tensor, pair_prior: torch.Tensor, priv_cv: torch.Tensor, priv_mv: torch.Tensor, priv_edge: torch.Tensor, cv_mask: torch.Tensor, mv_mask: torch.Tensor, s_sign: torch.Tensor, state: Optional[M6PrivState] = None, *, grad_ckpt: bool = False, detach_value: bool = False) -> dict[str, Any]:
        return self._pack(self.backbone.forward_seq(cv_feat, self._mask_mv_shortcuts(mv_feat), pair_prior, priv_cv, priv_mv, priv_edge, cv_mask, mv_mask, state=state, grad_ckpt=grad_ckpt), cv_mask, mv_mask, s_sign, detach_value=detach_value)

    def step(self, cv_feat: torch.Tensor, mv_feat: torch.Tensor, pair_prior: torch.Tensor, priv_cv: torch.Tensor, priv_mv: torch.Tensor, priv_edge: torch.Tensor, cv_mask: torch.Tensor, mv_mask: torch.Tensor, s_sign: torch.Tensor, state: Optional[M6PrivState] = None, *, detach_value: bool = False) -> dict[str, Any]:
        return self._pack(self.backbone.step(cv_feat, self._mask_mv_shortcuts(mv_feat), pair_prior, priv_cv, priv_mv, priv_edge, cv_mask, mv_mask, state=state), cv_mask, mv_mask, s_sign, detach_value=detach_value)


def save_priv_teacher_checkpoint(teacher: M6PrivTeacher, path: Union[str, Path], *, step: Optional[int] = None, meta: Optional[Mapping[str, Any]] = None) -> Path:
    """Save training-only `M6PrivTeacher` checkpoint (unconditionally rejected by `load_deploy_checkpoint`)."""
    out_path = Path(path).expanduser()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "arch": PRIV_TEACHER_ARCH, "privileged_teacher": True,
        "params": sum(p.numel() for p in teacher.parameters()), "config": teacher.cfg.to_dict(),
        "state_dict": {k: v.detach().cpu() for k, v in teacher.state_dict().items()},
    }
    if step is not None:
        payload["step"] = int(step)
    if meta:
        payload["meta"] = dict(meta)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, out_path)
    return out_path


def load_priv_teacher_checkpoint(path: Union[str, Path], device: Union[str, torch.device] = "cpu") -> tuple[M6PrivTeacher, dict[str, Any]]:
    ckpt_path = Path(path).expanduser()
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"M.6 privileged teacher checkpoint not found: {ckpt_path}")
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if not isinstance(raw, Mapping) or not bool(raw.get("privileged_teacher", False)):
        raise ValueError(f"Checkpoint {ckpt_path} is not a valid M6PrivTeacher checkpoint")
    cfg = M6PrivConfig.from_dict(raw["config"])
    teacher = M6PrivTeacher(cfg)
    teacher.load_state_dict(raw["state_dict"], strict=True)
    teacher.to(torch.device(device)).eval()
    return teacher, {"arch": str(raw.get("arch", PRIV_TEACHER_ARCH)), "params": int(raw.get("params", sum(p.numel() for p in teacher.parameters()))), "step": raw.get("step"), "config": cfg.to_dict(), "meta": raw.get("meta"), "path": str(ckpt_path)}


class M6LatentAlignHead(nn.Module):
    """Training-only RMA student->teacher normalized physical latent alignment head (dropped in Phase 2)."""

    def __init__(self, d_ch: int, d_edge: int, d_z: int = 64, d_z_edge: int = 32) -> None:
        super().__init__()
        self.cv_proj, self.cv_norm = nn.Linear(d_ch, d_z, bias=False), RMSNorm(d_z)
        self.mv_proj, self.mv_norm = nn.Linear(d_ch, d_z, bias=False), RMSNorm(d_z)
        self.edge_proj, self.edge_norm = nn.Linear(d_edge, d_z_edge, bias=False), RMSNorm(d_z_edge)

    def forward(self, h_cv: torch.Tensor, h_mv_phys: torch.Tensor, e_cm_phys: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.cv_norm(self.cv_proj(h_cv)), self.mv_norm(self.mv_proj(h_mv_phys)), self.edge_norm(self.edge_proj(e_cm_phys))


def _masked_mean(val: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    den = mask.sum()
    return torch.where(den > 1e-8, (val * mask).sum() / den.clamp_min(1e-8), torch.zeros_like(den))


def compute_rma_latent_align_loss(
    head: M6LatentAlignHead, h_cv: torch.Tensor, h_mv_phys: torch.Tensor, e_cm_phys: torch.Tensor,
    z_cv_tgt: torch.Tensor, z_mv_tgt: torch.Tensor, z_edge_tgt: torch.Tensor,
    cv_mask: torch.Tensor, mv_mask: torch.Tensor, alive: torch.Tensor,
) -> torch.Tensor:
    """Non-collapsing SmoothL1 alignment from student hidden states to frozen teacher RMS-normalized latents."""
    p_cv, p_mv, p_edge = head(h_cv, h_mv_phys, e_cm_phys)
    dev = p_cv.device
    al = alive.to(device=dev, dtype=torch.float32)
    cm, mm = cv_mask.to(dev, torch.float32) * al[:, :, None], mv_mask.to(dev, torch.float32) * al[:, :, None]
    pm = cm[:, :, :, None] * mm[:, :, None, :]
    l_cv = _masked_mean(F.smooth_l1_loss(p_cv.float(), z_cv_tgt.to(dev, torch.float32), reduction="none").mean(dim=-1), cm)
    l_mv = _masked_mean(F.smooth_l1_loss(p_mv.float(), z_mv_tgt.to(dev, torch.float32), reduction="none").mean(dim=-1), mm)
    l_edge = _masked_mean(F.smooth_l1_loss(p_edge.float(), z_edge_tgt.to(dev, torch.float32), reduction="none").mean(dim=-1), pm)
    return l_cv + l_mv + 0.5 * l_edge


__all__ = [
    "M6LatentAlignHead", "M6PrivBackbone", "M6PrivConfig", "M6PrivState", "M6PrivTeacher", "M6PrivilegedCritic",
    "PRIV_TEACHER_ARCH", "P_CV_DIM", "P_EDGE_DIM", "P_MV_DIM", "cat_priv_states", "clone_expand_priv_state",
    "compute_gae_advantages", "compute_rma_latent_align_loss", "extract_m6_priv_step_features",
    "load_priv_teacher_checkpoint", "save_priv_teacher_checkpoint", "select_priv_state", "symexp_safe",
]
