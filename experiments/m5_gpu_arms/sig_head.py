"""Signal-gated action head for M.5 (research patch, no repo file changed).

Today the head can output any constant, so a small bias pushes a valve to its limit tick after tick. Here the network emits
coefficients and the move is their product with ODD public signals only: CV error, its first and second difference (measured
disturbances included), and the MV's own in-flight moves. No error and no motion -> exactly zero move, by construction;
with an error the coefficients are free, so nothing limits how hard it may act.
"""
import math
import torch
import torch.nn as nn
from aio.m4 import core_v5 as C5

IDX = (0, 3, 4)                      # err_eff, dy_innov, d2y_innov inside the 8-wide urgency vector
K = len(IDX)


class SigHead(nn.Module):
    def __init__(s, d, r=8, gain=3e-6):
        super().__init__()
        s.r = r
        s.q, s.k = nn.Linear(d, r * K, bias=False), nn.Linear(d, r * K, bias=False)
        s.g, s.b = nn.Linear(d, K), nn.Linear(d, C5.N_LAG_BINS)
        s.zn, s.cn = nn.LayerNorm(d), nn.LayerNorm(d)
        for m in (s.q, s.g, s.b):
            nn.init.normal_(m.weight, std=gain / math.sqrt(d))
        nn.init.zeros_(s.g.bias); nn.init.zeros_(s.b.bias)
        nn.init.normal_(s.k.weight, std=1 / math.sqrt(d))

    def forward(s, z, cvn, urg, pipe, prior, cm):
        """z (..,M,d)  cvn (..,C,d)  urg (..,C,8)  pipe (..,M,lags)  prior (..,C,M,3)  cm (..,C) -> raw move (..,M)"""
        z, c = s.zn(z.float()), s.cn(cvn.float())
        e = urg.float()[..., IDX] * cm.float()[..., None]
        q, k = s.q(z).unflatten(-1, (K, s.r)), s.k(c).unflatten(-1, (K, s.r))
        n = cm.float().sum(-1).clamp_min(1.0)[..., None].sqrt()
        a = torch.einsum("...mkr,...ckr,...ck->...m", q, k, e) / n
        sign = prior.float()[..., 1] * (prior.float()[..., 0] > 0.5).float()          # public direction, 0 when unknown
        a = a + torch.einsum("...mk,...cm,...ck->...m", s.g(z), sign, e)
        return a + (s.b(z) * torch.nan_to_num(pipe.float()).clamp(-4, 4)).sum(-1)


def apply(gain=3e-6):
    P = C5.M5Policy
    if getattr(P, "_sig", False):
        return
    P._sig = True
    init0, seg0, trunk0, heads0, fast0 = P.__init__, P._fast_readout_segmented, P._fast_readout_trunk_segmented, P._apply_action_heads, P._fast_readout
    step0, fwd0 = P.step_act, P.forward_sequence

    def init(self, cfg, *a, **k):
        init0(self, cfg, *a, **k)
        self.sig_head = SigHead(self.d_ch, gain=gain)

    def move(self, z, cvn, k, mm):
        with torch.autocast(z.device.type, enabled=False):
            return torch.tanh(self.sig_head(z, cvn, k["urg_vec"], k["u_pipe"], k["prior"], k["cv_mask"])) * mm.float()

    def seg(self, **k):                                          # path without intent memory
        _, ls, cvn, z = seg0(self, **k)
        return move(self, z, cvn, k, k["mv_mask"]), ls, cvn, z

    def fast(self, **k):
        _, ls, cvn, z = fast0(self, **k)
        return move(self, z, cvn, k, k["mv_mask"]), ls, cvn, z

    def trunk(self, **k):                                        # path with intent memory: the head runs later, on z after it
        r = trunk0(self, **k)
        f = lambda v: v.flatten(1, 2)                            # (B, S, L, ..) -> (B, S * L, ..)
        self.__dict__.setdefault("_sig_ctx", []).append(dict(cvn=f(r[3]), **{n: f(k[n]) for n in ("urg_vec", "u_pipe", "prior", "cv_mask")}))
        return r

    def heads(self, z, a_cur, alarm, mm):
        mu, ls = heads0(self, z, a_cur, alarm, mm)
        ctx = self.__dict__.get("_sig_ctx") or []
        if not ctx:
            return mu, ls
        k = {n: (ctx[0][n] if len(ctx) == 1 else torch.cat([c[n] for c in ctx], 1)) for n in ctx[0]}
        if z.dim() == 3:                                         # one tick: (B, M, d)
            k = {n: v[:, 0] for n, v in k.items()}
        self.__dict__["_sig_ctx"] = []
        return move(self, z, k["cvn"], k, mm), ls

    def clean(f):
        def g(self, *a, **k):
            self.__dict__["_sig_ctx"] = []
            r = f(self, *a, **k)
            self.__dict__["_sig_ctx"] = []
            return r
        return g

    P.__init__, P._fast_readout_segmented, P._fast_readout, P._fast_readout_trunk_segmented, P._apply_action_heads = init, seg, fast, trunk, heads
    P.step_act, P.forward_sequence = clean(step0), clean(fwd0)
