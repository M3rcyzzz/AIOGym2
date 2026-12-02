"""Example 02: High-throughput torch.no_grad() PyTorch rollout + asymmetric RL critic snapshot."""
from __future__ import annotations

import torch

import hflash


def main() -> None:
    torch.manual_seed(0)
    # Build a batched GPU/CPU process batch from the 9-family generated training scene mixture
    batch = hflash.build(8, seed=101, dims="12x5", mixture="nodiff_curriculum", permute_slots=False)

    # Lightweight actor & privileged critic (only neural networks use autograd; simulator is pure no_grad)
    actor = torch.nn.Linear(batch.ncv, batch.nmv)
    critic = torch.nn.Linear(batch.ncv * 2, 1)
    opt = torch.optim.Adam(list(actor.parameters()) + list(critic.parameters()), lr=1e-2)

    # 1. Collect a fast black-box rollout strictly under torch.no_grad()
    st = hflash.reset(batch, calm=True)
    obs_buf, act_buf, priv_buf, rew_buf = [], [], [], []
    with torch.no_grad():
        for k in range(16):
            obs = hflash.observe(batch, st, k, units="normalized")
            ps = hflash.physics_state(batch, st, k)
            raw = torch.tanh(actor(obs["cv_value"])) * obs["mv_mask"]
            st, out = hflash.step(batch, st, raw, k, calm=True)
            assert not out.loss.requires_grad and not st.u.requires_grad
            obs_buf.append(obs["cv_value"])
            act_buf.append(raw)
            priv_buf.append(torch.cat([ps.y_true, ps.active_refs], dim=-1))
            rew_buf.append(-out.loss)

    obs_t = torch.stack(obs_buf, dim=0)    # (T, B, ncv)
    priv_t = torch.stack(priv_buf, dim=0)  # (T, B, 2*ncv)
    ret_t = torch.stack(rew_buf, dim=0)    # (T, B)

    # 2. Parallel chunk update on collected trajectories (asymmetric critic sees privileged ground truth)
    opt.zero_grad()
    v_pred = critic(priv_t).squeeze(-1)
    critic_loss = torch.nn.functional.mse_loss(v_pred, ret_t)
    adv = (ret_t - v_pred.detach()).unsqueeze(-1)
    mu = torch.tanh(actor(obs_t))
    policy_loss = -(mu * adv).mean()
    (critic_loss + 0.1 * policy_loss).backward()
    opt.step()

    print(
        f"Collected {obs_t.shape[0]}x{obs_t.shape[1]} no_grad steps | "
        f"mean_step_loss={float((-ret_t).mean()):.4f} | critic_loss={float(critic_loss):.4f}"
    )


if __name__ == "__main__":
    main()
