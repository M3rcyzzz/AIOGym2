"""Example 02: End-to-end differentiable PyTorch policy training through hflash physics."""
from __future__ import annotations

import torch

import hflash


def main() -> None:
    torch.manual_seed(0)
    # Build a small differentiable process environment
    env = hflash.DiffEnv.from_prior(8, seed=101, dims="12x5", family="standard_v2", permute_slots=False)

    # Simple linear feedback policy W mapping normalized CV error -> MV move
    W = torch.zeros(env.ncv, env.nmv, dtype=torch.float32, requires_grad=True)
    opt = torch.optim.Adam([W], lr=0.15)
    gcfg = hflash.GradConfig(mv_ste="anti_windup", stop_ste=True)

    losses = []
    for epoch in range(6):
        opt.zero_grad()
        res = env.rollout_window(
            lambda obs: torch.tanh(-obs["cv_value"] @ W) * obs["mv_mask"],
            window=16,
            grad_cfg=gcfg,
            calm=True,
        )
        loss = res.mean_loss
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))
        print(f"epoch {epoch}: mean_loss={losses[-1]:.4f}, grad_norm={float(W.grad.norm()):.4f}")

    print(f"Loss trajectory: {losses[0]:.4f} -> {losses[-1]:.4f}")


if __name__ == "__main__":
    main()
