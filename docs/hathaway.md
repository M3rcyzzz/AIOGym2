# Hflash（`hflash`）独立仿真平台与环境边界

独立开源仿真包 **`hflash`**（目标独立仓库 **`M3rcyzzz/Hflash`**）已在本仓库中完成落地，与训练侧保持零反向依赖；文件路径保留 `docs/hathaway.md` 以兼容已有引用。

## 新文档与入口

- **平台手册与场景清单**：[docs/hflash.md](hflash.md)（两层环境 API、训练场景［18 族机理场景 + 9 类生成场景］与评测场景［20 族未见机理场景］、纯前向 `torch.no_grad()` 契约与 `scripts/export_hflash.py` 一键导出指南）。
- **AIOGym-Bench H5 评测标准**：[docs/aiogym-bench.md](aiogym-bench.md)（4 档零泄漏工业参照、4 个核心数字 + 1 个防虚高兜底、7 项 1 秒级防作弊门禁与 10 套官方评测赛道）。
- **下游 `AIOGym2` 适配层**：`aio/hflash_adapter.py` 提供 `obs_to_aio_packet`、基于 `hflash.physics_state` + `hflash.observe` 的 `physics_state_to_priv_features`，以及支持 `python -m hflash.bench eval --ctl aio.hflash_adapter:policy --arg <ckpt>` 的策略适配器。

## 遗留 `aio/sim` 单向依赖边界（兼容保护）

- **单向守卫**：`tests/test_env_boundary.py` 继续强制 `aio/sim/` 对训练侧零反向导入（`LEFT = set()`，静态与动态导入均受检查），并保持现行 `H4` 考题与参照表原样不动，保护在跑训练任务不受影响。
- **合规与打包**：全部 38 族机理场景文献清单与第三方许可署名见 [CITATIONS.bib](../CITATIONS.bib) 与 [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md)（32 族 MIT 许可 + 6 族物理隔离在 `hflash/plants/contrib_suite/` 的第三方署名评测场景）；独立打包配置见 [pyproject.hflash.toml](../pyproject.hflash.toml)。
