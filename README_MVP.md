# 最小可行版本：多小区协同频谱仿真

这个 MVP 版本用于先跑通“环境 - 基线策略 - 指标统计 - 结果输出”的实验闭环。当前版本暂不包含深度强化学习和 GNN，后续会在这个环境接口上继续扩展 MAPPO、GAT 和约束模块。

## 当前实现内容

- 多小区下行频谱共享环境。
- 每个小区作为一个智能体。
- 每个时隙每个小区选择一个共享频段。
- 同频小区产生相互干扰。
- 每个小区服务队列最长的用户。
- 支持随机业务到达、路径损耗、阴影衰落和小尺度衰落。
- 输出吞吐量、公平性、干扰违约率、QoS 违约率、切换率和奖励。

## 已有基线

- `random`：随机选择频段。
- `static_reuse`：固定频段复用。
- `greedy_sinr`：逐小区贪心选择使系统估计吞吐量更高的频段。

## 运行命令

```powershell
python -m src.experiments.evaluate_mvp --episodes 20 --seed 42
```

可调整规模：

```powershell
python -m src.experiments.evaluate_mvp --episodes 30 --num-cells 9 --users-per-cell 6 --num-channels 4 --episode-length 150
```

## 输出文件

默认输出目录：

```text
outputs/mvp/
```

主要文件：

- `config.json`：本次仿真参数。
- `episode_metrics.csv`：每个策略、每个 episode 的指标。
- `summary.csv`：各策略的均值和标准差。
- `mvp_baseline_comparison.png`：吞吐量、公平性、干扰违约率对比图。

## 当前模型假设

- 每个小区一个基站。
- 每个小区多个用户。
- 每个时隙每个小区只选择一个频段。
- 每个小区采用最大队列用户调度。
- 发射功率固定。
- 信道由路径损耗、阴影衰落和瑞利小尺度衰落组成。
- 干扰只来自同频小区。

## 下一步扩展

1. 加入 Independent PPO 或 DQN。
2. 加入 MAPPO 作为主 MARL 基线。
3. 把 `interference_graph` 接入 GAT 编码器。
4. 扩展动作空间：频段选择 + 功率等级。
5. 加入 safety shield 或 Lagrangian 约束机制。
