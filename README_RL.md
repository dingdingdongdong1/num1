# 强化学习训练入口

本阶段在 MVP 频谱共享环境上加入三个学习算法：

- `independent_dqn`：独立 DQN，共享 Q 网络参数，每个小区独立选择频段。
- `independent_ppo`：独立 PPO，共享 actor-critic 参数，每个小区作为一个独立样本。
- `mappo_gat`：MAPPO + GAT，GAT 读取干扰图，actor 按小区输出动作，critic 使用全局图嵌入估计协同价值。
- `*_shielded`：训练后评估时启用 safety shield，对明显违反干扰约束的动作进行轻量修正。

## 环境依赖

当前 Python 3.10 环境已确认：

- pandas 2.3.3
- numpy 2.2.6
- matplotlib 3.10.9
- torch 2.12.0+cu126

依赖记录见：

```text
requirements.txt
```

## 运行示例

快速验证 DQN：

```powershell
python -m src.experiments.train_rl --algorithm independent_dqn --episodes 5 --episode-length 30 --device cpu
```

快速验证 PPO：

```powershell
python -m src.experiments.train_rl --algorithm independent_ppo --episodes 5 --episode-length 30 --device cpu
```

快速验证 MAPPO + GAT：

```powershell
python -m src.experiments.train_rl --algorithm mappo_gat --episodes 5 --episode-length 30 --device cpu
```

统一对比基线和 RL 算法：

```powershell
python -m src.experiments.compare_algorithms --seeds 42 43 44 --train-episodes 20 --eval-episodes 5 --episode-length 60 --device cpu
```

对比 MAPPO+GAT 与安全修正版：

```powershell
python -m src.experiments.compare_algorithms --methods random static_reuse greedy_sinr mappo_gat mappo_gat_shielded --seeds 42 43 --train-episodes 20 --eval-episodes 3 --episode-length 60 --device cpu --output-dir outputs/comparison_shield_smoke
```

默认输出目录：

```text
outputs/rl/<algorithm>/
```

每次运行会生成：

- `config.json`
- `training_metrics.csv`
- `<algorithm>_training.png`

统一对比输出目录：

```text
outputs/comparison/
```

主要文件：

- `config.json`：实验配置。
- `evaluation_metrics.csv`：每个方法、随机种子和评估 episode 的指标。
- `training_metrics.csv`：RL 方法训练过程指标。
- `summary.csv`：各方法的均值和标准差。
- `unified_comparison.png`：吞吐量、公平性、干扰违约率和 QoS 违约率对比图。

## 当前实现边界

- 动作空间仍是离散频段选择。
- 发射功率固定。
- reward 已缩放用于训练，但 CSV 中保留原始环境 reward。
- MAPPO + GAT 目前是最小可运行骨架；`mappo_gat_shielded` 已加入部署阶段 safety shield，但后续仍需要更严格的 centralized training、约束损失和多随机种子评估。
- `compare_algorithms` 的短训练结果不能作为论文结论；它用于验证批量实验链路。论文结果需要增加训练回合、随机种子和消融实验。

## Warm Start 配置

`mappo_gat_bc` 表示先用 `greedy_sinr` 生成样本进行行为克隆预训练，再执行 MAPPO fine-tuning。推荐先使用较强 BC 正则，避免 PPO 更新破坏已学到的可行频谱分配结构：

```powershell
python -m src.experiments.compare_algorithms --methods greedy_sinr random_shielded mappo_gat_bc mappo_gat_bc_shielded --seeds 42 43 --bc-pretrain-episodes 10 --bc-regularization-coef 1.0 --train-episodes 20 --eval-episodes 3 --episode-length 60 --device cpu --output-dir outputs/ablation_bc_reg1_probe
```

关键诊断指标是 `avg_shield_correction_rate`。该值越低，说明学习策略本身越接近安全可行动作，越少依赖 safety shield 后处理。
