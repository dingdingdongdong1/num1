# 实验记录

## 2026-07-03：统一对比链路与 safety shield 初步验证

### 目的

在现有 MVP 环境、Independent DQN/PPO、MAPPO+GAT 基础上，建立可复用的批量评估链路，并定位 MAPPO+GAT 短训性能弱的原因。

### 已完成

- 新增统一对比脚本：`src/experiments/compare_algorithms.py`。
- 为 DQN/PPO/MAPPO+GAT 增加训练后确定性评估接口。
- 在环境观测中加入归一化基站位置特征。
- 新增 safety shield：`src/algorithms/safety_shield.py`。
- 新增 `*_shielded` 方法名，用于评估部署阶段动作修正效果。

### 关键观察

1. 30 个训练 episode 的 probe 结果显示，普通 `mappo_gat` 在确定性评估中会把所有小区选择到同一频段，导致干扰违约率接近 1。
2. 加入基站位置特征后，Independent DQN 有小幅改善，但 PPO/MAPPO+GAT 的确定性评估坍缩问题仍存在。
3. `mappo_gat_shielded` 在短训下能显著降低干扰违约率，并接近贪心启发式基线。

### 验证命令

```powershell
python -m src.experiments.compare_algorithms --methods random static_reuse greedy_sinr mappo_gat mappo_gat_shielded --seeds 42 43 --train-episodes 20 --eval-episodes 3 --episode-length 60 --device cpu --output-dir outputs/comparison_shield_smoke
```

### 结果摘要

| 方法 | 类别 | 平均吞吐量 Mbps | Jain 公平性 | 干扰违约率 | QoS 违约率 |
|---|---|---:|---:|---:|---:|
| greedy_sinr | baseline | 65.542 | 0.984 | 0.068 | 0.005 |
| mappo_gat_shielded | rl_shielded | 65.365 | 0.978 | 0.083 | 0.005 |
| static_reuse | baseline | 58.839 | 0.944 | 0.247 | 0.015 |
| random | baseline | 50.669 | 0.973 | 0.475 | 0.035 |
| mappo_gat | rl | 24.222 | 0.875 | 0.991 | 0.169 |

### 当前结论

Safety shield 是必要且有效的安全约束雏形，可以作为论文方法中的“动作可行性修正层”或“安全投影层”。普通 MAPPO+GAT 仍需要改进训练稳定性，下一步应重点处理：

- 多 episode rollout，降低 PPO 更新方差。
- 更强的 centralized critic。
- 干扰约束成本或 Lagrangian 机制。
- 与无 shield、无 GAT、无位置特征的消融对比。

## 2026-07-03：Shield 贡献消融与风险定位

### 目的

确认 `mappo_gat_shielded` 的性能提升来自学习策略本身，还是主要来自 safety shield 的后处理修正。

### 验证命令

```powershell
python -m src.experiments.compare_algorithms --methods random random_shielded static_reuse static_reuse_shielded greedy_sinr greedy_sinr_shielded mappo_gat mappo_gat_shielded --seeds 42 43 --train-episodes 20 --eval-episodes 3 --episode-length 60 --device cpu --output-dir outputs/ablation_shield_probe_v2
```

### 关键结果

| 方法 | 平均吞吐量 Mbps | 干扰违约率 | Shield 修正率 |
|---|---:|---:|---:|
| greedy_sinr | 65.542 | 0.068 | 0.000 |
| mappo_gat_shielded | 65.365 | 0.083 | 0.779 |
| greedy_sinr_shielded | 65.274 | 0.069 | 0.042 |
| static_reuse_shielded | 64.021 | 0.097 | 0.371 |
| random_shielded | 64.008 | 0.094 | 0.479 |
| mappo_gat | 24.222 | 0.991 | 0.000 |

### 解释

当前 `mappo_gat_shielded` 的性能主要来自 shield，而不是 MAPPO+GAT 策略本身。尤其是它的动作修正率高于 `random_shielded`，说明 MAPPO+GAT 的原始动作质量仍不合格。这个结果不能作为最终论文主结果，但它指出了下一步算法改进方向：

- 加入贪心策略行为克隆 warm start。
- 记录 shield 修正率作为安全层依赖程度指标。
- 后续论文中必须报告无 shield 和 shielded 版本，避免把后处理效果误归因于学习策略。

## 2026-07-03：贪心 warm start 与 BC 正则

### 目的

降低 MAPPO+GAT 对 safety shield 的依赖，使原始策略本身具备基本可行性。

### 方法

新增 `mappo_gat_bc` 与 `mappo_gat_bc_shielded`：

1. 用 `greedy_sinr` 生成监督样本。
2. 先对 GAT actor 做行为克隆预训练。
3. MAPPO fine-tuning 阶段加入 BC 正则项，防止策略偏离已学到的可行分配结构。

### 关键命令

纯 BC，不进行 RL fine-tuning：

```powershell
python -m src.experiments.compare_algorithms --methods greedy_sinr random_shielded mappo_gat_bc mappo_gat_bc_shielded --seeds 42 43 --bc-pretrain-episodes 10 --train-episodes 0 --eval-episodes 3 --episode-length 60 --device cpu --output-dir outputs/ablation_bc_only_probe
```

BC + MAPPO fine-tuning，强 BC 正则：

```powershell
python -m src.experiments.compare_algorithms --methods greedy_sinr random_shielded mappo_gat_bc mappo_gat_bc_shielded --seeds 42 43 --bc-pretrain-episodes 10 --bc-regularization-coef 1.0 --train-episodes 20 --eval-episodes 3 --episode-length 60 --device cpu --output-dir outputs/ablation_bc_reg1_probe
```

### 结果摘要

| 设置 | 方法 | 平均吞吐量 Mbps | 干扰违约率 | Shield 修正率 |
|---|---|---:|---:|---:|
| 纯 BC | mappo_gat_bc | 60.518 | 0.224 | 0.000 |
| 纯 BC | mappo_gat_bc_shielded | 65.962 | 0.077 | 0.117 |
| BC + PPO, coef=0.2 | mappo_gat_bc | 49.465 | 0.477 | 0.000 |
| BC + PPO, coef=0.2 | mappo_gat_bc_shielded | 65.975 | 0.075 | 0.175 |
| BC + PPO, coef=1.0 | mappo_gat_bc | 58.334 | 0.273 | 0.000 |
| BC + PPO, coef=1.0 | mappo_gat_bc_shielded | 65.962 | 0.077 | 0.117 |

### 当前结论

贪心 warm start 是有效的：无 shield 的 `mappo_gat_bc` 已显著优于普通 `mappo_gat`。但是 MAPPO fine-tuning 容易破坏 BC 策略，必须使用较强 BC 正则或后续设计更稳定的约束策略更新。当前建议把 `bc_pretrain_episodes=10`、`bc_regularization_coef=1.0` 作为下一轮正式实验的候选配置。

## 2026-07-04：Pilot batch v1 批量实验与论文素材导出

### 目的

在共享训练优化后的统一对比脚本上，运行一组更接近论文前置实验的多随机种子批量评估，并导出表格与图像素材。

### 脚本更新

- `src/experiments/compare_algorithms.py` 已优化为按基础 RL 模型共享训练。例如 `mappo_gat_bc` 与 `mappo_gat_bc_shielded` 只训练同一个模型，然后分别评估有无 safety shield。
- 新增结果导出脚本：`src/experiments/export_paper_results.py`。

### 批量实验命令

```powershell
python -m src.experiments.compare_algorithms --methods random random_shielded static_reuse greedy_sinr independent_dqn independent_dqn_shielded mappo_gat mappo_gat_shielded mappo_gat_bc mappo_gat_bc_shielded --seeds 42 43 44 45 46 --bc-pretrain-episodes 10 --bc-regularization-coef 1.0 --train-episodes 40 --eval-episodes 5 --episode-length 80 --device cpu --output-dir outputs/pilot_batch_v1
```

### 论文素材导出命令

```powershell
python -m src.experiments.export_paper_results --input-dir outputs/pilot_batch_v1
```

输出目录：

```text
outputs/pilot_batch_v1/paper_artifacts/
```

主要文件：

- `paper_table.md`
- `paper_table.tex`
- `paper_fig_main_performance.png`
- `paper_fig_shield_dependency.png`
- `paper_fig_training_curves.png`
- `result_brief.md`

### Pilot batch v1 结果摘要

| 方法 | 平均吞吐量 Mbps | Jain 公平性 | 干扰违约率 | QoS 违约率 | Shield 修正率 |
|---|---:|---:|---:|---:|---:|
| interference_local_search | 66.252 | 0.978 | 0.075 | 0.005 | 0.000 |
| mappo_gat_bc_shielded | 66.105 | 0.976 | 0.083 | 0.004 | 0.123 |
| greedy_sinr | 65.793 | 0.977 | 0.086 | 0.006 | 0.000 |
| mappo_gat_shielded | 65.771 | 0.977 | 0.098 | 0.005 | 0.775 |
| independent_ppo_shielded | 65.736 | 0.977 | 0.098 | 0.006 | 0.769 |
| independent_dqn_shielded | 65.715 | 0.977 | 0.099 | 0.006 | 0.711 |
| random_shielded | 65.418 | 0.980 | 0.092 | 0.005 | 0.465 |
| dsatur_coloring | 64.199 | 0.980 | 0.132 | 0.007 | 0.000 |
| mappo_gat_bc | 60.740 | 0.951 | 0.240 | 0.013 | 0.000 |
| static_reuse | 60.394 | 0.953 | 0.237 | 0.014 | 0.000 |
| random | 50.810 | 0.969 | 0.483 | 0.048 | 0.000 |
| independent_dqn | 33.243 | 0.922 | 0.863 | 0.125 | 0.000 |
| independent_ppo | 26.443 | 0.896 | 0.979 | 0.169 | 0.000 |
| mappo_gat | 25.919 | 0.896 | 0.987 | 0.173 | 0.000 |

### 当前解释

1. `mappo_gat_bc_shielded` 在 10-seed 全量主实验中超过 `greedy_sinr` 和 `random_shielded` 的吞吐量，但未超过 `interference_local_search`。
2. `mappo_gat_bc_shielded` 的 shield 修正率为 0.123，显著低于 `random_shielded` 的 0.465、`independent_dqn_shielded` 的 0.711、`independent_ppo_shielded` 的 0.769 和 `mappo_gat_shielded` 的 0.775。
3. `interference_local_search` 的干扰违规率最低，说明论文仍应保持“低 shield dependency 的图策略诊断框架”定位，而不是宣称全面优于经典启发式。
4. 后续应继续扩展不同小区规模、频段数量、负载强度和约束强化学习 baseline。

## 2026-07-04：跨小区规模泛化实验 v1

### 目的

验证训练于 7 小区场景的 MAPPO-GAT-BC 策略能否在不同图规模下泛化，检验 GAT 编码器是否具备跨节点数量的结构迁移能力。

### 脚本

新增脚本：

```text
src/experiments/generalization_experiment.py
```

该脚本在 `train_num_cells=7` 场景训练 `mappo_gat_bc`，然后在不同 `eval_num_cells` 下评估：

- `random_shielded`
- `static_reuse`
- `greedy_sinr`
- `mappo_gat_bc`
- `mappo_gat_bc_shielded`

### 命令

```powershell
python -m src.experiments.generalization_experiment --seeds 42 43 44 --eval-num-cells 5 7 9 11 --train-episodes 30 --eval-episodes 3 --episode-length 60 --bc-pretrain-episodes 10 --bc-regularization-coef 1.0 --device cpu --output-dir outputs/generalization_cells_v1
```

### 输出

```text
outputs/generalization_cells_v1/
```

主要文件：

- `summary.csv`
- `evaluation_metrics.csv`
- `generalization_sum_rate.png`
- `generalization_interference.png`
- `generalization_shield_correction.png`

### 结果摘要

| 评估小区数 | 方法 | 平均吞吐量 Mbps | 干扰违约率 | Shield 修正率 |
|---:|---|---:|---:|---:|
| 5 | random_shielded | 53.757 | 0.006 | 0.438 |
| 5 | greedy_sinr | 53.756 | 0.009 | 0.000 |
| 5 | mappo_gat_bc_shielded | 51.135 | 0.011 | 0.140 |
| 7 | greedy_sinr | 69.240 | 0.100 | 0.000 |
| 7 | mappo_gat_bc_shielded | 64.974 | 0.084 | 0.157 |
| 9 | mappo_gat_bc_shielded | 79.534 | 0.156 | 0.148 |
| 9 | greedy_sinr | 79.249 | 0.204 | 0.000 |
| 11 | mappo_gat_bc_shielded | 79.524 | 0.408 | 0.220 |
| 11 | greedy_sinr | 78.515 | 0.461 | 0.000 |

### 解释

1. `mappo_gat_bc_shielded` 在 5/7/9/11 小区测试中均保持可运行，说明 GAT actor 可以跨节点数量泛化。
2. 在 9 和 11 小区场景，`mappo_gat_bc_shielded` 的平均吞吐量略高于 `greedy_sinr`，且干扰违约率更低。
3. 在 5 小区场景，`mappo_gat_bc_shielded` 弱于 `greedy_sinr` 和 `random_shielded`，可能因为小规模低干扰场景下 shield/greedy 已足够接近上限，学习策略优势不明显。
4. 11 小区场景的干扰违约率仍偏高，说明高密度极端场景需要更严格的约束机制或联合功率控制。

## 2026-07-04：业务负载敏感性实验 v1

### 目的

验证训练于默认业务到达率的 MAPPO-GAT-BC 策略在不同业务负载强度下的鲁棒性。由于当前 actor 的输入/输出维度依赖频段数，跨频段数量泛化暂不直接评估；负载强度变化不改变模型维度，适合作为第二类泛化实验。

### 脚本

新增脚本：

```text
src/experiments/load_sensitivity_experiment.py
```

### 命令

```powershell
python -m src.experiments.load_sensitivity_experiment --seeds 42 43 44 --eval-arrival-lambdas 3 6 9 12 --train-episodes 30 --eval-episodes 3 --episode-length 60 --bc-pretrain-episodes 10 --bc-regularization-coef 1.0 --device cpu --output-dir outputs/load_sensitivity_v1
```

### 输出

```text
outputs/load_sensitivity_v1/
```

主要文件：

- `summary.csv`
- `evaluation_metrics.csv`
- `load_sensitivity_sum_rate.png`
- `load_sensitivity_qos.png`
- `load_sensitivity_shield_correction.png`

### 结果摘要

| 到达率 | 方法 | 平均吞吐量 Mbps | QoS 违约率 | Shield 修正率 |
|---:|---|---:|---:|---:|
| 3 | mappo_gat_bc_shielded | 70.657 | 0.002 | 0.085 |
| 3 | greedy_sinr | 66.352 | 0.004 | 0.000 |
| 3 | random_shielded | 66.616 | 0.005 | 0.485 |
| 6 | mappo_gat_bc_shielded | 67.058 | 0.004 | 0.125 |
| 6 | greedy_sinr | 66.870 | 0.004 | 0.000 |
| 9 | greedy_sinr | 67.722 | 0.004 | 0.000 |
| 9 | mappo_gat_bc_shielded | 67.140 | 0.005 | 0.097 |
| 12 | mappo_gat_bc_shielded | 67.430 | 0.004 | 0.153 |
| 12 | greedy_sinr | 67.350 | 0.003 | 0.000 |

### 解释

1. `mappo_gat_bc_shielded` 在低负载 3、中负载 6 和高负载 12 下取得最高平均吞吐量；在负载 9 下略低于 `greedy_sinr`。
2. `mappo_gat_bc_shielded` 的 shield 修正率在 0.085 到 0.153 之间，显著低于 `random_shielded` 的约 0.475 到 0.485，说明其动作本身更接近安全可行结构。
3. QoS 违约率整体较低，说明当前环境中 QoS 阈值对负载变化不够敏感；后续可以提高 `min_qos_rate_bps` 或引入更严格队列时延指标，使负载敏感性更明显。
