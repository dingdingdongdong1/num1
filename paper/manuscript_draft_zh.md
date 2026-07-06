# 当前修订稿快照

正式稿件文件：`paper/latex/main.tex`

已编译 PDF：`paper/latex/main.pdf`

当前实验依据：

- 主实验全量结果：`outputs/major_revision_v2`
- Teacher ablation：`outputs/teacher_ablation_v1`
- Shield sensitivity：`outputs/shield_sensitivity_v1`
- Topology transfer：`outputs/generalization_cells_full_v1`
- Load sensitivity：`outputs/load_sensitivity_full_v1`
- 修订统计与图片：`paper/revision_artifacts`

## 当前论文定位

当前标题：

**A Warm-Started Graph MARL Framework with Safety-Shield Diagnostics for Multi-Cell Spectrum Planning**

论文已经从“完整 O-RAN/6G 泛化方法”降调为“warm-start graph MARL + safety shield 诊断框架”。O-RAN 只作为 xApp 式部署背景，不声称已经实现真实 E2/KPM/RC 接口或实网时延验证。

## 主实验全量结果

主实验设置为 10 个随机种子、100 个训练 episode、20 个 BC warm-start episode、每个 seed 20 个评估 episode、每个 episode 80 个时隙、7 cells 和 4 channels。

| 方法 | 吞吐量 Mbps | 干扰违规率 | Shield 修正率 |
|---|---:|---:|---:|
| Interference local search | 66.252 | 0.075 | 0.000 |
| MAPPO-GAT-BC+Shield | 66.105 | 0.083 | 0.123 |
| Greedy SINR | 65.793 | 0.086 | 0.000 |
| MAPPO-GAT+Shield | 65.771 | 0.098 | 0.775 |
| PPO+Shield | 65.736 | 0.098 | 0.769 |
| DQN+Shield | 65.715 | 0.099 | 0.711 |
| Random+Shield | 65.418 | 0.092 | 0.465 |
| DSATUR coloring | 64.199 | 0.132 | 0.000 |
| MAPPO-GAT-BC | 60.740 | 0.240 | 0.000 |
| Static reuse | 60.394 | 0.237 | 0.000 |
| Random | 50.810 | 0.483 | 0.000 |
| Independent DQN | 33.243 | 0.863 | 0.000 |
| Independent PPO | 26.443 | 0.979 | 0.000 |
| MAPPO-GAT | 25.919 | 0.987 | 0.000 |

## 新增诊断实验结论

Teacher ablation 没有证明 local-search teacher 或 mixed teacher 明显优于 Greedy SINR teacher。local-search teacher 只把 shielded 结果从 66.105 Mbps / 0.083 violation 改为 66.110 Mbps / 0.083 violation，差异可以忽略。因此论文应把它写成负诊断：更强 teacher 不能自动关闭 violation gap。

Shield sensitivity 显示，最佳 violation 配置为 `max_passes=3`、`switching_weight=0.05`，得到 66.225 Mbps、0.0819 干扰违规率和约 0.123 shield 修正率。它比默认配置 0.0832 更好，但仍未达到 0.080 目标，也没有追上 local search 的 0.075。

Full topology transfer 采用 train-on-7 设置，在 5、7、9、11、13、15 cells 上评估同一个策略。MAPPO-GAT-BC+Shield 在 5、7、9、11 cells 上取得最低干扰违规率，但 9 cells 以后 shield 修正率明显升高，13/15 cells 上也不能支撑强拓扑泛化声明。

Full load sensitivity 在训练负载 `lambda=6` 后评估 `lambda={3,6,9,12}`。MAPPO-GAT-BC+Shield 在 `lambda=3` 和 `lambda=9` 下吞吐最高，shield 修正率保持在 0.113 到 0.136，并且 backlog 表现较好；但 `lambda=6` 和 `lambda=12` 下 local search 仍更稳。

## 当前结论

MAPPO-GAT-BC+Shield 在全量主实验中，相比 Greedy SINR、Random+Shield 和 MAPPO-GAT+Shield 取得更高吞吐量，同时相较其他 shielded RL 方法显著降低 shield 修正率。这支持“warm start 后的图策略降低安全后处理依赖”这一核心论点。

Interference local search 在干扰违规率上仍然更强。因此论文不应声称全面优于经典优化或启发式方法，而应保持“低 shield dependency 的图策略诊断框架”定位。
