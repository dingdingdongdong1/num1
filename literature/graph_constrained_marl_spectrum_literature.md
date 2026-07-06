# 图约束 MARL 协同频谱筹划文献初筛

检索日期：2026-07-03  
拟定方向：Graph-Constrained Multi-Agent Reinforcement Learning for Collaborative Spectrum Planning

## 1. 检索范围

### 主要检索式

- `"multi-agent reinforcement learning" AND "dynamic spectrum access"`
- `"multi-agent reinforcement learning" AND "spectrum sharing"`
- `"graph neural network" AND "radio resource management"`
- `"graph neural network" AND "dynamic spectrum access"`
- `"O-RAN" AND "spectrum sharing" AND "reinforcement learning"`
- `"constrained reinforcement learning" AND "spectrum sharing"`
- `"fair dynamic spectrum access" AND "multi-agent reinforcement learning"`

### 初步纳入标准

- 与动态频谱接入、频谱共享、无线资源分配或 O-RAN/RIC 直接相关。
- 方法上涉及 MARL、DRL、GNN、图学习、约束优化、联邦/安全学习之一。
- 优先 2018 年之后的期刊、会议和高质量预印本；保留少量基础方法论文作为算法支撑。

### 初步排除标准

- 仅做静态频谱分配，缺少动态决策机制。
- 仅做通信协议描述，缺少可复现实验或算法细节。
- 只讨论认知无线电概念，未连接到现代 5G/6G/O-RAN/异构网络场景。

## 2. 必读主线文献

| 序号 | 文献 | 类型 | 与本课题的关系 | 可借鉴点 | 潜在不足/可突破点 |
|---|---|---|---|---|---|
| 1 | Naparstek, O., & Cohen, K. (2019). Deep multi-user reinforcement learning for distributed dynamic spectrum access. IEEE TWC. https://arxiv.org/abs/1704.02613 | DSA + DRL | 分布式 DSA 的经典 DRL 工作 | 多用户频谱接入建模、分布式学习基线 | 图结构、协同约束、公平性和 O-RAN 场景不足 |
| 2 | Wang, J., Gomes, N., & Krishnamachari, B. (2018). Deep reinforcement learning for dynamic multichannel access in wireless networks. https://arxiv.org/abs/1804.08610 | DSA + DRL | 多信道接入基础工作 | 信道选择状态-动作设计 | 多智能体协同和干扰图建模较弱 |
| 3 | Zhong, C., Gursoy, M. C., & Velipasalar, S. (2019). Deep actor-critic reinforcement learning for dynamic multichannel access. IEEE TCCN. https://arxiv.org/abs/1807.07382 | DSA + Actor-Critic | 连续/策略梯度式 DSA 基线 | Actor-Critic 框架可作为对比 | 对多小区协同筹划支撑有限 |
| 4 | Liang, L., Ye, H., Li, G. Y. (2019). Spectrum sharing in vehicular networks based on multi-agent reinforcement learning. IEEE JSAC. https://ieeexplore.ieee.org/document/8664568 | MARL + 频谱共享 | MARL 频谱共享代表性论文 | V2X 频谱复用、时延可靠性约束 | 场景偏车联网，图约束表达不充分 |
| 5 | Nasir, Y. S., & Guo, D. (2019). Multi-agent deep reinforcement learning for dynamic power allocation in wireless networks. IEEE JSAC. https://ieeexplore.ieee.org/document/8716516 | MARL + 功率控制 | 多智能体功率控制经典基线 | 功率分配、分布式执行 | 未系统处理频段选择和筹划层协同 |
| 6 | Guo, D. et al. (2022). Multi-agent reinforcement learning-based distributed channel access for next generation wireless networks. IEEE JSAC. https://ieeexplore.ieee.org/document/9732993 | MARL + 分布式信道接入 | 贴近下一代网络 DSA | 分布式信道接入机制 | 可扩展图建模和安全约束仍可加强 |
| 7 | Zhang, H., & Guo, D. (2024). Multi-agent reinforcement learning for multi-cell spectrum and power allocation. https://arxiv.org/abs/2312.05746 | MARL + 多小区 | 与本题最接近的近期工作之一 | 多小区频谱/功率联合分配 | 可进一步做图约束、O-RAN 接口映射和泛化验证 |
| 8 | Soltani, M. et al. (2025). Fair decentralized dynamic spectrum access through multi-agent reinforcement learning. https://arxiv.org/abs/2503.24296 | MARL + 公平性 | 最新公平 DSA 代表 | 公平性指标、完全去中心化设计 | 仍可引入图干扰约束、多目标 QoS 和筹划层动作 |
| 9 | AdapShare: Reinforcement learning-based dynamic spectrum sharing for O-RAN. https://arxiv.org/abs/2408.16842 | O-RAN + RL + DSS | 直接连接 O-RAN 和频谱共享 | O-RAN 兼容的 RL 共享机制 | 可作为强相关工作，需要明确差异化 |
| 10 | O-RAN Alliance. Spectrum sharing based on shared O-RUs. https://www.o-ran.org/research-reports/spectrum-sharing-based-on-shared-o-rus | O-RAN 场景 | 论文引言/系统模型的重要背景 | 共享 O-RU、优先级接入、快速资源预约 | 不是算法论文，需要算法化落地 |

## 3. GNN/图学习支撑文献

| 序号 | 文献 | 类型 | 与本课题的关系 | 可借鉴点 | 潜在不足/可突破点 |
|---|---|---|---|---|---|
| 11 | Shen, Y. et al. (2021). Graph neural networks for scalable radio resource management: Architecture design and theoretical analysis. IEEE JSAC. https://ieeexplore.ieee.org/document/9454355 | GNN + RRM | 图神经网络用于无线资源管理的核心文献 | 拓扑可扩展性、排列等变性、干扰图表达 | 通常不是 MARL 闭环决策 |
| 12 | Shen, Y. et al. (2023). Graph neural networks for wireless communications: From theory to practice. IEEE TWC. https://ieeexplore.ieee.org/document/10050840 | GNN + 无线通信 | GNN 在无线中的理论与实践 | 可作为 GNN 建模依据 | 更偏通用资源管理 |
| 13 | Eisen, M., & Ribeiro, A. (2020). Optimal wireless resource allocation with random edge graph neural networks. IEEE TSP. https://ieeexplore.ieee.org/document/9043730 | GNN + 优化 | 图学习替代传统优化 | 干扰图、随机边模型 | 多智能体在线决策不足 |
| 14 | Zhao, Z. et al. (2022). A graph neural network approach for scalable wireless power control. https://arxiv.org/abs/2110.02037 | GNN + 功率控制 | 可做功率动作子模块参考 | 可扩展功率控制 | 缺少频谱筹划动作 |
| 15 | GRLinQ: Joint spectrum allocation and power control in device-to-device networks using graph reinforcement learning. IEEE TCOMM / arXiv. https://arxiv.org/abs/2408.09394 | 图强化学习 + D2D | 非常接近“图 + RL + 频谱/功率” | 图 RL 联合频谱和功率控制 | 偏 D2D 链路，未覆盖 O-RAN 多主体筹划和公平安全约束 |
| 16 | Meta-learning empowered graph neural networks for radio resource management. IEEE TWC / arXiv. https://arxiv.org/abs/2406.08044 | GNN + 泛化 | 可支撑跨拓扑泛化实验 | 元学习与少样本适配 | 与 MARL 协同筹划结合不足 |
| 17 | Optimization-inspired graph neural network for cellular network optimization. IEEE TWC / arXiv. https://arxiv.org/abs/2406.03098 | GNN + 蜂窝优化 | 可作为可解释 GNN 设计参考 | 优化启发网络结构 | 不直接处理多智能体策略学习 |

## 4. O-RAN/6G 场景与标准背景

| 序号 | 文献/资料 | 类型 | 与本课题的关系 | 可借鉴点 | 潜在不足/可突破点 |
|---|---|---|---|---|---|
| 18 | 3GPP Release 19 RAN overview. https://www.3gpp.org/technologies/ran-rel-19 | 标准背景 | 引言中说明 AI/ML、ISAC、子带全双工等 6G 过渡趋势 | 说明问题前沿性 | 不是算法文献 |
| 19 | ChARM: NextG spectrum sharing through data-driven real-time O-RAN dynamic control. https://arxiv.org/abs/2407.10981 | O-RAN + 动态控制 | 说明 RIC 支持实时动态频谱控制 | O-RAN 动态控制架构 | 可进一步做图约束 MARL 算法 |
| 20 | ProSAS: Proactive spectrum access system for real-time dynamic spectrum sharing. https://arxiv.org/abs/2408.15496 | DSS + O-RAN/SAS | 说明动态共享可与数据库/控制系统结合 | 主用户保护、预测式共享 | 不一定深入 MARL |
| 21 | O-RAN AI-driven spatio-temporal spectrum marketplace. https://arxiv.org/abs/2502.13891 | O-RAN + 市场机制 | 可作为“筹划/市场/协调”背景 | 时空频谱市场、协同调度 | 适合对比你的算法式筹划 |
| 22 | O-RAN Alliance. Digital Twin Use Case Research Report. https://www.o-ran.org/research-reports | O-RAN + 数字孪生 | 后续扩展方向 | 可用于仿真环境/训练环境叙事 | 当前论文可先不展开 |

## 5. 安全、隐私、公平与约束相关文献

| 序号 | 文献 | 类型 | 与本课题的关系 | 可借鉴点 | 潜在不足/可突破点 |
|---|---|---|---|---|---|
| 23 | Vo, N. T. et al. (2024). Security and privacy for federated learning-based dynamic spectrum sharing in next generation wireless networks. https://arxiv.org/abs/2406.12330 | FL + DSS + 安全 | 后续安全拓展和问题动机 | 隐私、投毒、协作完整性 | 不是图约束 MARL 主线 |
| 24 | Adversarial spectrum attack detection with deep learning. https://arxiv.org/abs/2402.08986 | 安全 + 频谱感知 | 可作为鲁棒性讨论背景 | 对抗攻击检测 | 与资源筹划动作耦合不足 |
| 25 | Achiam, J. et al. (2017). Constrained policy optimization. ICML. https://arxiv.org/abs/1705.10528 | Safe RL 基础 | 约束 RL 理论支撑 | 约束优化、策略安全更新 | 单智能体为主，需要改造到 MARL |
| 26 | Chow, Y. et al. (2017). Risk-constrained reinforcement learning with percentile risk criteria. JMLR / arXiv. https://arxiv.org/abs/1512.01629 | Risk-sensitive RL | 可支撑违约概率/风险指标 | 风险约束建模 | 需要与频谱干扰约束结合 |

## 6. MARL/GNN 基础算法参考

| 序号 | 文献 | 作用 |
|---|---|---|
| 27 | Lowe, R. et al. (2017). Multi-agent actor-critic for mixed cooperative-competitive environments. NeurIPS. https://arxiv.org/abs/1706.02275 | MADDPG/CTDE 基础 |
| 28 | Rashid, T. et al. (2018). QMIX: Monotonic value function factorisation for deep multi-agent reinforcement learning. ICML. https://arxiv.org/abs/1803.11485 | 值分解 MARL 基线 |
| 29 | Iqbal, S., & Sha, F. (2019). Actor-attention-critic for multi-agent reinforcement learning. ICML. https://arxiv.org/abs/1810.02912 | 注意力式多智能体交互 |
| 30 | Yu, C. et al. (2022). The surprising effectiveness of PPO in cooperative multi-agent games. NeurIPS. https://arxiv.org/abs/2103.01955 | MAPPO 强基线 |
| 31 | Kipf, T. N., & Welling, M. (2017). Semi-supervised classification with graph convolutional networks. ICLR. https://arxiv.org/abs/1609.02907 | GCN 基础 |
| 32 | Velickovic, P. et al. (2018). Graph attention networks. ICLR. https://arxiv.org/abs/1710.10903 | GAT 基础，适合邻区干扰注意力 |

## 7. 可形成论文差异的空白

### 空白 A：已有 MARL 频谱共享多，但图结构表达不足

多数 MARL-DSA 工作将邻区干扰隐含在状态或奖励中，没有把干扰关系显式建模为动态图。你的论文可以构造基站-用户-频段异构图或小区干扰图，用 GNN/GAT 提取协同状态。

### 空白 B：已有 GNN 资源分配多，但闭环 MARL 决策不足

GNN-RRM 常用于监督学习或优化近似，较少直接处理多智能体部分可观测、长期回报和策略交互。你的方法可以采用 CTDE：训练时利用全局图，执行时每个智能体只用局部邻域。

### 空白 C：已有 O-RAN 频谱共享框架多，算法深度不足

O-RAN 相关工作强调 shared O-RU、RIC、SAS、时空频谱市场，但许多论文偏系统架构。你的文章可以把 near-RT RIC 作为控制平面背景，把算法落到 xApp/rApp 可部署的协同决策模块。

### 空白 D：公平、安全和干扰约束没有统一

已有公平 DSA 与安全 DSS 工作通常分开处理。可尝试统一建模为约束多目标 MARL：吞吐量最大化 + Jain 公平性 + 干扰温度约束 + 切换代价 + QoS 违约惩罚。

### 空白 E：跨拓扑泛化验证不足

很多论文只在固定小规模网络测试。Q1/Q2 论文可重点做泛化：小规模训练、大规模测试；随机拓扑训练、蜂窝/热点/边缘拓扑测试；负载分布迁移测试。

## 8. 建议相关工作结构

1. Dynamic spectrum access and spectrum sharing
2. MARL-based wireless resource allocation
3. Graph neural networks for radio resource management
4. O-RAN-enabled collaborative spectrum planning
5. Safe/fair constrained learning for wireless networks

## 9. 推荐优先精读顺序

1. Naparstek & Cohen 2019, IEEE TWC
2. Liang et al. 2019, IEEE JSAC
3. Nasir & Guo 2019, IEEE JSAC
4. Guo et al. 2022, IEEE JSAC
5. Shen et al. 2021, IEEE JSAC
6. GRLinQ 2024/2025
7. Zhang & Guo 2024, Multi-cell spectrum and power allocation
8. Fair decentralized DSA 2025
9. AdapShare 2024
10. O-RAN shared O-RU report

## 10. 初步题目表述

英文题目：

Graph-Constrained Multi-Agent Reinforcement Learning for Fair and Safe Collaborative Spectrum Planning in O-RAN-enabled 6G Networks

中文题目：

面向 O-RAN 赋能 6G 网络的公平安全图约束多智能体强化学习协同频谱筹划方法

## 11. 后续需要补强的检索

- IEEE Xplore 中检索 `spectrum sharing MARL GNN`，确认是否有正式期刊版替代 arXiv 版本。
- Web of Science/Scopus 中检索引用链，筛选 Q1/Q2 期刊相关文献。
- 检查 `GRLinQ`、`AdapShare`、`ChARM`、`ProSAS` 是否已有正式发表版本。
- 针对目标期刊进一步补充该期刊近三年同类文章。
