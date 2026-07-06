# 图约束 MARL 协同频谱筹划 SCI 论文项目框架

拟定方向：图约束多智能体强化学习协同频谱筹划  
目标类型：Q1/Q2 SCI 研究论文  
研究取向：算法创新 + 可复现实验仿真  
当前版本：v0.1  
日期：2026-07-03

## 1. 项目定位

### 1.1 拟定题目

英文题目：

A Warm-Started Graph MARL Framework with Safety-Shield Diagnostics for Multi-Cell Spectrum Planning

中文题目：

面向多小区频谱筹划的 warm-start graph MARL 与 safety-shield 诊断框架

### 1.2 核心研究问题

在多小区、多频段、多业务负载和动态干扰环境下，如何设计一种可扩展、可约束、可分布式执行的多智能体强化学习算法，实现频谱效率、公平性、干扰安全和 QoS 保障之间的协同优化？

### 1.3 初步创新主张

1. 显式构建动态干扰图，将小区、用户、频段或链路之间的干扰耦合关系输入 GNN/GAT 模块。
2. 采用集中训练、分布执行的 MARL 框架，实现多小区协同频谱选择、功率控制和带宽分配。
3. 引入约束强化学习机制，将干扰温度、QoS 违约率、频谱切换开销和公平性指标纳入统一优化。
4. 面向 O-RAN/RIC 场景设计部署映射，将算法抽象为 near-RT RIC 中的频谱筹划 xApp。
5. 报告跨拓扑扩展实验，在训练拓扑和测试拓扑不同的条件下识别方法边界。

## 2. 总体技术路线

### 2.1 总体框架

项目采用“场景建模 - 图建模 - MARL 决策 - 约束修正 - 仿真验证 - 论文写作”的路线。

1. 构建多小区频谱共享环境。
2. 将小区/用户/链路/频段关系转化为动态图。
3. 使用 GNN/GAT 提取邻区干扰和协同状态特征。
4. 使用 MAPPO、QMIX 或 MADDPG 作为 MARL 主体。
5. 通过 Lagrangian penalty、shielding 或 CMDP 机制处理约束。
6. 对比传统启发式、独立 RL、无图 MARL 和无约束 MARL。
7. 完成性能、拓扑扩展、负载敏感性和消融实验。

### 2.2 系统模型

建议先从可控复杂度的多小区蜂窝网络开始：

- 小区数：N 个 gNB / BS。
- 用户数：每小区 K 个 UE，或全局 M 个 UE。
- 频段数：C 个共享信道/资源块组。
- 时间结构：离散时隙 t = 1, 2, ..., T。
- 信道模型：路径损耗 + 阴影衰落 + 小尺度衰落。
- 业务模型：随机业务到达、队列长度、不同 QoS 等级。
- 干扰模型：同频复用产生邻区干扰。
- 控制目标：频段选择、功率等级、带宽比例或资源块分配。

### 2.3 图建模方式

优先采用动态图干扰图：

- 节点：小区、链路或用户。
- 边：由干扰强度、距离、信道增益或同频冲突关系决定。
- 节点特征：本地业务负载、SINR、队列长度、历史动作、QoS 需求。
- 边特征：干扰增益、距离、路径损耗、邻区频谱占用。
- 图更新：每个时隙根据用户位置、信道状态和频谱占用更新。

可选扩展：异构图。

- 小区节点：表示 gNB/RIC 控制单元。
- 用户节点：表示业务请求和 QoS 约束。
- 频段节点：表示可用频谱资源。
- 边类型：服务边、干扰边、频段占用边。

## 3. 算法框架

### 3.1 基准算法版本

第一版建议采用 MAPPO + GAT：

- MAPPO 适合 cooperative MARL，训练稳定性较好。
- GAT 可根据干扰强弱自动学习邻区权重。
- CTDE 框架便于训练时使用全局图，执行时使用局部邻域信息。

### 3.2 智能体定义

推荐将每个小区或基站定义为一个智能体：

- 智能体 i：第 i 个小区/gNB。
- 观测 o_i：本小区负载、用户 SINR、队列、历史频段、邻区摘要。
- 动作 a_i：频段选择、功率等级、带宽比例。
- 奖励 r_i：吞吐收益 - 干扰惩罚 - QoS 违约惩罚 - 切换代价。
- 全局奖励 R：系统总吞吐、公平性、约束违约率的加权组合。

### 3.3 状态、动作和奖励

状态建议：

- 当前频谱占用矩阵。
- 信道增益矩阵。
- 邻区干扰矩阵。
- 用户队列长度。
- 业务优先级/QoS 类别。
- 历史动作和切换记录。

动作建议从简单到复杂逐步递进：

1. 阶段一：只做离散频段选择。
2. 阶段二：频段选择 + 离散功率等级。
3. 阶段三：频段选择 + 功率 + 带宽比例。

奖励函数初版：

R_t = alpha * SumRate_t + beta * Fairness_t - gamma * InterferenceViolation_t - eta * QoSViolation_t - zeta * SwitchingCost_t

其中：

- SumRate：系统总吞吐量。
- Fairness：Jain 公平指数。
- InterferenceViolation：超过干扰阈值的惩罚。
- QoSViolation：时延或速率不满足的惩罚。
- SwitchingCost：频段频繁切换带来的稳定性惩罚。

### 3.4 约束处理机制

建议至少实现两层：

1. 软约束：在奖励函数中加入惩罚项。
2. 硬约束：动作执行前加入 safety shield，过滤明显违反干扰阈值的动作。

进阶版本：

- Lagrangian MARL：自动调整约束惩罚系数。
- CMDP-MARL：将干扰、QoS 违约率建模为约束成本。
- Risk-sensitive MARL：控制高分位干扰风险或违约概率。

## 4. 仿真平台设计

### 4.1 推荐技术栈

- Python 3.10+。
- PyTorch。
- PyTorch Geometric 或 DGL。
- Gymnasium / PettingZoo 风格环境接口。
- NumPy、SciPy、Pandas。
- Matplotlib、Seaborn。
- 可选：Ray RLlib 或 CleanMARL 作为训练框架参考。

### 4.2 代码模块规划

建议项目代码结构：

```text
src/
  envs/
    spectrum_env.py
    channel_model.py
    traffic_model.py
    graph_builder.py
  algorithms/
    mappo_gnn.py
    qmix_gnn.py
    independent_ppo.py
    safety_shield.py
  models/
    gat_encoder.py
    actor.py
    critic.py
  baselines/
    static_allocation.py
    greedy_sinr.py
    random_policy.py
  experiments/
    train.py
    evaluate.py
    ablation.py
    generalization.py
  utils/
    metrics.py
    config.py
    plotting.py
```

### 4.3 仿真阶段

阶段一：最小可行环境。

- 固定小区数。
- 固定用户数。
- 离散信道。
- 只考虑频段选择。
- 跑通随机策略、贪心策略、独立 PPO。

阶段二：加入图建模。

- 构建干扰图。
- 增加 GAT 编码器。
- 对比无图 MARL 和图约束 MARL。

阶段三：加入安全/公平约束。

- 加入 Jain 公平指数。
- 加入干扰阈值。
- 加入 QoS 违约率。
- 比较软约束和 safety shield。

阶段四：泛化和鲁棒性。

- 小规模训练，大规模测试。
- 随机拓扑训练，不同拓扑测试。
- 业务负载分布变化。
- 信道模型变化。

## 5. 实验设计

### 5.1 对比算法

基础对比：

- Random。
- Static reuse。
- Greedy SINR。
- Greedy throughput。

强化学习对比：

- Independent DQN/PPO。
- MADDPG。
- QMIX。
- MAPPO。

消融对比：

- Proposed without GNN。
- Proposed without safety shield。
- Proposed without fairness reward。
- Proposed with fixed graph。
- Proposed with dynamic graph。

### 5.2 评价指标

性能指标：

- 系统总吞吐量。
- 平均频谱效率。
- 用户平均速率。
- 5% 分位用户速率。

公平性指标：

- Jain 公平指数。
- 小区间吞吐差异。
- 边缘用户速率。

安全/约束指标：

- 干扰阈值违约率。
- QoS 违约率。
- 频谱切换次数。
- 动作不可行率。

学习指标：

- 收敛速度。
- 训练稳定性。
- 不同随机种子方差。

泛化指标：

- 跨小区数量泛化。
- 跨用户密度泛化。
- 跨业务负载泛化。
- 跨拓扑泛化。

### 5.3 关键图表

论文中建议至少准备：

1. 系统架构图：O-RAN/RIC + GNN-MARL 频谱筹划 xApp。
2. 算法流程图：图构建、GNN 编码、策略输出、安全修正。
3. 收敛曲线：奖励、吞吐量、约束违约率。
4. 性能柱状图：与基线方法对比。
5. 泛化热力图：训练规模与测试规模组合。
6. 消融实验图：GNN、安全约束、公平奖励贡献。
7. 公平性-吞吐量 trade-off 曲线。

## 6. 论文结构

### 6.1 推荐章节安排

1. Introduction
   - 频谱稀缺与动态共享背景。
   - O-RAN/6G 对协同频谱筹划的需求。
   - 现有 MARL、GNN、O-RAN 工作的不足。
   - 本文贡献。

2. Related Work
   - Dynamic spectrum access and spectrum sharing。
   - MARL for wireless resource allocation。
   - GNN for radio resource management。
   - O-RAN-inspired xApp-level spectrum coordination。
   - Safe and fair reinforcement learning。

3. System Model and Problem Formulation
   - 网络模型。
   - 信道和干扰模型。
   - 图建模。
   - 优化目标和约束。

4. Proposed Method
   - GNN encoder。
   - MARL policy。
   - Safety/fairness constraint module。
   - Training and execution procedure。

5. Simulation Setup
   - 参数设置。
   - 对比算法。
   - 指标。
   - 实验场景。

6. Results and Discussion
   - 主性能对比。
   - 消融实验。
   - 泛化实验。
   - 复杂度分析。
   - 失败案例和局限性。

7. Conclusion
   - 总结贡献。
   - 后续可扩展到数字孪生、联邦学习、ISAC 或 NTN。

### 6.2 贡献表述模板

可以初步写成：

1. We formulate collaborative spectrum planning in O-RAN-inspired multi-cell networks as a graph-constrained multi-agent decision-making problem.
2. We propose a GNN-enhanced CTDE MARL framework that explicitly captures dynamic interference coupling among neighboring cells.
3. We design a safety-aware and fairness-preserving reward/constraint mechanism to jointly optimize spectrum efficiency, QoS satisfaction, and interference protection.
4. We conduct simulations under varying topologies, traffic loads, and network scales to evaluate performance, scalability, and method boundaries.

## 7. 项目实施时间表

### 第 1-2 周：文献与问题固化

产出：

- 精读 10 篇核心文献。
- 完成 related work 矩阵。
- 明确系统模型和变量符号。
- 固化论文贡献点。

### 第 3-4 周：仿真环境搭建

产出：

- 多小区频谱共享环境。
- 信道、干扰、业务模型。
- 随机、静态、贪心基线。
- 初步指标统计脚本。

### 第 5-7 周：基线 MARL 实现

产出：

- Independent PPO/DQN。
- MAPPO 或 QMIX。
- 基线训练曲线。
- 初步对比结果。

### 第 8-10 周：GNN-MARL 主算法

产出：

- 动态干扰图构建。
- GCN/GAT 编码器。
- GNN + MAPPO 主算法。
- 无图/有图消融结果。

### 第 11-12 周：约束与公平机制

产出：

- 干扰阈值约束。
- QoS 违约惩罚。
- 公平性奖励。
- Safety shield 或 Lagrangian 版本。

### 第 13-15 周：完整实验

产出：

- 主性能对比。
- 消融实验。
- 泛化实验。
- 鲁棒性实验。
- 复杂度分析。

### 第 16-18 周：论文初稿

产出：

- Introduction。
- Related Work。
- System Model。
- Proposed Method。
- Simulation Results。

### 第 19-20 周：修改与投稿准备

产出：

- 图表统一美化。
- 公式和符号表检查。
- 参考文献补全。
- 目标期刊格式整理。

## 8. 风险与应对

| 风险 | 表现 | 应对策略 |
|---|---|---|
| 训练不稳定 | 奖励震荡，无法收敛 | 先跑小规模环境，固定随机种子，使用 MAPPO 作为主线 |
| 创新点不够集中 | 看起来像普通 MARL 资源分配 | 强化图约束、约束安全、O-RAN 映射和泛化实验 |
| 实验量过大 | 多个算法同时开发拖慢进度 | 先完成 MAPPO-GAT 主线，只保留必要基线 |
| 约束机制效果不明显 | 违约率下降但吞吐损失过大 | 做 trade-off 曲线，证明可调性 |
| 审稿人质疑实际部署 | 仿真过于理想 | 加入 near-RT RIC/xApp 映射和分布执行复杂度分析 |

## 9. 近期行动清单

优先级 P0：

- 精读 5 篇最相关论文：Naparstek 2019、Liang 2019、Shen 2021、AdapShare、GRLinQ。
- 固化系统模型：小区数、用户数、频段数、信道模型、动作空间。
- 搭建最小仿真环境，先跑通随机和贪心基线。

优先级 P1：

- 实现 Independent PPO 或 DQN。
- 实现 MAPPO。
- 加入动态图构建。

优先级 P2：

- 加入 GAT。
- 加入安全约束。
- 加入公平性指标。

## 10. 当前建议的最小可行论文版本

最小可行论文不应一开始追求所有功能，而应先完成：

1. 多小区频谱共享环境。
2. 动态干扰图。
3. GAT + MAPPO。
4. 干扰约束 + 公平性奖励。
5. 与 5 类基线对比。
6. 图模块、约束模块和公平奖励的消融实验。

只要这 6 项结果扎实，就已经具备 Q2 研究论文基础；如果泛化实验和 O-RAN 映射做得好，可以冲击更高水平期刊。
