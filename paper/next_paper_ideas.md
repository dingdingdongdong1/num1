# 下一篇论文思路：从诊断框架到可泛化频谱控制

当前稿件的稳妥定位是 warm-start graph policy 与 safety-shield diagnostics。下一篇不建议继续在同一个问题上堆更多相似 ablation，而应把研究问题前移到“泛化、系统映射、联合控制”三个方向。下面三个方向对应当前讨论中的 4/5/6。

## 方向一：Topology-Randomized Graph MARL for Spectrum Planning

### 核心问题

当前 train-on-7 transfer 在 13 和 15 cells 上出现 violation 与 shield correction 上升，说明单拓扑训练不足以支持强拓扑泛化声明。下一篇可以把问题定义为：如何训练一个可归纳泛化的图策略，使其在不同小区数、干扰密度和负载分布下保持低修复依赖。

### 可验证假设

- 相比固定 7-cell 训练，拓扑随机化训练能降低 unseen topology 下的 interference violation 和 shield correction rate。
- Curriculum training 从低干扰拓扑逐步过渡到高干扰拓扑，比一次性混合训练更稳定。
- GNN policy 的优势不应只体现在均值性能，还应体现在跨拓扑方差和修复依赖上。

### 方法设计

- 训练阶段随机采样 `N in {5, 7, 9, 11, 13, 15}`。
- 干扰图增强：随机扰动基站间距、用户半径、shadowing、traffic hotspot。
- Curriculum：先训练稀疏干扰，再逐步提高同频冲突概率。
- Policy 输入保持 permutation-aware graph features，避免固定 cell-index embedding。
- 评估分为 zero-shot transfer 与 per-topology retraining 两组。

### 实验协议

- Baselines：Greedy SINR、interference local search、fixed-topology MAPPO-GAT-BC+Shield、topology-randomized MAPPO-GAT-BC+Shield。
- 拓扑：`N = 5, 7, 9, 11, 13, 15, 19, 25`。
- 指标：sum rate、interference violation、QoS violation、queue backlog、shield correction、decision time、cross-seed variance。
- 关键图：topology scaling curve、correction-rate curve、generalization gap bar chart。

### 适合投稿定位

更适合偏 ML+communication 的期刊或会议，如 TMLCN、TCCN、OJ-COMS。若要冲更强 ML 贡献，需要补充泛化理论或至少提供系统性的 out-of-distribution 拓扑评估。

## 方向二：O-RAN xApp-Level Emulation for Shielded Spectrum Control

### 核心问题

当前稿件只做 O-RAN-inspired simulator，没有实现协议栈或 near-RT RIC 运行验证。下一篇可以把问题定义为：在 xApp-level emulation 中，shielded graph policy 如何与 KPM-like measurements、RC-like control actions、控制周期和执行延迟共同影响频谱控制性能。

### 可验证假设

- 在引入 measurement delay、control delay 和 action holding period 后，低 shield correction 的策略比高修复依赖策略更稳定。
- Actor-forward 与 shield-repair 的耗时分解能解释不同控制周期下的可部署性边界。
- xApp-level emulation 能把算法指标转化为网络控制指标，例如 delayed violation、stale-action loss 和 control overhead。

### 方法设计

- 将当前 simulator 包装为 near-RT RIC xApp-level loop。
- 输入映射：KPM-like load、SINR/interference summary、channel occupancy、previous channel assignment。
- 输出映射：per-cell channel recommendation 或 spectrum planning action。
- 加入系统因素：measurement period、control period、action delay、stale observation、actuation failure。
- 保持声明边界：不声称完整 O-RAN protocol compliance，除非真实接入 E2SM-KPM/E2SM-RC 栈。

### 实验协议

- 控制周期：`10 ms, 50 ms, 100 ms, 500 ms, 1 s`。
- 延迟：`0, 1, 2, 5` slots。
- 控制器：Greedy SINR、local search、MAPPO-GAT-BC+Shield、low-budget Shield、Actor-initialized local search。
- 指标：sum rate、violation、stale-action penalty、control overhead、decision time、deadline miss rate。

### 可选平台

- ns-O-RAN / OpenRAN Gym：适合做 RAN simulator + RIC/xApp emulation。
- srsRAN near-RT RIC tutorial：适合向真实软件栈靠近。
- ColO-RAN / SCOPE：适合做 ML xApp 或软化蜂窝网络实验。

### 适合投稿定位

更适合 TCCN、OJ-COMS、INFOCOM workshop、MobiHoc/CoNEXT workshop 或 O-RAN/6G 系统方向特刊。核心卖点是“算法-系统控制闭环”，不是单纯提高 MARL 分数。

## 方向三：Joint Channel-Power-Scheduling Graph Control

### 核心问题

当前动作只包含 channel selection，通信原创性仍偏窄。下一篇可以扩展为联合频谱-功率-调度控制：每个小区不仅选信道，还要选择发射功率、服务用户或 slice priority，从而形成更接近真实 RAN 的资源控制问题。

### 可验证假设

- 单独 channel planning 无法充分处理强干扰和高负载；联合 power/channel/scheduling 能在相同 violation 约束下提升 backlog 和 QoS。
- 分层动作结构比直接联合离散化动作更稳定。
- Safety shield 可以从 channel repair 扩展为 action repair：先修信道，再降功率，最后调整调度。

### 方法设计

- 动作空间：
  - channel：离散动作；
  - power：离散功率档或连续动作；
  - scheduling：用户选择或 slice priority。
- 策略结构：
  - shared GNN encoder；
  - channel head；
  - power head；
  - scheduling head；
  - centralized critic 汇总全局干扰、队列和服务公平性。
- 约束：
  - interference threshold；
  - active-cell minimum rate；
  - queue delay / backlog；
  - switching and power-change cost。

### 实验协议

- Baselines：Greedy SINR、water-filling-like power heuristic、local search、separate channel/power heuristics、MAPPO-MLP、MAPPO-GAT。
- Ablation：channel-only、channel+power、channel+scheduling、joint channel+power+scheduling。
- 指标：sum rate、5th-percentile user rate、QoS violation、queue delay、energy efficiency、power switching cost、shield correction。

### 风险与控制

- 动作空间会明显变大，直接训练可能不稳定。
- 建议先做两阶段版本：channel + discrete power，再加入 scheduling。
- 不要一开始承诺真实 O-RAN 部署；先把通信控制问题和可复现实验做扎实。

### 适合投稿定位

如果实验做得充分，这条线的通信原创性最强，适合 TWC、TCCN、JSAC special issue 或 OJ-COMS。代价是实现和训练成本最高，建议作为下一篇主线，而不是塞进当前稿件。

## 建议优先级

1. Topology-randomized training：最直接补当前 topology transfer 短板，也最贴合 GNN/MARL 方法贡献。
2. O-RAN xApp-level emulation：最适合强化 TCCN/OJ-COMS 的通信网络适配性。
3. Joint channel-power-scheduling：潜在上限最高，但应作为独立论文，不建议在当前项目末期仓促加入。
