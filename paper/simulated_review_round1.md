# 模拟评审第一轮

稿件：A Warm-Started Graph MARL Framework with Repair-Attribution Diagnostics for Multi-Cell Spectrum Planning  
评审对象：`paper/latex/main.tex`  
评审轮次：Round 1 simulated peer review  
建议目标期刊语境：IEEE Open Journal of the Communications Society / 无线通信与 O-RAN 相关开放期刊

## 编辑部初判

**决定：Major Revision，倾向正面。**

这篇稿件已经明显从“提出一个部署级 O-RAN/6G 智能频谱规划算法”收缩为“诊断 shielded MARL 中策略、修复器与 classical search 贡献来源的框架”。这个收缩是正确的，也是目前稿件最强的自救点。正文在摘要、引言、baseline 讨论、时延诊断和 limitations 中都承认 local search 仍是更强的 safety baseline，也承认 Actor+Shield 当前不比 local search 更快。这使论文避免了最危险的过度宣称。

但正因为主张变窄，论文现在的核心审稿问题变成：**诊断框架本身是否足够新、足够可复现、足够一般化，值得独立发表？** 目前答案是“有希望，但还不够硬”。主要短板集中在诊断指标的理论/统计解释、reward 与 attribution 度量的一致性、budget-matched comparison、以及 O-RAN/仿真边界的可验证性。

## 领域与稿件成熟度判断

| 维度 | 判断 |
|---|---|
| 主领域 | Wireless resource allocation / dynamic spectrum sharing |
| 交叉领域 | O-RAN xApp abstraction, graph neural networks, multi-agent RL, safe RL shielding |
| 研究范式 | 仿真实证 + 算法诊断框架 |
| 方法类型 | Simulation-based ML/control method evaluation |
| 稿件成熟度 | 接近投稿稿，但仍需一轮结构性 major revision |
| 主要风险 | “方法不胜过 local search”被审稿人解释为贡献不足 |

## 审稿人配置

### EIC / Associate Editor

身份：IEEE OJ-COMS 无线资源管理与智能网络方向副编辑。  
关注点：期刊契合度、贡献新颖性、是否会被读者视为 incremental MARL+GAT+shield 组合。

### Reviewer 1: Methodology

身份：无线资源分配、MARL 实验设计与统计检验方向研究者。  
关注点：实验公平性、随机种子数量、效应量、baseline 预算匹配、reward/metric 定义。

### Reviewer 2: Domain

身份：动态频谱共享、O-RAN xApp 与图学习资源分配方向研究者。  
关注点：相关工作覆盖、O-RAN 映射是否实质、与 graph wireless resource allocation 文献的差异。

### Reviewer 3: Practical Systems

身份：近实时 RIC / RAN automation 工程实践视角审稿人。  
关注点：可部署性边界、控制周期、测量噪声/延迟、shield 计算开销、真实网络约束。

### Devil's Advocate

身份：专门挑战核心论点。  
关注点：如果 local search 更强、更快、更可解释，为什么还需要这个 MARL 框架？

## 主要优点

### S1. 贡献边界比常见 MARL 论文更诚实

摘要已经明确说 local search 是 strongest safety baseline，且证据支持 diagnostic framework 而不是 broad O-RAN or 6G generalization claim（`main.tex:54`）。引言也明确说明 MAPPO-GAT-BC 是 amortized graph policy 和 diagnostic object，而不是替代 local search（`main.tex:71`）。这能显著降低审稿人对 overclaiming 的反感。

### S2. 动态图时间因果关系处理得比较清楚

稿件区分了 actor 观察的 `G_obs(t)`、shield 搜索用的 `G_cand(t,a)`、以及 reward/logging 用的 `G_post(t)`（`main.tex:113-123`）。这是一个实质性优点，因为很多 GNN-for-wireless/RL 论文会把当前动作诱导的图误用为当前决策输入。

### S3. 实验不是单一主表，而是围绕归因风险展开

实验部分包含 full-run comparison、raw-versus-shielded decomposition、classical baseline check、runtime scaling、post-hoc budget diagnostics、teacher ablation、shield sensitivity、topology transfer 和 load sensitivity（`main.tex:250-430`）。这种组织方式符合“诊断框架”主张。

### S4. 负结果被正面报告

稿件承认 actor-initialized local search 没有改善、轻量 Lagrangian 变体没有关闭 raw-policy safety gap、larger unseen topology 下表现变弱、默认 shield 主导时延（`main.tex:345-350`, `main.tex:400-425`, `main.tex:448-450`）。这增加了可信度。

### S5. 配套 artifact 结构已经存在

`paper/revision_artifacts/artifact_manifest.md` 把正文表图和 CSV/PNG/命令对应起来。若提交时打包完整，这会加强 reproducibility。

## 主要问题

### M1. 核心贡献仍显得像“方法没赢，所以改称诊断框架”

**严重性：Major**

稿件反复强调 local search 更强，MAPPO-GAT-BC+Shield 的优势主要是低 shield correction 和诊断价值（`main.tex:260-316`）。这个定位是合理的，但需要进一步证明：repair-attribution diagnostics 不是事后解释，而是一个可迁移的、可复用的评估框架。

当前 contribution list 中第 2 点仍像算法组合，第 3 点才是诊断指标（`main.tex:75-78`）。审稿人可能会认为 MAPPO+GAT+BC+Shield 本身并不新，而 diagnostics 只是常规 ablation 的集合。

**建议修改：**

1. 把全文的第一贡献改为“diagnostic protocol / evaluation framework”，而不是 controller。
2. 给出一个小的 taxonomy：raw policy quality、repair dependence、repair utility impact、optimizer agreement、budget cost。
3. 明确哪些指标是本论文提出的，哪些是已有指标的组合。
4. 在 Introduction 末尾加入 1 个清晰 research question：How can we attribute executed shielded-MARL performance to raw policy, runtime repair, and per-slot optimization?
5. 在 Conclusion 中少说 “framework presented”，多说它能让后续 shielded learned controllers 避免哪类错误结论。

### M2. Reward、evaluation metrics 与 repair-attribution objective 之间的一致性不足

**严重性：Major**

系统目标 `U(t)` 混合了 sum rate、Jain fairness、interference violation、QoS violation 和 switching cost（`main.tex:133-144`）。但 repair attribution 使用的 `U_loc` 明确排除了 fairness term（`main.tex:244-248`）。这可能合理，因为 slot-level local estimate 很难包含 cumulative fairness；但现在解释不够。

此外，`U(t)` 中的 rate 是 Mbps/slot 量纲，`J(t)` 与 violation rates 是无量纲，系数选择会强烈影响 reward interpretation。稿件提供了系数，但没有说明 normalization 与 sensitivity。Reviewer 1 很可能会问：诊断结论是否只是由 `lambda_I=4.0`、`lambda_Q=2.0`、`lambda_S=0.2` 这些权重驱动？

**建议修改：**

1. 在 Objective 后补一句：所有 reward components 是否 normalized/scaled，以及为什么这些系数合理。
2. 解释为什么 `U_loc` 不含 Jain fairness，说明它是 slot-local repair diagnostic，而不是完整 training reward。
3. 在 supplement 或正文简表加入 reward coefficient sensitivity，至少对 `lambda_I` 和 `lambda_S` 做 2-3 个设置。
4. 在 repair-attribution paragraph 中同时报告 fairness/QoS/switching 是否恶化，避免只报告 sum-rate 与 interference 改善。

### M3. 统计显著性叙述依赖 n=10 小样本和很小的差值

**严重性：Major**

主表 10 seeds 已比 pilot 稳健，但核心提升有些很小：相对 Greedy SINR 的 sum-rate 提升是 0.311 Mbps，interference violation 只低 0.003；相对 local search 的 sum-rate 差异不显著，但 violation gap 显著更差（`main.tex:260-290`）。这不是致命问题，因为作者没有声称 dominance，但正文仍多处使用 p-value 支撑小差值。

**建议修改：**

1. 主文保留 p-value 时同时给 effect size 或 standardized delta。
2. 把核心统计结论写成“small but consistent descriptive gain”，避免让 p-value 承担过多解释。
3. 明确 Wilcoxon tests 是 diagnostic contrasts，不是大规模 benchmark 的最终结论。
4. 对最关键的 3 个比较给出 seed-level scatter 或 paired-difference plot，哪怕放 supplement。

### M4. 与 local search / shield 的计算预算公平性还不够清楚

**严重性：Major**

稿件承认 default Actor+Shield 在 CPU 上不快于 local search（`main.tex:320-335`），且 post-hoc 结果显示 early-stop shield 在 7-cell 上同时提高 rate、降低 violation、降低 correction 和降低 time（`main.tex:349-369`）。然后作者又说 load-level validation 有 mixed effects，所以保留 full shield 为 main protocol。

这个解释可以接受，但会触发审稿人追问：如果 early-stop 更快、更低修复、更好 7-cell，为什么它不是主方法？如果 full shield 是预先设定 protocol，需要说明；如果不是，应该给出 model-selection 原则。

**建议修改：**

1. 在 Method 或 Experiments 开头声明 main protocol 是 pre-specified，post-hoc variants 不参与主结论选择。
2. 加一个 budget-matched table：Raw actor、Actor+P1 shield、Actor+P2 shield、Actor+early-stop、local search P1/P2，在相同 state set 上比较 rate/violation/time/correction。
3. 对 local search 的 pass 数、邻域定义、停止条件给出与 shield 同等详细的伪代码或 supplement。
4. 把“为什么不用 local search”段落进一步压缩并前移到 Introduction 或 Discussion，避免看起来像 reviewer rebuttal 插入正文。

### M5. O-RAN 语境仍偏概念映射，系统审稿人会要求更具体边界

**严重性：Major**

稿件已经正确声明不验证 E2SM-KPM/E2SM-RC、不验证 fronthaul/E2/RIC/scheduler latency（`main.tex:150`, `main.tex:448-450`）。但对于 IEEE 通信类期刊，仅有 “O-RAN-inspired” 可能仍显得偏背景包装。

**建议修改：**

1. 增加一个小表：simulator variable -> possible O-RAN/RIC measurement/control abstraction -> not modeled limitation。
2. 在实验里加入至少一个 measurement delay/noise stress test，哪怕是 supplement。
3. 说明 controller period 的量纲和 10 ms slot 与 near-RT RIC 时间尺度的关系；目前 10 ms slot 容易被质疑过细。
4. 把 “O-RAN” 从贡献主语中进一步降级为 motivation/context，避免让系统审稿人按 deployment paper 标准审。

### M6. 复现材料在本地存在，但投稿包必须让审稿人可见

**严重性：Major if missing from submission, Minor if packaged**

正文说 source code、configs、seed outputs、paired-test tables、artifact manifest 和 figure-generation artifacts 将作为 supplemental material 提交（`main.tex:452-454`）。本地确实有 manifest 和大量 CSV/PNG，但 checklist 里 companion artifacts 仍是未勾选项。

**建议修改：**

1. 提交前必须确认 `paper/revision_artifacts/artifact_manifest.md` 和所有 CSV 被上传。
2. 如果期刊允许，使用匿名仓库或匿名压缩包；不要只写 “upon acceptance”。
3. 在 Code and Data Availability 中写明 reviewer access route。
4. 提交包里加入 `README`，说明一键重生成哪些表图，哪些实验需要较长训练时间。

## 次要问题

1. **标题偏长但可接受。** 若要更聚焦，可考虑 “Repair-Attribution Diagnostics for Shielded Graph MARL in Multi-Cell Spectrum Planning”。
2. **摘要信息密度高。** 当前摘要把方法、结果和限制都塞入一段，优点是诚实，缺点是读起来像 rebuttal 摘要。建议减少 1-2 个具体诊断名称，给核心问题留空间。
3. **文献综述略短。** 对 O-RAN/spectrum sharing、GNN resource allocation、safe RL 三块都有覆盖，但每块更像 citation cluster。可增加 2-3 句批判性对比：现有工作为什么没有解决 repair attribution。
4. **表格数值过多。** 9 页稿件内已经有 7 个主表/图，建议把 post-hoc 或 teacher ablation 的部分细节移到 supplement，只保留关键结论。
5. **版式日志有 overfull/underfull vbox/hbox。** 当前没有 undefined citations 或 BibTeX warning，但提交前应清理明显浮动体版式问题。
6. **Funding note 需人工确认。** “Social Science Foundation” 支持通信工程算法论文可能不是问题，但需确认基金名称与编号准确。

## 分审稿人意见

### EIC Report

**建议：Major Revision**  
**信心：4/5**

稿件适合通信资源管理、O-RAN intelligent control 和 safe learning 交叉方向。它的最大优点是没有把 shielded MARL 的最终执行性能直接归功于 learned policy，而是把 policy、repair 和 local search 的关系作为研究对象。这个问题对当前 learned wireless control 文献是有价值的。

主要问题是贡献仍有摇摆：若作为算法论文，local search 更强且更快；若作为诊断框架论文，框架的概念化、指标定义和跨场景适用性还需要更突出。建议作者在修订中进一步淡化 “MAPPO-GAT-BC+Shield controller” 的主角位置，把贡献重心放在 repair-attribution protocol，并在主文中更明确说明该 protocol 如何用于审计其他 shielded learned controllers。

### Reviewer 1: Methodology Report

**建议：Major Revision**  
**信心：4/5**

方法描述比一般 ML-for-wireless 稿件更完整，尤其是 graph timing、shield procedure、hyperparameters 和 seed-level reporting。但实验公平性仍需加强。local search 与 shield 的预算匹配还不够透明；post-hoc early-stop shield 结果更优但没有进入 main protocol；reward objective 与 repair attribution objective 的差异需要解释。n=10 的 Wilcoxon 结果可以作为诊断证据，但不宜支撑过强性能结论。

建议补充：reward coefficient sensitivity、budget-matched runtime/performance comparison、paired difference visualization、以及 `U_loc` 排除 fairness 的解释。

### Reviewer 2: Domain Report

**建议：Minor-to-Major Revision**  
**信心：4/5**

论文引用了动态频谱接入、O-RAN、GNN resource allocation、safe RL 等核心方向，并正确把 local search 设为强 baseline。最有价值的部分是把 “shield may dominate final performance” 作为通信资源分配中 learned controller 的实际问题来处理。

不足是 related work 仍偏列举，没有充分证明 repair-attribution diagnostics 相比已有 ablation/reporting practice 的新意。建议新增一段 “Positioning against standard ablation and safe-RL shielding evaluation”，明确本论文不是只报告 shield correction rate，而是联合 raw/shielded decomposition、utility-level delta、per-repaired-action impact、local-search agreement 和 compute budget。

### Reviewer 3: Practical Systems Report

**建议：Major Revision**  
**信心：3/5**

作者已经避免声称真实 O-RAN deployment，这是正确的。但从系统角度看，near-RT RIC/xApp 语境仍然只是抽象映射。10 ms slot、unoptimized Python timing、固定功率、简单调度、synthetic channels、无 measurement delay/noise，都限制了系统解释力。

建议作者把 O-RAN 角色限定为 motivation，并增加一个 mapping/limitation table。如果无法加入真实 RIC 或 trace，可以至少加入 delayed/noisy measurement 的 stress test，以显示诊断框架在更接近系统条件时仍能运行。

### Devil's Advocate Stress Test

**核心挑战：如果 local search 更安全、更快、更可解释，为什么这篇论文还重要？**

稿件目前的回答是：learned policy 是低修复候选生成器和诊断对象。这是一个可辩护答案，但需要更强表述。否则反方会说：这篇论文只是证明了 shield 和 local search 在修复一个不够安全的 MARL policy。

最强反驳点：

1. MAPPO-GAT-BC raw interference violation 仍为 0.240，shield 后才到 0.083；这说明 raw policy 离安全控制仍有明显距离。
2. repaired action 与 local search agreement 达 0.974，可能说明最终行为主要是在逼近 local search。
3. default Actor+Shield 比 local search 慢，amortized argument 只对 raw actor 成立。
4. topology transfer 在 13/15 cells 开始变弱，说明 GNN generalization claim 不能太强。

应对策略不是否认这些问题，而是把它们变成论文主张的一部分：本文的价值正是揭示这些 attribution facts，并提供报告规范，防止 shielded MARL 论文误把 repair/search 的贡献归功于 learning。

## 建议作者重点回答的问题

1. 你们提出的 repair-attribution diagnostics 与常规 ablation 有什么本质区别？它是否能用于其他 shielded controllers？
2. 为什么 repair-attribution objective 排除 Jain fairness？这会不会低估 shield 对 fairness/QoS/switching 的负面影响？
3. 如果 early-stop shield 在 7-cell 上全面改善，为什么主协议仍使用 full shield？
4. local search 与 shield 是否在相同计算预算和邻域定义下比较？
5. O-RAN-inspired 的最小系统假设是什么？measurement delay/noise 是否会改变结论？
6. 审稿人能否在 supplemental package 中复现主表、主要图和 paired tests？

## 修改路线图

### P0：先稳住核心定位

- 将贡献排序改为 diagnostic framework first, controller second。
- 在 Introduction 末尾加入明确 RQ。
- 把 “Why not just use local search?” 从实验子节中提炼为更正式的 positioning 段落。

### P1：补强最可能卡稿的技术证据

- 增加 reward/attribution 一致性解释。
- 增加 coefficient sensitivity 或至少解释权重选择。
- 增加 budget-matched Actor/Shield/Local-search comparison。
- 主文报告 key effect sizes，不只报告 p-values。

### P2：补强系统与复现边界

- 增加 O-RAN abstraction mapping table。
- 增加 measurement delay/noise stress test，或明确作为 limitation。
- 提交 supplemental artifact bundle，附 manifest 和 regeneration README。

### P3：压缩正文可读性

- 把部分 post-hoc 细节移到 supplement。
- 清理浮动体导致的 overfull/underfull warnings。
- 摘要略降信息密度，突出核心问题和结论。

## 最终综合意见

这篇稿件不应继续按“学习算法优于经典优化”的路线推进；这条路会被 local search、runtime 和 raw-policy safety gap 卡住。更好的路线是承认并利用这些结果，把论文打造成一篇**审计 shielded learned wireless controllers 的诊断框架论文**。

如果作者能在修订中把 repair-attribution protocol 的独立价值讲清楚，并补上 reward consistency、budget matching、supplemental reproducibility 和 O-RAN boundary table，我会倾向于接收 major revision 后的版本。当前版本直接接收还不稳，但已经明显具备可发表基础。
