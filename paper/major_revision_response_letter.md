# Major Revision Response Letter

Manuscript title:

**A Warm-Started Graph MARL Framework with Repair-Attribution Diagnostics for Multi-Cell Spectrum Planning**

This response-letter scaffold should be adapted to the target journal's required response format after author and submission metadata are finalized.

## Overall Response

We thank the editor and reviewers for the detailed assessment. We agree that the previous version overstated the maturity of the method and did not sufficiently separate policy learning from safety-shield post-processing. We therefore revised the manuscript around a more conservative claim: the paper now presents a warm-started graph MARL framework with repair-attribution diagnostics for multi-cell spectrum planning, not a fully validated O-RAN/6G deployment solution.

The revised manuscript makes four major changes. First, it clarifies the causal timing of the dynamic graph by separating the observed graph, candidate-action graph, and post-action graph. Second, it expands the method description, including CTDE MAPPO-GAT inputs, PPO/GAE training, BC warm start, reward coefficients, shield scoring, deterministic tie-breaking, complexity, and explicit utility-level repair-attribution definitions. Third, it substantially expands experiments with a 10-seed full run, raw-vs-shielded decomposition, classical baselines, teacher ablation, shield sensitivity, topology transfer, load sensitivity with backlog/QoS evidence, explicit baseline-comparison tables for topology and load settings, a lightweight decision-time diagnostic, and post-hoc budget diagnostics for actor-initialized local search, Lagrangian training, and shield bottlenecks. Fourth, it cleans the submission presentation by tightening the abstract and keywords, removing redundant figures, converting the topology/load comparators into compact single-column tables so they no longer occupy an isolated float page, and adding an artifact manifest that maps manuscript evidence to canonical generated files.

The revised evidence supports a diagnostic-framework contribution. MAPPO-GAT-BC+Shield improves sum rate over Greedy SINR, Random+Shield, and non-warm-started shielded RL methods while keeping shield correction much lower than other shielded RL baselines. However, interference local search remains stronger in several safety-oriented comparisons. The decision-time diagnostic also shows that raw actor inference is lightweight, but repair dominates the end-to-end controller cost. Post-hoc diagnostics further show that actor-initialized local search and a lightweight Lagrangian variant do not remove the safety gap, while early-stop shielding reduces repair dependence with mixed load-level throughput and interference tradeoffs. The manuscript now states these limitations explicitly and positions local search as a strong per-slot optimizer, while MAPPO-GAT-BC is framed as an amortized graph candidate policy and diagnostic object for separating raw policy behavior, runtime repair, and classical search.

## Response to Editor / AE

**Comment:** The topic fits O-RAN, 6G, GNN, and MARL, but the earlier manuscript framed a preliminary simulation framework as a more complete method. Claims about broad generalization, O-RAN deployment readiness, and reproducibility were not adequately supported.

**Response:** We agree. We retitled and reframed the paper as a diagnostic framework rather than a complete deployment-ready system. The revised abstract, contributions, limitations, and conclusion now use bounded language such as "O-RAN-inspired", "simulator", "diagnostic", and "low-shield-dependency". The manuscript explicitly states that it does not implement a real O-RAN protocol stack and does not prove broad deployment generalization.

**Evidence in revision:** `paper/latex/main.tex`; title, abstract, contributions, O-RAN mapping, repair-attribution definitions, limitations, conclusion.

**Additional submission-format changes:** The manuscript was migrated to the official OJ-COMS `IEEEoj` template, the abstract was compressed, keywords were reduced to five, redundant full-run/load/topology figures were removed or moved to supplemental artifacts, the load-sensitivity table was made compact to avoid an isolated float page, and a clear-page barrier was inserted before the bibliography so floats appear before references.

## Response to Method Reviewer

**Comment:** The dynamic interference graph had unclear time causality because the edge definition used current actions while the graph was also used for current decision-making. MAPPO, GAT attention, BC warm start, and shield search were under-specified.

**Response:** We added an explicit timing convention. At slot start, the actor observes `G_obs(t)` constructed from the previous executed assignment and current measurable channel state. The actor outputs candidate actions. The shield may construct candidate graphs for action repair. The post-action graph is used only for logging, reward computation, and the next observation, not for current actor input. This directly resolves the causal ambiguity.

We also expanded the MAPPO-GAT description to cover CTDE, actor input, global critic representation, clipped PPO objective, GAE, value loss, entropy regularization, deterministic evaluation, and BC regularization, with a MAPPO reference added in the method section. The hyperparameter table now includes reward coefficients, reward scaling, GAT layer/head setting, rollout length, BC regularization batch size, BC optimizer, and gradient clipping. The shield section now defines repair order, score, tie-breaking, default parameters, and complexity. To address the concern that correction rate alone is not enough, the method section now defines utility-level repair attribution: estimated utility delta, violation-severity delta, per-repaired-action impact, and raw/repaired action agreement with local search.

We further added explicit metric thresholds. Interference violation is defined using `I_th = -92 dBm`, QoS violation is defined for active cells using `R_min = 1 Mbps`, and the shield uses the same interference threshold when evaluating candidate repairs.

**Evidence in revision:** `paper/latex/main.tex`, System Model and Method sections; `src/envs/spectrum_env.py`; `src/algorithms/mappo_gat.py`; `src/algorithms/safety_shield.py`; `src/experiments/repair_attribution_experiment.py`.

## Response to Domain Reviewer

**Comment:** O-RAN was mostly a background label. The paper lacked a clear near-RT RIC xApp mapping and should not claim real O-RAN implementation.

**Response:** We revised the O-RAN discussion to an xApp-level conceptual mapping. Inputs are KPM-like load indicators, SINR/interference summaries, channel occupancy, previous channel assignment, and topology-derived relations. Outputs are per-cell channel recommendations. We explicitly state that E2SM-KPM and E2SM-RC are only interface references and that no real E2, fronthaul, RIC latency, or service-model compliance is validated.

**Evidence in revision:** `paper/latex/main.tex`, O-RAN-inspired control mapping; `paper/references.bib`.

## Response to Experimental / Reproducibility Reviewer

**Comment:** The initial experiments were too small, the shield may dominate final performance, and Greedy SINR/local search baselines were strong. The paper needed raw-policy metrics, shield decomposition, confidence intervals, significance tests, larger-scale settings, and stronger baselines.

**Response:** We expanded the experiments substantially:

- Main full run: 10 seeds, 100 training episodes, 20 evaluation episodes per seed, 80 slots per episode.
- Baselines: Random, Static reuse, Greedy SINR, DSATUR coloring, interference local search, Independent DQN, Independent PPO, MAPPO-GAT, MAPPO-GAT-BC, and shielded variants.
- Raw-vs-shielded decomposition: reports raw sum rate, shielded sum rate, raw/shielded violation, shield gain, and correction rate.
- Statistical reporting: seed-level 95% confidence intervals and paired Wilcoxon signed-rank tests.
- Statistical-test convention: paired Wilcoxon tests are two-sided diagnostic contrasts. Canonical artifacts now include unadjusted p-values, Holm-adjusted p-values, Benjamini-Hochberg adjusted p-values, and effect-size columns.
- Teacher ablation: greedy, local-search, and mixed BC teachers.
- Teacher sanity diagnostics: teacher action disagreement, BC imitation accuracy, and BC-only pre-finetune evaluation. The diagnostics show only mild teacher-action differences and nearly identical BC-only shielded performance across teacher choices.
- Shield sensitivity: repair passes, violation weight, and switching weight grid.
- Topology transfer: train-on-7 evaluation over 5, 7, 9, 11, 13, and 15 cells.
- Load sensitivity: evaluation over arrival rates 3, 6, 9, and 12, with explicit backlog, QoS violation, and shield-correction evidence.
- Baseline comparison tables: topology and load sections now report Proposed, Greedy SINR, and interference local search side by side; companion artifacts report the same topology/load comparisons with 95% confidence intervals.
- Repair-attribution diagnostics: the manuscript formalizes utility-level attribution and the codebase adds a dedicated script for estimated utility delta, violation-severity delta, per-repaired-action impact, and local-search agreement. The completed 10-seed diagnostic is now summarized in the manuscript: the shield changes 0.123 of per-cell actions, improves the estimated local objective by 1.637, reduces estimated interference violation by 0.052, reduces interference-severity excess by 0.175 dB, and increases raw/repaired agreement with local search from 0.877 to 0.974.
- Decision-time diagnostic: CPU timing over 5--15 cells reports raw GAT actor forward time, shield repair time, Actor+Shield time, and local-search time. The results support only a narrow amortized-candidate interpretation because shield repair dominates the current end-to-end pipeline.
- Post-hoc budget diagnostics: actor-initialized local search, a lightweight Lagrangian MAPPO-GAT-BC variant, and low-budget shield configurations were evaluated with seed-level paired Wilcoxon tests. The first two are reported as negative diagnostics. Early-stop shielding improves the 7-cell default shield result from 66.105 Mbps / 0.0832 violation / 0.123 correction to 66.197 Mbps / 0.0814 violation / 0.080 correction, but the completed load-level validation shows lower average correction, lower average sum rate, and mixed interference effects. We therefore keep full shielding as the main protocol and report early stopping as a low-repair refinement target.

The revised manuscript reports that interference local search remains the strongest safety-oriented reference in several settings. We use this result to position the paper as a diagnostic framework rather than as a method that dominates all classical baselines. We also changed the main table so that non-shield methods show shield correction as not applicable (`--`) rather than `0.000`, added topology/load comparator tables, added runtime and backlog/QoS artifacts, added an artifact manifest, and corrected the revision-analysis default directory so the canonical artifacts regenerate from the 10-seed full run rather than the old pilot run.

**Evidence in revision:** `outputs/major_revision_v2`; `outputs/teacher_ablation_v1`; `outputs/shield_sensitivity_v1`; `outputs/generalization_cells_full_v1`; `outputs/load_sensitivity_full_v1`; `outputs/runtime_scaling_v1`; `outputs/policy_initialized_local_search_v1`; `outputs/constraint_aware_v1`; `outputs/shield_bottleneck_v1`; `outputs/early_stop_load_validation_v1`; `src/experiments/teacher_diagnostic_experiment.py`; `src/experiments/runtime_scaling_experiment.py`; `src/experiments/policy_initialized_local_search_experiment.py`; `src/experiments/constraint_aware_experiment.py`; `src/experiments/shield_bottleneck_experiment.py`; `src/experiments/early_stop_load_validation_experiment.py`; `src/experiments/repair_attribution_experiment.py`; `paper/revision_artifacts/artifact_manifest.md`; `paper/latex/main.tex`.

## Response to Devil's Advocate Concern

**Comment:** The paper may show that a strong shield repairs many policies rather than showing that GAT-MAPPO learns safe spectrum planning.

**Response:** We agree that this is the central attribution risk. The revised paper therefore reports correction rate and raw-vs-shielded decomposition, and it now formalizes utility-level repair attribution because correction rate alone cannot show whether a few repaired cells dominate utility. MAPPO-GAT-BC+Shield has much lower correction dependence than Random+Shield and non-warm-started RL shielded variants, but the raw policy still needs repair and local search remains stronger in some safety comparisons. We also added teacher sanity diagnostics so that the nearly identical greedy/local/mixed teacher ablation can be interpreted through action disagreement, imitation accuracy, and BC-only pre-finetune performance. The diagnostics show that greedy and local-search teachers disagree on only about 0.058 of per-cell decisions and that BC-only shielded policies from different teachers reach nearly identical throughput, violation, and correction levels. Additional actor-initialized local-search and Lagrangian diagnostics further show that the remaining gap is not removed by using the actor as a local-search initializer or by adding a lightweight episode-level constraint multiplier. The revised claim is intentionally narrower: warm-started graph policies can reduce shield dependency and provide a reproducible diagnostic framework for studying the policy-shield relationship.

**Evidence in revision:** Raw-versus-shielded section; repair-attribution definitions; shield correction figure; teacher ablation; shield sensitivity; limitations and conclusion in `paper/latex/main.tex`; `src/experiments/repair_attribution_experiment.py`.

## Remaining Items Before Final Submission

- The manuscript now contains the non-anonymous OJ-COMS author list, affiliations, corresponding-author information, and funding note.
- Adapt this response letter to the target journal's response template.
- Teacher diagnostic values have been generated and included in the revision artifacts.
- Full repair-attribution diagnostics have been completed and summarized in the PDF; keep the full table in companion artifacts unless the target journal requests a longer appendix.
- Decide whether optional future-work baselines such as constrained PPO or per-topology retraining should be mentioned only as future work or implemented in a later revision.
