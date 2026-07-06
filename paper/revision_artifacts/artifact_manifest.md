# Revision Artifact Manifest

This manifest maps manuscript evidence to canonical generated artifacts.

| Manuscript item | Canonical artifact | Regeneration command | In PDF |
|---|---|---|---|
| Table I: O-RAN-inspired abstraction | `paper/latex/main.tex` | `manual manuscript table` | yes |
| Table II: hyperparameters | `paper/latex/main.tex` | `manual manuscript table` | yes |
| Table III: shield pseudocode | `paper/latex/main.tex` | `manual manuscript table` | yes |
| Table IV: diagnostic protocol | `paper/latex/main.tex` | `manual manuscript table` | yes |
| Table V: main full-run results | `paper/revision_artifacts/main_summary_with_ci.csv` | `python -m src.experiments.revision_analysis --main-dir outputs/major_revision_v2 --output-dir paper/revision_artifacts` | yes |
| Supplement: main paired tests with adjusted p-values | `paper/revision_artifacts/paired_wilcoxon_tests.csv` | `python -m src.experiments.revision_analysis --main-dir outputs/major_revision_v2 --output-dir paper/revision_artifacts` | no; supplemental statistics |
| Fig. 1: shield correction comparison | `paper/revision_artifacts/main_summary_with_ci.csv` | `python -m src.experiments.revision_analysis --main-dir outputs/major_revision_v2 --output-dir paper/revision_artifacts` | yes |
| Fig. 2: raw-vs-shielded decomposition | `paper/revision_artifacts/raw_vs_shielded_decomposition.csv` | `python -m src.experiments.revision_analysis --main-dir outputs/major_revision_v2 --output-dir paper/revision_artifacts` | yes |
| Table VI: runtime scaling | `paper/revision_artifacts/runtime_scaling_table.csv` | `python -m src.experiments.runtime_scaling_experiment --output-dir outputs/runtime_scaling_v1` | yes |
| Table VII: post-hoc budget diagnostics | `paper/revision_artifacts/posthoc_budget_diagnostics_table.csv` | `python -m src.experiments.revision_analysis --policy-init-local-search-dir outputs/policy_initialized_local_search_v1 --constraint-aware-dir outputs/constraint_aware_v1 --shield-bottleneck-dir outputs/shield_bottleneck_v1 --output-dir paper/revision_artifacts` | yes |
| Table VIII: shield/local-search alignment diagnostic | `paper/revision_artifacts/shield_local_search_alignment_table.csv` | `python -m src.experiments.shield_local_search_alignment_experiment --output-dir outputs/shield_local_search_alignment_v1` | yes |
| Fig. 3: teacher ablation | `paper/revision_artifacts/teacher_summary_with_ci.csv` | `python -m src.experiments.teacher_ablation_experiment --output-dir outputs/teacher_ablation_v1` | yes |
| Fig. 4: shield sensitivity | `paper/revision_artifacts/shield_sensitivity_summary.csv` | `python -m src.experiments.shield_sensitivity_experiment --output-dir outputs/shield_sensitivity_v1` | yes |
| Table IX: reward-weight sensitivity | `paper/revision_artifacts/reward_weight_sensitivity_table.csv` | `python -m src.experiments.reward_weight_sensitivity_experiment --output-dir outputs/reward_weight_sensitivity_v1` | yes |
| Supplement: reward-weight sensitivity details | `paper/revision_artifacts/reward_weight_sensitivity_metrics.csv` | `python -m src.experiments.revision_analysis --reward-weight-dir outputs/reward_weight_sensitivity_v1 --output-dir paper/revision_artifacts` | no; supplemental statistics |
| Table X: BC-regularization sensitivity | `paper/revision_artifacts/bc_regularization_sensitivity_table.csv` | `python -m src.experiments.bc_regularization_sensitivity_experiment --output-dir outputs/bc_regularization_sensitivity_v1` | yes |
| Supplement: BC-regularization sensitivity details | `paper/revision_artifacts/bc_regularization_sensitivity_metrics.csv` | `python -m src.experiments.revision_analysis --bc-regularization-dir outputs/bc_regularization_sensitivity_v1 --output-dir paper/revision_artifacts` | no; supplemental statistics |
| Table XI: repair-aware imitation pilot | `paper/revision_artifacts/repair_aware_imitation_table.csv` | `python -m src.experiments.repair_aware_imitation_experiment --output-dir outputs/repair_aware_imitation_v1` | yes |
| Supplement: repair-aware imitation details | `paper/revision_artifacts/repair_aware_imitation_metrics.csv` | `python -m src.experiments.revision_analysis --repair-aware-imitation-dir outputs/repair_aware_imitation_v1 --output-dir paper/revision_artifacts` | no; supplemental statistics |
| Table XII: topology comparator | `paper/revision_artifacts/topology_comparator_table.csv` | `python -m src.experiments.generalization_experiment --output-dir outputs/generalization_cells_full_v1` | yes |
| Supplement: topology comparator with 95% CI | `paper/revision_artifacts/topology_comparator_table_with_ci.csv` | `python -m src.experiments.revision_analysis --generalization-dir outputs/generalization_cells_full_v1 --output-dir paper/revision_artifacts` | no; supplemental statistics |
| Supplement: topology sum-rate transfer | `paper/revision_artifacts/topology_scaling_sum_rate.png` | `python -m src.experiments.revision_analysis --generalization-dir outputs/generalization_cells_full_v1 --output-dir paper/revision_artifacts` | no; topology table is retained in PDF |
| Table XIII: load comparator | `paper/revision_artifacts/load_comparator_table.csv` | `python -m src.experiments.load_sensitivity_experiment --output-dir outputs/load_sensitivity_full_v1` | yes |
| Supplement: load comparator with 95% CI | `paper/revision_artifacts/load_comparator_table_with_ci.csv` | `python -m src.experiments.revision_analysis --load-dir outputs/load_sensitivity_full_v1 --output-dir paper/revision_artifacts` | no; supplemental statistics |
| Supplement: load shield correction figure | `paper/revision_artifacts/load_sensitivity_shield_correction.png` | `python -m src.experiments.revision_analysis --load-dir outputs/load_sensitivity_full_v1 --output-dir paper/revision_artifacts` | no; summarized in load-sensitivity text |
| Supplement: load backlog/QoS table | `paper/revision_artifacts/load_backlog_qos_table.csv` | `python -m src.experiments.revision_analysis --load-dir outputs/load_sensitivity_full_v1 --output-dir paper/revision_artifacts` | no |
| Supplement: early-stop load validation | `paper/revision_artifacts/early_stop_load_table.csv` | `python -m src.experiments.early_stop_load_validation_experiment --output-dir outputs/early_stop_load_validation_v1` | no; supplemental diagnostic |
| Supplement: early-stop load Wilcoxon tests | `paper/revision_artifacts/early_stop_load_wilcoxon_tests.csv` | `python -m src.experiments.revision_analysis --early-stop-load-dir outputs/early_stop_load_validation_v1 --output-dir paper/revision_artifacts` | no; supplemental diagnostic |
| Repair-attribution diagnostic paragraph | `paper/revision_artifacts/repair_attribution_table.csv` | `python -m src.experiments.repair_attribution_experiment --output-dir outputs/repair_attribution_v1` | yes; summarized in text, full table is supplemental |
| Table XIV: observation stress diagnostic | `paper/revision_artifacts/observation_stress_table.csv` | `python -m src.experiments.observation_stress_experiment --output-dir outputs/observation_stress_v1` | yes |
| Supplement: observation stress details | `paper/revision_artifacts/observation_stress_metrics.csv` | `python -m src.experiments.revision_analysis --observation-stress-dir outputs/observation_stress_v1 --output-dir paper/revision_artifacts` | no; supplemental statistics |
| Supplemental artifact README | `paper/revision_artifacts/README.md` | `python -m src.experiments.revision_analysis --output-dir paper/revision_artifacts` | no |

The full canonical bundle is regenerated by running `python -m src.experiments.revision_analysis` with the experiment directories used in the manuscript.
The control rows in the reward-weight, BC-regularization, repair-aware imitation, and observation-stress diagnostics are internal controls from independent runs and should be compared within their respective diagnostic protocols, not as exact reruns of Table V.
