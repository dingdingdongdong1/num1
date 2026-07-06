# Revision Artifacts README

This directory contains the canonical supplemental artifacts used by the manuscript.
All data are synthetic simulator outputs; no proprietary network traces are used.

## Core regeneration commands

```powershell
python -m src.experiments.revision_analysis --output-dir paper/revision_artifacts
python -m src.experiments.reward_weight_sensitivity_experiment --output-dir outputs/reward_weight_sensitivity_v1
python -m src.experiments.bc_regularization_sensitivity_experiment --output-dir outputs/bc_regularization_sensitivity_v1
python -m src.experiments.repair_aware_imitation_experiment --output-dir outputs/repair_aware_imitation_v1
python -m src.experiments.observation_stress_experiment --output-dir outputs/observation_stress_v1
python -m src.experiments.shield_local_search_alignment_experiment --output-dir outputs/shield_local_search_alignment_v1
python -m src.experiments.revision_analysis --reward-weight-dir outputs/reward_weight_sensitivity_v1 --bc-regularization-dir outputs/bc_regularization_sensitivity_v1 --repair-aware-imitation-dir outputs/repair_aware_imitation_v1 --observation-stress-dir outputs/observation_stress_v1 --shield-local-search-alignment-dir outputs/shield_local_search_alignment_v1 --output-dir paper/revision_artifacts
```

The full 10-seed RL experiments retrain MAPPO-GAT-BC controllers and can take substantially longer than the table-generation pass.
The control rows in the reward-weight, BC-regularization, repair-aware imitation, and observation-stress tables are internal controls from independent diagnostic runs. They should be compared within their own tables rather than treated as exact reproductions of the main full-run table.

## New supplemental files

- `reward_weight_sensitivity_table.csv` and `.tex`: compact manuscript table for reward-weight sensitivity.
- `reward_weight_sensitivity_metrics.csv`: seed-level and episode-level reward-weight sensitivity output.
- `bc_regularization_sensitivity_table.csv` and `.tex`: compact manuscript table for retained-BC-regularization sensitivity.
- `bc_regularization_sensitivity_metrics.csv`: seed-level and episode-level retained-BC-regularization sensitivity output.
- `repair_aware_imitation_table.csv` and `.tex`: compact manuscript table for post-shield repair imitation.
- `repair_aware_imitation_metrics.csv`: seed-level and episode-level repair-aware imitation output.
- `repair_aware_imitation_repair_metrics.csv`: repair-label collection and fine-tuning diagnostics.
- `observation_stress_table.csv` and `.tex`: compact manuscript table for noisy/delayed observation stress.
- `observation_stress_metrics.csv`: seed-level and episode-level observation-stress output.
- `shield_local_search_alignment_table.csv` and `.tex`: compact manuscript table for shield/local-search initialization and objective-alignment diagnostics.
- `shield_local_search_alignment_metrics.csv`: seed-level and episode-level output for the alignment diagnostic.
- `artifact_manifest.md`: map from manuscript table/figure claims to canonical artifacts and commands.
