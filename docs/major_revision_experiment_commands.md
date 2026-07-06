# Major Revision Experiment Commands

The full RL v2 comparison has been completed in `outputs/major_revision_v2`. The teacher ablation has been completed in `outputs/teacher_ablation_v1`, the teacher sanity diagnostic has been completed in `outputs/teacher_diagnostics_v1`, the shield-sensitivity grid has been completed in `outputs/shield_sensitivity_v1`, the shield/local-search alignment diagnostic has been completed in `outputs/shield_local_search_alignment_v1`, the train-on-7 topology transfer protocol has been completed in `outputs/generalization_cells_full_v1`, and the full load protocol has been completed in `outputs/load_sensitivity_full_v1`. Teacher ablation shows no material benefit from replacing the Greedy SINR BC teacher with local-search or mixed teachers, and the sanity diagnostic shows only mild teacher-action disagreement and nearly identical BC-only shielded performance across teacher choices. Shield sensitivity improves the best violation setting from 0.0832 to 0.0819, but no tested setting reaches 0.080 or matches local search. The alignment diagnostic shows that actor initialization barely changes local search relative to previous-assignment initialization, and objective-aligned local search remains a strong per-slot reference. Topology transfer is useful through mid-scale graphs but becomes fragile at larger unseen scales. Load sensitivity supports low correction dependence and favorable backlog, but not uniform dominance over local search. Future long experiments should still be started manually by the user.

The main comparison uses 10 seeds, 100 training episodes, 20 BC pretraining episodes, and 20 evaluation episodes per seed. The comparison script flushes `evaluation_metrics.csv`, `training_metrics.csv`, and `summary.csv` after each completed baseline method or RL seed, so interrupted future runs preserve completed results.

## Main RL v2 command

Use this command to reproduce the completed full-run result or to rerun it into a new output directory:

```powershell
python -m src.experiments.compare_algorithms `
  --methods random random_shielded static_reuse greedy_sinr dsatur_coloring interference_local_search independent_dqn independent_dqn_shielded independent_ppo independent_ppo_shielded mappo_gat mappo_gat_shielded mappo_gat_bc mappo_gat_bc_shielded `
  --seeds 42 43 44 45 46 47 48 49 50 51 `
  --train-episodes 100 `
  --eval-episodes 20 `
  --episode-length 80 `
  --bc-pretrain-episodes 20 `
  --bc-regularization-coef 1.0 `
  --device cuda `
  --output-dir outputs/major_revision_v2
```

## Completed baseline outputs

The standalone 10-seed classical baseline check is retained in:

```text
outputs/baseline_revision_v2
```

The full-run output in `outputs/major_revision_v2` is now the primary source for the paper. It includes Random, Random+Shield, Static reuse, Greedy SINR, DSATUR coloring, interference local search, Independent DQN, Independent PPO, MAPPO-GAT, MAPPO-GAT-BC, and shielded RL variants.

## Regenerate revision artifacts

After any new main, teacher, shield-sensitivity, topology, or load comparison finishes, regenerate the tables and figures:

```powershell
python -m src.experiments.revision_analysis `
  --main-dir outputs/major_revision_v2 `
  --generalization-dir outputs/generalization_cells_full_v1 `
  --load-dir outputs/load_sensitivity_full_v1 `
  --teacher-dir outputs/teacher_ablation_v1 `
  --shield-sensitivity-dir outputs/shield_sensitivity_v1 `
  --teacher-diagnostics-dir outputs/teacher_diagnostics_v1 `
  --shield-local-search-alignment-dir outputs/shield_local_search_alignment_v1 `
  --output-dir paper/revision_artifacts
```

Then rebuild the paper from `paper/latex`.

## Completed teacher ablation

The completed teacher ablation can be reproduced with:

```powershell
python -m src.experiments.teacher_ablation_experiment `
  --seeds 42 43 44 45 46 47 48 49 50 51 `
  --train-episodes 100 `
  --eval-episodes 20 `
  --episode-length 80 `
  --bc-pretrain-episodes 20 `
  --bc-regularization-coef 1.0 `
  --device cuda `
  --output-dir outputs/teacher_ablation_v1
```

## Teacher sanity diagnostic

The completed teacher sanity diagnostic can be reproduced with:

```powershell
python -m src.experiments.teacher_diagnostic_experiment `
  --seeds 42 43 44 45 46 47 48 49 50 51 `
  --sample-episodes 20 `
  --bc-pretrain-episodes 20 `
  --eval-episodes 20 `
  --episode-length 80 `
  --device cuda `
  --output-dir outputs/teacher_diagnostics_v1
```

It writes `teacher_action_disagreement.csv`, `bc_imitation_accuracy.csv`, `bc_prefinetune_eval.csv`, and `teacher_diagnostics_summary.csv`. After it completes, rerun the revision-artifact command above.

## Completed shield sensitivity

The completed shield-sensitivity run can be reproduced with:

```powershell
python -m src.experiments.shield_sensitivity_experiment `
  --seeds 42 43 44 45 46 47 48 49 50 51 `
  --train-episodes 100 `
  --eval-episodes 20 `
  --episode-length 80 `
  --bc-pretrain-episodes 20 `
  --bc-regularization-coef 1.0 `
  --bc-teacher greedy_sinr `
  --device cuda `
  --output-dir outputs/shield_sensitivity_v1
```

## Completed shield/local-search alignment diagnostic

The completed shield/local-search initialization and objective-alignment diagnostic can be reproduced with:

```powershell
python -m src.experiments.shield_local_search_alignment_experiment `
  --seeds 42 43 44 45 46 47 48 49 50 51 `
  --train-episodes 100 `
  --eval-episodes 20 `
  --episode-length 80 `
  --bc-pretrain-episodes 20 `
  --bc-regularization-coef 1.0 `
  --output-dir outputs/shield_local_search_alignment_v1
```

It writes `alignment_table.csv`, `alignment_table.tex`, `evaluation_metrics.csv`, `summary.csv`, and `training_metrics.csv`. After it completes, rerun the revision-artifact command above.

## Completed topology full protocol

The completed topology transfer protocol can be reproduced with:

```powershell
python -m src.experiments.generalization_experiment `
  --seeds 42 43 44 45 46 47 48 49 50 51 `
  --eval-num-cells 5 7 9 11 13 15 `
  --train-episodes 100 `
  --eval-episodes 20 `
  --episode-length 80 `
  --bc-pretrain-episodes 20 `
  --bc-regularization-coef 1.0 `
  --bc-teacher greedy_sinr `
  --device cuda `
  --output-dir outputs/generalization_cells_full_v1
```

## Completed load full protocol

The completed load-sensitivity protocol can be reproduced with:

```powershell
python -m src.experiments.load_sensitivity_experiment `
  --seeds 42 43 44 45 46 47 48 49 50 51 `
  --eval-arrival-lambdas 3 6 9 12 `
  --train-episodes 100 `
  --eval-episodes 20 `
  --episode-length 80 `
  --bc-pretrain-episodes 20 `
  --bc-regularization-coef 1.0 `
  --bc-teacher greedy_sinr `
  --device cuda `
  --output-dir outputs/load_sensitivity_full_v1
```
