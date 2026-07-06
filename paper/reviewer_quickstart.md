# Reviewer Quickstart

This package is organized so the main numerical claims can be traced from the manuscript to CSV artifacts and regeneration commands.

## Manuscript Build

From `paper/latex`:

```powershell
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
```

The manuscript uses generated artifacts from `paper/revision_artifacts/`.

## Artifact Map

Start with:

- `paper/revision_artifacts/README.md`
- `paper/revision_artifacts/artifact_manifest.md`

The manifest maps each table or figure to its source CSV and command.

## Main Regeneration Command

From the repository root:

```powershell
python -m src.experiments.revision_analysis --output-dir paper/revision_artifacts
```

This command rebuilds the tables and figures from existing experiment outputs.

## Heavy 10-Seed Diagnostics

These commands retrain or reevaluate controllers and are intentionally slower than the artifact-generation pass:

```powershell
python -m src.experiments.reward_weight_sensitivity_experiment --output-dir outputs/reward_weight_sensitivity_v1
python -m src.experiments.bc_regularization_sensitivity_experiment --output-dir outputs/bc_regularization_sensitivity_v1
python -m src.experiments.repair_aware_imitation_experiment --output-dir outputs/repair_aware_imitation_v1
python -m src.experiments.observation_stress_experiment --output-dir outputs/observation_stress_v1
```

For quick smoke checks:

```powershell
python -m src.experiments.reward_weight_sensitivity_experiment --seeds 42 --train-episodes 1 --eval-episodes 1 --output-dir outputs/smoke_reward_weight
python -m src.experiments.bc_regularization_sensitivity_experiment --seeds 42 --train-episodes 1 --bc-pretrain-episodes 1 --eval-episodes 1 --output-dir outputs/smoke_bc_regularization
python -m src.experiments.repair_aware_imitation_experiment --seeds 42 --train-episodes 1 --bc-pretrain-episodes 1 --repair-episodes 1 --repair-epochs 1 --eval-episodes 1 --output-dir outputs/smoke_repair_aware_imitation
python -m src.experiments.observation_stress_experiment --seeds 42 --train-episodes 1 --eval-episodes 1 --output-dir outputs/smoke_observation_stress
```

## Interpretation Notes

The sensitivity-table control rows are internal controls from their own independent protocols. They should be compared within each diagnostic table, not treated as exact reruns of the main full-run table.

The repair-aware imitation experiment is a pilot that distills shield-repaired actions back into the actor. Its role is diagnostic: it tests whether the negative reward/BC sensitivity findings can be addressed by imitating the deployed repaired behavior.

All data are synthetic simulator outputs. The O-RAN language in the manuscript is an xApp-level abstraction and not a protocol-compliance or deployment claim.
