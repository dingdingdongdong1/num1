# Updated Manuscript Snapshot

Canonical manuscript file: `paper/latex/main.tex`

Compiled PDF: `paper/latex/main.pdf`

Current evidence base:

- Main full run: `outputs/major_revision_v2`
- Teacher ablation: `outputs/teacher_ablation_v1`
- Shield sensitivity: `outputs/shield_sensitivity_v1`
- Revision statistics and figures: `paper/revision_artifacts`
- Topology transfer: `outputs/generalization_cells_full_v1`
- Load sensitivity: `outputs/load_sensitivity_full_v1`

## Current Positioning

The manuscript is now framed as:

**A Warm-Started Graph MARL Framework with Safety-Shield Diagnostics for Multi-Cell Spectrum Planning**

The paper no longer claims broad O-RAN deployment readiness or universal 6G generalization. The defensible contribution is a warm-started graph MARL framework with deterministic safety-shield diagnostics.

## Main Full-Run Result

The completed full run uses 10 random seeds, 100 training episodes, 20 behavior-cloning pretraining episodes, 20 evaluation episodes per seed, and 80 slots per episode.

| Method | Sum rate (Mbps) | Interference violation | Shield correction |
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

## Interpretation

MAPPO-GAT-BC+Shield improves sum rate over Greedy SINR, Random+Shield, and MAPPO-GAT+Shield in the 10-seed full run. It also has much lower shield correction than other shielded RL methods, supporting the low-shield-dependency claim.

Teacher ablation does not show a meaningful benefit from replacing the Greedy SINR BC teacher with a local-search or mixed teacher. The local-search teacher changes the shielded result only from 66.105 Mbps / 0.083 violation to 66.110 Mbps / 0.083 violation, so this is reported as a negative diagnostic.

Shield sensitivity improves the best violation setting to 66.225 Mbps and 0.0819 interference violation with about 0.123 correction rate. This moves toward local search but still does not reach the 0.080 target or local search's 0.075 violation rate.

Full topology transfer trains on 7 cells and evaluates the same policy on 5, 7, 9, 11, 13, and 15 cells. MAPPO-GAT-BC+Shield has the lowest interference violation among the compared methods for 5, 7, 9, and 11 cells, but correction rate rises beyond the training scale and the 13/15-cell cases do not support a strong topology-generalization claim.

Full load sensitivity evaluates arrival rates 3, 6, 9, and 12 after training at lambda=6. MAPPO-GAT-BC+Shield has the best sum rate at lambda=3 and lambda=9, keeps correction rate between 0.113 and 0.136, and has favorable backlog, but local search remains stronger at lambda=6 and lambda=12.

Interference local search remains stronger on interference violation. The manuscript therefore keeps the diagnostic-framework framing rather than claiming universal superiority over classical optimization.
