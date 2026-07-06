# Cover Letter Draft

Dear Editor,

We submit the manuscript "Repair-Attribution Diagnostics for Warm-Started Graph MARL in Multi-Cell Spectrum Planning" for consideration in IEEE Open Journal of the Communications Society.

The manuscript studies collaborative spectrum planning as a graph-constrained multi-agent control problem, with a deliberate focus on attribution rather than broad algorithmic superiority. Shielded learned controllers can obtain strong executed performance while hiding whether the final behavior comes from the raw policy, runtime repair, or a search-like repair mechanism. To address this issue, the paper introduces a repair-attribution diagnostic protocol covering raw policy quality, repair dependence, repair utility impact, optimizer agreement, and controller decision cost.

MAPPO-GAT-BC+Shield is used as a diagnostic test vehicle rather than as a claimed replacement for classical optimization. The evidence package includes 10-seed full-run comparisons, raw-versus-shielded decomposition, utility-level repair attribution, teacher ablations, classical baselines including interference local search, runtime scaling, shield sensitivity, reward-weight sensitivity, BC-regularization sensitivity, repair-aware imitation, observation-stress diagnostics, topology transfer, and load sensitivity. The manuscript explicitly reports negative and mixed findings: interference local search remains the strongest violation baseline, the default shield dominates end-to-end decision time, reward-weight changes do not alter behavior under the current BC-regularized budget, and topology transfer weakens outside the training scale.

We believe this framing is useful for OJ-COMS because it provides a reproducible way to evaluate shielded learning claims in communication-system control. The paper does not claim O-RAN deployment readiness, E2SM compliance, latency advantage, or 6G generalization. O-RAN is used only as an xApp-level simulation abstraction; all experiments use synthetic simulator data. A supplemental review package maps each manuscript table and figure to the corresponding CSV artifact and regeneration command.

Thank you for considering our submission.

Sincerely,

The authors
