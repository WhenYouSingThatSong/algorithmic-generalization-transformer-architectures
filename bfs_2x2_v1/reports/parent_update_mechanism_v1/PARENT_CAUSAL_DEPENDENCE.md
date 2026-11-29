# Parent causal dependence

Final evaluation: all six frozen C/D models, n32/n128,32 graph families per model/size. Parent-only alternative-valid versus wrong-distance replacement changes next-loop target logits in 12/12 settings (mean absolute difference>1e-5). These same-graph interventions hold Hidden, Reach, source and adjacency fixed.

| group   |   seed |   n |   mean_abs_logit_difference |   next_parent_differs |   graphs |
|:--------|-------:|----:|----------------------------:|----------------------:|---------:|
| C       |     42 |  32 |                      1.2836 |                    30 |       32 |
| C       |     42 | 128 |                      0.7091 |                    21 |       32 |
| C       |   1234 |  32 |                      0.7346 |                    18 |       32 |
| C       |   1234 | 128 |                      0.9641 |                    11 |       32 |
| C       |   2025 |  32 |                      0.8829 |                    31 |       32 |
| C       |   2025 | 128 |                      0.3984 |                    31 |       32 |
| D       |     42 |  32 |                      0.7833 |                     6 |       32 |
| D       |     42 | 128 |                      0.3884 |                     3 |       32 |
| D       |   1234 |  32 |                      0.4528 |                    14 |       32 |
| D       |   1234 | 128 |                      0.1724 |                    19 |       32 |
| D       |   2025 |  32 |                      0.4558 |                     6 |       32 |
| D       |   2025 | 128 |                      0.1744 |                    11 |       32 |

Normal feedback in ExperimentA is the common P0/H0 state with target Reach=1 for matching; it is a Reach-matched reference, not necessarily the untouched natural state. The untouched normal rollout is separately saved as ExperimentC condition=natural/policy=update and raw/*_baseline.npz condition0. Parent-only installs Pc but retains H0 and the identical matched Reach. Hidden-only retains P0 but installs Hc, a donor hidden produced by the same graph's computation4 after a condition-specific state3 Parent replacement and common target Reach=1. Matched replacement installs both Pc and Hc. **Hc is not a validated error representation and is not guaranteed to encode/support Pc**; compared with H0 it may include effects of the history's Reach matching as well as Parent replacement. Raw donor Parent IDs and perturbation norms are saved. Hidden-only recipient validity is measured from its actual P0, not borrowed from donor labels.

Parent has three explicit paths: diagonal into node/base/neighbors, p@base, and direct edge_bias. Parent Read ablation zeros the target p@base vector. Edge-parent ablation removes the direct Parent bias globally. All-parent ablation removes all three explicit Parent inputs globally. The diagonal branch is included in this joint ablation but is not separately isolated; its independent contribution is not measured. Available-feedback ablation additionally removes all hidden and both Reach input routes for computation5 only. Every ablation preserves adjacency, real graph degree, source and position. Static graph damage is therefore not used to claim Parent dependence. Global and target-only ablations have different scopes; their magnitudes are not directly comparable.

Read-only Hook and sham Hidden replacement match unmodified forward. All-parent and available-feedback ablations erase the computation5 Parent-condition logit difference on the same graph (validation tolerance1e-5). This does not erase historical Parent information encoded in Hidden under the all-parent-only ablation. Available-feedback is a joint P/Hidden/Reach intervention; its effect cannot be uniquely assigned to Hidden or Reach. Computation6–12 resumes ordinary feedback. Strong losses from zero replacements may reflect distribution shift, and do not establish correctness-specific processing.

Negative controls include valid↔valid and invalid↔invalid conditions, shuffled graph donors, equal-norm Hidden noise, identity sham and unchanged static graph tensors. Full results, all recipient states, target logits and donor identities are retained in raw/*_AB.npz. No global Error Vector, low-dimensional alignment or backbone update was trained.

## Hidden donor negative controls, final evaluation

| group   |   seed |   n | condition        | Parent_only_valid5   | Parent_only_valid12   | Matched_hidden_valid5   | Matched_hidden_valid12   | Shuffled_hidden_valid5   | Shuffled_hidden_valid12   | Equal_norm_noise_valid5   | Equal_norm_noise_valid12   |
|:--------|-------:|----:|:-----------------|:---------------------|:----------------------|:------------------------|:-------------------------|:-------------------------|:--------------------------|:--------------------------|:---------------------------|
| C       |     42 |  32 | alternative      | 32/32                | 31/32                 | 32/32                   | 31/32                    | 32/32                    | 31/32                     | 32/32                     | 31/32                      |
| C       |     42 |  32 | invalid_distance | 15/32                | 23/32                 | 15/32                   | 23/32                    | 14/32                    | 23/32                     | 15/32                     | 23/32                      |
| C       |     42 | 128 | alternative      | 32/32                | 32/32                 | 32/32                   | 32/32                    | 32/32                    | 32/32                     | 32/32                     | 32/32                      |
| C       |     42 | 128 | invalid_distance | 27/32                | 32/32                 | 27/32                   | 32/32                    | 28/32                    | 32/32                     | 27/32                     | 32/32                      |
| C       |   1234 |  32 | alternative      | 32/32                | 31/32                 | 32/32                   | 31/32                    | 32/32                    | 31/32                     | 32/32                     | 31/32                      |
| C       |   1234 |  32 | invalid_distance | 24/32                | 25/32                 | 24/32                   | 25/32                    | 24/32                    | 25/32                     | 24/32                     | 25/32                      |
| C       |   1234 | 128 | alternative      | 0/32                 | 10/32                 | 0/32                    | 15/32                    | 0/32                     | 15/32                     | 0/32                      | 9/32                       |
| C       |   1234 | 128 | invalid_distance | 0/32                 | 9/32                  | 0/32                    | 14/32                    | 0/32                     | 17/32                     | 0/32                      | 10/32                      |
| C       |   2025 |  32 | alternative      | 32/32                | 30/32                 | 32/32                   | 30/32                    | 32/32                    | 30/32                     | 32/32                     | 30/32                      |
| C       |   2025 |  32 | invalid_distance | 13/32                | 23/32                 | 13/32                   | 23/32                    | 13/32                    | 23/32                     | 13/32                     | 23/32                      |
| C       |   2025 | 128 | alternative      | 32/32                | 32/32                 | 32/32                   | 32/32                    | 32/32                    | 32/32                     | 32/32                     | 32/32                      |
| C       |   2025 | 128 | invalid_distance | 22/32                | 32/32                 | 22/32                   | 32/32                    | 22/32                    | 32/32                     | 22/32                     | 32/32                      |
| D       |     42 |  32 | alternative      | 32/32                | 25/32                 | 32/32                   | 26/32                    | 29/32                    | 26/32                     | 32/32                     | 25/32                      |
| D       |     42 |  32 | invalid_distance | 32/32                | 26/32                 | 32/32                   | 26/32                    | 29/32                    | 26/32                     | 32/32                     | 26/32                      |
| D       |     42 | 128 | alternative      | 32/32                | 32/32                 | 32/32                   | 32/32                    | 32/32                    | 32/32                     | 32/32                     | 32/32                      |
| D       |     42 | 128 | invalid_distance | 32/32                | 32/32                 | 32/32                   | 32/32                    | 32/32                    | 32/32                     | 32/32                     | 32/32                      |
| D       |   1234 |  32 | alternative      | 32/32                | 27/32                 | 32/32                   | 27/32                    | 29/32                    | 27/32                     | 32/32                     | 27/32                      |
| D       |   1234 |  32 | invalid_distance | 31/32                | 27/32                 | 31/32                   | 27/32                    | 29/32                    | 27/32                     | 31/32                     | 27/32                      |
| D       |   1234 | 128 | alternative      | 32/32                | 32/32                 | 32/32                   | 32/32                    | 32/32                    | 32/32                     | 32/32                     | 32/32                      |
| D       |   1234 | 128 | invalid_distance | 32/32                | 32/32                 | 32/32                   | 32/32                    | 32/32                    | 32/32                     | 32/32                     | 32/32                      |
| D       |   2025 |  32 | alternative      | 32/32                | 29/32                 | 32/32                   | 29/32                    | 32/32                    | 28/32                     | 32/32                     | 29/32                      |
| D       |   2025 |  32 | invalid_distance | 32/32                | 29/32                 | 32/32                   | 29/32                    | 31/32                    | 28/32                     | 32/32                     | 29/32                      |
| D       |   2025 | 128 | alternative      | 32/32                | 32/32                 | 32/32                   | 32/32                    | 32/32                    | 32/32                     | 32/32                     | 32/32                      |
| D       |   2025 | 128 | invalid_distance | 32/32                | 32/32                 | 32/32                   | 32/32                    | 32/32                    | 32/32                     | 32/32                     | 32/32                      |

Every fraction is actual joint-valid targets out of32. Parent is held at the same specified injected condition within each row; only the target Hidden donor/displacement changes. Equal-norm noise matches the matched donor displacement per graph; shuffled donors preserve neither graph identity nor displacement norm. These controls test donor specificity and generic perturbation explanations, without asserting an error code.

## Computation5 validity with wrong-distance donor, all seeds

| group   |   seed |   n | Parent_only   | Hidden_only   | Both   | Read_off   | Parent_bias_off   | All_Parent_off   | All_feedback_off   |
|:--------|-------:|----:|:--------------|:--------------|:-------|:-----------|:------------------|:-----------------|:-------------------|
| C       |     42 |  32 | 15/32         | 32/32         | 15/32  | 2/32       | 27/32             | 9/32             | 0/32               |
| C       |     42 | 128 | 27/32         | 23/32         | 27/32  | 7/32       | 31/32             | 6/32             | 2/32               |
| C       |   1234 |  32 | 24/32         | 32/32         | 24/32  | 26/32      | 30/32             | 27/32            | 2/32               |
| C       |   1234 | 128 | 0/32          | 0/32          | 0/32   | 0/32       | 0/32              | 0/32             | 3/32               |
| C       |   2025 |  32 | 13/32         | 32/32         | 13/32  | 3/32       | 25/32             | 6/32             | 5/32               |
| C       |   2025 | 128 | 22/32         | 32/32         | 22/32  | 1/32       | 32/32             | 8/32             | 0/32               |
| D       |     42 |  32 | 32/32         | 32/32         | 32/32  | 32/32      | 32/32             | 19/32            | 3/32               |
| D       |     42 | 128 | 32/32         | 32/32         | 32/32  | 32/32      | 32/32             | 15/32            | 3/32               |
| D       |   1234 |  32 | 31/32         | 32/32         | 31/32  | 29/32      | 31/32             | 20/32            | 12/32              |
| D       |   1234 | 128 | 32/32         | 32/32         | 32/32  | 32/32      | 32/32             | 23/32            | 9/32               |
| D       |   2025 |  32 | 32/32         | 32/32         | 32/32  | 32/32      | 32/32             | 27/32            | 15/32              |
| D       |   2025 | 128 | 32/32         | 32/32         | 32/32  | 32/32      | 32/32             | 32/32            | 11/32              |

Hidden-only retains natural P0, so its initial correctness differs from Parent-only; this column is not a dirty-recovery rate. All other primary rows use the specified wrong-distance Parent. Path effects are paired to that same Parent-only state, not to a donor label.
