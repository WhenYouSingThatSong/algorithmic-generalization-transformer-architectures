# Recalculation versus detection

| group   |   seed |   n | intervention             | recipient        |   numerator |   denominator |   baseline_numerator |   paired_difference |
|:--------|-------:|----:|:-------------------------|:-----------------|------------:|--------------:|---------------------:|--------------------:|
| C       |     42 |  32 | parent_read_off_L5       | canonical        |      8.0000 |             8 |               8.0000 |              0.0000 |
| C       |     42 |  32 | all_parent_routes_off_L5 | canonical        |      2.0000 |             8 |               8.0000 |             -0.7500 |
| C       |     42 |  32 | hidden_feedback_off_L5   | canonical        |      8.0000 |             8 |               8.0000 |              0.0000 |
| C       |     42 |  32 | parent_read_off_L5       | invalid_distance |      0.0000 |             8 |               3.0000 |             -0.3750 |
| C       |     42 |  32 | all_parent_routes_off_L5 | invalid_distance |      2.0000 |             8 |               3.0000 |             -0.1250 |
| C       |     42 |  32 | hidden_feedback_off_L5   | invalid_distance |      2.0000 |             8 |               3.0000 |             -0.1250 |
| C       |     42 | 128 | parent_read_off_L5       | canonical        |      8.0000 |             8 |               8.0000 |              0.0000 |
| C       |     42 | 128 | all_parent_routes_off_L5 | canonical        |      1.0000 |             8 |               8.0000 |             -0.8750 |
| C       |     42 | 128 | hidden_feedback_off_L5   | canonical        |      8.0000 |             8 |               8.0000 |              0.0000 |
| C       |     42 | 128 | parent_read_off_L5       | invalid_distance |      2.0000 |             8 |               4.0000 |             -0.2500 |
| C       |     42 | 128 | all_parent_routes_off_L5 | invalid_distance |      1.0000 |             8 |               4.0000 |             -0.3750 |
| C       |     42 | 128 | hidden_feedback_off_L5   | invalid_distance |      3.0000 |             8 |               4.0000 |             -0.1250 |
| C       |   1234 |  32 | parent_read_off_L5       | canonical        |      8.0000 |             8 |               8.0000 |              0.0000 |
| C       |   1234 |  32 | all_parent_routes_off_L5 | canonical        |      7.0000 |             8 |               8.0000 |             -0.1250 |
| C       |   1234 |  32 | hidden_feedback_off_L5   | canonical        |      8.0000 |             8 |               8.0000 |              0.0000 |
| C       |   1234 |  32 | parent_read_off_L5       | invalid_distance |      7.0000 |             8 |               6.0000 |              0.1250 |
| C       |   1234 |  32 | all_parent_routes_off_L5 | invalid_distance |      7.0000 |             8 |               6.0000 |              0.1250 |
| C       |   1234 |  32 | hidden_feedback_off_L5   | invalid_distance |      6.0000 |             8 |               6.0000 |              0.0000 |
| C       |   1234 | 128 | parent_read_off_L5       | canonical        |      0.0000 |             8 |               0.0000 |              0.0000 |
| C       |   1234 | 128 | all_parent_routes_off_L5 | canonical        |      0.0000 |             8 |               0.0000 |              0.0000 |
| C       |   1234 | 128 | hidden_feedback_off_L5   | canonical        |      0.0000 |             8 |               0.0000 |              0.0000 |
| C       |   1234 | 128 | parent_read_off_L5       | invalid_distance |      0.0000 |             8 |               0.0000 |              0.0000 |
| C       |   1234 | 128 | all_parent_routes_off_L5 | invalid_distance |      0.0000 |             8 |               0.0000 |              0.0000 |
| C       |   1234 | 128 | hidden_feedback_off_L5   | invalid_distance |      0.0000 |             8 |               0.0000 |              0.0000 |
| C       |   2025 |  32 | parent_read_off_L5       | canonical        |      8.0000 |             8 |               8.0000 |              0.0000 |
| C       |   2025 |  32 | all_parent_routes_off_L5 | canonical        |      3.0000 |             8 |               8.0000 |             -0.6250 |
| C       |   2025 |  32 | hidden_feedback_off_L5   | canonical        |      8.0000 |             8 |               8.0000 |              0.0000 |
| C       |   2025 |  32 | parent_read_off_L5       | invalid_distance |      0.0000 |             8 |               4.0000 |             -0.5000 |
| C       |   2025 |  32 | all_parent_routes_off_L5 | invalid_distance |      3.0000 |             8 |               4.0000 |             -0.1250 |
| C       |   2025 |  32 | hidden_feedback_off_L5   | invalid_distance |      2.0000 |             8 |               4.0000 |             -0.2500 |
| C       |   2025 | 128 | parent_read_off_L5       | canonical        |      8.0000 |             8 |               8.0000 |              0.0000 |
| C       |   2025 | 128 | all_parent_routes_off_L5 | canonical        |      2.0000 |             8 |               8.0000 |             -0.7500 |
| C       |   2025 | 128 | hidden_feedback_off_L5   | canonical        |      8.0000 |             8 |               8.0000 |              0.0000 |
| C       |   2025 | 128 | parent_read_off_L5       | invalid_distance |      0.0000 |             8 |               2.0000 |             -0.2500 |
| C       |   2025 | 128 | all_parent_routes_off_L5 | invalid_distance |      2.0000 |             8 |               2.0000 |              0.0000 |
| C       |   2025 | 128 | hidden_feedback_off_L5   | invalid_distance |      2.0000 |             8 |               2.0000 |              0.0000 |
| D       |     42 |  32 | parent_read_off_L5       | canonical        |      8.0000 |             8 |               8.0000 |              0.0000 |
| D       |     42 |  32 | all_parent_routes_off_L5 | canonical        |      5.0000 |             8 |               8.0000 |             -0.3750 |
| D       |     42 |  32 | hidden_feedback_off_L5   | canonical        |      8.0000 |             8 |               8.0000 |              0.0000 |
| D       |     42 |  32 | parent_read_off_L5       | invalid_distance |      8.0000 |             8 |               8.0000 |              0.0000 |
| D       |     42 |  32 | all_parent_routes_off_L5 | invalid_distance |      5.0000 |             8 |               8.0000 |             -0.3750 |
| D       |     42 |  32 | hidden_feedback_off_L5   | invalid_distance |      7.0000 |             8 |               8.0000 |             -0.1250 |
| D       |     42 | 128 | parent_read_off_L5       | canonical        |      8.0000 |             8 |               8.0000 |              0.0000 |
| D       |     42 | 128 | all_parent_routes_off_L5 | canonical        |      5.0000 |             8 |               8.0000 |             -0.3750 |
| D       |     42 | 128 | hidden_feedback_off_L5   | canonical        |      8.0000 |             8 |               8.0000 |              0.0000 |
| D       |     42 | 128 | parent_read_off_L5       | invalid_distance |      8.0000 |             8 |               8.0000 |              0.0000 |
| D       |     42 | 128 | all_parent_routes_off_L5 | invalid_distance |      5.0000 |             8 |               8.0000 |             -0.3750 |
| D       |     42 | 128 | hidden_feedback_off_L5   | invalid_distance |      8.0000 |             8 |               8.0000 |              0.0000 |
| D       |   1234 |  32 | parent_read_off_L5       | canonical        |      8.0000 |             8 |               8.0000 |              0.0000 |
| D       |   1234 |  32 | all_parent_routes_off_L5 | canonical        |      4.0000 |             8 |               8.0000 |             -0.5000 |
| D       |   1234 |  32 | hidden_feedback_off_L5   | canonical        |      8.0000 |             8 |               8.0000 |              0.0000 |
| D       |   1234 |  32 | parent_read_off_L5       | invalid_distance |      8.0000 |             8 |               8.0000 |              0.0000 |
| D       |   1234 |  32 | all_parent_routes_off_L5 | invalid_distance |      4.0000 |             8 |               8.0000 |             -0.5000 |
| D       |   1234 |  32 | hidden_feedback_off_L5   | invalid_distance |      8.0000 |             8 |               8.0000 |              0.0000 |
| D       |   1234 | 128 | parent_read_off_L5       | canonical        |      8.0000 |             8 |               8.0000 |              0.0000 |
| D       |   1234 | 128 | all_parent_routes_off_L5 | canonical        |      4.0000 |             8 |               8.0000 |             -0.5000 |
| D       |   1234 | 128 | hidden_feedback_off_L5   | canonical        |      8.0000 |             8 |               8.0000 |              0.0000 |
| D       |   1234 | 128 | parent_read_off_L5       | invalid_distance |      8.0000 |             8 |               8.0000 |              0.0000 |
| D       |   1234 | 128 | all_parent_routes_off_L5 | invalid_distance |      4.0000 |             8 |               8.0000 |             -0.5000 |
| D       |   1234 | 128 | hidden_feedback_off_L5   | invalid_distance |      8.0000 |             8 |               8.0000 |              0.0000 |
| D       |   2025 |  32 | parent_read_off_L5       | canonical        |      8.0000 |             8 |               8.0000 |              0.0000 |
| D       |   2025 |  32 | all_parent_routes_off_L5 | canonical        |      7.0000 |             8 |               8.0000 |             -0.1250 |
| D       |   2025 |  32 | hidden_feedback_off_L5   | canonical        |      8.0000 |             8 |               8.0000 |              0.0000 |
| D       |   2025 |  32 | parent_read_off_L5       | invalid_distance |      8.0000 |             8 |               8.0000 |              0.0000 |
| D       |   2025 |  32 | all_parent_routes_off_L5 | invalid_distance |      7.0000 |             8 |               8.0000 |             -0.1250 |
| D       |   2025 |  32 | hidden_feedback_off_L5   | invalid_distance |      8.0000 |             8 |               8.0000 |              0.0000 |
| D       |   2025 | 128 | parent_read_off_L5       | canonical        |      8.0000 |             8 |               8.0000 |              0.0000 |
| D       |   2025 | 128 | all_parent_routes_off_L5 | canonical        |      8.0000 |             8 |               8.0000 |              0.0000 |
| D       |   2025 | 128 | hidden_feedback_off_L5   | canonical        |      8.0000 |             8 |               8.0000 |              0.0000 |
| D       |   2025 | 128 | parent_read_off_L5       | invalid_distance |      8.0000 |             8 |               8.0000 |              0.0000 |
| D       |   2025 | 128 | all_parent_routes_off_L5 | invalid_distance |      8.0000 |             8 |               8.0000 |              0.0000 |
| D       |   2025 | 128 | hidden_feedback_off_L5   | invalid_distance |      8.0000 |             8 |               8.0000 |              0.0000 |

These are graph-paired computation5 effects from eight fixed evaluation graphs/model/size; full Loop5–12 counts and graph-level bootstrap intervals are in PATH_PATCHING_RESULTS.csv. The raw logits before/after interventions are saved. Site effects show sensitivity to supplied state; they do not isolate correctness. Complete explicit Parent ablation is global, single-computation, and zero replacement is out of distribution. Hidden history and Reach remain. p@base-only effects must not be described as deletion of all Parent information.

STATE_VALIDITY_INTERACTIONS.csv gives dirty-effect minus clean-effect for validity and Parent-change outcomes. Even a nonzero interaction can arise from different Parent IDs/answer compatibility; its causal variable is not uniquely semantic correctness. Legal-alternative and invalid→invalid swaps, shuffled donors, equal-norm random vectors and wrong-position interventions are in INTERCHANGE_RESULTS.csv. Receiver-clamped path experiments and identity restoration controls are described in CAUSAL_VARIABLE_CONTROLS.md.

H1 repeated computation remains viable: every loop executes the transformer, and new correct answers may be obtained without evaluating an abstract error flag. H2 state-dependent updating is supported wherever matched Parent/hidden manipulations alter logits or outcomes. H3 error-aware selective updating is not established: whole-vector patches can transport the answer itself; structured semantic counterfactuals necessarily change Parent identity or graph input. These mechanisms need not be mutually exclusive.

## A directly auditable, unconditional carry-over route

| group   |   seed |   adj_weight |   self_weight |   previous_parent_weight |     bias |
|:--------|-------:|-------------:|--------------:|-------------------------:|---------:|
| C       |     42 |      32.5803 |        3.0145 |                   9.4433 | -38.8537 |
| C       |   1234 |      30.6549 |        2.4458 |                   8.6163 | -38.4534 |
| C       |   2025 |      35.4403 |        3.8805 |                  10.1474 | -36.7741 |
| D       |     42 |      30.1320 |        4.6460 |                   4.7820 | -36.7959 |
| D       |   1234 |      30.8103 |        5.0749 |                   4.7868 | -36.8150 |
| D       |   2025 |      29.8511 |        5.0607 |                   4.8004 | -37.8713 |

The edge_bias contribution is exactly w_adj×adj + w_self×identity + w_parent×previous_parent + bias. Its previous-parent coefficient is fixed and positive, irrespective of semantic validity. C coefficients are about8.62–10.15; D about4.78–4.80. With a matched .9 row, the nominated Parent receives a direct preference over other entries. This provides an explicit state-dependence mechanism without an error flag. Coefficient sizes alone do not determine total logits because q/k terms can oppose them, and do not exclude error-related processing elsewhere. The common bias adds the same scalar to each candidate and cancels under softmax.

## Prespecified layer1 interchange against controls, all seeds

| group   |   seed |   n | intervention                                |   numerator |   denominator |   baseline_numerator |   paired_difference |   bootstrap_lo |   bootstrap_hi |
|:--------|-------:|----:|:--------------------------------------------|------------:|--------------:|---------------------:|--------------------:|---------------:|---------------:|
| C       |     42 |  32 | layer_1_L5_canonical_to_invalid_distance    |      6.0000 |             8 |               6.0000 |              0.0000 |         0.0000 |         0.0000 |
| C       |     42 |  32 | layer_1_L5_equal_norm_random_from_canonical |      6.0000 |             8 |               6.0000 |              0.0000 |         0.0000 |         0.0000 |
| C       |     42 |  32 | layer_1_L5_shuffled_donor_from_canonical    |      6.0000 |             8 |               6.0000 |              0.0000 |         0.0000 |         0.0000 |
| C       |     42 | 128 | layer_1_L5_canonical_to_invalid_distance    |      8.0000 |             8 |               8.0000 |              0.0000 |         0.0000 |         0.0000 |
| C       |     42 | 128 | layer_1_L5_equal_norm_random_from_canonical |      8.0000 |             8 |               8.0000 |              0.0000 |         0.0000 |         0.0000 |
| C       |     42 | 128 | layer_1_L5_shuffled_donor_from_canonical    |      8.0000 |             8 |               8.0000 |              0.0000 |         0.0000 |         0.0000 |
| C       |   1234 |  32 | layer_1_L5_canonical_to_invalid_distance    |      6.0000 |             8 |               6.0000 |              0.0000 |         0.0000 |         0.0000 |
| C       |   1234 |  32 | layer_1_L5_equal_norm_random_from_canonical |      6.0000 |             8 |               6.0000 |              0.0000 |         0.0000 |         0.0000 |
| C       |   1234 |  32 | layer_1_L5_shuffled_donor_from_canonical    |      6.0000 |             8 |               6.0000 |              0.0000 |         0.0000 |         0.0000 |
| C       |   1234 | 128 | layer_1_L5_canonical_to_invalid_distance    |      2.0000 |             8 |               2.0000 |              0.0000 |         0.0000 |         0.0000 |
| C       |   1234 | 128 | layer_1_L5_equal_norm_random_from_canonical |      2.0000 |             8 |               2.0000 |              0.0000 |         0.0000 |         0.0000 |
| C       |   1234 | 128 | layer_1_L5_shuffled_donor_from_canonical    |      3.0000 |             8 |               2.0000 |              0.1250 |         0.0000 |         0.3750 |
| C       |   2025 |  32 | layer_1_L5_canonical_to_invalid_distance    |      6.0000 |             8 |               6.0000 |              0.0000 |         0.0000 |         0.0000 |
| C       |   2025 |  32 | layer_1_L5_equal_norm_random_from_canonical |      6.0000 |             8 |               6.0000 |              0.0000 |         0.0000 |         0.0000 |
| C       |   2025 |  32 | layer_1_L5_shuffled_donor_from_canonical    |      6.0000 |             8 |               6.0000 |              0.0000 |         0.0000 |         0.0000 |
| C       |   2025 | 128 | layer_1_L5_canonical_to_invalid_distance    |      8.0000 |             8 |               8.0000 |              0.0000 |         0.0000 |         0.0000 |
| C       |   2025 | 128 | layer_1_L5_equal_norm_random_from_canonical |      8.0000 |             8 |               8.0000 |              0.0000 |         0.0000 |         0.0000 |
| C       |   2025 | 128 | layer_1_L5_shuffled_donor_from_canonical    |      8.0000 |             8 |               8.0000 |              0.0000 |         0.0000 |         0.0000 |
| D       |     42 |  32 | layer_1_L5_canonical_to_invalid_distance    |      8.0000 |             8 |               6.0000 |              0.2500 |         0.0000 |         0.6250 |
| D       |     42 |  32 | layer_1_L5_equal_norm_random_from_canonical |      7.0000 |             8 |               6.0000 |              0.1250 |         0.0000 |         0.3750 |
| D       |     42 |  32 | layer_1_L5_shuffled_donor_from_canonical    |      6.0000 |             8 |               6.0000 |              0.0000 |         0.0000 |         0.0000 |
| D       |     42 | 128 | layer_1_L5_canonical_to_invalid_distance    |      8.0000 |             8 |               8.0000 |              0.0000 |         0.0000 |         0.0000 |
| D       |     42 | 128 | layer_1_L5_equal_norm_random_from_canonical |      8.0000 |             8 |               8.0000 |              0.0000 |         0.0000 |         0.0000 |
| D       |     42 | 128 | layer_1_L5_shuffled_donor_from_canonical    |      8.0000 |             8 |               8.0000 |              0.0000 |         0.0000 |         0.0000 |
| D       |   1234 |  32 | layer_1_L5_canonical_to_invalid_distance    |      8.0000 |             8 |               8.0000 |              0.0000 |         0.0000 |         0.0000 |
| D       |   1234 |  32 | layer_1_L5_equal_norm_random_from_canonical |      8.0000 |             8 |               8.0000 |              0.0000 |         0.0000 |         0.0000 |
| D       |   1234 |  32 | layer_1_L5_shuffled_donor_from_canonical    |      8.0000 |             8 |               8.0000 |              0.0000 |         0.0000 |         0.0000 |
| D       |   1234 | 128 | layer_1_L5_canonical_to_invalid_distance    |      8.0000 |             8 |               8.0000 |              0.0000 |         0.0000 |         0.0000 |
| D       |   1234 | 128 | layer_1_L5_equal_norm_random_from_canonical |      8.0000 |             8 |               8.0000 |              0.0000 |         0.0000 |         0.0000 |
| D       |   1234 | 128 | layer_1_L5_shuffled_donor_from_canonical    |      8.0000 |             8 |               8.0000 |              0.0000 |         0.0000 |         0.0000 |
| D       |   2025 |  32 | layer_1_L5_canonical_to_invalid_distance    |      8.0000 |             8 |               8.0000 |              0.0000 |         0.0000 |         0.0000 |
| D       |   2025 |  32 | layer_1_L5_equal_norm_random_from_canonical |      8.0000 |             8 |               8.0000 |              0.0000 |         0.0000 |         0.0000 |
| D       |   2025 |  32 | layer_1_L5_shuffled_donor_from_canonical    |      8.0000 |             8 |               8.0000 |              0.0000 |         0.0000 |         0.0000 |
| D       |   2025 | 128 | layer_1_L5_canonical_to_invalid_distance    |      8.0000 |             8 |               8.0000 |              0.0000 |         0.0000 |         0.0000 |
| D       |   2025 | 128 | layer_1_L5_equal_norm_random_from_canonical |      8.0000 |             8 |               8.0000 |              0.0000 |         0.0000 |         0.0000 |
| D       |   2025 | 128 | layer_1_L5_shuffled_donor_from_canonical    |      8.0000 |             8 |               8.0000 |              0.0000 |         0.0000 |         0.0000 |

D seed42 n32 improves from6/8 to8/8 with clean layer1 replacement, but the matched random displacement also reaches7/8. The gain is not reproduced as a broad endpoint improvement across seeds/sizes, and graph-bootstrap intervals are wide. C seed1234 n128 improves under a shuffled donor. These results support caution about answer transport and nonspecific perturbation, not a correctness-specific causal direction. All other sites, negative donors, recipients and loops remain in INTERCHANGE_RESULTS.csv.
