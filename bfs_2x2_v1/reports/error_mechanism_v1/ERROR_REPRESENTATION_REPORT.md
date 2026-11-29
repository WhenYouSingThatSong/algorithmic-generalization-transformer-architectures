# Error representation: controlled decoding

| group   |   seed |   n | site    |   baseline_auroc |   combined_auroc |   incremental_auroc |   bootstrap_lo |   bootstrap_hi |
|:--------|-------:|----:|:--------|-----------------:|-----------------:|--------------------:|---------------:|---------------:|
| C       |     42 |  32 | layer_1 |           0.7298 |           0.7260 |             -0.0038 |        -0.0180 |         0.0090 |
| C       |     42 | 128 | layer_1 |           0.6449 |           0.6378 |             -0.0071 |        -0.0266 |         0.0105 |
| C       |   1234 |  32 | layer_1 |           0.7298 |           0.7164 |             -0.0134 |        -0.0230 |        -0.0034 |
| C       |   1234 | 128 | layer_1 |           0.6020 |           0.5992 |             -0.0028 |        -0.0139 |         0.0079 |
| C       |   2025 |  32 | layer_1 |           0.7298 |           0.7285 |             -0.0012 |        -0.0132 |         0.0105 |
| C       |   2025 | 128 | layer_1 |           0.6549 |           0.6613 |              0.0063 |        -0.0038 |         0.0160 |
| D       |     42 |  32 | layer_1 |           0.7297 |           0.7265 |             -0.0033 |        -0.0125 |         0.0063 |
| D       |     42 | 128 | layer_1 |           0.6447 |           0.6397 |             -0.0050 |        -0.0146 |         0.0058 |
| D       |   1234 |  32 | layer_1 |           0.7299 |           0.7202 |             -0.0097 |        -0.0207 |         0.0004 |
| D       |   1234 | 128 | layer_1 |           0.7106 |           0.6941 |             -0.0165 |        -0.0362 |         0.0047 |
| D       |   2025 |  32 | layer_1 |           0.7299 |           0.7166 |             -0.0133 |        -0.0202 |        -0.0057 |
| D       |   2025 | 128 | layer_1 |           0.6986 |           0.6813 |             -0.0173 |        -0.0332 |        -0.0024 |

Each row uses 128 held-out graph families, six non-pending variants/graph. The selected site is chosen by mean **development** incremental AUROC only; every layer/method is also reported in ERROR_PROBE_RESULTS.csv. Bootstrap resamples graph families and does not measure training-seed uncertainty. Three-seed mean and sample SD are in PROBE_SEED_COMPARISON.csv.

The complete CSV includes current Parent validity, next Parent change, next semantic improvement, any recovery by12 (initially invalid only), and any regression by12 (initially valid only), at computations5/6. It includes majority, input, confidence, previous-change and combined baselines, hidden-only and hidden+baseline probes; logistic, ridge and mean-difference methods. Loop6 has seven remaining observed updates, not eight. A one-class target has NA AUROC/AP/BA. Confidence uses the current feedback distribution; it is fixed by construction at injection. No future-output confidence is fed into the update-prediction baseline.

Input features include Parent/target/source identity, degrees, target BFS depth (an explicitly verifier-provided diagnostic nuisance), reach, diagonal, perturbation norm and computation position. This is a diagnostic control suite, not a deployable autonomous detector. Structural-oracle Parent edge+predecessor depth is perfect by definition. Hidden5 is identical across all conditions and serves as a negative control. Hidden6 is affected by computation5.

PROBE_TRANSFER_RESULTS.csv reports size transfer and seed42→1234/2025 with fit-only scaling and no coordinate alignment. Cross-seed failure alone cannot establish absence of a shared representation. NUISANCE_PROBE_RESULTS.csv tests linear decodability of identity, degree, depth and perturbation magnitude. Alternative-valid false-invalid counts and a same-Parent-ID graph-edit subset are retained in the probe CSV. Graph edits still change degree and structural inputs.

Above-chance decoding is Level2-style label correlation. Incremental performance over a limited baseline is not information independent of the graph/Parent, and cannot alone establish that the model uses an error variable. Prediction of the next update from the same forward pass can merely decode an answer already being computed. In the headline heatmap, D n128 computation6 has NA AUROC because every eligible current state is valid; blank/NA is not zero performance. Means in other columns use defined seed AUROCs; PROBE_SEED_COMPARISON.csv preserves seed counts and individual results remain in the main CSV.

## Replication of the development-selected incremental signal

The selected layer1 combined probe has negative held-out incremental AUROC in 11/12 model×size settings. The one positive estimate is not accompanied by a graph-bootstrap interval excluding zero. This does not reproduce a reliable incremental correctness signal across seeds/sizes. Development gains are small and do not justify a DAS or steering expansion.
