# Oracle versus learned external caching

| mode     | group   |   seed |   n | Update   | Cache all   | Oracle node   | Oracle graph   | Learned node   | Learned graph   |
|:---------|:--------|-------:|----:|:---------|:------------|:--------------|:---------------|:---------------|:----------------|
| feedback | C       |     42 |  32 | 32/32    | 32/32       | 32/32         | 32/32          | 32/32          | 32/32           |
| feedback | C       |     42 | 128 | 3/32     | 0/32        | 3/32          | 3/32           | 3/32           | 3/32            |
| feedback | C       |   1234 |  32 | 32/32    | 32/32       | 32/32         | 32/32          | 32/32          | 32/32           |
| feedback | C       |   1234 | 128 | 0/32     | 0/32        | 0/32          | 0/32           | 0/32           | 0/32            |
| feedback | C       |   2025 |  32 | 32/32    | 32/32       | 32/32         | 32/32          | 32/32          | 32/32           |
| feedback | C       |   2025 | 128 | 32/32    | 32/32       | 32/32         | 32/32          | 32/32          | 32/32           |
| feedback | D       |     42 |  32 | 9/32     | 32/32       | 32/32         | 32/32          | 15/32          | 14/32           |
| feedback | D       |     42 | 128 | 31/32    | 6/32        | 32/32         | 32/32          | 31/32          | 31/32           |
| feedback | D       |   1234 |  32 | 11/32    | 32/32       | 32/32         | 32/32          | 11/32          | 11/32           |
| feedback | D       |   1234 | 128 | 32/32    | 32/32       | 32/32         | 32/32          | 32/32          | 32/32           |
| feedback | D       |   2025 |  32 | 15/32    | 32/32       | 32/32         | 32/32          | 15/32          | 14/32           |
| feedback | D       |   2025 | 128 | 32/32    | 32/32       | 32/32         | 32/32          | 32/32          | 32/32           |
| readout  | C       |     42 |  32 | 32/32    | 32/32       | 32/32         | 32/32          | 32/32          | 32/32           |
| readout  | C       |     42 | 128 | 3/32     | 0/32        | 3/32          | 3/32           | 3/32           | 3/32            |
| readout  | C       |   1234 |  32 | 32/32    | 32/32       | 32/32         | 32/32          | 32/32          | 32/32           |
| readout  | C       |   1234 | 128 | 0/32     | 0/32        | 0/32          | 0/32           | 0/32           | 0/32            |
| readout  | C       |   2025 |  32 | 32/32    | 32/32       | 32/32         | 32/32          | 32/32          | 32/32           |
| readout  | C       |   2025 | 128 | 32/32    | 32/32       | 32/32         | 32/32          | 32/32          | 32/32           |
| readout  | D       |     42 |  32 | 9/32     | 32/32       | 32/32         | 32/32          | 11/32          | 10/32           |
| readout  | D       |     42 | 128 | 31/32    | 6/32        | 32/32         | 32/32          | 31/32          | 31/32           |
| readout  | D       |   1234 |  32 | 11/32    | 32/32       | 32/32         | 32/32          | 11/32          | 11/32           |
| readout  | D       |   1234 | 128 | 32/32    | 32/32       | 32/32         | 32/32          | 32/32          | 32/32           |
| readout  | D       |   2025 |  32 | 15/32    | 32/32       | 32/32         | 32/32          | 15/32          | 15/32           |
| readout  | D       |   2025 | 128 | 32/32    | 32/32       | 32/32         | 32/32          | 32/32          | 32/32           |

These are natural-continuation **Graph Semantic FS counts out of32**, not target recovery percentages. All four injected starts are separately available in CAUSAL_INTERVENTIONS.csv and RECOVERY_RETENTION.csv. Natural and injected denominators are never pooled.

Always Update accepts every new Parent prediction. Always Cache keeps the prior Parent probability rows fromLoop4. Node Oracle caches each currently BFS-valid Parent row; Graph Oracle caches all rows only if all current Parents are valid. Neither oracle inserts a correct answer. Both use true semantic labels and are explicitly external oracle diagnostics, not native model detection. Their performance is an ideal-correctness-decision baseline, not a guaranteed optimum for the coupled dynamical system or Reach.

Learned Gate is a fixed logistic readout of observable adjacency/source/degree and state confidence/Reach/change/loop features. It does not receive true BFS distance, validity or target labels at deployment, and does not read Hidden or learn a global Error Vector. Supervised fit uses64 independent graph families/size; development uses32 other graph families. The frozen threshold is the smallest prespecified value whose empirical false caching among invalid development nodes is≤1%;1.01 disables caching when none qualifies. Closed-loop validation can still fail under distribution shift. Graph scope requires every node score above threshold. No evaluation tuning occurred.

In feedback mode the cached Parent is fed into the next computation; in readout mode internal Parent/Reach/Hidden continue their unmodified rollout and only the reported Parent is cached. Reach and hidden are never frozen by these gates. Readout-mode logits exactly match Always Update. All models still execute every forward computation: these policies do not demonstrate compute skipping. Node/graph describes the selection unit, not an assertion of model-native gating.

Gate development audit:

| group   |   seed |   n |   threshold |   pilot_invalid |   pilot_false_cache |   pilot_valid |   pilot_valid_cache |   pilot_auc |
|:--------|-------:|----:|------------:|----------------:|--------------------:|--------------:|--------------------:|------------:|
| C       |   1234 | 128 |      0.5000 |           19166 |                   0 |          1194 |                1194 |      1.0000 |
| C       |   1234 |  32 |      1.0100 |              86 |                   0 |         19634 |                   0 |      0.9709 |
| C       |   2025 | 128 |      0.5000 |             112 |                   0 |         20248 |               20248 |      1.0000 |
| C       |   2025 |  32 |      0.5000 |             122 |                   0 |         19598 |               18189 |      0.9997 |
| C       |     42 | 128 |      0.5000 |            3340 |                   0 |         17020 |               17020 |      1.0000 |
| C       |     42 |  32 |      0.5000 |             129 |                   0 |         19591 |               18312 |      0.9995 |
| D       |   1234 | 128 |      0.5000 |              64 |                   0 |         20296 |               20296 |      1.0000 |
| D       |   1234 |  32 |      1.0100 |             464 |                   0 |         19256 |                   0 |      0.9990 |
| D       |   2025 | 128 |      0.5000 |              64 |                   0 |         20296 |               20296 |      1.0000 |
| D       |   2025 |  32 |      0.5000 |             540 |                   0 |         19180 |               18203 |      0.9959 |
| D       |     42 | 128 |      0.5000 |             134 |                   0 |         20226 |               20226 |      1.0000 |
| D       |     42 |  32 |      0.7500 |             541 |                   5 |         19179 |               18134 |      0.9966 |

LEARNED_GATE_AUDIT.csv also gives graph-clustered uncertainty. These intervals condition on the selected threshold and do not certify a deployment false-cache bound. GATE_DEPLOYMENT_AUDIT.csv counts truly valid and invalid rows cached during actual pilot/evaluation rollouts; GATE_DEPTH_AUDIT.csv separates node depths. Unfavorable learned-gate results and fallback-disabled gates are preserved.

This dense ER graph family makes simple local structural cues informative. All n128 selected targets have depth2; n32 final targets include24 atdepth2 and8 atdepth3 (development30/2). These are fixed random-split outcomes, not posthoc sample selection. LEARNED_GATE_FEATURES.csv exposes fitted coefficients; node/parent adjacency to source can carry much of the predictive signal. Learned-gate success here is not evidence of hidden error detection or generalization to long sparse graphs. No threshold was revised after inspecting the final covariate distribution.

## Exact alternative Parent identity retained atLoop12

| group   |   seed |   n | Update   | Oracle_node   | Learned_node   |
|:--------|-------:|----:|:---------|:--------------|:---------------|
| C       |     42 |  32 | 29/32    | 32/32         | 29/32          |
| C       |     42 | 128 | 17/32    | 32/32         | 32/32          |
| C       |   1234 |  32 | 14/32    | 32/32         | 14/32          |
| C       |   1234 | 128 | 1/32     | 32/32         | 32/32          |
| C       |   2025 |  32 | 30/32    | 32/32         | 30/32          |
| C       |   2025 | 128 | 32/32    | 32/32         | 32/32          |
| D       |     42 |  32 | 1/32     | 32/32         | 25/32          |
| D       |     42 | 128 | 1/32     | 32/32         | 32/32          |
| D       |   1234 |  32 | 7/32     | 32/32         | 7/32           |
| D       |   1234 | 128 | 7/32     | 32/32         | 32/32          |
| D       |   2025 |  32 | 4/32     | 32/32         | 24/32          |
| D       |   2025 | 128 | 7/32     | 32/32         | 32/32          |

This is32-target exact-ID retention, separate from semantic retention and Graph FS. Node Oracle preserves an already valid alternative by its external rule; that effect is not evidence for native selective update.

## Natural graph FS gains over Always Update

| group   |   n | policy   | scope   |   mean_graph_fs_gain |   sample_sd |   seed42_gain |   seed1234_gain |   seed2025_gain |
|:--------|----:|:---------|:--------|---------------------:|------------:|--------------:|----------------:|----------------:|
| C       |  32 | oracle   | node    |               0.0000 |      0.0000 |        0.0000 |          0.0000 |          0.0000 |
| C       |  32 | oracle   | graph   |               0.0000 |      0.0000 |        0.0000 |          0.0000 |          0.0000 |
| C       |  32 | learned  | node    |               0.0000 |      0.0000 |        0.0000 |          0.0000 |          0.0000 |
| C       |  32 | learned  | graph   |               0.0000 |      0.0000 |        0.0000 |          0.0000 |          0.0000 |
| C       | 128 | oracle   | node    |               0.0000 |      0.0000 |        0.0000 |          0.0000 |          0.0000 |
| C       | 128 | oracle   | graph   |               0.0000 |      0.0000 |        0.0000 |          0.0000 |          0.0000 |
| C       | 128 | learned  | node    |               0.0000 |      0.0000 |        0.0000 |          0.0000 |          0.0000 |
| C       | 128 | learned  | graph   |               0.0000 |      0.0000 |        0.0000 |          0.0000 |          0.0000 |
| D       |  32 | oracle   | node    |               0.6354 |      0.0955 |        0.7188 |          0.6562 |          0.5312 |
| D       |  32 | oracle   | graph   |               0.6354 |      0.0955 |        0.7188 |          0.6562 |          0.5312 |
| D       |  32 | learned  | node    |               0.0625 |      0.1083 |        0.1875 |          0.0000 |          0.0000 |
| D       |  32 | learned  | graph   |               0.0417 |      0.1005 |        0.1562 |          0.0000 |         -0.0312 |
| D       | 128 | oracle   | node    |               0.0104 |      0.0180 |        0.0312 |          0.0000 |          0.0000 |
| D       | 128 | oracle   | graph   |               0.0104 |      0.0180 |        0.0312 |          0.0000 |          0.0000 |
| D       | 128 | learned  | node    |               0.0000 |      0.0000 |        0.0000 |          0.0000 |          0.0000 |
| D       | 128 | learned  | graph   |               0.0000 |      0.0000 |        0.0000 |          0.0000 |          0.0000 |

Mean and sample SD are over3 training seeds, never pooled graph counts. Individual seed gains are also given.

## Parent correctness versus joint Parent+Reach correctness

| group   |   seed |   n | policy   | graph_parent_fs   | graph_fs   |   node_parent_valid_fraction |   node_valid_fraction |
|:--------|-------:|----:|:---------|:------------------|:-----------|-----------------------------:|----------------------:|
| C       |     42 |  32 | update   | 32/32             | 32/32      |                       1.0000 |                1.0000 |
| C       |     42 |  32 | oracle   | 32/32             | 32/32      |                       1.0000 |                1.0000 |
| C       |     42 |  32 | learned  | 32/32             | 32/32      |                       1.0000 |                1.0000 |
| C       |     42 | 128 | update   | 3/32              | 3/32       |                       0.9341 |                0.9341 |
| C       |     42 | 128 | oracle   | 3/32              | 3/32       |                       0.9336 |                0.9336 |
| C       |     42 | 128 | learned  | 3/32              | 3/32       |                       0.9336 |                0.9336 |
| C       |   1234 |  32 | update   | 32/32             | 32/32      |                       1.0000 |                1.0000 |
| C       |   1234 |  32 | oracle   | 32/32             | 32/32      |                       1.0000 |                1.0000 |
| C       |   1234 |  32 | learned  | 32/32             | 32/32      |                       1.0000 |                1.0000 |
| C       |   1234 | 128 | update   | 0/32              | 0/32       |                       0.0078 |                0.0078 |
| C       |   1234 | 128 | oracle   | 0/32              | 0/32       |                       0.0078 |                0.0078 |
| C       |   1234 | 128 | learned  | 0/32              | 0/32       |                       0.0078 |                0.0078 |
| C       |   2025 |  32 | update   | 32/32             | 32/32      |                       1.0000 |                1.0000 |
| C       |   2025 |  32 | oracle   | 32/32             | 32/32      |                       1.0000 |                1.0000 |
| C       |   2025 |  32 | learned  | 32/32             | 32/32      |                       1.0000 |                1.0000 |
| C       |   2025 | 128 | update   | 32/32             | 32/32      |                       1.0000 |                1.0000 |
| C       |   2025 | 128 | oracle   | 32/32             | 32/32      |                       1.0000 |                1.0000 |
| C       |   2025 | 128 | learned  | 32/32             | 32/32      |                       1.0000 |                1.0000 |
| D       |     42 |  32 | update   | 9/32              | 9/32       |                       0.9375 |                0.9375 |
| D       |     42 |  32 | oracle   | 32/32             | 32/32      |                       1.0000 |                1.0000 |
| D       |     42 |  32 | learned  | 15/32             | 15/32      |                       0.9482 |                0.9482 |
| D       |     42 | 128 | update   | 31/32             | 31/32      |                       0.9998 |                0.9998 |
| D       |     42 | 128 | oracle   | 32/32             | 32/32      |                       1.0000 |                1.0000 |
| D       |     42 | 128 | learned  | 31/32             | 31/32      |                       0.9998 |                0.9998 |
| D       |   1234 |  32 | update   | 11/32             | 11/32      |                       0.9463 |                0.9463 |
| D       |   1234 |  32 | oracle   | 32/32             | 32/32      |                       1.0000 |                1.0000 |
| D       |   1234 |  32 | learned  | 11/32             | 11/32      |                       0.9463 |                0.9463 |
| D       |   1234 | 128 | update   | 32/32             | 32/32      |                       1.0000 |                1.0000 |
| D       |   1234 | 128 | oracle   | 32/32             | 32/32      |                       1.0000 |                1.0000 |
| D       |   1234 | 128 | learned  | 32/32             | 32/32      |                       1.0000 |                1.0000 |
| D       |   2025 |  32 | update   | 15/32             | 15/32      |                       0.9482 |                0.9482 |
| D       |   2025 |  32 | oracle   | 32/32             | 32/32      |                       1.0000 |                1.0000 |
| D       |   2025 |  32 | learned  | 15/32             | 15/32      |                       0.9414 |                0.9414 |
| D       |   2025 | 128 | update   | 32/32             | 32/32      |                       1.0000 |                1.0000 |
| D       |   2025 | 128 | oracle   | 32/32             | 32/32      |                       1.0000 |                1.0000 |
| D       |   2025 | 128 | learned  | 32/32             | 32/32      |                       1.0000 |                1.0000 |

Graph-parent FS requires all Parents legal; ordinary Graph Semantic FS additionally requires correct Reach. Node fractions are descriptive fractions over all nodes, whereas recovery/retention in the CSV condition on their own initially invalid/valid denominators. Parent-only caching does not guarantee Reach.
