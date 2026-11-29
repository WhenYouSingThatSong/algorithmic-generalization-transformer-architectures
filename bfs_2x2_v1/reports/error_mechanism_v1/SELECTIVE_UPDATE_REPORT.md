# Selective update and steering gate

| group   |   seed |   n | wrong_distance_recovery   | nonedge_recovery   | alternative_retention   | alternative_pointer_kept   | dirty_graph_FS   |
|:--------|-------:|----:|:--------------------------|:-------------------|:------------------------|:---------------------------|:-----------------|
| C       |     42 |  32 | 97/128                    | 126/128            | 127/128                 | 126/128                    | 97/128           |
| C       |     42 | 128 | 128/128                   | 128/128            | 128/128                 | 73/128                     | 3/128            |
| C       |   1234 |  32 | 106/128                   | 120/128            | 126/128                 | 61/128                     | 105/128          |
| C       |   1234 | 128 | 59/128                    | 59/128             | 60/128                  | 6/128                      | 1/128            |
| C       |   2025 |  32 | 99/128                    | 106/128            | 127/128                 | 127/128                    | 99/128           |
| C       |   2025 | 128 | 128/128                   | 128/128            | 128/128                 | 128/128                    | 126/128          |
| D       |     42 |  32 | 118/128                   | 120/128            | 120/128                 | 8/128                      | 43/128           |
| D       |     42 | 128 | 128/128                   | 128/128            | 128/128                 | 11/128                     | 128/128          |
| D       |   1234 |  32 | 119/128                   | 119/128            | 119/128                 | 30/128                     | 48/128           |
| D       |   1234 | 128 | 128/128                   | 128/128            | 128/128                 | 29/128                     | 127/128          |
| D       |   2025 |  32 | 120/128                   | 120/128            | 121/128                 | 15/128                     | 65/128           |
| D       |   2025 | 128 | 128/128                   | 128/128            | 128/128                 | 25/128                     | 127/128          |

Target semantic retention and retention of the exact alternative Parent are different outcomes. A model can keep the answer semantically legal while overwriting the supplied legal pointer. Conversely, 128/128 target recovery can coexist with poor whole-graph FS because other nodes fail.

No correctness-subspace steering or learned J module was run. Above-chance probes and generic activation effects do not satisfy the requested causal-specificity gate. CAUSAL_STEERING_RESULTS.csv records not_executed, with no invented performance values. Positive/negative/error/progress/random direction comparisons therefore remain unmeasured for this new matched dataset. The old weak steering pilot is not relabeled as a confirmed error direction. No test correctness labels gate an unassisted intervention; the explicitly named oracle delayed-freeze conditions are separate diagnostics.
