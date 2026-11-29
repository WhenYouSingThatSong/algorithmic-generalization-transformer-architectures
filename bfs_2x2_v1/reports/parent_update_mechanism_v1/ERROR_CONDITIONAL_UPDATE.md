# Error-conditional updating

| group   |   seed |   n | canonical_change5   | alternative_change5   | wrong_distance_change5   | nonedge_change5   | alternative_semantic_retention12   | alternative_identity_retention12   | wrong_distance_recovery12   |
|:--------|-------:|----:|:--------------------|:----------------------|:-------------------------|:------------------|:-----------------------------------|:-----------------------------------|:----------------------------|
| C       |     42 |  32 | 0/32                | 0/32                  | 16/32                    | 32/32             | 31/32                              | 29/32                              | 23/32                       |
| C       |     42 | 128 | 0/32                | 13/32                 | 28/32                    | 32/32             | 32/32                              | 17/32                              | 32/32                       |
| C       |   1234 |  32 | 0/32                | 15/32                 | 24/32                    | 32/32             | 31/32                              | 14/32                              | 25/32                       |
| C       |   1234 | 128 | 32/32               | 31/32                 | 21/32                    | 32/32             | 10/32                              | 1/32                               | 9/32                        |
| C       |   2025 |  32 | 0/32                | 0/32                  | 13/32                    | 32/32             | 30/32                              | 30/32                              | 23/32                       |
| C       |   2025 | 128 | 0/32                | 0/32                  | 22/32                    | 32/32             | 32/32                              | 32/32                              | 32/32                       |
| D       |     42 |  32 | 3/32                | 26/32                 | 32/32                    | 32/32             | 25/32                              | 1/32                               | 26/32                       |
| D       |     42 | 128 | 5/32                | 27/32                 | 32/32                    | 32/32             | 32/32                              | 1/32                               | 32/32                       |
| D       |   1234 |  32 | 4/32                | 18/32                 | 32/32                    | 32/32             | 27/32                              | 7/32                               | 27/32                       |
| D       |   1234 | 128 | 0/32                | 13/32                 | 32/32                    | 32/32             | 32/32                              | 7/32                               | 32/32                       |
| D       |   2025 |  32 | 4/32                | 26/32                 | 32/32                    | 32/32             | 29/32                              | 4/32                               | 29/32                       |
| D       |   2025 | 128 | 0/32                | 21/32                 | 32/32                    | 32/32             | 32/32                              | 7/32                               | 32/32                       |

All fractions use32 paired targets, except genuinely zero-eligible conditions recorded NA in the full CSV. Parent-change is an exact pointer change; semantic retention means the pointer remains a legal shortest-path Parent, possibly a different one. Counts for target joint validity, local Parent validity, strict Parent chain, all nodes and Graph Semantic FS use separate denominators.

CORRECTNESS_PATH_INTERACTIONS.csv measures [dirty(path)−dirty(Parent-only)]−[valid(path)−valid(Parent-only)] per model/seed/size/loop. Both canonical and alternative valid controls, both invalid types, same-ID graph counterfactual and placebo are included. A nonzero interaction is a conditional behavioral effect, not automatically a semantic-error variable: correctness changes along with Parent identity or graph structure.

Within each same-graph family the source, target, target depth/degree, Reach, loop and probability spectrum are fixed. Parent identity/degree can differ. MATCHED_STRATA.csv retains degree, depth and actual perturbation-norm strata. Same-ID counterfactual removes only the alternative↔target edge, preserves every BFS distance, and is paired with an equal-edit-count placebo removing another target edge. Original and placebo keep the same Parent valid; counterfactual makes it invalid. Degree changes and edited-neighbor identity remain a confound. This complementary design does not make correctness independently manipulable while keeping graph+source+Parent ID fixed.

Sample SD in SEED_COMPARISON.csv uses three separate training seeds. Graph-paired bootstrap intervals condition on one model; graph samples do not constitute extra training repeats. Results are limited to32 final graph families/size and this dense-graph distribution. No test data selected intervention, threshold or subgroup cutpoint; strata use within-cohort covariate medians solely for descriptive reporting.

## Legal alternatives are often overwritten

|   seed |   n | canonical_change5   | alternative_change5   | wrong_distance_change5   | alternative_semantic_retention12   | alternative_identity_retention12   |
|-------:|----:|:--------------------|:----------------------|:-------------------------|:-----------------------------------|:-----------------------------------|
|     42 |  32 | 3/32                | 26/32                 | 32/32                    | 25/32                              | 1/32                               |
|     42 | 128 | 5/32                | 27/32                 | 32/32                    | 32/32                              | 1/32                               |
|   1234 |  32 | 4/32                | 18/32                 | 32/32                    | 27/32                              | 7/32                               |
|   1234 | 128 | 0/32                | 13/32                 | 32/32                    | 32/32                              | 7/32                               |
|   2025 |  32 | 4/32                | 26/32                 | 32/32                    | 29/32                              | 4/32                               |
|   2025 | 128 | 0/32                | 21/32                 | 32/32                    | 32/32                              | 7/32                               |

In D, wrong-distance Parents change at Loop5 in32/32 paired targets for every seed and size. However, alternative-valid Parents also change much more often than canonical-valid ones. At n128, alternative semantic validity survives atLoop12 in32/32 targets per seed, while exact alternative identity survives only1/32,7/32,7/32 (seed42,1234,2025). This supports state-dependent updating with answer-identity preferences; it does not establish a rule that simply retains any semantically correct previous Parent.
