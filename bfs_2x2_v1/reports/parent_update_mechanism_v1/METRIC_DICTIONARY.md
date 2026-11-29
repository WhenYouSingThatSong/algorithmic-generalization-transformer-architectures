# Metric and denominator reference

`CAUSAL_INTERVENTIONS.csv` is a long-form research table. Select `split`, `experiment`, `group`, `seed`, `n`, `condition`, `intervention`, `scope`, `mode`, `loop` and `metric` before comparing rows. `source` names a file in `raw/`; `raw_case` indexes its JSON `metadata` and outcome arrays. Loop4 is array position0 and Loop12 position8. Logits begin at Loop5, position0.

Each evaluation cohort contains32 graph families and one designated target per graph. The same families are reused for paired interventions and across training seeds. They are not additional independent model training repeats.

| Metric family | Event and denominator |
|---|---|
| target_valid | Target Parent is a legal BFS Parent and target Reach is correct; all32 targets |
| target_parent_valid | Local target Parent validity alone; all32 targets |
| target_recovery / retention / regression | Target joint validity at the reported loop, conditioned on actual invalid / valid / valid joint state at Loop4 |
| parent_recovery / retention / regression | Target local Parent validity, conditioned on actual local Parent state at Loop4 |
| invalid_to_valid / valid_to_invalid | Target joint transition from the immediately preceding loop; preceding invalid / valid targets |
| parent_invalid_to_valid / parent_valid_to_invalid | Same adjacent-loop transition using target local Parent validity alone |
| parent_changed | Target decoded Parent ID differs from the preceding loop; all32 targets |
| initial_parent_changed / initial_identity_retention | Target decoded ID differs from / equals its own Loop4 ID; all32 targets |
| valid_parent_change / invalid_parent_change | Parent ID change conditioned on preceding-loop local Parent validity |
| graph_fs | Every node has jointly valid Parent and Reach; all32 graphs |
| graph_recovery / retention / regression | Graph Semantic FS transition conditioned on actual graph FS at Loop4 |
| graph_parent_fs / recovery / retention | All local Parents valid, without a Reach requirement; all graphs or the corresponding Loop4 eligible graphs |
| node_recovery / retention / regression | All-node joint validity; actual invalid / valid / valid nodes at Loop4, not a graph denominator |
| node_parent_recovery / retention / regression | All-node local Parent validity with its own Loop4 eligible node denominator |
| target_chain | Every node along the target-to-source Parent chain is jointly valid, including Reach; all32 targets. This is stricter than a purely structural Parent chain |
| ever_recovered / ever_regressed | At least one joint recovery / regression in observed Loops5 through the reported loop, conditioned on Loop4 invalid / valid targets |
| node_valid_fraction / node_parent_valid_fraction | Mean within-graph fraction of jointly valid nodes / locally valid Parents. Not conditional recovery rates |
| cache_fraction | Mean within-graph fraction of Parent rows cached for that update |
| old_parent_logit_margin | Next prediction's logit for the prior Parent ID minus the strongest other logit |
| top_two_logit_margin | Highest minus second-highest target Parent logit |
| logit_abs_difference | Mean absolute target Parent logit difference from the explicitly indexed reference |

Binary event rows have integer `numerator` and `denominator`, and `rate = numerator / denominator`. Zero eligible denominators yield `NA`. For continuous means, including fractions and logits, `numerator` is NA, `denominator` counts graphs, and `rate` holds the mean; logit values are not percentages. Summary count-overview CSVs display fractions as text for readability; the primary CSVs retain separate integer fields.

`TRANSITION_COUNTS.csv` stores IV, VV, VI and II for Loop4 to12 for each analysis unit. Graph, node, target, local Parent and strict chain rows have different meanings and cannot share denominators. `NATURAL_GRAPH_TRANSITIONS.csv` selects the untouched natural graph-level evaluation. Injected recovery remains separate.

Paired differences use the explicit `reference_case`. Conditional differences are NA when intervention and reference eligible masks differ, even if their counts happen to match. Graph bootstrap intervals condition on a fixed model. Seed means and sample SD use separate model seeds with ddof1. An empirical zero-event bootstrap interval is not a population guarantee or a certified false-cache bound.

Learned-gate deployment audits count node-update opportunities across Loops5–12. The same node may occur more than once; these counts are not unique-node or independent-graph counts.
