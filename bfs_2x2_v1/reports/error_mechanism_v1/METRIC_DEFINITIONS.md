# Metric and denominator dictionary

All new labels come from an independent BFS distance array, not the model or a trained probe. Dataset construction uses queue BFS; a separate SciPy shortest-path verifier independently checks all 1,344 structural graph variants.

|Name|Definition|Denominator|
|---|---|---|
|Parent local validity|Reachable non-source target's Parent is adjacent and exactly one BFS depth earlier; source/unreachable Parent is self|All specified targets|
|Semantic joint validity|Parent local validity and decoded Reach equals true reachability|All specified targets/nodes|
|Target recovery|Target is joint-valid at specified later loop, having been invalid immediately after injection (or at naturalLoop4 in reuse)|Initially invalid targets in that condition|
|Target retention|Initially valid target remains valid at the specified endpoint|Initially valid targets; intermediate regressions may still occur|
|Target regression|Initially valid target is invalid at specified endpoint|Initially valid targets|
|Strict Parent Chain|Joint validity holds along every selected Parent until the source, verified in increasing BFS depth|All specified targets; stricter than target-local validity|
|Graph Semantic FS|Every node in the graph is semantic-joint-valid|All graphs in that condition|
|Graph recovery/retention/regression|Same transitions as above, using Graph Semantic FS at both times|Initially graph-invalid or graph-valid graphs, respectively|
|Pointer preservation|Exact supplied Parent ID is unchanged, regardless of semantic validity|All targets; do not confuse with semantic retention|
|Parent changed|Exact Parent ID differs from the initial supplied ID|All targets|
|Ever recovered|Initially invalid target is valid at least once in the observed subsequent window|Initially invalid targets|
|Ever regressed|Initially valid target is invalid at least once in the observed subsequent window|Initially valid targets|
|Sustained after first recovery|Initially invalid target becomes valid and stays valid for the rest of the observed window|Initially invalid targets; no assertion beyondLoop12|
|Other nodes all valid|Every non-target node is joint-valid|All causal/reuse graphs|
|Next semantic improvement probe label|Current joint-invalid and next-loop joint-valid|All eligible non-pending state observations (binary prediction target)|
|Current Parent validity probe label|Parent local validity of the state entering computation5 or6|Six non-pending conditions; all seven in raw data|
|Future recovery probe label|At least one later valid target before/atLoop12|Only currently invalid targets; 8 updates from state4,7 from state5|
|Future regression probe label|At least one later invalid target before/atLoop12|Only currently valid targets|

Counterfactual inference stores state4 after injection and every resulting state5–12. The primary conditions inject a .9 probability Parent row with equal residual probabilities, and Reach=1; Pending uses Reach=0. Semantic validity depends on decoded Parent/Reach, not on .9 being a special confidence threshold. The target is always a non-source reachable node at depth≥2.

Integer counts are retained even when a denominator is zero; the **rate** is NA, never zero. Probe AUROC, AP and balanced accuracy are NA for a single-class evaluation target. Brier/ECE can remain defined for single-class outcomes. Logistic readout calibration is measured on held-out data, never fitted on it. Ridge/mean-difference probability mappings are diagnostic sigmoid scores and need not be well calibrated.

Within-model bootstrap resamples graph families jointly across interventions/conditions. Three-seed sample SD is ddof=1 over separately calculated seed rates; neither graph counts nor condition variants constitute extra independent training repeats. Graph identity families are shared across C/D/seeds to enable matched comparisons; the 1,536 model×size×evaluation-graph instances are only 256 unique evaluation graph families.
