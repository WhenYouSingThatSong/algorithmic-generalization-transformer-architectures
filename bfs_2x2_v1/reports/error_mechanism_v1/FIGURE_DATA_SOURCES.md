# Figure provenance

|Figure|Input|Aggregation|
|---|---|---|
|LAYER_LOOP_PROBE_HEATMAP|ERROR_PROBE_RESULTS.csv|Per-seed evaluation AUROC, arithmetic mean of three seeds|
|PROBE_VS_CONFIDENCE_BASELINES|ERROR_PROBE_RESULTS.csv + DEVELOPMENT_LAYER_SELECTION.json|Every seed separately|
|INTERCHANGE_INTERVENTION_EFFECTS|ALL_CAUSAL_RESULTS.csv|Per-seed paired target recovery differences,8 graphs each|
|CAUSAL_PATH_MAP|ALL_CAUSAL_RESULTS.csv|Computation5 paired validity difference; seed mean|
|RECOVERY_VS_RETENTION|COUNTERFACTUAL_BEHAVIOR.csv|128 dirty targets and128 valid alternatives/model|
|N32_REGRESSION_VS_N128_RECOVERY|HISTORICAL_D_GRAPH_REFERENCE.csv|Separate natural1024-graph formal cohort|
|COMPUTE_RETAIN_REUSE_COMPARISON|ALL_CAUSAL_RESULTS.csv|8 natural diagnostic graphs/model, per seed|
|DIAGNOSTIC_RECOVERY_CURVES|COUNTERFACTUAL_BEHAVIOR.csv|128 injected wrong-distance targets/model, per seed|
