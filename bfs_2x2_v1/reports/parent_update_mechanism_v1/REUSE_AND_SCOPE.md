# Reused evidence and new work

Read the prior FINAL_MECHANISM_ANALYSIS.md, RECALCULATION_VS_DETECTION.md, causal_runtime.py and run_causal.py before creating this directory. Prior work already established numerical Hook equivalence, three explicit Parent routes, inactive A/B hidden feedback, and generic small8-graph site/reuse effects. Those old graph families and old final evaluation outcomes are excluded from fitting/selection here.

New rather than re-labeled experiments: a factorial P0/Pc × H0/Hc intervention at state4 with aligned history-conditioned donors; direct edge_bias Parent ablation separated from p@base; available-feedback ablation including both Reach routes with static graph unchanged; same-ID graph counterfactual and placebo measured under each path; every-node and whole-graph Oracle/Learned cache decisions; separate readout-only and recurrent-feedback semantics. A larger32-graph pilot and another independent32-graph evaluation are used for every model/size, preserving all3 training seeds.

Some reference conditions (ordinary continuation, Parent-only injection, p@base ablation) necessarily recur on these new graph families as paired baselines for the new interventions. This is not rerunning historical datasets or overwriting their reports. The copied runtime is independently tested again on each new model/size cohort. Historical checkpoint, data and DFS directories are read-only.

No conclusion uses learned-gate accuracy as evidence that the backbone itself evaluates correctness. Learned Gate is an externally trained classifier, Oracle Gate is an external ground-truth diagnostic, and readout caching is an external output operation. All models still compute every node every loop.
