# Reproduce the independent diagnostic pilot

Remote repository: `/nfs-data/sdd/cuiyuehan/loop_self_correction/algorithmic-generalization-transformer-architectures`.
Run from `bfs_2x2_v1/reports/error_mechanism_v1/`. Remote interpreter: `/data/cuiyuehan/conda/envs/clrs-new/bin/python`; Python 3.12 with torch, lightning, numpy, scipy, sklearn and pandas. Inference imports scientific dependencies before repository paths and uses two CPU threads. There is no optimizer, backward call or weight update in inference. Parameters have requires_grad=False and are hashed before/after each model stage.

1. `python make_pairs.py` regenerates diagnostic graphs using the archived earlier `../state_transition_v1/source_snapshot.zip` only to exclude historical graph IDs. Do not regenerate over an established run; use a copied output directory for a fresh replication.
2. `python -I -B causal_runtime.py` benchmarks and checks a read-only hook.
3. `python -I -B audit_sources.py` records the 24 formal model configurations and source hashes.
4. `python -I -B run_experiments.py --stage representation` resumes by completed model/size/split NPZ. Files are emitted only after the split completes. A missing/failed partial NPZ must be quarantined in a new filename before resume, never mistaken for a completed split.
5. `python -I -B collect_previous_change.py` records natural Loop3?4 update flags before final probe fitting. `python -I -B run_experiments.py --stage causal` runs fixed first-eight-graph causal/reuse controls after representation validation. It trains nothing and makes no evaluation-based parameter choices. `python -I -B run_first_correct_freeze.py` adds the explicitly oracle-assisted first-correctness freeze from initial state0.
6. On a workstation with sklearn/numpy/scipy/pandas: `python analyze_probes.py`; `python analyze_transfer.py`; `python analyze_results.py`; `python analyze_first_correct.py`; `python summarize_probes.py`; `python render_reports.py`; `python package_results.py`.

Sources: each CSV carries its source NPZ basename; causal rows also carry raw_intervention_index. Match it to raw NPZ `metadata` and `graph_index`; map to `STATE_PAIRS_MANIFEST.csv` and `data/n{n}_evaluation.npz`. Representation NPZ has graph_index, condition, sites, activations and complete decoded node Parent/Reach and validity trajectories for injected states4–12. Target Parent logits are stored for outputs5–12. Original checkpoint tensors are never copied into results.

Primary probe fit uses 64 graph families/size, development32, evaluation128. Each has 7 variants. Pending is excluded from correctness/probe primary analyses. No formal-test graph is used to train a probe or select a layer. All scalers fit on probe-fit data only; regularization is fixed. Logistic C=1/liblinear; ridge alpha=1; mean-difference direction after fit-only standardization. Ridge and mean-difference scores use a sigmoid mapping, not a fitted calibration step. Calibrations are diagnostic, not posthoc test tuning.

Loop5 prediction targets refer to state4 and subsequent outputs5–12; Loop6 targets refer to state5 and outputs6–12 (seven remaining updates). Activations are computed during the next update, not an external detector available before that forward computation. Natural pre-injection hidden5 is a negative control.

Rates always retain numerator/denominator. NA means denominator=0 or an undefined one-class AUROC/AP/BA. Graph-paired bootstrap conditions on one trained model, never substitutes for seed variation. Sample SD uses ddof=1 across the three training seeds. Causal first-eight graph samples are diagnostic, not large-cohort estimates.

Reproduction does not require a GPU. The existing DFS any-idle-GPU queue is unrelated and remains running. No other-user process was terminated, and no NFS mount was changed.

Final analysis fixes the first-pass previous-change feature using raw/*_prior.npz, and uses the exact analytic injection confidence spectrum. `probe_parts/*.meta.json` must report analysis_version=v2_true_previous_change. Superseded exploratory probe files in preliminary/ are included for transparency, never used in final reports or layer selection. Independent second graph verifier: `python validate_dataset.py`.
