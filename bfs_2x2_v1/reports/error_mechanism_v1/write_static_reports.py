from pathlib import Path
import json
ROOT=Path(__file__).resolve().parent
docs={
'MODEL_CAUSAL_GRAPH.md':'''# Frozen model causal graph

All 24 formal configs and checkpoint paths were inspected; see `source_audit/FORMAL_MODEL_MANIFEST.json`. Source hashes and historical directory checks are in `source_audit/SOURCE_AUDIT.json`. New inference uses 4L384 C/D, all three seeds. A/B structural controls have the same parameter inventory but **inactive hidden_input**. A/C have self_correction=false; B/D true. This is a training-condition flag, not a runtime error detector.

```mermaid
flowchart TD
 G["Graph, source, position, reach, Parent diagonal"] --> B["node Linear: base B×N×384"]
 B --> N["adj @ base / degree"]
 P["Previous Parent B×N×N"] --> R["Parent Read: p @ base"]
 B --> R
 B --> I["concat + input Linear"]
 N --> I
 R --> I
 H["Previous hidden: C/D only"] --> HI["hidden_input Linear"]
 I --> E["4 Transformer blocks: LN, attention, residual, MLP, residual"]
 HI --> E
 E --> Z["Final encoder LN: z B×N×384"]
 Z --> Q["q(z) @ k(z).T / sqrt(384)"]
 P --> EB["edge_bias(adj, identity, Parent)"]
 EB --> PL["Parent logits B×N×N"]
 Q --> PL
 Z --> RL["Reach logits B×N"]
 PL --> F["Feedback: C/D soft probabilities; A/B hard values"]
 RL --> F
 Z --> HF["Next hidden: z for C/D; zeros for A/B"]
```

There is no Keep/Update Gate: every node's transformer and output heads run every loop. Unchanged argmax Parent is not evidence of skipped computation. Attention-output patching here replaces the attention module output vector, **not** the attention probability matrix; it does not isolate attention routing.

Parent has three explicit routes: diagonal feature into base (and neighbors), p@base, direct edge_bias. Global `all_parent_routes` zeroes all three for one computation. It does not erase Parent history already encoded in hidden. The target-only p@base ablation is narrower. Reach and static graph inputs remain available.

State at Loop4 means four completed model computations. Inject into the state that enters computation5. Hidden input5 is held identical; the first affected parent_read, block outputs, attention and z are in computation5. Hidden input6 can first carry the changed computation5. Capture shapes are B×N×384, target slices B×384. Parent logits are B×N×N and retained target rows are B×N. Node index refers to the same graph vertex at all layers and loops.
''',
'CAUSAL_VARIABLE_CONTROLS.md':'''# What the interventions do and do not identify

The low-dimensional correctness variable is **not presumed identified**. Whole-vector site interchanges test state dependence. They can transport Parent identity, graph information, progress and a ready-to-use answer. In particular z patches also change keys and queries; a target-node replacement can affect other nodes' logits.

Conditions include canonical→alternative (valid→valid), invalid-nonedge→invalid-distance (invalid→invalid), correct↔incorrect, shuffled graph donors, wrong target positions, and random displacements with exactly the matched donor displacement norm. Random controls are calibrated per graph and site without tuning to outcomes. Shuffled donors are deterministic one-position graph permutations. Full-vector interventions are deliberately reported separately from DAS and correctness-subspace interventions.

Minimal graph counterfactuals hold the chosen Parent ID and feedback fields fixed while deleting its edge. Placebo removes a different target edge, preserves legality and all distances, and matches the number of changed adjacency cells. These are not perfectly matched degree/location interventions; the model can detect missing adjacency directly. Parent+full graph+source determine the semantic label, so an oracle structural verifier necessarily classifies it perfectly.

Path pilot includes ordinary site ablations, recipient/clean target-layer restoration and a two-pass limited path experiment. For the latter, first remove target p@base and record the resulting target layer1 output. In a second run on the original recipient, replace the full layer1 tensor with recipient activations except for that altered target vector. Non-target layer1 outputs are clamped, as are upstream direct edge_bias inputs in the recipient run. This isolates the effect delivered at that receiver, **not** every microscopic path inside attention/MLPs. Downstream cross-node interactions remain live. Full-layer identity replacement is a numerical control.

No separately isolated candidate subspace was established in advance. Candidate-subspace ablation/restoration and DAS require the stated evidence gate; empty numeric values must not be interpreted as zero effect.
''',
'REPRODUCE.md':'''# Reproduce the independent diagnostic pilot

Remote repository: `/nfs-data/sdd/cuiyuehan/loop_self_correction/algorithmic-generalization-transformer-architectures`.
Run from `bfs_2x2_v1/reports/error_mechanism_v1/`. Remote interpreter: `/data/cuiyuehan/conda/envs/clrs-new/bin/python`; Python 3.12 with torch, lightning, numpy, scipy, sklearn and pandas. Inference imports scientific dependencies before repository paths and uses two CPU threads. There is no optimizer, backward call or weight update in inference. Parameters have requires_grad=False and are hashed before/after each model stage.

1. `python make_pairs.py` regenerates diagnostic graphs using the archived earlier `../state_transition_v1/source_snapshot.zip` only to exclude historical graph IDs. Do not regenerate over an established run; use a copied output directory for a fresh replication.
2. `python -I -B causal_runtime.py` benchmarks and checks a read-only hook.
3. `python -I -B audit_sources.py` records the 24 formal model configurations and source hashes.
4. `python -I -B run_experiments.py --stage representation` resumes by completed model/size/split NPZ. Files are emitted only after the split completes. A missing/failed partial NPZ must be quarantined in a new filename before resume, never mistaken for a completed split.
5. `python -I -B run_experiments.py --stage causal` runs fixed first-eight-graph causal/reuse controls after representation validation. It trains nothing and makes no evaluation-based parameter choices.
6. On a workstation with sklearn/numpy/scipy/pandas: `python analyze_probes.py`; `python analyze_transfer.py`; `python analyze_results.py`; `python summarize_probes.py`; `python render_reports.py`; `python package_results.py`.

Sources: each CSV carries its source NPZ basename; causal rows also carry raw_intervention_index. Match it to raw NPZ `metadata` and `graph_index`; map to `STATE_PAIRS_MANIFEST.csv` and `data/n{n}_evaluation.npz`. Representation NPZ has graph_index, condition, sites, activations and complete decoded node Parent/Reach and validity trajectories for injected states4–12. Target Parent logits are stored for outputs5–12. Original checkpoint tensors are never copied into results.

Primary probe fit uses 64 graph families/size, development32, evaluation128. Each has 7 variants. Pending is excluded from correctness/probe primary analyses. No formal-test graph is used to train a probe or select a layer. All scalers fit on probe-fit data only; regularization is fixed. Logistic C=1/liblinear; ridge alpha=1; mean-difference direction after fit-only standardization. Ridge and mean-difference scores use a sigmoid mapping, not a fitted calibration step. Calibrations are diagnostic, not posthoc test tuning.

Loop5 prediction targets refer to state4 and subsequent outputs5–12; Loop6 targets refer to state5 and outputs6–12 (seven remaining updates). Activations are computed during the next update, not an external detector available before that forward computation. Natural pre-injection hidden5 is a negative control.

Rates always retain numerator/denominator. NA means denominator=0 or an undefined one-class AUROC/AP/BA. Graph-paired bootstrap conditions on one trained model, never substitutes for seed variation. Sample SD uses ddof=1 across the three training seeds. Causal first-eight graph samples are diagnostic, not large-cohort estimates.

Reproduction does not require a GPU. The existing DFS any-idle-GPU queue is unrelated and remains running. No other-user process was terminated, and no NFS mount was changed.
'''
}
for name,body in docs.items():(ROOT/name).write_text(body,encoding='utf-8')
print('STATIC_REPORTS_WRITTEN',len(docs))
