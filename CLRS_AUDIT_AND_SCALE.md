# CLRS audit and BFS scale run, 2026-11-21

Remote project: `/nfs-data/sdd/cuiyuehan/loop_self_correction/new`.

## Confirmed defects in previous adapters

1. BFS hints are padded with zeros along time. In a 32-graph n=8 sample, 97.27% of the final padded pointer labels were zero, and only 12.11% matched the real output. Per-sample valid last hints matched outputs exactly. Both old training and evaluation used padded labels. Old high BFS scores must not be reported as task accuracy.
2. An independent audit of the nine old checkpoints on 128 graphs, fixed 16 inference steps, scored only 14.45%-23.83% true-output node accuracy. This is an audit protocol, not a replacement formal comparison. The previous near-perfect C score does not establish superiority.
3. DFS recurrence carried pi alone, omitting color, stack and control position. A 32-graph audit found 221 occurrences of the same pi with different next pi. A deterministic discrete pi-only recurrent state cannot represent those transitions. C's soft probabilities could carry hidden information, but are not a substitute for explicit complete algorithm state.
4. Evaluation used oracle hint length, reused the validation generator seed, and disabled corruption in eval mode. It could not support claims about unseen-test recovery.
5. Old linear input, pointer head and embedding table depended on n. DFS seed 42 also used a different batch size after OOM.

Evidence on server: `logs/audit_old_clrs.json`; audit source: `experiments/audit_old_clrs.py`.

## BFS scale v1

This is a new CLRS task adaptation using the unchanged TransformerEncoder in new/Simtransformer, not an exact paper reproduction. It replaces the defective experimental adapter. Arithmetic VALUE fields are replaced by BFS pi/reach fields. No claim of full input-adaptive stopping: inference is evaluated at explicit n/2, n, 2n budgets without oracle lengths.

- Train n=16, evaluate the same checkpoint at n=16/32/64.
- A/B/C each use seeds 42, 1234, 2025; 3000 updates, batch 16, hidden 128, 2 layers, 8 heads, AdamW lr 3e-4, clip norm 1.
- Shared node/neighbor features and pairwise pointer scoring have no n-dependent trainable dimensions; no untrained padded pointer classes.
- Recurrence carries directly supervised pi and reach. A/B forward states are categorical with straight-through gradients. C states are continuous probabilities.
- A uses clean rollout loss. B adds a random discrete field corruption-recovery transition from a clean teacher state to its correct next state. C adds a Gaussian-logit corruption-recovery transition. Corruption rate .05; the auxiliary loss has weight 1. This is a design choice and gives B/C extra supervision, so compute and objective differences must accompany any comparison.
- Padded time entries are never targets. Each graph's valid final state is treated as absorbing for extra training steps.
- Validation seed 810001 (128 graphs); test seed 910001 (512 graphs/size), shared across groups and training seeds. Final pointer metrics use CLRS outputs, reach uses valid last reach hint.
- Evaluate clean and single-intervention rates 0/.1/.3 for ALL groups, including A, at fixed public budgets. Report pointer node/graph accuracy, reach accuracy, joint graph accuracy. Conditional recovery counts only graphs correct before intervention whose decoded state actually changed. Empty denominators yield null.
- Dense CLRS sampler distribution is unchanged. Larger n alone does not guarantee greater graph diameter. These runs test that distribution's size generalization, not all hard graph families.
- Three workers on GPUs 4/5/6, sequential seeds per group. Each training run automatically evaluates before the next seed. The controller creates a mean/sample-standard-deviation summary after workers finish. Failed jobs get explicit FAILED markers.

Remote results: `runs/bfs_scale_v1_n16/<group>_seed<seed>/` (config, console log, last checkpoint, evaluation JSON, DONE/FAILED), plus queue.log and summary.json.

## Checks passed before launch

- A/B/C forward and backward at n=8; inference shape compatibility n=8/16/32/64.
- Padded labels can be changed without changing training loss.
- Evaluation ignores trajectory labels and lengths when producing predictions.
- Gradients reach the supervised pointer head.
- Corruption is active in evaluation, including A when explicitly requested.

No new-scale performance claim is made before completion. Previous artifacts are retained as diagnostic evidence, not merged with new results.
