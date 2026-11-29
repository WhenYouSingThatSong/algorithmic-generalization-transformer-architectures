# Frozen-model steering pilot — preregistered protocol

The recovery audit and independent summary must finish before this pilot runs. All new files stay in `reports/bfs_steering_v1/`. Original checkpoints, formal tests, recovery JSONs and Phase5/6 are read-only.

## Scope and splits

Pilot models: 4L384 D, A, B, C, all seed 42, in that fixed order. This is four models, not a 24-model replication. Checkpoints are the frozen formal `last.pt`; no backbone optimization or weight updates are allowed. Other seeds and the smaller capacity remain covered by the recovery summary, not by this pilot.

Pilot size: n=128. Fit directions on 64 unique graphs from the frozen validation set; select layers/loops/strength on the next 32 unique validation graphs; evaluate once on 128 unique formal test graphs. Graphs are taken in file order, excluding exact graph+source duplicates across every split. Selection depends only on graph structure: a target needs depth >=2 and at least two valid shortest-path parents. All four models use the same graph IDs and target IDs. This controls scale and matches depth exactly within each pair; it does not establish transfer to other graph sizes/depth distributions. A manifest records every graph hash, source ID, target, depth, and alternative parent.

## Matched states and independent verification

Run the model naturally through Loop4. At the predetermined target, overwrite the parent row and reach bit to create four states, leaving all other nodes and hidden identical:

1. Canonical Correct: CLRS canonical parent, reach=1.
2. Alternative Semantic Valid: a different parent with an edge to the target and distance one smaller, reach=1.
3. Semantically Invalid: self parent at a reachable non-source target, reach=1.
4. Pending: self parent, reach=0 (an injected unvisited/pending-style state).

Pending is invalid under the final BFS specification; it is not asserted to be a legal whole-graph intermediate BFS prefix at Loop4. “Clean” refers to the controlled target, not to the whole natural graph. Other nodes can already be wrong. A separate no-injection natural trajectory is evaluated as a recomputation baseline.

An independent CPU queue-BFS verifier computes distances, local parent validity, target chain validity and whole-graph semantic success. It is checked against canonical dataset labels. No model prediction or probe supplies semantic labels.

## Activation locations and time alignment

For batch B, graph size N and hidden width H=384, each site has shape [B,N,H]; intervention modifies only the predetermined target row.

- Parent Read: `p @ base`, isolated in the `[2H:3H]` slice entering `model.input`.
- Transformer layer output: first tensor returned by each of `enc.blocks.layer_0..3`, before later layers/final LayerNorm.
- Local z: encoder output after final LayerNorm, before pointer/reach heads; in continuous models also written into next-loop hidden.
- Continuous Hidden Feedback: raw hidden input to `hidden_input` on C/D only. A/B have no active counterpart.

Loop k activation means the computation taking state k-1 to state k. Injection is after Loop4; the first affected parent-read/layer/z activation is in computation 5. Hidden entering computation 5 is identical across matched states and must have zero difference. First potentially affected hidden input is computation 6. Candidate sites are parent-read/layers/z at loops 5 and 6, and hidden at loop6 for C/D. No hidden-loop5 direction is estimated.

## Direction fitting and confound checks

Candidates: Difference of Means, matched within-graph valid-minus-invalid difference, and a ridge linear classification probe (fixed regularization 1.0, standardized features). Labels refer to independently verified target correctness of the state entering the measured computation, including loop6, where some injected errors may already have recovered. Require at least eight matched graphs and both classes. Orientation is toward valid states.

Report development and held-out balanced accuracy, including canonical-vs-invalid and alternative-vs-invalid subsets, and graph-depth strata. Fit and selection never use evaluation activations, outcomes or labels. At loop5, balanced matched constructions can make difference-of-means and matched differences identical; they are not independent replications.

For each direction method, shortlist one site/loop using development-selection balanced accuracy (ties resolved by fixed site order). Evaluate shortlisted interventions on the development-selection graphs only. Choose the single intervention maximizing mean dirty target validity across loops5..12 minus clean-target regression across the same loops, subject to no more than 2 percentage points of additional clean regression at loop12. Include no steering as a candidate. Ties prefer smaller alpha. The chosen method, direction, layer, loop and alpha are saved before evaluation.

## Interventions and controls

At the frozen site and computation, once only:

`activation' = activation + sign * alpha * fit_clean_RMS * sqrt(H) * unit_direction`

The predeclared alpha grid is `{0, 0.1, 0.3, 0.6}`. RMS is estimated on fit-split valid activations and frozen. No evaluation-label-dependent scaling or error gate is used. All four state conditions receive the same intervention schedule at their graph's same target.

Evaluation controls: no steering; positive; negative; three independently seeded equal-norm random directions; a shuffled-label difference-of-means direction; matched canonical activation patching. Patching uses a privileged correct-reference trajectory and is explicitly **oracle-assisted**. It is an upper-bound/path-localization control, not a deployable detection method. If no steering wins development selection, save `policy_alpha=0`, but still test the best nonzero development configuration as a signed causal diagnostic. Prefer configurations satisfying the clean-retention constraint; if none do, use the best objective and report the constraint failure. This diagnostic is not a recommendation to steer and is not evidence of a beneficial policy. Its site, direction and nonzero alpha are frozen before evaluation.

## Metrics and inference

Record all loops4..12 and all four state conditions, models and controls, with exact denominators and NA for zero denominators. Report dirty semantic recovery, clean semantic retention, cumulative and adjacent-step Invalid→Valid/Valid→Invalid, target parent validity, target parent-chain validity, graph Semantic FS, unchanged alternative-parent retention, and semantic alternative-parent retention. Preserve per-graph arrays for paired confidence intervals and transitions.

Paired graph bootstrap (1000 replicates, fixed seed) estimates positive-minus-no-steering differences at loop12 and curve-average recovery/retention; it is conditional on these four seed42 models, not a confidence interval over training seeds. Random controls are separately reported, not pooled as independent graphs.

Operational checks: hooks with zero displacement reproduce unmodified predictions; injected hidden is identical; all four constructed labels match the independent verifier; graph splits are disjoint; all directions/outputs finite; frozen model weight hashes remain unchanged. Model validity is distinct from a positive scientific effect. A null or damaging intervention is a completed pilot.

## Interpretation and expansion gate

Probe accuracy is predictability, not active error detection. A causal effect requires a comparison with signed/random/shuffled/patching controls and an assessment of clean-state damage, alternative-parent preservation, and ordinary recomputation. One seeded model per group cannot establish cross-seed or cross-capacity robustness; activation coordinates across independently trained models cannot be assumed aligned. Do not directly interpret cross-model raw cosine similarity as a shared mechanism.

After reporting the complete pilot, expansion to 24 models is a separate decision. No such expansion is launched automatically by this script. On resource or I/O failure, completed audits, partial per-model results and explicit failure status are retained.
