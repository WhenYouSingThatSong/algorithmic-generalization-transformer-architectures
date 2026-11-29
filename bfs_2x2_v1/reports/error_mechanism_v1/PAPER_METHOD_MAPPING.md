# Paper method mapping — read before experiments

Access: 2026-11-27. Six arXiv HTML full texts and the 28-page DAS PMLR PDF were downloaded. Main methods/results/limitations were read, not only abstracts. Local `papers/` contains source HTML/PDF and extracted text. The connected search service returned an authentication error; direct HTTPS requests succeeded. Token findings are hypotheses to test in BFS, not evidence about BFS.

## 1. Internal Confidence Signals

Source: https://arxiv.org/html/2604.22271 (v2), §§3–4, methods appendix.

1. Object: Gemma-3-27B question answering and verification, Qwen replication, TriviaQA/MNLI; post-answer newline (PANL) residual activations, not graph nodes.
2. Methods: regularized logistic probes; comparisons with answer log probabilities/verbal confidence; verification and answer-change/correction targets; answer-embedding corruption, mean ablation, clean activation restoration.
3. Intervention: answer embeddings replaced by position-specific means; individual token/layer activations restored or ablated. LAT/PANL joint ablation tests redundancy.
4. Metrics: AUROC, ECE, verification sensitivity d′, answer-change and correction success; causal restoration relative to clean/corrupted runs.
5. Limits: decodable downstream positions can have no causal rescue; PANL sufficiency is not necessity; redundant signals; verification prompts and answer generation differ from spontaneous repair. Correction after changing is a different target from detection.
6. BFS transfer: compare activation probes to explicit-state/logit features and test signed/patch interventions. BFS has no verbal confidence or PANL equivalent.
7. Changes: graph-disjoint splits, per-node semantic verifier, current parent/next update/retention targets; patch first computation influenced by injection. Use Parent logits, entropy and margin instead of token verbal confidence.
8. Alternatives: Parent ID, structural adjacency, confidence, injected-type cues and ordinary recomputation can explain a useful probe. No language-model detection conclusion transfers automatically.

## 2. Distributed Alignment Search

Source: https://proceedings.mlr.press/v236/geiger24a/geiger24a.pdf, §§3–5 and discussion.

1. Object: hierarchical equality feed-forward networks and a controlled NLI language model.
2. Methods: learn an orthogonal change of basis by gradient descent, perform interchange in selected orthogonal subspaces, rotate back; compare low-level interventions with explicitly specified high-level causal interventions.
3. Intervention: donor values in an aligned subspace replace recipient values; complement remains recipient. Backbone is fixed while alignment is learned.
4. Metric: interchange intervention accuracy (IIA), not ordinary probe accuracy; localist vs distributed alignments and decomposition controls.
5. Limits: NLI relation alignment can decompose into word-identity representations. High IIA does not by itself establish an abstract relation code. Results depend on high-level variables, intervention distribution and dimension/search budget.
6. BFS transfer: possible for hypothesized parent identity, confidence/progress and validity variables; a high-level next-state counterfactual must be defined first.
7. Changes: legal BFS answers are sets, not one canonical ID; donor/recipient graph and node alignment; correctness cannot change while all determining inputs stay fixed. Do not optimize a projection to copy the donor's correct answer then call it error detection.
8. Alternatives: identity or structural information can realize the same intervention target. DAS is gated on reproducible incremental signal; otherwise report not executed.

## 3. Shared Weights, Selected Computations

Source: https://arxiv.org/html/2609.39892, §§3–6.

1. Object: graph-walk/other sequential tasks in looped transformers; selected graph backbones and Ouro task adaptations. Graph-walk tokens are not BFS node-state updates.
2. Methods: freeze backbone F, learn token-wise map J; graph J has diagonal + rank-48 + bias. Compare one-hop/two-hop targets and composition; exchange attention patterns versus whole attention outputs.
3. Intervention: F(J(h)); pattern α_donor V_recipient versus whole α_donor V_donor; reverse patches and wrong-loop/unrelated-source controls.
4. Metrics: intended next-hop exact match, controlled composition accuracy, graph-bootstrap uncertainty, per-backbone effects.
5. Limits: controllers deteriorate under repeated use; mechanism backbones were selected for relevant algorithms; some LLM experiments first fine-tune backbone. Accessible transitions depend on training supervision.
6. BFS transfer: frozen-state perturbations and attention-output patches are feasible; J cannot be assumed to detect errors.
7. Changes: BFS includes explicit soft Parent/Reach plus hidden reinjection; output is an N-way pointer per node. Changing attention output also moves content, so output patch is not an attention-routing-only test.
8. Alternatives: controller may alter computation progress or supply answer content. Current task forbids backbone adaptation and gates learned J on prior causal evidence.

## 4. Compute, Retain, Reuse

Source: https://arxiv.org/html/2610.19768, §§2–5,7.

1. Object: controlled finite-state-machine execution and a limited external recurrent maze check.
2. Methods: same-checkpoint loop readouts, full-vector source/base interchange with simulator-defined counterfactual suffix, output caching versus hidden freezing at a scheduled first-readable frontier; delayed freezing.
3. Intervention: copy a donor state at a position/loop, or repeatedly write back a captured hidden state while other positions evolve. Cache is external readout only.
4. Metrics: endpoint joint correctness, whole-trajectory/suffix exactness, all-position readout; model means separate from trace counts.
5. Limits: full-vector interventions do not identify a unique code, microscopic aging cause or general repair; freezing may also freeze timing/order features; finite-window retention is not convergence. Training controls are not all FLOP-matched.
6. BFS transfer: directly motivates separate output cache, Parent feedback freeze and hidden freeze with explicit scopes.
7. Changes: BFS has no known position=k computational frontier. Fixed-loop schedules must be distinguished from verifier-assisted first-correct schedules. Freeze a target vs all nodes separately; report effect on other nodes.
8. Alternatives: clipping/fixing outputs trivially prevents visible changes without internal retention; hidden freeze may cause state/feedback mismatch rather than prove lost knowledge.

## 5. Beyond the Training Horizon

Source: https://arxiv.org/html/2609.33144, §§3–6 and intervention conventions appendix.

1. Object: knowledge-graph, polynomial and finite-state sequential composition in MR-Loop/DR-Loop configurations.
2. Methods: attention/logit-lens trajectory analysis, entity and relation state swaps, live–consumed and fresh–aged mean residual directions with equal-norm random controls, transfer to later positions.
3. Intervention: replace live states with consumed states and restore a residual cue; subtract cue from live states; replace entity register/frontier states and evaluate receiver's next relation.
4. Metrics: hop accuracy, counterfactual continuation, next-hop scores, decodability vs composition usability, native first-error recovery.
5. Limits: MR/DR configurations differ in several architectural/training factors; peak decoding across loops differs from fixed-exit success; mechanisms are task/checkpoint dependent and finite-horizon.
6. BFS transfer: hidden age swaps and continued-computation comparisons are meaningful hypotheses; an identity-preserving fresh–aged direction could be tested later.
7. Changes: use same graph/node and concrete Loop4/6 hidden states; distinguish explicit Parent feedback from hidden; no assumed live/consumed BFS variable or monotone frontier.
8. Alternatives: changes in confidence, layer normalization, numerical magnitude, parent identity or graph degree can produce apparent aging effects.

## 6. Path Patching

Source: https://arxiv.org/html/2304.05969, §2 and §7.

1. Object: language-model induction and GPT-2 behavior localization.
2. Methods: reference/resampled input pairs; patch candidate mediators or selected computational paths, holding other inputs to reference values; compare iterative circuit hypotheses.
3. Intervention: node or edge/path-mediated activations, with clean/corrupt computations and controlled off-path values. Ordinary whole-layer swapping is not automatically path isolation.
4. Metrics: behavior/logit/loss effects under hypotheses; sufficiency/necessity-style localization relative to reference behavior.
5. Limits: hypotheses and input distribution determine interpretation; interacting/redundant routes can defeat single-site necessity tests; computational graph choices and off-distribution replacements matter.
6. BFS transfer: isolate old-Parent→read→encoder→q/k route and direct Parent→edge_bias route; compare restoring a downstream receiver after upstream ablation.
7. Changes: p@base is only one of three Parent inputs. Target-node intervention affects all downstream attention positions; path-specific restoration must explicitly hold other branches fixed. Label simple patches as site interventions.
8. Alternatives: direct answer transfer, incomplete ablation and restored magnitude can masquerade as a correctness pathway.

## 7. Activation Patching Best Practices

Source: https://arxiv.org/html/2309.16042, §§3–6.

1. Object: factual recall and IOI, with docstring/greater-than checks in language models.
2. Methods: compare Gaussian noise to symmetric token replacement, probability vs logit difference/KL, individual versus multi-layer sliding-window patches.
3. Intervention: token corruption and activation restoration; the corruption type and corrupted position are varied explicitly.
4. Metrics: localization profiles, detected positive/negative circuit components and output metric changes.
5. Limits: probability floors hide negative effects; joint window patches can amplify nonlinearly; no universal corruption/metric is guaranteed valid.
6. BFS transfer: use structured nonself-invalid Parent replacement, valid-valid/invalid-invalid controls, equal-norm random displacement; save complete target logits.
7. Changes: semantic-valid Parent set may contain multiple IDs. Report valid-set logit margin and probability mass plus discrete recovery/retention, rather than canonical probability alone.
8. Alternatives: zeroing a channel is OOD, and one-hot intervention can conflict with continuous hidden. Report raw effects and norms; never infer error-detection specificity solely from a rescue score.

## Decision rule

No paper supplies evidence of a BFS error detector. Representation, state dependence, correction, retention, reuse and routing remain distinct. A candidate must beat input/confidence/progress baselines on graph-held-out data and replicate beyond one seed before a low-dimensional causal search or steering expansion. Whole-activation/site interventions are useful recalculation controls even when that gate fails; they must not be presented as verified correctness-subspace swaps.
