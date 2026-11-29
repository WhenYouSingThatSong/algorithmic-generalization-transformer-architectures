# Frozen BFS causal pilot — locked protocol

Written before inference on newly generated diagnostic evaluation graphs. No backbone training or parameter updates. Existing model/config/data/Phase5/Phase6 files are read-only. All new outputs stay in this directory.

## Cohort, splits, resource scope

4L384 C/D × seeds42/1234/2025 × n32/n128. For each size: 64 fit graphs, 32 development graphs, 128 final evaluation graphs. Generate new undirected ER(p=.25) graphs, with model-required self adjacency, random source and uniform node positions, using fixed split-specific NumPy seeds. This matches the observed frozen graph family, not the exact historical CLRS random-number stream. Independent queue BFS supplies distances/canonical parent. Exclude exact graph/source hashes from historical diagnostic/test sources and across new splits. Relatives created by an edge counterfactual remain in the same graph group/split.

Primary matching requires a target at distance≥2 with two valid parents, a nonself invalid same-depth-parent candidate (wrong distance) and a nonedge candidate. Randomize alternative parent selection. Target/graph/source/depth are shared across conditions; illegal self-parent is not the primary invalid condition. Confidence is a fixed .9 max-probability categorical row with uniform remaining mass; same-spectrum parent swaps have equal L2 distance. Reach=1 for all principal valid/invalid cases. Pending alone uses reach=0 and is excluded in primary correctness leakage analyses.

Conditions: canonical, alternative valid, invalid wrong-distance, invalid missing-edge, pending; graph counterfactual removes the selected alternative edge in both directions while retaining another shortest parent and all BFS distances; placebo removes another target edge to a non-parent-depth node, preserving legality and distances. This changes local degrees/structure and is not a perfect identification design.

CPU-only fallback uses 2 Torch threads and small microbatches when all GPUs have external processes. First benchmark 1 graph at each size, verify hooks and measure cost. Full representation cohort retains 128 evaluation graph pairs/size if feasible. Expensive causal/path/reuse interventions use a fixed first-8 evaluation graph subset per size, independent of correctness/outcome. If compute is prohibitive, save completed models/stages with exact counts; never extrapolate missing results. No use of other users' GPUs or termination of their work.

## Time and labels

Run naturally to Loop4, inject target state, leave other rows and hidden identical. Capture computations5 and6; hidden input5 is identical between conditions and is a negative control, not an error direction. Current semantic label refers to state entering that computation; next-change compares predicted Parent with current Parent; next improvement means invalid→valid. Eight-step recovery/regression outcomes use actual Loop5–12 trajectories and condition-specific eligibility.

## Probes

Sites: parent_read, layer0–3 outputs, z, hidden input (hidden5 negative control), attention output layer1 (small prespecified causal site). Linear ridge classifier, L2 logistic regression (C=1, fixed), Difference of Means. Standardization/scaling learned on fit only. No evaluation layer/strength tuning. Baselines: majority; raw Parent/target/source ID, reach, degrees, target BFS distance and parent-diagonal/confidence; output logit confidence/entropy/margin; previous Parent change; combined inputs+logits+loop/progress. Also an explicit oracle structural-validity baseline using candidate-parent edge and BFS distance, clearly not a deployable learned detector. Hidden-plus-baseline probes assess incremental information. Report AUROC/AP/BA/Brier/ECE, counts, pending-excluded and alternative-vs-invalid subsets. Size/seed transfers use fixed coordinates and fit preprocessing; failure to transfer across unaligned models is not proof of absence.

Probe probabilities and calibration come from the trained readout, no test calibration. Single-class targets give NA AUROC/BA where appropriate. Select one candidate only on development incremental AUROC and validity/identity controls. DAS/steering gate: reproducible incremental correctness information across seeds, no trivial type/identity explanation, and a matched causal effect over random controls. If unmet, mark DAS/steering not executed.

## Causal controls

Fixed site/loop pilot (not selected by evaluation): computation5 parent_read, layer1 output, attention1 output; hidden input6. Whole activation canonical↔invalid swap, valid↔valid, invalid↔invalid; matched random equal-norm displacement, shuffled graph donor and wrong-node donor. Save before/after logits. These are site interventions, not proof of isolated correctness variables.

Path controls: target parent_read zero, all three explicit Parent routes off (node diagonal feature, p@base, edge_bias Parent feature), hidden input zero, p@base ablation followed by restoration of clean layer1 output as a limited mediation control, and a direct-output clamp with unchanged internal rollout. Compare changes in dirty recovery and clean retention, Parent change probability, legal-alternative pointer preservation, graph FS and strict parent chain. Whole hidden swapping can transport answer content.

Reuse on natural trajectories: no intervention; output cache atLoop4 (readout only, feedback untouched); target Parent-feedback freeze fromLoop4; target hidden freeze fromLoop4; fixed hidden swap using same-nodeLoop2 before computation5; delayed hidden freeze atLoops5/6/8. Report Loop4-valid and Loop4-invalid strata but do not choose intervention based on oracle labels. Also oracle-first-correct delayed freeze, if executed, must be separate and explicitly oracle-assisted. No claim of future stability beyond observedLoop12.

## Statistics and stopping

Raw graph-indexed arrays retained. Per model/seed/size/condition rates have integer denominators. Bootstrap graph pairs within a fixed model only; seed mean±sampleSD over three training repeats. No search expansion based on final evaluation, no positive-only reporting. Partial CPU completion is a resource limit, not evidence of absence. Conditional gated methods get explicit not-executed status, no fabricated metric rows.

## Execution clarification before final analysis

Additional CPU-only replay records the true natural model Parent change fromLoop3 toLoop4. The initially collected computation5 feature compared the injected state withLoop3 and was therefore contaminated by the injection. Final analysis substitutes raw/*_prior.npz flags; initial exploratory probe tables are archived and excluded from final selection/results. Computation6 retains the actual state4?5 model update. Exact matched injection confidence/entropy/margin are analytically restored in the analysis view to avoid float32 reduction-order artifacts being magnified by standardization. Raw inference NPZs remain unchanged.

The fixed causal pilot additionally includes all-Parent output cache as a readout-only control, two-pass receiver-clamped path patching, and clearly labeled oracle-first-correct hidden freezing with delays1/2/4. These conditions were set before causal results were available. The unassisted main conditions never use correctness labels to select targets.

Oracle delayed-freeze supplement: in addition to first correctness at/afterLoop4 in the main pilot, run from initialLoop0 to observe the true first-correct state and delays1/2/4. This is an explicit diagnostic, not an autonomous gate, and is reported separately.
