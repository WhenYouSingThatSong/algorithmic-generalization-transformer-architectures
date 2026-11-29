# BFS adaptation v2

Remote source: `/nfs-data/sdd/cuiyuehan/loop_self_correction/new/bfs/clrs_bfs_v2.py`.
Results: `/nfs-data/sdd/cuiyuehan/loop_self_correction/new/runs/bfs_v2_n8`.

## Scope and provenance

This is a BFS task adaptation using the unchanged `new/Simtransformer` encoder,
not an exact reproduction of the arithmetic architecture or paper hyperparameters.
Old v1 scripts and checkpoints are retained. The graph encoder and dynamic
pointer head are adaptations. Hidden size 128, 2 layers, 8 heads, no position
encoding, noncausal attention, dropout 0; AdamW 3e-4, batch 16, 1000 updates.
Seeds: 42, 1234, 2025. Train n=8; test n=8/16, 128 graphs per size.
Validation seed 810002 (64 graphs); test seed 910002. No best-test-step selection.

## Training

- A: clean adjacent teacher transitions with categorical pi and binary reach.
- B: identical transitions/objective, with input corruption on a batch coin flip
  (0.05). Newly reached nodes in the input state are candidates (BFS counterpart
  of original `last` strategy). Each candidate is selected with probability 0.5;
  pi and reach are replaced with legal random values, possibly the original value.
  This field mapping is a BFS design choice, not literally arithmetic VALUE.
- C: full continuous hidden-state rollout. Each recurrent hidden output is
  decoded and supervised against pi/reach at the corresponding algorithm step;
  hidden state and soft semantic fields feed the next step. No argmax in the
  training feedback. On the same corruption schedule, add Gaussian noise to
  selected recurrent hidden vectors with sigma 0.1 times RMS (floor 0.1).
  This is a research extension. C differs from A/B in representation AND
  teacher forcing versus rollout, and cannot isolate correction by itself.
- No extra auxiliary recovery loss or random terminal extension.
- H hints include initial state; train max(H)-1 transitions. Short samples
  retain their valid terminal state to this batch horizon, matching the DAG
  batch-depth convention. All-initial/terminal batches have one identity step.
  Raw time padding is never supervised. No added self-transition for the
  longest nontrivial sample.

## Evaluation

Independent final pi outputs are the reference. Reach references the last valid
hint, whose terminal consistency is independently checked against BFS.
Store node accuracy, exact parent-graph accuracy, reach accuracy, joint graph
accuracy, and the entire step curve. Exact parent matching follows CLRS and may
penalize an alternative valid shortest-path tree.

Two explicitly separated budgets:

1. Oracle-depth budget: dataset-wide max(max(1,H-1)) + 1 transitions. Original
   DAG training takes D+1 transitions and default evaluation D+2, hence surplus
   one after mapping BFS initial hints. This is a documented migration choice,
   not a claim about every paper run. It uses oracle trajectory lengths.
2. Fixed budgets n/2, n, 2n: prediction and budget do not use hint trajectories.

No convergence stopping. No random terminal extension. Their implementation
and retraining are deliberately deferred as separate ablations.

Recovery is a separate controlled diagnostic: inject matched random discrete
semantic-field damage into a teacher terminal state; count only samples whose
decoded state actually changed. Compare four subsequent steps with an undamaged
control. C retains its model-produced hidden state, so this is explicitly NOT
free-rollout recovery or a matched hidden-noise intervention. Native C hidden
noise recovery would require a separate protocol.

## Validation gate and execution

Independent synchronous BFS checks all teacher transitions at n=8/16/32/64.
Test invariance to time-padding labels, fixed-budget independence of hints,
gradients through C's actual hidden recurrence, categorical A/B feedback.
Tiny-set learning must reach 100% joint accuracy on eight fixed graphs at the
TRAINED horizon. Extra-step performance is recorded separately: terminal
stability is an experimental outcome, not a reason to add training steps.

The queue stops on any failed check. All nine training/evaluation jobs run
sequentially on CPU (two Torch threads), because the GPUs were occupied at
launch. `summary.json` reports mean and sample standard deviation for completed
seeds, with the count explicit. No automatic n=16 scale-up is performed before
reviewing the n=8 results and implementation checks.
