# CLRS Insertion Sort Phase 1

This directory contains read-only audit notes and an isolated contract test. It does not import or modify the BFS/DAG training entrypoints.

## CLRS 2.0.3 contract

`clrs.build_sampler('insertion_sort', ...)` resolves to `clrs._src.algorithms.insertion_sort` and `SortingSampler`.

Inputs:

- `pos`: normalized original positions, `arange(n) / n`.
- `key`: the original array values, one scalar per node.

Hints have length `n` for an input of length `n`:

- `pred_h[t]`: predecessor pointers indexed by original element. `pred_h[t][v]` is the original-index predecessor of element `v` in the current sorted linked list; the first element points to itself. It is **not** a permutation vector. `pred_h[0]` is the predecessor encoding of the initial one-element sorted prefix, with not-yet-inserted elements left in their CLRS pointer convention.
- `i[t]`: one-hot at the original index of the inserted element after the round (`stor_pos`). At t=0 it is original index 0.
- `j[t]`: one-hot at the original index used by the outer loop. At t=0 it is original index 0; at round t it is t.

The final output `pred` equals `pred_h[length - 1]`. To recover the sorted sequence, follow the predecessor pointers (or use `probing.predecessor_pointers_to_permutation_matrix`) and then gather the original `key`; direct indexing `key[pred_h]` is incorrect. CLRS does not expose a separate array-value hint. `key` is the original input and is not the current key scalar. The implementation uses `A[i] > key`, so equal values preserve their original order (stable sort). The inner `while` is executed inside the oracle between hints; it is not represented as additional CLRS time steps.

This means a Loop Transformer migration must use CLRS fields as the ground truth. An explicit `phase`/`done` head can be an auxiliary research extension only; it must not be presented as a native CLRS field. The final hint is an absorbing terminal state for any extra evaluation steps, but extra-step training is a separate ablation.

## Proposed isolated groups

The existing BFS model is not reused for heads or graph features. A new sequence encoder emits per-position state plus global control features. A/B/A-large use hard categorical feedback from array permutation, i, and j. D/C use soft permutation and soft masks with hidden feedback. Loss is computed on the CLRS fields, with array-state accuracy derived from `key[pred_h]` and optional direct value readout kept as a separately named extension.

- A: 2L/256/16, discrete, clean.
- B: 4L/384/16, discrete, corruption.
- A-large: 4L/384/16, discrete, clean.
- D: 2L/256/16, continuous, no hidden noise.
- C: 2L/256/16, continuous, hidden noise.

Training should use CLRS trajectories with per-sample valid hint lengths and mask padded time. It must not copy BFS's fixed graph loop budget.
