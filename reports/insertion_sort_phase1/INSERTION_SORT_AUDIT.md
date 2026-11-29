# Insertion Sort task audit (CLRS 2.0.3)

## Findings

The remote environment imports CLRS from `/data/cuiyuehan/project/loop_self_correction/clrs`, version `2.0.3`. `clrs.build_sampler` accepts `insertion_sort`; the task is implemented in `clrs._src.algorithms.sorting.insertion_sort` and sampled by `SortingSampler`.

The official algorithm mutates a numeric array internally but probes a linked-list representation of the current order. `probing.array(A_pos)` returns, for every original element identity `v`, the identity of its predecessor in the current sorted order. It is therefore unsafe to treat `pred_h` as a permutation vector or to gather `key[pred_h]` directly. The order can be decoded by following predecessor pointers, or with `probing.predecessor_pointers_to_permutation_matrix`.

For an input of length n, CLRS emits n hints: t=0 is the initial one-element sorted prefix and t=j is the state after completing the outer insertion for original element j. The inner `while` comparisons are performed inside the oracle and do not create additional CLRS hint steps. The final output `pred` equals the last `pred_h`.

| Probe | Stage/type | Meaning |
|---|---|---|
| `pos` | input/scalar | original position `arange(n)/n` |
| `key` | input/scalar | original numeric values; this is not a per-step key register |
| `pred_h` | hint/pointer | predecessor pointer for each original element |
| `i` | hint/mask_one | original identity of the element inserted at the current outer step (`stor_pos`); t=0 is identity 0 |
| `j` | hint/mask_one | original identity of the current outer-loop element; t=0 is 0, then t |
| `pred` | output/should_be_permutation | terminal predecessor pointer |

There are no native CLRS `array`, `phase`, or `done` probes for this task. Array values are a derived view from the original `key` and decoded `pred_h`; explicit phase/done heads can be separate research auxiliaries and must not be claimed as CLRS ground truth. Hints are padded in mixed-length batches, so a per-sample time mask is mandatory.

The oracle uses `A[i] > key`, so equal values are not shifted past one another: the algorithm is stable. The random CLRS sampler draws continuous U[0,1] values, making ties rare; the isolated contract test adds repeated values and verifies stable identity order.

## Contract evidence

`contract_test.py` compares an independent outer-loop implementation against the actual CLRS probes on 108 arrays, including lengths 1, 2, 8, 16 and 32, sorted/reverse/duplicate/negative-value cases. It checks every `pred_h`, `i`, `j`, terminal `pred`, decoded order and stable duplicate identity. Remote result:

```
CLRS_CONTRACT_PASS 108 arrays; every hint and stable identity order checked
```

## Model design before implementation

The new task should use an isolated sequence adapter and never import BFS graph features or pointer/reach heads. The common state interface is:

`State = {pred_logits or pred_probs [B,n,n], i_logits [B,n], j_logits [B,n], hidden [B,n,d]}`.

For hard A/B/A-large, decode a predecessor class per original element and hard one-hot `i`,`j`, then re-embed the three fields. For continuous D/C, feed predecessor softmax rows and soft `i`,`j` masks back with hidden feedback. The encoder receives per-position input features `[key, pos, current decoded predecessor summary, i mark, j mark]` plus global controls; the exact dimensions are recorded in the run manifest.

The primary supervised fields are `pred_h`, `i`, and `j`, masked by valid time. `array` element accuracy is derived from decoded predecessor order and original `key`; it should be reported separately from the pointer loss. A conservative first implementation uses equal-weight pointer CE plus i/j CE, averaged over valid transitions and valid batch samples. `phase` and `done` are excluded from the primary loss because CLRS does not label them. Any optional phase/done auxiliary is a separate ablation.

Corruption must be field-specific and logged. A pointer corruption can create a syntactically valid pointer but an invalid linked list; recovery is conditioned on the pre-corruption state being exact and the corruption actually changing the decoded state. `i`/`j` corruption and hidden Gaussian noise are separate protocols. A sorted final array alone is not evidence of intermediate state recovery: report wrong→correct, correct→wrong, state exactness at t+k, and clean retention. Also compare a recomputation control in which the original input is made available, since the current CLRS input contains the original `key` values.

## Training protocol proposal

Use the requested capacities and the existing BFS optimizer settings (50,000 samples, batch32, 100 epochs, AdamW lr .001, weight decay .01, seeds 42/1234/2025), but derive the loop budget from each sample's valid hint length. Do not copy BFS's graph-depth budget. Start with an A-only CPU/GPU smoke run that checks finite loss, nonzero gradients, t=0 and terminal masks, mixed lengths, duplicate values, and exact terminal decoding. Only after that smoke passes should B/A-large/D/C be queued in independent directories.

No production BFS/DAG file or checkpoint was modified by this audit.
