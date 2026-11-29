# Unlocking: source-backed reproduction preparation

Paper: https://arxiv.org/html/2510.14095v1#A2.SS5

Repository: https://github.com/Awni00/algorithmic-generalization-transformer-architectures

Audited commit: `52dd950dce8d32a8e72513999cac5a310e01ca53`.
All tracked files in the original checkout and `new` are byte-identical.
The existing BFS scripts are additional adapters, not modifications to the
paper's original tracked implementation.

## Confirmed parameters and provenance

| Parameter | A | B | Evidence |
|---|---|---|---|
| Positional encoding | DeBERTa | DeBERTa | Paper Appendix B.5 |
| Layers / heads / hidden | 2 / 16 / 256 | 4 / 16 / 384 | Paper Appendix B.5 |
| Batch size | 32 | 32 | A released checkpoint; B example YAML |
| Epochs | 100 completed | 100 configured | A epoch=99, global_step=156300; B YAML |
| Fixed training data | 50,000 DAGs | 50,000 configured | Checkpoint / YAML |
| AdamW learning rate | 0.001 | 0.001 | Checkpoint / YAML |
| Weight decay | 0.01 | 0.01 | Checkpoint / YAML |
| LR schedule | none | none | Checkpoint / YAML |
| Dropout | 0.1 | 0.1 | Checkpoint / YAML |
| Causal attention | true | true | Checkpoint / YAML |
| Teacher forcing / fast path | true / true | true / true | A checkpoint (fast flag absent in neighboring YAML); B YAML |
| Explicit correction | absent | enabled | Checkpoint / YAML |
| Correction probabilities | N/A | batch .05 / token .5, last strategy | B YAML |

Original task: modular ADD on DAGs, modulus 23, training nodes 32, maximum
depth 6, 6 leaf nodes, fan-in 1..3. Validation config: 1000 DAGs, nodes 128,
maximum depth 36. Paper OOD evaluation spans nodes 8..128.

With one device, no dropped final batch and no gradient accumulation:
`ceil(50000/32) = 1563` updates/epoch; 100 epochs gives 156300 updates.
This matches the released A checkpoint. It is not equivalent to BFS v2's
1000 updates with freshly sampled batches.

## Prepared artifacts

- `strict_unlocking_A/`: A configuration extracted from actual released checkpoint.
- `strict_unlocking_B/`: B configuration from released example YAML; architecture
  cross-checked with paper. Full B run metadata remains unverified.
- `strict_unlocking_preparation/source_audit.json`: source comparison and checkpoint metadata.
- `strict_unlocking_preparation/manifest.json`: provenance, changes and unresolved items.

Only operational dataset paths and logging destination are changed. Launch must
use offline logging rather than sending data to the authors' W&B account.
No core model files were edited, and no full training was started by preparation.

## Limits that must remain explicit

1. These are original DAG task configurations, not BFS configuration files.
   BFS changes the task and architecture interface and must be called a transfer.
2. C (continuous + correction) is a new experiment, not a reported paper arm.
3. The checked release supplies an A checkpoint, but no corresponding B run
   checkpoint or complete original generated datasets/seeds. Do not call B's
   sample YAML verified run metadata or promise bitwise reproduction.
4. User-requested seeds 42, 1234, 2025 differ from released A seed 1584791061.
   They are repeat experiments under the same settings, not the identical run.
5. A and B Figure 4 best models have different capacities. A matched-capacity
   correction ablation is a separate experiment, not an exact Figure 4 repeat.
6. Original code uses supplied depth budgets in evaluation; convergence stopping
   and randomized terminal-state extension are not added to reproduction arms.

Scope is now resolved: the user chose BFS transfer with transferable paper
settings aligned. The original DAG configurations remain provenance references,
not launched DAG jobs. See ../BFS_PAPER_ALIGNED_PROTOCOL.md for the active run.
Preparation does not turn B's example YAML into verified historical run metadata.
