# Frozen model causal graph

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
