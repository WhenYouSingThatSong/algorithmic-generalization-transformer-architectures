# Numerical and semantic validation

| group   |   seed |   n |   read_only_max_abs |   identity_max_abs |
|:--------|-------:|----:|--------------------:|-------------------:|
| C       |   1234 |  32 |              0.0000 |             0.0000 |
| C       |   1234 | 128 |              0.0000 |             0.0000 |
| C       |   2025 |  32 |              0.0000 |             0.0000 |
| C       |   2025 | 128 |              0.0000 |             0.0000 |
| C       |     42 |  32 |              0.0000 |             0.0000 |
| C       |     42 | 128 |              0.0000 |             0.0000 |
| D       |   1234 |  32 |              0.0000 |             0.0000 |
| D       |   1234 | 128 |              0.0000 |             0.0000 |
| D       |   2025 |  32 |              0.0000 |             0.0000 |
| D       |   2025 | 128 |              0.0000 |             0.0000 |
| D       |     42 |  32 |              0.0000 |             0.0000 |
| D       |     42 | 128 |              0.0000 |             0.0000 |
| A       |     42 |  32 |              0.0000 |             0.0000 |
| A       |     42 | 128 |              0.0000 |             0.0000 |
| B       |     42 |  32 |              0.0000 |             0.0000 |
| B       |     42 | 128 |              0.0000 |             0.0000 |

Tolerance: max absolute error <1e-5. Models are eval(), no_grad(), requires_grad=False. Read-only hooks and identity patches preserve outputs. 24 saved cohort files passed output validation. Each six-model inference stage records before/after state-dict SHA256 equality in raw/*_DONE.json.

All-parent-route ablation makes computation5 logits identical across the four same-graph Parent injections, verifying that all three explicit routes were removed. Hidden was identical initially; this does not mean historical Parent information is absent from hidden. Full layer1 identity patches and readout-only output caching preserve internal logits. Counterfactual initial semantic labels and identical hidden5 are checked on all evaluation graph families.

The first setup attempt stopped on an int16 indexing error before any result split was written; the index cast was corrected before inference. No failed results were included. A/B seed42 runtime controls confirm no hidden-feedback hook fires and feedback hidden is zero. All 24 configs were independently checked. Historical node positions were verified equal to arange(n)/n.
