# Snapshot validation

All collected Python sources passed syntax parsing except the historical root write_report.py, which contains non-UTF-8 bytes without an encoding declaration. The original bytes are preserved as requested; this snapshot does not repair historical experiments. Validation is syntax-only and does not replace model training or runtime tests.

The server experiments remain authoritative. Frozen data, checkpoints, raw results and generated tables are stored externally. Active Phase8 source and reports are a time-point snapshot; completion must not be inferred from file existence.
