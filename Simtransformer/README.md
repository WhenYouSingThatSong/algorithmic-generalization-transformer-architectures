# Shared Transformer dependency

`simtransformer/model_base.py` provides the TransformerEncoder used by both BFS and DFS.
`simtransformer/utils.py` provides EasyDict and the utilities imported by that implementation.
Both files are kept byte-for-byte from the organized experiment snapshot. Unused managers,
training frameworks, model registries and duplicated configuration templates are omitted.
See the repository LICENSE for the upstream license.
