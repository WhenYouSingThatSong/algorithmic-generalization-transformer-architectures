# Counterfactual data audit

Generated independent undirected ER(.25) graphs with self-adjacency. This matches the observed test graph family; it is not a claimed reproduction of the CLRS RNG stream. All original evaluation and old-pilot development graph/source hashes are excluded. New graph families and graph counterfactuals are disjoint across splits.

|n|split|accepted|attempted|rejections|
|---|---|---:|---:|---|
|32|fit|64|64|{}|
|32|development|32|32|{}|
|32|evaluation|128|128|{}|
|128|fit|64|64|{}|
|128|development|32|32|{}|
|128|evaluation|128|128|{}|

Principal parent conditions share the same graph, source, target, reach=1, hidden, other nodes and .9-confidence probability spectrum. Pairwise replacement between distinct parent IDs has exactly equal row L2 norm; distance to the original natural soft state need not match and is measured as a nuisance feature. Alternative IDs are sampled, not lowest-index selected.
Canonical and alternative are shortest-path-valid; wrong-distance parents are nonself graph neighbors at the target depth; nonedge parents have the correct predecessor depth but no edge. Pending has reach=0 and is explicitly excluded from the primary validity probe. All conditions retain the same target depth/degree within graph.
Graph counterfactual removes alternative↔target while another valid parent remains; every BFS distance is unchanged. The Parent ID and feedback fields are identical across original and counterfactual. Placebo removes a different target edge while retaining alternative-parent validity and all distances. Each changes two adjacency cells, but donor-node degree and edge location differ: graph edits remain a confound.
Identifiability limit: Parent ID+full graph+source mathematically determine validity. No experiment can hold all these fixed while changing true validity. Structural-oracle baseline must score perfectly; incremental hidden signal is relative to limited baselines, not independent information in the information-theoretic sense.
Fixed confidence/diagonal/reach fields cannot classify the principal four parent conditions. Edge presence alone detects nonedge invalids but cannot distinguish wrong-distance neighbors. Pending reach is a deliberate shortcut, analyzed separately.
