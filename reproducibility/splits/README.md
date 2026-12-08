# Ordered benchmark identifiers

The arrays are integer IDs, not feature vectors or labels. Their ordering matters for alignment and tie handling. The HGB files contain the converted node IDs from the released train and test label partitions, in the order used by this implementation. The ogbn-mag files use the released paper-node ID space. Its two reference pools are nested and share the same validation and test IDs. The prepared manifests record SHA-256 fingerprints of the source release and of the original NumPy ID files.

Use the official benchmark providers for the underlying graph data. See the [reproducibility guide](../README.md) for the exact preprocessing commands and the optional verification of regenerated splits.
