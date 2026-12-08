# Synthetic 100M/1B dataset generation

Status: COMPLETE. The final audit passed with `vertices=100000000 edges=1000000000 unique_check=true` and exit status 0. The raw dataset and proof assets are ready. `rules/all` contains 200 rules and `rules/core24` preserves the original 24-rule panel. The full ImmutableCSR conversion has not been run.

## Goal

Generate a reproducible knowledge graph with exactly 100,000,000 vertices, 1,000,000,000 unique input triples, and 100 relations. Include eight string attributes with values of at most 64 ASCII bytes, numeric attributes, forward rules, Jaccard rules, and goals with proof records.

The dataset is a controlled stress case for HDC, forward reasoning, and similarity predicates. It is not evidence that HDC helps on natural knowledge graphs.

## Data layout

The output root is `/ssd_data/zhuxk/graphs/KG/synth_100m_1b_hdc`. The generator writes relation shards under `graph/shards` and concatenates them into `graph/edges.bin`. Each shard is complete before its done marker appears. A configuration fingerprint prevents a resume with different parameters.

Relations 0 through 63 are RMAT background. Relations 64 through 87 form eight forward families. Relations 88 through 99 form four Jaccard families. Each of the eight Jaccard input relations has 128 edges, and the other 92 relations share the remaining 999,998,976 edges. This bounds each independent-star product while preserving exactly one billion input edges. Derived edges are not part of the input count.

## Verification gates

1. Build `rmat_gen` from the changed source.
2. Generate 100,000 vertices and 1,000,000 edges with `--dataset`.
3. Audit exact counts, uniqueness, identifiers, attribute lengths, attribute rows, and goal proof records.
4. Load the rules with the existing rule tools and run representative forward and Jaccard goals.
5. Generate a 1,000,000-vertex and 10,000,000-edge pilot. Compare HDC-DG with DG-only on the same frozen goals.
6. Start the full run only after the pilot completes and its resource use is known.
7. Audit every full relation shard and the concatenated binary. Convert a sample to ImmutableCSR before the full conversion.

A full run is complete only when all counts pass and the final manifest has `complete: true`. A running process or a valid shard count is not completion.

## Decision trail

The append-only log is `.work_hdcv/synth_100m_1b_hdc/decisions.tsv`. Raw smoke and pilot outputs live under the same work directory.
