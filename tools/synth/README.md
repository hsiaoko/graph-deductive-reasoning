# Generate synthetic reasoning datasets

`rmat_gen --dataset` generates a graph, vertex attributes, rules, goals, and proof records. It supports non-power-of-two vertex counts and resumes completed relation and attribute files.

## Generate the large HDC stress dataset

Reserve at least 250 GB for the graph, attributes, relation shards, and converted CSR. Run from the repository root.

```bash
build/bin/rmat_gen --dataset \
  --out /ssd_data/zhuxk/graphs/KG/synth_100m_1b_hdc \
  --vertices 100000000 \
  --edges 1000000000 \
  --seed 42 \
  --threads 4 \
  --hdc-friendly
```

`--edges` is the total input edge count in dataset mode. Each of the eight similarity input relations has 128 edges. The other 92 relations share the remaining edges. The input binary does not include derived edges. Background relations include one coverage edge per vertex so that CSR conversion preserves the original vertex IDs.

Omit `--hdc-friendly` for the control topology. Use a different output directory for each configuration. The generator refuses to resume a directory when the configuration differs.

By default, forward goals have depths 1, 2, 4, and 8. Add `--deep-forward` to generate forward depths 4, 8, 16, and 32 instead. This option changes only the forward goal panel and preserves the same train, validation, and test counts.

## Audit a dataset

Run the C++ audit to check every relation, the concatenated edge binary, attribute rows, and goal counts.

```bash
build/bin/rmat_gen --dataset --audit --check-unique \
  --out /ssd_data/zhuxk/graphs/KG/synth_100m_1b_hdc \
  --vertices 100000000 \
  --edges 1000000000 \
  --seed 42 \
  --threads 4 \
  --hdc-friendly
```

The independent proof audit loads all edges into memory. Use it only for datasets with at most 20 million edges.

```bash
build/bin/rmat_gen --dataset \
  --out .work_hdcv/synth_100m_1b_hdc/smoke \
  --vertices 100000 \
  --edges 1000000 \
  --seed 42 \
  --threads 4 \
  --hdc-friendly

python3 tools/synth/verify_dataset.py \
  --root .work_hdcv/synth_100m_1b_hdc/smoke \
  --vertices 100000 \
  --edges 1000000
```

## Convert the graph

```bash
build/bin/kg_loader convert \
  --graph /ssd_data/zhuxk/graphs/KG/synth_100m_1b_hdc/graph \
  --out /ssd_data/zhuxk/graphs/KG/synth_100m_1b_hdc/immutable_csr

build/bin/kg_loader add-vertex-attrs \
  --csr /ssd_data/zhuxk/graphs/KG/synth_100m_1b_hdc/immutable_csr \
  --attrs /ssd_data/zhuxk/graphs/KG/synth_100m_1b_hdc/attrs
```

Use `goals/train.tsv` for policy training, `goals/validation.tsv` for parameter selection, and `goals/test.tsv` for final comparisons. Friendly-mode bridge vertices are isolated between these splits. Use `rules/all` for the expanded 200-rule panel or `rules/core24` for the original 24-rule panel. The expanded set has 120 forward rules, 60 similarity rules, and 20 mixed rules. `proofs/proof_steps.tsv` records the ordered rule applications for every positive goal.

## Preserve the legacy generator

Without `--dataset`, `rmat_gen` keeps its original interface. In legacy mode, `--edges` is the edge count for each of the two input relations. Legacy mode produces three relations and one integer attribute.
