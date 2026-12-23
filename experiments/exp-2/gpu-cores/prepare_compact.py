#!/usr/bin/env python3
"""Build a Scale-0.2 CSR view with only the attributes used by core32."""

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
SOURCE = Path("/ssd_data/zhuxk/graphs/KG/synth_100m_1b_hdc/scalability/scale02/immutable_csr_v2")
DESTINATION = ROOT / ".work_hdcv/exp2_gpu_cores_compact/csr_scale02_dense4"
ATTRIBUTES = (f"dense_{index}" for index in range(4))


def main():
    if DESTINATION.exists():
        raise RuntimeError(f"refusing to overwrite {DESTINATION}")
    DESTINATION.mkdir(parents=True)
    for name in ("dict", "edge_attr", "graphs", "label"):
        (DESTINATION / name).symlink_to(SOURCE / name, target_is_directory=True)
    (DESTINATION / "meta.yaml").symlink_to(SOURCE / "meta.yaml")

    source_attributes = SOURCE / "vertex_attr"
    destination_attributes = DESTINATION / "vertex_attr"
    destination_attributes.mkdir()
    metadata = yaml.safe_load((source_attributes / "meta.yaml").read_text())
    retained = set(ATTRIBUTES)
    columns = [column for column in metadata["AttributesMetadata"]["columns"]
               if column["name"] in retained]
    if {column["name"] for column in columns} != retained:
        raise RuntimeError("not all dense attributes are present")
    metadata["AttributesMetadata"]["num_columns"] = len(columns)
    metadata["AttributesMetadata"]["columns"] = columns
    (destination_attributes / "meta.yaml").write_text(
        yaml.safe_dump(metadata, sort_keys=False))
    for attribute in sorted(retained):
        for path in source_attributes.glob(f"{attribute}.*.bin"):
            (destination_attributes / path.name).symlink_to(path)
        blob = source_attributes / f"{attribute}.bin"
        (destination_attributes / blob.name).symlink_to(blob)
    print(f"[compact] {len(columns)} attribute columns: {DESTINATION}")


if __name__ == "__main__":
    main()
