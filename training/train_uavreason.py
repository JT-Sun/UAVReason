"""Register prepared UAVReason datasets and launch the upstream BAGEL trainer."""
import json
import os
from pathlib import Path

from data.dataset_info import DATASET_INFO, DATASET_REGISTRY
from uav_loader import UAVEditDataset


def main():
    prepared = Path(os.environ["UAVREASON_PREPARED"]).resolve()
    manifest = json.loads((prepared / "manifest.json").read_text())
    if not manifest["complete"] or manifest["error_count"]:
        raise ValueError("Inspect the errors in the preparation manifest before training")
    DATASET_REGISTRY["unified_edit"] = UAVEditDataset
    DATASET_INFO["unified_edit"]["uav_unified_edit"] = {
        "data_dir": str(prepared / "train/parquet"),
        "parquet_info_path": str(prepared / "train/parquet_info.json"),
    }
    for name in manifest["splits"]["train"]["vqa"]:
        DATASET_INFO["vlm_sft"][name] = {
            "data_dir": "/",
            "jsonl_path": str(prepared / "train" / f"{name}.jsonl"),
        }
    from train.pretrain_unified_navit import main as upstream_main
    upstream_main()


if __name__ == "__main__":
    main()
