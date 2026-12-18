"""Create evaluation manifests and ground-truth links from prepared test data."""
import argparse
import json
from contextlib import ExitStack
from pathlib import Path

TASKS = ("rgb2seg", "dseg_text2rgb", "seg_text2rgb", "d_text2rgb")
TEXT_TASKS = {
    "uav_vqa_1f": "vqa1f",
    "uav_vqa_2f": "vqa2f",
    "uav_vqa_iheading": "vqa2f_IHeading",
    "uav_caption": "caption",
}


def read_records(path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def write_record(handle, record):
    handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    import pyarrow.parquet as parquet

    test = args.prepared.resolve() / "test"
    out = args.output.resolve()
    out.mkdir(parents=True)
    counts = {}
    for src, task in TEXT_TASKS.items():
        count = 0
        with (out / f"gt_{task}.jsonl").open("x", encoding="utf-8") as handle:
            for row in read_records(test / f"{src}.jsonl"):
                turns = row["conversations"]
                prompt = next(t["value"] for t in turns if t["from"] == "human").replace("<image>", "").strip()
                answers = [t["value"].strip() for t in turns if t["from"] == "gpt"]
                images = row["image"]
                record = (
                    dict(image=images[0], captions=answers, prompt=prompt)
                    if task == "caption"
                    else dict(images=images, question=prompt, answers=answers, task=task)
                )
                write_record(handle, record)
                count += 1
        counts[task] = count
    with ExitStack() as stack:
        folders = {task: out / ("gt_seg_flat" if task == "rgb2seg" else f"gt_rgb_{task}") for task in TASKS}
        for folder in folders.values():
            folder.mkdir()
        handles = {task: stack.enter_context((out / f"infer_{task}.jsonl").open("x", encoding="utf-8")) for task in TASKS}
        seen = {task: set() for task in TASKS}
        shards = sorted((test / "parquet").glob("*.parquet"))
        if not shards:
            raise ValueError("No test parquet files found")
        for shard in shards:
            for batch in parquet.ParquetFile(shard).iter_batches(batch_size=1000):
                for row in batch.to_pylist():
                    task = row["task"]
                    if task not in handles:
                        continue
                    target = Path(row["tgt_images"][0]).resolve(strict=True)
                    stem = target.stem
                    if stem in seen[task]:
                        raise ValueError(f"Multiple targets share the same output ID: {task}/{stem}")
                    seen[task].add(stem)
                    (folders[task] / target.name).symlink_to(target)
                    write_record(handles[task], dict(images=row["src_images"], prompt=row["instr"], stem=stem))
        counts.update({task: len(stems) for task, stems in seen.items()})
    (out / "manifest.json").write_text(json.dumps(counts, indent=2) + "\n")


if __name__ == "__main__":
    main()
