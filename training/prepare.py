"""Create isolated path-based BAGEL datasets without changing source files."""
import argparse
import json
from collections import Counter
from functools import lru_cache
from pathlib import Path
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

DATA = ANNOT = OUT = None
SHARD_SIZE = 5000
NAMES = {
    'uav_vqa_1f': 'llava_vqa_single_1f_anchor',
    'uav_vqa_2f': 'llava_vqa_temporal_2f_anchor',
    'uav_vqa_iheading': 'llava_vqa_temporal_2f_IHeading',
    'uav_caption': 'llava_vqa_scene_caption',
}
EXPECTED_TASKS = {'rgb2depth', 'rgb2seg', 'd_text2rgb', 'seg_text2rgb',
                  'dseg_text2rgb', 'rgb2rgb_recon', 'depth2depth_recon', 'seg2seg_recon'}
SCHEMA = pa.schema([('instr', pa.string()), ('src_images', pa.list_(pa.string())),
                    ('tgt_images', pa.list_(pa.string())), ('task', pa.string())])

@lru_cache(maxsize=200000)
def resolve_path(raw):
    s = '/' + str(raw).lstrip('/')
    for component in ('/UAVScenes/', '/UAVReason_depth/', '/UAVScenes_depth/'):
        if component in s:
            s = component + s.split(component, 1)[1]
            break
    if s.startswith('/UAVScenes_depth/interval5_CAM_depth/'):
        rel = s.removeprefix('/UAVScenes_depth/interval5_CAM_depth/')
        base = DATA / 'UAVReason_depth'
    elif s.startswith('/UAVReason_depth/'):
        rel, base = s.removeprefix('/UAVReason_depth/'), DATA / 'UAVReason_depth'
    elif s.startswith('/UAVScenes/'):
        rel, base = s.removeprefix('/UAVScenes/'), DATA / 'UAVScenes'
    else:
        raise ValueError(f'Unknown dataset path: {s}')
    result = (base / rel).resolve()
    if not result.is_relative_to(base.resolve()):
        raise ValueError(f'Path outside dataset: {s}')
    if not result.is_file():
        raise FileNotFoundError(str(result))
    return str(result)

def rows(path):
    with path.open(encoding='utf-8') as f:
        for number, line in enumerate(f, 1):
            if line.strip():
                try:
                    yield number, json.loads(line)
                except Exception as exc:
                    raise ValueError(f'{path}:{number}: {exc}') from exc

def record_error(manifest, path, number, exc):
    manifest['error_count'] += 1
    if len(manifest['errors']) < 100:
        manifest['errors'].append({'source': str(path), 'line': number, 'error': str(exc)})

def vqa_split(split, dest, manifest):
    stats = {}
    for name, stem in NAMES.items():
        src = ANNOT / f'{stem}_{split}.jsonl'
        out = dest / f'{name}.jsonl'
        count = 0
        with out.open('x', encoding='utf-8') as w:
            for n, row in rows(src):
                try:
                    images = row.get('image', [])
                    if isinstance(images, str): images = [images]
                    images = [resolve_path(x) for x in images]
                    conversations = row.get('conversations', [])
                    placeholders = sum(str(t.get('value', '')).count('<image>') for t in conversations if t.get('from') == 'human')
                    if len(images) != placeholders or not any(t.get('from') == 'gpt' and t.get('value') for t in conversations):
                        raise ValueError(f'image placeholders={placeholders}, images={len(images)}, or missing answer')
                    row['image'] = images
                    w.write(json.dumps(row, ensure_ascii=False) + '\n')
                    count += 1
                except Exception as exc:
                    record_error(manifest, src, n, exc)
        stats[name] = {'source': str(src), 'output': str(out), 'rows': count}
        print(split, name, count, flush=True)
    return stats

def edits_split(split, dest, manifest):
    out = dest / 'parquet'
    out.mkdir()
    info, tasks, batch = {}, Counter(), []
    def flush():
        if not batch: return
        path = out / f'uav_unified_edit_{len(info):05d}.parquet'
        table = pa.Table.from_pylist(batch, schema=SCHEMA)
        pq.write_table(table, path, compression='zstd', row_group_size=1000)
        pf = pq.ParquetFile(path)
        info[str(path)] = {'num_row_groups': pf.num_row_groups, 'num_rows': pf.metadata.num_rows}
        batch.clear()
    inputs = sorted((ANNOT / 'for_unified_edit_jsonl' / split).glob('*.jsonl'))
    if len(inputs) != 8: raise ValueError(f'{split}: expected 8 edit files, found {len(inputs)}')
    for src in inputs:
        for n, row in rows(src):
            try:
                user = next(t for t in row['conversations'] if t['role'] == 'user')
                assistant = next(t for t in row['conversations'] if t['role'] == 'assistant')
                sources = [resolve_path(x['image']) for x in user['content'] if x.get('type') == 'image']
                targets = [resolve_path(x['image']) for x in assistant['content'] if x.get('type') == 'image']
                texts = [x.get('text', '').strip() for x in user['content'] if x.get('type') == 'text']
                task = row.get('meta', {}).get('task', '')
                if not sources or len(targets) != 1 or task not in EXPECTED_TASKS or not any(texts):
                    raise ValueError(f'invalid edit: task={task} sources={len(sources)} targets={len(targets)}')
                batch.append({'instr': '\n'.join(x for x in texts if x), 'src_images': sources, 'tgt_images': targets, 'task': task})
                tasks[task] += 1
                if len(batch) == SHARD_SIZE: flush()
            except Exception as exc:
                record_error(manifest, src, n, exc)
        print(split, src.name, 'done', flush=True)
    flush()
    (dest / 'parquet_info.json').write_text(json.dumps(info, indent=2), encoding='utf-8')
    return {'rows': sum(tasks.values()), 'tasks': dict(tasks), 'shards': len(info), 'parquet_info': str(dest / 'parquet_info.json')}

def main():
    global DATA, ANNOT, OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--annotations', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    DATA, ANNOT, OUT = (p.resolve() for p in (args.data_root, args.annotations, args.output))
    OUT.mkdir(parents=True, exist_ok=False)
    manifest = {'complete': False, 'error_count': 0, 'errors': [], 'splits': {}, 'depth_dmax_legacy': 120,
                'paper_reported_vqa_1f_train': 172037}
    try:
        for split in ('train', 'test'):
            dest = OUT / split
            dest.mkdir()
            manifest['splits'][split] = {'vqa': vqa_split(split, dest, manifest),
                                          'edit': edits_split(split, dest, manifest)}
        vqa = manifest['splits']['train']['vqa']
        edits = manifest['splits']['train']['edit']
        template = Path(__file__).with_name('configs') / 'joint_256.yaml'
        config = yaml.safe_load(template.read_text(encoding='utf-8'))
        config['unified_edit']['num_used_data'] = [edits['shards']]
        config['vlm_sft']['num_used_data'] = [vqa[name]['rows'] for name in config['vlm_sft']['dataset_names']]
        (OUT / 'uav_mix_main.yaml').write_text(yaml.safe_dump(config, sort_keys=False), encoding='utf-8')
        manifest['complete'] = manifest['error_count'] == 0
    finally:
        (OUT / 'manifest.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding='utf-8')
    if manifest['error_count']:
        raise RuntimeError(f"{manifest['error_count']} invalid records: inspect manifest.json")
    print('PREPARATION_COMPLETE', flush=True)

if __name__ == '__main__': main()
