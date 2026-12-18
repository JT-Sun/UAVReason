"""Cached inference on frozen manifest. Reuse the recovered BAGEL inference path."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import torch
from PIL import Image

import evaluate as evaluator


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--model',required=True)
    p.add_argument('--checkpoint',required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    args=SimpleNamespace(model_path=a.model,checkpoint=a.checkpoint,resolution=448,max_mem_per_gpu='33GiB',
                         dtype='bf16',offload_folder=str(a.out/'offload'),load_mode='strict',base_checkpoint='',
                         reload_per_sample=False,num_shards=1,shard_id=0,think=False)
    hyp=dict(cfg_text_scale=4.0,cfg_img_scale=1.0,cfg_interval=[.4,1.],timestep_shift=3.0,num_timesteps=20,
             cfg_renorm_min=0.0,cfg_renorm_type='global',enable_taylorseer=False,max_think_token_n=1000,do_sample=False)
    write_json(a.out/'config.json',dict(model=a.model,checkpoint=a.checkpoint,manifest=str(a.manifest),
              manifest_sha256=hashlib.sha256(a.manifest.read_bytes()).hexdigest(),config=vars(args),generation=hyp,torch=torch.__version__))
    for line in a.manifest.open():
        r=json.loads(line)
        stem = r['id']
        if not stem or Path(stem).name != stem or stem in ('.', '..'):
            raise ValueError('Invalid evaluation record ID')
        dst=a.out/(stem+'.json')
        if dst.exists(): continue
        depth=r['task']=='rgb2depth'
        images=[]
        for im in r['images']:
            with Image.open(im) as f: images.append(f.convert('RGB'))
        x=images[0] if len(images)==1 else images
        seed=int(hashlib.sha256(r['id'].encode()).hexdigest()[:8],16)
        torch.manual_seed(seed)
        if depth:
            ans=evaluator.run_i2i(args,hyp,x,r['question'],torch.bfloat16,source_vae=False).get('image')
            if ans is None: raise RuntimeError('Missing depth output '+r['id'])
            fp=a.out/(r['id']+'.png')
            ans.save(fp)
            result={'image':str(fp)}
        else:
            ans=evaluator.run_understanding(args,hyp,x,r['question'],torch.bfloat16,len(images)>1).get('text')
            result={'answer':ans or ''}
        write_json(dst.with_suffix('.tmp'),{**r,**result,'seed':seed})
        dst.with_suffix('.tmp').replace(dst)
        print(r['task'],r['id'],flush=True)
if __name__=='__main__':
    main()
