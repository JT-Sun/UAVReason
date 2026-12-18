import sys, os, json
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from transformers import AutoImageProcessor, AutoModel
from metrics import _list_images, _get_stem_map, _meta_cand_stems
root, gtroot, modelpath = sys.argv[1:]
processor = AutoImageProcessor.from_pretrained(modelpath, local_files_only=True)
model = AutoModel.from_pretrained(modelpath, local_files_only=True).to('cuda').eval()
results = {}
for task in ('dseg_text2rgb', 'seg_text2rgb', 'd_text2rgb'):
    predroot = os.path.join(root, 'metric_views') if os.path.isdir(os.path.join(root, 'metric_views')) else root
    preds = _list_images(os.path.join(predroot, task+'_pred'))
    gtmap = _get_stem_map(os.path.join(gtroot, 'gt_rgb_'+task))
    pairs=[]
    for pred in preds:
        for stem in _meta_cand_stems(pred):
            if stem in gtmap:
                pairs.append((pred,gtmap[stem])); break
    if not pairs: raise RuntimeError(f'{task}: no matched image pairs')
    scores=[]
    with torch.no_grad():
        for i in range(0,len(pairs),8):
            part=pairs[i:i+8]
            pred=[Image.open(p).convert('RGB').resize((256,256),Image.BICUBIC) for p,_ in part]
            gt=[Image.open(g).convert('RGB').resize((256,256),Image.BICUBIC) for _,g in part]
            fp=model(**processor(images=pred,return_tensors='pt').to('cuda')).last_hidden_state[:,0,:]
            fg=model(**processor(images=gt,return_tensors='pt').to('cuda')).last_hidden_state[:,0,:]
            scores.extend(F.cosine_similarity(fp,fg,dim=-1).cpu().tolist())
    results[task]={'pairs':len(pairs),'dinov2_similarity':float(np.mean(scores))}
    print(f'{task}: matched={len(pairs)} DINOv2={np.mean(scores):.6f}',flush=True)
with open(os.path.join(root,'metrics','dino.json'),'w') as f: json.dump(results,f,indent=2)
