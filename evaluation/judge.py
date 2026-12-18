"""Use a fixed local Qwen3-VL judge with the archived rubric; model scores only."""
import argparse
import ast
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path

from PIL import Image
import torch
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration, __version__

def read(path):
    return [json.loads(line) for line in path.open()]

def rubric(source):
    import runpy
    namespace = runpy.run_path(str(source))
    wanted = {"make_vqa_judge_prompt", "make_caption_judge_prompt"}
    if not all(callable(namespace.get(key)) for key in wanted):
        raise ValueError("Invalid judging rubric")
    selected = [node for node in ast.parse(source.read_text()).body
                if isinstance(node, ast.FunctionDef) and node.name in wanted]
    fingerprint = hashlib.sha256(ast.dump(ast.Module(body=selected,type_ignores=[])).encode()).hexdigest()
    return namespace, fingerprint

def parse(text, caption):
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        val = json.loads(text[start:end+1])
        if caption:
            score = val.get("score")
            return val if type(score) is int and 1 <= score <= 10 else None
        return val if all(type(val.get(k)) is bool for k in ("semantic_correct","strict_correct")) else None
    except (ValueError,AttributeError):
        return None

def main():
    p = argparse.ArgumentParser()
    p.add_argument("manifest",type=Path)
    p.add_argument("prediction_root",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("model",type=Path)
    p.add_argument("rubric",type=Path)
    p.add_argument("models",nargs="+")
    a = p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    cmp = read(a.manifest)
    if not cmp or len({r["id"] for r in cmp}) != len(cmp):
        raise ValueError("Judge manifest must contain unique IDs")
    if any(Path(r["id"]).name != r["id"] or r["id"] in ("", ".", "..") for r in cmp):
        raise ValueError("Invalid judge record ID")
    if any(Path(name).name != name or name in ("", ".", "..") for name in a.models):
        raise ValueError("Invalid model label")
    prompts,fingerprint = rubric(a.rubric)
    protocol = dict(judge=str(a.model),rubric_ast_sha256=fingerprint,transformers=__version__,
                    model_config_sha256=hashlib.sha256((a.model/"config.json").read_bytes()).hexdigest(),
                    fixed_ids_sha256=hashlib.sha256((a.manifest).read_bytes()).hexdigest(),
                    image_max_side=672,greedy=True,max_new_tokens=220,score_scale={"vqa":"boolean","caption":"1-10"},
                    parse_failure="missing judge response retained and reported; no imputed accuracy")
    path = a.out/"protocol.json"
    if path.exists():
        assert protocol == json.loads(path.read_text())
    else:
        path.write_text(json.dumps(protocol,indent=2))
    torch.cuda.set_per_process_memory_fraction(.28)
    proc = AutoProcessor.from_pretrained(a.model,local_files_only=True)
    model = Qwen3VLForConditionalGeneration.from_pretrained(a.model,local_files_only=True,
        dtype=torch.bfloat16,device_map={"":0},attn_implementation="sdpa").eval()
    for name in a.models:
        preds = a.prediction_root / name
        dest = a.out/"predictions"/name
        dest.mkdir(parents=True,exist_ok=True)
        for r in cmp:
            output = dest/(r["id"]+".json")
            if output.exists(): continue
            candidate = json.loads((preds/(r["id"]+".json")).read_text())
            assert all(candidate[k] == r[k] for k in ("question","images","gt"))
            caption = r["task"] == "caption"
            prompt = (prompts["make_caption_judge_prompt"](candidate["answer"],[r["gt"]]) if caption
                      else prompts["make_vqa_judge_prompt"](r["question"],r["gt"],candidate["answer"]))
            images = []
            for path in r["images"]:
                with Image.open(path) as f:
                    im = f.convert("RGB")
                    im.thumbnail((672,672))
                    images.append(im)
            msg = [{"role":"user","content":[{"type":"image","image":im} for im in images]+[{"type":"text","text":prompt}]}]
            inputs = proc(text=[proc.apply_chat_template(msg,tokenize=False,add_generation_prompt=True)],
                          images=images,return_tensors="pt").to("cuda")
            with torch.inference_mode():
                tokens = model.generate(**inputs,do_sample=False,max_new_tokens=220)
            answer = proc.batch_decode(tokens[:,inputs.input_ids.shape[1]:],skip_special_tokens=True)[0]
            tmp = output.with_suffix(".tmp")
            tmp.write_text(json.dumps(dict(id=r["id"],task=r["task"],sequence=r["sequence"],
                subtype=r["subtype"],candidate=candidate["answer"],images=r["images"],prompt=prompt,
                answer=answer,parsed=parse(answer,caption)),ensure_ascii=False))
            tmp.replace(output)
            print(name,r["task"],r["id"],flush=True)
    groups = defaultdict(list)
    for name in a.models:
        for r in cmp:
            val = json.loads((a.out/"predictions"/name/(r["id"]+".json")).read_text())["parsed"]
            for key in (("ALL","ALL"),(r["sequence"],"ALL"),("ALL",r["subtype"])):
                groups[(name,r["task"],*key)].append(val)
    table = []
    for (name,task,seq,subtype),items in sorted(groups.items()):
        valid = [x for x in items if x is not None]
        def mean(field):
            return sum(x[field] for x in valid)/len(valid) if valid else None
        table.append(dict(model=name,task=task,sequence=seq,subtype=subtype,n=len(items),scored=len(valid),
                          parse_failures=len(items)-len(valid),semantic=mean("semantic_correct") if task!="caption" else None,
                          strict=mean("strict_correct") if task!="caption" else None,
                          caption=mean("score") if task=="caption" else None))
    with (a.out/("table_"+"_".join(a.models)+".csv")).open("w",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)

if __name__ == "__main__":
    main()
