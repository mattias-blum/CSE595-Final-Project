import argparse,json,hashlib,random
from pathlib import Path
import numpy as np
from PIL import Image

def spans(record):
    out=[]
    def visit(x,cat):
        if isinstance(x,dict):
            if 'char_index' in x:
                a,b=map(int,x['char_index'].split(':')); out.append((a,b,cat))
            else:
                for v in x.values(): visit(v,cat)
        elif isinstance(x,list):
            for v in x: visit(v,cat)
    for cat,v in record['annotations'].items(): visit(v,cat)
    return out

def align(offsets,ss):
    return ['|'.join(sorted({c for a,b,c in ss if s<b and e>a and e>s})) for s,e in offsets]

def main():
    import torch
    from transformers import AutoProcessor,Qwen2_5_VLForConditionalGeneration
    p=argparse.ArgumentParser(); p.add_argument('--annotations',required=True); p.add_argument('--images',required=True); p.add_argument('--out',default='features'); p.add_argument('--limit',type=int,default=200); p.add_argument('--device',default='cuda'); p.add_argument('--inclusive-end',action='store_true'); a=p.parse_args()
    rows=json.loads(Path(a.annotations).read_text()) if not a.annotations.endswith('.jsonl') else [json.loads(l) for l in Path(a.annotations).read_text().splitlines() if l.strip()]
    if not isinstance(rows,list): raise ValueError('Expected list of records; normalize dataset first')
    random.Random(42).shuffle(rows); out=Path(a.out); out.mkdir(exist_ok=True,parents=True)
    index={}; ambiguous=set()
    for f in Path(a.images).rglob('*'):
        if f.suffix.lower() in ('.jpg','.jpeg','.png','.webp'):
            for k in (f.name,f.stem):
                if k in index and index[k]!=f: ambiguous.add(k)
                index[k]=f
    name='Qwen/Qwen2.5-VL-3B-Instruct'; proc=AutoProcessor.from_pretrained(name,max_pixels=512*28*28); tok=proc.tokenizer
    model=Qwen2_5_VLForConditionalGeneration.from_pretrained(name,torch_dtype=torch.bfloat16 if a.device=='cuda' else torch.float32,attn_implementation='sdpa').to(a.device).eval(); model.requires_grad_(False)
    def forward(prompt,img,ids):
        content=([{'type':'image','image':img}] if img is not None else [])+[{'type':'text','text':prompt}]
        prefix=proc.apply_chat_template([{'role':'user','content':content}],tokenize=False,add_generation_prompt=True)
        kw=proc(text=[prefix],images=[img] if img is not None else None,return_tensors='pt').to(a.device)
        n=kw['input_ids'].shape[1]; tail=torch.tensor([ids],device=a.device); kw['input_ids']=torch.cat([kw['input_ids'],tail],1); kw['attention_mask']=torch.ones_like(kw['input_ids'])
        with torch.inference_mode(): o=model(**kw,output_hidden_states=True,use_cache=False)
        sl=slice(n-1,n-1+len(ids)); logp=o.logits[0,sl].float().log_softmax(-1); h=torch.cat([o.hidden_states[i][0,sl].float() for i in (len(o.hidden_states)//2,-1)],-1).cpu().numpy().astype('float16'); return logp,h
    for r in rows[:a.limit]:
        key=str(r['image_id']); rid=str(r['id']); dest=out/(hashlib.sha256((key+'|'+rid).encode()).hexdigest()+'.npz')
        if dest.exists(): continue
        if key in ambiguous or key not in index: raise ValueError(f'Missing or ambiguous image {key}; resolve image IDs')
        text=r['hallucinated_text']; ss=spans(r); ss=[(s,e+int(a.inclusive_end),c) for s,e,c in ss]
        if any(not 0<=s<e<=len(text) for s,e,c in ss): raise ValueError(f'Invalid spans {rid}')
        enc=tok(text,add_special_tokens=False,return_offsets_mapping=True); ids=enc.input_ids
        if not ids: continue
        cats=align(enc.offset_mapping,ss); img=Image.open(index[key]).convert('RGB'); prompt=r['prompt'].replace('<image>','').strip()
        lp,h=forward(prompt,img,ids); lq,_=forward(prompt,None,ids); m=torch.logaddexp(lp,lq)-np.log(2); prob=lp.exp(); q=lq.exp(); top=prob.topk(2).values; actual=prob.gather(1,torch.tensor(ids,device=a.device)[:,None]); js=.5*((prob*(lp-m)).sum(-1)+(q*(lq-m)).sum(-1)); x=torch.stack([top[:,0],top[:,0]-top[:,1],-(prob*lp).sum(-1),js,actual[:,0]],1).cpu().numpy()
        np.savez_compressed(dest,x=x,h=h,y=np.array([bool(c) for c in cats],dtype=int),categories=np.array(cats),image=key,response=rid,offsets=np.array(enc.offset_mapping),text=text); print(rid,flush=True)
if __name__=='__main__': main()
