"""Reproduce the supplemental token and caption error counts."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
p=argparse.ArgumentParser()
p.add_argument('--results',required=True)
a=p.parse_args()
r=Path(a.results)
m=pd.read_csv(r/'tokens.csv',keep_default_na=False)
m=m[m.split=='test'].reset_index(drop=True)
y=m.label.to_numpy().astype(bool)
rows=[]
for tag in ['observable_all_mlp_42','hidden_mlp_42','intermediate_mlp_42']:
    with np.load(r/'predictions'/f'{tag}.npz') as d:
        pred=d['score']>=float(d['threshold'])
    assert len(pred)==len(y)
    resp=m.assign(alarm=pred,hit=pred&y).groupby(['image','response']).agg(label=('label','max'),alarm=('alarm','max'),hit=('hit','max'))
    clean=resp[resp.label==0]; positive=resp[resp.label==1]
    rows.append(dict(model=tag,tp=int((pred&y).sum()),fp=int((pred&~y).sum()),fn=int((~pred&y).sum()),
                     clean_captions=len(clean),clean_captions_flagged=int(clean.alarm.sum()),clean_alarm_rate=clean.alarm.mean(),
                     hallucinated_captions=len(positive),hallucinated_captions_hit=int(positive.hit.sum()),positive_caption_hit_rate=positive.hit.mean()))
print(pd.DataFrame(rows).to_csv(index=False))
