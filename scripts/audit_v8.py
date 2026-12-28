"""CPU experiments on frozen rankings and separate hand-authored text fixtures."""
import json, zipfile, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from sandarbh.schemas import PageArtifact,PageMetadata,RetrievedItem
from sandarbh.procurement import resolve

def fuse(a,b):
    scores={}
    for ranking in (a,b):
        for i,p in enumerate(dict.fromkeys(ranking),1):
            scores[p]=scores.get(p,0)+1/(60+i)
    return sorted(scores,key=lambda p:(-scores[p],p))

def experiment():
    with zipfile.ZipFile(ROOT/'data/v5_audit.zip') as z:
        data=json.loads(z.read('audit.json'))
    ext=data['external']
    dense={x['id']:x for x in ext['b1_patram_dense']}
    sparse={x['id']:x for x in ext['ablation_bm25_only']}
    assert dense.keys()==sparse.keys() and len(dense)==100
    rows=[]
    for key,x in sparse.items():
        y=dense[key]
        assert x['gold_pages']==y['gold_pages'] and len(x['gold_pages'])==1
        ranks={'BM25':x['pages'],'Dense':y['pages'],'RRF':fuse(x['pages'],y['pages'])}
        rows.append({'ID':key,**{k:v.index(x['gold_pages'][0])+1 if x['gold_pages'][0] in v else 0 for k,v in ranks.items()}})
    scores=[{'Method':k,**{f'R@{n}':sum(0<r[k]<=n for r in rows) for n in (1,3)}} for k in ('Dense','BM25','RRF')]
    errors=[]
    for a in data['challenge']['b6_verified']:
        if a['expected']!=a['predicted']:
            errors.append(dict(ID=a['id'],Question=data['challenge_queries'][a['id']]['query'],Expected=a['expected'],Observed=a['predicted'],Answer=a['answer']))
    checks=[]
    for query,lines,status,values in json.loads((ROOT/'data/v8_cases.json').read_text('utf8')):
        pages={}
        for i,line in enumerate(lines,1):
            doc=f'Library-{i}'
            meta=PageMetadata(doc,1,ref_no=f'LIB-87/{i}',supersedes_ref=f'LIB-87/{i-1}' if i>1 else '')
            pages[doc]=PageArtifact(doc,doc,1,'',line,metadata=meta)
        r=resolve(query,[RetrievedItem(p,p,1,1.) for p in pages],pages)
        actual=r.status if r else 'UNHANDLED'
        answer=r.answer if r else ''
        checks.append(dict(Question=query,Expected=status,Observed=actual,Answer=answer,Pass=actual==status and all(v in answer for v in values)))
    return dict(scores=scores,ranks=rows,errors=errors,checks=checks)

if __name__=='__main__':
    d=experiment()
    print(d['scores'],sum(c['Pass'] for c in d['checks']),len(d['checks']),len(d['errors']))
    print([c for c in d['checks'] if not c['Pass']])
    (ROOT/'docs/v8_results.json').write_text(json.dumps(d,indent=2,ensure_ascii=False),encoding='utf8')
