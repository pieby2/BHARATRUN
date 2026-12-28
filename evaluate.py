"""Audit archived answers and test B7 on frozen Patram pages, without network or GPU."""
from pathlib import Path
import argparse, json, re, subprocess, sys, zipfile
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'src'))
from sandarbh.schemas import PageArtifact, RetrievedItem
from sandarbh.procurement import resolve
from sandarbh.qa import _verify_citations

def hits(ids, pages):
    return [RetrievedItem(i,pages[i].doc_id,pages[i].page_no,0) for i in ids]

def metrics(audit, queries, pages, baseline=False):
    from collections import Counter
    count=Counter()
    for a in audit:
        q=queries[a['id']]
        gold=set(q['gold_pages'])
        assert set(a['gold_pages'])==gold and a['expected']==q['expected_status']
        pred=a['predicted']
        count['status']+=pred==a['expected']
        count['alerts']+=pred=='CONFLICT'
        count['traps']+=a['expected']=='ABSTAIN' and pred=='ABSTAIN'
        if not gold:
            continue
        count['n']+=1
        count['r3']+=len(gold.intersection(a['pages'][:3]))/len(gold)
        cites=_verify_citations(a['citations'],hits(a['pages'],pages),pages,baseline)
        matched={f'{c.doc_id}#p{c.page_no:03d}' for c in cites if c.verified_in_context}
        count['quotes']+=len(cites)
        count['matched']+=sum(c.verified_in_context and f'{c.doc_id}#p{c.page_no:03d}' in gold for c in cites)
        text=a['answer'].lower().replace(',','')
        facts=[v.lower().replace(',','') for v in q['must_include']]
        count['facts']+=sum(v in text for v in facts)/len(facts) if facts else 1
        if a['expected']=='CONFLICT':
            count['expected']+=1
            count['detected']+=pred=='CONFLICT'
            docs={pages[i].doc_id for i in gold}
            pairs=[{f['doc_a'],f['doc_b']} for f in a['conflicts']]
            count['pairs']+=len(pairs)
            count['right']+=sum(pair==docs for pair in pairs)
            count['pair_queries']+=docs in pairs
            both=bool(facts) and all(re.search(r'(?<![\w.])'+re.escape(v)+r'(?!\w|\.\d)',text) for v in facts)
            count['both']+=bool(both)
            count['supported']+=bool(both and gold<=matched and docs in pairs and pred=='CONFLICT')
    def rate(k,n):
        return round(100*count[k]/count[n],2) if count[n] else None
    return dict(status=count['status'],total=len(audit),recall3=rate('r3','n'),key_fact=rate('facts','n'),
                matched_quote=rate('matched','quotes'),conflict_precision=rate('detected','alerts'),
                conflict_recall=rate('detected','expected'),correct_traps=count['traps'],
                expected_conflicts=count['expected'],pair_precision_on_conflict_questions=rate('right','pairs'),
                exact_pair_present=count['pair_queries'],all_values_in_answer=count['both'],
                values_pair_and_citations=count['supported'])

def run():
    with zipfile.ZipFile(ROOT/'data/v5_audit.zip') as z:
        data=json.loads(z.read('audit.json'))
    print('Source archive SHA256',data['archive_sha256'])
    for group in ['original','challenge']:
        pages={p['page_id']:PageArtifact.from_dict(dict(p,image_path='')) for p in data[group+'_pages']}
        queries=data[group+'_queries']
        for name,items in data[group].items():
            assert len(items)==len(queries) and {x['id'] for x in items}==set(queries)
            print(group,name,metrics(items,queries,pages,name=='b0_naive_text'))
        # No B6 predictions or labels used to generate answers. Only the frozen candidate list.
        subset=[]
        for a in data[group]['b6_verified']:
            response=resolve(queries[a['id']]['query'],hits(a['pages'],pages),pages)
            if response:
                subset.append(dict(a,predicted=response.status,answer=response.answer,
                    citations=response.to_dict()['citations'],conflicts=response.to_dict()['conflicts']))
        print(group,'B7 rule coverage',len(subset),'of',len(queries),'subset only',metrics(subset,queries,pages))
        from sandarbh.config import SandarbhConfig
        from sandarbh.baselines import build_variant,run_query
        from types import SimpleNamespace
        cfg=SandarbhConfig(backend="cache")
        variant=build_variant("b7_scoped",list(pages.values()),cfg,True)
        fresh=[]
        for key,q in queries.items():
            result=run_query(variant,q['query'],pages,SimpleNamespace(recording=None),cfg,skip_generation=True)
            r=resolve(q['query'],result.retrieved_pages,pages)
            if r:
                fresh.append(dict(id=key,expected=q['expected_status'],gold_pages=q['gold_pages'],
                         pages=[h.page_id for h in result.retrieved_pages],predicted=r.status,answer=r.answer,
                         citations=r.to_dict()['citations'],conflicts=r.to_dict()['conflicts']))
        print(group,'B7 fresh BM25/character fallback, rule subset only',metrics(fresh,queries,pages))
    for name,items in data['external'].items():
        assert len(items)==len({a['id'] for a in items})==100
        print('External',name,{k:sum(bool(set(a['gold_pages']) & set(a['pages'][:k])) for a in items) for k in (1,3,5)})

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--mode',choices=['reproduce','live'],default='reproduce')
    args=p.parse_args()
    if args.mode=='reproduce':
        run()
        from scripts.audit_v8 import experiment
        d=experiment()
        print("v8 external saved rankings", d['scores'])
        print("v8 supplied-text checks passed",sum(x['Pass'] for x in d['checks']),"of",len(d['checks']))
    else:
        def call(*cmd):
            subprocess.run([sys.executable,*cmd],check=True,cwd=ROOT)
        if not (ROOT/'data/challenge/ground_truth.json').exists():
            call('scripts/build_challenge.py')
        for name,options in [('original',[]),('challenge',['--corpus_dir','data/challenge']),
                             ('external',['--dataset','vidore','--vidore_limit','100','--retrieval_only'])]:
            call('eval.py','--backend','hf','--out_dir','outputs/runs_tmp/b7/'+name,*options,
                 '--variants','ablation_bm25_only','b1_patram_dense','b6_verified','b7_scoped')
