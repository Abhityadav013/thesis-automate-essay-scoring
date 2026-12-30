"""Reproducible, fail-closed data freeze. Run as python -m dec2026.audit_data."""
import argparse,csv,json,shutil,re,hashlib
from pathlib import Path
from collections import Counter,defaultdict
from .foundations import *


def write_json(path,value):
    Path(path).write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n')


def shingles(text):
    words=re.findall(r'\w+',text.casefold())
    return {hashlib.blake2b('\0'.join(words[i:i+5]).encode(),digest_size=16).digest() for i in range(len(words)-4)}


def main():
    p=argparse.ArgumentParser();p.add_argument('--persuade-train',required=True);p.add_argument('--persuade-test',required=True)
    p.add_argument('--ellipse-dir',default='/tmp');p.add_argument('--root',default='.')
    args=p.parse_args();root=Path(args.root);data=root/'data/dec2026';reports=root/'reports/dec2026'
    manifest=reports/'data_audit_manifest.json'
    if manifest.exists():raise FileExistsError('Frozen audit already exists; use a new version, never overwrite')
    raw=data/'raw';raw.mkdir(parents=True,exist_ok=True);reports.mkdir(parents=True,exist_ok=True)
    source_hashes={};source_texts={};span_summaries={}
    for split,path in [('train',args.persuade_train),('test',args.persuade_test)]:
        source_hashes[f'persuade_{split}']={'path':path,'sha256':sha256(path)}
        groups=defaultdict(list)
        with open(path,encoding='utf-8-sig',newline='') as f:
            for i,r in enumerate(csv.DictReader(f),2):r['_source_row']=i;groups[r['essay_id_comp']].append(r)
        statuses=Counter();labels=Counter();eligible_essays=0;paired=[]
        with (data/f'persuade_{split}_span_manifest.jsonl').open('x') as out:
            for eid,rows in groups.items():
                source_texts[(split,eid)]=rows[0]['full_text'];resolved=resolve_essay(rows)
                valid=[r for r in resolved if r['status']=='unique'];eligible_essays+=bool(valid)
                types=defaultdict(set)
                for r in resolved:
                    statuses[r['status']]+=1
                    if r['status']=='unique':labels[r['effectiveness']]+=1;types[r['discourse_type']].add(r['effectiveness'])
                    out.write(json.dumps(r,ensure_ascii=False)+'\n')
                if any({'Effective','Ineffective'}<=v for v in types.values()):paired.append(eid)
        span_summaries[split]={'essays':len(groups),'statuses':dict(statuses),'eligible_labels':dict(labels),
            'eligible_essays':eligible_essays,'within_type_extreme_pair_essays':paired}
    source_norm={normalise_text(t) for t in source_texts.values()}
    source_loose={re.sub(r'[^a-z0-9]','',t.lower()) for t in source_texts.values()}
    target={};audit={};all_ids=set();all_text=set();exclusions=[];label_audit={}
    for split in ['train','test']:
        src=Path(args.ellipse_dir)/f'ellipse_{split}_audit.csv';dest=raw/f'ellipse_{split}.csv'
        if dest.exists():raise FileExistsError(dest)
        shutil.copyfile(src,dest);source_hashes[f'ellipse_{split}']={'path':str(dest),'sha256':sha256(dest),
            'url':f'https://github.com/scrosseye/ELLIPSE-Corpus/blob/main/ELLIPSE_Final_github_{split}.'+('csv' if split=='train' else 'zip')}
        with dest.open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
        label_audit[split]={}
        for field in TRAITS:
            for r in rows:validate_human_score(r[field])
            label_audit[split][field]={'validated':len(rows),'invalid':0,'half_point_grid':True}
        kept=[]
        for r in rows:
            eid=r['text_id_kaggle'];norm=normalise_text(r['full_text'])
            if r['prompt'] in BLOCKED_PROMPTS:
                exclusions.append({'id':eid,'official_split':split,'prompt':r['prompt'],'reason':'shared_prompt'});continue
            if eid in all_ids or norm in all_text:raise ValueError('Retained ELLIPSE duplicate across/within partitions')
            if norm in source_norm or re.sub(r'[^a-z0-9]','',r['full_text'].lower()) in source_loose:raise ValueError('Retained source overlap')
            all_ids.add(eid);all_text.add(norm);kept.append(r)
        target[split]=kept
        audit[split]={'original':len(rows),'retained':len(kept),'excluded':len(rows)-len(kept),
             'retained_prompts':len({r['prompt'] for r in kept}),
             'exact_normalised_matches_before':sum(normalise_text(r['full_text']) in source_norm for r in rows),
             'exact_normalised_matches_after':0}
    assert [audit[s]['retained'] for s in ['train','test']]==[3374,2196], 'Release differs from approval audit'
    # Full shingle-intersection candidate enumeration, not sampled MinHash.
    candidates=[];inv=defaultdict(list)
    for split,rows in target.items():
        for r in rows:
            a=shingles(r['full_text']);i=len(candidates);candidates.append((split,r['text_id_kaggle'],a))
            for h in a:inv[h].append(i)
    def flags_for(a,counts,source_id):
        flags=[]
        for i,n in counts.items():
            b=candidates[i][2];union=len(a)+len(b)-n
            j=n/union if union else 0;small=min(len(a),len(b));c=n/small if small else 0
            if j>=.8 or (small>=50 and c>=.9):flags.append({'source':source_id,'target':candidates[i][1],'jaccard':j,'containment':c})
        return flags
    flags=[]
    for eid,text in source_texts.items():
        a=shingles(text);counts=Counter(i for h in a for i in inv.get(h,()))
        flags+=flags_for(a,counts,':'.join(eid))
    for split,eid,a in candidates:
        if split=='test':flags+=flags_for(a,Counter(i for h in a for i in inv[h] if candidates[i][0]=='train'),f'ellipse_test:{eid}')
    if flags:
        write_json(reports/'overlap_flags_REVIEW_REQUIRED.json',flags);raise ValueError('Near duplicates require review before freeze')
    members,exceptions=freeze_split(target['train'])
    partitions={'train':[],'validation':[],'test':target['test']}
    for r in target['train']:partitions[members[r['text_id_kaggle']]].append(r)
    membership=[]
    for split,rows in partitions.items():
        rows.sort(key=lambda r:r['text_id_kaggle'])
        with (data/f'ellipse_{split}.csv').open('x',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)
        for r in rows:membership.append({'id':r['text_id_kaggle'],'split':split,'prompt':r['prompt'],
              'text_sha256':hashlib.sha256(r['full_text'].encode()).hexdigest()})
    write_json(data/'ellipse_membership.json',membership);write_json(data/'ellipse_exclusions.json',exclusions)
    rubric=Path(args.ellipse_dir)/'ellipse_rubric_audit.docx';shutil.copyfile(rubric,raw/'ELL_Rubrics.docx')
    artifact_hashes={str(p.relative_to(root)):sha256(p) for p in data.rglob('*') if p.is_file()}
    result={'protocol':'DEC-2026-v1.0','implementation_date':'2026-12-06','sources':source_hashes,'ellipse':audit,
       'label_grid_verification':label_audit,'partitions':{k:len(v) for k,v in partitions.items()},'split_exceptions':exceptions,
       'split_algorithm':'SHA256(seed:id) order within prompt/score, half-up20%, singleton train',
       'near_duplicate_screen':{'shingle_words':5,'jaccard':.8,'containment':.9,'minimum_shingles_containment':50,
       'source_essays':len(source_texts),'target_essays':len(candidates),'flags':0,'hash':'BLAKE2b-128'},
       'spans':span_summaries,'artifacts_sha256':artifact_hashes,'code_sha256':sha256(__file__),
       'limits':['Unknown shared writers','Semantic prompt equivalence not exhaustively established','Test labels checked for schema/grid only, not model selection']}
    write_json(manifest,result)
    print(json.dumps({'partitions':result['partitions'],'labels':'all seven fields valid in both releases','overlap_flags':0,
       'span_statuses':{k:v['statuses'] for k,v in span_summaries.items()}}))
if __name__=='__main__':main()
