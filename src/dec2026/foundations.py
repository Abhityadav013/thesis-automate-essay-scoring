"""Auditable span recovery, native score conversion and deterministic data splits."""
from __future__ import annotations
import hashlib
import math
from collections import defaultdict

BLOCKED_PROMPTS = frozenset({'Distance learning', 'Grades for extracurricular activities',
    'Community service', 'Seeking multiple opinions', 'Cell phones at school',
    'Mandatory extracurricular activities', 'Summer projects'})
TRAITS = ('Overall','Cohesion','Syntax','Vocabulary','Phraseology','Grammar','Conventions')
EFFECTIVENESS = ('Ineffective','Adequate','Effective')


def sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()


def normalise_text(text):
    return ' '.join(text.split())


def validate_human_score(value):
    x=float(value)
    if not math.isfinite(x) or not 1<=x<=5 or not (2*x).is_integer():
        raise ValueError(f'Human score is not on native [1,5] half-point grid: {value!r}')
    return x


def ellipse_prediction_category(value):
    x=float(value)
    if not math.isfinite(x): raise ValueError('Non-finite prediction')
    return math.floor(2*min(5.,max(1.,x))+.5)-2


def ellipse_human_category(value):
    return int(2*validate_human_score(value))-2


def resolve_span(text, annotation):
    """Return exact unique stripped match; count overlapping occurrences too.

    Supplied offsets never disambiguate repeated text. No normalisation or fuzzy repair.
    """
    needle=annotation.strip()
    if not needle: return {'status':'empty','start':None,'end':None}
    first=text.find(needle)
    if first<0: return {'status':'not_found','start':None,'end':None}
    if text.find(needle,first+1)>=0:
        return {'status':'ambiguous','start':None,'end':None}
    return {'status':'unique','start':first,'end':first+len(needle)}


def resolve_essay(rows):
    if not rows: return []
    texts={r['full_text'] for r in rows}
    ids={r['essay_id_comp'] for r in rows}
    if len(texts)!=1 or len(ids)!=1: raise ValueError('Inconsistent essay group')
    text=rows[0]['full_text']; result=[]
    for r in rows:
        out={'essay_id_comp':r['essay_id_comp'],'source_row':r.get('_source_row'),
             'discourse_type':r['discourse_type'],'effectiveness':r['discourse_effectiveness'],
             'supplied_start':r['discourse_start'],'supplied_end':r['discourse_end'],
             'annotation_sha256':hashlib.sha256(r['discourse_text'].strip().encode()).hexdigest(),
             'essay_sha256':hashlib.sha256(text.encode()).hexdigest(),
             **resolve_span(text,r['discourse_text'])}
        if r['discourse_type']=='Unannotated':out['status']='unannotated'
        elif r['discourse_effectiveness'] not in EFFECTIVENESS:out['status']='missing_or_invalid_label'
        result.append(out)
    valid=[i for i,x in enumerate(result) if x['status']=='unique']
    overlaps=set()
    for n,i in enumerate(valid):
        for j in valid[n+1:]:
            if max(result[i]['start'],result[j]['start'])<min(result[i]['end'],result[j]['end']):
                overlaps.update((i,j))
    for i in overlaps:result[i]['status']='overlapping'
    for r in result:
        if r['status']=='unique':
            assert hashlib.sha256(text[r['start']:r['end']].encode()).hexdigest()==r['annotation_sha256']
    return result


def freeze_split(rows,seed=42):
    """Stable hash ordering within prompt/score strata, independent of input row order."""
    strata=defaultdict(list); seen_ids=set(); seen_text=set()
    for r in rows:
        eid=r['text_id_kaggle'];norm=normalise_text(r['full_text'])
        if eid in seen_ids or norm in seen_text:raise ValueError('Duplicate ID/text requires review')
        seen_ids.add(eid);seen_text.add(norm)
        strata[(r['prompt'],validate_human_score(r['Overall']))].append(r)
    membership={};exceptions=[]
    for key,group in sorted(strata.items()):
        order=sorted(group,key=lambda r:hashlib.sha256(f'{seed}:{r["text_id_kaggle"]}'.encode()).digest())
        n=len(order);nval=max(1,min(n-1,math.floor(n*.2+.5))) if n>=2 else 0
        if n==1:exceptions.append({'prompt':key[0],'score':key[1],'reason':'singleton retained in training'})
        for i,r in enumerate(order):membership[r['text_id_kaggle']]='validation' if i<nval else 'train'
    return membership,exceptions
