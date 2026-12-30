import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src'))
import pytest
from dec2026.foundations import *

@pytest.mark.parametrize('bad',['',float('nan'),float('inf'),0,5.5,3.2])
def test_invalid_human_labels_fail(bad):
    with pytest.raises(ValueError):validate_human_score(bad)

def test_all_native_categories_and_prediction_boundaries():
    assert [ellipse_human_category(1+i/2) for i in range(9)]==list(range(9))
    assert [ellipse_prediction_category(x) for x in [-9,1,1.249,1.25,4.75,9]]==[0,0,0,1,8,8]
    with pytest.raises(ValueError):ellipse_prediction_category(float('nan'))

def test_unicode_whitespace_and_repeated_overlapping_matches():
    assert resolve_span('α\nA claim.\nβ',' A claim. ') == {'status':'unique','start':2,'end':10}
    assert resolve_span('banana','ana')['status']=='ambiguous'
    assert resolve_span('claim claim','claim')['status']=='ambiguous'
    assert resolve_span('a\nb','a b')['status']=='not_found'
    assert resolve_span('a','  ')['status']=='empty'

def row(annotation,label='Effective'):
    return dict(essay_id_comp='e',full_text='One claim here.',discourse_text=annotation,
                discourse_type='Claim',discourse_effectiveness=label,discourse_start='999',discourse_end='1000')

def test_bad_offsets_recover_but_overlaps_and_missing_labels_rejected():
    assert resolve_essay([row('claim')])[0]['start']==4
    assert {r['status'] for r in resolve_essay([row('claim'),row('claim here')])}=={'overlapping'}
    assert resolve_essay([row('claim','')])[0]['status']=='missing_or_invalid_label'
    with pytest.raises(ValueError):resolve_essay([row('claim'),dict(row('claim'),full_text='different')])

def test_split_deterministic_order_independent_and_no_test_leak():
    rows=[dict(text_id_kaggle=str(i),full_text=f'essay {i}',prompt='p',Overall='3') for i in range(10)]
    a,_=freeze_split(rows);b,_=freeze_split(list(reversed(rows)))
    assert a==b and list(a.values()).count('validation')==2
    c,ex=freeze_split(rows+[dict(text_id_kaggle='x',full_text='unique',prompt='rare',Overall='1')])
    assert c['x']=='train' and len(ex)==1
    with pytest.raises(ValueError):freeze_split(rows+[rows[0]])
