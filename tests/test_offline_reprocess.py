import pytest
from annotator.offline_reprocess import parse_landmarks, source_point, score

NAMES=['Nose','Left_Ear','Right_Ear','Neck','Thorax','Tail_base']


def test_salvage_is_per_landmark_and_wrapped_none_is_explicit():
    raw=('<ref>Nose</ref><point><123><456></point>, <ref>Neck</ref><point><100><200></box>, '
         '<ref>Thorax</ref><point>none</point>, <ref>EAR FLAPS</ref><point><10><20>,<30><40></point>')
    points,issues,extras=parse_landmarks(raw,'stop',NAMES)
    assert points[0]==dict(name='Nose',x=123,y=456,visibility=1)
    assert [i['outcome'] for i in issues]==['coordinate_retained','omitted_label','omitted_label','mismatched_closing_tag','explicit_missing','omitted_label']
    assert all(p['x'] is None and p['visibility']==0 for p in points[1:])
    assert extras[0]['label']=='EAR FLAPS'


@pytest.mark.parametrize('body,reason',[
    ('<point><10><20>,<30><40></point>','multiple_candidates'),
    ('<point><10><20>,<10><20></point>','multiple_candidates'),
    ('<point><1001><20></point>','out_of_range'),
    ('<point><-1><20></point>','invalid_coordinate_body'),
    ('<point><10><20>','malformed_block'),
    ('<box><10><20><30><40></box>','malformed_block'),
    ('<point>none</box>','mismatched_closing_tag'),
])
def test_ambiguous_or_malformed_candidates_are_never_selected(body,reason):
    points,issues,_=parse_landmarks('<ref>Nose</ref>'+body,'stop',NAMES)
    assert points[0]['x'] is None and issues[0]['outcome']==reason


def test_duplicate_labels_do_not_choose_first_or_last():
    raw='<ref>Nose</ref><point><10><20></point>, <ref>NOSE</ref><point><30><40></point>'
    points,issues,_=parse_landmarks(raw,'stop',NAMES)
    assert points[0]['visibility']==0 and issues[0]['outcome']=='duplicate_label'


def test_truncation_and_unframed_prose_are_rejected():
    with pytest.raises(ValueError,match='Truncated'):parse_landmarks('None','length',NAMES)
    with pytest.raises(ValueError,match='outside'):parse_landmarks('some explanation <ref>Nose</ref><point><10><20></point>','stop',NAMES)


def test_mapping_retains_original_local_crop_convention():
    assert source_point(500,500,[20,30,40,60],[100,100])==(40,60)
    assert source_point(1000,1000,[90,90,10,10],[100,100])==(99,99)


def test_missing_points_remain_in_pck_denominator():
    ref=[dict(frame='a',instances=[dict(class_id=0,bbox=[0,0,100,100],points=[dict(name=n,x=20,y=20,visibility=2) for n in NAMES])])]
    points=[dict(name=n,x=20 if i==0 else None,y=20 if i==0 else None,visibility=1 if i==0 else 0) for i,n in enumerate(NAMES)]
    preds=[dict(frame='a',status='ok',instances=[dict(class_id=0,points=points)])]
    rows,summary=score(preds,ref,'offline',.1)
    assert summary[0]['pck']==pytest.approx(1/6)
    assert summary[0]['missing_predictions']==5 and summary[0]['mean_error_px']==0
    assert len(rows)==6
