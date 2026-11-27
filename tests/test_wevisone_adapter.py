import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from annotator import comparison as c
from annotator.annotation_agent import LocalVision, annotate_frame, parse
from annotator.annotation_controller import Controller
from annotator.annotation_project import AnnotationError
from annotator.wevisone_adapter import adapt, WeVisOneVision, VERSION
from test_comparison import setup_reference

NAMES = ['Nose','Left_Ear','Right_Ear','Neck','Thorax','Tail_base']


def record(raw):
    return dict(raw=raw,finish_reason='stop')


def test_all_saved_detection_responses_replay():
    path=Path(__file__).resolve().parents[1]/'comparison/runs/paired-20261029-011359-d39f72/wevisone_transformers/session/events.jsonl'
    if not path.exists():pytest.skip('Local saved run not present')
    responses=[json.loads(l) for l in path.read_text().splitlines() if json.loads(l)['event']=='model_response']
    assert len(responses)==50
    for r in responses:
        result=adapt(r,'locate',{0:'Mouse'},NAMES)
        assert len(result['instances'])==1
        assert result['instances'][0]['class_id']==0
        assert result['coordinate_space']=='normalized_1000'
        assert r['format_normalization']['adapter']==VERSION


def test_named_points_reorder_and_preserve_missingness():
    r=record('<ref>tail base</ref><point><1000><0></point>\n<ref>nose</ref><point><100><200></point><ref>Left_Ear</ref>None')
    result=adapt(r,'landmarks-1',{0:'Mouse'},NAMES)
    pts=result['points']
    assert [p['name'] for p in pts]==NAMES
    assert pts[0]==dict(name='Nose',x=100,y=200,visibility=1)
    assert pts[1]==dict(name='Left_Ear',x=None,y=None,visibility=0)
    assert pts[2]['visibility']==0
    assert pts[-1]['x']==1000 and pts[-1]['y']==0
    assert 'visibility unassessed' in r['format_normalization']['visibility_convention']

    # WeVisOne-VL-4B occasionally closes a 2-coord <point> or <point>none with </box> under prose prompts.
    mixed = record('<ref>Nose</ref><point><883><167></point>, <ref>Right_Ear</ref><point><593><116></box>, <ref>Thorax</ref><point>none</box>')
    parsed = adapt(mixed, 'landmarks-1', {0: 'Mouse'}, NAMES)
    by_name = {p['name']: p for p in parsed['points']}
    assert (by_name['Nose']['x'], by_name['Nose']['y']) == (883, 167)
    assert (by_name['Right_Ear']['x'], by_name['Right_Ear']['y']) == (593, 116)
    assert by_name['Thorax']['visibility'] == 0 and by_name['Thorax']['x'] is None


@pytest.mark.parametrize('text',[
    '<ref>Nose</ref><point><1001><10></point>',
    '<ref>Nose</ref><point><-1><10></point>',
    '<ref>Nose</ref><point><10><20><30><40></point>',
    '<ref>Nose</ref><point><10><20>',
    '<ref>Nose</ref><point><10><20></point> trailing text',
    '<ref>mystery</ref><point><10><20></point>',
    '<ref>Nose</ref><box><10><20><30><40></box>',
    '<ref>Nose</ref><point><10><20></point><ref>nose</ref><point><30><40></point>',
])
def test_malformed_or_ambiguous_points_are_not_guessed(text):
    with pytest.raises(AnnotationError):adapt(record(text),'landmarks-1',{0:'Mouse'},NAMES)


@pytest.mark.parametrize('text',[
    '<ref>Mouse</ref><box><100><100><50><50></box>',
    '<ref>Rat</ref><box><10><10><50><50></box>',
    '<ref>Mouse</ref><point><10><10></point>',
])
def test_invalid_detection_rejected(text):
    with pytest.raises(AnnotationError):adapt(record(text),'locate',{0:'Mouse'},NAMES)


def test_truncation_and_json_compatibility():
    r=record('<ref>Nose</ref><point><100><200></point>');r['finish_reason']='length'
    with pytest.raises(AnnotationError,match='output limit'):adapt(r,'landmarks-1',{0:'Mouse'},NAMES)
    raw=record('{"coordinate_space":"normalized_1000","points":[]}')
    assert adapt(raw,'landmarks-1',{0:'Mouse'},NAMES)==parse(raw)
    assert all(p['visibility']==0 for p in adapt(record('None'),'landmarks-1',{0:'Mouse'},NAMES)['points'])


def test_full_harness_maps_local_points_once_and_logs_protocol(tmp_path,monkeypatch):
    root,p=setup_reference(tmp_path)
    p=replace(p,instructions=p.instructions+'\n'+'Extended instruction. '*450+'\nFINAL DIRECTIVE MUST REACH BOTH REQUESTS.')
    # Deliberately retain human labels on disk; the model session must never load them.
    model_project=replace(p,labels=tmp_path/'empty')
    session=Controller(model_project,tmp_path/'session',write_project_labels=False)
    session.open_frame('000.png');sent=[]
    def infer(self,images,prompt,*,schema=None):
        sent.append((images,prompt))
        raw='<ref>Mouse</ref><box><200><200><800><800></box>' if len(images)==1 else ''.join(f'<ref>{n}</ref><point><500><500></point>' for n in NAMES)
        return dict(raw=raw,finish_reason='stop',seconds=.1,usage={})
    monkeypatch.setattr(LocalVision,'infer',infer)
    client=WeVisOneVision('http://127.0.0.1:8092','wevisone',project=model_project,structured_output=False)
    annotate_frame(session,client,expected_instances=1,instructions=p.instructions)
    assert len(sent)==2 and len(sent[1][0])==2
    assert len(p.instructions)>8000
    assert p.instructions in sent[0][1] and p.instructions in sent[1][1]
    assert sent[1][1].startswith('point to: Nose. Left_Ear')
    assert 'All coordinates must be normalized 0..1000 over the entire LOCAL image' in sent[1][1]
    assert p.instructions in sent[1][1]
    assert len(session.frame.instances)==1
    assert all(pt['x']==pytest.approx(50.5) and pt['y']==pytest.approx(50.5) for pt in session.frame.instances[0]['points'])
    log=[json.loads(l) for l in (session.run/'events.jsonl').read_text().splitlines()]
    assert len([e for e in log if e['event']=='model_response'])==2
    assert len([e for e in log if e['event']=='model_response_normalized'])==2
    assert all(e['adapter']==VERSION for e in log if e['event']=='model_response')


def test_actual_comma_separated_reply_with_head():
    raw=('<ref>Nose</ref><point><486><849></point>, <ref>HEAD</ref><point><474><847></point>, '
         '<ref>Left_Ear</ref><point><812><988></point>, <ref>Right_Ear</ref><point><886><988></point>, '
         '<ref>Neck</ref><point><479><847></point>, <ref>THORAX</ref><point><479><847></point>, '
         '<ref>TAIL BASE</ref><point><479><847></point>')
    r=record(raw);result=adapt(r,'landmarks-1',{0:'Mouse'},NAMES)
    assert [p['name'] for p in result['points']]==NAMES
    assert [(p['x'],p['y']) for p in result['points']]==[(486,849),(812,988),(886,988),(479,847),(479,847),(479,847)]
    assert r['format_normalization']['unrequested_landmarks']==[dict(label='HEAD',shape='point',coordinates=[474,847])]
    assert r['raw']==raw
    assert r['format_normalization']['omitted_landmarks']==[]


def test_latest_saved_failure_passes_full_controller(tmp_path,monkeypatch):
    app=Path(__file__).resolve().parents[1]
    saved=app/'comparison/runs/paired-20261029-095336-a1e09c/wevisone_transformers/session/events.jsonl'
    if not saved.exists():pytest.skip('Saved local failed run not present')
    replies=[json.loads(l) for l in saved.read_text().splitlines() if json.loads(l)['event']=='model_response']
    project=c.project(app/'comparison')
    model_project=replace(project,labels=tmp_path/'empty')
    session=Controller(model_project,tmp_path/'replay',write_project_labels=False)
    session.open_frame(replies[0]['frame'])
    pending=iter([{k:v for k,v in r.items() if k not in ('event','time','frame','stage')} for r in replies])
    monkeypatch.setattr(LocalVision,'infer',lambda *a,**kw:dict(next(pending)))
    client=WeVisOneVision('http://127.0.0.1:8092','wevisone',project=model_project,structured_output=False)
    annotate_frame(session,client,expected_instances=1,instructions=project.instructions)
    assert len(session.frame.instances)==1
    assert len(session.frame.instances[0]['points'])==6
    assert all(p['visibility']==1 for p in session.frame.instances[0]['points'])


@pytest.mark.parametrize('separator',[' explanation ', ', explanation ', ',,', ';', '<garbage>'])
def test_separator_allowance_does_not_swallow_arbitrary_text(separator):
    raw='<ref>Nose</ref><point><10><20></point>'+separator+'<ref>Neck</ref><point><20><30></point>'
    with pytest.raises(AnnotationError):adapt(record(raw),'landmarks-1',{0:'Mouse'},NAMES)


def test_qwen_also_receives_complete_long_prompt(tmp_path,monkeypatch):
    root,p=setup_reference(tmp_path)
    long_prompt=p.instructions+'\n'+'Anatomical definition. '*450+'\nFULL PROMPT END'
    session=Controller(replace(p,labels=tmp_path/'empty'),tmp_path/'session',write_project_labels=False)
    session.open_frame('000.png');sent=[]
    def infer(self,images,prompt,*,schema=None):
        sent.append(prompt)
        result={'coordinate_space':'normalized_1000','instances':[dict(class_id=0,bbox=[200,200,800,800])]} if len(images)==1 else {
            'coordinate_space':'normalized_1000','points':[dict(name=n,x=500,y=500,visibility=2) for n in NAMES]}
        return dict(raw=json.dumps(result),finish_reason='stop',seconds=.1,usage={})
    monkeypatch.setattr(LocalVision,'infer',infer)
    annotate_frame(session,LocalVision('http://127.0.0.1:8091','qwen',structured_output=False),expected_instances=1,instructions=long_prompt)
    assert len(sent)==2 and len(long_prompt)>8000
    assert all(prompt.endswith(long_prompt) for prompt in sent)


def test_fresh_run_runs_both_wevisone_first_without_reusing(tmp_path,monkeypatch):
    root,p=setup_reference(tmp_path);c.freeze_reference(root)
    c.write(root/'runtime.local.json',dict(checkpoint=str(tmp_path),qwen_model=str(tmp_path)))
    called=[]
    monkeypatch.setattr(c,'run_arm',lambda root,out,arm,cfg,runtime:called.append((out,arm['name'])))
    c.workflow(SimpleNamespace(workspace=str(root),reuse_qwen=None,wevisone_first=True))
    assert [name for out,name in called]==['wevisone_transformers','qwen_llamacpp']
    meta=c.read(called[0][0]/'configuration.json')
    assert meta['reused_qwen'] is None and meta['qwen_baseline_prompt_audit'] is None
    assert meta['anatomical_prompt']['text']==p.instructions and meta['anatomical_prompt']['truncated'] is False


def test_prompt_audit_detects_old_truncation(tmp_path):
    baseline=tmp_path/'baseline';folder=baseline/'qwen_llamacpp/session';folder.mkdir(parents=True)
    full='A'*8000+'FULL END'
    rows=[dict(event='model_response',stage='locate',prompt='Operator task: '+full[:8000]),
          dict(event='model_response',stage='landmarks-1',prompt='Operator definitions/task: '+full[:8000])]
    (folder/'events.jsonl').write_text('\n'.join(json.dumps(r) for r in rows))
    result=c.baseline_prompt_audit(baseline,full)
    assert result['matches_current_anatomical_prompt'] is False
    assert result['variants'][0]['characters']==8000 and result['variants'][0]['is_prefix_of_current_prompt'] is True


def test_rerun_reuses_qwen_without_starting_it(tmp_path,monkeypatch):
    root,p=setup_reference(tmp_path);c.freeze_reference(root)
    baseline=root/'runs/baseline';q=baseline/'qwen_llamacpp';q.mkdir(parents=True)
    cfg=c.read(root/'comparison.json')
    c.write(baseline/'configuration.json',dict(comparison=cfg,reference_sha256=c.sha(root/'reference/frozen.json')))
    c.write(q/'batch.json',dict(status='completed',frames_attempted=50))
    c.write(q/'predictions.json',[dict(frame=f.name,status='failed',instances=[]) for f in p.frames])
    original=c.sha(q/'predictions.json')
    c.write(root/'runtime.local.json',dict(checkpoint=str(tmp_path),qwen_model='DOES_NOT_EXIST'))
    called=[];monkeypatch.setattr(c,'run_arm',lambda root,out,arm,cfg,runtime:called.append((out,arm)))
    c.workflow(SimpleNamespace(workspace=str(root),reuse_qwen=str(baseline)))
    assert [a['name'] for _,a in called]==['wevisone_transformers']
    out=called[0][0]
    assert c.sha(out/'qwen_llamacpp/predictions.json')==original==c.sha(q/'predictions.json')
    assert (out/'qwen_llamacpp/baseline_configuration.json').exists()
    assert (out/'comparison.csv').exists()
    assert c.read(out/'configuration.json')['reused_qwen']=='runs\\baseline' or c.read(out/'configuration.json')['reused_qwen']=='runs/baseline'
    changed=dict(cfg,max_tokens=17)
    with pytest.raises(AnnotationError,match='setting changed'):c.validate_qwen_baseline(root,baseline,changed)
    old=c.read(baseline/'configuration.json');old['reference_sha256']='wrong';c.write(baseline/'configuration.json',old)
    with pytest.raises(AnnotationError,match='different frozen'):c.validate_qwen_baseline(root,baseline,cfg)


def test_multi_instance_comma_separated_boxes_and_native_revise(tmp_path, monkeypatch):
    from annotator.annotation_agent import converse
    r = record('<ref>Mouse</ref><box><100><100><300><300>,<500><500><800><800></box>')
    located = adapt(r, 'locate', {0: 'Mouse'}, NAMES)
    assert len(located['instances']) == 2
    assert located['instances'][0]['bbox'] == [100, 100, 300, 300]
    assert located['instances'][1]['bbox'] == [500, 500, 800, 800]

    # Duplicate comma-separated points for a single landmark remain rejected.
    with pytest.raises(AnnotationError, match='Duplicate'):
        adapt(record('<ref>Nose</ref><point><100><200>,<300><400></point>'), 'landmarks-1', {0: 'Mouse'}, NAMES)

    # Native revision updates only requested landmarks and locks others.
    root, p = setup_reference(tmp_path)
    model_project = replace(p, labels=tmp_path / 'empty')
    session = Controller(model_project, tmp_path / 'session_revise', write_project_labels=False)
    session.open_frame('000.png')
    sent_prompts = []

    def fake_infer(self, images, prompt, *, schema=None):
        sent_prompts.append((prompt, schema))
        if schema is None:
            return dict(raw='The ears are clearly visible.<|im_end|>', finish_reason='stop', seconds=.1, usage={})
        if 'message' in schema.get('properties', {}):
            return dict(raw='<ref>Left_Ear</ref><point><300><400></point>', finish_reason='stop', seconds=.1, usage={})
        if len(images) == 1:
            return dict(raw='<ref>Mouse</ref><box><100><100><900><900></box>', finish_reason='stop', seconds=.1, usage={})
        return dict(raw=''.join(f'<ref>{n}</ref><point><500><500></point>' for n in NAMES), finish_reason='stop', seconds=.1, usage={})

    monkeypatch.setattr(LocalVision, 'infer', fake_infer)
    client = WeVisOneVision('http://127.0.0.1:8092', 'wevisone', project=model_project, structured_output=False)
    annotate_frame(session, client, expected_instances=1, instructions=p.instructions)
    inst_id = session.frame.instances[0]['id']
    nose_before = dict(session.frame.instances[0]['points'][0])

    chat_reply = converse(session, client, 'Are the ears visible?', instance_id=inst_id, revise=False)
    assert chat_reply == 'The ears are clearly visible.'

    revise_reply = converse(session, client, 'Adjust left ear', instance_id=inst_id, revise=True, point_names=['Left_Ear'])
    assert 'Left_Ear' in revise_reply
    assert sent_prompts[-1][0].startswith('point to: Left_Ear\n')
    assert session.frame.instances[0]['points'][0] == nose_before
    assert session.frame.instances[0]['points'][1]['x'] != nose_before['x']
