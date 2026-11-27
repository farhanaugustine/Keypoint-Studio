import base64
from io import BytesIO
import json
from pathlib import Path
import sys
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pytest
from PIL import Image
from annotator import comparison as c
from annotator.human_timing import HumanTimer
from annotator.transformers_server import decode_request
from annotator.annotation_agent import LocalVision
from annotator.annotation_project import encode_labels


def setup_reference(tmp_path):
    src=tmp_path/'source';src.mkdir()
    for i in range(50):Image.new('RGB',(100,100)).save(src/f'{i:03}.png')
    root=tmp_path/'study'
    c.initialize(SimpleNamespace(images=str(src),workspace=str(root),checkpoint=str(tmp_path)))
    p=c.project(root);p.labels.mkdir(parents=True)
    logs=root/'human_sessions/manual';logs.mkdir(parents=True)
    with (logs/'events.jsonl').open('w') as f:
        for frame in p.frames:
            item=dict(class_id=0,bbox=[10,10,90,90],points=[dict(name=n,x=50,y=50,visibility=2) for n in p.keypoints])
            label=p.labels/(frame.stem+'.txt');label.write_bytes(encode_labels([item],p,(100,100)))
            f.write(json.dumps(dict(event='saved',frame=frame.name,operator_approved=True,sha256=c.sha(label)))+'\n')
    return root,p


def test_reference_requires_manual_approval_and_freezes_hashes(tmp_path):
    root,p=setup_reference(tmp_path)
    event=root/'human_sessions/manual/events.jsonl';original=event.read_text();event.write_text('')
    with pytest.raises(ValueError,match='manual'):c.freeze_reference(root)
    event.write_text(original);c.freeze_reference(root);c.reference_check(root)
    (p.labels/'000.txt').write_text('')
    with pytest.raises(ValueError,match='changed'):c.reference_check(root)


def test_missing_failures_stay_in_accuracy_denominator(tmp_path):
    root,p=setup_reference(tmp_path);ref=c.freeze_reference(root)
    out=root/'runs/test';folder=out/'qwen_llamacpp';folder.mkdir(parents=True)
    # One perfect frame, one failed and 48 not attempted: PCK must be 1/50, not 1.
    c.write(folder/'predictions.json',[dict(frame='000.png',status='ok',instances=ref['records'][0]['instances']),
        dict(frame='001.png',status='failed',instances=[])])
    c.evaluate(root,out)
    import csv
    rows=list(csv.DictReader((out/'comparison.csv').open()))
    all_points=rows[0]
    assert float(all_points['pck'])==.02
    assert int(all_points['missing_predictions'])==294
    assert float(all_points['mean_error_px'])==0


def test_human_timer_partitions_time_and_revisits():
    now=[0.];records=[]
    s=SimpleNamespace(current='a',log=lambda event,data:records.append((event,data)))
    t=HumanTimer(s,clock=lambda:now[0])
    now[0]=90;t.update()  # 60 active + 30 idle
    t.update(focused=False);now[0]=100;t.update()
    s.current='b';t.update();now[0]=105;t.update();s.current='a';t.update()
    assert t.values['a']['active_seconds']==60
    assert t.values['a']['idle_seconds']==30
    assert t.values['a']['unfocused_seconds']==10
    assert t.visits['a']==2
    t.close()
    assert sum(t.values['a'][k] for k in ('active_seconds','idle_seconds','unfocused_seconds'))==t.values['a']['elapsed_seconds']


def test_bridge_multiimage_and_schema_rejection():
    buf=BytesIO();Image.new('RGB',(8,8)).save(buf,format='PNG')
    uri='data:image/png;base64,'+base64.b64encode(buf.getvalue()).decode()
    payload={'model':'test','messages':[{'role':'user','content':[
        {'type':'image_url','image_url':{'url':uri}}, {'type':'image_url','image_url':{'url':uri}},
        {'type':'text','text':'same prompt'}]}]}
    messages,images,limit=decode_request(payload,'test')
    assert len(images)==2 and messages[0]['content'][-1]['text']=='same prompt'
    payload['response_format']={'type':'json_object'}
    with pytest.raises(ValueError,match='grammar'):decode_request(payload,'test')
    payload.pop('response_format');payload['messages'][0]['content'][0]['image_url']['url']='https://example.org/image.png'
    with pytest.raises(ValueError,match='inline PNG'):decode_request(payload,'test')


def test_client_models_and_unconstrained_payload(monkeypatch):
    from annotator import annotation_agent as module
    sent=[]
    def reply(request,timeout):
        if request.data is None:return BytesIO(b'{"data":[{"id":"local"}]}')
        sent.append(json.loads(request.data))
        return BytesIO(b'{"choices":[{"message":{"content":"{}"},"finish_reason":"stop"}]}')
    monkeypatch.setattr(module,'urlopen',reply)
    client=LocalVision('http://127.0.0.1:8092','local',structured_output=False)
    assert client.models()==['local']
    record=client.infer([('view','encoded')],'prompt',schema={'properties':{}})
    assert 'response_format' not in sent[0] and record['structured_output_requested'] is False
    assert record['prompt']=='prompt' and record['image_sha256']
    assert sent[0]["reasoning_effort"] == "none" and sent[0]["chat_template_kwargs"] == {"enable_thinking": False}
    low = LocalVision(client.endpoint, client.model, max_tokens=256, qwen_thinking="low")
    assert low.infer([], "prompt")["thinking_requested"]
    assert sent[1]["reasoning_effort"] == "low" and sent[1]["reasoning_budget_tokens"] == 64
    assert sent[1]["chat_template_kwargs"] == {"enable_thinking": True}


@pytest.mark.parametrize('arm_index,expected_failures',[(0,50),(1,1)])
def test_managed_arm_stops_only_its_process(tmp_path,monkeypatch,arm_index,expected_failures):
    root,p=setup_reference(tmp_path);c.freeze_reference(root)
    cfg=c.read(root/'comparison.json');out=root/'trial';out.mkdir()
    stopped=[]
    class Proc:
        def __init__(self,*a,**kw):self.returncode=None
        def poll(self):return self.returncode
        def terminate(self):self.returncode=0;stopped.append('own')
        def wait(self,timeout=None):return self.returncode
    monkeypatch.setattr(c.subprocess,'Popen',Proc)
    monkeypatch.setattr(c,'require_free_port',lambda p:None)
    monkeypatch.setattr(c.LocalVision,'models',lambda s:[cfg['arms'][arm_index]['alias']])
    monkeypatch.setattr(c,'annotate_frame',lambda *a,**kw:(_ for _ in ()).throw(ValueError('synthetic protocol failure')))
    if arm_index==1:
        with pytest.raises(ValueError,match='first-frame check failed'):
            c.run_arm(root,out,cfg['arms'][arm_index],cfg,c.read(root/'runtime.local.json'))
    else:
        c.run_arm(root,out,cfg['arms'][arm_index],cfg,c.read(root/'runtime.local.json'))
    assert stopped==['own']
    arm=out/cfg['arms'][arm_index]['name']
    result=c.read(arm/'batch.json')
    assert result['frames_failed']==expected_failures
    assert result['status']==('failed' if arm_index==1 else 'completed')
    assert len(c.read(arm/'predictions.json'))==expected_failures
