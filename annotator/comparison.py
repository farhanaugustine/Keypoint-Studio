"""Manual reference gate -> sequential servers -> raw predictions and reference-based CSVs.

No model/server starts on import, init, status or report. Run is an explicit operator action.
This first benchmark supports one animal per frame to avoid ambiguous instance matching.
"""
from __future__ import annotations
import argparse
import csv
from dataclasses import replace
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import socket
import statistics
import subprocess
import sys
import time
import uuid
from urllib.request import urlopen
from .annotation_project import Project,AnnotationError,decode_labels,encode_labels,ModelSettings
from .annotation_controller import Controller
from .annotation_agent import LocalVision,annotate_frame

APP=Path(__file__).resolve().parents[1]
DEFINITIONS=('One mouse viewed from above. Nose: anterior nasal tip. Left_Ear and Right_Ear: '
 'center of each ear pinna, using the animal\'s anatomical left/right relative to neck-to-nose direction, '
 'never fixed image sides. Neck: dorsal midline at the junction of head and torso. Thorax: dorsal midline '
 'at the center of the ribcage. Tail_base: junction of tail and rump, not the free tail end. '
 'Visibility 2 means visible, 1 means occluded but inferable with a coordinate, 0 means unknown with null coordinates.')

def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,obj):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    temp=p.with_suffix(p.suffix+'.tmp');temp.write_text(json.dumps(obj,indent=2)+'\n',encoding='utf-8');temp.replace(p)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def csv_write(p,rows,fields):
    with Path(p).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rows)
def project(root):return Project.load(Path(root)/'reference.annotator.json')

def initialize(args):
    from PIL import Image
    source=Path(args.images).resolve();root=Path(args.workspace).resolve()
    if root.exists():raise AnnotationError('Comparison folder exists; use run/status to resume or choose a new folder')
    frames=sorted(p for p in source.iterdir() if p.suffix.lower() in {'.jpg','.jpeg','.png','.bmp','.tif','.tiff'})
    if len(frames)!=50 or len({p.stem.lower() for p in frames})!=50:
        raise AnnotationError('This benchmark requires exactly 50 images with unique stems')
    for p in frames:
        with Image.open(p) as im:
            if im.getexif().get(274,1)!=1:raise AnnotationError('Normalize EXIF orientation first: '+p.name)
    (root/'images').mkdir(parents=True)
    cohort=[]
    for p in frames:
        dst=root/'images'/p.name;shutil.copyfile(p,dst)
        cohort.append({'frame':p.name,'sha256':sha(dst)})
    write(root/'cohort.json',cohort)
    write(root/'reference.annotator.json',{'kind':'qwarf.annotator.project','schema_version':1,
        'name':'Manual independent reference - 50 frames','image_dir':'images','label_dir':'reference/labels',
        'keypoint_names':['Nose','Left_Ear','Right_Ear','Neck','Thorax','Tail_base'],
        'classes':{'0':'Mouse'},'max_animals':1,'instructions':DEFINITIONS,'model':{}})
    # External installations/weights are runtime dependencies, not copied into this portable project.
    home=Path.home()
    runtime={'checkpoint':str(Path(args.checkpoint).resolve()),
       'llama_server':str(home/'.qwarf/core/b11556-cu13.4/llama-server.exe'),
       'qwen_model':str(home/'.qwarf/models/gguf/thinkingcap-qwen38-27b/mtp/ThinkingCap-Qwen3.8-27B-Q4_K_M.gguf'),
       'qwen_mmproj':str(home/'.qwarf/models/gguf/thinkingcap-qwen38-27b/mtp/mmproj-ThinkingCap-Qwen3.8-27B-f16.gguf')}
    write(root/'runtime.local.json',runtime)
    write(root/'comparison.json',{'schema_version':1,'frame_count':50,'max_tokens':1024,'request_timeout':300,
       'startup_timeout':600,'structured_output':False,'pck_fraction':0.1,
       'notes':'Same JSON prompts and supplied images; no grammar constraints for either arm. Different runtimes and precision. No anatomical accuracy promised.',
       'arms':[
         {'name':'qwen_llamacpp','alias':'qwarf-thinkingcap-qwen38-27b-q4','port':8091,
          'command':['{llama_server}','-m','{qwen_model}','--mmproj','{qwen_mmproj}','--image-min-tokens','1024','--host','127.0.0.1','--port','8091','--alias','qwarf-thinkingcap-qwen38-27b-q4','-c','16384','-ngl','99','--parallel','1','--jinja']},
         {'name':'wevisone_transformers','alias':'wevisone-vl-4b','port':8092,
          'command':['{python}','-m','annotator.transformers_server','--checkpoint','{checkpoint}','--port','8092','--serve']} ]})
    print('Created '+str(root)+'. Run the workflow to annotate the reference set first.')

def cohort_check(root):
    p=project(root);cohort=read(root/'cohort.json')
    if len(cohort)!=50 or [x['frame'] for x in cohort]!=[x.name for x in p.frames]:raise AnnotationError('Cohort/config changed')
    for row in cohort:
        if sha(p.images/row['frame'])!=row['sha256']:raise AnnotationError('Image changed: '+row['frame'])
    return p

def reference_records(root):
    # Only explicit GUI operator-approved saves count. Existing model TXT files never get imported.
    approved={};timings={}
    for folder in sorted((root/'human_sessions').glob('*')):
        eventfile=folder/'events.jsonl'
        if not eventfile.exists():continue
        for line in eventfile.read_text(encoding='utf-8').splitlines():
            try:r=json.loads(line)
            except json.JSONDecodeError:continue
            if r['event']=='saved' and r.get('operator_approved'):
                approved.setdefault(r['frame'],set()).add(r['sha256'])
            if r['event']=='human_time':timings[(folder.name,r['frame'])]=r
    totals={}
    for (session,frame),r in timings.items():
        row=totals.setdefault(frame,dict(frame=frame,elapsed_seconds=0.,active_seconds=0.,idle_seconds=0.,unfocused_seconds=0.,visits=0,saves=0,interactions=0))
        for k in row:
            if k!='frame':row[k]+=r.get(k,0)
    return approved,totals

def freeze_reference(root):
    from PIL import Image
    p=cohort_check(root);approved,timing=reference_records(root);records=[]
    for frame in p.frames:
        label=p.labels/(frame.stem+'.txt')
        if not label.exists() or sha(label) not in approved.get(frame.name,set()):
            raise AnnotationError('Still needs manual Approve & save: '+frame.name)
        with Image.open(frame) as im:size=im.size
        items=decode_labels(label.read_bytes(),p,size)
        if len(items)!=1:raise AnnotationError('Reference must contain exactly one mouse: '+frame.name)
        records.append({'frame':frame.name,'label_sha256':sha(label),'size':size,'instances':items})
    result={'project_sha256':sha(p.path),'cohort_sha256':sha(root/'cohort.json'),'records':records,
        'provenance':'Independent manual GUI annotations; no model suggestions loaded. Single annotator, not infallible ground truth.'}
    write(root/'reference/frozen.json',result)
    landmarks=[]
    for r in records:
        for pt in r['instances'][0]['points']:
            landmarks.append(dict(frame=r['frame'],keypoint=pt['name'],x=pt['x'],y=pt['y'],visibility=pt['visibility']))
    csv_write(root/'reference/keypoints.csv',landmarks,['frame','keypoint','x','y','visibility'])
    export_human(root,timing)
    return result

def reference_check(root):
    p=cohort_check(root);f=read(root/'reference/frozen.json')
    if f['project_sha256']!=sha(p.path) or f['cohort_sha256']!=sha(root/'cohort.json'):raise AnnotationError('Reference configuration changed; create a new comparison workspace')
    for r in f['records']:
        if sha(p.labels/(Path(r['frame']).stem+'.txt'))!=r['label_sha256']:
            raise AnnotationError('Frozen human labels changed; create a new comparison workspace')
    return f

def export_human(root,timing=None):
    if timing is None:_,timing=reference_records(root)
    fields=['frame','elapsed_seconds','active_seconds','idle_seconds','unfocused_seconds','visits','saves','interactions']
    csv_write(root/'human_per_frame.csv',list(timing.values()),fields)
    totals={k:sum(r[k] for r in timing.values()) for k in fields if k!='frame'}
    totals.update(frames_timed=len(timing),idle_threshold_seconds=60,
        meaning='Sum of GUI observation intervals across sessions; active is focused time within 60s of input, not cognitive effort')
    csv_write(root/'human_batch.csv',[totals],list(totals))

def command_for(arm,runtime):
    values={**runtime,'python':sys.executable}
    return [s.format(**values) for s in arm['command']]

def require_free_port(port):
    with socket.socket() as sock:
        try:sock.bind(('127.0.0.1',port))
        except OSError:raise AnnotationError(f'Port {port} is occupied; close that server yourself or choose another port. No process was stopped.')

def run_arm(root,output,arm,cfg,runtime):
    p=cohort_check(root);armdir=output/arm['name'];armdir.mkdir()
    endpoint=f"http://127.0.0.1:{arm['port']}"
    require_free_port(arm['port'])
    cmd=command_for(arm,runtime);started=time.perf_counter();proc=None;frame_rows=[];predictions=[];batch_start=None
    # Replace label source with an empty arm-owned path so reference labels cannot enter drafts.
    model_project=replace(p,labels=armdir/'empty_input_labels',model=ModelSettings())
    session=Controller(model_project,armdir/'session',write_project_labels=False)
    if arm['name']=='wevisone_transformers':
        from .wevisone_adapter import WeVisOneVision
        client=WeVisOneVision(endpoint,arm['alias'],cfg['max_tokens'],project=model_project,
            structured_output=False,timeout=cfg['request_timeout'])
    else:
        client=LocalVision(endpoint,arm['alias'],cfg['max_tokens'],structured_output=cfg['structured_output'],timeout=cfg['request_timeout'])
    summary={'arm':arm['name'],'status':'starting','command':cmd,'backend_startup_seconds':None,'batch_seconds':0,'total_with_startup_seconds':0}
    write(armdir/'batch.json',summary)
    try:
        with (armdir/'server.log').open('w',encoding='utf-8') as log:
            proc=subprocess.Popen(cmd,cwd=APP,stdout=log,stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            ready=False
            while time.perf_counter()-started<cfg['startup_timeout']:
                if proc.poll() is not None:raise AnnotationError('Server exited; see '+str(armdir/'server.log'))
                try:
                    if arm['alias'] in client.models():ready=True;break
                except Exception:pass
                time.sleep(1)
            if not ready:raise AnnotationError('Server startup timed out')
            summary['backend_startup_seconds']=time.perf_counter()-started
            batch_start=time.perf_counter();summary['status']='running'
            for frame in p.frames:
                reference_check(root)
                t=time.perf_counter();ok=False;error='';session.open_frame(frame.name)
                before=time.perf_counter()
                try:
                    annotate_frame(session,client,expected_instances=1,instructions=p.instructions)
                    ok=True
                except Exception as exc:error=str(exc)
                item={'frame':frame.name,'status':'ok' if ok else 'failed','instances':session.frame.instances if ok else [],'error':error}
                predictions.append(item)
                frame_rows.append({'frame':frame.name,'status':item['status'],'elapsed_seconds':time.perf_counter()-t,
                    'harness_seconds':time.perf_counter()-before,'error':error})
                write(armdir/'predictions.json',predictions)
                csv_write(armdir/'frames.csv',frame_rows,['frame','status','elapsed_seconds','harness_seconds','error'])
                print(f"{arm['name']}: {len(frame_rows)}/50 {frame.name} {item['status']}",flush=True)
                if arm['name']=='wevisone_transformers' and len(frame_rows)==1 and not ok:
                    raise AnnotationError('WeVisOne first-frame check failed; stopped before the remaining 49 frames. '+error)
            summary.update(status='completed',batch_seconds=time.perf_counter()-batch_start,
                frames_attempted=len(frame_rows),frames_successful=sum(r['status']=='ok' for r in frame_rows),
                frames_failed=sum(r['status']!='ok' for r in frame_rows),warmup='No excluded warm-up; first frame retained')
    except BaseException as exc:
        summary.update(status='interrupted' if isinstance(exc,KeyboardInterrupt) else 'failed',error=str(exc));raise
    finally:
        if batch_start is not None:summary['batch_seconds']=time.perf_counter()-batch_start
        summary.update(frames_attempted=len(frame_rows),frames_successful=sum(r['status']=='ok' for r in frame_rows),
            frames_failed=sum(r['status']!='ok' for r in frame_rows))
        # Only the server process created by this arm is stopped. No taskkill/process-name matching.
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:proc.wait(timeout=30)
            except subprocess.TimeoutExpired:proc.kill();proc.wait(timeout=10)
        summary['total_with_startup_seconds']=time.perf_counter()-started
        calls=[]
        for line in (session.run/'events.jsonl').read_text(encoding='utf-8').splitlines():
            r=json.loads(line)
            if r['event']=='model_response':
                calls.append(dict(frame=r['frame'],stage=r['stage'],request_seconds=r['seconds'],
                    prompt_tokens=r.get('usage',{}).get('prompt_tokens'),completion_tokens=r.get('usage',{}).get('completion_tokens'),
                    finish_reason=r.get('finish_reason'),structured_output=r.get('structured_output_requested'),
                    backend=arm['name']))
        csv_write(armdir/'requests.csv',calls,['frame','stage','request_seconds','prompt_tokens','completion_tokens','finish_reason','structured_output','backend'])
        for row in frame_rows:
            row['successful_http_calls']=sum(c['frame']==row['frame'] for c in calls)
            row['successful_http_seconds']=sum(c['request_seconds'] for c in calls if c['frame']==row['frame'])
        csv_write(armdir/'frames.csv',frame_rows,['frame','status','elapsed_seconds','harness_seconds','successful_http_calls','successful_http_seconds','error'])
        write(armdir/'batch.json',summary)
        csv_write(armdir/'batch.csv',[summary],list(summary))

def evaluate(root,output):
    reference=reference_check(root)
    metadata=read(output/'configuration.json') if (output/'configuration.json').exists() else {}
    cfg=metadata.get('comparison') or read(root/'comparison.json')
    all_summary=[]
    refs={r['frame']:r for r in reference['records']}
    for arm in cfg['arms']:
        folder=output/arm['name']
        if not (folder/'predictions.json').exists():continue
        predictions={r['frame']:r for r in read(folder/'predictions.json')};rows=[]
        for frame,ref in refs.items():
            actual=ref['instances'][0];pred=predictions.get(frame,{})
            items=pred.get('instances',[]) if pred.get('status')=='ok' else []
            candidate=items[0] if len(items)==1 and items[0]['class_id']==actual['class_id'] else None
            by_name={r['name']:r for r in candidate['points']} if candidate else {}
            a,b,c,d=actual['bbox'];scale=math.hypot(c-a,d-b)
            for target in actual['points']:
                guess=by_name.get(target['name'],{});score=target['visibility']==2
                present=guess.get('visibility',0)>0;err=None
                if target['visibility']>0 and present:err=math.hypot(target['x']-guess['x'],target['y']-guess['y'])
                rows.append(dict(frame=frame,keypoint=target['name'],reference_x=target['x'],reference_y=target['y'],
                    reference_visibility=target['visibility'],predicted_x=guess.get('x'),predicted_y=guess.get('y'),
                    predicted_visibility=guess.get('visibility',0),error_px=err,
                    normalized_error=err/scale if err is not None else None,primary_eligible=score,
                    missing_prediction=score and not present,pck_success=score and err is not None and err<=cfg['pck_fraction']*scale,
                    frame_status=pred.get('status','not_attempted')))
        csv_write(folder/'keypoints.csv',rows,list(rows[0]))
        summaries=[]
        for name in ['ALL',*project(root).keypoints]:
            eligible=[r for r in rows if r['primary_eligible'] and (name=='ALL' or r['keypoint']==name)]
            errors=[r['error_px'] for r in eligible if r['error_px'] is not None]
            summaries.append(dict(arm=arm['name'],keypoint=name,reference_visible=len(eligible),predictions_scored=len(errors),
                missing_predictions=sum(r['missing_prediction'] for r in eligible),
                mean_error_px=statistics.mean(errors) if errors else None,median_error_px=statistics.median(errors) if errors else None,
                pck=sum(r['pck_success'] for r in eligible)/len(eligible) if eligible else None,
                pck_threshold_fraction=cfg['pck_fraction'],normalization='reference bounding-box diagonal',
                note='Mean/median are conditional on returned predictions; PCK counts missing/failed predictions as failures. Reference visibility 1 excluded from primary score.',
                protocol_note=metadata.get('protocol_note',''),
                reused_qwen_prompt_matches=(metadata.get('qwen_baseline_prompt_audit') or {}).get('matches_current_anatomical_prompt')))
        csv_write(folder/'accuracy.csv',summaries,list(summaries[0]));all_summary.extend(summaries)
    if all_summary:csv_write(output/'comparison.csv',all_summary,list(all_summary[0]))
    export_human(root)

def workflow(args):
    root=Path(args.workspace).resolve()
    lock=root/'workflow.lock'
    try:
        with lock.open('x') as f:f.write(str(os.getpid()))
    except FileExistsError:
        raise AnnotationError('Another workflow owns workflow.lock. If a previous run crashed, close its processes before removing that file.')
    try:_workflow(args)
    finally:lock.unlink()

def _workflow(args):
    root=Path(args.workspace).resolve();p=cohort_check(root)
    if not (root/'reference/frozen.json').exists():
        run=root/'human_sessions'/('manual-'+time.strftime('%Y%m%d-%H%M%S')+'-'+uuid.uuid4().hex[:6])
        subprocess.run([sys.executable,str(APP/'annotate.py'),'gui',str(p.path),'--manual','--run-dir',str(run),
            '--title','Reference annotation: manually label and approve every frame'],cwd=APP,check=True)
        export_human(root)
        freeze_reference(root)
    reference_check(root)
    cfg=read(root/'comparison.json');runtime=read(root/'runtime.local.json')
    if getattr(args,'wevisone_first',False):
        cfg['arms'].sort(key=lambda a:a['name']!='wevisone_transformers')
    if cfg['structured_output'] is not False:
        raise AnnotationError('This paired workflow requires structured_output=false for both backends')
    baseline=Path(args.reuse_qwen).resolve() if getattr(args,'reuse_qwen',None) else None
    old_config=validate_qwen_baseline(root,baseline,cfg) if baseline else None
    for key,path in runtime.items():
        if baseline and key!='checkpoint':continue
        if not Path(path).exists():raise AnnotationError(f'Missing {key}: {path}. Edit runtime.local.json; annotations are saved.')
    for arm in cfg['arms']:
        if arm['name']=='wevisone_transformers':
            from .wevisone_adapter import VERSION
            arm['adapter']=VERSION
            arm['landmark_prompt']='Native point-to prompt with same definitions and GLOBAL/LOCAL images'
    cfg['notes']='Shared full anatomical instructions, temperature/output budget/crop rules; WeVisOne native points and Qwen JSON use different output protocols. No grammar constraints. Different runtimes and precision.'
    print('Anatomical instructions: '+str(len(p.instructions))+' characters, no character truncation.',flush=True)
    prompt_audit=baseline_prompt_audit(baseline,p.instructions) if baseline else None
    if prompt_audit and not prompt_audit['matches_current_anatomical_prompt']:
        print('PROMPT NOTE: reused Qwen results do not contain the full current anatomical prompt. '
              'WeVisOne will receive all '+str(len(p.instructions))+' characters. See configuration.json.',flush=True)
    output=root/'runs'/('paired-'+time.strftime('%Y%m%d-%H%M%S')+'-'+uuid.uuid4().hex[:6]);output.mkdir(parents=True)
    (output/'anatomical_prompt.txt').write_text(p.instructions,encoding='utf-8')
    write(output/'configuration.json',{'comparison':cfg,'runtime':runtime,'reference_sha256':sha(root/'reference/frozen.json'),
        'python':sys.executable,'source_sha256':{p.name:sha(p) for p in Path(__file__).parent.glob('*.py')},
        'reused_qwen':str(baseline.relative_to(root)) if baseline and baseline.is_relative_to(root) else str(baseline) if baseline else None,
        'anatomical_prompt':{'characters':len(p.instructions),'sha256':hashlib.sha256(p.instructions.encode()).hexdigest(),
            'text':p.instructions,'truncated':False},
        'qwen_baseline_prompt_audit':prompt_audit,
        'protocol_note':'WeVisOne native adapter and point-to landmark prompt; full anatomical instructions without character truncation. '
            'Reused Qwen may have used the former 8000-character cap: inspect qwen_baseline_prompt_audit. This is not an identical-prompt comparison.'})
    if baseline:
        shutil.copytree(baseline/'qwen_llamacpp',output/'qwen_llamacpp')
        write(output/'qwen_llamacpp/baseline_configuration.json',old_config)
        write(output/'qwen_llamacpp/reused_from.json',{'baseline':str(baseline.relative_to(root)) if baseline.is_relative_to(root) else str(baseline),
            'source_files_sha256':{str(p.relative_to(baseline/'qwen_llamacpp')):sha(p) for p in (baseline/'qwen_llamacpp').rglob('*') if p.is_file()},
            'note':'Copied existing results and timings; no Qwen inference was run in this trial.'})
    try:
        for arm in cfg['arms']:
            if baseline and arm['name']=='qwen_llamacpp':continue
            run_arm(root,output,arm,cfg,runtime)
    finally:evaluate(root,output)
    print('Comparison saved: '+str(output))

def validate_qwen_baseline(root,baseline,cfg):
    old=read(baseline/'configuration.json')
    if old['reference_sha256']!=sha(root/'reference/frozen.json'):
        raise AnnotationError('Baseline uses a different frozen human reference')
    for k in ('frame_count','max_tokens','request_timeout','structured_output','pck_fraction'):
        if old['comparison'][k]!=cfg[k]:raise AnnotationError('Baseline comparison setting changed: '+k)
    old_arm=next(a for a in old['comparison']['arms'] if a['name']=='qwen_llamacpp')
    new_arm=next(a for a in cfg['arms'] if a['name']=='qwen_llamacpp')
    if old_arm!=new_arm:raise AnnotationError('Baseline Qwen arm settings changed')
    batch=read(baseline/'qwen_llamacpp/batch.json')
    predictions=read(baseline/'qwen_llamacpp/predictions.json')
    expected={r['frame'] for r in read(root/'cohort.json')}
    if batch['status']!='completed' or batch['frames_attempted']!=50 or len(predictions)!=50 or {r['frame'] for r in predictions}!=expected:
        raise AnnotationError('Qwen baseline must be a completed 50-frame run on this cohort')
    return old

def baseline_prompt_audit(baseline,instructions):
    path=baseline/'qwen_llamacpp/session/events.jsonl'
    expected_hash=hashlib.sha256(instructions.encode()).hexdigest()
    if not path.exists():
        return {'matches_current_anatomical_prompt':False,'reason':'Baseline request log unavailable'}
    variants={};counts={};found=0
    for line in path.read_text(encoding='utf-8').splitlines():
        r=json.loads(line)
        if r.get('event')!='model_response':continue
        stage=r.get('stage','')
        if stage!='locate' and not stage.startswith('landmarks-'):continue
        marker='Operator task: ' if stage=='locate' else 'Operator definitions/task: '
        before,sep,text=r.get('prompt','').partition(marker)
        digest=hashlib.sha256(text.encode()).hexdigest() if sep else None
        variants[str(digest)]={'sha256':digest,'characters':len(text) if sep else None,
            'is_prefix_of_current_prompt':bool(sep) and instructions.startswith(text),
            'matches_current_anatomical_prompt':bool(sep) and digest==expected_hash}
        counts[str(digest)]=counts.get(str(digest),0)+1;found+=1
    return {'requests_checked':found,'matches_current_anatomical_prompt':bool(found) and all(v['matches_current_anatomical_prompt'] for v in variants.values()),
        'variants':[dict(v,requests=counts[k]) for k,v in variants.items()]}

def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    i=sub.add_parser('init');i.add_argument('--images',required=True);i.add_argument('--checkpoint',required=True);i.add_argument('--workspace',default='comparison')
    for name in ('run','status'):
        s=sub.add_parser(name);s.add_argument('--workspace',default='comparison')
        if name=='run':
            s.add_argument('--reuse-qwen',help='Completed baseline folder: reuse its Qwen results and run only WeVisOne')
            s.add_argument('--wevisone-first',action='store_true',help='Run WeVisOne first, including its first-frame format check, then Qwen')
    r=sub.add_parser('report');r.add_argument('--workspace',default='comparison');r.add_argument('--run',required=True)
    args=p.parse_args()
    try:
        if args.command=='init':initialize(args)
        elif args.command=='run':workflow(args)
        elif args.command=='report':evaluate(Path(args.workspace).resolve(),Path(args.run).resolve())
        else:
            root=Path(args.workspace).resolve();cohort_check(root);approved,timing=reference_records(root)
            print(f'{len(approved)}/50 frames have operator-approved save records; frozen={(root/"reference/frozen.json").exists()}')
            if (root/'reference/frozen.json').exists():reference_check(root)
            print('No models started. Runtime paths:',json.dumps(read(root/'runtime.local.json'),indent=2))
    except (AnnotationError,OSError,ValueError) as exc:p.exit(2,str(exc)+'\n')
if __name__=='__main__':main()
