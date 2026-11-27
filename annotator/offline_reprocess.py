"""Conservative post-hoc replay of saved native landmarks. No server/model imports.

python -m annotator.offline_reprocess --source comparison/runs/paired-...
Paths are relative to the standalone project, irrespective of the working directory.
The original run and the live inference parser are never modified.
"""
import argparse
import base64
import collections
import csv
import hashlib
import html
import json
import math
from pathlib import Path
import re
import statistics
import sys
import time

from .annotation_project import Project, validate_instance

APP = Path(__file__).resolve().parents[1]
VERSION = 'native-offline-v1'
REF = re.compile(r'<ref>([^<>]+)</ref>', re.I)
POINT = re.compile(r'<point>(.*?)</(point|box)>', re.I | re.S)
PAIR = re.compile(r'\s*<(\d{1,4})>\s*<(\d{1,4})>\s*')


def canonical(name):
    return re.sub(r'[\s_-]+', '', name).casefold()


def parse_landmarks(raw, finish_reason, names):
    """No reference positions, images or scores are available to this parser."""
    if finish_reason == 'length':
        raise ValueError('Truncated response: replay refuses to salvage an incomplete answer')
    text = re.sub(r'(?:<\|im_end\|>|<\|endoftext\|>)+$', '', raw.strip()).strip()
    matches = list(REF.finditer(text))
    lookup = {canonical(n): n for n in names}
    if len(lookup) != len(names):
        raise ValueError('Ambiguous project landmark names')
    grouped = collections.defaultdict(list); extras = []
    if text.casefold() != 'none':
        if not matches or text[:matches[0].start()].strip():
            raise ValueError('Unsupported text outside named native blocks')
        for i, m in enumerate(matches):
            end = matches[i+1].start() if i+1 < len(matches) else len(text)
            body = text[m.end():end].strip()
            if i+1 < len(matches) and body.endswith(','):
                body = body[:-1].rstrip()
            name = lookup.get(canonical(m[1]))
            item = dict(label=m[1], body=body)
            if name is None:
                extras.append(item)
            else:
                grouped[name].append(item)
    points = []; diagnostics = []
    for name in names:
        items = grouped[name]; x = y = None
        reason = 'omitted_label'
        if text.casefold() == 'none':
            reason = 'explicit_missing'
        elif len(items) > 1:
            reason = 'duplicate_label'
        elif items:
            body = items[0]['body']; block = POINT.fullmatch(body)
            if body.casefold() == 'none':
                reason = 'explicit_missing'
            elif not block:
                reason = 'malformed_block'
            elif block[2].casefold() != 'point':
                reason = 'mismatched_closing_tag'
            elif block[1].strip().casefold() == 'none':
                reason = 'explicit_missing'
            else:
                pair = PAIR.fullmatch(block[1])
                if pair:
                    px, py = map(int, pair.groups())
                    if max(px, py) > 1000:
                        reason = 'out_of_range'
                    else:
                        x, y, reason = px, py, 'coordinate_retained'
                elif len(block[1].split(',')) > 1 and all(PAIR.fullmatch(s) for s in block[1].split(',')):
                    reason = 'multiple_candidates'
                else:
                    reason = 'invalid_coordinate_body'
        points.append(dict(name=name, x=x, y=y, visibility=1 if x is not None else 0))
        diagnostics.append(dict(keypoint=name, outcome=reason, blocks=items))
    return points, diagnostics, extras


def source_point(x, y, crop, size):
    """Exact mapping used by the original Controller.propose, including image edge convention."""
    return (min(size[0]-1, crop[0]+x*crop[2]/1000),
            min(size[1]-1, crop[1]+y*crop[3]/1000))


def score(predictions, reference, arm, threshold):
    index = {p['frame']: p for p in predictions}
    if len(index) != len(predictions) or set(index) != {r['frame'] for r in reference}:
        raise ValueError('Predictions must cover each reference frame exactly once')
    rows = []
    for r in reference:
        p = index[r['frame']]; target = r['instances'][0]
        instances = p['instances'] if p['status'] == 'ok' else []
        actual = instances[0] if len(instances) == 1 and instances[0]['class_id'] == target['class_id'] else None
        guesses = {g['name']: g for g in actual['points']} if actual else {}
        a,b,c,d = target['bbox']; scale = math.hypot(c-a,d-b)
        if scale <= 0: raise ValueError('Invalid reference scale')
        for t in target['points']:
            g = guesses.get(t['name'], {}); eligible = t['visibility'] == 2
            present = g.get('visibility', 0) > 0
            error = math.hypot(t['x']-g['x'],t['y']-g['y']) if t['visibility'] > 0 and present else None
            rows.append(dict(arm=arm,frame=r['frame'],keypoint=t['name'],reference_visibility=t['visibility'],
                reference_x=t['x'],reference_y=t['y'],predicted_x=g.get('x'),predicted_y=g.get('y'),
                predicted_visibility=g.get('visibility',0),primary_eligible=eligible,error_px=error,
                normalized_error=error/scale if error is not None else None,
                pck_success=eligible and error is not None and error <= threshold*scale,
                missing_prediction=eligible and not present,frame_status=p['status']))
    summaries = []
    for name in ['ALL',*[p['name'] for p in reference[0]['instances'][0]['points']]]:
        rr = [r for r in rows if r['primary_eligible'] and (name == 'ALL' or r['keypoint'] == name)]
        errors = [r['error_px'] for r in rr if r['error_px'] is not None]
        summaries.append(dict(arm=arm,keypoint=name,reference_visible=len(rr),predictions_scored=len(errors),
            missing_predictions=sum(r['missing_prediction'] for r in rr),within_threshold=sum(r['pck_success'] for r in rr),
            pck=sum(r['pck_success'] for r in rr)/len(rr) if rr else None,
            mean_error_px=statistics.mean(errors) if errors else None,median_error_px=statistics.median(errors) if errors else None,
            pck_threshold_fraction=threshold,normalization='human bounding-box diagonal'))
    return rows, summaries


def write_json(path, value):
    path.write_text(json.dumps(value,indent=2)+'\n',encoding='utf-8')


def write_csv(path, rows):
    if not rows: return
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def replay(source, output):
    started=time.perf_counter(); inputs={}
    def get(path):
        raw=path.read_bytes();inputs[path]=hashlib.sha256(raw).hexdigest();return raw
    def read(path):return json.loads(get(path))
    def require(ok,message):
        if not ok:raise ValueError(message)
    require(not output.exists(),'Output folder already exists; choose a new --output')
    root=source.parent.parent; meta=read(source/'configuration.json')
    reference=read(root/'reference/frozen.json'); cohort=read(root/'cohort.json')
    require(inputs[root/'reference/frozen.json']==meta['reference_sha256'],'Frozen reference differs from run')
    require(inputs[root/'cohort.json']==reference['cohort_sha256'],'Cohort manifest changed')
    get(root/'reference.annotator.json')
    require(inputs[root/'reference.annotator.json']==reference['project_sha256'],'Reference definitions changed')
    project=Project.load(root/'reference.annotator.json')
    refs={r['frame']:r for r in reference['records']};names=[r['frame'] for r in cohort]
    require(len(set(names))==len(names)==50 and set(refs)==set(names),'Expected 50 unique reference frames')
    for item in cohort:
        n=item['frame'];get(root/'images'/n)
        require(inputs[root/'images'/n]==item['sha256'],'Source image changed: '+n)
        label=project.labels/(Path(n).stem+'.txt');get(label)
        require(inputs[label]==refs[n]['label_sha256'],'Human label changed: '+n)
    session=source/'wevisone_transformers/session'
    events=[json.loads(l) for l in get(session/'events.jsonl').decode('utf-8').splitlines()]
    by_frame=collections.defaultdict(list)
    for e in events:
        if e.get('frame') in refs:by_frame[e['frame']].append(e)
    original=read(source/'wevisone_transformers/predictions.json')
    qwen=read(source/'qwen_llamacpp/predictions.json')
    original_by_frame={p['frame']:p for p in original}
    predictions=[];frame_rows=[];point_rows=[];extra_rows=[];records=[];verified_views=0
    for name in names:
        es=by_frame[name]; responses=[e for e in es if e['event']=='model_response']
        require([e['stage'] for e in responses]==['locate','landmarks-1'],'Unexpected response sequence: '+name)
        views=[e for e in es if e['event']=='observe']
        require(len(views)==2 and all(not v['overlay'] for v in views),'Unexpected views: '+name)
        size=refs[name]['size']; require(views[0]['crop']==[0,0,*size],'Detection was not full frame')
        hashes=[]
        for v in views:
            require(v['source_size']==size and v['coordinate_space']=='normalized_1000','View coordinate metadata changed')
            x,y,w,h=v['crop'];require(x>=0 and y>=0 and w>0 and h>0 and x+w<=size[0] and y+h<=size[1],'Invalid stored crop')
            png=get(session/f"view-{v['view_id']}.png")
            hashes.append(hashlib.sha256(base64.b64encode(png)).hexdigest());verified_views+=1
        require(responses[0]['image_sha256']==hashes[:1] and responses[1]['image_sha256']==hashes,'Request image hashes do not match stored views')
        detections=[e for e in es if e['event']=='animals_detected']
        require(len(detections)==1 and len(detections[0]['instances'])==1,'Expected one saved model detection')
        class_id,box=detections[0]['instances'][0];response=responses[1];error=''
        try:
            points,diagnostics,extras=parse_landmarks(response['raw'],response['finish_reason'],project.keypoints)
        except ValueError as exc:
            error=str(exc);points=[dict(name=n,x=None,y=None,visibility=0) for n in project.keypoints]
            diagnostics=[dict(keypoint=n,outcome='response_rejected',blocks=[]) for n in project.keypoints];extras=[]
        normalized=[dict(p) for p in points]
        for p in points:
            if p['visibility']:
                p['x'],p['y']=source_point(p['x'],p['y'],views[1]['crop'],size)
        item=validate_instance(dict(id='offline-1',class_id=class_id,bbox=box,points=points),project,size)
        retained=sum(p['visibility']>0 for p in points)
        outcome='response_rejected' if error else 'complete_coordinates' if retained==len(project.keypoints) else 'partial_coordinates' if retained else 'no_coordinates'
        predictions.append(dict(frame=name,status='failed' if error else 'ok',instances=[] if error else [item],
            replay_outcome=outcome,coordinates_retained=retained,error=error))
        # Existing successful predictions must not shift under this post-hoc parser.
        previous=original_by_frame[name]
        if previous['status']=='ok':
            require(not error,'Previously accepted frame now rejected')
            for old,new in zip(previous['instances'][0]['points'],points):
                require(old['name']==new['name'] and old['visibility']==new['visibility'],'Previously accepted point changed')
                for k in ['x','y']:
                    require(old[k]==new[k] if old[k] is None or new[k] is None else math.isclose(old[k],new[k],abs_tol=1e-8),'Previously accepted coordinate moved')
        frame_rows.append(dict(frame=name,original_status=previous['status'],replay_outcome=outcome,
            coordinates_retained=retained,missing=len(project.keypoints)-retained,unrequested_blocks=len(extras),error=error))
        for diag,p in zip(diagnostics,points):
            point_rows.append(dict(frame=name,keypoint=p['name'],outcome=diag['outcome'],x=p['x'],y=p['y'],
                visibility=p['visibility'],raw_blocks=json.dumps(diag['blocks'])))
        for extra in extras:extra_rows.append(dict(frame=name,**extra))
        records.append(dict(frame=name,raw_response=response['raw'],raw_response_sha256=hashlib.sha256(response['raw'].encode()).hexdigest(),
            finish_reason=response['finish_reason'],local_view=views[1],normalized_points=normalized,
            per_landmark=diagnostics,unrequested_blocks=extras))
    all_summary=[];evaluations={}
    for arm,preds in [('wevisone_original',original),('wevisone_offline',predictions),('qwen_original',qwen)]:
        rows,summary=score(preds,reference['records'],arm,meta['comparison']['pck_fraction'])
        all_summary+=summary;evaluations[arm]=rows
        if arm!='wevisone_offline':
            arm_folder='wevisone_transformers' if arm=='wevisone_original' else 'qwen_llamacpp'
            old=list(csv.DictReader(get(source/arm_folder/'accuracy.csv').decode().splitlines()))
            require(len(old)==len(summary),'Original summary size mismatch')
            for a,b in zip(old,summary):
                for field in ['reference_visible','predictions_scored','missing_predictions','pck','mean_error_px','median_error_px']:
                    require(a[field]=='' if b[field] is None else math.isclose(float(a[field]),b[field],abs_tol=1e-8),'Original metric recomputation mismatch: '+field)
    # Write only after provenance, coordinate preservation and scoring checks pass.
    output.mkdir(parents=True)
    write_json(output/'predictions.json',predictions);write_json(output/'replay_records.json',records)
    write_json(output/'source_configuration.json',meta)
    write_csv(output/'frames.csv',frame_rows);write_csv(output/'point_diagnostics.csv',point_rows)
    write_csv(output/'unrequested_blocks.csv',extra_rows);write_csv(output/'comparison.csv',all_summary)
    for arm,rows in evaluations.items():write_csv(output/(arm+'_keypoints.csv'),rows)
    (output/'qwen_predictions_unchanged.json').write_bytes(get(source/'qwen_llamacpp/predictions.json'))
    for arm in ['wevisone_transformers','qwen_llamacpp']:
        for f in ['batch.json','frames.csv','requests.csv']:
            (output/(arm+'_original_'+f)).write_bytes(get(source/arm/f))
    for path,sha in inputs.items():require(hashlib.sha256(path.read_bytes()).hexdigest()==sha,'Source changed during replay: '+str(path))
    summary=[r for r in all_summary if r['keypoint']=='ALL']
    counts=dict(collections.Counter(r['outcome'] for r in point_rows))
    totals=dict(collections.Counter(r['replay_outcome'] for r in frame_rows))
    manifest=dict(parser_version=VERSION,source_run=str(source.relative_to(APP)),inference_performed=False,
        live_parser_changed=False,source_files_unchanged=True,input_files_sha256={str(p.relative_to(APP)):h for p,h in inputs.items()},
        replay_seconds=time.perf_counter()-started,python=sys.executable,source_views_hash_verified=verified_views,
        landmark_outcomes=counts,frame_outcomes=totals,summary=summary,script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        policy='Post-hoc per-landmark salvage. Malformed/ambiguous requested blocks become missing. No candidate selection, closure repair, left/right assignment or coordinate-space switching. Original accepted points unchanged. visibility=1 means supplied coordinate, visibility unassessed.')
    write_json(output/'manifest.json',manifest)
    lines=['# Offline WeVisOne replay','',f'Source: `{source.name}`. Parser: `{VERSION}`. No model was loaded or called.','',
        '| Result | Visible points returned | Missing | Within tolerance | PCK@0.10 | Median error (px) |',
        '|---|---:|---:|---:|---:|---:|']
    for r in summary:
        lines.append(f"| {r['arm']} | {r['predictions_scored']} | {r['missing_predictions']} | {r['within_threshold']}/{r['reference_visible']} | {r['pck']:.1%} | {r['median_error_px']:.2f} |")
    lines += ['',f'Frame outcomes: {totals}. These describe retained coordinates, not successful anatomical estimation.',
        '', '## Interpretation', '',
        'This is post-hoc reprocessing of the same generated replies, not a new model run. PCK includes every human-visible reference point; unavailable predictions remain failures. Pixel-error summaries include returned predictions only, so their denominator changes after salvage.',
        '', 'Valid, singly named points survive errors elsewhere in a frame. Explicit None remains missing. Mismatched closing tags, repeated requested names, and multiple requested candidates remain missing. HEAD/EAR FLAPS and other unrequested labels are preserved in the audit but never mapped onto requested landmarks.',
        '', 'Coordinates use the originally requested LOCAL crop and the original controller mapping. No coordinate-space reinterpretation, reference-guided candidate selection, or position adjustment was performed. The 17 originally accepted frames retain their coordinates and visibility values.',
        '', 'The native output does not provide visibility classification: visibility 1 is a coordinate-storage convention, not an occlusion diagnosis. Reference visibility 2 defines the primary denominator. Frame/landmark observations are correlated; no population inference is claimed.',
        '', 'Original batch/request timings are copied with original_ names. Replay processing time in manifest.json is CPU parsing/scoring time, not inference latency. Original source files were hash-verified unchanged; the live parser is unchanged.',
        '', '## Files', '',
        '- comparison.csv: original WeVisOne, offline WeVisOne, original Qwen; pooled and per-landmark scores.',
        '- point_diagnostics.csv: retained/missing reason for all 300 requested points.',
        '- replay_records.json: exact raw answers, normalized points, view transforms and unrequested blocks.',
        '- frames.csv: complete/partial/no-coordinate outcomes.',
        '- manifest.json: source hashes, parser version, validation and provenance.']
    md='\n'.join(lines)+'\n';(output/'report.md').write_text(md,encoding='utf-8')
    table='<table><tr><th>Result</th><th>Returned</th><th>Missing</th><th>PCK@0.10</th><th>Median px</th></tr>'+''.join(
        f"<tr><td>{r['arm']}</td><td>{r['predictions_scored']}/{r['reference_visible']}</td><td>{r['missing_predictions']}</td><td>{r['pck']:.1%}</td><td>{r['median_error_px']:.2f}</td></tr>" for r in summary)+'</table>'
    (output/'report.html').write_text('<!doctype html><meta charset="utf-8"><title>Offline WeVisOne replay</title><style>body{max-width:1050px;margin:50px auto;padding:0 24px;font:17px/1.7 system-ui;color:#173249;background:#f5f8fa}table{border-collapse:collapse;width:100%;background:white}th,td{text-align:left;padding:14px;border-bottom:1px solid #dce5e9}pre{white-space:pre-wrap;font:15px/1.6 system-ui}a{color:#087f8c}</style><h1>Offline WeVisOne replay</h1><p>Same saved replies. Conservative per-landmark salvage. Original run preserved.</p>'+table+'<p><a href="comparison.csv">Summary CSV</a> · <a href="point_diagnostics.csv">Point diagnostics</a> · <a href="manifest.json">Provenance</a></p><pre>'+html.escape(md)+'</pre>',encoding='utf-8')
    return manifest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',default='comparison/runs/paired-20261029-100643-c2df81')
    p.add_argument('--output')
    args=p.parse_args();source=(APP/args.source).resolve()
    output=(APP/args.output).resolve() if args.output else APP/'analysis'/source.name/VERSION
    result=replay(source,output)
    print(json.dumps(dict(output=str(output),summary=result['summary'],frame_outcomes=result['frame_outcomes']),indent=2))


if __name__=='__main__':main()
