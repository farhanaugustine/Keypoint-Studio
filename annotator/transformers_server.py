"""Operator-run loopback server. Import/check paths never import ML runtimes."""
from __future__ import annotations
import argparse
import base64
import importlib.metadata
from io import BytesIO
import json
import os
import sys
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import threading
import time


def checkpoint_check(folder):
    """Inventory the local weights. No config.json parsing and no architecture assertion:
    the Transformers loader itself is the authority on what a checkpoint contains."""
    folder = Path(folder).expanduser().resolve()
    weights = sorted(folder.glob("*.safetensors"))
    if not weights:
        raise ValueError("No .safetensors weights found in " + str(folder))
    return {
        "checkpoint": str(folder),
        "weights": [
            {"name": p.name, "bytes": p.stat().st_size, "mtime_ns": p.stat().st_mtime_ns}
            for p in weights
        ],
        "weight_identity_note": "Size and mtime inventory, not a full weight hash",
        "packages": {name: _version(name) for name in ("torch", "transformers", "Pillow", "safetensors")},
    }


def _version(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not installed"


def decode_request(payload, alias):
    from PIL import Image
    if payload.get('model')!=alias: raise ValueError('Unknown model alias')
    if payload.get('stream'): raise ValueError('Streaming is unsupported')
    if payload.get('response_format'): raise ValueError('Transformers bridge has no JSON grammar enforcement; set structured_output=false for this connection')
    if payload.get('temperature',0)!=0: raise ValueError('This comparison uses deterministic greedy decoding (temperature=0)')
    messages=[]; images=[]
    for message in payload.get('messages',[]):
        if message.get('role') not in ('user','system','assistant'): raise ValueError('Unsupported role')
        content=message.get('content')
        if isinstance(content,str): messages.append({'role':message['role'],'content':content});continue
        if not isinstance(content,list): raise ValueError('Invalid message content')
        parts=[]
        for part in content:
            if part.get('type')=='text': parts.append({'type':'text','text':str(part['text'])})
            elif part.get('type')=='image_url':
                uri=part['image_url']['url']
                if not uri.startswith('data:image/png;base64,'): raise ValueError('Only inline PNG images are accepted; no URL fetching')
                raw=base64.b64decode(uri.split(',',1)[1],validate=True)
                with Image.open(BytesIO(raw)) as img:
                    if img.width*img.height>16000000: raise ValueError('Image exceeds 16 million pixels')
                    picture=img.convert('RGB')
                images.append(picture);parts.append({'type':'image','image':picture})
            else: raise ValueError('Unsupported content type')
        messages.append({'role':message['role'],'content':parts})
    if not messages or not 1<=len(images)<=4: raise ValueError('Expected messages with 1..4 images')
    limit=payload.get('max_tokens',768)
    if type(limit) is not int or not 1<=limit<=16384: raise ValueError('max_tokens must be 1..16384')
    return messages,images,limit


class Engine:
    def __init__(self,args):
        # Heavy imports occur only after the user's explicit --serve command.
        os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'
        import torch
        from transformers import AutoProcessor,AutoModelForImageTextToText
        self.torch=torch;self.args=args;self.info=checkpoint_check(args.checkpoint)
        if args.device.startswith('cuda') and not torch.cuda.is_available():
            raise RuntimeError('The configured GPU is unavailable. Verify CUDA or ROCm in Models & downloads, or explicitly choose cpu.')
        if args.device == 'mps' and not (hasattr(torch.backends, 'mps') and torch.backends.mps.is_available()):
            raise RuntimeError('Apple MPS is unavailable on this machine. Choose cpu or a supported device.')
        default_dtype = 'float16' if sys.platform == 'win32' and torch.version.hip else 'bfloat16'
        dtype = torch.float32 if args.device == 'cpu' else getattr(torch, args.dtype or default_dtype)
        native = getattr(args, 'adapter', 'wevisone_native') == 'wevisone_native'
        self.processor=AutoProcessor.from_pretrained(args.checkpoint,local_files_only=True,trust_remote_code=False,
            **({'min_pixels':16384,'max_pixels':args.max_pixels} if native else {}))
        if native:
            vocab=self.processor.tokenizer.get_vocab()
            if '<OBJ>' not in vocab or any(f'<{n}>' not in vocab for n in range(1001)):
                raise ValueError('Checkpoint lacks the WeVisOne coordinate vocabulary')
        self.model=AutoModelForImageTextToText.from_pretrained(args.checkpoint,local_files_only=True,
            trust_remote_code=False,low_cpu_mem_usage=True,dtype=dtype,attn_implementation='sdpa').to(args.device).eval()
        self.info.update(engine='transformers',dtype=str(dtype),device=args.device,max_pixels=args.max_pixels if native else None,
                         schema_enforcement=False,pixel_decoder_loaded=False)

    def infer(self,payload):
        messages,images,limit=decode_request(payload,self.args.alias)
        started=time.perf_counter()
        effort = payload.get("reasoning_effort", "none")
        if effort not in ("none", "low"):
            raise ValueError("Supported Qwen thinking levels are Off and Low.")
        low = effort == "low"
        native = self.args.adapter == "wevisone_native"
        if low and native:
            raise ValueError("Qwen thinking levels do not apply to the WeVisOne native adapter.")
        template_args = dict(tokenize=False, add_generation_prompt=True)
        if self.args.adapter != "openai":
            template_args["enable_thinking"] = False
        text = self.processor.apply_chat_template(messages, **template_args)
        tokenizer = self.processor.tokenizer
        generation = {}
        if low:
            thinking_prompt = self.processor.apply_chat_template(messages, **(template_args | {"enable_thinking": True, "reasoning_effort": "low"}))
            end_think = tokenizer.get_vocab().get("</think>")
            if thinking_prompt == text or end_think is None:
                raise ValueError("This checkpoint has no switchable Qwen thinking template. Select Off.")
            text = thinking_prompt
            budget = min(128, limit // 4)
        inputs=self.processor(text=[text],images=images,padding=True,return_tensors='pt').to(self.args.device)
        n=inputs['input_ids'].shape[-1]
        if n+limit>self.args.context: raise ValueError('Input plus output allowance exceeds configured context')
        if low:
            def end_reasoning(token_ids, scores):
                if token_ids.shape[1] == n + budget and end_think not in token_ids[0, n:]:
                    scores[:] = float("-inf")
                    scores[:, end_think] = 0
                return scores
            generation["logits_processor"] = [end_reasoning]
        generation_started = time.perf_counter()
        rep_penalty = 1.05 if native else 1.0
        with self.torch.inference_mode():
            output=self.model.generate(**inputs,max_new_tokens=limit,do_sample=False,repetition_penalty=rep_penalty,**generation)
        ids=output[0,n:].tolist();count=len(ids)
        generation_ms = (time.perf_counter() - generation_started) * 1000
        eos=self.model.generation_config.eos_token_id
        eos=set(eos if isinstance(eos,list) else [eos])
        stopped=bool(ids and ids[-1] in eos)
        while ids and ids[-1] in eos:ids.pop()
        # Coordinate tags must survive decoding. Do not guess/repair a failed JSON response.
        message = {'role': 'assistant'}
        if low and end_think in ids:
            split = ids.index(end_think)
            message['reasoning_content'] = tokenizer.decode(ids[:split], skip_special_tokens=True)
            ids = ids[split + 1:]
        message['content'] = tokenizer.decode(ids, skip_special_tokens=not native)
        return {'model':self.args.alias,'choices':[{'message':message,
                'finish_reason':'stop' if stopped or count<limit else 'length'}],
                'usage':{'prompt_tokens':n,'completion_tokens':count,'total_tokens':n+count},
                'timings':{'predicted_n':count,'predicted_ms':generation_ms,
                           'generation_timing_method':'transformers.generate including prefill'},
                'backend':dict(self.info,inference_seconds=time.perf_counter()-started)}


def serve(args):
    engine=Engine(args);lock=threading.Lock()
    class Handler(BaseHTTPRequestHandler):
        def reply(self,status,value):
            raw=json.dumps(value).encode();self.send_response(status)
            self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(raw)));self.end_headers()
            try:self.wfile.write(raw)
            except (BrokenPipeError,ConnectionResetError):pass
        def do_GET(self):
            if self.path=='/v1/models':self.reply(200,{'data':[{'id':args.alias}]})
            elif self.path=='/health':self.reply(200,{'status':'ok','backend':engine.info})
            else:self.reply(404,{'error':'Not found'})
        def do_POST(self):
            if self.path!='/v1/chat/completions':return self.reply(404,{'error':'Not found'})
            if not lock.acquire(blocking=False):return self.reply(429,{'error':'Model is busy'})
            try:
                size=int(self.headers.get('Content-Length','0'))
                if not 0<size<=32000000:raise ValueError('Invalid request size')
                self.connection.settimeout(30)
                result=engine.infer(json.loads(self.rfile.read(size)))
                self.reply(200,result)
            except ValueError as exc:self.reply(400,{'error':str(exc)})
            except Exception as exc:self.reply(500,{'error':str(exc)})
            finally:lock.release()
    print('Model ready on 127.0.0.1:'+str(args.port),flush=True)
    ThreadingHTTPServer(('127.0.0.1',args.port),Handler).serve_forever()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',required=True);p.add_argument('--serve',action='store_true')
    p.add_argument('--adapter',choices=['openai','json','wevisone_native'],default='wevisone_native')
    p.add_argument('--alias',default='wevisone-vl-4b');p.add_argument('--port',type=int,default=8092)
    p.add_argument('--device',default='cuda:0');p.add_argument('--dtype',choices=['bfloat16','float16'])
    p.add_argument('--max-pixels',type=int,default=786432);p.add_argument('--context',type=int,default=16384)
    args=p.parse_args()
    if args.serve:serve(args)
    else:print(json.dumps(checkpoint_check(args.checkpoint),indent=2))
if __name__=='__main__':main()
