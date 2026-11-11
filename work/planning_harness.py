"""Bounded constraints inside phrase selection; no note repair or policy changes.

Prefix pruning uses the checker's static pair constraints and settled dynamic
history. The last two seconds remain open: future continuations can change
slide/Touch ownership there. Complete paths receive the original dynamic audit.
The publication gate remains independent and always rechecks the final bytes.
"""
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, TimeoutError
import hashlib
import json
from pathlib import Path
import subprocess
import time
import os
import math


class PlanningExhausted(ValueError):
    pass


class CheckerSession:
    def __init__(self,config,difficulty,limit=4096,timeout=180):
        cfg=json.loads(Path(config).read_text(encoding='utf8'))
        self.difficulty=difficulty;self.limit=limit;self.timeout=timeout
        self.cache=OrderedDict();self.calls=0;self.hits=0;self.seconds=0.;self.rejections=0
        self.reader=ThreadPoolExecutor(max_workers=1)
        self.process=subprocess.Popen([cfg['python'],'-u','-X','utf8',str(Path(__file__).with_name('planning_harness_worker.py')),
            '--engine',cfg['engine']],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,
            text=True,encoding='utf8',creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))

    def check(self,text,mode='static',through_seconds=None):
        if mode not in ('static','prefix','full'):raise ValueError('Unknown checker scope')
        if mode=='prefix' and (through_seconds is None or not math.isfinite(through_seconds)):raise ValueError('Prefix scope needs a finite settled frontier')
        digest=hashlib.sha256(text.encode('utf8')).hexdigest();key=(mode,through_seconds,digest)
        if key in self.cache:
            self.hits+=1;self.cache.move_to_end(key);return self.cache[key]
        if self.calls>=self.limit:raise PlanningExhausted(f'Harness reached its {self.limit} candidate-check budget; no chart published')
        self.calls+=1;started=time.perf_counter()
        request=dict(id=self.calls,text=text,mode=mode,difficulty=self.difficulty,through_seconds=through_seconds)
        def exchange():
            self.process.stdin.write(json.dumps(request,ensure_ascii=True)+'\n');self.process.stdin.flush()
            return self.process.stdout.readline()
        try:
            line=self.reader.submit(exchange).result(timeout=self.timeout)
            if not line:raise RuntimeError('Planning checker exited without a response')
            result=json.loads(line)
            if result.get('error'):raise RuntimeError(result['error'])
            if (result.get('id'),result.get('mode'),result.get('difficulty'),result.get('sha256'))!=(self.calls,mode,self.difficulty,digest):
                raise RuntimeError('Planning checker response identity/scope/content mismatch')
            if type(result.get('passed')) is not bool:raise RuntimeError('Malformed planning checker verdict')
            if result['passed'] and (result.get('notes',0)<=0 or result.get('parse_errors') or result.get('static_count')!=0 or result.get('dynamic_count')!=0):
                raise RuntimeError('Planning checker pass contradicts its findings')
        except (OSError,ValueError,TimeoutError) as exc:
            self.close();raise RuntimeError(f'Planning checker unavailable: {exc}') from exc
        finally:self.seconds+=time.perf_counter()-started
        self.rejections+=not result['passed'];self.cache[key]=result
        while len(self.cache)>2048:self.cache.popitem(last=False)
        return result

    def close(self):
        process=getattr(self,'process',None)
        if process is not None:
            if process.poll() is None:
                if os.name=='nt':
                    # A Windows venv python.exe may be a launcher with a child
                    # interpreter holding stdout. Killing only the launcher
                    # leaves readline blocked forever on timeout.
                    subprocess.run(['taskkill','/PID',str(process.pid),'/T','/F'],
                        stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=10,
                        creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
                else:process.terminate()
                try:process.wait(timeout=10)
                except subprocess.TimeoutExpired:process.kill();process.wait(timeout=10)
            for stream in (process.stdin,process.stdout):
                if stream:stream.close()
            self.process=None
        self.reader.shutdown(wait=True,cancel_futures=True)


class CheckerPool:
    """Small CPU-only persistent pool, with a single content/scope cache and cap."""
    def __init__(self,config,difficulty,limit=4096,workers=None):
        count=max(1,min(4,workers if workers is not None else (os.cpu_count() or 1)//2))
        self.limit=limit;self.calls=0;self.hits=0;self.seconds=0.;self.rejections=0;self.cache=OrderedDict();self.reported=0
        self.workers=[];self.executor=ThreadPoolExecutor(max_workers=count)
        try:
            for _ in range(count):self.workers.append(CheckerSession(config,difficulty,limit))
        except Exception:self.close();raise

    def check_many(self,requests):
        keys=[(mode,through,hashlib.sha256(text.encode('utf8')).hexdigest()) for text,mode,through in requests]
        pending={}
        for key,request in zip(keys,requests):
            if key in self.cache or key in pending:self.hits+=1
            else:pending[key]=request
        if self.calls+len(pending)>self.limit:raise PlanningExhausted(f'Harness reached its {self.limit} candidate-check budget; no chart published')
        started=time.perf_counter();groups=[[] for _ in self.workers]
        for i,item in enumerate(pending.items()):groups[i%len(groups)].append(item)
        def evaluate(worker,items):return [(key,worker.check(*request)) for key,request in items]
        futures=[self.executor.submit(evaluate,worker,items) for worker,items in zip(self.workers,groups) if items]
        self.calls+=len(pending)
        for future in futures:
            for key,result in future.result():self.cache[key]=result;self.rejections+=not result['passed']
        self.seconds+=time.perf_counter()-started
        if self.calls//128>self.reported:
            self.reported=self.calls//128
            print(json.dumps(dict(stage='planning_harness',checks=self.calls,budget=self.limit,rejected=self.rejections)),flush=True)
        results=[self.cache[key] for key in keys]
        while len(self.cache)>2048:self.cache.popitem(last=False)
        return results

    def check(self,text,mode='static',through_seconds=None):return self.check_many([(text,mode,through_seconds)])[0]

    def close(self):
        for worker in self.workers:worker.close()
        self.executor.shutdown(wait=True,cancel_futures=True)


class PlanningHarness:
    def __init__(self,checker,render,quality,frontier=None):
        self.checker=checker;self.render=render;self.quality=quality
        self.frontier=frontier;self.prefix_rejected=0;self.terminal_rejected=[];self.initial_slide_budget=None;self.original_path_reused=False;self.original_rejection=None

    def prune(self,states,prune,width=16):
        # Use the original diversity-aware selection order and scoring; only
        # remove states with a witnessed settled conflict, then replenish.
        remaining=list(states);accepted=[]
        while remaining and len(accepted)<width:
            selected=prune(remaining,width)
            chosen={id(s) for s in selected}
            if not chosen:break
            remaining=[s for s in remaining if id(s) not in chosen]
            rejected_before=self.prefix_rejected
            active=[state for state in selected if any(state[1])]
            requests=[(self.render(state[1]),'prefix' if self.frontier else 'static',
                self.frontier(state[1])-2. if self.frontier else None) for state in active]
            reports=(self.checker.check_many(requests) if hasattr(self.checker,'check_many') else [self.checker.check(*r) for r in requests])
            passed={id(s):r['passed'] for s,r in zip(active,reports)}
            for state in selected:
                if not any(state[1]) or passed[id(state)]:
                    accepted.append(state)
                else:self.prefix_rejected+=1
            if self.prefix_rejected==rejected_before:break
        if not accepted:raise PlanningExhausted('No compatible complete phrase remains in this beam; no chart published')
        return prune(accepted,width)

    def finish(self,states,targets):
        import math
        from generate_mct_v4 import slide_heads
        if self.initial_slide_budget is None:self.initial_slide_budget=sum(slide_heads(r) for r in states[0][1])
        for state in states:
            path=state[1];text=self.render(path);review=self.quality(text,path,targets)
            if sum(slide_heads(r) for r in path)<math.ceil(self.initial_slide_budget*.75):
                self.terminal_rejected.append('RepairCompositionDrift');continue
            if not review['passed']:
                self.terminal_rejected.append([i['type'] for i in review['issues']]);continue
            report=self.checker.check(text,'full')
            if report['passed']:return path
            self.terminal_rejected.append(report)
        raise PlanningExhausted('No terminal path passed the unchanged quality and full dynamic rules; no chart published')

    def receipt(self):
        return dict(policy='resident-settled-prefix-full-terminal-v1',checks=self.checker.calls,cache_hits=self.checker.hits,
            checker_seconds=self.checker.seconds,check_budget=self.checker.limit,prefix_rejected=self.prefix_rejected,
            terminal_rejected=self.terminal_rejected,initial_slide_budget=self.initial_slide_budget,
            cpu_workers=len(getattr(self.checker,'workers',[self.checker])),settlement_lag_seconds=2. if self.frontier else None,
            original_path_reused=self.original_path_reused,
            original_rejection=self.original_rejection,
            publication_authority='unchanged independent quality_gate')
