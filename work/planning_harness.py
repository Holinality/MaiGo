"""Bounded constraints inside phrase selection; no note repair or policy changes.

Feasibility masks fork accepted native snapshots and advance new configurations.
All candidate notes are checked; a checkpoint behind the boundary is retained
so future slide/Touch ownership can be recomputed without replaying history.
The publication gate remains independent and always rechecks the final bytes.
"""
from collections import Counter, OrderedDict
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


class CheckBudgetExhausted(PlanningExhausted):
    """Unchecked candidates have no verdict and cannot justify a reflection."""


def pack_prefix_requests(requests, indices):
    """Share the first chart's verbatim text within one pipe transaction."""
    items=[]
    base=requests[indices[0]][0]
    for index in indices:
        text,_,through=requests[index]
        common=0
        if items:
            lo,hi=0,min(len(base),len(text))//64
            while lo<hi:
                mid=(lo+hi+1)//2
                if text.startswith(base[:mid*64]):
                    lo=mid
                else:
                    hi=mid-1
            common=lo*64
        items.append(dict(text=text[common:],prefix=common,frontier=through+2.))
    return items


class CheckerSession:
    def __init__(self,config,difficulty,limit=4096,timeout=180,device='cpu',*,prefix_workers=1):
        cfg=json.loads(Path(config).read_text(encoding='utf8'))
        self.difficulty=difficulty;self.limit=limit;self.timeout=timeout
        self.cache=OrderedDict();self.calls=0;self.request_id=0;self.hits=0;self.seconds=0.;self.rejections=0
        self.device=str(device);self.mask_kernel=None;self.mask_cache=OrderedDict();self.mask_batches=0;self.device_evaluations=0
        self.reader=ThreadPoolExecutor(max_workers=1)
        command=[cfg['python'],'-u','-X','utf8',str(Path(__file__).with_name('planning_harness_worker.py')),
                 '--engine',cfg['engine'],'--prefix-workers',str(prefix_workers)]
        if os.environ.get('MCT_DYNAMIC_GPU') in ('1','full'):
            if self.device.split(':')[0] != 'cuda':
                raise ValueError('MCT_DYNAMIC_GPU requires CUDA')
            command.extend(['--dynamic-device',self.device.partition(':')[2] or '0'])
        self.process=subprocess.Popen(command,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,
            text=True,encoding='utf8',creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))

    def check(self,text,mode='static',through_seconds=None):
        if mode=='prefix':return self.mask_batch([(text,mode,through_seconds)])[0]
        if mode not in ('static','prefix','full'):raise ValueError('Unknown checker scope')
        if mode=='prefix' and (through_seconds is None or not math.isfinite(through_seconds)):raise ValueError('Prefix scope needs a finite settled frontier')
        digest=hashlib.sha256(text.encode('utf8')).hexdigest();key=(mode,through_seconds,digest)
        if key in self.cache:
            self.hits+=1;self.cache.move_to_end(key);return self.cache[key]
        if self.calls>=self.limit:raise CheckBudgetExhausted(f'Harness reached its {self.limit} candidate-check budget; no chart published')
        self.calls+=1;self.request_id+=1;started=time.perf_counter()
        request=dict(id=self.request_id,text=text,mode=mode,difficulty=self.difficulty,through_seconds=through_seconds)
        def exchange():
            self.process.stdin.write(json.dumps(request,ensure_ascii=True)+'\n');self.process.stdin.flush()
            return self.process.stdout.readline()
        try:
            line=self.reader.submit(exchange).result(timeout=self.timeout)
            if not line:raise RuntimeError('Planning checker exited without a response')
            result=json.loads(line)
            if result.get('error'):raise RuntimeError(result['error'])
            if (result.get('id'),result.get('mode'),result.get('difficulty'),result.get('sha256'))!=(self.request_id,mode,self.difficulty,digest):
                raise RuntimeError('Planning checker response identity/scope/content mismatch')
            if type(result.get('passed')) is not bool:raise RuntimeError('Malformed planning checker verdict')
            if result['passed'] and (result.get('notes',0)<=0 or result.get('parse_errors') or result.get('static_count')!=0 or result.get('dynamic_count')!=0):
                raise RuntimeError('Planning checker pass contradicts its findings')
        except (OSError,ValueError,TimeoutError) as exc:
            self.close();raise RuntimeError(f'Planning checker unavailable: {exc}') from exc
        finally:self.seconds+=time.perf_counter()-started
        if result.get('reused_constraints'):
            if result['passed'] or not result['static_count']:raise RuntimeError('Invalid cached constraint rejection')
            self.calls-=1;self.hits+=1
        self.rejections+=not result['passed'];self.cache[key]=result
        while len(self.cache)>2048:self.cache.popitem(last=False)
        return result

    def _batch_request(self,payload):
        self.request_id+=1;payload=dict(payload,id=self.request_id)
        def exchange():
            self.process.stdin.write(json.dumps(payload,ensure_ascii=True)+'\n');self.process.stdin.flush()
            return self.process.stdout.readline()
        try:
            line=self.reader.submit(exchange).result(timeout=self.timeout)
            if not line:raise RuntimeError('Planning checker exited during mask transaction')
            response=json.loads(line)
            if response.get('error'):raise RuntimeError(response['error'])
            if (response.get('id'),response.get('op'),response.get('difficulty'))!=(self.request_id,payload['op'],self.difficulty):raise RuntimeError('Mask response identity/scope mismatch')
            return response
        except (OSError,ValueError,TimeoutError) as exc:
            self.close();raise RuntimeError(f'Planning checker unavailable: {exc}') from exc

    def mask_batch(self,requests):
        """Compile a device feasibility mask before selecting any configuration."""
        from mct_harness.static_masks import StaticMaskKernel
        if not requests:return []
        keys=[];pending=[];answers=[None]*len(requests)
        for i,(text,mode,through) in enumerate(requests):
            if mode!='prefix' or through is None or not math.isfinite(through):raise ValueError('Invalid mask scope/frontier')
            digest=hashlib.sha256(text.encode('utf8')).hexdigest();key=(mode,through,digest);keys.append(key)
            if key in self.cache:
                self.hits+=1;self.cache.move_to_end(key);answers[i]=dict(self.cache[key],reused_result=True)
            else:pending.append(i)
        if not pending:return answers
        if self.calls+len(pending)>self.limit:raise CheckBudgetExhausted(f'Harness reached its {self.limit} new-rule-evaluation budget; no chart published')
        self.calls+=len(pending);started=time.perf_counter()
        try:
            prepared=self._batch_request(dict(op='prepare_masks',difficulty=self.difficulty,
                items=pack_prefix_requests(requests,pending)))
            packets=prepared['items']
            if len(packets)!=len(pending):raise RuntimeError('Prepared mask count mismatch')
            unknown=OrderedDict();known=set()
            for i,packet in zip(pending,packets):
                if packet['sha256']!=keys[i][2]:raise RuntimeError('Prepared mask source mismatch')
                key=packet['context_digest']
                if key in self.mask_cache:
                    known.add(key)
                if packet.get('cached'):
                    if key not in known and key not in unknown:
                        raise RuntimeError('Unknown static-mask cache reference')
                    continue
                facts=packet['facts']
                actual=hashlib.sha256(json.dumps(facts,sort_keys=True,separators=(',',':')).encode('utf8')).hexdigest()
                if actual!=key:raise RuntimeError('Compiled mask digest mismatch')
                if facts is not None and key not in self.mask_cache:unknown.setdefault(key,facts)
            if unknown:
                if self.mask_kernel is None:self.mask_kernel=StaticMaskKernel(self.device)
                results=self.mask_kernel.evaluate(list(unknown.values()))
                for key,result in zip(unknown,results):self.mask_cache[key]=dict(result)
                self.mask_batches+=1;self.device_evaluations+=len(unknown)
            masks=[];reused=[];seen=set()
            for packet in packets:
                key=packet['context_digest']
                if not packet.get('cached') and packet['facts'] is None:
                    masks.append(dict(context_digest=key,passed=False,static_count=0,static_types={}));reused.append(False)
                else:
                    value=self.mask_cache[key];self.mask_cache.move_to_end(key)
                    masks.append(dict(value,context_digest=key));reused.append(not value['passed'] and (key in known or key in seen));seen.add(key)
            while len(self.mask_cache)>4096:self.mask_cache.popitem(last=False)
            advanced=self._batch_request(dict(op='advance_masks',difficulty=self.difficulty,prepare_id=prepared['id'],masks=masks))
            if len(advanced['items'])!=len(pending):raise RuntimeError('Advanced mask count mismatch')
            for i,result,hit in zip(pending,advanced['items'],reused):
                if (result.get('id'),result.get('mode'),result.get('difficulty'),result.get('sha256'))!=(advanced['id'],'prefix',self.difficulty,keys[i][2]):
                    raise RuntimeError('Candidate mask identity mismatch')
                if type(result.get('passed')) is not bool:raise RuntimeError('Malformed candidate mask')
                if result['passed'] and (result['notes']<=0 or result['parse_errors'] or result['static_count'] or result['dynamic_count']):raise RuntimeError('Mask contradicts native findings')
                result['reused_constraints']=hit
                if hit:self.calls-=1;self.hits+=1
                self.rejections+=not result['passed'];self.cache[keys[i]]=result;answers[i]=result
            while len(self.cache)>2048:self.cache.popitem(last=False)
            return answers
        finally:self.seconds+=time.perf_counter()-started

    def close(self):
        process=getattr(self,'process',None)
        if process is not None:
            if process.poll() is None:
                if os.name=='nt':
                    # A Windows venv python.exe may be a launcher with a child
                    # interpreter holding stdout. Killing only the launcher
                    # leaves readline blocked forever on timeout.
                    import psutil
                    try:
                        parent = psutil.Process(process.pid)
                        for child in reversed(parent.children(recursive=True)):
                            try:
                                child.kill()
                            except psutil.NoSuchProcess:
                                continue
                        parent.kill()
                    except psutil.NoSuchProcess:
                        pass
                else:process.terminate()
                try:process.wait(timeout=10)
                except subprocess.TimeoutExpired:process.kill();process.wait(timeout=10)
            for stream in (process.stdin,process.stdout):
                if stream:stream.close()
            self.process=None
        self.reader.shutdown(wait=True,cancel_futures=True)


class CheckerPool:
    """Small CPU-only persistent pool, with a single content/scope cache and cap."""
    def __init__(self,config,difficulty,limit=4096,workers=None,device='cpu',*,prefix_workers=1):
        count=max(1,min(4,workers if workers is not None else (os.cpu_count() or 1)//2))
        self.limit=limit;self.calls=0;self.hits=0;self.seconds=0.;self.rejections=0;self.cache=OrderedDict();self.reported=0;self.state_stats={}
        if not 1<=prefix_workers<=12 or (prefix_workers>1 and count!=1):
            raise ValueError('Shared prefix workers require one checker coordinator and 1–12 workers')
        self.dynamic_gpu=os.environ.get('MCT_DYNAMIC_GPU') in ('1','full')
        self.dynamic_backend={'1':'cuda-contacts','full':'cuda-note-replay'}.get(os.environ.get('MCT_DYNAMIC_GPU'),'cpu')
        self.prefix_workers=1 if self.dynamic_gpu else prefix_workers
        self.workers=[];self.executor=ThreadPoolExecutor(max_workers=count)
        try:
            for _ in range(count):self.workers.append(CheckerSession(config,difficulty,limit,device=device,prefix_workers=self.prefix_workers))
        except Exception:self.close();raise

    def check_many(self,requests):
        keys=[(mode,through,hashlib.sha256(text.encode('utf8')).hexdigest()) for text,mode,through in requests]
        pending={}
        for key,request in zip(keys,requests):
            if key in self.cache or key in pending:self.hits+=1
            else:pending[key]=request
        if self.calls+len(pending)>self.limit:raise CheckBudgetExhausted(f'Harness reached its {self.limit} candidate-check budget; no chart published')
        started=time.perf_counter();groups=[[] for _ in self.workers]
        for i,item in enumerate(pending.items()):groups[i%len(groups)].append(item)
        def evaluate(worker,items):
            requests=[request for _,request in items]
            values=worker.mask_batch(requests) if all(r[1]=='prefix' for r in requests) else [worker.check(*r) for r in requests]
            return [(key,result) for (key,_),result in zip(items,values)]
        futures=[self.executor.submit(evaluate,worker,items) for worker,items in zip(self.workers,groups) if items]
        self.calls+=len(pending)
        for future in futures:
            for key,result in future.result():
                self.cache[key]=result;self.rejections+=not result['passed']
                if result.get('reused_constraints') or result.get('reused_result'):self.calls-=1;self.hits+=1
                if 'state_stats' in result:self.state_stats=result['state_stats']
        self.seconds+=time.perf_counter()-started
        if self.calls//128>self.reported:
            self.reported=self.calls//128
            print(json.dumps(dict(stage='planning_harness',new_rule_evaluations=self.calls,budget=self.limit,masked_candidates=self.rejections,
                state_reuses=self.state_stats.get('snapshot_hits',0),simulated_ticks=self.state_stats.get('simulated_ticks',0))),flush=True)
        results=[self.cache[key] for key in keys]
        while len(self.cache)>2048:self.cache.popitem(last=False)
        return results

    def check(self,text,mode='static',through_seconds=None):return self.check_many([(text,mode,through_seconds)])[0]

    def close(self):
        for worker in self.workers:worker.close()
        self.executor.shutdown(wait=True,cancel_futures=True)


class PlanningHarness:
    def __init__(self,checker,render,quality,frontier=None,*,review_finalist=None,finalist_limit=16):
        self.checker=checker;self.render=render;self.quality=quality
        self.frontier=frontier;self.prefix_rejected=0;self.terminal_rejected=[];self.initial_slide_budget=None;self.original_path_reused=False;self.original_rejection=None;self.verified_paths=set()
        self.review_finalist=review_finalist
        self.finalist_limit=finalist_limit
        self.finalist_checks=0
        self.finalist_rejections={}
        self.selected_review=None
        self.render_rejections=0
        self.render_errors=[]
        self.reserve_endings=0
        self.terminal_issue_examples=[]

    def _render_candidate(self,path):
        try:
            return self.render(path)
        except ValueError as exc:
            self.render_rejections+=1
            if len(self.render_errors)<8:
                self.render_errors.append(dict(segments=len(path),detail=str(exc)))
            return None

    @staticmethod
    def path_key(path):
        # Silence appended after a committed configuration introduces no new
        # actions. The renderer/tempo map are fixed for this harness instance.
        rows=list(path)
        while rows and rows[-1] is None:rows.pop()
        content=[None if r is None else r['events'] for r in rows]
        return hashlib.sha256(json.dumps(content,sort_keys=True,separators=(',',':')).encode('utf8')).hexdigest()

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
            active=[]
            requests=[]
            for state in selected:
                if not any(state[1]):continue
                text=self._render_candidate(state[1])
                if text is None:continue
                active.append(state)
                requests.append((text,'prefix' if self.frontier else 'static',
                                 self.frontier(state[1])-2. if self.frontier else None))
            try:
                reports=(self.checker.check_many(requests) if hasattr(self.checker,'check_many') else [self.checker.check(*r) for r in requests])
            except CheckBudgetExhausted:
                # Replenishment is optional. Never discard a verified prefix
                # because the next batch would exceed the shared limit.
                if accepted:
                    break
                raise
            passed={id(s):r['passed'] for s,r in zip(active,reports)}
            for state,report in zip(active,reports):
                if report['passed'] and report.get('dynamic_evaluated') is True:self.verified_paths.add(self.path_key(state[1]))
            for state in selected:
                if not any(state[1]) or passed.get(id(state),False):
                    accepted.append(state)
                else:self.prefix_rejected+=1
            if self.prefix_rejected==rejected_before:break
        if not accepted:raise PlanningExhausted('No compatible complete phrase remains in this beam; no chart published')
        return prune(accepted,width)

    def check_finalist(self,text,path,*,reuse_verified=True):
        if self.review_finalist is not None:
            # Identical notes from different donors can carry different style evidence.
            key=(text,tuple(None if row is None else row.get('id') for row in path))
            if key in self.finalist_rejections:
                return self.finalist_rejections[key]
            if self.finalist_checks>=self.finalist_limit:
                return dict(passed=False,type='FinalistBudgetExhausted')

        if not (reuse_verified and self.path_key(path) in self.verified_paths):
            report=self.checker.check(text,'full')
            if not report['passed'] or self.review_finalist is None:
                return report
        if self.review_finalist is None:
            return dict(passed=True)

        self.finalist_checks+=1
        review=self.review_finalist(text,path)
        verdict=review['human_gate']
        if verdict['passed']:
            self.selected_review=review
            return dict(passed=True)
        rejection=dict(passed=False,type='HumanLikeness',reasons=verdict['reasons'])
        self.finalist_rejections[key]=rejection
        return rejection

    def finish(self,states,targets):
        import math
        from generate_mct_v4 import slide_heads
        failures=Counter()
        if self.initial_slide_budget is None:self.initial_slide_budget=sum(slide_heads(r) for r in states[0][1])
        for state in states:
            path=state[1];text=self._render_candidate(path)
            if text is None:
                failures['无法渲染']+=1
                continue
            review=self.quality(text,path,targets)
            if sum(slide_heads(r) for r in path)<math.ceil(self.initial_slide_budget*.75):
                failures['滑轨保留不足']+=1
                self.terminal_rejected.append('RepairCompositionDrift');continue
            if not review['passed']:
                for issue in review['issues']:
                    failures[issue.get('detail') or issue['type']]+=1
                    if len(self.terminal_issue_examples)<8 and issue not in self.terminal_issue_examples:
                        self.terminal_issue_examples.append(issue)
                self.terminal_rejected.append([i['type'] for i in review['issues']]);continue
            report=self.check_finalist(text,path)
            if report['passed']:return path
            self.terminal_rejected.append(report)
            failures[report.get('type') or 'MaiMuriDX 判定失败']+=1
            if report.get('type')=='FinalistBudgetExhausted':break
        detail='，'.join(f'{reason} ×{count}' for reason,count in failures.most_common(4))
        raise PlanningExhausted('整谱候选未通过本轮检查'+('：'+detail if detail else ''))

    def receipt(self):
        return dict(policy='incremental-native-feasible-mask-v2',checks=self.checker.calls,cache_hits=self.checker.hits,
            checker_seconds=self.checker.seconds,check_budget=self.checker.limit,prefix_rejected=self.prefix_rejected,
            render_rejected=self.render_rejections,render_errors=self.render_errors,
            reserve_endings=self.reserve_endings,terminal_issue_examples=self.terminal_issue_examples,
            terminal_rejected=self.terminal_rejected,initial_slide_budget=self.initial_slide_budget,
            cpu_workers=getattr(self.checker,'prefix_workers',1)*len(getattr(self.checker,'workers',[self.checker])),
            dynamic_backend=getattr(self.checker,'dynamic_backend','cpu'),
            checkpoint_lag_seconds=2. if self.frontier else None,
            incremental_state=getattr(self.checker,'state_stats',{}),
            original_path_reused=self.original_path_reused,
            original_rejection=self.original_rejection,
            finalist_checks=self.finalist_checks,finalist_limit=self.finalist_limit if self.review_finalist is not None else 0,
            finalist_rejected=list(self.finalist_rejections.values()),
            local_backtracks=getattr(self,'backtracks',[]),
            static_mask_device=getattr(getattr(self.checker,'workers',[self.checker])[0],'device','cpu'),
            static_backend=getattr(getattr(getattr(self.checker,'workers',[None])[0],'mask_kernel',None),'backend',None),
            device_mask_evaluations=sum(getattr(w,'device_evaluations',0) for w in getattr(self.checker,'workers',[])),
            device_mask_batches=sum(getattr(w,'mask_batches',0) for w in getattr(self.checker,'workers',[self.checker])),
            publication_authority='unchanged independent quality_gate')
