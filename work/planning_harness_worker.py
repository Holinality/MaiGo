"""Private JSONL worker using the configured checker interpreter, without torch."""
import argparse
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack, redirect_stdout
import hashlib
import io
import json
import multiprocessing
import pickle
from pathlib import Path
import sys
import tempfile
from audit_maimuridx import audit


def envelope(report,request_id,mode,difficulty,digest):
    result=dict(id=request_id,mode=mode,difficulty=difficulty,notes=report['notes'],sha256=digest,
        passed=report['passed'],static_count=report['static_count'],dynamic_count=report['dynamic_count'],
        static_types=report['static_types'],dynamic_types=report['dynamic_types'],parse_errors=report['parse_errors'])
    if 'state_stats' in report:result['state_stats']=report['state_stats']
    result['reused_constraints']=bool(report.get('reused_constraints',False))
    if 'dynamic_evaluated' in report:result['dynamic_evaluated']=report['dynamic_evaluated']
    return result


def init_simulator(engine):
    from mct_harness.native_state import NativeStateKernel
    global simulator
    with redirect_stdout(io.StringIO()):
        # The difficulty is selected by the coordinator's parser.
        simulator=NativeStateKernel(engine,0)
        from mct_harness.snapshot_wire import SnapshotWire
        simulator.wire=SnapshotWire()


def simulate_batch(payload):
    # Only trusted objects sent by the checker coordinator cross this channel.
    with redirect_stdout(io.StringIO()):
        tasks=pickle.loads(payload)
        return simulator.wire.dumps([(index,simulator.simulate(*task)) for index,task in tasks])


def parallel_simulations(pool,kernel,records,masks,workers):
    indices=[i for i,((prepared,_,_),mask) in enumerate(zip(records,masks,strict=True))
             if 'error' not in prepared and mask['passed']]
    if len(indices)<2:
        return {}
    ready=[(i,kernel.simulation_input(records[i][0])) for i in indices]
    # Pickle memoization shares an identical parent manager within each shard.
    groups=[ready[i::workers] for i in range(min(workers,len(ready)))]
    if not hasattr(kernel,'wire'):
        from mct_harness.snapshot_wire import SnapshotWire
        kernel.wire=SnapshotWire()
    payloads=[kernel.wire.dumps(group) for group in groups]
    return dict(item for result in pool.map(simulate_batch,payloads) for item in pickle.loads(result))


def main():
    p=argparse.ArgumentParser();p.add_argument('--engine',type=Path,required=True)
    p.add_argument('--prefix-workers',type=int,choices=range(1,13),default=1)
    p.add_argument('--dynamic-device',type=int)
    a=p.parse_args()
    kernels={};pending=None;sent=OrderedDict();gpu=None
    with ExitStack() as stack:
        folder=stack.enter_context(tempfile.TemporaryDirectory(prefix='mct-planning-'))
        pool=None
        if a.prefix_workers>1 and a.dynamic_device is None:
            pool=stack.enter_context(ProcessPoolExecutor(
                max_workers=a.prefix_workers,mp_context=multiprocessing.get_context('spawn'),
                initializer=init_simulator,initargs=(a.engine,)))
        candidate=Path(folder)/'candidate.txt'
        for line in sys.stdin:
            request=json.loads(line)
            try:
                if request.get('op')=='prepare_masks':
                    from mct_harness.native_state import NativeStateKernel
                    from mct_harness.static_masks import compile_static
                    difficulty=request['difficulty']
                    if pending is not None:raise RuntimeError('Unfinished mask transaction')
                    if difficulty not in kernels:kernels[difficulty]=NativeStateKernel(a.engine,difficulty)
                    kernel=kernels[difficulty];records=[];packets=[]
                    base=request['items'][0]['text']
                    batch_keys=set()
                    for item in request['items']:
                        size=item.get('prefix',0)
                        if not 0<=size<=len(base):
                            raise ValueError('Invalid text prefix length')
                        text=base[:size]+item['text'] if size else item['text']
                        digest=hashlib.sha256(text.encode('utf8')).hexdigest()
                        with redirect_stdout(io.StringIO()):prepared=kernel.prepare(text,item['frontier'])
                        facts=None if 'error' in prepared else compile_static(prepared['context'],kernel.core)
                        context_digest=hashlib.sha256(json.dumps(facts,sort_keys=True,separators=(',',':')).encode('utf8')).hexdigest()
                        records.append((prepared,digest,context_digest))
                        packet=dict(sha256=digest,context_digest=context_digest)
                        if facts is not None and (context_digest in sent or context_digest in batch_keys):
                            packet['cached']=True
                        else:
                            packet['facts']=facts
                        if facts is not None:
                            batch_keys.add(context_digest)
                        packets.append(packet)
                    pending=(request['id'],difficulty,records)
                    print(json.dumps(dict(id=request['id'],op='prepare_masks',difficulty=difficulty,items=packets),ensure_ascii=True),flush=True)
                    continue
                if request.get('op')=='advance_masks':
                    if pending is None or request['prepare_id']!=pending[0] or request['difficulty']!=pending[1]:raise RuntimeError('Mask transaction mismatch')
                    _,difficulty,records=pending
                    if len(request['masks'])!=len(records):raise RuntimeError('Mask batch size mismatch')
                    results=[]
                    for (prepared,digest,context_digest),mask in zip(records,request['masks']):
                        if mask['context_digest']!=context_digest:raise RuntimeError('Mask belongs to another context')
                        if not set(mask['static_types']).issubset({'Overlap','TapOnSlide','SlideHeadTap'}):raise RuntimeError('Unknown MCT static rule')
                        if 'error' not in prepared and (type(mask['passed']) is not bool or mask['static_count']!=sum(mask['static_types'].values()) or mask['passed']!=(mask['static_count']==0)):
                            raise RuntimeError('Malformed static mask')
                    kernel=kernels[difficulty]
                    if a.dynamic_device is not None:
                        if gpu is None:
                            from mct_harness.dynamic_gpu import DynamicGPU
                            with redirect_stdout(io.StringIO()):
                                gpu=DynamicGPU(kernel.judge,a.dynamic_device)
                        for key in ('gpu_dynamic_batches','gpu_dynamic_candidates','gpu_dynamic_contacts',
                                    'gpu_dynamic_border_frames','gpu_native_audits','gpu_prepare_seconds',
                                    'gpu_transfer_kernel_seconds','gpu_replay_seconds'):
                            kernel.stats.setdefault(key,0)
                        tasks=[(index,kernel.simulation_input(prepared))
                               for index,((prepared,_,_),mask) in enumerate(zip(records,request['masks'],strict=True))
                               if 'error' not in prepared and mask['passed']]
                        simulations=gpu.simulate(kernel,tasks) if tasks else {}
                    else:
                        simulations=parallel_simulations(pool,kernel,records,request['masks'],a.prefix_workers) if pool else {}
                    for index,((prepared,digest,_),mask) in enumerate(zip(records,request['masks'],strict=True)):
                        if 'error' not in prepared:
                            key=mask['context_digest']
                            sent[key]=None
                            sent.move_to_end(key)
                        report=kernel.advance_prepared(prepared,mask,simulations.get(index))
                        results.append(envelope(report,request['id'],'prefix',difficulty,digest))
                    while len(sent)>4096:sent.popitem(last=False)
                    pending=None
                    print(json.dumps(dict(id=request['id'],op='advance_masks',difficulty=difficulty,items=results),ensure_ascii=True),flush=True)
                    continue
                encoded=request['text'].encode('utf-8')
                with redirect_stdout(io.StringIO()):
                    if request['mode']=='full':
                        candidate.write_bytes(encoded)
                        report=audit(candidate,a.engine,request['difficulty'])
                    else:
                        from mct_harness.native_state import NativeStateKernel
                        difficulty=request['difficulty']
                        if difficulty not in kernels:kernels[difficulty]=NativeStateKernel(a.engine,difficulty)
                        kernel=kernels[difficulty]
                        if request['mode']!='static':raise RuntimeError('Candidates require a device-mask transaction')
                        report=kernel.static(request['text'])
                        report['difficulty']=difficulty
                # Reports are scoped and bound to the actual bytes, never permits.
                result=envelope(report,request['id'],request['mode'],report['difficulty'],hashlib.sha256(encoded).hexdigest())
            except Exception as exc:
                result=dict(id=request['id'],error=f'{type(exc).__name__}: {exc}')
            print(json.dumps(result,ensure_ascii=True),flush=True)


if __name__=='__main__':main()
