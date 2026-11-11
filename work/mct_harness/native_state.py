"""MaiMuriDX adapter for the retained Harness snapshot/batch/commit contract.

Only accepted snapshots are committed. Candidate branches fork a snapshot;
already judged history is never replayed. No independent musical predicates
are defined here: parsing, actions, static rules and tick advancement all use
the configured MaiMuriDX implementation.
"""
from collections import OrderedDict
from contextlib import redirect_stdout
import copy
from dataclasses import dataclass
import hashlib
import io
import math
from pathlib import Path
import re
import sys


def note_key(note):
    values=tuple(float(getattr(note,k)).hex() for k in ('moment','end_moment','shoot_moment','duration') if hasattr(note,k))
    return (type(note).__name__,note.cursor[2],values,
            tuple(float(v).hex() for v in getattr(note,'durations',())),
            tuple(note_key(c) for c in getattr(note,'children',())))


def clone_manager(manager):
    # Keep immutable path/area geometry resident, as in the CUDA Harness's
    # shared path tables. Only mutable judge/sensor state belongs to a fork.
    memo={}
    for note in manager.note_sequence:
        for info in getattr(note,'segment_infos',()):memo[id(info)]=info
        info=getattr(note,'info',None)
        if info is not None:memo[id(info)]=info
    for action in manager.action_sequence:
        path=getattr(action,'path',None)
        if path is not None:memo[id(path)]=path
    return copy.deepcopy(manager,memo)


@dataclass
class Snapshot:
    keys: tuple
    manager: object


class NativeStateKernel:
    def __init__(self,engine,difficulty):
        engine=Path(engine).resolve()
        if not (engine/'judge.py').is_file():raise FileNotFoundError('MaiMuriDX engine not found')
        sys.path.insert(0,str(engine))
        import core,judge
        from majparse import SimaiParser,NoteActionConverter
        from slides import init
        from strict_policy_v041 import apply_policy
        if Path(core.__file__).resolve().parent!=engine:raise RuntimeError('Unexpected MaiMuriDX module binding')
        self.policy=apply_policy(core,judge);init()
        self.core=core;self.judge=judge;self.parser=SimaiParser;self.converter=NoteActionConverter
        self.difficulty=difficulty;self.states=OrderedDict();self.static_masks=OrderedDict()
        self.stats=dict(snapshot_hits=0,cold_starts=0,simulated_ticks=0,static_notes=0,committed=0,static_cache_hits=0,mask_queries=0)

    @staticmethod
    def parse_failure(exc):
        return dict(passed=False,notes=0,parse_errors=[f'{type(exc).__name__}: {exc}'],
            static_count=None,dynamic_count=None,static_types={},dynamic_types={})

    def _parse(self,text):
        body=re.search(rf'(?ms)^&inote_{self.difficulty}=([^&]*)(?=^&|\Z)',text)
        if not body or not body[1].strip():raise ValueError('Selected difficulty is empty')
        first=re.search(rf'(?m)^&first_{self.difficulty}=([^\r\n]+)',text) or re.search(r'(?m)^&first=([^\r\n]+)',text)
        offset=float(first[1]) if first else 0.
        # The standard parser constructs exact native notes. Workup is done
        # after combining them with the retained active state, not over all
        # historical notes on every candidate.
        descriptor=self.parser.__dict__['post_parse_workup']
        self.parser.post_parse_workup=staticmethod(lambda chart:None)
        try:chart=self.parser.parse_simai_chart(body[1],offset)
        finally:self.parser.post_parse_workup=descriptor
        return chart

    def _lookup(self,keys,target):
        h=hashlib.sha256();best=None;digests=[]
        for i,key in enumerate(keys):
            h.update(repr(key).encode('utf8'));digest=h.digest();digests.append(digest)
            state=self.states.get(digest)
            if state is not None and state.manager.timer<=target and state.keys==keys[:i+1]:
                best=(digest,state)
        return best,digests

    @staticmethod
    def _sync_cursor(old,new):
        old.cursor=new.cursor
        for a,b in zip(getattr(old,'children',()),getattr(new,'children',())):NativeStateKernel._sync_cursor(a,b)

    def _resume(self,raw,keys,parent):
        if parent is None:
            self.stats['cold_starts']+=1
            chart=raw;manager=self.judge.JudgeManager();old_count=0
        else:
            digest,state=parent
            if digest in self.states:self.states.move_to_end(digest)
            manager=clone_manager(state.manager);old_count=len(state.keys)
            # A changed prefix cannot reuse state, even if donor IDs match.
            if state.keys!=keys[:old_count]:raise RuntimeError('Snapshot prefix mismatch')
            for old in manager.note_sequence:self._sync_cursor(old,raw[old._harness_index])
            chart=list(manager.note_sequence)+raw[old_count:]
            self.stats['snapshot_hits']+=1
        self.parser.post_parse_workup(chart)
        actions=list(self.converter.generate_action(chart))
        if parent is None:
            manager.load_chart(chart,actions)
        else:
            # Actions are pure functions of time. Refresh ownership/tailless
            # flags using native workup, retain mutable note judgements and
            # last_pad_source provenance from the snapshot.
            manager.note_sequence=chart;manager.action_sequence=actions
            manager.action_pointer=sum(a.moment<=manager.timer+self.core.JUDGE_TPS for a in actions)
            manager.active_actions=[a for a in actions[:manager.action_pointer] if not a.finish(manager.timer)]
        return manager

    def _checkpoint(self,manager,keys):
        state=clone_manager(manager);now=state.timer
        old_notes=list(state.note_sequence);old_pointer=state.note_pointer
        live_sources={id(a.source) for a in state.action_sequence if not a.finish(now)}
        keep=[i for i,n in enumerate(old_notes) if i>=old_pointer or not n.finish(now) or id(n) in live_sources]
        state.note_sequence=[old_notes[i] for i in keep]
        state.note_pointer=sum(i<old_pointer for i in keep)
        kept_ids={id(n) for n in state.note_sequence}
        state.active_notes=[n for n in state.active_notes if id(n) in kept_ids]
        old_actions=list(state.action_sequence);old_action_pointer=state.action_pointer
        keep_actions=[i for i,a in enumerate(old_actions) if i>=old_action_pointer or not a.finish(now)]
        state.action_sequence=[old_actions[i] for i in keep_actions]
        state.action_pointer=sum(i<old_action_pointer for i in keep_actions)
        live_ids={id(a) for a in state.action_sequence}
        state.active_actions=[a for a in state.active_actions if id(a) in live_ids]
        return Snapshot(keys,state)

    def static(self,text):
        from collections import Counter
        self.core.REPORT_WRITER.buf=io.StringIO()
        with redirect_stdout(io.StringIO()):
            try:chart=self._parse(text)
            except (ValueError,KeyError,TypeError,IndexError,ZeroDivisionError) as exc:return self.parse_failure(exc)
            invalid=[s for s in self.core.REPORT_WRITER.buf.getvalue().splitlines() if 'invalid' in s.lower()]
            self.parser.post_parse_workup(chart);findings=self.judge.StaticMuriChecker.check(chart)
        return dict(passed=bool(chart) and not invalid and not findings,notes=len(chart),parse_errors=invalid,
            static_count=len(findings),dynamic_count=0,static_types=dict(Counter(r['type'] for r in findings)),dynamic_types={})

    def prepare(self,text,frontier):
        self.core.REPORT_WRITER.buf=io.StringIO()
        self.stats['mask_queries']+=1
        with redirect_stdout(io.StringIO()):
            try:raw=self._parse(text)
            except (ValueError,KeyError,TypeError,IndexError,ZeroDivisionError) as exc:return {'error':self.parse_failure(exc)}
            parser_log=self.core.REPORT_WRITER.buf.getvalue()
            invalid=[line for line in parser_log.splitlines() if 'invalid' in line.lower()]
            if not raw or invalid:
                return {'error':dict(passed=False,notes=len(raw),parse_errors=invalid or ['Empty chart'],static_count=0,dynamic_count=0,static_types={},dynamic_types={})}
            for i,note in enumerate(raw):note._harness_index=i
            keys=tuple(note_key(n) for n in raw)
            # The existing native activation horizon leaves enough unjudged
            # state for future source-head/Touch ownership to be recomputed.
            target=math.floor(frontier*self.core.JUDGE_TPS)-2*self.core.JUDGE_TPS
            parent,digests=self._lookup(keys,target)
            if parent is not None:
                old_count=len(parent[1].keys)
                new=raw[old_count:]
                # Unusual explicit timing that reaches into settled history
                # uses a cold native state, never a guessed compatibility rule.
                if any(min(n.moment,getattr(n,'shoot_moment',n.moment),getattr(n,'end_moment',n.moment))<parent[1].manager.timer+self.core.TAP_AVAILABLE for n in new):parent=None
            context=(list(parent[1].manager.note_sequence)+raw[len(parent[1].keys):]) if parent else raw
            return dict(raw=raw,keys=keys,parent=parent,digests=digests,target=target,context=context)

    def advance_prepared(self,prepared,static_result):
        from collections import Counter
        if 'error' in prepared:return prepared['error']
        raw,keys,parent,digests,target=(prepared[k] for k in ('raw','keys','parent','digests','target'))
        if not static_result['passed']:
            return dict(passed=False,notes=len(raw),parse_errors=[],static_count=static_result['static_count'],dynamic_count=0,
                static_types=dict(static_result['static_types']),dynamic_types={},dynamic_evaluated=False,state_stats=dict(self.stats))
        with redirect_stdout(io.StringIO()):
            manager=self._resume(raw,keys,parent)
            checkpoint=None
            while manager.note_pointer<len(manager.note_sequence) or manager.active_notes:
                if checkpoint is None and manager.timer>=target:checkpoint=self._checkpoint(manager,keys)
                manager.tick(1);self.stats['simulated_ticks']+=1
            if checkpoint is None:checkpoint=self._checkpoint(manager,keys)
            dynamic=manager.muri_record_list
            passed=not dynamic
            if passed:
                self.states[digests[-1]]=checkpoint;self.states.move_to_end(digests[-1]);self.stats['committed']+=1
                while len(self.states)>128:self.states.popitem(last=False)
            return dict(passed=passed,notes=len(raw),parse_errors=[],static_count=0,dynamic_count=len(dynamic),
                static_types={},dynamic_types=dict(Counter(r['type'] for r in dynamic)),state_reused=parent is not None,
                dynamic_evaluated=True,retained_notes=len(checkpoint.manager.note_sequence),state_stats=dict(self.stats))

    def evaluate(self,text,frontier):
        """CPU reference adapter, used to verify the device-mask path."""
        from collections import Counter
        prepared=self.prepare(text,frontier)
        if 'error' in prepared:return prepared['error']
        context=prepared['context'];key=tuple(note_key(n) for n in context);reused=key in self.static_masks
        with redirect_stdout(io.StringIO()):
            if reused:
                counts=self.static_masks[key];self.static_masks.move_to_end(key);self.stats['static_cache_hits']+=1
            else:
                counts=dict(Counter(r['type'] for r in self.judge.StaticMuriChecker.check(context)))
                self.stats['static_notes']+=len(context);self.static_masks[key]=counts
                while len(self.static_masks)>4096:self.static_masks.popitem(last=False)
        result=self.advance_prepared(prepared,dict(passed=not counts,static_count=sum(counts.values()),static_types=counts))
        result['reused_constraints']=bool(reused and counts)
        return result
