"""MaiMuriDX adapter for the retained Harness snapshot/batch/commit contract.

Only accepted snapshots are committed. Candidate branches fork a snapshot;
already judged history is never replayed. No independent musical predicates
are defined here: parsing, actions, static rules and tick advancement all use
the configured MaiMuriDX implementation.
"""
from collections import Counter, OrderedDict
from contextlib import redirect_stdout
import copy
from dataclasses import dataclass
import io
import math
from pathlib import Path
import re
import sys
from time import perf_counter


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
        from .native_tick import accelerated_tick
        self.tick=accelerated_tick(judge)
        from .note_blocks import NoteBlockCache
        self.note_blocks=NoteBlockCache(self.parser,self.core,note_key)
        self.difficulty=difficulty;self.states=OrderedDict();self.static_masks=OrderedDict()
        self.state_lengths=Counter()
        self.state_endpoints={}
        self.next_state_id=0
        self.stats=dict(snapshot_hits=0,cold_starts=0,simulated_ticks=0,static_notes=0,committed=0,static_cache_hits=0,mask_queries=0)

    @staticmethod
    def parse_failure(exc):
        return dict(passed=False,notes=0,parse_errors=[f'{type(exc).__name__}: {exc}'],
            static_count=None,dynamic_count=None,static_types={},dynamic_types={})

    def _chart_input(self,text):
        body=re.search(rf'(?ms)^&inote_{self.difficulty}=([^&]*)(?=^&|\Z)',text)
        if not body or not body[1].strip():raise ValueError('Selected difficulty is empty')
        first=re.search(rf'(?m)^&first_{self.difficulty}=([^\r\n]+)',text) or re.search(r'(?m)^&first=([^\r\n]+)',text)
        offset=float(first[1]) if first else 0.
        return body[1],offset

    def _parse(self,text):
        body,offset=self._chart_input(text)
        # The standard parser constructs exact native notes. Workup is done
        # after combining them with the retained active state, not over all
        # historical notes on every candidate.
        descriptor=self.parser.__dict__['post_parse_workup']
        self.parser.post_parse_workup=staticmethod(lambda chart:None)
        try:chart=self.parser.parse_simai_chart(body,offset)
        finally:self.parser.post_parse_workup=descriptor
        return chart

    def _lookup(self,keys,target):
        for size in sorted(self.state_lengths,reverse=True):
            if size>len(keys):
                continue
            endpoint=size,keys[size-1]
            bucket=self.state_endpoints.get(endpoint)
            if bucket is None:continue
            prefix=keys[:size]
            for identifier,state in bucket.items():
                if state.manager.timer<=target and state.keys==prefix:
                    return identifier,state
        return None

    def _remember(self,keys,manager):
        size=len(keys)
        endpoint=size,keys[-1]
        bucket=self.state_endpoints.setdefault(endpoint,{})
        for identifier,state in bucket.items():
            if state.keys==keys:
                break
        else:
            identifier=self.next_state_id
            self.next_state_id+=1
            self.state_lengths[size]+=1
        state=Snapshot(keys,manager)
        bucket[identifier]=state
        self.states[identifier]=state
        self.states.move_to_end(identifier)
        if len(self.states)>128:
            expired,old=self.states.popitem(last=False)
            length=len(old.keys)
            boundary=length,old.keys[-1]
            previous=self.state_endpoints[boundary]
            del previous[expired]
            if not previous:
                del self.state_endpoints[boundary]
            self.state_lengths[length]-=1
            if not self.state_lengths[length]:
                del self.state_lengths[length]

    @staticmethod
    def _cursor_tree(note):
        return (note.cursor, tuple(NativeStateKernel._cursor_tree(child)
                                  for child in getattr(note,'children',())))

    @staticmethod
    def _sync_cursor(note, tree):
        note.cursor, children=tree
        for child, cursor in zip(getattr(note,'children',()),children):
            NativeStateKernel._sync_cursor(child,cursor)

    def simulation_input(self,prepared):
        raw,keys,parent,target=(prepared[k] for k in ('raw','keys','parent','target'))
        count=len(parent[1].keys) if parent is not None else 0
        shared=raw[count:prepared['shared_until']]
        if shared:
            memo={}
            for note in shared:
                for info in getattr(note,'segment_infos',()):memo[id(info)]=info
                info=getattr(note,'info',None)
                if info is not None:memo[id(info)]=info
            notes=copy.deepcopy(shared,memo)+raw[prepared['shared_until']:]
        else:
            notes=raw[count:]
        for index,note in enumerate(notes,count):
            note._harness_index=index
        if parent is None:
            return None,(),notes,target
        _,state=parent
        if state.keys!=keys[:count]:
            raise RuntimeError('Snapshot prefix mismatch')
        cursors=tuple(self._cursor_tree(raw[n._harness_index]) for n in state.manager.note_sequence)
        return state.manager,cursors,notes,target

    def _resume(self,previous,cursors,notes,profile=None):
        started=perf_counter() if profile is not None else None
        if previous is None:
            chart=notes;manager=self.judge.JudgeManager()
        else:
            manager=clone_manager(previous)
            for note,cursor in zip(manager.note_sequence,cursors,strict=True):
                self._sync_cursor(note,cursor)
            chart=list(manager.note_sequence)+notes
        if profile is not None:
            profile['resume_fork']+=perf_counter()-started
            started=perf_counter()
        self.parser.post_parse_workup(chart)
        if profile is not None:
            profile['resume_workup']+=perf_counter()-started
            started=perf_counter()
        actions=list(self.converter.generate_action(chart))
        if previous is None:
            manager.load_chart(chart,actions)
        else:
            # Actions are pure functions of time. Refresh ownership/tailless
            # flags using native workup, retain mutable note judgements and
            # last_pad_source provenance from the snapshot.
            manager.note_sequence=chart;manager.action_sequence=actions
            manager.action_pointer=sum(a.moment<=manager.timer+self.core.JUDGE_TPS for a in actions)
            manager.active_actions=[a for a in actions[:manager.action_pointer] if not a.finish(manager.timer)]
        if profile is not None:
            profile['resume_actions']+=perf_counter()-started
        return manager

    def _checkpoint(self,manager,*,take_ownership=False,profile=None):
        started=perf_counter() if profile is not None else None
        # Finished GPU forks can be handed off. Live CPU simulations still
        # need a copy because they continue advancing beyond this checkpoint.
        state=manager if take_ownership else clone_manager(manager)
        now=state.timer
        if profile is not None:
            profile['checkpoint_copy']+=perf_counter()-started
            started=perf_counter()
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
        if profile is not None:
            profile['checkpoint_prune']+=perf_counter()-started
        return state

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
            try:
                parsed=self.note_blocks.read(*self._chart_input(text))
                if parsed is None:
                    raw=self._parse(text)
                    keys=tuple(map(note_key,raw))
                    shared_until=0
                else:
                    raw,keys,shared_until=parsed
            except (ValueError,KeyError,TypeError,IndexError,ZeroDivisionError) as exc:return {'error':self.parse_failure(exc)}
            parser_log=self.core.REPORT_WRITER.buf.getvalue()
            invalid=[line for line in parser_log.splitlines() if 'invalid' in line.lower()]
            if not raw or invalid:
                return {'error':dict(passed=False,notes=len(raw),parse_errors=invalid or ['Empty chart'],static_count=0,dynamic_count=0,static_types={},dynamic_types={})}
            self.stats['parse_block_hits']=self.note_blocks.hits
            self.stats['parse_block_misses']=self.note_blocks.misses
            # The existing native activation horizon leaves enough unjudged
            # state for future source-head/Touch ownership to be recomputed.
            target=math.floor(frontier*self.core.JUDGE_TPS)-2*self.core.JUDGE_TPS
            parent=self._lookup(keys,target)
            if parent is not None:
                old_count=len(parent[1].keys)
                new=raw[old_count:]
                # Unusual explicit timing that reaches into settled history
                # uses a cold native state, never a guessed compatibility rule.
                if any(min(n.moment,getattr(n,'shoot_moment',n.moment),getattr(n,'end_moment',n.moment))<parent[1].manager.timer+self.core.TAP_AVAILABLE for n in new):parent=None
            context=(list(parent[1].manager.note_sequence)+raw[len(parent[1].keys):]) if parent else raw
            return dict(raw=raw,keys=keys,parent=parent,target=target,context=context,shared_until=shared_until)

    def simulate(self,previous,cursors,notes,target):
        manager=self._resume(previous,cursors,notes)
        return self.advance(manager,target,self.tick)

    def advance(self,manager,target,tick):
        self.core.REPORT_WRITER.buf=io.StringIO()
        checkpoint=None
        ticks=0
        while manager.note_pointer<len(manager.note_sequence) or manager.active_notes:
            if checkpoint is None and manager.timer>=target:
                checkpoint=self._checkpoint(manager)
            tick(manager,1)
            ticks+=1
        dynamic=manager.muri_record_list
        if checkpoint is None:
            checkpoint=self._checkpoint(manager)
        return (len(dynamic),dict(Counter(r['type'] for r in dynamic)),ticks,
                len(checkpoint.note_sequence),checkpoint if not dynamic else None)

    def advance_prepared(self,prepared,static_result,simulation=None):
        if 'error' in prepared:return prepared['error']
        raw,keys,parent=(prepared[k] for k in ('raw','keys','parent'))
        if not static_result['passed']:
            return dict(passed=False,notes=len(raw),parse_errors=[],static_count=static_result['static_count'],dynamic_count=0,
                static_types=dict(static_result['static_types']),dynamic_types={},dynamic_evaluated=False,state_stats=dict(self.stats))
        if simulation is None:
            with redirect_stdout(io.StringIO()):
                simulation=self.simulate(*self.simulation_input(prepared))
        count,types,ticks,retained,checkpoint=simulation
        self.stats['simulated_ticks']+=ticks
        self.stats['snapshot_hits' if parent else 'cold_starts']+=1
        if parent is not None and parent[0] in self.states:
            self.states.move_to_end(parent[0])
        if not count:
            self._remember(keys,checkpoint)
            self.stats['committed']+=1
        return dict(passed=not count,notes=len(raw),parse_errors=[],static_count=0,dynamic_count=count,
            static_types={},dynamic_types=types,state_reused=parent is not None,dynamic_evaluated=True,
            retained_notes=retained,state_stats=dict(self.stats))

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
