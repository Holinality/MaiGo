"""Pack MaiMuriDX candidates for CUDA replay and restore transferable snapshots."""
from collections import Counter
import math
from pathlib import Path
from time import perf_counter

import numpy as np

NEVER = -2147483648
TAP, HOLD, GROUP, CHAIN, WIFI = range(5)


class PackedReplay:
    def __init__(self, kernel, managers, schedules, tasks, profile):
        self.kernel = kernel
        self.profile = profile
        self.jobs, self.times, self.shapes, self.states = [], [], [], []
        self.areas, self.origins, self.area_pads, self.area_ranges = [], [], [], []
        self.actions, self.previous = [], []
        self.frame_offsets, self.extra_offsets = [0], [0]
        self.extras, self.contact_actions = [], []
        self.nodes = []
        for manager,schedule,(_,task) in zip(managers,schedules,tasks,strict=True):
            self.pack_job(manager,schedule,task[-1])

    def pack_job(self, manager, schedule, target):
        from simai import SimaiSlideChain, SimaiTouchGroup, SimaiWifi

        started = perf_counter()
        root, area_start = len(self.states), len(self.areas)
        notes = list(manager.note_sequence)
        roots = len(notes)
        active = {id(note) for note in manager.active_notes}
        actions = list(manager.action_sequence)
        action_ids = {id(action):i for i,action in enumerate(actions)}

        def action_id(action):
            if action is None:
                return -1
            i = action_ids.get(id(action))
            if i is None:
                i = len(actions)
                action_ids[id(action)] = i
                actions.append(action)
            return i

        def origin(value):
            return (-1,-1) if value is None else (action_id(value[0]),int(value[1]))

        for i,note in enumerate(notes):
            self.nodes.append(note)
            area, area_count, child, children, skip, pad = -1,0,-1,0,0,-1
            moment = note.moment
            end = available = critical = starts = center = threshold = 0.
            cursors, pressure = [0,0,0], [-1,-1,-1]
            segment = flags = 0
            if isinstance(note,(SimaiSlideChain,SimaiWifi)):
                kind = WIFI if isinstance(note,SimaiWifi) else CHAIN
                end = note.end_moment+self.kernel.core.SLIDE_AVAILABLE
                critical,starts,center = note.critical_delta,note.available_moment,note.critical_moment
                area,area_count = len(self.areas),note.total_area_num
                if kind == WIFI:
                    rows = note.info.tri_judge_sequence
                    cursors = list(note.cur_area_idxes)
                    pressure = [p.value if p is not None else -1 for p in note.pressing]
                    flags = sum((1<<j) for j,value in enumerate(note.lane_finished) if value)
                    flags |= 8 if note.pad_c_passed else 0
                    previous_origins = note.area_judge_actions
                else:
                    rows = (note.judge_sequence,)
                    cursors[0],segment = note.cur_area_idx,note.cur_segment_idx
                    pressure[0] = note.pressing.value if note.pressing is not None else -1
                    if len(note.segment_infos) == 1:
                        info, = note.segment_infos
                        skip = 2 if info.is_special_L else (1 if info.is_L else 0)
                    previous_origins = (note.area_judge_actions,)
                for row, prior in zip(rows,previous_origins,strict=True):
                    for a,(pads,source) in enumerate(zip(row,prior,strict=True)):
                        boundary = kind == CHAIN and note.partition[a]
                        self.areas.append((len(self.area_pads),len(pads),int(boundary)))
                        self.area_pads.extend(p.value for p in pads)
                        self.origins.append(origin(source))
            elif isinstance(note,SimaiTouchGroup):
                kind = GROUP
                child,children = root+len(notes),len(note.children)
                notes.extend(note.children)
                threshold = note.threshold
            else:
                kind = HOLD if hasattr(note,'end_moment') else TAP
                pad = note.pad.value
                available,critical = note._get_available_delta(),note._get_critical_delta()
                if kind == HOLD:
                    end = note.end_moment

            self.times.append((moment,end,available,critical,starts,center,threshold))
            self.shapes.append((kind,pad,child,children,area,area_count,skip))
            self.states.append((note.judge.value,int(note.judge_moment),action_id(note.judge_action),
                                int(i<manager.note_pointer and id(note) not in active),NEVER,
                                *cursors,*pressure,segment,flags))

        self.profile['pack_notes'] += perf_counter()-started
        started = perf_counter()
        frame = len(self.frame_offsets)-1
        frame_count = len(schedule.offsets)-1
        contact = self.frame_offsets[-1]
        self.frame_offsets.extend((schedule.offsets[1:]+contact).tolist())
        next_tick = schedule.first
        for tick,actions_at_tick in schedule.extra.items():
            self.extra_offsets.extend([len(self.extras)]*(tick-next_tick))
            self.extras.extend((action.pad.value,action_id(action)) for action in actions_at_tick)
            self.extra_offsets.append(len(self.extras))
            next_tick = tick+1
        self.extra_offsets.extend([len(self.extras)]*(schedule.first+frame_count-next_tick))
        self.contact_actions.extend(schedule.indices)
        self.jobs.append((root,roots,len(notes),int(manager.timer),math.ceil(target),
                          manager.note_pointer,frame,frame_count,contact))
        self.area_ranges.append((area_start,len(self.areas)))
        previous = [-1]*64
        for pad,action in manager.last_pad_source.items():
            previous[pad.value] = action_id(action)
        self.previous.append(previous)
        self.actions.append(actions)
        self.profile['pack_frames'] += perf_counter()-started

    def hydrate(self, index, note, state, origins, actions):
        judge = self.kernel.core.JudgeResult
        pad = self.kernel.core.Pad
        note.judge = judge(int(state[index,0]))
        note.judge_moment = int(state[index,1])
        action = state[index,2]
        note.judge_action = None if action < 0 else actions[action]
        kind,_,child,_,base,length,_ = self.shapes[index]
        if kind == GROUP:
            for i,n in enumerate(note.children,child):
                self.hydrate(i,n,state,origins,actions)
        elif kind in (CHAIN,WIFI):
            def lane(i):
                return [(actions[a],int(t)) if a>=0 else None
                        for a,t in origins[base+i*length:base+(i+1)*length]]
            def pressing(i):
                value = state[index,8+i]
                return None if value<0 else pad(int(value))
            if kind == CHAIN:
                note.cur_area_idx,note.cur_segment_idx = int(state[index,5]),int(state[index,11])
                note.pressing = pressing(0)
                note.area_judge_actions = lane(0)
            else:
                flags = int(state[index,12])
                note.cur_area_idxes = state[index,5:8].tolist()
                note.pressing = [pressing(i) for i in range(3)]
                note.area_judge_actions = [lane(i) for i in range(3)]
                note.lane_finished = [bool(flags & (1<<i)) for i in range(3)]
                note.pad_c_passed = bool(flags & 8)

    @staticmethod
    def note_location(note, *, combo=True):
        line,col,token = note.cursor
        location = dict(line=line,col=col,note=token)
        if combo:
            location['combo'] = note.combo
        return location

    def bad_record(self, index, state, origins, actions):
        note = self.nodes[index]
        self.hydrate(index,note,state,origins,actions)
        kind = self.shapes[index][0]
        tps = self.kernel.core.JUDGE_TPS
        record = dict(time=int(state[index,4])/tps,affected=self.note_location(note))
        if kind in (CHAIN,WIFI):
            if kind == CHAIN:
                pairs = zip(note.judge_sequence,note.area_judge_actions,strict=True)
            else:
                pairs = ((note.info.tri_judge_sequence[lane][area],note.area_judge_actions[lane][area])
                         for area in range(note.total_area_num) for lane in range(1 if area==0 else 3))
            record['type'] = 'SlideTooFast'
            record['judge_areas'] = [
                dict(area='/'.join(p.name for p in pads),
                     cause=self.note_location(hit[0].source) if hit is not None else 'skipped',
                     time=hit[1]/tps if hit is not None else -1)
                for pads,hit in pairs]
        elif note.judge_moment < note.moment:
            record['type'] = 'SlideHeadTap' if isinstance(note.judge_action,self.kernel.judge.ActionExtraPadDown) else 'TapOnSlide'
            record['cause'] = self.note_location(note.judge_action.source)
        else:
            record['type'] = 'Overlap'
        return record

    def collect(self, j, manager, schedule, final, saved, origins, saved_origins, last, receipt, masks, hands):
        started = perf_counter()
        root,length,*_ = self.jobs[j]
        checkpoint_tick,pointer,final_tick,_ = map(int,receipt)
        actions = self.actions[j]
        saved_notes = saved[root:root+length]
        tps = self.kernel.core.JUDGE_TPS
        records = []
        bad = np.flatnonzero((final[root:root+length,0] == 2) & (final[root:root+length,4] != NEVER))
        for offset in bad:
            i = root+offset
            records.append((int(final[i,4]),int(offset),self.bad_record(i,final,origins,actions)))
        for frame in np.flatnonzero(hands>2):
            tick = schedule.first+int(frame)
            if tick > final_tick:
                break
            first,stop = schedule.offsets[frame:frame+2]
            cursors = {schedule.actions[schedule.indices[i]].source.cursor
                       for i in range(first,stop) if masks[i]}
            muri = self.kernel.judge.MultiTouchMuri(cursors)
            if muri in manager.multi_touch_muri:
                continue
            manager.multi_touch_muri.add(muri)
            records.append((tick,-1,dict(time=tick/tps,type='MultiTouch',hand_count=int(hands[frame]),
                cause=[dict(line=line,col=col,note=token) for line,col,token in sorted(cursors)])))
        manager.muri_record_list.extend(record for _,_,record in sorted(records,key=lambda x:x[:2]))
        counts = dict(Counter(r['type'] for r in manager.muri_record_list))
        elapsed = final_tick-manager.timer
        self.profile['collect_findings'] += perf_counter()-started
        started = perf_counter()
        if counts:
            live = {id(a.source) for a in manager.action_sequence if not a.finish(checkpoint_tick)}
            retained = sum(i>=pointer or not saved_notes[i,3] or id(n) in live
                           for i,n in enumerate(manager.note_sequence))
            self.profile['collect_rejected'] += perf_counter()-started
            return len(manager.muri_record_list),counts,elapsed,retained,None

        if checkpoint_tick != manager.timer:
            for i,note in enumerate(manager.note_sequence,root):
                self.hydrate(i,note,saved,saved_origins,actions)
            manager.timer = checkpoint_tick
            manager.note_pointer = pointer
            manager.active_notes = [n for i,n in enumerate(manager.note_sequence[:pointer]) if not saved_notes[i,3]]
            manager.action_pointer = sum(a.moment<=checkpoint_tick+tps for a in manager.action_sequence)
            manager.active_actions = [a for a in manager.action_sequence[:manager.action_pointer] if not a.finish(checkpoint_tick)]
            manager.last_pad_source = {p:actions[last[p.value]] if last[p.value]>=0 else None for p in self.kernel.core.Pad}
            manager.pad_states = sum(1<<p.value for p,a in manager.last_pad_source.items() if a is not None)
        self.profile['collect_hydrate'] += perf_counter()-started
        checkpoint = self.kernel._checkpoint(manager,take_ownership=True,profile=self.profile)
        return 0,counts,elapsed,len(checkpoint.note_sequence),checkpoint


class NoteReplay:
    def __init__(self, cp, judge):
        self.cp = cp
        self.pads = cp.asarray([p.value for p in judge.Pad],dtype=cp.int32)
        self.kernel = cp.RawKernel(Path(__file__).with_name('gpu_note_replay.cu').read_text(encoding='utf-8'),
                                   'replay',options=('--fmad=false',))
        self.kernel.compile()

    def prepare(self, packed, contact_masks):
        cp = self.cp
        def to_device(values, dtype=cp.int32):
            return cp.asarray(values,dtype=dtype)
        n = len(packed.jobs)
        states = to_device(packed.states)
        saved = cp.empty_like(states)
        origins = to_device(packed.origins)
        saved_origins = cp.empty_like(origins)
        last = to_device(packed.previous+[[-1]*64]*n)
        receipt = cp.empty((n,4),dtype=cp.int32)
        core = packed.kernel.core
        arguments = (
            to_device(packed.jobs),to_device(packed.times,cp.float64),to_device(packed.shapes),states,saved,
            to_device(packed.areas),to_device(packed.area_pads),origins,saved_origins,
            to_device(packed.frame_offsets),to_device(packed.extra_offsets),to_device(packed.extras),
            contact_masks,to_device(packed.contact_actions),last,receipt,self.pads,np.int32(len(self.pads)),
            np.int32(core.Pad.C.value),np.int32(2*core.JUDGE_TPS),np.float64(core.SLIDE_DELTA_SHIFT),
            np.float64(core.SLIDE_CRITICAL),to_device(packed.area_ranges))
        return arguments,(states,saved,origins,saved_origins,last[n:],receipt)

    def launch(self, n, arguments):
        self.kernel((n,),(32,),arguments)
