"""Local experiment: batch the touch geometry of native candidate simulations."""
from collections import Counter
from contextlib import redirect_stdout
from functools import lru_cache
import io
import math
import os
from time import perf_counter

import numpy as np


_SOURCE = r"""
__device__ int compare_distance(double x, double y, double limit, bool *border) {
    double distance = hypot(x, y);
    if (fabs(distance - limit) <= 1e-12 * fmax(1., limit)) *border = true;
    return (distance > limit) - (distance < limit);
}

extern "C" __global__ void contacts(
    const int *offsets, int frames, const double *rows, const double *pads, int pad_count,
    double merge_distance, double merge_tangent, unsigned long long *masks, int *hands
) {
    int frame = blockIdx.x * blockDim.x + threadIdx.x;
    if (frame >= frames) return;
    int first = offsets[frame], last = offsets[frame + 1], count = 0;
    bool border = false;
    const unsigned long long selected = 1ULL << 63;
    for (int i = first; i < last; ++i) {
        const double *a = rows + 7 * i;
        bool merge = false;
        if (a[5]) {
            for (int j = first; j < i; ++j) {
                const double *b = rows + 7 * j;
                if (!masks[j] || a[5] != b[5]) continue;
                if (compare_distance(a[3], a[4], .01, &border) < 0 ||
                    compare_distance(b[3], b[4], .01, &border) < 0) continue;
                if (compare_distance(a[0]-b[0], a[1]-b[1], merge_distance, &border) < 0 &&
                    compare_distance(b[3]-a[3], b[4]-a[4], merge_tangent, &border) < 0) {
                    merge = true;
                    break;
                }
            }
        }
        if (merge) { masks[i] = 0; continue; }
        unsigned long long bits = selected;
        for (int p = 0; p < pad_count; ++p) {
            const double *pad = pads + 4 * p;
            if (compare_distance(pad[0]-a[0], pad[1]-a[1], pad[2]+a[2], &border) <= 0)
                bits |= 1ULL << (int)pad[3];
        }
        masks[i] = bits;
        count += (int)a[6];
    }
    hands[frame] = border ? -1 : count;
}
"""
_SELECTED = 1 << 63


def download_batch(cp, stream, arrays):
    """Queue copies into pinned host memory and wait once at the batch boundary."""
    offsets = []
    size = 0
    for array in arrays:
        size = (size+7) & ~7
        offsets.append(size)
        size += array.nbytes
    buffer = cp.cuda.alloc_pinned_memory(max(size,1))
    host = tuple(np.ndarray(array.shape,dtype=array.dtype,buffer=buffer,offset=offset)
                 for array,offset in zip(arrays,offsets,strict=True))
    for device,result in zip(arrays,host,strict=True):
        if device.size:
            device.get(out=result,stream=stream,blocking=False)
    stream.synchronize()
    return host


@lru_cache(maxsize=1024)
def slide_rows(path, moment, duration, first, length):
    geometry = np.empty((length, 2), np.complex128)
    for i in range(length):
        fraction = min(1., (first+i-moment)/duration)
        tangent = path.tangent(fraction)
        geometry[i] = path.point(fraction), tangent/abs(tangent)
    return geometry


class ContactSchedule:
    def __init__(self, backend, manager):
        self.backend = backend
        self.actions = manager.action_sequence
        self.first = int(manager.timer)+1
        self.extra = {}
        blocks = []
        for index, action in enumerate(self.actions):
            if type(action) is backend.extra_type:
                moment = math.floor(action.moment)+1
                if moment >= self.first:
                    self.extra.setdefault(moment, []).append(action)
                continue
            if type(action) not in (backend.press_type, backend.slide_type):
                raise RuntimeError(f'Unsupported native action {type(action).__name__}')
            start = max(self.first, math.ceil(action.moment))
            stop = math.ceil(action.end_moment)
            if start >= stop:
                continue
            blocks.append((index, start, stop, action))
        size = sum(stop-start for _, start, stop, _ in blocks)
        rows = np.empty((size, 7), np.float64)
        ticks = np.empty(size, np.int32)
        actions = np.empty(size, np.int32)
        pos = 0
        for index, start, stop, action in blocks:
            end = pos+stop-start
            block = rows[pos:end]
            ticks[pos:end] = np.arange(start-self.first, stop-self.first, dtype=np.int32)
            actions[pos:end] = index
            if type(action) is backend.press_type:
                block[:, 0:2] = action.position.real, action.position.imag
                block[:, 3:6] = 0.
            else:
                # Keep the exact subtraction in ActionSlide.update. Normalizing
                # the integer part can change a floating-point boundary.
                geometry = slide_rows(action.path, action.moment, action.duration, start, end-pos)
                block[:, 0], block[:, 1] = geometry[:, 0].real, geometry[:, 0].imag
                block[:, 3], block[:, 4] = geometry[:, 1].real, geometry[:, 1].imag
                block[:, 5] = 2 if action.is_wifi else 1
            block[:, 2] = action.radius
            block[:, 6] = 2 if action.require_two_hands else 1
            pos = end
        order = np.argsort(ticks, kind='stable')
        self.rows = np.ascontiguousarray(rows[order])
        self.indices = actions[order].tolist()
        counts = np.bincount(ticks) if size else np.empty(0, np.int32)
        if backend.note_replay is not None and self.extra:
            frame_count=max(self.extra)-self.first+1
            if frame_count>len(counts):
                counts=np.pad(counts,(0,frame_count-len(counts)))
        self.offsets = np.concatenate(([0], counts.cumsum())).astype(np.int32)

    def apply(self, manager, pad_down, pad_sources):
        now = int(manager.timer)
        for action in self.extra.get(now, ()):
            pad_down[action.pad] = action
        manager.active_actions[:] = [action for action in manager.active_actions if not action.finish(now)]
        frame = now-self.first
        if frame >= len(self.hands) or self.offsets[frame] == self.offsets[frame+1]:
            return [], 0, 0
        start, stop = self.offsets[frame], self.offsets[frame+1]
        hands = self.hands[frame]
        masks = self.masks[start:stop] if hands >= 0 else self.reference(start, stop)
        points = []
        state = 0
        for index, mask in enumerate(masks, start):
            if not mask:
                continue
            a = self.actions[self.indices[index]]
            # The planning loop only uses the point list for MultiTouch causes.
            # Keep the native points for reports and floating-point boundaries.
            if hands > 2 or hands < 0:
                center, radius, tangent = self.point(index)
                points.append(self.backend.judge.TouchPoint(center, radius, tangent, a))
            bits = mask ^ _SELECTED
            state |= bits
            for pad in self.backend.active_pads(bits):
                pad_sources[pad] = a
        if hands < 0:
            hands = sum(2 if point.action.require_two_hands else 1 for point in points)
        return points, state, hands

    def point(self, index):
        x, y, radius, tx, ty, _, _ = self.rows[index]
        return complex(x,y), float(radius), complex(tx,ty)

    def reference(self, start, stop):
        selected = []
        result = []
        for i in range(start, stop):
            center, radius, tangent = self.point(i)
            kind = self.rows[i,5]
            if kind and any(kind == other and abs(tangent) >= .01 and abs(tan) >= .01 and
                            abs(center-position) < self.backend.judge.DISTANCE_MERGE_SLIDE and
                            abs(tan-tangent) < self.backend.judge.DELTA_TANGENT_MERGE_SLIDE
                            for position,tan,other in selected):
                result.append(0)
                continue
            selected.append((center,tangent,kind))
            mask = sum(1 << pad.value for pad in self.backend.judge.Pad
                       if abs(pad.vec-center) <= pad.radius+radius)
            result.append(mask | _SELECTED)
        return result


def checkpoint_signature(manager, judge):
    def action_key(action):
        if action is None:
            return None
        return (type(action).__name__,action.moment,action.source.cursor,action.source.combo,
                getattr(action,'pad',None))

    def area_key(value):
        if isinstance(value,list):
            return tuple(map(area_key,value))
        return None if value is None else (action_key(value[0]),value[1])

    def note_key(note):
        state = tuple(getattr(note,k,None) for k in ('judge','judge_moment','cur_area_idx',
            'cur_segment_idx','cur_area_idxes','pressing','lane_finished','pad_c_passed'))
        return (note.cursor,note.combo,state,action_key(note.judge_action),
                area_key(getattr(note,'area_judge_actions',None)),
                tuple(map(note_key,getattr(note,'children',()))))

    return (manager.timer,manager.note_pointer,manager.action_pointer,manager.pad_states,
            tuple(action_key(manager.last_pad_source.get(pad)) for pad in judge.Pad),
            tuple(map(action_key,manager.active_actions)),
            tuple(map(note_key,manager.note_sequence)),tuple(map(note_key,manager.active_notes)))


class DynamicGPU:
    def __init__(self, judge, device):
        import cupy as cp
        from action import ActionExtraPadDown, ActionPress, ActionSlide
        self.cp = cp
        self.judge = judge
        self.press_type, self.extra_type, self.slide_type = ActionPress, ActionExtraPadDown, ActionSlide
        self.audit = os.environ.get('MCT_DYNAMIC_GPU_AUDIT') == '1'
        self.device = cp.cuda.Device(device)
        self.note_replay = None
        with self.device:
            self.stream = cp.cuda.Stream(non_blocking=True)
        with self.device, self.stream:
            self.contacts_start, self.contacts_stop = cp.cuda.Event(), cp.cuda.Event()
            self.replay_start, self.replay_stop = cp.cuda.Event(), cp.cuda.Event()
            self.kernel = cp.RawKernel(_SOURCE, 'contacts', options=('--fmad=false',))
            self.kernel.compile()
            if any(p.value >= 63 for p in judge.Pad):
                raise RuntimeError('GPU contact bitset cannot represent native pads')
            self.pads = cp.asarray([(p.vec.real,p.vec.imag,p.radius,p.value) for p in judge.Pad], dtype=cp.float64)
            if os.environ.get('MCT_DYNAMIC_GPU') == 'full':
                from .gpu_note_replay import NoteReplay
                self.note_replay = NoteReplay(cp,judge)
        self.active_pads = lru_cache(maxsize=2048)(
            lambda bits: tuple(p for p in judge.Pad if bits & (1 << p.value)))
        from .native_tick import accelerated_tick
        self.tick = accelerated_tick(judge,contact_schedule=True)

    def simulate(self, kernel, tasks):
        from .native_state import clone_manager

        profile = kernel.stats.setdefault('gpu_cpu_profile_seconds',Counter())
        started = perf_counter()
        with redirect_stdout(io.StringIO()):
            managers = [kernel._resume(*task[:3],profile=profile) for _,task in tasks]
            references = [clone_manager(manager) for manager in managers] if self.audit else None
        schedule_start = perf_counter()
        schedules = [ContactSchedule(self, manager) for manager in managers]
        profile['contact_schedule'] += perf_counter()-schedule_start
        join_start = perf_counter()
        counts = np.concatenate([np.diff(s.offsets) for s in schedules])
        offsets = np.concatenate(([0], counts.cumsum())).astype(np.int32)
        rows = np.concatenate([s.rows for s in schedules])
        profile['contact_join'] += perf_counter()-join_start
        prepare_seconds = perf_counter()-started
        packed = None
        overlap_pack_seconds = 0.
        started = perf_counter()
        with self.device, self.stream:
            masks_dev = self.cp.empty(len(rows), dtype=self.cp.uint64)
            hands_dev = self.cp.empty(len(counts), dtype=self.cp.int32)
            replay_output = ()
            if counts.size:
                contact_args = (
                    self.cp.asarray(offsets), np.int32(len(counts)), self.cp.asarray(rows.reshape(-1)),
                    self.pads, np.int32(len(self.pads)), np.float64(self.judge.DISTANCE_MERGE_SLIDE),
                    np.float64(self.judge.DELTA_TANGENT_MERGE_SLIDE), masks_dev, hands_dev)
                self.contacts_start.record(self.stream)
                self.kernel(((len(counts)+127)//128,), (128,), contact_args)
                self.contacts_stop.record(self.stream)
            if self.note_replay is not None:
                from .gpu_note_replay import PackedReplay
                for key in ('gpu_note_candidates','gpu_note_fallbacks','gpu_note_kernel_seconds',
                            'gpu_overlap_eligible_batches','gpu_overlap_completed_batches',
                            'gpu_overlap_pack_seconds','gpu_device_outside_pack_seconds'):
                    kernel.stats.setdefault(key,0)
                pending = bool(counts.size) and not self.contacts_stop.done
                pack_start = perf_counter()
                packed = PackedReplay(kernel,managers,schedules,tasks,profile)
                overlap_pack_seconds = perf_counter()-pack_start
                prepare_seconds += overlap_pack_seconds
                if pending:
                    kernel.stats['gpu_overlap_eligible_batches'] += 1
                    if self.contacts_stop.done:
                        kernel.stats['gpu_overlap_completed_batches'] += 1
                        kernel.stats['gpu_overlap_pack_seconds'] += overlap_pack_seconds
                replay_args,replay_output = self.note_replay.prepare(packed,masks_dev)
                self.replay_start.record(self.stream)
                self.note_replay.launch(len(tasks),replay_args)
                self.replay_stop.record(self.stream)
            contact_hands,contact_masks,*replay = download_batch(
                self.cp,self.stream,(hands_dev,masks_dev,*replay_output))
            gpu_seconds = perf_counter()-started
            contact_seconds = (self.cp.cuda.get_elapsed_time(self.contacts_start,self.contacts_stop)/1000
                               if counts.size else 0.)
            if packed is not None:
                kernel.stats['gpu_device_outside_pack_seconds'] += gpu_seconds-overlap_pack_seconds
                kernel.stats['gpu_note_kernel_seconds'] += (
                    self.cp.cuda.get_elapsed_time(self.replay_start,self.replay_stop)/1000)
        frame = contact = 0
        result = {}
        started = perf_counter()
        for position,((index, task),manager,schedule) in enumerate(zip(tasks,managers,schedules,strict=True)):
            next_frame, next_contact = frame+len(schedule.offsets)-1, contact+len(schedule.rows)
            hands = contact_hands[frame:next_frame]
            masks = contact_masks[contact:next_contact]
            frame, contact = next_frame, next_contact
            with redirect_stdout(io.StringIO()):
                if packed is not None and not np.any(hands<0):
                    final,saved,origins,saved_origins,last,receipt = replay
                    result[index] = packed.collect(position,manager,schedule,final,saved,origins,saved_origins,
                                                   last[position],receipt[position],masks,hands)
                    kernel.stats['gpu_note_candidates'] += 1
                else:
                    if packed is not None:
                        kernel.stats['gpu_note_fallbacks'] += 1
                    schedule.offsets = schedule.offsets.tolist()
                    schedule.hands = hands.tolist()
                    schedule.masks = masks.tolist()
                    result[index] = kernel.advance(manager, task[-1],
                        lambda state, elapsed: self.tick(state, elapsed, schedule))
                if self.audit:
                    reference = references[position]
                    expected = kernel.advance(reference, task[-1], self.judge.JudgeManager.tick)
                    actual_records, expected_records = manager.muri_record_list, reference.muri_record_list
                    if actual_records != expected_records or result[index][:-1] != expected[:-1]:
                        raise RuntimeError(f'Native dynamic parity failure in candidate {index}: '
                                           f'GPU {actual_records!r}; native {expected_records!r}')
                    left, right = result[index][-1], expected[-1]
                    if (left is None) != (right is None):
                        raise RuntimeError(f'Native checkpoint existence differs in candidate {index}')
                    if right is not None:
                        if checkpoint_signature(left,self.judge) != checkpoint_signature(right,self.judge):
                            raise RuntimeError(f'Native checkpoint parity failure in candidate {index}')
                    kernel.stats['gpu_native_audits'] += 1
                    counts_by_type = Counter(r['type'] for r in actual_records)
                    for kind, count in counts_by_type.items():
                        key = f'gpu_audit_{kind}'
                        kernel.stats[key] = kernel.stats.get(key, 0)+count
        kernel.stats['gpu_dynamic_batches'] += 1
        kernel.stats['gpu_dynamic_candidates'] += len(tasks)
        kernel.stats['gpu_dynamic_contacts'] += len(rows)
        kernel.stats['gpu_dynamic_border_frames'] += int(np.count_nonzero(contact_hands<0))
        cache = slide_rows.cache_info()
        kernel.stats['gpu_slide_cache_hits'] = cache.hits
        kernel.stats['gpu_slide_cache_misses'] = cache.misses
        kernel.stats['gpu_prepare_seconds'] += prepare_seconds
        kernel.stats['gpu_contacts_kernel_seconds'] = kernel.stats.get('gpu_contacts_kernel_seconds',0)+contact_seconds
        kernel.stats['gpu_transfer_kernel_seconds'] += gpu_seconds
        kernel.stats['gpu_replay_seconds'] += perf_counter()-started
        return result
