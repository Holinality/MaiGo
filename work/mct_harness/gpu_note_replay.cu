// Candidate-local state. Independent candidates run in separate blocks.
enum Kind { TAP, HOLD, GROUP, CHAIN, WIFI };
enum Judge { WAIT, CRITICAL, BAD };
struct Note { double moment, end, available, critical, starts, center, threshold; };
struct Shape { int kind, pad, child, children, area, areas, skip; };
struct State {
    int judge, time, action, done, finished;
    int area[3], pressing[3], segment, flags;
};
struct Area { int offset, count, boundary; };
struct Origin { int action, time; };
struct Job { int root, roots, size, current, target, pointer, frame, frames, contacts; };
const int NONE = -1;
const int NEVER = (-2147483647 - 1);

__device__ bool hit(const Note &note, const Shape &shape, State &state, int tick, int pad, int action) {
    if (state.judge != WAIT || shape.pad != pad || tick-note.moment < -note.available) return false;
    state.judge = fabs(tick-note.moment) <= note.critical ? CRITICAL : BAD;
    state.time = tick;
    state.action = action;
    return true;
}

__device__ void expire(const Note &note, State &state, int tick) {
    if (state.judge == WAIT && tick-note.moment > note.available) {
        state.judge = BAD;
        state.time = tick;
    }
}

__device__ bool slide_step(const Shape &shape, State &s, int lane, int tick,
                           const Area *areas, const int *pads, Origin *origins,
                           const int *pressed, const int *up) {
    const bool wifi = shape.kind == WIFI;
    int idx = s.area[lane], &press = s.pressing[lane];
    int base = shape.area + lane*shape.areas;
    if (press == NONE) {
        const Area &area = areas[base+idx];
        for (int p = 0; p < area.count; ++p) {
            int pad = pads[area.offset+p];
            if (pressed[pad] == NONE) continue;
            press = pad;
            origins[base+idx] = {pressed[pad], tick};
            if (idx == shape.areas-1) {
                ++s.area[lane];
                if (wifi) s.flags |= 1 << lane;
                s.action = pressed[pad];
            } else if (!wifi && area.boundary) {
                ++s.segment;
            }
            return true;
        }
    } else if (pressed[press] == NONE) {
        press = NONE;
        ++s.area[lane];
        return true;
    }

    if (idx >= shape.areas-1) return false;
    if (!wifi && press == NONE) {
        if (shape.skip == 2 && (idx == 1 || idx == 3)) return false;
        if (shape.skip == 1 && idx == 1) return false;
        if (shape.skip == 0 && shape.areas < 4 && idx == shape.areas-2) return false;
    }
    const Area &next = areas[base+idx+1];
    for (int p = 0; p < next.count; ++p) {
        int pad = pads[next.offset+p];
        if (pressed[pad] == NONE && up[pad] == NONE) continue;
        press = pad;
        ++s.area[lane];
        origins[base+idx+1] = {pressed[pad] != NONE ? pressed[pad] : up[pad], tick};
        if (idx+1 == shape.areas-1) {
            ++s.area[lane];
            if (wifi) s.flags |= 1 << lane;
            s.action = pressed[pad];
        } else if (!wifi && next.boundary) {
            ++s.segment;
        }
        return true;
    }
    return false;
}

__device__ bool update(const Note *notes, const Shape *shapes, State *states, int i, int tick,
                       const Area *areas, const int *pads, Origin *origins,
                       const int *pressed, const int *up, int center_pad, double shift, double slide_critical) {
    const Note &note = notes[i];
    const Shape &shape = shapes[i];
    State &state = states[i];
    if (shape.kind == TAP || shape.kind == HOLD) {
        expire(note,state,tick);
        return shape.kind == HOLD ? tick > note.end : state.judge != WAIT;
    }
    if (shape.kind == GROUP) {
        int judged = 0;
        for (int c = shape.child; c < shape.child+shape.children; ++c) {
            expire(notes[c],states[c],tick);
            judged += states[c].judge != WAIT;
        }
        if (judged >= note.threshold) {
            for (int c = shape.child; c < shape.child+shape.children; ++c)
                hit(notes[c],shapes[c],states[c],tick,shapes[c].pad,NONE);
            judged = 0;
            for (int c = shape.child; c < shape.child+shape.children; ++c) judged += states[c].judge != WAIT;
        }
        return judged == shape.children;
    }
    if (state.judge == WAIT && tick >= note.starts) {
        bool wifi = shape.kind == WIFI;
        for (int lane = 0; lane < (wifi ? 3 : 1); ++lane)
            while (state.area[lane] < shape.areas &&
                   slide_step(shape,state,lane,tick,areas,pads,origins,pressed,up)) {}
        if (wifi && !(state.flags & 8) && state.area[1] > 0 && up[center_pad] != NONE) {
            state.flags |= 8;
            origins[shape.area+shape.areas+2] = {up[center_pad],tick};
        }
        if (wifi ? state.flags == 15 : state.area[0] >= shape.areas) {
            double delta = tick-note.center;
            state.judge = fabs(delta) <= note.critical ||
                (!wifi && fabs(delta+shift) <= slide_critical) ? CRITICAL : BAD;
            state.time = tick;
        } else if (tick > note.end) {
            state.judge = BAD;
            state.time = tick;
        }
    }
    return tick > note.end || state.judge == BAD;
}

extern "C" __global__ void replay(
    const Job *jobs, const Note *notes, const Shape *shapes, State *states, State *saved,
    const Area *areas, const int *area_pads, Origin *origins, Origin *saved_origins,
    const int *frame_offsets, const int *extra_offsets, const int2 *extras,
    const unsigned long long *contact_results, const int *contact_actions,
    int *previous, int *output, const int *pad_order, int pad_count, int center_pad,
    int activation, double shift, double slide_critical, const int2 *area_ranges
) {
    // One warp owns a candidate. Its barriers separate native tick phases.
    const int lane = threadIdx.x;
    const unsigned int warp = 0xffffffffu;
    int index = blockIdx.x;
    Job job = jobs[index];
    int timer = job.current, pointer = job.root+job.pointer, first = job.root, end = job.root+job.roots;
    const int *initial = previous+64*index;
    int *saved_pads = previous+64*(index+gridDim.x);
    int *receipt = output+4*index;
    int frame = job.frame;
    bool captured = false;
    __shared__ int last[64], current[64], up[64];
    __shared__ int down[64], order[64];
    for (int pad = lane; pad < 64; pad += warpSize) last[pad] = initial[pad];
    __syncwarp(warp);

    while (true) {
        if (!lane) while (first < pointer && states[first].done) ++first;
        first = __shfl_sync(warp,first,0);
        if (!captured && (timer >= job.target || first == end)) {
            for (int i = job.root+lane; i < job.root+job.size; i += warpSize) saved[i] = states[i];
            int2 range = area_ranges[index];
            for (int i = range.x+lane; i < range.y; i += warpSize) saved_origins[i] = origins[i];
            if (!lane) {
                receipt[0] = timer;
                receipt[1] = pointer-job.root;
            }
            for (int pad = lane; pad < 64; pad += warpSize) saved_pads[pad] = last[pad];
            captured = true;
            __syncwarp(warp);
        }
        if (first == end) break;
        ++timer;
        if (!lane) while (pointer < end && timer >= notes[pointer].moment-activation) ++pointer;
        pointer = __shfl_sync(warp,pointer,0);

        const bool scheduled = frame < job.frame+job.frames;
        const int contact_first = scheduled ? frame_offsets[frame] : 0;
        const int contact_last = scheduled ? frame_offsets[frame+1] : 0;
        unsigned long long rising = 0;
        for (int base = 0; base < pad_count; base += warpSize) {
            int rank = base+lane;
            bool down_now = false;
            if (rank < pad_count) {
                int pad = pad_order[rank], source = NONE;
                // Native assigns a pad to the last accepted contact that covers it.
                for (int i = contact_last-1; i >= contact_first; --i) {
                    if (contact_results[i] & (1ULL << pad)) {
                        source = contact_actions[i];
                        break;
                    }
                }
                int previous_source = last[pad];
                current[pad] = source;
                up[pad] = source == NONE ? previous_source : NONE;
                down_now = source != NONE && previous_source == NONE;
                last[pad] = source;
            }
            rising |= (unsigned long long)__ballot_sync(warp,down_now) << base;
        }
        __syncwarp(warp);
        if (!lane) {
            int size = 0;
            unsigned long long inserted = 0;
            // Extra events are inserted first. A real press replaces the value
            // in that slot, preserving the position of the first insertion.
            if (scheduled) {
                for (int i = extra_offsets[frame]; i < extra_offsets[frame+1]; ++i) {
                    int2 extra = extras[i];
                    unsigned long long bit = 1ULL << extra.x;
                    if (!(inserted & bit)) order[size++] = extra.x;
                    inserted |= bit;
                    down[extra.x] = extra.y;
                }
            }
            while (rising) {
                int pad = pad_order[__ffsll(rising)-1];
                if (!(inserted & (1ULL << pad))) order[size++] = pad;
                down[pad] = current[pad];
                rising &= rising-1;
            }
            for (int p = 0; p < size; ++p) {
                int pad = order[p], source = down[pad];
                for (int i = first; i < pointer; ++i) {
                    if (states[i].done) continue;
                    const Shape &shape = shapes[i];
                    bool consumed = false;
                    if (shape.kind == GROUP) {
                        for (int c = shape.child; c < shape.child+shape.children; ++c)
                            if (hit(notes[c],shapes[c],states[c],timer,pad,source)) { consumed = true; break; }
                    } else if (shape.kind == TAP || shape.kind == HOLD) {
                        consumed = hit(notes[i],shape,states[i],timer,pad,source);
                    }
                    if (consumed) break;
                }
            }
        }
        __syncwarp(warp);
        // Root notes own disjoint state, including TouchGroup children and slide areas.
        for (int i = first+lane; i < pointer; i += warpSize) {
            if (states[i].done) continue;
            if (update(notes,shapes,states,i,timer,areas,area_pads,origins,current,up,center_pad,shift,slide_critical)) {
                states[i].done = 1;
                states[i].finished = timer;
            }
        }
        __syncwarp(warp);
        ++frame;
    }
    if (!lane) {
        receipt[2] = timer;
        receipt[3] = pointer-job.root;
    }
}
