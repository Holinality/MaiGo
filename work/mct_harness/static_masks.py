"""Batched tensor implementation of MaiMuriDX's three static predicates."""
from __future__ import annotations

import numpy as np


def compile_static(chart, core):
    """Compile native notes to JSON-friendly numeric columns; never judges."""
    # Imports stay local so importing the harness does not bind the engine.
    from simai import (SimaiTap, SimaiHold, SimaiTouch, SimaiTouchHold,
                       SimaiTouchGroup, SimaiSlideChain, SimaiWifi)

    simple = []
    slides = []
    flat = []
    for note in chart:
        flat.extend(note.children if isinstance(note, SimaiTouchGroup) else (note,))
    for note in flat:
        if isinstance(note, SimaiSlideChain):
            entries = []
            for info, duration, moment in zip(note.segment_infos, note.durations, note.segment_shoot_moments):
                for pair in info.pad_enter_time:
                    pad, t = pair
                    if not pad.is_group_a():
                        continue
                    entered = float(moment + t * duration)
                    entries.append((int(pad.value), entered,
                                    max(entered-core.COLLIDE_EXTRA_DELTA, note.shoot_moment+core.TAP_ON_SLIDE_THRESHOLD),
                                    entered+core.COLLIDE_THRESHOLD))
            slides.append((0, int(note.start), int(note.end), float(note.shoot_moment),
                           float(note.end_moment), float(note.critical_moment), entries))
        elif isinstance(note, SimaiWifi):
            slides.append((1, int(note.start), int(note.end), float(note.shoot_moment),
                           float(note.end_moment), float(note.critical_moment), []))
        else:
            kind = 0 if isinstance(note, (SimaiTap, SimaiTouch)) else 1
            idx = int(note.idx) if isinstance(note, (SimaiTap, SimaiHold)) else -1
            if isinstance(note, (SimaiTap, SimaiHold)):
                pad = int(note.pad.value)
            elif isinstance(note, (SimaiTouch, SimaiTouchHold)):
                pad = int(note.pad.value)
            else:
                continue
            simple.append((kind, pad, float(note.moment), float(getattr(note, 'end_moment', note.moment)), idx))
    # Rows are all numeric, including padded contact rows (pad -1 is inert).
    max_entries = max((len(s[6]) for s in slides), default=0)
    slide_rows = []
    for kind, start, end, shoot, finish, critical, entries in slides:
        row = [kind, start, end, shoot, finish, critical]
        for i in range(max_entries):
            row.extend(entries[i] if i < len(entries) else (-1, 0., 0., 0.))
        slide_rows.append(row)
    return {
        'simple': [list(x) for x in simple],
        'slides': slide_rows,
        'simple_width': 5,
        'slide_width': 6 + 4 * max_entries,
        'entry_count': max_entries,
        'overlay_threshold': float(core.OVERLAY_THRESHOLD),
        'collide_threshold': float(core.COLLIDE_THRESHOLD),
        'collide_extra_delta': float(core.COLLIDE_EXTRA_DELTA),
        'tap_on_slide_threshold': float(core.TAP_ON_SLIDE_THRESHOLD),
    }


class StaticMaskKernel:
    def __init__(self, device='cpu'):
        import torch
        self.torch = torch
        self.device = torch.device(device)
        self.fused = None
        if self.device.type == 'cuda':
            from .fused_static import FusedStaticCounts
            index=self.device.index if self.device.index is not None else torch.cuda.current_device()
            self.fused=FusedStaticCounts.available(index)
        self.backend='cuda-fused' if self.fused is not None else 'torch-'+self.device.type

    def evaluate(self, packets):
        torch = self.torch
        from .tensor_pack import numpy_columns_to_device
        packets = list(packets)
        if not packets:
            return []
        if self.fused is not None:
            return self._results(self.fused.evaluate(packets))
        # Align to batch maxima; padding values cannot satisfy any predicate.
        ns = max(len(p['simple']) for p in packets)
        nl = max(len(p['slides']) for p in packets)
        ne = max(p['entry_count'] for p in packets)
        s = np.zeros((len(packets), ns, 5), dtype=np.float64)
        l = np.zeros((len(packets), nl, 6 + 4*ne), dtype=np.float64)
        if ne:
            l[:, :, 6::4] = -1
        for b, p in enumerate(packets):
            if p['simple']:
                s[b, :len(p['simple'])] = p['simple']
            if p['slides']:
                src = np.asarray(p['slides'], dtype=np.float64).reshape(len(p['slides']), p['slide_width'])
                l[b, :len(src), :6] = src[:, :6]
                for j in range(p['entry_count']):
                    l[b, :len(src), 6+4*j:10+4*j] = src[:, 6+4*j:10+4*j]
        cols = {'simple': s, 'slides': l}
        t = numpy_columns_to_device(cols, self.device)
        simple, slides = t['simple'], t['slides']
        B, N = simple.shape[:2]; M = slides.shape[1]
        kind, pad, moment, end, note_idx = [simple[..., i] for i in range(5)]
        sk, start, send, shoot, finish, critical = [slides[..., i] for i in range(6)]
        valid_s = (torch.arange(N, device=self.device)[None, :] < torch.tensor([len(p['simple']) for p in packets],device=self.device)[:,None])
        valid_l = (torch.arange(M, device=self.device)[None, :] < torch.tensor([len(p['slides']) for p in packets],device=self.device)[:,None])
        overlap = torch.zeros((B,), dtype=torch.int64, device=self.device)
        th_batch=torch.tensor([p['overlay_threshold'] for p in packets],dtype=torch.float64,device=self.device)
        # Bounded pair tiles: no device allocation grows as N squared.
        for i0 in range(0,N,64):
            i1=min(i0+64,N)
            for j0 in range(i0,N,64):
                j1=min(j0+64,N)
                ai=torch.arange(i0,i1,device=self.device)[:,None]
                bj=torch.arange(j0,j1,device=self.device)[None,:]
                ak=kind[:,i0:i1,None]; bk=kind[:,None,j0:j1]
                ap=pad[:,i0:i1,None]; bp=pad[:,None,j0:j1]
                am=moment[:,i0:i1,None]; bm=moment[:,None,j0:j1]
                ae=end[:,i0:i1,None]; be=end[:,None,j0:j1]
                valid=(valid_s[:,i0:i1,None]&valid_s[:,None,j0:j1]&(ai<bj))
                th=th_batch[:,None,None]
                same=(ap==bp)&valid
                tt=same&(ak==0)&(bk==0)&((am-bm).abs()<=th)
                thold=same&(((ak==0)&(bk==1)&(bm-th<=am)&(am<=be+th))|
                            ((ak==1)&(bk==0)&(am-th<=bm)&(bm<=ae+th)))
                hh=same&(ak==1)&(bk==1)&(((bm-th<=am)&(am<=be+th))|((am-th<=bm)&(bm<=ae+th)))
                overlap += (tt.sum((1,2))+thold.sum((1,2))+hh.sum((1,2))).to(torch.int64)
        counts = {name: torch.zeros(B,dtype=torch.int64,device=self.device) for name in ('TapOnSlide','SlideHeadTap')}
        if N and M:
            c = torch.tensor([p['collide_threshold'] for p in packets],dtype=torch.float64,device=self.device)[:,None,None]
            extra = torch.tensor([p['collide_extra_delta'] for p in packets],dtype=torch.float64,device=self.device)[:,None,None]
            tapth = torch.tensor([p['tap_on_slide_threshold'] for p in packets],dtype=torch.float64,device=self.device)[:,None,None]
            # Track tiles bound notes x tracks x contact-area device tensors.
            for n0 in range(0,N,64):
                n1=min(n0+64,N)
                note_valid=valid_s[:,n0:n1]&(note_idx[:,n0:n1]>=0)
                sm=moment[:,n0:n1,None]; spad=pad[:,n0:n1,None]; ni=note_idx[:,n0:n1,None]
                for m0 in range(0,M,32):
                    m1=min(m0+32,M)
                    lv=valid_l[:,None,m0:m1]
                    ss=shoot[:,None,m0:m1]; sf=finish[:,None,m0:m1]; sc=critical[:,None,m0:m1]
                    st=start[:,None,m0:m1]; se=send[:,None,m0:m1]; typ=sk[:,None,m0:m1]
                    c3=c; x3=extra; t3=tapth
                    inspan=(sm>=ss)&(sm<=sf+c3)
                    base=note_valid[:,:,None]&lv&(ni>=0)&inspan
                    head=base&(ni==st)&(sm-ss>=t3)&(sm-ss<=c3)
                    counts['SlideHeadTap'] += head.sum((1,2)).to(torch.int64)
                    tail_slide=(typ==0)&(spad==se%8)&(sm>sc+c3)&(sm<=sf+x3)
                    tail_wifi=(typ==1)&((spad==se%8)|(spad==(se+1)%8)|(spad==(se-1)%8))
                    ws=torch.maximum(sc-x3,ss+t3); we=torch.maximum(sc+c3,sf+x3)
                    tail_wifi &= (sm>=ws)&(sm<=we)
                    counts['TapOnSlide'] += (base&(tail_slide|tail_wifi)).sum((1,2)).to(torch.int64)
                    if ne:
                        contacts=slides[:,m0:m1,6:].reshape(B,m1-m0,ne,4)
                        for e0 in range(0,ne,64):
                            e1=min(e0+64,ne)
                            cp=contacts[:,None,:,e0:e1,0]
                            cs=contacts[:,None,:,e0:e1,2]
                            cx=contacts[:,None,:,e0:e1,3]
                            hit=base[:,:,:,None]&(sk[:,None,m0:m1,None]==0)&(spad[:,:,:,None]==cp)&(sm[:,:,:,None]>=cs)&(sm[:,:,:,None]<=cx)
                            counts['TapOnSlide'] += hit.sum((1,2,3)).to(torch.int64)
        # One host synchronization for the entire batch of rule counts.
        rows=torch.stack((*counts.values(),overlap),dim=1).cpu().tolist()
        return self._results(rows)

    @staticmethod
    def _results(rows):
        rules=('TapOnSlide','SlideHeadTap','Overlap')
        result=[]
        for row in rows:
            types={rule:count for rule,count in zip(rules,row) if count}
            result.append(dict(passed=not types,static_count=sum(types.values()),static_types=types))
        return result
