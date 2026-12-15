"""Turn acoustic evidence into phrase goals before any donor is selected."""
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache

import numpy as np

from gesture_texture import gesture_power, texture_cost
from music_labels import Cue
from tempo_playability import recovery_seconds


def _nearest(times, at, tolerance):
    i = bisect_left(times, at)
    if i and (i == len(times) or at - times[i-1] <= times[i] - at):
        i -= 1
    if i < len(times) and abs(times[i] - at) <= tolerance:
        return i
    return None


def acoustic_groups(peaks, bpm_at):
    """Detect an accented rhythm in the music, allowing intervening quieter hits.

    Measure time from the first pulse, so a small error in one detected
    transient cannot accumulate through the phrase. No lane data is used.
    """
    times = tuple(p.seconds for p in peaks)
    candidates = []
    for i, first in enumerate(peaks):
        if first.strength < .72:
            continue
        beat = 60. / bpm_at(first.seconds)
        window = min(.044, .11 * beat)
        for name, offsets in (('3+3+2', (.75,1.5,2.)), ('pulse', (1.,2.))):
            indices = [i] + [_nearest(times,first.seconds+b*beat,window) for b in offsets]
            if None in indices or len(set(indices)) != len(indices):
                continue
            cues = [peaks[j] for j in indices]
            lead = cues[:3]
            # A quieter resolution is meaningful only if it really exists.
            if (min(c.strength for c in lead)<.70 or sum(c.strength for c in lead)<2.39
                    or sum('ensemble_hit' in c.tags or 'transient' in c.tags for c in lead)<2
                    or cues[-1].strength<.45):
                continue
            if name == '3+3+2' and cues[-1].drum<.48 and 'transient' not in cues[-1].tags:
                continue
            quality = sum(c.strength for c in lead)/3 + (.15 if name=='3+3+2' else 0.)
            candidates.append((quality,name,indices))
    used = set()
    groups = []
    for _,name,indices in sorted(candidates,key=lambda x:-x[0]):
        if any(i in used for i in indices):
            continue
        used.update(indices)
        groups.append((name,tuple(times[i] for i in indices)))
    return sorted(groups,key=lambda x:x[1][0])


@dataclass(frozen=True)
class Goal:
    cue: Cue
    section: str
    rapid: bool
    group: str | None
    target: float
    guidance: tuple[str, ...] = ()
    guided_accent: bool = False

    def describe(self):
        return dict(self.cue.describe(),section=self.section,rapid=self.rapid,
                    group=self.group,target=round(self.target,3),guidance=list(self.guidance),
                    guided_accent=self.guided_accent)


class MusicPlan:
    """A per-song plan. A fixed clock contributes only seconds and BPM."""
    def __init__(self, timeline, segments, sections, level, guidance=()):
        self.timeline = timeline
        self.dual = None
        self.segments = segments
        self.sections = sections
        self.limit = recovery_seconds(level)+1e-6
        # The loader has validated these intervals. Index each intent once,
        # so matching a dense candidate grid does not rescan the entire file.
        self.guidance = tuple(dict(item) for item in guidance)
        self._windows = {}
        for item in self.guidance:
            left,right = self._windows.setdefault(item['intent'],([],[]))
            left.append(item['start'])
            right.append(item['end'])
        for left,right in self._windows.values():
            left.sort()
            right.sort()
        starts = [s['start_seconds'] for s in segments]
        def bpm_at(t):
            return float(segments[max(0,bisect_right(starts,t)-1)]['bpm'])
        self.groups = acoustic_groups(timeline.landmarks,bpm_at)
        self._ordered_groups = sorted(self.groups,key=lambda g:g[0]!='3+3+2')
        self.group_by_time = {t:name for name,ts in self.groups for t in ts}
        self.group_times = sorted(self.group_by_time)
        # Retain the raw acoustic groups even when a user asks for a softer
        # response. A requested accent must still have a real, audible peak.
        self.accent_times = tuple(c.seconds for c in timeline.landmarks
                                  if c.strength>=.45 and 'accent' in self._intents(c.seconds))
        self._accent_peaks = frozenset(self.accent_times)
        self.bind_clocks()
        self.for_grid = lru_cache(maxsize=2048)(self._for_grid)
        self.priorities = []
        self.phrasing = {}
        for s in segments:
            left,right = s['start_seconds'],s['end_seconds']
            peaks = [c for c in timeline.landmarks if left<=c.seconds<right]
            focus = tuple(c.seconds for c in peaks if 'soften' not in self._intents(c.seconds)
                          and (c.seconds in self.group_by_time or c.seconds in self._accent_peaks
                               or (c.strength>=.88 and 'ensemble_hit' in c.tags)))
            self.priorities.append(focus)
            # Reduce pressure to place Touch in short, loud percussive spans.
            # No change to total attacks, the EACH target or acceptance bounds.
            held = sum(c.sustain>=.62 for c in peaks)
            drums = sum(c.drum>=.70 for c in peaks)
            strength = min(1.,len(focus)/3.) if peaks and drums>=len(peaks)*.45 else 0.
            space = min(1.,held/max(1,.45*len(peaks)))
            self.phrasing[left] = (strength,space)

    def bind_model(self,dual,updates):
        self.dual = dual
        self.model_updates = updates
        self.for_grid.cache_clear()
        self.bind_clocks()

    def _intents(self,seconds):
        if not self._windows:
            return ()
        # Remove arithmetic noise from converting fractional beats to seconds
        # at an exact boundary. Adjacent instructions are left-closed.
        t = round(seconds,9)
        return tuple(intent for intent,(left,right) in self._windows.items()
                     if bisect_right(left,t)>bisect_right(right,t))

    def target(self,original,start):
        if self.dual is not None:
            # Already fused into the trained bar predictions.
            return original
        pressure,space = self.phrasing.get(start,(0.,0.))
        if not pressure:
            return original
        adjusted = original.copy()
        adjusted[4] *= 1.-.65*pressure*(1.-space)
        adjusted[8] = min(1.,max(0.,adjusted[8])+.025*pressure)
        return adjusted

    def when_evidence(self):
        """Boost real peaks before WHEN selection. Keep the audit signal intact."""
        evidence = self.timeline.onsets.copy()
        for cue in self.timeline.landmarks:
            t = cue.seconds
            i = round(t*self.timeline.rate)
            if 'soften' in self._intents(t):
                continue
            if self.dual is not None and evidence[i]>0. and cue.strength>=.35:
                evidence[i] = min(1.,evidence[i]*(1.+.16*self.dual.at(t,acoustic=True)))
            if t in self.group_by_time or 'ensemble_hit' in cue.tags:
                evidence[i] = max(evidence[i],cue.strength,.88 if t in self.group_by_time else 0.)
            if t in self._accent_peaks and evidence[i]>0.:
                evidence[i] = min(1.,max(.94,evidence[i]+.12))
        # Attacks can occupy several adjacent frames. Attenuating the whole
        # interval avoids moving a softened peak to its immediate neighbour.
        if 'soften' in self._windows:
            frames = np.arange(len(evidence))/self.timeline.rate
            left,right = self._windows['soften']
            active = np.searchsorted(left,frames,'right')>np.searchsorted(right,frames,'right')
            evidence[active] *= .45
        return evidence

    def bind_clocks(self):
        """Bind Fit immediately, or bind a frozen Audio grid once it is known."""
        self.fixed = {}
        clocks = {}
        for i,s in enumerate(self.segments):
            if 'source_events' in s:
                clocks[i] = tuple(float(Fraction(e['start'])) for e in s['source_events'])
            elif 'when_beats' in s:
                clocks[i] = self._times(i,s['when_beats'])
        # Neighbouring phrases matter for rapid entrances and exits.
        all_times = tuple(t for ts in clocks.values() for t in ts)
        goals = self._goals(all_times)
        offset = 0
        for i,ts in clocks.items():
            self.fixed[i] = goals[offset:offset+len(ts)]
            offset += len(ts)

    def _times(self,index,beats):
        s = self.segments[index]
        period = 60./float(s['bpm'])
        return tuple(s['start_seconds']+float(Fraction(b))*period for b in beats)

    def _goals(self,times):
        goals = []
        for j,t in enumerate(times):
            cue = self.timeline.cue(t)
            rapid = bool((j and t-times[j-1]<=self.limit) or
                         (j+1<len(times) and times[j+1]-t<=self.limit))
            role = next((s['label'] for s in self.sections
                         if s['start_seconds']<=t<s['end_seconds']),'unknown')
            k = _nearest(self.group_times,t,.038)
            group = self.group_by_time[self.group_times[k]] if k is not None and cue.strength>=.40 else None
            target = cue.strength
            if self.dual is not None and not rapid and not group and target>=.35:
                target = min(1.,target+.065*self.dual.at(t))
            if group:
                target = max(target,.95 if group=='3+3+2' else .88)
            elif role=='chorus' and 'ensemble_hit' in cue.tags:
                target = min(1.,target+.06)
            guidance = self._intents(t)
            guided_accent = False
            if 'soften' in guidance:
                target = .45*cue.strength
            elif ('accent' in guidance and not rapid and cue.strength>=.40
                  and _nearest(self.accent_times,t,.038) is not None):
                guided_accent = True
                target = min(1.,max(.94,target+.12))
            if rapid:
                target = min(.58,target)
            goals.append(Goal(cue,role,rapid,group,target,guidance,guided_accent))
        return tuple(goals)

    def _for_grid(self,index,beats):
        return self._goals(self._times(index,beats))

    def goals(self,index,events):
        if index in self.fixed:
            return self.fixed[index]
        return self.for_grid(index,tuple(e['beat'] for e in events))

    def labels(self,mode,digest):
        info = self.timeline.report()
        if self.dual is not None:
            info['dual_stream'] = self.dual.report(self.model_updates)
        # Landmark groups are derived from the audio even without a Fit file.
        info.update(mode=mode,audio_sha256=digest,sections=self.sections,
                    guidance=[dict(item) for item in self.guidance],
                    groups=[dict(kind=name,seconds=[round(t,6) for t in ts]) for name,ts in self.groups],
                    anchors=[g.describe() for goals in self.fixed.values() for g in goals])
        for item,peak in zip(info['landmarks'],self.timeline.landmarks):
            item['group'] = self.group_by_time.get(peak.seconds)
            item['guidance'] = list(self._intents(peak.seconds))
            item['section'] = next((s['label'] for s in self.sections
                                    if s['start_seconds']<=peak.seconds<s['end_seconds']),'unknown')
        return info

    def reserve(self,index,rows,ordered):
        """Keep existing expressive configurations in the early retrieval pool."""
        focus = [j for j,g in enumerate(self.fixed.get(index,())) if g.target>=.86]
        if not focus:
            return []
        def rank(pair):
            order,k = pair
            events = rows[k]['events']
            coverage = sum(gesture_power(events[j]['objects']) for j in focus)
            return .002*order - coverage/len(focus)
        return [k for _,k in sorted(enumerate(ordered[:384]),key=rank)[:8]]

    def _mirror_credit(self,index,row,goals):
        # Only rank answers that the memory/dialogue planner has proposed.
        # A global reflection of a donor is not a musical answer.
        callback = row.get('bar_return')
        if callback and callback.get('placement')=='left_right':
            answer = goals[:callback.get('attacks',len(goals))]
        elif row.get('abac_style')=='echo_mirror':
            segment = self.segments[index]
            if 'source_events' in segment and 'begin_beat' in segment:
                begin = Fraction(segment['begin_beat'])
                beats = (Fraction(e['beat'])-begin for e in segment['source_events'])
            else:
                beats = (Fraction(e['beat']) for e in row['events'])
            answer = (g for g,b in zip(goals,beats) if 4<=b<6)
        else:
            return 0.
        return .55 if any('mirror' in g.guidance and 'quiet' not in g.cue.tags for g in answer) else 0.

    def cost(self,index,row):
        events = row['events']
        goals = self.goals(index,events)
        times = tuple(g.cue.seconds for g in goals)
        chorus = any(g.section=='chorus' for g in goals)
        cost = texture_cost(events,times,tuple(g.target for g in goals),
                            tuple(g.cue.sustain for g in goals),chorus)
        missed = excess = preference = 0.
        for event,g in zip(events,goals):
            power = gesture_power(event['objects'])
            if 'soften' in g.guidance:
                excess += .95*max(0.,power-.30)
            elif g.guided_accent:
                missed += 1.25*max(0.,.94-power)
            elif g.group and not g.rapid:
                missed += max(0.,.86-power)
            elif power==1. and g.cue.strength<.50 and not g.group:
                excess += .55
            if 'no_touch' in g.guidance and any(t[0] in 'ABCDE' for t in event['objects']):
                preference += 1.25
            if ('sustain' in g.guidance and not g.rapid and 'quiet' not in g.cue.tags
                    and not any('[' in t for t in event['objects'])):
                preference += .40+.35*g.cue.sustain
        if 'mirror' in self._windows:
            cost -= self._mirror_credit(index,row,goals)
        if index not in self.fixed:
            if self.dual is not None:
                # Relative likelihood over the 16 learned cells, bounded and
                # only for positions that have real acoustic support.
                supported = [self.dual.at(g.cue.seconds) for g in goals
                             if g.cue.strength>=.35 and 'soften' not in g.guidance]
                cost -= .55*sum(supported)/max(1,len(goals))
            # Free Audio chooses rhythm as well as articulation. Don't let
            # skipping a strong attack beat a real, if understated, response.
            missed += sum(.95 for t in self.priorities[index] if _nearest(times,t,.04) is None)
        return cost + min(3.5,missed*(1.25 if chorus else 1.)) + min(1.65,excess) + min(2.8,preference)

    def report(self,path):
        strong = answered = skipped = 0
        details = []
        performed = tuple(g.cue.seconds for i,row in enumerate(path) if row
                          for g in self.goals(i,row['events']))
        for index,row in enumerate(path):
            events = row['events'] if row else []
            goals = self.goals(index,events)
            if index not in self.fixed:
                for t in self.priorities[index]:
                    if _nearest(performed,t,.04) is None:
                        strong += 1
                        skipped += 1
                        details.append(dict(seconds=round(t,6),group=self.group_by_time.get(t),
                                            target=None,power=None,answered=False))
            for event,g in zip(events,goals):
                if g.target<.80:
                    continue
                power = gesture_power(event['objects'])
                strong += 1
                answered += int(power>=.60)
                details.append(dict(seconds=round(g.cue.seconds,6),group=g.group,
                                    target=round(g.target,3),power=power,answered=power>=.60))
        return dict(policy='music-phrasing-v1',strong=strong,answered=answered,
                    missed=strong-answered,skipped=skipped,details=sorted(details,key=lambda d:d['seconds']))

    def _accent_options(self,times,goals):
        """Prefer requested groups, then one requested peak, then automatic groups."""
        automatic = []
        for kind,group in self._ordered_groups:
            # A partial or rapid match is never enough to infer a group.
            if not times or group[0]<times[0]-.038 or group[-1]>times[-1]+.038:
                continue
            targets = [_nearest(times,t,.038) for t in group]
            if any(j is None or goals[j].rapid or goals[j].group!=kind for j in targets):
                continue
            targets = [j for j in targets if 'soften' not in goals[j].guidance]
            if not targets:
                continue
            marked = [j for j in targets if goals[j].guided_accent]
            if kind=='pulse':
                targets = [max(marked or targets,key=lambda j:goals[j].cue.strength)]
            if marked or not self.accent_times:
                yield kind,targets
            else:
                automatic.append((kind,targets))
        if self.accent_times:
            # Only an explicit request may promote an isolated peak. Keep
            # the complete attack clock and never turn a chord into two BREAKs.
            single = [j for j,g in enumerate(goals) if g.group is None and g.guided_accent]
            if single:
                yield 'accent',[max(single,key=lambda j:goals[j].cue.strength)]
        yield from automatic

    def alternatives(self,index,choices,composer,banned):
        """Offer bounded pre-audit articulations for strongly supported groups.

        Change only plain outer TAP heads. Preserve hands, motion, simultaneity,
        durations, donor identity and the unchanged original alternative.
        """
        if not self.priorities[index]:
            return choices
        from mct_v4_core import metrics
        from mct_game_versions import phrase_supported
        from phrase_dialogue import _risk_delta, is_fallback_mirror
        from when_what_where import geometry_key
        guard = composer.tempo_guard
        version = getattr(composer,'game_version',None)
        added = []
        seen = set()
        for score,row in sorted(choices,key=lambda item:item[0]):
            if (is_fallback_mirror(row) or any(row.get(key) for key in
                    ('music_accent','abac_style','donor_blocks','tap_route','touch_sweep','bar_return'))):
                continue
            events = row['events']
            goals = self.goals(index,events)
            times = tuple(g.cue.seconds for g in goals)
            if any(gesture_power(e['objects'])==1. for e in events):
                continue
            for kind,targets in self._accent_options(times,goals):
                if kind=='accent' and len(events[targets[0]]['objects'])!=1:
                    continue
                if any(any(len(t)!=1 or t not in '12345678' for t in events[j]['objects'])
                       for j in targets):
                    continue
                if sum(len(events[j]['objects']) for j in targets)>4:
                    continue
                identity = f"accent:{row['id']}:" + '-'.join(map(str,targets))
                if identity in banned or identity in seen:
                    continue
                revised = list(events)
                for j in targets:
                    revised[j] = dict(events[j],objects=[t+'b' for t in events[j]['objects']])
                variant = dict(row,id=identity,source_id=row.get('source_id',row['id']),
                               events=revised,music_accent=dict(group=kind,indices=targets),
                               where_geometry=geometry_key(revised))
                if (not guard.fits(index,variant,self.segments[index]['bpm']) or
                        (version is not None and not phrase_supported(revised,version))):
                    continue
                stats = metrics(revised,row['beats'])
                variant.update(stats=stats,y=np.asarray(stats['vector'],dtype=np.float32))
                seen.add(identity)
                added.append((score,row,variant))
                break
            if len(added)>=8:
                break
        if not added:
            return choices
        risks = _risk_delta(composer,[(row,v) for _,row,v in added])
        # Geometry and total contacts never change. The complete alternatives
        # still enter the normal hand ranking, budget, strain and audit paths.
        return choices + [(score+.20+max(0.,float(risk)),v)
                          for (score,_,v),risk in zip(added,risks)]
