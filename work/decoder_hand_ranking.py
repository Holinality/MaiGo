"""Bounded decoder preference probe for complete, same-clock phrase candidates."""
from bisect import bisect_left
from collections import defaultdict
from fractions import Fraction
import re

import numpy as np
import torch

from chart_schema_v2 import chart_body, metadata_vector
from chart_schema_v3 import ALPHABET, BOS, encode
from dataset_v2 import HOP, SR
from mct_v4_core import adapt_object, render_chart
from training_hand_flow import _timed_contacts, annotate_reach_pairs
from when_what_where import intent_sequence


_CONTROL = re.compile(r'^(?:(?:\([^)]*\)|\{[^}]*\}))*')
_DURATION = re.compile(r'\[([^\]]*)\]')
_FIRST_KEY = ALPHABET.index('1') + 3
_MAX_WINDOWS = 4
_MAX_SCANS = 24
_MAX_CHOICES = 8
_MAX_PREFIX = 512
_MAX_PHRASE = 4096
_COST_WINDOW = .24
_MIN_CONFIDENCE = .35
_COST_RANGE = .08


class DecoderHandRanking:
    def __init__(self, model, audio, common, device, level, difficulty, source_cells):
        self.model = model
        self.audio = audio
        self.common = common
        self.device = device
        self.level = level
        self.difficulty = difficulty
        self.source_cells = source_cells
        self.source_times = [float(Fraction(cell['start'])) for cell in source_cells or ()]
        self.cache = {}
        self.scans = 0
        self.windows = 0
        self.comparisons = 0
        self.reranked = 0
        self.out_of_memory = False

    def _phrase(self, row, start, end, bpm, fixed_beats):
        events = row['events']
        if self.source_cells is not None:
            left = bisect_left(self.source_times, start - 1e-9)
            right = bisect_left(self.source_times, end - 1e-9)
            cells = self.source_cells[left:right]
            if not cells or sum(bool(cell['objects']) for cell in cells) != len(events):
                return None
            notes = iter(events)
            normalized = []
            body = [cells[0]['controls']]
            for cell in cells:
                controls = _CONTROL.match(cell['text'])[0]
                if cell['objects']:
                    event = next(notes)
                    objects = [adapt_object(token,event['bpm'],cell['bpm']) for token in event['objects']]
                    normalized.append(dict(objects=objects,bpm=cell['bpm']))
                    body.append(controls + '/'.join(objects) + ',')
                else:
                    body.append(controls + ',')
            return ''.join(body) + 'E', Fraction(cells[0]['start']), normalized

        beats = fixed_beats if fixed_beats is not None else [event['beat'] for event in events]
        if len(beats) != len(events):
            return None
        normalized = [
            dict(beat=str(beat), bpm=bpm, objects=[adapt_object(token,event['bpm'],bpm)
                                                  for token in event['objects']])
            for beat,event in zip(beats,events)
        ]
        # The terminal rest does not participate in any probed prefix.
        source = render_chart(normalized,bpm,0,5,self.level)
        return chart_body(source,5).strip(), Fraction(str(start)), normalized

    def _margins(self, start, end, bpm, probes):
        left = max(0, int((start - 2) * SR / HOP))
        right = min(len(self.audio), int((end + 2) * SR / HOP) + 1)
        sample = self.audio[left:right]
        if len(sample) < 4:
            return None
        duration = len(self.audio) * HOP / SR
        metadata = dict(bpm=bpm, level=self.level, difficulty=self.difficulty)
        inputs = dict(self.common,
                      audio=torch.as_tensor(sample[None], device=self.device),
                      audio_lengths=torch.tensor([len(sample)], device=self.device),
                      metadata=torch.tensor([metadata_vector(metadata, max(0., start) / duration)],
                                            device=self.device))
        if hasattr(self.model,'mert_window'):
            local, global_features = self.model.mert_window(start, end)
            inputs.update(self.model.mert_bar_inputs(self.common['bar_audio'].shape[1]),
                          mert_audio=torch.as_tensor(local[None], device=self.device),
                          mert_lengths=torch.tensor([len(local)], device=self.device),
                          global_mert=torch.as_tensor(global_features[None], device=self.device),
                          global_mert_lengths=torch.tensor([len(global_features)], device=self.device))
        self.model.set_phrase_context(dict(start=str(start), bpm=bpm), [])
        prefixes = [[BOS, *encode(text[:position])[:-1]] for text,position,_ in probes]
        previous = torch.zeros(len(prefixes), max(map(len,prefixes)), device=self.device, dtype=torch.long)
        for index,tokens in enumerate(prefixes):
            previous[index,:len(tokens)] = torch.as_tensor(tokens,device=self.device)
        with torch.inference_mode():
            memory, padding, *_ = self.model.encode_context(**inputs)
            logits = self.model.decode_events(memory.expand(len(probes),-1,-1),
                                              padding.expand(len(probes),-1),
                                              {'token':previous},previous.eq(0))['token']
            scores = []
            for index,(_,position,pairs) in enumerate(probes):
                values = logits[index,position].float()
                authored = values[_FIRST_KEY + pairs[0].authored - 1]
                alternatives = torch.stack([values[_FIRST_KEY+pair.alternative-1] for pair in pairs])
                weights = values.new_tensor([pair.extra_sectors for pair in pairs])
                scores.append(authored-(alternatives*weights).sum()/weights.sum())
            margins = torch.stack(scores).cpu().numpy()
        return margins if np.isfinite(margins).all() else None

    def rank(self, choices, start, end, bpm, fixed_beats=None):
        if len(choices) < 2:
            return choices
        ordered = sorted(choices, key=lambda item:item[0])[:_MAX_CHOICES]
        limit = ordered[0][0] + _COST_WINDOW
        geometry = tuple((score,row['id'],tuple((event['beat'],event['bpm'],tuple(event['objects']))
                                               for event in row['events'])) for score,row in ordered)
        key = start,end,bpm,tuple(fixed_beats) if fixed_beats is not None else (),geometry
        if key in self.cache:
            adjustments = self.cache[key]
        else:
            if self.out_of_memory or self.windows >= _MAX_WINDOWS or self.scans >= _MAX_SCANS:
                return choices
            self.scans += 1
            adjustments = self._score_choices(ordered, limit, start, end, bpm, fixed_beats)
            self.cache[key] = adjustments
        if not adjustments:
            return choices
        return sorted(((score+adjustments.get(row['id'],0.),row) for score,row in choices),
                      key=lambda item:item[0])

    def _score_choices(self, ordered, limit, start, end, bpm, fixed_beats):
        groups = defaultdict(list)
        for score,row in ordered:
            if score > limit or not row['events']:
                continue
            try:
                phrase = self._phrase(row,start,end,bpm,fixed_beats)
                if phrase is None:
                    continue
                text, first, events = phrase
                if len(text) > _MAX_PHRASE:
                    continue
                cells = list(_timed_contacts(text,first))
                clock = tuple(when for when,_ in cells)
                durations = tuple(tuple(sorted(tuple(_DURATION.findall(token)) for token in event['objects']))
                                  for event in events)
                group = clock,intent_sequence(events),durations
                now_by_position = {pos:when for when,notes in cells for _,_,_,pos in notes}
                sample = dict(chart='candidate',difficulty=5,start=str(first),end=str(end),text=text)
                annotate_reach_pairs([sample])
            except (ValueError, ZeroDivisionError):
                continue
            pairs_at_time = defaultdict(list)
            for pair in sample['hand_reach_pairs']:
                if pair.position < _MAX_PREFIX:
                    pairs_at_time[now_by_position[pair.position]].append(pair)
            item = row['id'],text,pairs_at_time
            groups[group].append(item)
        for candidates in groups.values():
            if len(candidates) < 2:
                continue
            support = defaultdict(list)
            for row_id,text,options in candidates:
                for when,pairs in options.items():
                    support[when].append((row_id,text,pairs))
            matched = max(support.values(), key=len, default=[])
            if len(matched) < 2:
                continue
            self.windows += 1
            self.comparisons += len(matched)
            probes = [(text,pairs[0].position,pairs) for _,text,pairs in matched]
            try:
                margins = self._margins(start,end,bpm,probes)
            except torch.cuda.OutOfMemoryError:
                # The optional probe cannot prevent a legacy pass on small GPUs.
                self.out_of_memory = True
                return {}
            if margins is None or max(margins) < _MIN_CONFIDENCE or np.ptp(margins) < _MIN_CONFIDENCE:
                return {}
            center = float(np.median(margins))
            self.reranked += 1
            return {row_id:float(-_COST_RANGE*np.clip(value-center,-1,1))
                    for (row_id,_,_),value in zip(matched,margins)}
        return {}

    def report(self):
        return dict(policy='bounded_same_clock_decoder_hand_reach_v1', windows=self.windows, shortlists=self.scans,
                    candidates_compared=self.comparisons, reranked_windows=self.reranked,
                    stopped_for_gpu_memory=self.out_of_memory)
