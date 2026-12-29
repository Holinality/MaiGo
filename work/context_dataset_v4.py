"""Source-verified V4 contextual dataset over a complete compatible cache.

The cache must carry the required semantic and bar-audio schema; it is never
silently upgraded from an older V3 cache during training.
"""
from collections import defaultdict
from fractions import Fraction
import hashlib
import json
import math
import numpy as np
import random
from pathlib import Path
import torch
from torch.utils.data import Sampler
from train_syntax_v3 import SyntaxDataset, collate as syntax_collate
from chart_catalog import eligible
from structure_analyzer_v041 import ANALYZER

class ContextDataset(SyntaxDataset):
    def __init__(self, cache, split, audit_file,bar_audio_schema=None,reference_policy='verified-only-v1',learning_profile='audio-context-v1',geometry_policy='unaugmented-v1',causal_prefix_policy='off'):
        super().__init__(Path(cache), split, load_index=False)
        schema=self.schema
        if schema.get('semantic_structure')!=ANALYZER:
            raise ValueError('该缓存没有 0.4.1 真实歌曲结构标签，必须重新切片；禁止把旧缓存用于新 Transformer')
        if bar_audio_schema and schema.get('bar_audio_schema','bar-mean80-v1')!=bar_audio_schema:
            raise ValueError('小节音频特征版本不匹配；0.4.3 必须使用多尺度缓存，旧检查点只能使用旧缓存')
        self.split=split
        from chart_geometry_v4 import GEOMETRY_POLICY,V1_GEOMETRY,LEGACY_GEOMETRY
        if geometry_policy not in (GEOMETRY_POLICY,V1_GEOMETRY,LEGACY_GEOMETRY):raise ValueError('Unknown D8 policy')
        self.geometry_policy=geometry_policy;self.epoch=0
        from reference_context_v4 import LEGACY_POLICY, COMMUNITY_POLICIES, has_touch_notes, chart_key_resolver
        if reference_policy not in (LEGACY_POLICY, *COMMUNITY_POLICIES):
            raise ValueError('未知参考片段策略')
        self.reference_policy=reference_policy
        from learning_profile_v4 import validate_profile,ENHANCED_PROFILE
        self.learning_profile=validate_profile(learning_profile)
        from training_schedule import CAUSAL_SUFFIX_POLICY
        if causal_prefix_policy not in ('off', CAUSAL_SUFFIX_POLICY):
            raise ValueError('Unknown causal target-prefix policy')
        self.causal_prefix_policy=causal_prefix_policy
        self.causal_prefix_windows=0
        self.sustain_active_windows=0;self.sustain_truncated_actions=0
        audit=json.loads(Path(audit_file).read_text(encoding='utf-8'))
        normalized_sections = {}
        annotated = audit.get('section_annotations', {})
        resolve_chart = chart_key_resolver()
        labeled={(resolve_chart(r['chart']),r['difficulty']):r
                 for r in audit['charts'] if r['status'] in ('verified','weak')}
        self.records=[]; self.references=defaultdict(list); self._reference_cache={}; groups=defaultdict(list)
        # A held-out song stays excluded from training feedback even if the
        # export used a different folder, chart difficulty, or generation mode.
        self.held_out_audio = set()
        with (self.cache/'index.jsonl').open(encoding='utf-8') as stream:
            for line in stream:
                r=json.loads(line)
                if r['split']!='train' and r.get('audio_sha256'):
                    self.held_out_audio.add(r['audio_sha256'])
                chart_key = resolve_chart(r['chart'])
                match=labeled.get((chart_key,r['difficulty']))
                if match is None:
                    continue
                if chart_key in annotated and chart_key not in normalized_sections:
                    from dataset_v2 import SR, HOP
                    from section_labels_v043 import normalize
                    try:
                        normalized_sections[chart_key] = normalize(
                            annotated[chart_key]['segments'], r['audio_frames'] * HOP / SR)
                    except ValueError as exc:
                        raise ValueError(f"{r['chart']} 的段落标注无效：{exc}") from exc
                r=dict(r,level=match['constant'],chart_type=match['chart_type'],catalog=match)
                if chart_key in normalized_sections:
                    r['manual_sections'] = normalized_sections[chart_key]
                elif r.get('manual_structure'):
                    raise ValueError(f"{r['chart']} 的人工段落标注已移除。重新切片可恢复自动标注。")
                if r['split']==split and (split!='train' or match.get('quality_weight',1)>0):
                    self.records.append(r)
                    groups[(r['chart'],r['difficulty'])].append(r)
                if r['split']=='train' and match.get('quality_weight',1)>0 and (match['status']=='verified' or reference_policy in COMMUNITY_POLICIES):
                    r['has_touch']=has_touch_notes(r['tokens'], reference_policy)
                    self.references[(r['chart_type'],r['difficulty'],round(r['level']*10))].append(r)
        for rows in groups.values():
            rows.sort(key=lambda r:Fraction(r['start']))
            # Previous window must end BEFORE target, never overlap target notes.
            end_sorted=sorted(rows,key=lambda r:Fraction(r['end']))
            cursor=0; prior=None
            for r in rows:
                while cursor<len(end_sorted) and Fraction(end_sorted[cursor]['end'])<=Fraction(r['start']):
                    prior=end_sorted[cursor];cursor+=1
                r['prior_tokens']=prior['tokens'] if prior is not None else []
            if self.learning_profile==ENHANCED_PROFILE:
                from chart_schema_v2 import read_text
                from chart_schema_v3 import parse_chart
                from sustain_context_v4 import build_actions,state_at
                text=read_text(Path(rows[0]['chart']))
                expected=hashlib.sha256((str(Path(rows[0]['chart']).resolve())+str(rows[0]['difficulty'])+text).encode('utf-8')).hexdigest()
                if any(Path(r['plan_file']).name.split('.',1)[0]!=expected for r in rows):
                    raise ValueError('原谱已改变，无法从当前缓存核对长音状态：'+rows[0]['chart'])
                actions=build_actions(parse_chart(text,rows[0]['difficulty']))
                for r in rows:
                    state,length,truncated=state_at(actions,r['start'])
                    r.update(sustain_state=state,sustain_length=length)
                    self.sustain_active_windows+=length>0;self.sustain_truncated_actions+=truncated

    @staticmethod
    def tempo_bin(bpm):
        # Semitone-like log buckets preserve proportional tempo differences.
        return max(-16,min(20,round(12*math.log2(float(bpm)/120))))

    def sample_weights(self):
        """Legacy replacement weights, retained only for exact old resumes."""
        by_bin=defaultdict(set);per_song=defaultdict(int)
        for r in self.records:
            key=(self.tempo_bin(r['bpm']),r['audio_sha256'])
            by_bin[key[0]].add(key[1]);per_song[key]+=1
        return [1/(len(by_bin[self.tempo_bin(r['bpm'])])*per_song[(self.tempo_bin(r['bpm']),r['audio_sha256'])])
                for r in self.records]

    def prepare_hand_flow(self):
        from training_hand_flow import annotate_windows
        annotate_windows(self.records)

    def prepare_hand_reach(self, *, tempo=False):
        from training_hand_flow import annotate_reach_pairs
        annotate_reach_pairs(self.records,check_source_gaps=True,tempo=tempo)
        pairs=[record['hand_reach_pairs'] for record in self.records]
        info=dict(windows=sum(bool(row) for row in pairs),pairs=sum(map(len,pairs)),
                  cross_window_pairs=sum(pair.prior_tokens>0 for row in pairs for pair in row))
        if tempo:
            examples=[r['tempo_examples'] for r in self.records]
            info.update(tempo_windows=sum(map(bool,examples)), tempo_examples=sum(map(len,examples)),
                        tempo_chord_choices=sum(c=='/' for row in examples for _,c,_,_ in row))
        return info

    def prepare_score_training(self, feedback_root=None, feedback=None, *, score_cache=None,
                               progress=None, legacy_hand_flow=False):
        from quality_score_training import annotate_source_windows, collect_generation_feedback
        if self.split != 'train':
            return dict(windows=0, reason='validation remains unweighted')
        if feedback is None and feedback_root is not None:
            feedback = collect_generation_feedback(feedback_root)
        self.score_training = annotate_source_windows(self.records, self.cache, feedback,
                                                      score_cache=score_cache, progress=progress,
                                                      legacy_hand_flow=legacy_hand_flow)
        return self.score_training

    def prepare_fixed_clock(self):
        from chart_schema_v2 import read_text
        from chart_schema_v3 import parse_chart
        from training_fixed_clock import annotate

        groups = defaultdict(list)
        for row in self.records:
            groups[row['chart'], row['difficulty']].append(row)
        negatives = skipped = 0
        for (chart, difficulty), rows in groups.items():
            path = Path(chart)
            text = read_text(path)
            signature = hashlib.sha256((str(path.resolve()) + str(difficulty) + text).encode()).hexdigest()
            if any(Path(r['plan_file']).name.split('.', 1)[0] != signature for r in rows):
                raise ValueError('原谱已改变，无法核对固定采音的触键位置：' + chart)
            added, unsupported = annotate(parse_chart(text, difficulty), rows)
            negatives += added
            skipped += unsupported
        return dict(negatives=negatives, skipped_charts=skipped)

    def reference(self, r):
        # Pools are fixed after dataset construction. Cache both hits and misses
        # per worker for the lifetime of this dataset, including community DX.
        cache = getattr(self, '_reference_cache', None)
        if cache is None:
            return self._select_reference(r)
        key = (r['audio_sha256'], r['start'], r['chart_type'], r['difficulty'],
               r['level'], r.get('bpm'), self.reference_policy)
        if key not in cache:
            cache[key] = self._select_reference(r)
        return cache[key]

    def _select_reference(self, r):
        from reference_context_v4 import COMMUNITY_POLICIES, choose_reference
        if getattr(self,'reference_policy','verified-only-v1') in COMMUNITY_POLICIES:
            center=round(r['level']*10)
            kinds=('standard','dx','unknown') if r['chart_type']=='unknown' else (r['chart_type'],'unknown')
            pool=[candidate for kind in kinds for value in range(center-4,center+5)
                  for candidate in self.references.get((kind,r['difficulty'],value),[])]
            return choose_reference(pool,r)
        if r['chart_type']=='unknown':return None
        center=round(r['level']*10)
        keys=[(r['chart_type'],r['difficulty'],v) for v in range(center-4,center+5)]
        # Stable, diverse choices; not a learned retriever and not a quality claim.
        seed=int.from_bytes(hashlib.sha256((r['audio_sha256']+r['start']).encode()).digest()[:8],'little')
        eligible_refs=[]
        for k in range(len(keys)):
            pool=self.references.get(keys[(seed+k)%len(keys)],[])
            for j in range(len(pool)):
                candidate=pool[(seed+j)%len(pool)]
                if candidate['audio_sha256']!=r['audio_sha256'] and eligible(
                        candidate['catalog'],chart_type=r['chart_type'],constant=r['level']):
                    if r.get('bpm') and candidate.get('bpm'):
                        distance=abs(math.log2(max(1.,float(candidate['bpm']))/max(1.,float(r['bpm']))))
                        if distance>math.log2(1.5):continue
                    else:distance=0.
                    eligible_refs.append((distance,k,candidate))
                    break
        return min(eligible_refs,key=lambda item:(item[0],item[1]))[2] if eligible_refs else None

    def __getitem__(self, index):
        item=super().__getitem__(index)
        r=self.records[index];reference=self.reference(r)
        sections = r.get('manual_sections')
        if sections:
            from structure_analyzer_v041 import align
            item['section_roles'] = align(sections, item['bar_times'])
        from training_schedule import CAUSAL_SUFFIX_POLICY, causal_target_prefix, context_input_dropout
        # Cap context only; training targets remain untruncated.
        item.update(chart_type={'standard':0,'dx':1,'unknown':2}[r['chart_type']],
                    prior_phrase=r['prior_tokens'],
                    reference_phrase=reference['tokens'] if reference is not None else [])
        item['quality_weight']=(min(4., float(r['catalog'].get('quality_weight',1)) *
                                   float(r.get('score_weight',1.))) if self.split=='train' else 1.)
        if 'sustain_state' in r:
            item.update(sustain_state=r['sustain_state'],sustain_length=r['sustain_length'])
        if 'hand_reach_pairs' in r:
            item['hand_reach_pairs']=r['hand_reach_pairs']
        if 'tempo_examples' in r:
            item['tempo_examples']=r['tempo_examples']
        from chart_geometry_v4 import GEOMETRY_POLICY,V1_GEOMETRY,augment_item
        digest=hashlib.sha256(f"{r['audio_sha256']}:{r['difficulty']}:{r['start']}:{self.epoch}".encode()).digest()
        if self.split=='train' and self.geometry_policy in (GEOMETRY_POLICY,V1_GEOMETRY):
            # Reproducible across workers and skipped-batch exact resumes.
            # Half original; 3/8 rotations; 1/8 reflections. Never augment held-out songs.
            choice=digest[0]%8
            if choice>=4:item=augment_item(item,digest[1]%8,choice==7,policy=self.geometry_policy)
        # Transform full context BEFORE cropping; a cropped prefix may begin
        # inside a duration bracket, which must never be mistaken for a key.
        item['prior_phrase']=item['prior_phrase'][-512:]
        item['reference_phrase']=item['reference_phrase'][:512]
        # Train without a reference sometimes, so retrieval is not mandatory.
        # Validation is deterministic and never drops conditioning inputs.
        if self.split=='train':
            drop_reference,drop_prior=context_input_dropout(
                f"{r['audio_sha256']}:{r['difficulty']}:{r['start']}",self.epoch)
            if drop_reference:item['reference_phrase']=[]
            if drop_prior:item['prior_phrase']=[]
            if self.causal_prefix_policy==CAUSAL_SUFFIX_POLICY:
                item['target_prefix']=causal_target_prefix(
                    item['tokens'],
                    identity=f"{r['audio_sha256']}:{r['difficulty']}:{r['start']}",
                    epoch=self.epoch,
                )
                self.causal_prefix_windows+=bool(item['target_prefix'])
        else:
            item['target_prefix']=0
        if 'hand_flow_positions' in r:
            item['hand_flow_positions']=r['hand_flow_positions']
            item['hand_flow_boundary']=r['hand_flow_boundary'] if item['prior_phrase'] else ()
        if 'hand_reach_pairs' in item:
            item['hand_reach_pairs']=[pair for pair in item['hand_reach_pairs']
                                     if pair.prior_tokens<=len(item['prior_phrase'])]
        if 'tempo_examples' in item:
            item['tempo_examples']=[mark for mark in item['tempo_examples']
                                    if mark[3]<=len(item['prior_phrase'])]
        return item


class MERTContextDataset(ContextDataset):
    """Context dataset whose local window includes cached MERT block-8 frames."""

    def __getitem__(self, index):
        item = super().__getitem__(index)
        record = self.records[index]
        if not record.get('mert_file') or not record.get('mert_global_file'):
            raise ValueError('MERT cache identity is missing; rebuild the semantic cache')
        if 'mert_bar_audio' not in item:
            raise ValueError('MERT chart-bar association is missing; rebuild the semantic cache')
        local = self._local_audio(record['mert_file'])
        global_features = (self._global_audio(record['mert_global_file'], readonly=True)
                           if self.fast_io else self._local_audio(record['mert_global_file']))
        from mert_audio import window
        item['mert_audio'], item['global_mert'] = window(
            local, global_features, float(Fraction(record['start'])),
            float(Fraction(record['end'])))
        return item


class SongInterleaveSampler(Sampler):
    """Visit every window once per epoch while separating windows of one song.

    Replacement sampling repeatedly spent GPU steps on the same windows and
    skipped others.  The seeded order is reproducible for mid-epoch resume.
    """
    def __init__(self,records,seed):
        self.records=records;self.seed=int(seed)

    def __len__(self):return len(self.records)

    def __iter__(self):
        rng=random.Random(self.seed)
        groups=defaultdict(list)
        for index,row in enumerate(self.records):groups[row['audio_sha256']].append(index)
        songs=list(groups)
        for indices in groups.values():rng.shuffle(indices)
        remaining=len(self.records)
        while remaining:
            rng.shuffle(songs)
            next_songs=[]
            for song in songs:
                indices=groups[song]
                yield indices.pop()
                remaining-=1
                if indices:next_songs.append(song)
            songs=next_songs

def collate(batch):
    result=syntax_collate(batch)
    result['previous_padding']=result['previous']['token'].eq(0)
    prefixes=torch.tensor([item.get('target_prefix',0) for item in batch],dtype=torch.long)
    if prefixes.any():
        for index,prefix in enumerate(prefixes.tolist()):
            if not prefix:
                continue
            result['target'][index,:prefix]=0
            if 'forbidden_tokens' in result:
                result['forbidden_tokens'][index,:prefix]=False
        result['target_prefix']=prefixes
    if any('hand_flow_positions' in item for item in batch):
        flow_weights=torch.zeros_like(result['target'],dtype=torch.float32)
        for i,item in enumerate(batch):
            flow_weights[i,item.get('hand_flow_positions',())]=1.
            flow_weights[i,item.get('hand_flow_boundary',())]=2.
        flow_weights.masked_fill_(result['target'].eq(0), 0.)
        result['hand_flow_weights']=flow_weights
    if any(item.get('hand_reach_pairs') for item in batch):
        from chart_schema_v3 import ALPHABET
        first_key=ALPHABET.index('1')+3
        reach_rows=[]
        for item in batch:
            # Use only directly supervised anchors, and leave proven invalid
            # keys to the existing clock constraint loss.
            prefix=item.get('target_prefix',0)
            forbidden={tuple(mark) for mark in item.get('forbidden_tokens',())}
            pairs=[]
            for pair in item.get('hand_reach_pairs',()):
                authored=first_key+pair.authored-1
                negative=first_key+pair.alternative-1
                if pair.position<prefix or (pair.position,negative) in forbidden:
                    continue
                if pair.position>=len(item['tokens']) or item['tokens'][pair.position]!=authored:
                    raise ValueError('手顺替代位置与原谱按键不一致')
                pairs.append((pair.position,negative,pair.extra_sectors))
            reach_rows.append(pairs)
        reach_count=max(map(len,reach_rows))
        if reach_count:
            reach=torch.zeros(len(batch),reach_count,3,dtype=torch.long)
            for index,pairs in enumerate(reach_rows):
                if pairs:reach[index,:len(pairs)]=torch.tensor(pairs,dtype=torch.long)
            result['hand_reach_pairs']=reach
    if any(item.get('tempo_examples') for item in batch):
        from chart_schema_v3 import TOKEN_BY_CHAR
        comma_token=TOKEN_BY_CHAR[','];key_lo=TOKEN_BY_CHAR['1'];key_hi=TOKEN_BY_CHAR['8']
        examples=[]
        for item in batch:
            row=[]
            forbidden=set(map(tuple,item.get('forbidden_tokens',())))
            for pos,char,weight,_ in item.get('tempo_examples',()):
                other=TOKEN_BY_CHAR[char]
                if pos<item.get('target_prefix',0) or (pos,other) in forbidden:
                    continue
                token=item['tokens'][pos]
                if (token==other or (char=='/' and token!=comma_token)
                        or (char!='/' and not key_lo<=token<=key_hi)):
                    raise ValueError('速度监督与目标谱面不一致')
                row.append((pos,other,weight))
            examples.append(row)
        width=max(map(len,examples))
        if width:
            marks=torch.zeros(len(batch),width,3,dtype=torch.float32)
            for i,row in enumerate(examples):
                if row:marks[i,:len(row)]=torch.tensor(row,dtype=torch.float32)
            result['tempo_examples']=marks
    result['chart_type']=torch.tensor([r['chart_type'] for r in batch],dtype=torch.long)
    weights=[r.get('quality_weight',1.) for r in batch]
    if any(weight!=1. for weight in weights):result['quality_weights']=torch.tensor(weights,dtype=torch.float32)
    if 'sustain_state' in batch[0]:
        from sustain_context_v4 import STATE_WIDTH
        result['sustain_state']=torch.zeros(len(batch),max(len(r['sustain_state']) for r in batch),STATE_WIDTH)
        result['sustain_lengths']=torch.tensor([r['sustain_length'] for r in batch],dtype=torch.long)
        for i,r in enumerate(batch):result['sustain_state'][i,:len(r['sustain_state'])]=torch.as_tensor(r['sustain_state'])
    for key in ('prior_phrase','reference_phrase'):
        result[key]=torch.zeros(len(batch),max(len(r[key]) for r in batch),dtype=torch.long)
        for i,r in enumerate(batch):
            result[key][i,:len(r[key])]=torch.tensor(r[key],dtype=torch.long)
    bars=max(len(r['section_roles']) for r in batch)
    result['section_roles']=torch.zeros(len(batch),bars,dtype=torch.long)
    for i,r in enumerate(batch):
        result['section_roles'][i,:len(r['section_roles'])]=torch.as_tensor(r['section_roles'],dtype=torch.long)
    return result


def mert_collate(batch):
    result = collate(batch)
    if any(len(item['mert_bar_audio']) != len(item['bar_audio']) for item in batch):
        raise ValueError('MERT 小节数必须与该谱面的原生小节数一致')
    from mert_audio import HIDDEN_SIZE
    for source, name, length_key in (('mert_audio', 'mert_audio', 'mert_lengths'),
                                     ('global_mert', 'global_mert', 'global_mert_lengths'),
                                     ('mert_bar_audio', 'mert_bar', 'mert_bar_lengths')):
        arrays = [np.asarray(item[source]) for item in batch]
        if any(a.ndim != 2 or a.shape[1] != HIDDEN_SIZE or not len(a) for a in arrays):
            raise ValueError(f'{source} must contain one or more {HIDDEN_SIZE}-dimensional frames')
        lengths = [len(a) for a in arrays]
        # The encoder converts to float32 on device. Keep cached half frames
        # compact during collation, pinning and host-to-device transfer.
        half = name == 'mert_bar' or all(a.dtype == np.float16 for a in arrays)
        packed = np.zeros((len(batch), max(lengths), HIDDEN_SIZE), np.float16 if half else np.float32)
        for i, values in enumerate(arrays):
            packed[i, :lengths[i]] = values
        result[name] = torch.from_numpy(packed)
        result[length_key] = torch.tensor(lengths, dtype=torch.long)
    return result
