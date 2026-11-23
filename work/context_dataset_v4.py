"""Source-verified V4 contextual dataset over a complete compatible cache.

The cache must carry the required semantic and bar-audio schema; it is never
silently upgraded from an older V3 cache during training.
"""
from collections import defaultdict
from fractions import Fraction
import hashlib
import json
import math
import random
from pathlib import Path
import torch
from torch.utils.data import Sampler
from train_syntax_v3 import SyntaxDataset, collate as syntax_collate
from chart_catalog import eligible
from structure_analyzer_v041 import ANALYZER

class ContextDataset(SyntaxDataset):
    def __init__(self, cache, split, audit_file,bar_audio_schema=None,reference_policy='verified-only-v1',learning_profile='audio-context-v1',geometry_policy='unaugmented-v1'):
        super().__init__(Path(cache), split)
        schema=json.loads((self.cache/'schema.json').read_text(encoding='utf-8'))
        if schema.get('semantic_structure')!=ANALYZER:
            raise ValueError('该缓存没有 0.4.1 真实歌曲结构标签，必须重新切片；禁止把旧缓存用于新 Transformer')
        if bar_audio_schema and schema.get('bar_audio_schema','bar-mean80-v1')!=bar_audio_schema:
            raise ValueError('小节音频特征版本不匹配；0.4.3 必须使用多尺度缓存，旧检查点只能使用旧缓存')
        self.split=split
        from chart_geometry_v4 import GEOMETRY_POLICY,LEGACY_GEOMETRY
        if geometry_policy not in (GEOMETRY_POLICY,LEGACY_GEOMETRY):raise ValueError('Unknown D8 policy')
        self.geometry_policy=geometry_policy;self.epoch=0
        from reference_context_v4 import LEGACY_POLICY, REFERENCE_POLICY, TOUCH_IDS
        if reference_policy not in (LEGACY_POLICY, REFERENCE_POLICY):
            raise ValueError('未知参考片段策略')
        self.reference_policy=reference_policy
        from learning_profile_v4 import validate_profile,ENHANCED_PROFILE
        self.learning_profile=validate_profile(learning_profile)
        self.sustain_active_windows=0;self.sustain_truncated_actions=0
        audit=json.loads(Path(audit_file).read_text(encoding='utf-8'))
        labeled={(str(Path(r['chart']).resolve()).casefold(),r['difficulty']):r
                 for r in audit['charts'] if r['status'] in ('verified','weak')}
        self.records=[]; self.references=defaultdict(list); groups=defaultdict(list)
        with (self.cache/'index.jsonl').open(encoding='utf-8') as stream:
            for line in stream:
                r=json.loads(line)
                match=labeled.get((str(Path(r['chart']).resolve()).casefold(),r['difficulty']))
                if match is None:
                    continue
                r=dict(r,level=match['constant'],chart_type=match['chart_type'],catalog=match)
                if r['split']==split and (split!='train' or match.get('quality_weight',1)>0):
                    self.records.append(r)
                    groups[(r['chart'],r['difficulty'])].append(r)
                r['has_touch']=bool(TOUCH_IDS.intersection(r['tokens']))
                if r['split']=='train' and match.get('quality_weight',1)>0 and (match['status']=='verified' or reference_policy==REFERENCE_POLICY):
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

    def reference(self, r):
        from reference_context_v4 import REFERENCE_POLICY, choose_reference
        if getattr(self,'reference_policy','verified-only-v1')==REFERENCE_POLICY:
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
        # Cap context only; training targets remain untruncated.
        item.update(chart_type={'standard':0,'dx':1,'unknown':2}[r['chart_type']],
                    prior_phrase=r['prior_tokens'],
                    reference_phrase=reference['tokens'] if reference is not None else [])
        item['quality_weight']=float(r['catalog'].get('quality_weight',1)) if self.split=='train' else 1.
        if 'sustain_state' in r:
            item.update(sustain_state=r['sustain_state'],sustain_length=r['sustain_length'])
        from chart_geometry_v4 import GEOMETRY_POLICY,augment_item
        if self.split=='train' and self.geometry_policy==GEOMETRY_POLICY:
            # Reproducible across workers and skipped-batch exact resumes.
            digest=hashlib.sha256(f"{r['audio_sha256']}:{r['difficulty']}:{r['start']}:{self.epoch}".encode()).digest()
            # Half original; 3/8 rotations; 1/8 reflections. Never augment held-out songs.
            choice=digest[0]%8
            if choice>=4:item=augment_item(item,digest[1]%8,choice==7)
        # Transform full context BEFORE cropping; a cropped prefix may begin
        # inside a duration bracket, which must never be mistaken for a key.
        item['prior_phrase']=item['prior_phrase'][-512:]
        item['reference_phrase']=item['reference_phrase'][:512]
        # Train without a reference sometimes, so retrieval is not mandatory.
        # Validation is deterministic and never drops conditioning inputs.
        if self.split=='train':
            if random.random()<.2:item['reference_phrase']=[]
            if random.random()<.1:item['prior_phrase']=[]
        if 'hand_flow_positions' in r:
            item['hand_flow_positions']=r['hand_flow_positions']
            item['hand_flow_boundary']=r['hand_flow_boundary'] if item['prior_phrase'] else ()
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
    if any('hand_flow_positions' in item for item in batch):
        flow_weights=torch.zeros_like(result['target'],dtype=torch.float32)
        for i,item in enumerate(batch):
            flow_weights[i,item.get('hand_flow_positions',())]=1.
            flow_weights[i,item.get('hand_flow_boundary',())]=2.
        result['hand_flow_weights']=flow_weights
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
