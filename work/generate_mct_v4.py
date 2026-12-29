"""Audio- and source-locked hybrid generation with independent chart validation."""
from __future__ import annotations
import argparse
from collections import Counter
from fractions import Fraction as F
from functools import partial
from itertools import chain
import hashlib
import json
import math
import os
from pathlib import Path
import re
import secrets
import shutil
import sqlite3
import subprocess
import time

import numpy as np
import torch
import utf8_runtime
from app_version import RELEASE_NAME
from core_version import CORE_VERSION
from chart_schema_v2 import field, read_text
from chart_schema_v3 import parse_chart
from fit_input import fit_segments, describe_fit_input, verify_fit_clock
from dataset_v2 import extract_audio, SR, HOP
from mct_v4_core import (FIELDS, SCHEMA, VERSION, adapt_object, atomic_json, audio_context, metrics, risk_features,
                         occupied_end, phrase_events, render_chart, section_hypotheses,
                         audio_grid_supported,audio_row_grid_supported,audio_chart_grid_supported,last_active_audio_seconds)
from mct_v4_model import PhrasePlanner
from mct_v4_risks import POLICY, validation_gate
from quality_gate import publish_candidate
from difficulty_v041 import envelope, within
from accent_priority import AccentProfile, DEFAULT_MODE, DEFAULT_PLANNING_MODE
from rhythm_evidence import onset_evidence, onset_times
from hand_flow import HandFlow
from tempo_playability import TempoGuard, report as tempo_report
from phrase_configuration import configuration_reuse_cost, phrase_motifs
from phrase_dialogue import PhraseDialogue, is_fallback_mirror
from touch_spacing import prepare_spacing, touch_targets
from phrase_continuity import prepare_join, pulse_costs
from section_planner import build_plan
from passage_search import PassageSearch, held_context
from section_echo import planned_echoes
from accent_motion import motion_choices
from section_expression import anchor_section_repeats, build_section_expression
from mct_game_versions import GAME_VERSIONS, parse_game_version, phrase_supported, validate_version_type


class Composer:
    def __init__(self, checkpoint, level, difficulty, seed, transformer_checkpoint=None, chart_type='dx', device='auto', *, game_version=None,planner_backend='torch',source_chart=None,audio_path=None):
        validate_version_type(game_version,chart_type)
        checkpoint=Path(checkpoint).resolve()
        ck=torch.load(checkpoint,map_location='cpu',weights_only=True)
        if ck.get('schema')!=SCHEMA:
            raise ValueError('必须使用独立 0.4.0 规划器权重，不能加载 V3/V2 权重')
        if device=='cuda' and not torch.cuda.is_available():
            raise RuntimeError('请求使用 CUDA，但当前进程检测不到可用 GPU')
        self.device=torch.device('cpu' if device=='cpu' else ('cuda' if torch.cuda.is_available() else 'cpu'))
        if self.device.type=='cuda':torch.set_float32_matmul_precision('high')
        self.model=PhrasePlanner().to(self.device).eval();self.model.load_state_dict(ck['model'])
        self.risk_validation=validation_gate(ck.get('evaluation',{}))
        if not self.risk_validation['accepted']:
            raise ValueError('该规划器的无理规则未通过歌曲隔离验证，拒绝用于 V4 生成；请重新训练')
        # Old critic labels are not the new strict policy. Keep legacy export
        # usable through the real checker, but never score with a stale critic.
        self.risk_weight=2. if ck.get('risk_policy')==POLICY else 0.
        from generation_permits import sha256
        self.provenance={'checkpoint':str(checkpoint),'sha256':sha256(checkpoint),
                         'risk_policy':ck.get('risk_policy'),'evaluation':self.risk_validation}
        if planner_backend not in ('torch','tensorrt'):
            raise ValueError(f'Unknown planner backend: {planner_backend}')
        self.accelerator=None
        if planner_backend=='tensorrt':
            from tensorrt_planner import TensorRTPlanner
            self.accelerator=TensorRTPlanner(self.model,self.provenance['sha256'],self.device)
            self.provenance['tensorrt_version']=self.accelerator.version
        self.provenance['planner_backend']=planner_backend
        self._target_audio=None
        self._base_targets={}
        self.xm=ck['x_mean'].numpy();self.xs=ck['x_std'].numpy()
        self.ym=ck['y_mean'].numpy();self.ys=ck['y_std'].numpy()
        for name,array,size in [('x_mean',self.xm,246),('x_std',self.xs,246),('y_mean',self.ym,16),('y_std',self.ys,16)]:
            if array.shape!=(size,) or not np.isfinite(array).all() or ('std' in name and np.any(array<=0)):
                raise ValueError('检查点归一化参数损坏：'+name)
        if not all(torch.isfinite(p).all().item() for p in self.model.parameters()):raise ValueError('检查点权重含 NaN/Inf')
        self.level=level;self.difficulty=difficulty;self.chart_type=chart_type;self.random=np.random.default_rng(seed)
        self.game_version=game_version
        self.bank=Path(ck['bank']);self.manifest=json.loads((self.bank/'manifest.json').read_text(encoding='utf-8'))
        if self.manifest.get('bank_schema')!=2:
            if chart_type!='dx':raise ValueError('旧配置库未隔离标准/DX；标准谱必须重建 V2 配置库')
            self.legacy_bank=True
        else:self.legacy_bank=False
        db=sqlite3.connect((self.bank/'phrases.sqlite').resolve().as_uri()+'?mode=ro',uri=True)
        columns={r[1] for r in db.execute('PRAGMA table_info(phrases)')}
        designer_column='designer' if 'designer' in columns else "''"
        source_column='source_chart' if 'source_chart' in columns else "''"
        selected=f'id,song,level,bpm,beats,entry_clear,motif,events,y,{designer_column},{source_column}'
        if 'chart_type' in columns:
            raw=db.execute(f"SELECT {selected} FROM phrases WHERE split='train' AND chart_type=? AND difficulty=? AND beats=8 AND entry_clear=1 AND ABS(level-?)<=.400001",(chart_type,difficulty,level)).fetchall()
            if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='offset_phrases'").fetchone():
                raw.extend(db.execute("""SELECT 'offset:'||id,song,level,bpm,8,1,motif,events,y,designer,source_chart
                    FROM offset_phrases WHERE chart_type=? AND difficulty=? AND ABS(level-?)<=.400001 ORDER BY id""",
                    (chart_type,difficulty,level)).fetchall())
        else:
            raw=db.execute(f"SELECT {selected} FROM phrases WHERE split='train' AND difficulty=? AND beats=8 AND entry_clear=1 AND ABS(level-?)<=.400001",(difficulty,level)).fetchall()
        chart_rows=db.execute("SELECT metrics FROM charts WHERE split='train' AND chart_type=? AND difficulty=? AND ABS(level-?)<=.400001",(chart_type,difficulty,level)).fetchall() if 'chart_type' in columns else []
        if chart_type=='dx' and level>=14.8 and 'chart_type' in columns and len(chart_rows)<5:
            # A one-chart quantile envelope collapses to exact equality. Use
            # verified nearby charts of the same cabinet type when it is sparse.
            chart_rows=db.execute("SELECT metrics FROM charts WHERE split='train' AND chart_type=? AND ABS(level-?)<=.400001",
                                  (chart_type,level)).fetchall()
        db.close()
        self.transformer = TransformerProfile(transformer_checkpoint,chart_type,difficulty,level,self.device,
                                              source_chart=source_chart,audio_path=audio_path) if transformer_checkpoint else None
        self.rows=[dict(id=r[0],song=r[1],level=r[2],bpm=r[3],beats=r[4],entry_clear=bool(r[5]),
                        motif=r[6],events=json.loads(r[7]),y=np.frombuffer(r[8],np.float32),
                        designer=r[9] or None,source_chart=r[10] or None) for r in raw]
        hold_index = FIELDS.index('hold_share')
        for row in self.rows:
            row['stats'] = metrics(row['events'], row['beats'])
            # Installed banks may still count zero-duration outer Holds in y.
            # Update this field in memory; the original bank stays read-only.
            row['y'] = row['y'].copy()
            if np.isfinite(row['y'][hold_index]):
                row['y'][hold_index] = row['stats']['vector'][hold_index]
        from reference_context_v4 import COMMUNITY_POLICIES
        if self.transformer and self.transformer.model.reference_policy in COMMUNITY_POLICIES:
            from community_phrases_v4 import phrases_from_references
            supplemental,exclusions=phrases_from_references(self.transformer.model.references)
            self.rows.extend(supplemental)
            self.transformer.provenance.update(community_configuration_phrases=len(supplemental),
                                              community_phrase_exclusions=exclusions)
        if game_version is not None:
            available=len(self.rows)
            self.rows=[r for r in self.rows if phrase_supported(r['events'],game_version)]
            self.version_pool=dict(id=game_version,name=GAME_VERSIONS[game_version],
                                   before=available,compatible=len(self.rows))
            if len(self.rows)<16:
                raise ValueError(f'{GAME_VERSIONS[game_version]} 合法完整配置仅 {len(self.rows)}/{available} 段，'
                                 '不足 16 段；请选择有配置支持的组合')
        if len(self.rows)<16:
            raise ValueError('目标等级附近训练配置不足 16 段；请补充对应等级素材或调整目标等级')
        # Retrieval-only offsets add configurations without reweighting the
        # calibrated strain envelope where enough aligned material exists.
        aligned=[row for row in self.rows if not str(row['id']).startswith('offset:')]
        self.strain_limits=envelope(aligned if len(aligned)>=16 else self.rows)
        # Whole-chart envelope must use the same constant/type/difficulty
        # filter, not the old ±0.75 mixed difficulty bands.
        if chart_rows:
            summaries=[json.loads(r[0]) for r in chart_rows]
            values=np.asarray([r['vector'] for r in summaries])
            if level>=14.8:
                ratio=np.expm1(values[:,1])/np.maximum(np.expm1(values[:,0]),1e-9)
                self.objects_per_attack=np.quantile(ratio,[.05,.95])
            exact=dict(count=len(summaries),q05=np.quantile(values,.05,axis=0).tolist(),
                       q95=np.quantile(values,.95,axis=0).tolist(),
                       ring_p99=float(np.quantile([r['longest_ring'] for r in summaries],.99)))
            self.manifest={**self.manifest,'bands_by_type':{**self.manifest.get('bands_by_type',{}),chart_type:{str(level):exact}}}
        bands=self.manifest.get('bands_by_type',{}).get(chart_type,self.manifest.get('bands',{}))
        self.band=bands[min(bands,key=lambda k:abs(float(k)-level))] if bands else None
        self.y=np.stack([r['y'] for r in self.rows])
        if not np.isfinite(self.y).all():raise ValueError('配置库包含非有限特征，请检查数据；不会继续输出损坏谱面')
        self.rm=ck['risk_mean'].numpy();self.rs=ck['risk_std'].numpy()
        self.risk_limit=float(torch.sigmoid(torch.tensor(ck['evaluation']['risk_threshold'])))
        self.transition_cache={}
        self.hand_flow=HandFlow(performance=True)
        self.tempo_fallbacks=Counter()
        rf=np.stack([risk_features(r['events'],r['beats']) for r in self.rows])
        with torch.inference_mode():
            self.risks=self.model.risk(torch.tensor((rf-self.rm)/self.rs,device=self.device)).sigmoid().flatten().cpu().numpy()

    def transition_risk(self,previous,row):
        if not self.risk_weight:return 0.
        key=(previous['id'],row['id'])
        if key not in self.transition_cache:
            shift=F(str(previous['beats']))
            joined=list(previous['events'])+[{**e,'beat':str(F(e['beat'])+shift)} for e in row['events']]
            feature=risk_features(joined,shift+F(str(row['beats'])))
            normalized=((feature-self.rm)/self.rs)[None]
            if self.accelerator is not None:
                value=float(self.accelerator.risk.infer(normalized,self.accelerator.stream,sigmoid=True)[0])
            else:
                with torch.inference_mode():
                    value=self.model.risk(torch.tensor(normalized,device=self.device)).sigmoid().item()
            self.transition_cache[key]=value
        return self.transition_cache[key]

    def target(self, audio, start, end, bpm):
        plan=getattr(self,'section_plan',None)
        if self._target_audio is audio and plan is not None and start in plan.targets:
            return plan.targets[start].copy()
        if self._target_audio is not audio:
            self._target_audio=audio
            self._base_targets.clear()
        key=(start,end,bpm)
        if key not in self._base_targets:
            x=audio_context(audio,start,end,len(audio)*HOP/SR,self.level,self.difficulty,bpm,self.chart_type)
            normalized=((x-self.xm)/self.xs)[None]
            if self.accelerator is not None:
                prediction=self.accelerator.context.infer(normalized,self.accelerator.stream)
            else:
                with torch.inference_mode():
                    prediction=self.model(torch.tensor(normalized,device=self.device))[0].cpu().numpy()
            self._base_targets[key]=prediction*self.ys+self.ym
        target=self._base_targets[key].copy()
        # The phrase planner supplies the complete official-configuration
        # feature space.  The event Transformer contributes its learned
        # whole-song/bar plan instead of being allowed to free-write syntax.
        if self.transformer:
            target = self.transformer.blend(target, start, end, bpm)
        expression = getattr(self, 'section_expression', None)
        target = expression.apply(target,start,end) if expression else target
        music = getattr(self,'music_plan',None)
        if music is not None:
            target = music.target(target,start)
        spacing = getattr(self,'touch_targets',{}).get(start)
        if spacing:
            target[4] = min(target[4],spacing['target'])
        return target

    def shortlist(self,audio,start,end,bpm,*,count=None,banned=(),limit=24,audio_end=False,source_beats=None,
                  note_end_seconds=None,locked_beats=None,source_clock=None,tail_limit_beats=None):
        if locked_beats is not None:
            count = len(locked_beats)
            source_beats = locked_beats
            limit = max(limit, 64)
        fixed_beats=source_beats
        if source_beats is not None:
            source_beats=[float(F(b)) for b in source_beats]
        hand_ranking = getattr(self.transformer, 'hand_ranking', None)
        guard = getattr(self, 'tempo_guard', None)
        segment_index = guard.by_start[start] if guard is not None else None
        music = getattr(self,'music_plan',None)
        def finish_choices(choices):
            dialogue = getattr(self, 'phrase_dialogue', None)
            if dialogue is not None:
                choices = dialogue.expand(self, choices, start, banned, target, weights)
            if guard is not None:
                choices = [(cost, row) for cost,row in choices if guard.fits(segment_index,row,bpm)]
                if source_clock is not None:
                    choices = guard.sweep_choices(segment_index,choices,self.hand_flow,banned)
                    if getattr(self.hand_flow,'performance',False):
                        choices = guard.tap_choices(segment_index,choices,self,banned)
            if music is not None:
                choices = music.alternatives(segment_index,choices,self,banned)
                choices = motion_choices(segment_index,choices,self,banned,target)
            regular = [item for item in choices if not is_fallback_mirror(item[1])]
            reserve = [item for item in choices if is_fallback_mirror(item[1])]
            if hand_ranking is not None:
                regular = hand_ranking.rank(regular,start,end,bpm,fixed_beats)
                self.transformer.provenance['decoder_hand_ranking'] = hand_ranking.report()
            return regular + reserve
        workload=getattr(self,"workload_targets",{}).get(start)
        target=workload[0] if workload is not None else self.target(audio,start,end,bpm)
        # Element-family balance is part of the configuration, not cosmetic
        # post-processing.  In particular, weak weights here allowed a DX
        # target with 5--8% touch notes to retrieve almost touch-free phrases.
        # Give the musically visible families enough influence while still
        # retrieving complete official configurations.
        weights=np.array([1.5,1.5,4,4,40,3,2,2,10,.75,.75,1,.5,.5,.5,.5])
        from plan_context_policy import AUDIO_PLAN_CONTEXT
        if self.transformer and getattr(self.transformer.model,'plan_context_policy',None)==AUDIO_PLAN_CONTEXT:
            # The plan head has no ring/entropy/tail/max-simultaneous outputs.
            # Enforce those via real geometry/quality constraints, not stale
            # MLP values pretending to be predictions of the new model.
            weights[11:]=0
        distance=np.mean(np.square((self.y-target)/self.ys)*weights,axis=1)
        distance+=np.array([abs(row['level']-self.level)*1.5 for row in self.rows])
        # Cross-tempo official phrases remain available, but nearby source BPM
        # wins when musical/configuration fit is otherwise comparable.
        distance+=np.array([2.*abs(math.log2(max(1.,row['bpm'])/max(1.,bpm))) for row in self.rows])
        distance+=self.risks*self.risk_weight  # Unreliable held-out critic cannot bias ranking.
        available_beats=max(0.,(min(end,note_end_seconds)-start)*bpm/60) if note_end_seconds is not None else max(0.,(end-start)*bpm/60)
        allowed=[i for i,r in enumerate(self.rows) if r['id'] not in banned and (count is None or len(r['events'])==count)
                 and (guard is None or guard.fits(segment_index,r,bpm))
                 and within(r,bpm,self.strain_limits,source_beats)
                 and (source_beats is not None or audio_row_grid_supported(r))
                 and (locked_beats is not None or not (audio_end or note_end_seconds is not None) or
                      float(occupied_end(r['events']))<=available_beats+1e-7)]
        if source_beats is not None and tail_limit_beats is not None:
            allowed=[i for i in allowed
                     if mapped_tail_fits(self.rows[i],source_beats,tail_limit_beats)]
        if locked_beats is not None and (audio_end or note_end_seconds is not None):
            from audio_when import mapped_end
            allowed = [i for i in allowed if float(mapped_end(self.rows[i], locked_beats)) <= available_beats+1e-7]
        if locked_beats is not None and allowed:
            from audio_when import mapped_end
            contained = [i for i in allowed
                         if mapped_end(self.rows[i],locked_beats) <= 8]
            # Fit the existing shape to the frozen clock. Prefer donors whose
            # actions end inside the phrase so the next attack stays available.
            if len(contained) >= 24:
                allowed = contained
        if not allowed:
            choices=high_choices(self,target,start,bpm,fixed_beats,
                                 source_clock,tail_limit_beats if locked_beats is None else
                                 available_beats if audio_end or note_end_seconds is not None else None,banned=banned)
            if choices:
                return finish_choices(choices),target
            raise ValueError(f'没有可衔接的完整配置（采音数 {count}）；不使用单点兜底')
        if workload is not None and workload[3]:
            from song_workload import coverage_mask
            required_cells=coverage_mask(workload[3],3)
            allowed=[i for i in allowed if self.workload_coverage[i]&required_cells==required_cells]
            if not allowed:raise ValueError('持续脉冲段缺少支持采音的完整配置')
        had_far=any(abs(math.log2(max(1.,self.rows[i]['bpm'])/max(1.,bpm)))>math.log2(1.3) for i in allowed)
        # Fixed grids constrain each phrase's attack count. Family floors are
        # evaluated across the song, so a sparse phrase need not offer every family.
        near=tempo_compatible_candidates(self.rows,allowed,bpm,
            required_families(self) if count is None and not audio_end and note_end_seconds is None
            and not (guard is not None and 'note_start_seconds' in guard.segments[segment_index]) else (),
            minimum=min(8,len(allowed)))
        if not near:
            choices=high_choices(self,target,start,bpm,fixed_beats,
                                 source_clock,tail_limit_beats if locked_beats is None else
                                 available_beats if audio_end or note_end_seconds is not None else None,banned=banned)
            if choices:
                return finish_choices(choices),target
            raise ValueError(f'BPM {bpm:g} 附近没有兼容的完整官谱配置；拒绝跨极端速度硬套')
        if len(near)<len(allowed):allowed=near
        elif had_far:self.tempo_fallbacks[round(float(bpm))]+=1
        if source_beats is not None:
            # Same event count is NOT a rhythmic match. Penalise interval and
            # phase mismatch before choosing geometry for a fixed source grid.
            target_beats=np.asarray(source_beats)
            for i in allowed:
                candidate_beats=np.array([float(F(e['beat'])) for e in self.rows[i]['events']])
                distance[i]+=16*float(np.mean(np.abs(candidate_beats-target_beats)))
        accent = (AccentProfile(audio,start,end,bpm,source_clock,evidence=getattr(self,'onset_evidence',None))
                  if getattr(self,'planning_mode','joint')=='accent-first' else None)
        ordered=sorted(allowed,key=lambda i:distance[i]+(
            accent.grid_cost(self.rows[i]['events']) if accent is not None else 0.))
        required=required_families(self)
        pool_limit=max(limit*4,96)
        # Spread the preselection across actual motions and donor songs before
        # the more expensive fit scoring. A repeated motif must not consume the
        # entire pool while other eligible, similarly ranked material exists.
        chosen=ordered
        if len(ordered)>pool_limit:
            preliminary=[(rank,self.rows[index]) for rank,index in enumerate(ordered)]
            chosen=[ordered[rank] for rank,_ in select_diverse_candidates(preliminary,required,pool_limit)]
        dialogue = getattr(self,'phrase_dialogue',None)
        reserved = dialogue.reserve(self.rows,ordered,start,composer=self) if dialogue else []
        if music is not None:
            reserved = list(dict.fromkeys([*reserved,*music.reserve(segment_index,self.rows,ordered)]))
        if reserved:
            chosen = list(dict.fromkeys([*chosen,*reserved]))
        def select(ranked, required, limit):
            selected = select_diverse_candidates(ranked,required,limit)
            if guard is not None and locked_beats is None and len(ranked)>limit:
                # An intent-only cut can discard every natural alternating
                # solution on a dense clock. Reserve a few complete
                # routes before expanding their placements.
                seg=guard.segments[segment_index]
                def route_cost(item):
                    score,row=item
                    return (score+self.hand_flow.selection_cost(segment_index,seg,row)
                            +guard.boundary(segment_index,seg,row)[2])
                pool=sorted(ranked,key=lambda item:item[0])[:96]
                seen={row['id'] for _,row in selected}
                reserve=[item for item in sorted(pool,key=route_cost) if item[1]['id'] not in seen]
                selected=sorted(selected+reserve[:6],key=lambda item:item[0])
            if not reserved:
                return selected
            # Preserve the normal family slots. Compare extra realizations
            # using the same complete WHEN/WHAT/WHERE cost as all others.
            wanted = {self.rows[i]['id'] for i in reserved} - {r['id'] for _,r in selected}
            for item in sorted(ranked,key=lambda entry:entry[0]):
                identifier = item[1]['id']
                if identifier in wanted:
                    selected.append(item)
                    wanted.remove(identifier)
                if not wanted:
                    break
            return sorted(selected,key=lambda entry:entry[0])
        rhythm=phrase_rhythm_profile(audio,start,end,evidence=getattr(self,'onset_evidence',None)) if source_beats is None else None
        ranked=[]
        for i in chosen:
            row=self.rows[i]
            # In Audio mode the attack *pattern* must follow this song, not
            # merely have the right count and overall note-family histogram.
            # Fit has a source-locked grid, so this term cannot change it.
            score=float(distance[i])+phrase_rhythm_cost(rhythm,row)
            if accent is not None:
                score+=accent.configuration_cost(row['events'])
            if music is not None:
                score+=.35*music.cost(segment_index,row)
            if workload is not None:
                from difficulty_v041 import strain
                key=(row['id'],bpm)
                if key not in self.workload_strain:self.workload_strain[key]=strain(row['events'],bpm)
                peak,motion=self.workload_strain[key]
                score+=((peak-workload[1])/max(1.,.25*workload[1]))**2
                score+=((motion-workload[2])/max(4.,.5*workload[2]))**2
                if workload[3]:
                    beats=self.workload_beats[row['id']]
                    score+=sum(1 for p in workload[3] if p not in beats)/2
            ranked.append((score,row))
        ranked=sorted(ranked,key=lambda v:v[0])
        from chart_geometry_v4 import expand_choices
        if getattr(self,'planning_mode','joint') in ('accent-first','when-what-where','song-workload','locked-when'):
            from when_what_where import staged_choices
            shortlist=staged_choices(ranked,target,self.ys,lambda row:phrase_rhythm_cost(rhythm,row),
                source_beats,self.planning_seed,start,limit,required,select,
                when_accent=accent.grid_cost if accent is not None else None)
            choices = expand_choices(shortlist,start,banned)
            if locked_beats is not None:
                from audio_when import map_phrase
                from chart_geometry_v4 import transform_row
                # Reorient a subset so different lanes remain available at
                # the boundary without touching any anchor.
                choices += [(score,transform_row(row,rotation,False))
                            for score,row in shortlist[:8] for rotation in (2,4,6)]
                unique = {}
                for score,row in choices:
                    if row['id'] not in banned and row['id'] not in unique:
                        unique[row['id']] = (score,map_phrase(row,locked_beats))
                choices = list(unique.values())
            return finish_choices(choices),target
        choices = expand_choices(select(ranked,required,limit),start,banned)
        return finish_choices(choices),target


class TransformerProfile:
    """Map the trained V4 bar-plan head into the official phrase-bank space."""
    def __init__(self,checkpoint,chart_type,difficulty,level,device,*,source_chart=None,audio_path=None):
        from generate_context_v4 import load_model
        self.model,self.provenance=load_model(checkpoint,chart_type,difficulty,level,device,source_chart,audio_path=audio_path)
        self.device=device;self.level=level;self.difficulty=difficulty
        self.plan=None;self.offset=0.;self.bpm=120.;self.bar_intervals=None

    def load_semantics(self,audio_path,mert_model=None):
        self.mert_changes = None
        if hasattr(self.model,'set_mert_features'):
            if audio_path is None:
                raise ValueError('0.6 MERT 模型需要原始音频路径')
            from mert_audio import extract_checkpoint_features, FEATURE_RATE
            from music_labels import mert_changes
            local,global_features=extract_checkpoint_features(audio_path,str(self.device),self.provenance,mert_model)
            self.mert_changes=mert_changes(local,FEATURE_RATE)
            self.model.set_mert_features(local,global_features)
        elif mert_model is not None:
            raise ValueError('--mert-model 需要 0.6 MERT 检查点')

    def prepare(self,audio,bpm,offset,structure_segments,source_cells=None,audio_path=None,*,
                mert_model=None,music_plan=None):
        from chart_schema_v2 import metadata_vector
        from dataset_v2 import global_audio_plan
        from generate_syntax_v3 import audio_bar_features
        from context_transformer_v4 import ContextChartTransformer043
        multiscale=isinstance(self.model,ContextChartTransformer043)
        if source_cells is not None:
            from musical_structure import summarize
            data=summarize(source_cells,audio,SR,HOP,structure_segments,multiscale=multiscale)
            bars=data['bar_audio'];roles=data['section_roles']
            from local_audio_plan_v4 import chart_bar_intervals
            self.bar_intervals=chart_bar_intervals(source_cells)
        else:
            bars=audio_bar_features(audio,bpm,offset,multiscale)
            from structure_analyzer_v041 import align
            roles=align(structure_segments,[(offset+i*4*60/bpm,offset+(i+1)*4*60/bpm) for i in range(len(bars))])
            self.bar_intervals=None
        self.model.set_section_roles(roles)
        duration=len(audio)*HOP/SR
        if music_plan is None:
            self.load_semantics(audio_path,mert_model)
        intervals=self.bar_intervals or [(offset+i*4*60/bpm,offset+(i+1)*4*60/bpm) for i in range(len(bars))]
        from local_audio_plan_v4 import local_plan_windows, window_contributions
        whole=hasattr(self.model,'song_planner')
        windows=[] if whole else local_plan_windows(intervals,duration)
        margin=2.
        mix=[] if whole else window_contributions(intervals,windows,structure_segments,margin)
        if hasattr(self.model,'set_mert_bar_features'):
            self.model.set_mert_bar_features(intervals)
        common=dict(global_audio=torch.tensor(global_audio_plan(audio)[None],device=self.device),
                    bar_audio=torch.tensor(bars[None],device=self.device),
                    bar_lengths=torch.tensor([len(bars)],device=self.device))
        self.model.reference_identity=hashlib.sha256(np.ascontiguousarray(audio).tobytes()).hexdigest()
        selected=[]
        assembled=np.zeros((len(bars),12),np.float32)
        fusion = None
        if music_plan is not None and hasattr(self.model,'prepare_song_heads'):
            from music_fusion import DualMusic
            fusion = DualMusic(music_plan,intervals,source_cells)
            rhythm_logits = np.zeros((len(bars),16),np.float32)
            bias = dict(bar_guidance=torch.as_tensor(fusion.plan_bias,device=self.device),
                        rhythm_guidance=torch.as_tensor(fusion.rhythm_bias,device=self.device))
        amp=torch.autocast('cuda',dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if self.device.type=='cuda' and torch.cuda.get_device_capability()[0]>=7 else __import__('contextlib').nullcontext()
        if whole:
            # One chart-independent pass. No local prediction is stitched or
            # used as a prior. Acoustic edit biases are applied only afterwards.
            plan,rhythm=self.model.predict_whole_song(audio,bars,intervals,self.level,
                                                       self.difficulty,source_cells)
            assembled=plan[0].float().cpu().numpy().copy()
            if fusion is not None:
                assembled+=fusion.plan_bias[0]
                rhythm_logits=rhythm[0].float().cpu().numpy()+fusion.rhythm_bias[0]
            print(json.dumps(dict(stage='transformer_song_plan',bars=len(bars),passes=1)),flush=True)
        with torch.inference_mode(),amp:
            if not whole and fusion is not None:
                heads = self.model.prepare_song_heads(len(bars))
            else:
                mert_plan = (self.model.prepare_song_plan(len(bars))
                             if not whole and hasattr(self.model, 'prepare_song_plan') else None)
            for number,(start,end,indices) in enumerate(windows,1):
                local_bpm=bpm
                if source_cells:
                    eligible=[c for c in source_cells if float(F(c['start']))<=start]
                    local_bpm=float((eligible[-1] if eligible else source_cells[0])['bpm'])
                left=max(0,int((start-margin)*SR/HOP));right=min(len(audio),int((end+margin)*SR/HOP)+1)
                active=[i for i,_ in mix[number-1]]
                weights=np.asarray([w for _,w in mix[number-1]],np.float32)[:,None]
                sample=audio[left:right]
                if len(sample)<4:raise ValueError('局部音频规划窗口不足，检查音频与偏移')
                self.model.set_phrase_context(dict(start=str(start),bpm=local_bpm),[])
                inputs=dict(common,
                    audio=torch.tensor(sample[None],device=self.device),
                    audio_lengths=torch.tensor([len(sample)],device=self.device),
                    metadata=torch.tensor([metadata_vector(dict(bpm=local_bpm,level=self.level,difficulty=self.difficulty),start/duration)],device=self.device))
                if fusion is not None:
                    plan,rhythm = self.model.predict_heads(heads,**bias,**inputs)
                    rhythm_logits[active] += weights*rhythm[0,active].float().cpu().numpy()
                elif mert_plan is None:
                    _,_,plan,_=self.model.encode_context(**inputs)
                else:
                    plan=self.model.predict_plan(mert_plan,**inputs)
                assembled[active]+=weights*plan[0,active].float().cpu().numpy()
                shared=[dict(bar=i,weight=round(w,6)) for i,w in mix[number-1] if w<1.]
                selected.append(dict(start=start,end=end,bars=indices,shared=shared,reference=getattr(self.model,'last_reference',None)))
                print(json.dumps(dict(stage='transformer_local_plan',window=number,windows=len(windows),start=start,end=end),ensure_ascii=False),flush=True)
        if not np.isfinite(assembled).all():raise ValueError('Transformer 音频规划包含非有限结果')
        if fusion is not None:
            from music_fusion import POLICY as fusion_policy
            fusion.finish(assembled,rhythm_logits)
            music_plan.bind_model(fusion,self.provenance['updates'])
            self.provenance.update(music_fusion=dict(policy=fusion_policy,bars=len(bars),
                guidance_intervals=len(music_plan.guidance),
                changed_plan_bars=int(np.any(fusion.plan_bias!=0,axis=-1).sum()),
                changed_rhythm_bins=int(np.count_nonzero(fusion.rhythm_bias))))
        self.plan=assembled;self.song_mean=self.plan.mean(0)
        self.provenance.update(audio_planning='whole-song-v1' if whole else 'shared-bar-context-v2',
                               local_plan_windows=selected)
        if (self.provenance.get('hand_reach_validation') or {}).get('enabled'):
            from decoder_hand_ranking import DecoderHandRanking
            self.hand_ranking=DecoderHandRanking(self.model,audio,common,self.device,
                                                self.level,self.difficulty,source_cells)
            self.provenance['decoder_hand_ranking']=self.hand_ranking.report()
        self.offset=float(offset);self.bpm=float(bpm)

    def blend(self,base,start,end,bpm):
        if self.plan is None:return base
        if self.bar_intervals is not None:
            spans=enumerate(self.bar_intervals)
        else:
            seconds_per_bar=240/self.bpm
            left=max(0,math.floor((start-self.offset)/seconds_per_bar))
            right=min(len(self.plan),math.ceil((end-self.offset)/seconds_per_bar))
            spans=((i,(self.offset+i*seconds_per_bar,self.offset+(i+1)*seconds_per_bar))
                   for i in range(left,right))
        overlaps=[(i,min(end,b)-max(start,a)) for i,(a,b) in spans if a<end and b>start]
        if overlaps:
            indices,seconds=zip(*overlaps)
            p=np.average(self.plan[list(indices)],axis=0,weights=seconds)
        else:
            p=self.plan[0 if end<=self.offset else -1]
        def translate(plan):
            event=max(.001,math.expm1(float(plan[0])));objects=max(.001,math.expm1(float(plan[1])));ratio=event/objects
            mapped=base.copy();mapped[:5]=plan[:5];mapped[5]=plan[11]
            mapped[6]=float(plan[5])*ratio;mapped[7]=math.expm1(float(plan[6]))*ratio
            mapped[8]=plan[9];mapped[9]=plan[7];mapped[10]=plan[8]
            return mapped
        mapped=translate(p);mean=translate(self.song_mean)
        from plan_context_policy import AUDIO_PLAN_CONTEXT
        if getattr(getattr(self,'model',None),'plan_context_policy',None)==AUDIO_PLAN_CONTEXT:
            # Learned fields are authoritative for newly trained models.
            # Do not mix 55% of the old MLP back into an adapted Transformer.
            result=mapped
            result[:2]=np.maximum(result[:2],0)
            result[2:7]=np.clip(result[2:7],0,1)
            result[8:11]=np.clip(result[8:11],0,1)
            return result
        result=.55*base+.45*mapped
        # Preserve the model's learned within-song rises and releases instead
        # of averaging every phrase back toward the same retrieval baseline.
        # This is role-neutral: a quiet chorus stays quiet if that is what the
        # trained audio/official plan predicts.
        result[:11]+=.2*(mapped[:11]-mean[:11])
        result[:2]=np.maximum(result[:2],0)
        result[2:6]=np.clip(result[2:6],0,1)
        result[8:11]=np.clip(result[8:11],0,1)
        return result


def high_choices(composer,target,start,bpm,beats,clock=None,tail_limit=None,*,banned=()):
    if beats is None or getattr(composer,'game_version',None) is not None:
        return []
    from high_phrase_bank import HighPhraseBank
    if not hasattr(composer,'high_phrase_bank'):
        composer.high_phrase_bank=HighPhraseBank(composer)
    if tail_limit is None and composer.level<14.8:tail_limit=8
    alternatives=composer.high_phrase_bank.alternatives(composer,target,start,bpm,beats,clock=clock,tail_limit=tail_limit)
    guard=getattr(composer,'tempo_guard',None)
    return [item for item in alternatives if item[1]['id'] not in banned
            and (guard is None or guard.fits(guard.by_start[start],item[1],bpm))]


def mapped_tail_fits(row,source_beats,limit_beats):
    """Check object lifetimes on the destination beat grid, not donor beats."""
    from audio_when import mapped_end
    return float(mapped_end(row,source_beats))<=float(limit_beats)+1e-7


def fit_source_tail_limit(segments,index):
    """Latest legal local beat for a Fit phrase, measured from its begin_beat."""
    segment=segments[index]
    if 'source_events' not in segment or not segment.get('cells'):
        return None
    chart_end=F(str(segments[-1]['cells'][-1]['end_beat']))
    return float(chart_end-F(str(segment['begin_beat'])))


def fit_path_occupation(path,segments):
    """Absolute occupied end of a Fit path, including complete Hold/Slide tails."""
    from audio_when import mapped_end
    end=F(0)
    for segment,row in zip(segments,path):
        if not row:
            continue
        begin=F(str(segment['begin_beat']))
        beats=[F(str(cell['beat']))-begin for cell in segment['source_events']]
        if len(beats)!=len(row['events']):
            raise ValueError('Fit path no longer matches its source attack grid')
        end=max(end,begin+mapped_end(row,beats))
    return end


def fit_terminal_tail_safe(path,segments):
    """Reject an absolute end overrun before the expensive terminal gate."""
    if not segments or 'cells' not in segments[-1] or not segments[-1].get('cells'):
        return True
    chart_end=F(str(segments[-1]['cells'][-1]['end_beat']))
    return fit_path_occupation(path,segments)<=chart_end+F(1,10**7)


def endpoints(row):
    def key(event):
        return [int(t[0]) for t in event['objects'] if t[0] in '12345678']
    return key(row['events'][0]),key(row['events'][-1])


def slide_heads(row):
    return sum(any(s in t for s in ('-','<','>','p','q','s','z','w','v','V')) for e in row['events'] for t in e['objects']) if row else 0


FAMILY_FIELDS=(('slides',2),('holds',3),('touches',4),('each',5),('breaks',8))


def phrase_rhythm_profile(audio,start,end,bins=32,*,evidence=None):
    """Local onset accents on a fixed eight-beat phrase, independent of gain."""
    if end<=start or len(audio)==0:return None
    if evidence is not None and len(evidence)==len(audio):
        onset=np.maximum(np.asarray(evidence,dtype=np.float32),0.)
    else:
        onset=np.expm1(np.maximum(audio[:,76],0))
    values=np.zeros(bins,dtype=np.float32)
    for slot in range(bins):
        when=start+slot*(end-start)/bins
        frame=round(when*SR/HOP)
        left=max(0,frame-2);right=min(len(onset),frame+3)
        if right>left:values[slot]=float(onset[left:right].max())
    floor=float(np.quantile(values,.2));ceiling=float(np.quantile(values,.9))
    if ceiling-floor<1e-5:return None
    return np.clip((values-floor)/(ceiling-floor),0,1)


def phrase_rhythm_cost(profile,row):
    """Penalize missed accents and attacks placed away from song accents."""
    if profile is None or not row['events']:return 0.
    slots={min(len(profile)-1,max(0,round(float(F(event['beat']))/8*len(profile))))
           for event in row['events']}
    attacks=float(np.mean([profile[slot] for slot in slots]))
    strong=np.flatnonzero(profile>=max(.55,float(np.quantile(profile,.8))))
    coverage=float(np.mean([any(min(abs(slot-peak),len(profile)-abs(slot-peak))<=1
                                for slot in slots) for peak in strong])) if len(strong) else 1.
    return 2.5*(1.-attacks)+1.5*(1.-coverage)


def phrase_repeat_cost(path,row):
    """Soft novelty: retain a donor when necessary, but avoid a whole song of copies."""
    source=donor_id(row)
    occurrences=sum(previous is not None and donor_id(previous)==source for previous in path)
    return 2.*occurrences*occurrences


def donor_id(row):
    return row.get('source_id',row['id'])


def retrieval_diversity(path):
    """Expose donor repetition separately from the model's training loss."""
    rows=[row for row in path if row]
    if not rows:return dict(phrases=0,unique_donors=0,unique_motifs=0,max_donor_reuse=0)
    donor_counts=Counter(donor_id(row) for row in rows)
    return dict(phrases=len(rows),unique_donors=len(donor_counts),
                unique_motifs=len({row['motif'] for row in rows}),
                max_donor_reuse=max(donor_counts.values()),
                adjacent_same_motif=sum(a['motif']==b['motif'] for a,b in zip(rows,rows[1:])))


def style_sources_for_path(segments,path):
    return [
        dict(
            designer=row.get('designer') if row else None,
            source_chart=row.get('source_chart') if row else None,
            source_bpm=row.get('bpm') if row else None,
            target_bpm=segment.get('bpm'),
            motif=row.get('motif') if row else None,
        )
        for segment,row in zip(segments,path)
    ]


def family_count(row,family):
    if family=='breaks':
        return sum('b' in text for event in row['events'] for text in event['objects'])
    return int(row['stats'][family])


def required_families(composer):
    if not composer.band:return []
    return [(family,index) for family,index in FAMILY_FIELDS
            if not (family=='touches' and composer.chart_type!='dx')
            and composer.band['q05'][index]>0]


def tempo_compatible_candidates(rows,indices,bpm,required=(),minimum=8):
    """Prefer an actual nearby-tempo official pool, preserving family coverage.

    Widen only if the verified bank is too sparse; downstream tempo and strain
    penalties still apply and the caller records that fallback explicitly.
    """
    def pool(ratio):
        return [i for i in indices if abs(math.log2(max(1.,rows[i]['bpm'])/max(1.,bpm)))<=math.log2(ratio)]
    def covers(items):
        return all(any(family_count(rows[i],family)>0 for i in items) for family,_ in required)
    near=pool(1.3)
    if len(near)>=minimum and covers(near):return near
    # Limited data may need a wider donor pool, but never silently retrieve
    # a half/double-tempo geometry merely because its aggregate vector fits.
    wider=pool(1.5)
    return wider if wider and covers(wider) else []


def profile_counts(path,families):
    rows=[row for row in path if row]
    return (sum(row['stats']['objects'] for row in rows),
            sum(row['stats']['attacks'] for row in rows),
            *(sum(family_count(row,family) for row in rows) for family,_ in families))


def profile_deficits(counts,composer,families):
    objects,attacks,*totals=counts
    deficits={}
    for (family,index),total in zip(families,totals):
        denominator=attacks if family=='each' else objects
        # The final quality gate permits one-object rounding slack for shares.
        slack=0 if family=='each' else 1
        missing=composer.band['q05'][index]*denominator-total-slack
        if missing>1e-9:deficits[family]=missing
    return deficits


def profile_floor_deficits(path,composer):
    families=required_families(composer)
    return profile_deficits(profile_counts(path,families),composer,families) if families else {}


def ending_profile_cost(counts,fields,beats,band):
    """Measure whole-chart budget errors in notes, using the publication denominators."""
    objects,attacks,*amounts=counts
    cost=0.
    for field,amount in enumerate((attacks,objects)):
        low=math.expm1(band['q05'][field])*beats
        high=math.expm1(band['q95'][field])*beats
        cost+=max(0.,low-amount,amount-high)**2
    for (family,field),amount in zip(fields,amounts):
        denominator=attacks if family=='each' else objects
        slack=0 if family=='each' else 1
        low=band['q05'][field]*denominator-slack
        high=band['q95'][field]*denominator+slack
        cost+=max(0.,low-amount,amount-high)**2
    return cost


def audio_count_budgets(composer,audio,segments,banned):
    """Reserve feasible attack/object counts using the candidates on this song's clock."""
    candidates={}
    capacities=np.zeros((len(segments),2,2),np.float64)
    for index,segment in enumerate(segments):
        if segment.get('silence'):continue
        choices,target=composer.shortlist(audio,segment['start_seconds'],segment['end_seconds'],
            segment['bpm'],count=None,banned=banned.get(index,set()),audio_end=index==len(segments)-1,
            note_end_seconds=segment.get('note_end_seconds'),source_beats=None)
        candidates[index]=(choices,target)
        if choices:
            counts=[(row['stats']['attacks'],row['stats']['objects']) for _,row in choices]
            capacities[index]=(np.min(counts,axis=0),np.max(counts,axis=0))
    if not candidates:return candidates,{}
    beat_count=math.ceil((segments[-1]['end_seconds']-segments[0]['start_seconds'])*segments[0]['bpm']/60)
    # The simple-grid closing cell can extend the exported chart by less than a beat.
    lower=np.expm1(composer.band['q05'][:2])*beat_count
    upper=np.expm1(composer.band['q95'][:2])*(beat_count+1)
    cumulative=capacities.cumsum(axis=0)
    total_min,total_max=cumulative[-1]
    composer.audio_count_budget=dict(
        fields=['attacks','objects'],minimum_by_shortlist=total_min.astype(int).tolist(),
        maximum_by_shortlist=total_max.astype(int).tolist(),
        target_lower=lower.tolist(),target_upper=upper.tolist())
    limits={}
    for index in candidates:
        current_min,current_max=cumulative[index]
        fraction=np.divide(current_max-current_min,total_max-total_min,
                           out=np.zeros(2),where=total_max>total_min)
        # Give elastic sections their share of the required extra notes.
        # Silence and fixed-count phrases contribute no spare capacity.
        soft_min=current_min+np.maximum(0,lower-total_min)*fraction
        soft_max=current_max-np.maximum(0,total_max-upper)*fraction
        hard_min=lower-(total_max-current_max)
        hard_max=upper-(total_min-current_min)
        limits[index]=(soft_min.tolist(),soft_max.tolist(),hard_min.tolist(),hard_max.tolist())
    return candidates,limits


def select_diverse_candidates(ranked,required,limit):
    if not ranked or limit<=0:
        return []
    from when_what_where import geometry_key
    selected=[];seen=set();exact_motifs=set()
    geometry_counts=Counter()
    song_counts=Counter()

    def accept(item, geometry_limit=None, song_limit=None):
        _,row=item
        if len(selected)>=limit or row['id'] in seen:
            return False
        exact=(row['motif'],row['bpm']) if 'motif' in row and 'bpm' in row else None
        if exact is not None and exact in exact_motifs:
            return False
        if 'where_geometry' not in row:
            row['where_geometry']=(geometry_key(row['events']) if row.get('events')
                                   else row.get('motif',row['id']))
        geometry=row['where_geometry']
        song=row.get('song') or row['id']
        if geometry_limit is not None and geometry_counts[geometry]>=geometry_limit:
            return False
        if song_limit is not None and song_counts[song]>=song_limit:
            return False
        selected.append(item)
        seen.add(row['id'])
        if exact is not None:exact_motifs.add(exact)
        geometry_counts[geometry]+=1
        song_counts[song]+=1
        return True

    # Required note families retain a viable candidate even when the nearest
    # phrases are all taps. Count these and the best result in both quotas.
    accept(ranked[0])
    families=[[item for item in ranked if family_count(item[1],family)>0] for family,_ in required]
    for items in families:
        if items and not any(item[1]['id'] in seen for item in items):
            accept(items[0])
    sparse=sorted((item for item in ranked if 'objects' in item[1]['stats']),
                  key=lambda item:item[1]['stats']['objects'])
    if sparse:
        accept(sparse[0])

    reservation_limit=max(len(selected),limit//3)
    for items in [*families,sparse]:
        added=0
        for item in items:
            if len(selected)>=reservation_limit or added>=2:
                break
            added+=accept(item,2,3)
    for item in ranked:
        if len(selected)>=reservation_limit:
            break
        accept(item,2,3)

    # First admit a different authored source and a different D8 geometry,
    # then permit close relatives. Refill from the ranked list when the bank
    # is genuinely small; physical feasibility still chooses the final chart.
    for geometry_limit,song_limit in ((1,1),(2,3),(None,None)):
        for item in ranked:
            if len(selected)>=limit:
                break
            accept(item,geometry_limit,song_limit)
    return sorted(selected,key=lambda value:value[0])


def configuration_transition_cost(previous,row,previous_target,target,scale):
    """Compare a donor-to-donor change with the audio-conditioned target change.

    A quiet verse to expressive chorus may require a *change* in density or
    element mix; two individually close phrases can still have the wrong arc.
    Keep this a soft ranking cost so verified playability remains dominant.
    """
    fields=(0,1,2,3,4,5,8)
    actual=np.asarray(row['y'])[list(fields)]-np.asarray(previous['y'])[list(fields)]
    desired=np.asarray(target)[list(fields)]-np.asarray(previous_target)[list(fields)]
    units=np.maximum(np.asarray(scale)[list(fields)],.05)
    return float(np.minimum(np.abs(actual-desired)/units,3).mean())


def fit_future_cost(row,target,next_choices,next_target,scale,hand_join=None):
    """Look one source-locked phrase ahead without reading target notes.

    The next shortlist has already been constrained to the source attack grid.
    Its best compatible continuation informs the current choice; final joins
    still go through the full transition critic and whole-chart audit.
    """
    if not next_choices:return 0.
    tail=endpoints(row)[1]
    costs=[]
    # Bound this advisory preview; the actual beam still evaluates all joins.
    nearby=next_choices[:8] if hand_join is not None else next_choices
    for local,next_row in nearby:
        transition=configuration_transition_cost(row,next_row,target,next_target,scale)
        if hand_join is not None:
            motion=.36*hand_join(next_row)
        else:
            head=endpoints(next_row)[0]
            motion=(.12*sum(min(min((a-b)%8,(b-a)%8) for b in tail) for a in head)/len(head)
                    if tail and head else 0.)
        costs.append(.25*transition+motion+.08*min(local,10.))
    return min(costs)


def prune_beam(states,composer,width=12):
    """Keep good paths plus evidence-carrying paths for minority families."""
    ordered=sorted(states,key=lambda state:state[0])
    families=required_families(composer)
    selected=ordered[:max(1,width-len(families))]
    if families and ordered:
        # Most candidates share a beam prefix and differ only in the last phrase.
        prefixes={}
        last_rows={}
        counts={}
        for state in ordered:
            path=state[1]
            key=tuple(id(row) for row in path[:-1])
            if key not in prefixes:
                prefixes[key]=profile_counts(path[:-1],families)
            last=id(path[-1]) if path else None
            if last not in last_rows:
                last_rows[last]=profile_counts(path[-1:],families)
            counts[id(state)]=tuple(a+b for a,b in zip(prefixes[key],last_rows[last]))
        for position,(family,index) in enumerate(families,2):
            target=composer.band['q05'][index]
            def family_key(state):
                profile=counts[id(state)]
                denominator=profile[1 if family=='each' else 0]
                share=profile[position]/max(1,denominator)
                return max(0.,target-share),state[0]
            selected.append(min(ordered,key=family_key))
        selected.append(min(ordered,key=lambda state:(
            sum(v*v for v in profile_deficits(counts[id(state)],composer,families).values()),state[0])))
    unique=[];seen=set()
    # Family representatives can coincide with each other and with the best
    # path. Refill their unused slots from the ranked alternatives.
    for state in chain(sorted(selected,key=lambda state:state[0]),ordered):
        signature=tuple(row['id'] if row else None for row in state[1])
        if signature in seen:continue
        seen.add(signature);unique.append(state)
        if len(unique)>=width:break
    return sorted(unique,key=lambda state:state[0])[:width]


def _placement_tiers(states):
    primary, reflected = [], []
    for state in states:
        (reflected if is_fallback_mirror(state[1][-1]) else primary).append(state)
    return primary, reflected


def prune_with_reserve(states, composer, harness=None, width=16):
    """Keep intentional A' echoes with regular choices, ahead of fallback mirrors."""
    from planning_harness import CheckBudgetExhausted, PlanningExhausted
    primary, reflected = _placement_tiers(states)
    if harness is None:
        return prune_beam(primary or reflected,composer,width)
    def select(batch, width):
        return prune_beam(batch,composer,width)
    if primary:
        try:
            return harness.prune(primary,select,width=width)
        except CheckBudgetExhausted:
            raise
        except PlanningExhausted:
            if not reflected or harness.checker.calls >= harness.checker.limit:
                raise
    return harness.prune(reflected,select,width=width)


def _repeat_reference(segments, index, memory):
    segment = segments[index]
    repeat = segment.get('repeated_from')
    if memory is not None:
        if index in memory.links:
            repeat = memory.links[index][0]
        elif segment.get('repeat_evidence') != 'label_phase_acoustics':
            return None
    if not isinstance(repeat, int) or not 0 <= repeat < index or segments[repeat].get('silence'):
        return None
    labels = {segment.get('semantic_label'), segments[repeat].get('semantic_label')} - {None, 'unknown'}
    return repeat if len(labels) <= 1 else None


def _carry_openings(candidates, index, segments, hand_flow, guard):
    """Preview diverse next attacks only for free-clock Audio with real carry."""
    if not getattr(hand_flow, 'performance', False) or index + 1 not in candidates:
        return ()
    next_index = index + 1
    boundary = segments[next_index]['start_seconds']
    # Selection costs are computed for these rows later anyway. Avoid scoring
    # the next shortlist at all when no contact can reach its downbeat.
    for _, row in candidates[index][0]:
        hand_flow.phrase(index, segments[index], row)
        if hand_flow.last_release[index, row['id']] > boundary + 1e-6:
            break
    else:
        return ()
    following = segments[next_index]
    def local(item):
        cost, row = item
        cost += hand_flow.selection_cost(next_index, following, row)
        if guard is not None:
            cost += guard.boundary(next_index, following, row)[2]
        return cost
    regular = [item for item in candidates[next_index][0] if not is_fallback_mirror(item[1])]
    rows = []
    seen = set()
    for _, row in sorted(regular, key=local):
        donor = donor_id(row)
        if donor in seen:
            continue
        seen.add(donor)
        rows.append(row)
        if len(rows) == 6:
            break
    return rows


def sequence_plan(composer,audio,segments,banned,attempt,locked=None,reference_slides=None,*,fit_recovery_choices=None,fit_bias=()):
    # Beam states carry donor history and tail occupancy across phrase edges.
    beam=[(0.,[],Counter(),Counter())];targets=[]
    expression = getattr(composer, 'section_expression', None)
    section_keys = [expression.section_key(s['start_seconds'], s['end_seconds'])
                    for s in segments] if expression is not None else [None] * len(segments)
    prepared={} if fit_recovery_choices is None else fit_recovery_choices
    locked_choices={}
    for index,segment in enumerate(segments):
        if (fit_recovery_choices is None and segment.get('source_events') and
                not (locked and index in locked)):
            anchors=segment['source_events']
            clock=(tuple((float(F(c['start'])),c['bpm']) for c in anchors)
                   if all('start' in c for c in anchors) else None)
            prepared[index]=composer.shortlist(audio,segment['start_seconds'],segment['end_seconds'],segment['bpm'],
                count=len(anchors),banned=banned.get(index,set()),
                source_beats=[F(c['beat'])-segment['begin_beat'] for c in anchors],
                tail_limit_beats=fit_source_tail_limit(segments,index),
                **({'source_clock':clock} if clock is not None else {}))
    if fit_recovery_choices is None and prepared and hasattr(composer,'fit_audit_source'):
        screen_fit_choices(composer,segments,prepared,banned)
    if getattr(composer,'planning_harness',None) is not None and hasattr(composer,'locked_when_audit_root'):
        for index,segment in enumerate(segments):
            if not segment.get('when_beats') or (locked and index in locked):
                continue
            prepared[index]=composer.shortlist(
                audio,segment['start_seconds'],segment['end_seconds'],segment['bpm'],
                count=None,banned=banned.get(index,set()),locked_beats=segment['when_beats'],source_beats=None,
                audio_end=index==len(segments)-1,note_end_seconds=segment.get('note_end_seconds'))
        screen_mapped_choices(
            composer,prepared,banned,'locked_when',composer.locked_when_audit_root,{},
            lambda index,row: render_locked_when_audit(composer,segments[index],row),
            recover=lambda i,target: locked_when_recovery_choices(composer,segments[i],target))
    # Both fixed-clock modes can inspect the next mapped phrase before choosing
    # a configuration for the current one.
    future={}
    if prepared:
        for index in prepared:
            following=next((j for j in range(index+1,len(segments)) if j in prepared),None)
            if following is not None:future[index]=following
    hand_flow=getattr(composer,'hand_flow',None)
    guard=getattr(composer,'tempo_guard',None)
    memory=getattr(composer,'phrase_memory',None)
    music=getattr(composer,'music_plan',None)
    families=required_families(composer)
    if composer.band:
        total_beats=sum(max(0,(s['end_seconds']-s['start_seconds'])*s['bpm']/60) for s in segments)
        maximums=[math.expm1(composer.band['q95'][field])*total_beats for field in (0,1)]
        last_active=max((i for i,s in enumerate(segments) if not s.get('silence') and
                         s.get('source_events',True)!=[] and s.get('when_beats')!=()),default=-1)
        all_fields=[pair for pair in FAMILY_FIELDS if pair[0]!='touches' or composer.chart_type=='dx']
    audio_candidates,count_limits={},{}
    if composer.band and segments and not locked and all(
            'source_events' not in s and 'when_beats' not in s for s in segments):
        audio_candidates,count_limits=audio_count_budgets(composer,audio,segments,banned)
    plan=getattr(composer,'section_plan',None)
    passage=None
    if plan and plan.parts and audio_candidates:
        passage=PassageSearch(plan,segments,audio_candidates,composer)
    index=0;frontiers={}
    while index<len(segments):
        segment=segments[index]
        targets=targets[:index]
        count=len(segment['source_events']) if 'source_events' in segment else None
        if segment.get('silence') or count==0 or segment.get('when_beats') == ():
            beam=[(score,path+[None],used,songs) for score,path,used,songs in beam]
            targets.append(None);index+=1;continue
        if locked and index in locked:
            choices=[(0.,locked[index])]
            target=composer.target(audio,segment['start_seconds'],segment['end_seconds'],segment['bpm'])
        elif index in prepared:
            choices,target=prepared[index]
        elif index in audio_candidates:
            choices,target=audio_candidates[index]
        else:
            frozen = {'locked_beats':segment['when_beats']} if 'when_beats' in segment else {}
            choices,target=composer.shortlist(audio,segment['start_seconds'],segment['end_seconds'],segment['bpm'],
                                              count=count,banned=banned.get(index,set()),
                                              audio_end='source_events' not in segment and index==len(segments)-1,
                                              note_end_seconds=segment.get('note_end_seconds'),
                                              source_beats=[float(F(c['beat'])-segment['begin_beat']) for c in segment['source_events']] if 'source_events' in segment else None,
                                              **frozen)
        targets.append(target.tolist());next_beam=[]
        if passage and index in plan.answers:
            answer=plan.answers[index]
            echoes=planned_echoes(index,answer,beam,choices,composer,target,banned.get(index,set()))
            passage.register_echoes(index,segment,echoes,composer.music_plan)
            choices=choices+echoes
        # A proposed ABAC may lose. Keep eligible cross-phrase answers in the same beam.
        if memory is not None and count and not (locked and index in locked):
            choices=choices+memory.fit_returns(index,beam,choices,composer,target,banned.get(index,set()))
        if guard is not None:
            choices=[(cost,row) for cost,row in choices if guard.fits(index,row,segment['bpm'])]
            incoming={row['id']:guard.boundary(index,segment,row)[0] for _,row in choices}
        # Accumulate a short span within a section so one attractive phrase
        # cannot erase the intended mix of configurations on its own.
        section_history = []
        if section_keys[index] is not None:
            for j in range(index - 1, max(-1, index - 4), -1):
                if section_keys[j] != section_keys[index] or targets[j] is None:
                    break
                section_history.append(j)
        if section_history:
            fixed_clock = count is not None or 'when_beats' in segment or expression.fixed_attacks
            fields = [2, 3, 8, 9, 10] if fixed_clock else [0, 1, 2, 3, 8, 9, 10]
            units = np.maximum(np.asarray(composer.ys)[fields], .05)
            section_goal = np.asarray([targets[j] for j in section_history])[:, fields].sum(axis=0)
            section_deltas = {id(row): np.clip((np.asarray(row['y'])[fields] - target[fields]) / units, -3., 3.)
                              for _, row in choices}
        pulse=pulse_costs(music,index,segment,choices)
        row_costs={}
        pressure_by_choice={}
        following=future.get(index)
        carry_openings = (_carry_openings(audio_candidates,index,segments,hand_flow,guard)
                          if index in audio_candidates else ())
        if following is not None:
            next_choices,next_target=prepared[following]
            next_choices=[item for item in next_choices if not is_fallback_mirror(item[1])] or next_choices
        for _,row in choices:
            cost=0.
            if hand_flow is not None:
                pressure=hand_flow.pressure(index,segment,row)
                pressure_by_choice[row['id']]=pressure
                cost=hand_flow.selection_cost(index,segment,row)+pressure.local_cost(float(target[5]))
                if count and getattr(hand_flow,'performance',False):
                    cost += hand_flow.fit_peak_penalty(index,segment,row)
                elif index in audio_candidates and getattr(hand_flow,'performance',False):
                    # Keep one wide reach from being bought by a succession
                    # of small musical credits. Ordinary motion stays linear.
                    peak=hand_flow.peak_costs.get((index,row['id']),0.)
                    if peak>=2.5:
                        cost+=min(6.,1.5*peak)
            if carry_openings:
                cost+=hand_flow.carry_cost(index,segment,row,segments[index+1],carry_openings)
            if guard is not None:
                cost+=guard.boundary(index,segment,row)[2]
            if following is not None:
                hand_join=(partial(hand_flow.seam,index,segment,row,following,segments[following])
                           if hand_flow is not None else None)
                cost+=fit_future_cost(row,target,next_choices,next_target,composer.ys,
                                      hand_join)
            if music is not None:
                cost+=.65*music.cost(index,row)
            row_costs[row['id']]=cost+pulse.get(row['id'],0.)
        if 'when_beats' in segment:
            locked_choices[index]=[item for item in choices if not is_fallback_mirror(item[1])] or choices
        ending=bool(composer.band) and index==last_active
        budget=count_limits.get(index)
        tracked=all_fields if ending else families
        choice_profiles={id(row):profile_counts([row],tracked) for _,row in choices} if composer.band else {}
        ending_beats={}
        if ending:
            if segments[-1].get('cells'):
                end=float(F(segments[-1]['cells'][-1]['end_beat']))
                ending_beats={id(row):end for _,row in choices}
            else:
                requested_end=math.ceil((segments[-1]['end_seconds']-segments[0]['start_seconds'])*segment['bpm']/60)
                for _,row in choices:
                    last_beat=F(segment.get('begin_beat',0))+F(row['events'][-1]['beat'])
                    ending_beats[id(row)]=float(last_beat+max(1,math.ceil(requested_end-last_beat)))
        choice_slides={id(row):slide_heads(row) for _,row in choices} if reference_slides or fit_recovery_choices is not None else {}
        expected_slides=math.ceil(sum(reference_slides[:index+1])*.75) if reference_slides else 0
        score_motifs=count is None
        choice_motifs={id(row):phrase_motifs(row) for _,row in choices} if score_motifs else {}
        repeat = _repeat_reference(segments, index, memory)
        spacing=prepare_spacing(index,segments,section_keys,targets,choices,composer)
        continuity=prepare_join(music,index,segments,choices)
        choice_donors={id(row):donor_id(row) for _,row in choices}
        transition_costs={}
        check_bars = hasattr(memory,'tiling_cost') and 'when_beats' not in segment
        wants_answer = check_bars and any(row.get('abac_style') and not is_fallback_mirror(row)
                                           for _,row in choices)
        for score,path,used,songs in beam:
            prefix_profile=profile_counts(path,tracked) if composer.band else ()
            prefix_slides=sum(slide_heads(row) for row in path) if reference_slides else 0
            donor_counts=Counter(donor_id(row) for row in path if row is not None)
            where_counts=Counter(old['where_geometry'] for old in path if old and 'where_geometry' in old)
            recent_pressure=()
            context=()
            if hand_flow is not None:
                carried_contacts,_=hand_flow.frontier(segments,path,index)
                if passage:
                    context=held_context(segments,path,index,hand_flow,carried_contacts)
                recent_pressure=tuple(
                    hand_flow.pressure(j,segments[j],path[j]) if path[j] is not None else None
                    for j in range(len(path)-1,max(-1,len(path)-4),-1))
            designers={row['designer'] for row in path if row and row.get('designer')}
            previous_index=next((j for j in range(len(path)-1,-1,-1) if path[j] is not None),None)
            previous=path[previous_index] if previous_index is not None else None
            previous_designer=previous.get('designer') if previous else None
            adjacent_gap=(previous is not None and
                          segment['start_seconds']-segments[previous_index]['end_seconds'] < 1.5)
            if guard is not None and previous:
                outgoing_edge=guard.outgoing(segments,path)
            has_reference=repeat is not None and path[repeat] is not None
            recent_motifs=tuple(motif for old in path[-2:] for motif in phrase_motifs(old)) if score_motifs else ()
            reference_motifs=phrase_motifs(path[repeat]) if score_motifs and has_reference else None
            if section_history:
                section_actual = np.asarray([path[j]['y'] for j in section_history])[:, fields].sum(axis=0)
                section_error = (section_actual - section_goal) / units
                current_error = np.abs(section_error).mean()
            touch_costs=spacing(path) if spacing else {}
            continuity_costs=continuity(path[-1]) if continuity else {}
            for local,row in choices:
                echo=row.get('section_echo')
                if echo and ((path[-1] and path[-1].get('section_echo')) or
                             not path[echo['segment']] or path[echo['segment']]['id']!=echo['source']):
                    continue
                callback=row.get('bar_return')
                if callback and (not has_reference or path[repeat]['id']!=callback['source']):
                    continue
                join_cost=0.
                if guard is not None and previous:
                    join_cost=guard.join_cost(outgoing_edge,incoming[row['id']])
                    if join_cost is None:continue
                if previous and count is None and not getattr(composer,'external_when',False):
                    gap=(F(str(segment['begin_beat']))+F(row['events'][0]['beat'])
                         -F(str(segments[previous_index]['begin_beat']))-F(previous['events'][-1]['beat']))
                    if not audio_grid_supported(gap):continue
                cost=score+local+.5*used[row['motif']]+.1*songs[row['song']]
                occurrences=donor_counts[choice_donors[id(row)]]
                cost+=2.*occurrences*occurrences
                cost+=row_costs[row['id']]+join_cost
                if passage:
                    cost+=passage.cost(index,path[-1] if path else None,row)
                    cost+=passage.prefix_cost(index,path,row,context,hand_flow,segment)
                cost+=touch_costs.get(row['id'],0.)+continuity_costs.get(row['id'],0.)
                if memory is not None:
                    cost+=memory.cost(index,path,row)
                    if check_bars:
                        cost+=memory.tiling_cost(index,path,row,wants_answer=wants_answer)
                if section_history:
                    cost += .85 * (np.abs(section_error + section_deltas[id(row)]).mean() - current_error)
                if hand_flow is not None:
                    cost+=pressure_by_choice[row['id']].continuation_cost(recent_pressure)
                if score_motifs:
                    cost+=configuration_reuse_cost(choice_motifs[id(row)],recent_motifs,reference_motifs)
                elif 'where_geometry' in row:
                    # Count complete structures even if their source or D8 placement differs.
                    cost+=where_counts[row['where_geometry']]
                if reference_slides:
                    # Preserve composition during repair, not merely reject a
                    # depleted chart after searching all its phrases.
                    actual=prefix_slides+choice_slides[id(row)]
                    slide_deficit = max(0,expected_slides-actual)
                    if 'when_beats' in segment:
                        # A dense locked grid can make Slide-rich paths rarer.
                        # Preserve them during search, not only at the final
                        # 75% publication threshold.
                        cost+=12.*slide_deficit
                    else:
                        cost+=2.*slide_deficit
                if fit_recovery_choices is not None:
                    # Restore the deficient family while building a compatible path.
                    if fit_bias:
                        for family,bound,direction in fit_bias:
                            if family=='objects':
                                expected=math.expm1(bound)*row['beats']
                                actual=row['stats']['objects']
                            else:
                                expected=bound*row['stats']['attacks' if family=='each' else 'objects']
                                actual=family_count(row,family)
                            cost+=3.*direction*(expected-actual)
                    else:
                        lower=composer.band['q05'][2]
                        cost+=3.*(lower*row['stats']['objects']-choice_slides[id(row)])
                if previous:
                    if adjacent_gap:
                        transition=composer.transition_risk(previous,row)
                        # The checker-supervised head sees the concatenated timing,
                        # including slide/hold occupation across this boundary.
                        # Strongly demote, rather than silently repair, unsafe joins.
                        cost+=12*transition
                    if hand_flow is not None:
                        effort = hand_flow.join(carried_contacts,index,segment,row)
                        cost += 2.6*effort
                        if count and guard is not None and getattr(hand_flow,'performance',False):
                            cost += guard.rapid_join_penalty(index,effort)
                    elif adjacent_gap:
                        incoming,outgoing=endpoints(row)[0],endpoints(previous)[1]
                        if incoming and outgoing:
                            motion=sum(min(min((a-b)%8,(b-a)%8) for b in outgoing) for a in incoming)/len(incoming)
                            cost+=.12*motion
                    if adjacent_gap:
                        cost+=max(0,float(previous['y'][-2]))*.6
                        if row['motif']==previous['motif']:cost+=2
                    if adjacent_gap and previous_index==index-1 and targets[previous_index] is not None:
                        # D8 variants share the same invariant feature vector.
                        key=(id(previous['y']),id(row['y']))
                        if key not in transition_costs:
                            transition_costs[key]=configuration_transition_cost(previous,row,targets[previous_index],target,composer.ys)
                        cost+=.75*transition_costs[key]
                    current_designer=row.get('designer')
                    if previous_designer and current_designer and previous_designer!=current_designer:
                        cost+=.45
                    designer_count=len(designers)+bool(current_designer and current_designer not in designers)
                    if designer_count>3:
                        cost+=.12*(designer_count-3)
                if composer.band:
                    counts=tuple(a+b for a,b in zip(prefix_profile,choice_profiles[id(row)]))
                    objects,attacks=counts[:2]
                    if budget:
                        soft_min,soft_max,hard_min,hard_max=budget
                        for field,amount in enumerate((attacks,objects)):
                            cost+=.5*max(0.,soft_min[field]-amount,amount-soft_max[field])**2
                            cost+=4.*max(0.,hard_min[field]-amount,amount-hard_max[field])**2
                    # Song-level upper budgets, not a uniform per-phrase cap:
                    # chorus peaks remain possible by saving budget elsewhere.
                    for value,maximum in zip((attacks,objects),maximums):
                        cost+=4*max(0,value-maximum)**2
                    # Maintain a running official-profile floor. This prevents
                    # the safety scorer from winning by selecting nearly empty
                    # Touch/Break/Hold phrases throughout the song.
                    deficits=profile_deficits(counts,composer,tracked)
                    # q05 is a whole-song acceptance floor. Dividing this
                    # penalty by prefix length made it *weaker* near the end,
                    # exactly when a missing minority family must be recovered.
                    for family,deficit in deficits.items():
                        # The allowed one-object rounding slack was already
                        # removed in profile_deficits. Even a residual .01
                        # still needs one complete object before publication.
                        shortfall=max(1.,deficit) if audio_candidates else deficit
                        cost+=(1.5 if family=='each' else 3.)*shortfall**2
                    if ending:
                        cost+=4.*ending_profile_cost(counts,tracked,ending_beats[id(row)],composer.band)
                if has_reference:
                    if memory is None and not score_motifs and row['motif']!=path[repeat]['motif']:
                        cost+=.9
                    cost+=.25*float(np.mean(np.abs(row['y'][:9]-path[repeat]['y'][:9])/composer.ys[:9]))
                if attempt>1:cost+=float(composer.random.uniform(0,.25))
                u=used.copy();u[row['motif']]+=1;s=songs.copy();s[row['song']]+=1
                next_beam.append((cost,path+[row],u,s))
        if index and next_beam and getattr(hand_flow,'performance',False):
            # Cover the entire beam, plus every path that can enter it
            # under the maximum four-point surcharge. Prefix and family
            # checks can still draw on the wider pool during recovery.
            from heapq import nsmallest
            threshold = nsmallest(16, (state[0] for state in next_beam))[-1] + 4.
            pair_costs = {}
            for pos,(score,path,used,songs) in enumerate(next_beam):
                if score > threshold or not path[-2]:
                    continue
                key = path[-2]['id'], path[-1]['id']
                if key not in pair_costs:
                    pair_costs[key] = hand_flow.phrase_pair_cost(index,segments,path[-2],path[-1])
                next_beam[pos] = (score+pair_costs[key],path,used,songs)
        harness=getattr(composer,'planning_harness',None)
        if harness is None:
            if not next_beam:
                from planning_harness import PlanningExhausted
                raise PlanningExhausted(f'片段 {index+1} 没有符合 4/8/12/16/24 分网格与前段衔接的完整配置')
            beam=prune_with_reserve(next_beam,composer)
        else:
            from planning_harness import PlanningExhausted
            try:
                beam=prune_with_reserve(next_beam,composer,harness)
            except PlanningExhausted as exc:
                if harness.checker.calls>=harness.checker.limit:raise
                if len(getattr(harness,'backtracks',()))>=64:
                    raise PlanningExhausted(f'第 {index+1} 段达到局部回溯上限：{exc}') from exc
                for pivot in range(index-1,max(-1,index-5),-1):
                    alternatives=frontiers.get(pivot,[])
                    if not alternatives:continue
                    try:replacement=prune_with_reserve(alternatives,composer,harness)
                    except PlanningExhausted:
                        if harness.checker.calls>=harness.checker.limit:raise
                        frontiers[pivot]=[];continue
                    chosen={id(state) for state in replacement}
                    frontiers[pivot]=[state for state in alternatives if id(state) not in chosen]
                    frontiers={k:v for k,v in frontiers.items() if k<=pivot}
                    event=dict(blocked_segment=index+1,resume_segment=pivot+2)
                    harness.backtracks=getattr(harness,'backtracks',[])+[event]
                    print(json.dumps(dict(stage='planning_backtrack',**event)),flush=True)
                    beam=replacement;index=pivot+1
                    break
                else:
                    raise PlanningExhausted(f'第 {index+1} 段在前四段回溯范围内没有可行衔接：{exc}') from exc
                continue
            chosen={id(state) for state in beam}
            frontiers[index]=[state for state in next_beam if id(state) not in chosen]
            frontiers={k:v for k,v in frontiers.items() if k>=index-4}
        index+=1
    feasible=[state for state in beam if not profile_floor_deficits(state[1],composer)]
    terminal_states=feasible or beam
    is_fit=bool(segments) and all('source_events' in segment and segment.get('cells') for segment in segments)
    if is_fit:
        tail_safe=[state for state in terminal_states if fit_terminal_tail_safe(state[1],segments)]
        if tail_safe:
            terminal_states=tail_safe
    if getattr(composer,'planning_harness',None) is not None:
        if locked_choices:
            from audio_when import restore_slide_budget
            harness=composer.planning_harness
            floor=math.ceil((harness.initial_slide_budget or 0)*.75)
            backup=restore_slide_budget(beam,locked_choices,segments,composer,floor,slide_heads,harness.checker,
                                        F(str(composer.when_offset)))
            if backup is not None:
                terminal_states=[backup,*terminal_states]
        harness=composer.planning_harness
        from planning_harness import PlanningExhausted
        try:
            return harness.finish(terminal_states,targets),targets
        except PlanningExhausted:
            # Keep the accepted prefix. The next ranked endings can still pass
            # whole-chart allocation and seam checks when the first beam fails.
            if (frontiers and harness.checker.calls<harness.checker.limit and
                    (harness.review_finalist is None or harness.finalist_checks<harness.finalist_limit)):
                last=max(frontiers)
                # The final quality gate can rule out a usable prefix. Only
                # then try mirrored endings within the same 32-slot reserve.
                slots=32
                for tier in _placement_tiers(frontiers[last]):
                    if (not slots or harness.checker.calls>=harness.checker.limit or
                            (harness.review_finalist is not None and harness.finalist_checks>=harness.finalist_limit)):
                        break
                    if not tier:
                        continue
                    reserve=prune_beam(tier,composer,width=slots)
                    slots-=len(reserve)
                    silence=[None]*(len(segments)-last-1)
                    endings=[(score,path+silence,used,songs) for score,path,used,songs in reserve]
                    if is_fit:
                        endings.sort(key=lambda state:not fit_terminal_tail_safe(state[1],segments))
                    harness.reserve_endings+=len(endings)
                    try:
                        return harness.finish(endings,targets),targets
                    except PlanningExhausted:
                        continue
            if (locked_choices and prepared and composer.band and harness.frontier is not None
                    and not getattr(composer,'external_when',False)
                    and harness.checker.calls<harness.checker.limit
                    and (harness.review_finalist is None or harness.finalist_checks<harness.finalist_limit)):
                # A small, fixed clock can be feasible yet leave the wrong
                # chord/hold mix in every ending. Reconsider earlier whole
                # phrases from the mapped, screened pool, never the anchors.
                last=max(locked_choices)
                final=segments[last]
                last_beat=F(final['begin_beat'])+F(final['when_beats'][-1])
                end=math.ceil((segments[-1]['end_seconds']-segments[0]['start_seconds'])*final['bpm']/60)
                duration=float(last_beat+max(1,math.ceil(end-last_beat)))
                repaired=repair_high_fit_profile(harness,terminal_states,prepared,segments,composer,targets,
                                                 duration=duration)
                if repaired is not None:
                    return repaired,targets
            if (audio_candidates and harness.checker.calls<harness.checker.limit and
                    (harness.review_finalist is None or harness.finalist_checks<harness.finalist_limit)):
                # A missing minority family cannot always be restored by
                # changing the ending. Stay on the same accepted attack grid.
                alternatives=audio_profile_alternatives(terminal_states,audio_candidates,segments,composer)
                if alternatives:
                    print(json.dumps(dict(stage='audio_profile_alternatives',count=len(alternatives))),flush=True)
                    return harness.finish(alternatives,targets),targets
            if not is_fit or not prepared:
                raise
            if fit_recovery_choices is not None:
                if getattr(composer,'level',0)>=14.8 and composer.band:
                    repaired=repair_high_fit_profile(harness,terminal_states,prepared,segments,composer,targets)
                    if repaired is not None:
                        return repaired,targets
                raise
            bias=()
            if getattr(composer,'level',0)>=14.8 and composer.band:
                bias=fit_profile_bias(harness,terminal_states[0][1],targets,composer.band)
            if not bias and (['DifficultyProfile'] not in harness.terminal_rejected or
                    not any('slides' in profile_floor_deficits(state[1],composer) for state in terminal_states)):
                raise
            print(json.dumps(dict(stage='fit_profile_recovery',families=[b[0] for b in bias] or ['slides'])),flush=True)
            return sequence_plan(composer,audio,segments,banned,attempt,locked,reference_slides,
                                 fit_recovery_choices=prepared,fit_bias=bias)
    return terminal_states[0][1],targets


def audio_profile_alternatives(states, candidates, segments, composer):
    """Try complete phrases for a missing family in free Audio generation.

    Prefer identical clocks and counts, then extra objects on the same
    clock. Only spare slots may add internal attacks, keeping all original
    instants, endpoints and ABAC decisions. All alternatives share twelve
    slots and one harness budget for all quality checks.
    """
    families=required_families(composer)
    if not families:
        return []
    flow=getattr(composer,'hand_flow',None)
    trials={}
    for score,path,_,_ in states[:2]:
        total=profile_counts(path,families)
        deficits=profile_deficits(total,composer,families)
        if not deficits:
            continue
        used=Counter(donor_id(r) for r in path if r)
        sources={r['section_echo']['segment'] for r in path if r and r.get('section_echo')}
        for index,(choices,_) in candidates.items():
            old=path[index]
            if not old or old.get('abac_style') or index in sources or old.get('section_echo'):
                continue
            prior=profile_counts([old],families)
            clock=tuple(F(e['beat']) for e in old['events'])
            baseline=next((cost for cost,r in choices if r['id']==old['id']),0.)
            for cost,row in choices:
                if (is_fallback_mirror(row) or row.get('abac_style') or
                        row['stats']['objects']<prior[0] or row['stats']['attacks']<prior[1] or
                        row['stats']['slides']<old['stats']['slides'] or
                        not any(family_count(row,f)>family_count(old,f) for f in deficits)):
                    continue
                proposed=tuple(F(e['beat']) for e in row['events'])
                if (proposed[0]!=clock[0] or proposed[-1]!=clock[-1] or
                        not set(clock).issubset(proposed)):
                    continue
                updated=tuple(n-a+b for n,a,b in zip(total,prior,profile_counts([row],families)))
                if profile_deficits(updated,composer,families):
                    continue
                changed=path[:index]+[row]+path[index+1:]
                key=tuple(r['id'] if r else None for r in changed)
                effort=flow.replacement_cost(segments,path,index,row) if flow else 0.
                added=updated[0]-total[0]+updated[1]-total[1]
                rank=score+cost-baseline+effort+2.*used[donor_id(row)]+added
                # A path can extend one beam's clock but exactly match another.
                # Deduplicate by the best tier before spending any check slots.
                priority=(proposed!=clock,added>0,rank)
                if key not in trials or priority<trials[key][0]:
                    trials[key]=(priority,(rank,changed,None,None))
    return [state for _,state in sorted(trials.values(),key=lambda item:item[0])[:12]]





def repair_high_fit_profile(harness,states,prepared,segments,composer,targets,*,duration=None):
    """Search complete replacements on the same clock after the profile rerank."""
    hand_flow=getattr(composer,'hand_flow',None)
    fields=FAMILY_FIELDS if composer.chart_type=='dx' else tuple(p for p in FAMILY_FIELDS if p[0]!='touches')
    if duration is None:
        duration=max(float(F(segments[-1]['cells'][-1]['end_beat'])),.001)
    lower,upper=composer.band['q05'],composer.band['q95']
    row_stats={}
    def counts(row):
        if id(row) not in row_stats:
            row_stats[id(row)]=profile_counts([row],fields)
        return row_stats[id(row)]

    def loss(total):
        objects,attacks,*families=total
        density=math.log1p(objects/duration)
        errors=[max(0.,lower[1]-density,density-upper[1]-1e-6)*duration]
        for (_,index),amount in zip(fields,families):
            denominator=max(1,attacks if index==5 else objects)
            slack=0 if index==5 else 1
            errors.append(max(0.,lower[index]*denominator-amount-slack,
                              amount-upper[index]*denominator-slack-1e-6*denominator))
        return sum(error*error for error in errors)

    ordered=[]
    for score,path,_,_ in states:
        total=profile_counts(path,fields)
        ordered.append((loss(total),score,path,total))
    ordered.sort(key=lambda item:item[:2])
    min_slides=math.ceil((harness.initial_slide_budget or 0)*.75)
    slide_slot=2
    for _,_,path,total in ordered[:2]:
        for _ in range(4):
            trials=[]
            current=loss(total)
            for index,(choices,_) in prepared.items():
                old=path[index]
                prior=counts(old)
                for score,row in choices:
                    if row['id']==old['id'] or is_fallback_mirror(row):
                        continue
                    replacement=tuple(base-old_count+new_count for base,old_count,new_count
                                      in zip(total,prior,counts(row)))
                    distance=loss(replacement)
                    if distance<current-1e-9 and replacement[slide_slot]>=min_slides:
                        trials.append((distance,score,index,row,replacement))
            trials.sort(key=lambda item:item[:3])
            found=None
            for begin in range(0,min(48,len(trials)),12):
                batch=[]
                for _,_,index,row,replacement in trials[begin:begin+12]:
                    candidate=path[:index]+[row]+path[index+1:]
                    try:
                        text=harness.render(candidate)
                    except ValueError:
                        continue
                    batch.append((candidate,replacement,text,index))
                if not batch:
                    continue
                reports=harness.checker.check_many([(text,'prefix',harness.frontier(candidate)-2.)
                                                    for candidate,_,text,_ in batch])
                finalists=[]
                for (candidate,replacement,text,index),report in zip(batch,reports,strict=True):
                    if not report['passed']:
                        continue
                    if harness.quality(text,candidate,targets)['passed']:
                        finalists.append((candidate,replacement,text,index))
                    if found is None:
                        found=candidate,replacement
                if hand_flow is not None:
                    # Keep different profile targets in their original order.
                    # Reorder only the equivalents already through the native prefix check.
                    positions={}
                    for slot,(_,replacement,_,_) in enumerate(finalists):
                        positions.setdefault(replacement,[]).append(slot)
                    for slots in positions.values():
                        if len(slots)<2:continue
                        ranked=sorted((finalists[slot] for slot in slots),
                                      key=lambda item:hand_flow.replacement_cost(segments,path,item[3],item[0][item[3]]))
                        for slot,item in zip(slots,ranked,strict=True):finalists[slot]=item
                for candidate,_,text,_ in finalists:
                    if harness.check_finalist(text,candidate,reuse_verified=False)['passed']:
                        return candidate
                if found is not None:
                    break
            if found is None:
                break
            path,total=found
    return None


def condition_fit_density(composer,cells):
    if not composer.band or not hasattr(composer,'objects_per_attack'):
        return
    attacks=sum(bool(cell['objects']) for cell in cells)
    density=attacks/max(float(F(cells[-1]['end_beat'])),.001)
    locked=math.log1p(density)
    lower,upper=composer.band['q05'],composer.band['q95']
    if lower[0]<=locked<=upper[0]:
        return
    # The Fit contract supplies this field exactly. Scale the reference
    # multiplicity budget to the source clock, then still check the mode mix.
    lower[0]=upper[0]=locked
    lower[1],upper[1]=(math.log1p(density*max(1.,ratio)) for ratio in composer.objects_per_attack)


def fixed_density_issue(cells,band):
    """A Fit substitution preserves this count and the score's end beat exactly."""
    if not band:return None
    beats=max(.001,float(F(cells[-1]['end_beat'])))
    attacks=sum(bool(cell['objects']) for cell in cells)
    value=math.log1p(attacks/beats)
    low,high=band['q05'][0],band['q95'][0]
    # Same comparison used by quality() on the finished chart.
    if low<=value<=high+1e-6:return None
    return dict(type='FixedAttackDensity',attacks=attacks,beats=beats,
                attacks_per_beat=attacks/beats,reference_per_beat=[math.expm1(low),math.expm1(high)])


def fit_profile_bias(harness,path,targets,band):
    issues=harness.quality(harness.render(path),path,targets)['issues']
    if any(issue['type']!='DifficultyProfile' for issue in issues):
        return ()
    families={index:family for family,index in FAMILY_FIELDS}
    families[1]='objects'
    return tuple((families[issue['field']],band['q05' if issue['value']<issue['reference'][0] else 'q95'][issue['field']],
                  1 if issue['value']<issue['reference'][0] else -1)
                 for issue in issues if issue['field'] in families)


def constrained_plan(composer,audio,segments,banned,attempt,locked=None,reference_slides=None):
    """Preserve a passing original plan; constrain only a rejected candidate.

    Candidate/target retrieval is reused across both beam traversals. There is
    no random retry, changed scoring, or repeated publication attempt.
    """
    harness=composer.planning_harness;shortlist=composer.shortlist;cache={}
    def cached_shortlist(audio,start,end,bpm,**kwargs):
        key=(start,end,bpm,json.dumps(kwargs,sort_keys=True,default=lambda v:sorted(v,key=lambda x:(type(x).__name__,repr(x))) if isinstance(v,set) else str(v)))
        if key not in cache:cache[key]=shortlist(audio,start,end,bpm,**kwargs)
        return cache[key]
    composer.shortlist=cached_shortlist
    try:
        del composer.planning_harness
        from planning_harness import PlanningExhausted
        try:
            original,targets=sequence_plan(composer,audio,segments,banned,attempt,locked,reference_slides)
        except PlanningExhausted as exc:
            # The first beam has no local backtracking. A dead end there is
            # recoverable while earlier candidate frontiers are still available.
            harness.original_rejection=dict(type='BeamExhausted',detail=str(exc))
            composer.planning_harness=harness
            return sequence_plan(composer,audio,segments,banned,attempt,locked,reference_slides)
        harness.initial_slide_budget=sum(slide_heads(r) for r in original)
        try:
            text=harness.render(original);review=harness.quality(text,original,targets)
            if review['passed']:
                report=harness.check_finalist(text,original,reuse_verified=False)
                if report['passed']:
                    harness.original_path_reused=True
                    return original,targets
                harness.original_rejection=report
            else:harness.original_rejection=dict(quality=review.get('issues',[]))
        except ValueError as exc:
            harness.original_rejection=dict(render_error=str(exc))
        composer.planning_harness=harness
        preserved_slides=reference_slides if reference_slides is not None else [slide_heads(row) for row in original]
        return sequence_plan(composer,audio,segments,banned,attempt,locked,preserved_slides)
    finally:
        composer.shortlist=shortlist;composer.planning_harness=harness


def render_fit(source,difficulty,segments,path,level,offset,*,phrase_cache=None):
    # Reuse source controls byte-for-byte: changes of BPM and every empty cell
    # remain on the same timeline. Only whole EACH groups are substituted.
    rendered=[]
    for segment,row in zip(segments,path):
        key=(id(segment),id(row))
        if phrase_cache is not None and key in phrase_cache:
            rendered.append(phrase_cache[key][2])
            continue
        phrase=[]
        event=0
        for cell in segment['cells']:
            if cell['objects']:
                content='/'.join(adapt_object(t,row['events'][event]['bpm'],cell['bpm']) for t in row['events'][event]['objects'])+','
                prefix=re.match(r'^(?:(?:\([^)]*\)|\{[^}]*\}))*',cell['text'])[0]
                phrase.append(prefix+content);event+=1
            else:phrase.append(cell['text'])
        body=''.join(phrase)
        rendered.append(body)
        if phrase_cache is not None:
            # Retain segment/row identity for exactly this generation job.
            phrase_cache[key]=(segment,row,body)
    from generate_syntax_v3 import apply_fit_metadata, set_maidata_field
    source=apply_fit_metadata(source,difficulty,level,offset)
    source=set_maidata_field(source,f'des_{difficulty}',f'{RELEASE_NAME} Fit')
    body=segments[0]['cells'][0]['controls']+''.join(rendered)+'E\n'
    return re.sub(rf'(?ms)(^&inote_{difficulty}=)([^&]*)(?=^&|\Z)',lambda m:m[1]+body,source,count=1)


def render_audio_phrase(segment,row,bpm):
    """Cache interior cells. The last cell's gap depends on the next phrase."""
    from mct_v4_core import render_cell
    base=F(segment['begin_beat'])
    grouped={}
    latest=-math.inf
    for event in row['events']:
        local=F(event['beat'])
        latest=max(latest,segment['start_seconds']+float(local)*60/bpm)
        grouped.setdefault(base+local,[]).extend(adapt_object(t,event['bpm'],bpm) for t in event['objects'])
    times=sorted(grouped)
    if not times:
        return None
    gaps=[right-left for left,right in zip(times,times[1:])]
    body=''.join(render_cell(gap,'/'.join(grouped[at]),str(bpm)) for at,gap in zip(times,gaps))
    return times[0],times[-1],body,'/'.join(grouped[times[-1]]),latest,all(map(audio_grid_supported,gaps))


def render_cached_audio(segments,path,bpm,offset,difficulty,level,title,duration,external_when,cache):
    from mct_v4_core import render_cell,audio_document
    bpm_text=str(bpm)
    parts=['('+bpm_text+')']
    previous=None
    last_notes=''
    for segment,row in zip(segments,path):
        if not row:
            continue
        key=(id(segment),id(row))
        if key not in cache:
            cache[key]=(segment,row,render_audio_phrase(segment,row,bpm))
        phrase=cache[key][2]
        if phrase is None:
            continue
        first,last,interior,content,latest,internal_grid=phrase
        if latest>=duration:
            raise ValueError('结尾片段越过音频；需要完整结束配置')
        if first<0 or (previous is not None and first<=previous):
            # The general renderer sorts and merges interleaved/EACH boundaries.
            return render_audio_path(segments,path,bpm,offset,difficulty,level,title,duration,external_when)
        gap=first-(previous if previous is not None else 0)
        if not external_when and (not internal_grid or (gap and not audio_grid_supported(gap))):
            raise ValueError('Audio 整谱存在非首选采音网格；不量化原始官谱')
        if gap:
            parts.append(render_cell(gap,last_notes,bpm_text))
        parts.append(interior)
        previous,last_notes=last,content
    end=F(math.ceil(max(0.,(duration-offset)*bpm/60)))
    if previous is None:
        return render_audio_path(segments,path,bpm,offset,difficulty,level,title,duration,external_when)
    if not external_when and previous>=end:
        raise ValueError('Audio 整谱存在非首选采音网格；不量化原始官谱')
    parts.append(render_cell(F(max(1,math.ceil(end-previous))),last_notes,bpm_text))
    return audio_document(''.join(parts),bpm_text,offset,difficulty,level,title)


def render_audio_path(segments,path,bpm,offset,difficulty,level,title,duration,external_when=False):
    """The existing lossless Audio rendering, shared by planning and export."""
    events=[]
    for seg,row in zip(segments,path):
        if not row:continue
        for event in row['events']:
            when=seg['start_seconds']+float(F(event['beat']))*60/bpm
            if when>=duration:raise ValueError('结尾片段越过音频；需要完整结束配置')
            events.append(dict(beat=str(F(seg['begin_beat'])+F(event['beat'])),bpm=event['bpm'],objects=event['objects']))
    final_beat=F(math.ceil(max(0.,(duration-offset)*bpm/60)))
    if not external_when and not audio_chart_grid_supported(events,final_beat):
        raise ValueError('Audio 整谱存在非首选采音网格；不量化原始官谱')
    return render_chart(events,bpm,offset,difficulty,level,title,end_beat=final_beat,preferred_tail_grid=True)


def fit_audit_worker_count(job_count):
    """Use spare CPU without multiplying checker memory on small machines."""
    configured=os.environ.get('MCT_FIT_AUDIT_WORKERS')
    if configured is not None:
        try:value=int(configured)
        except ValueError:raise ValueError('MCT_FIT_AUDIT_WORKERS 必须为整数') from None
        if not 1<=value<=8:raise ValueError('MCT_FIT_AUDIT_WORKERS 必须在 1–8')
        return min(value,max(1,job_count))
    by_cpu=max(1,(os.cpu_count() or 1)//6)
    by_jobs=max(1,(job_count+127)//128)
    return min(4,by_cpu,by_jobs,max(1,job_count))


def run_fit_audit_jobs(root,jobs,cfg,stamp,progress,*,parallel_stage='fit_candidate_parallel'):
    """Run independent native engines in parallel and merge by global index."""
    root.mkdir(parents=True,exist_ok=True)
    count=fit_audit_worker_count(len(jobs))
    print(json.dumps(dict(stage=parallel_stage,workers=count,
                          candidates=len(jobs))),flush=True)
    groups=[[] for _ in range(count)]
    for index,job in enumerate(jobs):groups[index%count].append(dict(job,index=index))
    launches=[];last_progress=time.monotonic();last_done=0;done=[0]*count
    try:
        for number,group in enumerate(groups):
            if not group:continue
            job_file=root/f'jobs-{stamp}-{number}.json'
            output=root/f'labels-{stamp}-{number}.jsonl'
            log_path=root/f'console-{stamp}-{number}.log'
            atomic_json(job_file,group)
            log=log_path.open('w',encoding='utf-8')
            try:
                process=subprocess.Popen([cfg['python'],'-X','utf8',
                    str(Path(__file__).with_name('mct_v4_audit_batch.py')),
                    '--jobs',str(job_file.resolve()),'--engine',cfg['engine'],
                    '--output',str(output.resolve())],
                    stdout=log,stderr=subprocess.STDOUT,
                    creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            except Exception:
                log.close();raise
            launches.append(dict(process=process,log=log,log_path=log_path,
                                 output=output,total=len(group)))
        while any(item['process'].poll() is None for item in launches):
            if time.monotonic()-last_progress>300:
                raise RuntimeError('Fit 候选检查 300 秒无进展，日志：'+str(root))
            time.sleep(.25 if len(jobs)<1024 else 1.)
            for index,item in enumerate(launches):
                try:
                    with item['log_path'].open('rb') as tail:
                        tail.seek(0,2);tail.seek(max(0,tail.tell()-2048))
                        lines=tail.read().decode('utf-8',errors='replace').splitlines()
                    latest=json.loads(lines[-1])
                    if latest.get('stage')=='muri_labels':
                        done[index]=min(item['total'],int(latest['batch']))
                except (OSError,ValueError,IndexError,KeyError):
                    pass
            total_done=sum(done)
            if total_done>last_done:
                last_done=total_done;last_progress=time.monotonic()
                progress(total_done,len(jobs))
        codes=[item['process'].returncode for item in launches]
        if any(code for code in codes):
            raise RuntimeError('Fit 候选检查器失败，日志：'+str(root))
        if last_done<len(jobs):progress(len(jobs),len(jobs))
        labels=[None]*len(jobs)
        for item in launches:
            rows=[json.loads(line) for line in item['output'].read_text(encoding='utf-8').splitlines()]
            if len(rows)!=item['total']:raise RuntimeError('Fit 候选检查报告不完整')
            for row in rows:
                index=int(row['index'])
                if not 0<=index<len(labels) or labels[index] is not None:
                    raise RuntimeError('Fit 候选检查索引重复或越界')
                labels[index]=row
        if any(row is None for row in labels):raise RuntimeError('Fit 候选检查报告索引缺失')
        return labels
    finally:
        for item in launches:
            process=item['process']
            if process.poll() is None:
                process.terminate()
                try:process.wait(timeout=10)
                except subprocess.TimeoutExpired:process.kill();process.wait(timeout=10)
            item['log'].close()


def render_locked_when_audit(composer,segment,row):
    """Render the mapped phrase in isolation with its entire action tail."""
    bpm=segment['bpm']
    end=max(F(8),occupied_end(row['events']))
    return render_chart(row['events'],bpm,0,composer.difficulty,composer.level,
                        end_beat=math.ceil(end)+1,preferred_tail_grid=True)


def screen_fit_choices(composer,segments,prepared,banned):
    screen_mapped_choices(
        composer,prepared,banned,'fit',composer.fit_audit_root,composer.fit_audit_cache,
        lambda index,row: render_fit(composer.fit_audit_source,composer.difficulty,
                                     [segments[index]],[row],composer.level,0),
        recover=lambda i,target: high_fit_choices(composer,segments,i,target))



def high_fit_choices(composer,segments,index,target):
    segment=segments[index]
    anchors=segment['source_events']
    return high_choices(composer,target,segment['start_seconds'],segment['bpm'],
                        [F(cell['beat'])-segment['begin_beat'] for cell in anchors],
                        [(float(F(cell['start'])),cell['bpm']) for cell in anchors],
                        fit_source_tail_limit(segments,index))


def locked_when_recovery_choices(composer,segment,target):
    start=segment['start_seconds'];bpm=segment['bpm'];end=segment['end_seconds']
    end=min(end,segment.get('note_end_seconds',end))
    return high_choices(composer,target,start,bpm,segment['when_beats'],
                        tail_limit=max(0.,(end-start)*bpm/60))


def screen_mapped_choices(composer,prepared,banned,mode,root,cache,render_choice,*,recover=None,allow_empty=False):
    """Reject intrinsic mapped-phrase conflicts before testing whole prefixes."""
    root.mkdir(parents=True,exist_ok=True);jobs=[];pending_keys=[];texts=[];pending_texts={};reused=0
    candidates=[]
    for index,(choices,target) in prepared.items():
        for _,row in choices:
            key=(index,row['id'])
            if key in cache:continue
            candidates.append((key,render_choice(index,row)))
    # One bounded SQLite query for the whole candidate set avoids thousands of
    # round trips while still proving exact text/policy identity.
    persistent=getattr(composer,'fit_verdict_cache',None)
    if candidates and persistent is None:
        from fit_verdict_cache import FitVerdictCache
        persistent=FitVerdictCache(Path(__file__).with_name('muri-checker.json'))
        composer.fit_verdict_cache=persistent
    prior_values=persistent.get_many([text for _,text in candidates]) if candidates else []
    for (key,text),prior in zip(candidates,prior_values):
        if prior is not None:
            cache[key]=prior;reused+=1;continue
        # D8 identities contain separators; never use them as Windows paths.
        identity=hashlib.sha256(str(key[1]).encode()).hexdigest()[:24]
        file=root/f'{key[0]}-{identity}.txt'
        if text in pending_texts:
            pending_keys[pending_texts[text]].append(key)
            continue
        file.write_text(text,encoding='utf-8')
        pending_texts[text]=len(jobs)
        jobs.append(dict(file=str(file.resolve()),difficulty=composer.difficulty))
        pending_keys.append([key]);texts.append(text)
    stage=f'{mode}_candidate_audit'
    if reused:print(json.dumps(dict(stage=f'{mode}_candidate_cache',exact_text_hits=reused,new_checks=len(jobs))),flush=True)
    if jobs:
        stamp=str(time.time_ns())
        cfg=json.loads(Path(__file__).with_name('muri-checker.json').read_text(encoding='utf-8'))
        print(json.dumps(dict(stage=stage,candidates=len(jobs))),flush=True)
        labels=run_fit_audit_jobs(root,jobs,cfg,stamp,
            lambda done,total:print(json.dumps(dict(stage=stage,batch=done,batches=total)),flush=True),
            parallel_stage=f'{mode}_candidate_parallel')
        verdicts=[]
        for item in labels:
            verdict=bool(item['passed']) and not item.get('parse_errors')
            for key in pending_keys[item['index']]:cache[key]=verdict
            verdicts.append(verdict)
        persistent.put_many(texts,verdicts)
        persistent.flush()
    backups={}
    level=getattr(composer,'level',0)
    for index,(choices,target) in prepared.items():
        rejected=banned.setdefault(index,set())
        rejected.update(row['id'] for _,row in choices if not cache[(index,row['id'])])
        clean=[choice for choice in choices if cache[(index,choice[1]['id'])]]
        prepared[index]=(clean,target)
        regular_count=sum(not is_fallback_mirror(row) for _,row in clean)
        guard=getattr(composer,'tempo_guard',None)
        # An accepted two-bar donor can still make both hands chase a fast
        # burst. When every regular choice is pressured, also search shorter
        # authored gestures using this clock, before scoring the whole song.
        pressured=(recover is not None and guard is not None and index in guard.fixed
                   and len(guard.fixed[index][1])>=2 and mode=='fit'
                   and not any(composer.hand_flow.selection_cost(index,guard.segments[index],r)<1.4
                               for _,r in clean if not is_fallback_mirror(r)))
        if recover is not None and (not regular_count or pressured or (level>=15 and regular_count<16)):
            available={row['id'] for _,row in choices}
            fallback=[(score,row) for score,row in recover(index,target)
                      if row['id'] not in rejected and row['id'] not in available]
            if fallback:
                if pressured and regular_count:
                    fallback=sorted(fallback,key=lambda item: item[0]+composer.hand_flow.selection_cost(
                        index,guard.segments[index],item[1]))[:16]
                backups[index]=(fallback[:72] if clean else fallback,target)
    if backups:
        screen_mapped_choices(composer,backups,banned,mode,root,cache,render_choice,allow_empty=True)
        for index,(fallback,target) in backups.items():
            prepared[index]=(prepared[index][0]+fallback,target)
    if not allow_empty:
        for index,(choices,_) in prepared.items():
            if not choices:
                label='Fit' if mode=='fit' else '锁定 WHEN'
                raise ValueError(f'{label} 第 {index+1} 段候选均不适配固定采音，不能靠删除滑轨补齐')



def reject_replacements(path,locked,banned):
    for i in set(range(len(path)))-set(locked):
        if path[i]:banned.setdefault(i,set()).add(path[i]['id'])


def quality(text,difficulty,manifest,level,selected,targets,chart_type='dx'):
    cells=parse_chart(text,difficulty)
    stats=metrics(phrase_events(cells,0,F(cells[-1]['end_beat'])),F(cells[-1]['end_beat']))
    bands=manifest.get('bands_by_type',{}).get(chart_type,manifest.get('bands',{}))
    band=bands[min(bands,key=lambda k:abs(float(k)-level))] if bands else None
    issues=[]
    tempo=tempo_report(cells,level)
    if tempo['conflicts']:
        issues.append(dict(type='RapidRecovery',detail='高速采音含多押、同位连打或持续固定键',
                           count=len(tempo['conflicts']),first=tempo['conflicts'][0]))
    # Detect destruction against the selected composition as well as official
    # reference. Passing physical checks by removing slides cannot improve this.
    selected_slides=sum(sum(any(s in t for s in ('-','<','>','p','q','s','z','w','v','V')) for e in row['events'] for t in e['objects']) for row in selected if row)
    if stats['slides']!=selected_slides:
        issues.append(dict(type='ObjectConservation',detail='滑轨数量与选定配置不符'))
    if band:
        if stats['longest_ring']>max(12,band['ring_p99']):
            issues.append(dict(type='MechanicalRing',detail=f"连续绕圈 {stats['longest_ring']} 个，超过该定数官谱参考范围"))
        profile_fields=((0,'采音密度'),(1,'物件密度'),(2,'滑轨占比'),
                        (3,'Hold 占比'),(5,'EACH 占比'),(8,'Break 占比'))
        if chart_type=='dx':profile_fields+=( (4,'Touch 占比'), )
        for i,name in profile_fields:
            lower=band['q05'][i];upper=band['q95'][i]
            # Reference envelopes are warnings for atypical musical intent;
            # broad deviations are rejected, never 'fixed' by deleting objects.
            value=stats['vector'][i]
            # Share thresholds represent integer objects. Permit only the
            # fractional remainder introduced by converting q05 back to a
            # count (e.g. 9.68 -> 9), not the former broad 40% relaxation.
            discrete_slack=(1/max(1,stats['objects'])) if i in (2,3,4,8) else 0
            if value+discrete_slack<lower or value>upper+max(discrete_slack,1e-6):
                issues.append(dict(type='DifficultyProfile',field=i,detail=f'{name}偏离目标定数参考范围',value=value,reference=[lower,upper]))
        if stats['tail_beats']>max(.125,band['q95'][14]+.125):
            issues.append(dict(type='TailOccupation',detail='最后物件占用超过谱面结束点',value=stats['tail_beats']))
    return dict(passed=not issues,issues=issues,metrics=stats,reference=band,tempo=tempo)


def conflict_segments(report,segments,text=None,difficulty=5):
    times=[];coordinates=[]
    def walk(item):
        if isinstance(item,dict):
            if isinstance(item.get('time'),(float,int)):times.append(item['time'])
            if isinstance(item.get('line'),int) and isinstance(item.get('col'),int):coordinates.append((item['line'],item['col']))
            for child in item.values():walk(child)
        elif isinstance(item,list):
            for child in item:walk(child)
    walk(report)
    if text and coordinates:
        cells=parse_chart(text,difficulty)
        # The independent parser reports RAW inote line/column positions.
        # parse_chart canonicalizes shorthand EACHs/modifiers, changing lengths;
        # its active-controls prefix is not an additional part of the raw text.
        match=re.search(rf'(?ms)^&inote_{difficulty}=([^&]*)(?=^&|\Z)',text)
        if match:
            body=match[1];lines=body.splitlines(keepends=True);starts=[];position=0
            for line in lines:starts.append(position);position+=len(line)
            offsets=[starts[line-1]+column-1 for line,column in coordinates
                     if 1<=line<=len(lines) and 1<=column<=len(lines[line-1])]
            masked=re.sub(r'\|\|[^\r\n]*',lambda m:' '*len(m[0]),body)
            cursor=0
            for index,comma in enumerate(re.finditer(',',masked)):
                if index>=len(cells):break
                stop=comma.end()
                if any(cursor<=offset<stop for offset in offsets):times.append(float(F(cells[index]['start'])))
                cursor=stop
    indices=set()
    for when in times:
        for i,seg in enumerate(segments):
            if seg['start_seconds']<=when<seg['end_seconds']:
                # Cause/affected columns already identify a preceding slide's
                # real owner. Do not regenerate two innocent neighbours and
                # introduce new conflicts on every supposedly local repair.
                indices.add(i)
    return indices


def main():
    p=argparse.ArgumentParser()
    for name in ('checkpoint','audio','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--source',type=Path);p.add_argument('--mode',choices=['audio','fit'],default=DEFAULT_MODE)
    p.add_argument('--difficulty',type=int,default=5);p.add_argument('--level',type=float,default=12)
    p.add_argument('--bpm',type=float,default=0);p.add_argument('--offset',type=float)
    p.add_argument('--seed',type=int);p.add_argument('--attempts',type=int,default=24,help='规划预算单位，每单位最多 256 次内部检查；不重复整谱生成')
    p.add_argument('--sections',type=Path,help='可选人工/外部结构标注 JSON/CSV/LAB；元素含起点/终点/标签')
    p.add_argument('--transformer-checkpoint',type=Path,help='V4 Transformer；其规划头与官谱配置规划器联合排序')
    p.add_argument('--mert-model',type=Path,help='使用本地 MERT 训练的检查点所需模型目录')
    p.add_argument('--chart-type',choices=['standard','dx'],default='dx')
    p.add_argument('--game-version',type=parse_game_version,help='目标游戏版本（实验）；可用版本名或 0–26，留空保持现有配置池')
    p.add_argument('--device',choices=['auto','cpu','cuda'],default='auto')
    p.add_argument('--planner-backend',choices=['torch','tensorrt'],default=os.environ.get('MCT_PLANNER_BACKEND','torch'),help='配置规划器单样本推理后端')
    available_cpus=getattr(os,'process_cpu_count',os.cpu_count)() or 1
    default_workers=min(4,max(1,available_cpus//2))
    p.add_argument('--prefix-workers',type=int,choices=range(1,13),default=os.environ.get('MCT_PREFIX_WORKERS',default_workers),
                   help='并行动态判定进程数，共用同一前缀快照')
    p.add_argument('--planning-mode',choices=['accent-first','joint','when-what-where','song-workload','locked-when'],default=DEFAULT_PLANNING_MODE)
    p.add_argument('--when-recovery',action='append',type=float,nargs=2,default=[],metavar=('START','END'),
                   help='锁定 WHEN 模式的低负荷提示，使用音频绝对秒数')
    p.add_argument('--studio-when',type=Path,help='锁定 WHEN 模式读取 Studio 原生采音文件')
    a=p.parse_args()
    try:validate_version_type(a.game_version,a.chart_type)
    except ValueError as exc:p.error(str(exc))
    if a.planning_mode in ('song-workload','locked-when') and a.mode!='audio':p.error('此规划模式适用于 Audio；Fit 使用原谱采音')
    if a.mode=='fit' and (a.source is None or not a.source.is_file()):p.error('Fit 需要有效原谱文件，请提供 --source')
    if a.mert_model and a.transformer_checkpoint is None:p.error('--mert-model 需要 --transformer-checkpoint')
    if a.when_recovery and a.planning_mode!='locked-when':p.error('--when-recovery 需要 --planning-mode locked-when')
    if a.studio_when and (a.planning_mode!='locked-when' or a.when_recovery):
        p.error('--studio-when 需要锁定 WHEN 模式，并保留 Studio 自己的休息安排')
    if not a.output.suffix and not a.output.is_file():a.output=a.output/'maidata.txt'
    if not 1<=a.difficulty<=7 or not 1<=a.level<=15.9 or not math.isfinite(a.bpm) or a.bpm<0 or not 1<=a.attempts<=32:
        p.error('难度/定数/BPM/规划预算无效')
    if a.offset is not None and (not math.isfinite(a.offset) or abs(a.offset)>3600):p.error('偏移值无效')
    if a.output.exists() or (a.output.parent/'composition.json').exists():raise FileExistsError('请选择新的歌曲输出目录')
    a.output.parent.mkdir(parents=True,exist_ok=True)
    seed=a.seed if a.seed is not None else secrets.randbits(32)
    source=None;cells=None
    if a.mode=='fit':
        print(json.dumps(dict(stage='source_validation'),ensure_ascii=False),flush=True)
        if not a.source or not a.source.is_file():raise ValueError('Fit 需要有效原谱文件')
        from generate_syntax_v3 import apply_fit_metadata
        source=apply_fit_metadata(read_text(a.source),a.difficulty,a.level,a.offset)
        cells=parse_chart(source,a.difficulty)
        fit_origin=describe_fit_input(a.source,a.audio,a.difficulty,cells)
        print(json.dumps(dict(stage='fit_input',**fit_origin),ensure_ascii=False),flush=True)
    audio=extract_audio(a.audio);duration=len(audio)*HOP/SR
    from label_music import evidence, write_labels, build_music_plan
    structure_device='cpu' if a.device=='cpu' else ('cuda' if torch.cuda.is_available() else 'cpu')
    structure_segments,structure_source,digest,stem_tracks=evidence(a.audio,duration,a.sections,structure_device)
    atomic_json(a.output.parent/'section-labels-used.json',structure_segments)
    composer=Composer(a.checkpoint,a.level,a.difficulty,seed,a.transformer_checkpoint,a.chart_type,a.device,
                      game_version=a.game_version,planner_backend=a.planner_backend,
                      source_chart=a.source if a.mode=='fit' else None,audio_path=a.audio)
    if a.game_version is not None:
        print(json.dumps(dict(stage='game_version',**composer.version_pool),ensure_ascii=False),flush=True)
    composer.planning_mode=a.planning_mode
    composer.planning_seed=seed
    composer.onset_evidence = onset_evidence(audio, SR / HOP)
    print(json.dumps(dict(stage='audio_features',device=str(composer.device),structure=structure_source),ensure_ascii=False),flush=True)
    if a.mode=='fit':
        if a.level>=14.8:
            condition_fit_density(composer,cells)
        segments=fit_segments(source,a.difficulty,audio,cells=cells)
        bpm=cells[0]['bpm'];offset=float(field(source,f'first_{a.difficulty}') or field(source,'first') or 0)
        contract=dict(event_times=[c['start'] for c in cells if c['objects']],audio_seconds=duration)
        timing=dict(source='source_chart',bpm=bpm,offset=offset,manual_bpm_ignored=bool(a.bpm),fit_input=fit_origin)
        issue=fixed_density_issue(cells,composer.band)
        if issue:
            low,high=issue['reference_per_beat']
            reason=(f"Fit 原谱锁定 {issue['attacks']} 个采音点，共 {issue['beats']:g} 拍，"
                    f"每拍 {issue['attacks_per_beat']:.3f} 个。当前难度的参考范围为每拍 "
                    f"{low:.3f} 至 {high:.3f} 个。请选与原谱采音密度相符的难度或配置库。")
            report=a.output.parent/'composition.json'
            atomic_json(report,dict(passed=False,mode=a.mode,seed=seed,timing=timing,
                                    reason=reason,fixed_clock_issue=issue,attempts=[]))
            print(json.dumps(dict(passed=False,stage='fit_density',reason=reason,report=str(report)),
                             ensure_ascii=False),flush=True)
            raise SystemExit(2)
    else:
        from mct_v4_timing import detect_timing
        timing=detect_timing(audio,a.bpm,a.offset,evidence=composer.onset_evidence)
        bpm,offset=timing['bpm'],timing['offset']
        note_end=last_active_audio_seconds(audio,bpm)
        if note_end<=offset:raise ValueError('音频中没有可确认的有效采音区间；请检查音频/BPM/偏移')
        timing['last_active_seconds']=note_end
        segments=section_hypotheses(audio,bpm,offset)
        for i,seg in enumerate(segments):
            seg.update(bpm=bpm,begin_beat=i*8)
            left=max(0,int(seg['start_seconds']*SR/HOP));right=min(len(audio),int(seg['end_seconds']*SR/HOP))
            # Keep genuine silence; don't force one attack per bar.
            seg['silence']=right<=left or seg['start_seconds']>=note_end or float(audio[left:right,77].max())<.03
            if not seg['silence'] and seg['end_seconds']>note_end:seg['note_end_seconds']=note_end
        if not a.studio_when:
            from audio_activity import bind_audio_edges
            timing.update(bind_audio_edges(audio,composer.onset_evidence,segments,bpm,note_end,composer,
                                           locked=a.planning_mode=='locked-when'))
        contract=dict(audio_seconds=duration)
    from structure_analyzer_v041 import dominant_role
    for seg in segments:
        label=dominant_role(structure_segments,seg['start_seconds'],seg['end_seconds'])
        if label and label!='unknown':seg.update(semantic_label=label,evidence=structure_source)
    if a.mode == 'audio':
        anchor_section_repeats(audio, segments, structure_segments, rate=SR / HOP)
    composer.section_expression = build_section_expression(audio, structure_segments, fit=a.mode=='fit',
                                                          phrases=segments, evidence=composer.onset_evidence)
    if composer.transformer:
        composer.transformer.load_semantics(a.audio,a.mert_model)
    print(json.dumps(dict(stage='timing',timing=timing),ensure_ascii=False),flush=True)
    if a.mode=='fit':
        composer.fit_audit_source=source;composer.fit_audit_cache={}
        composer.fit_audit_root=a.output.parent/'fit-candidate-audit'
    from music_labels import MusicTimeline
    from generation_permits import sha256
    digest = digest or sha256(a.audio)
    music=MusicTimeline(audio,composer.onset_evidence,SR/HOP,stems=stem_tracks,
                        mert=getattr(composer.transformer,'mert_changes',None))
    composer.music_plan=build_music_plan(music,segments,structure_segments,composer.level,digest)
    if composer.transformer:
        composer.transformer.prepare(audio,bpm,offset,structure_segments,cells if a.mode=='fit' else None,
                                     music_plan=composer.music_plan)
    composer.touch_targets = (touch_targets(segments,composer.music_plan.dual,composer.band,
                                            composer.music_plan.phrasing) if a.chart_type=='dx' else {})
    # Decide the full musical form before either local retrieval or workload allocation.
    composer.section_plan=build_plan(composer,audio,segments)
    score_plan=composer.section_plan.report()
    atomic_json(a.output.parent/'section-plan.json',score_plan)
    print(json.dumps(dict(stage='section_plan',sections=len(score_plan['sections']),
                          lines=len(score_plan['lines']),answers=len(composer.section_plan.answers))),flush=True)
    when_plan_path = None
    if a.planning_mode in ('song-workload','locked-when'):
        from song_workload import build,coverage_mask
        composer.workload_targets,plan=build(composer,audio,segments,bpm)
        composer.workload_strain={}
        composer.workload_beats={r['id']:frozenset(F(e['beat']) for e in r['events']) for r in composer.rows}
        composer.workload_coverage=[coverage_mask(composer.workload_beats[r['id']],1) for r in composer.rows]
        atomic_json(a.output.parent/'song_plan.json',plan)
        if a.planning_mode=='locked-when':
            from audio_when import freeze, import_studio_when
            composer.external_when = a.studio_when is not None
            composer.when_offset = offset
            if composer.external_when:
                when = import_studio_when(a.studio_when,a.audio,segments,offset,bpm,a.difficulty,a.level,duration)
            else:
                nearby_counts = Counter(len(row['events']) for row in composer.rows
                                        if abs(math.log2(row['bpm']/bpm)) <= math.log2(1.5))
                counts=[count for count,n in nearby_counts.items() if n>=8]
                if a.level>=14.8 and a.game_version is None and len(counts)<8:
                    counts=range(1,33)
                when = freeze(audio,segments,plan,counts,offset,bpm,a.when_recovery,
                              evidence=composer.music_plan.when_evidence(),max_attacks=32 if a.level>=15 else 18)
            composer.locked_when_audit_root = a.output.parent/'locked-when-candidate-audit'
            when_plan_path = a.output.parent/'when_plan.json'
            atomic_json(when_plan_path,when)
            contract['event_times'] = when['event_times']
            # The anchor selector has already applied the audio evidence. Do
            # not judge mapped candidates on their obsolete original grid.
            composer.workload_targets = {start:(target,peak,motion,())
                                         for start,(target,peak,motion,_) in composer.workload_targets.items()}
    composer.phrase_dialogue = PhraseDialogue(audio, segments, structure_segments,
                                               composer.onset_evidence, SR / HOP, seed)
    composer.tempo_guard = TempoGuard(segments, composer.level)
    from phrase_memory import PhraseMemory
    composer.phrase_memory = PhraseMemory(audio,segments,structure_segments,composer.onset_evidence,SR/HOP)
    if a.planning_mode=='locked-when':composer.music_plan.bind_clocks()
    label_info=write_labels(composer.music_plan,a.mode,digest,timing,structure_source,a.audio,a.output.parent)
    from planning_harness import CheckerPool,PlanningHarness
    if a.game_version is not None:
        from generate_syntax_v3 import set_maidata_field
        contract['game_version']=a.game_version
    title=a.audio.parent.name if a.audio.stem.lower()=='track' else a.audio.stem
    phrase_cache={}
    def render_path(path):
        selected_segments=segments[:len(path)]
        if a.mode=='fit':
            text=render_fit(source,a.difficulty,selected_segments,path,a.level,offset,
                            phrase_cache=phrase_cache)
        else:
            # End the prefix at its real boundary. No action is truncated.
            end=duration if len(path)==len(segments) else selected_segments[-1]['end_seconds']
            text=render_cached_audio(selected_segments,path,bpm,offset,a.difficulty,a.level,title,end,
                                     getattr(composer,'external_when',False),phrase_cache)
        if a.game_version is not None:
            text=set_maidata_field(text,'versionid',str(a.game_version))
            text=set_maidata_field(text,'version',GAME_VERSIONS[a.game_version])
        return text
    from human_likeness import analyze as analyze_human,quality_gate as human_gate
    def review_finalist(text,path):
        hand_flow_report=composer.hand_flow.report(segments,path)
        style_sources=style_sources_for_path(segments,path)
        human=analyze_human(text,a.difficulty,audio=audio,sections=structure_segments,
                            style_sources=style_sources,hand_flow_report=hand_flow_report)
        return dict(human_likeness=human,human_gate=human_gate(human),
                    hand_flow=hand_flow_report,style_sources=style_sources)

    checker=CheckerPool(Path(__file__).with_name('muri-checker.json'),a.difficulty,limit=a.attempts*256,workers=1,device=composer.device,
                        prefix_workers=a.prefix_workers)
    composer.planning_harness=PlanningHarness(checker,render_path,
        lambda text,path,targets:quality(text,a.difficulty,composer.manifest,a.level,path,targets,a.chart_type),
         frontier=lambda path:segments[len(path)-1]['end_seconds'],review_finalist=review_finalist)
    banned={};history=[];locked={};initial_slide_budget=None;reference_slides=None
    # One bounded planning transaction. --attempts retains its resource-budget
    # role (256 internal checks per unit), not repeated full-song generation.
    for attempt in (1,):
        print(json.dumps(dict(stage='compose',attempt=attempt,segments=len(segments))),flush=True)
        failure_stage='planning'
        try:
            path,targets=constrained_plan(composer,audio,segments,banned,attempt,locked,reference_slides)
            failure_stage='quality'
            if reference_slides is None:reference_slides=[slide_heads(row) for row in path]
            text=render_path(path)
            review=quality(text,a.difficulty,composer.manifest,a.level,path,targets,a.chart_type)
            finalist=composer.planning_harness.selected_review
            hand_flow_report=finalist['hand_flow']
            style_sources=finalist['style_sources']
            human=finalist['human_likeness']
            review.update(human_likeness=human,human_gate=finalist['human_gate'])
            if initial_slide_budget is None:initial_slide_budget=composer.planning_harness.initial_slide_budget
            review['initial_slide_budget']=initial_slide_budget
            review['minimum_retained_slides']=math.ceil(initial_slide_budget*.75)
            if review['metrics']['slides']<review['minimum_retained_slides']:
                review['issues'].append(dict(type='RepairCompositionDrift',detail='重选造成滑轨少于首次规划的 75%，拒绝以持续简化配置换取通过'))
                review['passed']=False
            directory=a.output.parent/'attempts'/f'{attempt:02d}';directory.mkdir(parents=True)
            atomic_json(directory/'composition-quality.json',review)
            if not review['passed']:
                (directory/'rejected-quality.txt').write_text(text,encoding='utf-8')
                history.append(dict(attempt=attempt,quality=review,passed=False))
                break
            failure_stage='chart_validation'
            state=publish_candidate(text,directory/'maidata.txt',a.difficulty,Path(__file__).with_name('muri-checker.json'),
                                    contract=contract,audio_bar_grid=a.mode=='audio')
            history.append(dict(attempt=attempt,gate=state,quality=review,passed=state['passed']))
            if state['passed']:
                from chart_scoring import score_chart
                scored_text = Path(state['output']).read_bytes().decode('utf-8')
                if a.mode=='fit':verify_fit_clock(cells,scored_text,a.difficulty)
                try:
                    chart_score = score_chart(scored_text, a.difficulty, manifest=composer.manifest,
                                              level=a.level, chart_type=a.chart_type, validation=state,
                                              references={'fit_source': source} if source else None,
                                              onset_times=onset_times(composer.onset_evidence, SR / HOP) or None,
                                              audio=audio,sections=structure_segments,
                                              style_sources=style_sources,
                                              hand_flow_report=hand_flow_report,
                                              human_report=human)
                except (ValueError, OSError) as exc:
                    chart_score = {'score': None, 'error': str(exc)}
                # Deliver an actual song package. Audio failures never leave a
                # misleading successful maidata in the final destination.
                from track_audio import write_track_mp3
                from generation_permits import write_publication_receipt
                track=a.output.parent/'track.mp3'
                pending_track=track.with_name('track.pending.mp3')
                pending_chart=a.output.with_name(a.output.stem+'.pending'+a.output.suffix)
                created=[]
                try:
                    failure_stage='audio_encoding'
                    write_track_mp3(a.audio,pending_track)
                    created.append(pending_track)
                    failure_stage='publication'
                    with pending_chart.open('xb') as dst:
                        created.append(pending_chart)
                        with Path(state['output']).open('rb') as src:
                            shutil.copyfileobj(src,dst)
                    if hashlib.sha256(pending_chart.read_bytes()).hexdigest()!=state.get('content_sha256'):
                        raise RuntimeError('待发布 maidata 与已验收候选摘要不一致')
                    if track.exists() or a.output.exists():
                        raise FileExistsError('输出目录已有音频或谱面，不覆盖')
                    pending_track.rename(track)
                    created.append(track)
                    pending_chart.rename(a.output)
                    created.append(a.output)
                    receipt_path,_=write_publication_receipt(a.output,track,state['report'],composer.provenance,
                        composer.transformer.provenance if composer.transformer else None,mode=a.mode,chart_type=a.chart_type)
                except Exception:
                    for file in reversed(created):
                        try:file.unlink(missing_ok=True)
                        except OSError:pass
                    raise
                from background_assets import copy_background
                try:
                    background=copy_background(a.audio,a.output.parent)
                except OSError as exc:
                    background=None
                    print(json.dumps(dict(stage='background_skipped',message=str(exc)),ensure_ascii=False),flush=True)
                final=dict(passed=True,output=str(a.output),audio=str(track),core_version=CORE_VERSION,
                           version=VERSION,seed=seed,timing=timing,
                           mode=a.mode,chart_type=a.chart_type,difficulty=a.difficulty,level=a.level,
                           publication_receipt=str(receipt_path),
                           planner=composer.provenance,
                           generation_type='transformer_planned_training_phrase_retrieval' if composer.transformer else 'audio_conditioned_phrase_retrieval',copied_geometry=not any(r and (r.get("abac_transform") or r.get("touch_sweep") or r.get("tap_route") or r.get("bar_return") or r.get("accent_motion") or r.get("section_echo")) for r in path),
                           original_composition=False,quality=review,chart_score=chart_score,
                           chart_score_human=chart_score.get('human_score'),
                           chart_score_technical=chart_score.get('technical_score'),
                           chart_score_dimensions=(chart_score.get('dimensions',{}).get('human_likeness',{}).get('dimensions',{})),
                           hand_flow=hand_flow_report,
                           background=str(background) if background else None,
                           section_expression=composer.section_expression.report(),
                           section_plan=score_plan,
                           phrase_dialogue=composer.phrase_dialogue.report(path),
                           phrase_memory=composer.phrase_memory.report(path),
                           music_labels=label_info,music_alignment=composer.music_plan.report(path),
                           music_guidance=list(composer.music_plan.guidance),
                           transformer=composer.transformer.provenance if composer.transformer else None,
                           risk_ranking=dict(weight=composer.risk_weight,validation=composer.risk_validation),
                           retrieval_diversity=retrieval_diversity(path),
                           audio_count_budget=getattr(composer,'audio_count_budget',None),
                           tempo_pool_fallbacks=dict(composer.tempo_fallbacks),
                           segments=[{k:v for k,v in seg.items() if k not in ('cells','source_events')} |
                                     dict(donor_id=row['id'] if row else None,donor_song=row['song'] if row else None,
                                          donor_label_status=row.get('label_status','verified') if row else None,
                                          donor_source_chart=row.get('source_chart') if row else None,
                                          donor_blocks=row.get('donor_blocks') if row else None,
                                          abac_transform=row.get('abac_transform') if row else None,
                                          touch_sweep=row.get('touch_sweep') if row else None,
                                          tap_route=row.get('tap_route') if row else None,
                                          music_accent=row.get('music_accent') if row else None,
                                          accent_motion=row.get('accent_motion') if row else None,
                                          touch_context=composer.touch_targets.get(seg['start_seconds']),
                                          bar_return=row.get('bar_return') if row else None,
                                          section_echo=row.get('section_echo') if row else None,
                                          donor_geometry=row.get('geometry',dict(rotation=0,mirror=False)) if row else None,
                                          donor_source_id=row.get('source_id',row['id']) if row else None,
                                          predicted_profile=target) for seg,row,target in zip(segments,path,targets)],
                           attempts=history,harness=composer.planning_harness.receipt(),warning='通过该版本规则，不保证人工手感；配置来源可追溯，非独立原创排键')
                if a.game_version is not None:
                    final['game_version']=state['game_version']
                    final['version_pool']=composer.version_pool
                if a.planning_mode in ('accent-first','when-what-where','song-workload','locked-when'):
                    from when_what_where import describe
                    final['planning_mode']=a.planning_mode
                    final['when_what_where']=describe(path,segments)
                if when_plan_path is not None:
                    final['locked_when'] = dict(path=str(when_plan_path), event_count=len(contract['event_times']),
                                               sha256=hashlib.sha256(when_plan_path.read_bytes()).hexdigest())
                atomic_json(a.output.parent/'composition.json',final)
                print(json.dumps(dict(output=str(a.output),passed=True,core_version=CORE_VERSION,
                                      version=VERSION,slides=review['metrics']['slides'],seed=seed),ensure_ascii=False),flush=True)
                return
            break
        except (ValueError,RuntimeError,OSError) as exc:
            history.append(dict(attempt=attempt,passed=False,stage=failure_stage,error=str(exc)))
        finally:
            checker.close()
            if hasattr(composer,'fit_verdict_cache'):
                composer.fit_verdict_cache.close()
                del composer.fit_verdict_cache
            atomic_json(a.output.parent/'planning-harness.json',composer.planning_harness.receipt())
    atomic_json(a.output.parent/'composition.json',dict(passed=False,seed=seed,timing=timing,attempts=history,
        harness=composer.planning_harness.receipt(),
        failure_stage=failure_stage,transformer=composer.transformer.provenance if composer.transformer else None,
        audio_count_budget=getattr(composer,'audio_count_budget',None),
        reason=history[-1].get('error') or {'planning':'配置规划没有找到通过的候选',
            'quality':'候选未通过谱面质量检查','chart_validation':'候选未通过整谱发布检查',
            'audio_encoding':'音频转码未通过','publication':'谱包写入失败'}[failure_stage]))
    print(json.dumps(dict(passed=False,output=None,report=str(a.output.parent/'composition.json')),ensure_ascii=False),flush=True)
    raise SystemExit(2)


if __name__=='__main__':main()
