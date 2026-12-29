"""Actual trained V4 event Transformer inference; never a planner fallback."""
import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
import utf8_runtime
from context_transformer_v4 import (ContextChartTransformer,ContextChartTransformer043,
                                    ContextChartTransformer060,MERTModelConfig)
from train_syntax_v3 import ModelConfig
from chart_schema_v3 import ALPHABET,encode,parse_chart
from chart_schema_v2 import read_text
from dataset_v2 import extract_audio,SR,HOP
from generate_syntax_v3 import (apply_fit_metadata,detect_audio_timing,plan_audio_events,
    audio_skeleton,fit_candidate,conflict_starts)
from strict_generation import generate_with_retry
from v3_worker import atomic


class InferenceTransformer(ContextChartTransformer):
    def configure(self,chart_type,references):
        if chart_type not in ('standard','dx'):raise ValueError('必须指定标准或 DX 谱面')
        self.kind=0 if chart_type=='standard' else 1
        self.references=references;self.prior=[];self.reference=[];self._guidance=None;self._guidance_cells=None
        self.section_roles=[]
        self.reference_identity=''
        self.reference_policy='verified-only-v1'
        from sustain_context_v4 import STATE_WIDTH
        self.sustain_state=np.zeros((1,STATE_WIDTH),np.float32);self.sustain_length=0
        self.sustain_offset=Fraction(0);self.sustain_bpm=120.
    def set_sustain_timing(self,offset,bpm):
        # Parsed chart boundaries can be strings like "1/8". Keep exact time
        # when rebuilding earlier notes so equal boundaries remain equal.
        self.sustain_offset=Fraction(str(offset));self.sustain_bpm=float(bpm)
    def set_section_roles(self,roles):
        self.section_roles=[int(v) for v in roles]
    def reset_guidance(self,cells):
        self._guidance=None;self._guidance_cells=cells
    def make_guidance(self,predicted,cells):
        if self._guidance is None:
            from plan_guidance import PlanGuidance
            self._guidance=PlanGuidance(predicted,self._guidance_cells or cells,'standard' if self.kind==0 else 'dx')
        return self._guidance

    def set_phrase_context(self,window,rendered):
        # Only generated PAST notes, never future target/source geometry.
        self.prior=encode(''.join(rendered))[:-1][-512:] if rendered else []
        from learning_profile_v4 import ENHANCED_PROFILE
        if self.learning_profile==ENHANCED_PROFILE:
            from sustain_context_v4 import build_actions,state_at,STATE_WIDTH
            self.sustain_state=np.zeros((1,STATE_WIDTH),np.float32);self.sustain_length=0
            if rendered:
                prefix=f'&wholebpm={self.sustain_bpm}\n&first={self.sustain_offset}\n&inote_5='+''.join(rendered)+'E'
                try:actions=build_actions(parse_chart(prefix,5))
                except ValueError as exc:
                    if str(exc)!='No playable objects':raise
                    actions=[]
                self.sustain_state,self.sustain_length,_=state_at(actions,window['start'])
        if self.references:
            from reference_context_v4 import choose_reference
            target=dict(window,chart_type='standard' if self.kind==0 else 'dx',
                        difficulty=self.reference_difficulty,level=self.reference_level,
                        audio_sha256=self.reference_identity)
            chosen=choose_reference(self.references,target)
            self.reference=chosen['tokens'][:512] if chosen else []
            self.last_reference={key:chosen.get(key) for key in ('chart','bpm','chart_type','level','label_status')} if chosen else None
        else:self.reference=[]

    def _context_inputs(self, inputs):
        device=inputs['audio'].device
        bars=inputs['bar_audio'].shape[1]
        roles=(self.section_roles+[0]*bars)[:bars]
        from learning_profile_v4 import ENHANCED_PROFILE
        if self.learning_profile==ENHANCED_PROFILE:
            inputs.update(sustain_state=torch.as_tensor(self.sustain_state[None],device=device),
                          sustain_lengths=torch.tensor([self.sustain_length],device=device,dtype=torch.long))
        return dict(inputs,
            chart_type=torch.tensor([self.kind],device=device,dtype=torch.long),
            prior_phrase=torch.tensor([self.prior],device=device,dtype=torch.long),
            reference_phrase=torch.tensor([self.reference],device=device,dtype=torch.long),
            section_roles=torch.tensor([roles],device=device,dtype=torch.long))

    def encode_context(self, **inputs):
        return super().encode_context(**self._context_inputs(inputs))

    def decode_events(self,*args,**kwargs):
        values=super().decode_events(*args,**kwargs)
        if self.kind==0:
            # Touch notes belong to DX, but V slide geometry remains supported.
            values['token'][..., [ALPHABET.index(c)+3 for c in 'ABCDE']]=-torch.inf
        return values


class InferenceTransformer043(InferenceTransformer,ContextChartTransformer043):
    """Reuse the validated inference controls with the 0.4.3 bar frontend."""


class InferenceTransformer060(InferenceTransformer,ContextChartTransformer060):
    """Dual-stream inference with song-local MERT and native audio."""

    @torch.inference_mode()
    def predict_whole_song(self, audio, bars, intervals, level, difficulty, cells=None):
        from song_features import song_features, bar_metadata, meter_audio
        from dataset_v2 import SR, HOP
        device=next(self.parameters()).device
        times=np.asarray(intervals,dtype=np.float64)
        left=np.maximum(0,np.rint(times[:,0]*SR/HOP))
        right=np.minimum(len(audio),np.rint(times[:,1]*SR/HOP))
        def batch(value):
            return torch.as_tensor(value,device=device)[None]
        valid=batch(right>left)
        if not valid.any():
            raise ValueError('全曲规划没有可用音频小节')
        if len(self.section_roles)!=len(bars) or len(times)!=len(bars):
            raise ValueError('全曲段落与音频小节不匹配')
        x=song_features(self,batch(bars),self.mert_bar_inputs(len(bars))['mert_bar'],
                        batch(bar_metadata(times,level,difficulty)),
                        batch(meter_audio(audio,times,cells)),valid)
        # Match the compact training feature representation at inference.
        return self.song_planner.predict(x.half(),batch(self.section_roles),valid)

    def set_mert_features(self, local, global_features):
        import numpy as np
        self.mert_local=np.asarray(local,dtype=np.float16)
        self.mert_global=np.asarray(global_features,dtype=np.float16)
        self.mert_bar=None

    def set_mert_bar_features(self, bar_times):
        from mert_audio import pool_bars
        if not hasattr(self,'mert_local'):
            raise ValueError('MERT features were not configured for this song')
        self.mert_bar=pool_bars(self.mert_local,bar_times)

    def mert_bar_inputs(self,count):
        if not hasattr(self,'mert_bar') or self.mert_bar is None:
            raise ValueError('MERT chart-bar features were not configured for this song')
        if len(self.mert_bar)!=int(count):
            raise ValueError('MERT chart-bar features do not match the planning bars')
        device=next(self.parameters()).device
        return dict(mert_bar=torch.tensor(self.mert_bar[None],device=device),
                    mert_bar_lengths=torch.tensor([len(self.mert_bar)],device=device,dtype=torch.long))

    def mert_window(self,start,end):
        from mert_audio import window
        if not hasattr(self,'mert_local'):
            raise ValueError('MERT features were not configured for this song')
        return window(self.mert_local,self.mert_global,start,end)

    def _prepare_song_terms(self, bar_count, prepare):
        inputs = self.mert_bar_inputs(bar_count)
        device = inputs['mert_bar'].device
        return prepare(
            torch.as_tensor(self.mert_global[None], device=device),
            torch.tensor([len(self.mert_global)], device=device, dtype=torch.long),
            **inputs)

    def prepare_song_plan(self, bar_count):
        return self._prepare_song_terms(bar_count, self.prepare_mert_plan)

    def prepare_song_heads(self, bar_count):
        """Prepare reusable plan and rhythm terms for the current song."""
        return self._prepare_song_terms(bar_count, self.prepare_mert_heads)

    def predict_plan(self, mert_plan, **inputs):
        return super().predict_plan(mert_plan, **self._context_inputs(inputs))

    def predict_heads(self, terms, *, bar_guidance=None, rhythm_guidance=None, **inputs):
        return super().predict_heads(terms, bar_guidance=bar_guidance,
                                     rhythm_guidance=rhythm_guidance,
                                     **self._context_inputs(inputs))


def references(ck,kind,difficulty,level,source=None,*,audio_path=None):
    """Optional verified training references; no dependency on the MLP bank."""
    audit=Path(ck.get('catalog_audit') or '')
    cache=Path(ck.get('cache') or '')/'index.jsonl'
    if not audit.is_file() or not cache.is_file():return []
    if hashlib.sha256(audit.read_bytes()).hexdigest()!=ck.get('catalog_sha256'):
        raise ValueError('检查点的定数核对快照不匹配')
    rows=json.loads(audit.read_text(encoding='utf-8'))['charts']
    from reference_context_v4 import COMMUNITY_POLICIES, compatible, has_touch_notes
    policy=ck.get('reference_policy','verified-only-v1')
    # A single song contributes many windows and difficulty slots. Resolve
    # each chart once per load, never persist aliases across dataset changes.
    from reference_context_v4 import chart_key_resolver
    chart_key = chart_key_resolver()

    labels={chart_key(r['chart']):r for r in rows if r['difficulty']==difficulty
            and (r['status']=='verified' or (policy in COMMUNITY_POLICIES and r['status']=='weak'))}
    source_key=chart_key(str(source)) if source else None
    target=dict(chart_type=kind,difficulty=difficulty,level=level)
    result=[]
    from generation_permits import sha256
    # Training splits identify the original audio bytes, including copies in
    # other directories. The inference feature hash is only a selection seed.
    excluded_hashes={sha256(audio_path)} if audio_path is not None else set()
    with cache.open(encoding='utf-8') as stream:
        for line in stream:
            row=json.loads(line)
            # A source copy can be indexed under a different difficulty or
            # split. Collect all such audio hashes before filtering results.
            if source_key is not None and chart_key(row['chart'])==source_key:
                excluded_hashes.add(row['audio_sha256'])
            if row['split']!='train' or row['difficulty']!=difficulty:continue
            label=labels.get(chart_key(row['chart']))
            if not label:continue
            candidate=dict(row,catalog=label,level=label['constant'],chart_type=label['chart_type'],
                           label_status=label['status'],has_touch=has_touch_notes(row['tokens'], policy))
            if policy not in COMMUNITY_POLICIES and candidate['chart_type']!=kind:continue
            if compatible(candidate,target):
                result.append(candidate)
    result=[r for r in result if r['audio_sha256'] not in excluded_hashes]
    # Cover the entire eligible training pool deterministically. Decoding still
    # attends to one bounded reference phrase, while model weights use all rows.
    return sorted(result,key=lambda r:hashlib.sha256((r['chart']+str(r['tokens'][:16])).encode()).digest())


def load_model(path,kind,difficulty,level,device,source=None,*,audio_path=None):
    # GUI restricts selection to our locally created/verified training snapshots.
    # Training snapshots contain NumPy RNG state and optimizer, not weights-only.
    ck=torch.load(path,map_location='cpu',weights_only=False)
    architecture=ck.get('schema')
    if architecture not in (ContextChartTransformer.architecture,ContextChartTransformer043.architecture,
                            ContextChartTransformer060.architecture) or ck.get('alphabet')!=ALPHABET:
        raise ValueError('所选文件不是受支持的上下文 Transformer，禁止换用旧模型')
    mert_contract={}
    if architecture==ContextChartTransformer060.architecture:
        from mert_audio import validate_schema as validate_mert_schema
        try:
            mert_contract=validate_mert_schema(ck)
        except ValueError as exc:
            raise ValueError('0.6 MERT 检查点身份不完整，不能用于生成') from exc
    from learning_profile_v4 import require_generation_training
    profile,plan_policy=require_generation_training(ck)
    from audio_padding_v4 import LEGACY_AUDIO,validate_audio_policy
    audio_policy=validate_audio_policy(ck.get('audio_padding_policy') or LEGACY_AUDIO)
    if architecture==ContextChartTransformer060.architecture:
        model=InferenceTransformer060(MERTModelConfig(**ck['model_config']),profile,audio_policy,plan_policy)
    elif architecture==ContextChartTransformer043.architecture:
        model=InferenceTransformer043(ModelConfig(**ck['model_config']),profile,audio_policy,plan_policy)
    else:
        model=InferenceTransformer(ModelConfig(**ck['model_config']),profile,audio_policy,plan_policy)
    model.load_state_dict(ck['model'],strict=True)
    if not all(torch.isfinite(t).all() for t in model.state_dict().values()):raise ValueError('模型存在非有限权重')
    from song_checkpoint import load_song_head
    song_head=load_song_head(ck,kind,difficulty)
    if song_head is not None:
        if architecture!=ContextChartTransformer060.architecture:
            raise ValueError('全曲规划需要 MERT 双流底座')
        model.song_planner=song_head
    refs=[] if song_head is not None else references(ck,kind,difficulty,level,source,audio_path=audio_path)
    model.configure(kind,refs)
    model.reference_difficulty=difficulty;model.reference_level=level
    model.reference_policy=ck.get('reference_policy','verified-only-v1')
    provenance=dict(architecture=ck['schema'],checkpoint=str(Path(path).resolve()),
                    model_version=ck.get('model_version') or model.release_version,
                    updates=ck['updates'],next_epoch=ck['next_epoch'],next_batch=ck['next_batch'],
                    chart_type=kind,reference_charts=sorted({r['chart'] for r in refs}),
                    reference_policy=model.reference_policy,
                    learning_profile=profile,enhanced_updates=ck.get('enhanced_updates',0),
                    audio_padding_policy=audio_policy,
                    plan_context_policy=plan_policy,
                    mert_audio_schema=ck.get('mert_audio_schema'),
                    mert_model=ck.get('mert_model'),mert_revision=ck.get('mert_revision'),
                    mert_bar_alignment=ck.get('mert_bar_alignment'),
                    reference_windows=len(refs),
                    weak_reference_windows=sum(r.get('label_status')=='weak' for r in refs),
                    generation_quality='experimental; per-chart strict validation required')
    provenance.update(mert_contract)
    from checkpoint_store import hand_reach_validation
    provenance['hand_reach_validation']=hand_reach_validation(path,ck)
    if song_head is not None:
        head=ck['song_planner']
        provenance['song_planner']={k:head[k] for k in ('schema','epoch','updates','base_sha256','objective')}
        provenance['hand_reach_validation']=ck.get('frozen_decoder_hand_validation',{})
    del ck
    return model.to(device).eval(),provenance


def main():
    p=argparse.ArgumentParser()
    for name in ('checkpoint','audio','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--source',type=Path);p.add_argument('--mode',choices=['audio','fit'],default='audio')
    p.add_argument('--chart-type',choices=['standard','dx'],required=True)
    p.add_argument('--difficulty',type=int,default=5);p.add_argument('--level',type=float,default=12.)
    p.add_argument('--bpm',type=float,default=0);p.add_argument('--offset',type=float)
    p.add_argument('--mert-model',type=Path,help='使用本地 MERT 训练的检查点所需模型目录')
    p.add_argument('--seed',type=int,default=20260908);p.add_argument('--attempts',type=int,default=3)
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda' if torch.cuda.is_available() else 'cpu')
    a=p.parse_args()
    if a.output.exists():raise ValueError('输出文件已存在，不覆盖')
    a.output.parent.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4);device=torch.device(a.device)
    if device.type=='cuda':torch.set_float32_matmul_precision('high')
    audio=extract_audio(a.audio)
    from structure_analyzer_v041 import analyze
    structure=analyze(a.audio,Path(__file__).parents[1]/'output-mct-v4'/'structure-cache',device=a.device)
    if a.mode=='fit':
        if not a.source:raise ValueError('Fit 必须指定原谱面')
        source=apply_fit_metadata(read_text(a.source),a.difficulty,a.level,a.offset)
        cells=parse_chart(source,a.difficulty)
        from musical_structure import summarize
        roles=summarize(cells,audio,SR,HOP,structure['segments'])['section_roles']
    else:
        bpm,offset,_,_=detect_audio_timing(audio,a.bpm,a.offset)
        bar_count=max(1,int(np.ceil(max(0,len(audio)*HOP/SR-offset)*bpm/60/4)))
        from structure_analyzer_v041 import align
        roles=align(structure['segments'],[(offset+i*4*60/bpm,offset+(i+1)*4*60/bpm) for i in range(bar_count)])
    model,provenance=load_model(a.checkpoint,a.chart_type,a.difficulty,a.level,device,a.source,audio_path=a.audio)
    if hasattr(model,'song_planner'):
        p.error('该模型使用全曲规划头，请用 MaiGo 主界面或 generate_mct_v4.py 生成')
    if isinstance(model,InferenceTransformer060):
        from mert_audio import extract_checkpoint_features
        mert_local,mert_global=extract_checkpoint_features(a.audio,str(device),provenance,a.mert_model)
        model.set_mert_features(mert_local,mert_global)
        provenance['mert_frames']=len(mert_local)
    elif a.mert_model is not None:
        p.error('--mert-model 需要 0.6 MERT 检查点')
    model.set_section_roles(roles)
    model.reference_identity=hashlib.sha256(np.ascontiguousarray(audio).tobytes()).hexdigest()
    provenance['semantic_structure']=structure['analyzer']
    provenance['semantic_roles']=sorted(set(map(int,roles)))
    print(json.dumps(dict(stage='model_loaded',**provenance),ensure_ascii=False),flush=True)
    atomic(a.output.parent/'model-used.json',provenance)
    if a.mode!='fit':
        events,_=plan_audio_events(model,audio,bpm,offset,a.level,a.difficulty,device)
        source=audio_skeleton(a.audio.stem,bpm,offset,a.level,a.difficulty,len(audio)*HOP/SR,set(events))
    cells=parse_chart(source,a.difficulty)
    timing=dict(bpm=cells[0]['bpm'],offset_seconds=float(Fraction(cells[0]['start'])))
    last=None
    fit_transform={}
    def generate(attempt,feedback):
        nonlocal last,fit_transform
        print(json.dumps(dict(stage='decoding',attempt=attempt,checkpoint_updates=provenance['updates']),ensure_ascii=False),flush=True)
        if a.mode=='fit':
            # First let the Transformer propose geometry, then retain the
            # source chart's complete configuration grammar and choose the
            # closest rotation/reflection.  This makes Fit structurally safe
            # instead of trying to repair a collapsed token sample afterward.
            proposed=fit_candidate(model,audio,source,a.difficulty,a.level,device,a.seed+attempt,target_starts=None)
            from configuration_fit import configuration_preserving_fit
            last,fit_transform=configuration_preserving_fit(source,proposed,a.difficulty,attempt-1)
            print(json.dumps(dict(stage='fit_configuration',**fit_transform),ensure_ascii=False),flush=True)
            return last
        targets=conflict_starts(last,a.difficulty,feedback) if last and feedback else set()
        last=fit_candidate(model,audio,last if targets else source,a.difficulty,a.level,device,a.seed+attempt,target_starts=targets or None)
        # No rotating-tap patch, no donor copy, no slide deletion fallback.
        return last
    from plan_guidance import compare_to_plan,chart_metrics
    quality_state={}
    fit_expected=chart_metrics(source,a.difficulty) if a.mode=='fit' else None
    def quality(text):
        if fit_expected is not None:
            expected={key:fit_expected[key] for key in
                      ('objects','events','slide_share','hold_share','touch_share','break_share')}
        else:
            expected=model._guidance.expected() if model._guidance else {}
        findings,actual=compare_to_plan(text,a.difficulty,expected)
        quality_state.update(expected=expected,actual=actual,findings=findings)
        print(json.dumps(dict(stage='configuration_quality',**quality_state),ensure_ascii=False),flush=True)
        return findings
    track=a.output.parent/'track.mp3'
    if track.exists():raise FileExistsError('输出目录已有 track.mp3，不覆盖')
    result=generate_with_retry(generate,a.output,a.difficulty,Path(__file__).with_name('muri-checker.json'),attempts=a.attempts,
        contract=dict(event_times=[c['start'] for c in cells if c['objects']],audio_seconds=len(audio)*HOP/SR),quality_check=quality)
    if result['passed']:
        from track_audio import write_track_mp3
        try:
            write_track_mp3(a.audio,track)
        except Exception:
            a.output.unlink()
            raise
    report=dict(**result,model=provenance,checkpoint=provenance['checkpoint'],audio=str(track),timing=timing,configuration_quality=quality_state,
                fit_configuration=fit_transform if a.mode=='fit' else None,
                reason=None if result['passed'] else '严格验收未通过；候选谱面与逐次原因保留在 maidata.attempts 中，未换用旧模型')
    atomic(a.output.parent/'composition.json',report)
    print(json.dumps(dict(requested_output=str(a.output),**report),ensure_ascii=False),flush=True)
    if not result['passed']:raise SystemExit(2)


if __name__=='__main__':main()
