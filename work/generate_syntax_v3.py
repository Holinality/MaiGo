"""V3 chart generation from audio, or Fit rewriting of an existing chart.

Audio mode derives the tempo/grid from audio and combines onset strength with
the trained musical planner. Fit mode preserves every source attack. Both use
the same V3 syntax decoder and strict export gate; neither falls back to V2.
"""
import argparse,json,re,warnings
from contextlib import nullcontext
from fractions import Fraction
from pathlib import Path
import numpy as np
import torch
import librosa
import utf8_runtime
from chart_schema_v3 import SCHEMA,ALPHABET,BOS,encode,parse_chart,parse_object,training_windows
from chart_schema_v2 import read_text,metadata_vector,field
from dataset_v2 import extract_audio,global_audio_plan,SR,HOP
from train_syntax_v3 import ModelConfig
from musical_model import MusicalChartTransformer
from musical_structure import summarize,pool_bar_audio,MULTISCALE_AUDIO_WIDTH
from strict_generation import generate_with_retry

warnings.filterwarnings('ignore',message='enable_nested_tensor is True.*',category=UserWarning)
warnings.filterwarnings('ignore',message='Support for mismatched key_padding_mask.*',category=UserWarning)

def set_maidata_field(text,key,value):
    """Update a UTF-8 maidata scalar while preserving the rest of the file."""
    rendered=f'&{key}={value}'
    pattern=rf'(?m)^&{re.escape(key)}=[^\r\n]*'
    if re.search(pattern,text):return re.sub(pattern,rendered,text,count=1)
    marker=re.search(r'(?m)^&inote_\d+=',text)
    if marker:return text[:marker.start()]+rendered+'\n'+text[marker.start():]
    return text.rstrip()+"\n"+rendered+"\n"

def apply_fit_metadata(source,difficulty,level,offset=None):
    source=set_maidata_field(source,f'lv_{difficulty}',f'{level:g}')
    if offset is not None:
        source=set_maidata_field(source,'first',f'{offset:.12g}')
        if field(source,f'first_{difficulty}'):
            source=set_maidata_field(source,f'first_{difficulty}',f'{offset:.12g}')
    return source

def detect_audio_timing(audio,requested_bpm=0,requested_offset=None):
    """Return a stable constant-BPM grid from the cached V3 audio features."""
    onset=np.expm1(np.maximum(0,np.asarray(audio[:,76],dtype=np.float32)))
    if not len(onset) or float(np.max(onset))<1e-7:
        raise ValueError('Audio has no detectable onset energy')
    detected,beats=librosa.beat.beat_track(onset_envelope=onset,sr=SR,hop_length=HOP,trim=False)
    detected=float(np.asarray(detected).reshape(-1)[0])
    if not np.isfinite(detected) or detected<=0:
        raise ValueError('BPM detection failed; enter BPM manually')
    # Beat trackers commonly choose a half/double-tempo equivalent. Keep the
    # automatic result in a practical maimai range while preserving the grid.
    while detected<70:detected*=2
    while detected>240:detected/=2
    bpm=float(requested_bpm or detected)
    if not np.isfinite(bpm) or bpm<=0:raise ValueError('BPM must be positive')
    if requested_offset is not None:
        offset=float(requested_offset);source='manual'
    elif len(beats):
        offset=float(librosa.frames_to_time(int(beats[0]),sr=SR,hop_length=HOP));source='audio_beat'
    else:
        offset=float(librosa.frames_to_time(int(np.argmax(onset)),sr=SR,hop_length=HOP));source='audio_onset'
    return bpm,offset,detected,source

def audio_bar_features(audio,bpm,offset,multiscale=False):
    duration=len(audio)*HOP/SR;beat_seconds=60/bpm
    bars=max(1,int(np.ceil(max(0,duration-offset)/(4*beat_seconds))))
    pooled=np.zeros((bars,MULTISCALE_AUDIO_WIDTH if multiscale else audio.shape[1]),np.float32)
    for bar in range(bars):
        left=max(0,round((offset+bar*4*beat_seconds)*SR/HOP))
        right=min(len(audio),round((offset+(bar+1)*4*beat_seconds)*SR/HOP))
        if right>left:pooled[bar]=pool_bar_audio(audio,left,right,multiscale)
    return pooled

def choose_audio_events(audio,bpm,offset,level,difficulty,plan_logits,rhythm_logits):
    """Choose 1/16-beat attacks using learned bar density/groove plus onsets."""
    duration=len(audio)*HOP/SR;step_seconds=60/bpm/4
    bar_audio=audio_bar_features(audio,bpm,offset);bar_count=len(bar_audio)
    onset=np.expm1(np.maximum(0,np.asarray(audio[:,76],dtype=np.float32)))
    plan=np.asarray(plan_logits,dtype=np.float32);rhythm=np.asarray(rhythm_logits,dtype=np.float32)
    selected=[]
    for bar in range(bar_count):
        start=offset+bar*4*60/bpm
        indices=[];strength=[]
        for slot in range(16):
            when=start+slot*step_seconds
            if 0<=when<duration-.03:
                frame=min(len(onset)-1,max(0,round(when*SR/HOP)))
                lo=max(0,frame-1);hi=min(len(onset),frame+2)
                indices.append(bar*16+slot);strength.append(float(onset[lo:hi].max()))
        if not indices:continue
        strength=np.asarray(strength,np.float32)
        strength=(strength-strength.min())/(np.ptp(strength)+1e-6)
        level_prior=float(np.clip((level-6.0)*.25,.35,3.0))
        predicted=float(np.expm1(np.clip(plan[bar,0],0,2))) if bar<len(plan) else level_prior
        # Level/difficulty are already inputs to the supervised plan head.
        events_per_beat=np.clip(predicted,.15,3.5)
        wanted=max(1,min(len(indices),round(events_per_beat*len(indices)/4)))
        groove=rhythm[bar] if bar<len(rhythm) else np.zeros(16,np.float32)
        groove=np.exp(groove-np.max(groove));groove/=max(float(groove.sum()),1e-6)
        scores=[]
        for local,index in enumerate(indices):
            slot=index%16
            beat_accent=.10 if slot%4==0 else .03 if slot%2==0 else 0
            scores.append(.62*strength[local]+.30*float(groove[slot])+beat_accent)
        order=sorted(range(len(indices)),key=lambda i:(scores[i],-indices[i]),reverse=True)
        selected.extend(indices[i] for i in order[:wanted])
    if not selected:raise ValueError('No playable attacks were detected from the audio')
    return sorted(set(selected)),bar_audio

def audio_skeleton(title,bpm,offset,level,difficulty,duration,event_steps):
    step_seconds=60/bpm/4
    count=max(max(event_steps)+1,int(np.ceil(max(0,duration-offset)/step_seconds)))
    body=f'({bpm:.12g}){{16}}'+''.join(('1' if step in event_steps else '')+',' for step in range(count))+'E\n'
    safe_title=str(title).replace('\r',' ').replace('\n',' ')
    return (f'&title={safe_title}\n&artist=\n&first={offset:.12g}\n&des=MCT V3 Audio\n'
            f'&clock_count=4\n&wholebpm={bpm:.12g}\n&lv_{difficulty}={level:g}\n'
            f'&des_{difficulty}=MCT V3 Audio - review required\n&inote_{difficulty}={body}')

def plan_audio_events(model,audio,bpm,offset,level,difficulty,device):
    from context_transformer_v4 import ContextChartTransformer043
    bars=audio_bar_features(audio,bpm,offset,isinstance(model,ContextChartTransformer043))
    sample=audio[:min(len(audio),max(8,round(12*SR/HOP)))]
    mert_inputs={}
    if hasattr(model,'mert_window'):
        local,global_features=model.mert_window(0.,min(len(audio)*HOP/SR,12.))
        mert_inputs=dict(mert_audio=torch.tensor(local[None],device=device),
                         mert_lengths=torch.tensor([len(local)],device=device,dtype=torch.long),
                         global_mert=torch.tensor(global_features[None],device=device),
                         global_mert_lengths=torch.tensor([len(global_features)],device=device,dtype=torch.long))
        if hasattr(model,'set_mert_bar_features'):
            duration=len(audio)*HOP/SR
            intervals=[(offset+i*4*60/bpm,min(duration,offset+(i+1)*4*60/bpm))
                       for i in range(len(bars))]
            model.set_mert_bar_features(intervals)
            mert_inputs.update(model.mert_bar_inputs(len(bars)))
    metadata=torch.tensor([metadata_vector(dict(bpm=bpm,level=level,difficulty=difficulty),0)],device=device)
    amp=torch.autocast('cuda',dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if device.type=='cuda' and torch.cuda.get_device_capability()[0]>=7 else nullcontext()
    with torch.inference_mode(),amp:
        _,_,plan,rhythm=model.encode_context(
            audio=torch.tensor(sample[None],device=device),audio_lengths=torch.tensor([len(sample)],device=device),
            global_audio=torch.tensor(global_audio_plan(audio)[None],device=device),metadata=metadata,
            bar_audio=torch.tensor(bars[None],device=device),bar_lengths=torch.tensor([len(bars)],device=device),
            **mert_inputs)
    return choose_audio_events(audio,bpm,offset,level,difficulty,plan[0].float().cpu().numpy(),rhythm[0].float().cpu().numpy())

def sample_cell(model,memory,padding,history,bpm,generator,*,cell=None,guidance=None,max_tokens=256,temperature=.75):
    """Sample a nonempty EACH cell; syntax failures are resampled, never repaired."""
    device=memory.device
    allowed=set('12345678ABCDE')
    for _ in range(8):
        text='';ids=list(history)
        for step in range(min(max_tokens,2048-len(ids))):
            logits=model.decode_events(memory,padding,{'token':torch.tensor([ids],device=device)})['token'][0,-1].float()/temperature
            logits[:3]=-torch.inf
            for index,char in enumerate(ALPHABET,3):
                if char in '(){},' and char!=',':logits[index]=-torch.inf
                if not text and char not in allowed:logits[index]=-torch.inf
            if guidance is not None:guidance.adjust(logits,text,cell,bpm)
            token=int(torch.multinomial(logits.softmax(-1),1,generator=generator))
            char=ALPHABET[token-3]
            if char==',':
                try:
                    objects=[parse_object(part,bpm) for part in text.split('/')]
                except (ValueError,ZeroDivisionError):break
                normalized='/'.join(obj['text'] for obj in objects)+','
                if len(history)+len(normalized)>2048:break
                if guidance is not None:guidance.commit(cell,objects)
                return normalized
            text+=char;ids.append(token)
    raise ValueError('V3 decoder could not sample a valid nonempty cell within its bounded budget')

def _cell_prefix(raw):
    prefix=''
    while raw.startswith(('(', '{')):
        close=')' if raw[0]=='(' else '}';stop=raw.index(close)+1
        prefix+=raw[:stop];raw=raw[stop:]
    return prefix,raw

def conflict_starts(text,difficulty,feedback):
    """Map MaiMuriDX line/column/time findings back to V3 cell starts."""
    from chart_text_format import format_checked_chart,cell_indices_at_positions
    # The gate formats before checking; use the identical canonical document.
    original_text=text
    text=format_checked_chart(text,difficulty)
    cells=parse_chart(text,difficulty)
    event_indices=[i for i,cell in enumerate(cells) if cell['objects']]
    selected=set();columns=[];times=[]
    def visit(value):
        if isinstance(value,dict):
            if isinstance(value.get('line'),int) and isinstance(value.get('col'),int):columns.append((value['line'],value['col']))
            if isinstance(value.get('time'),(int,float)):times.append(float(value['time']))
            for child in value.values():visit(child)
        elif isinstance(value,list):
            for child in value:visit(child)
    visit(feedback)
    selected.update(index for index in cell_indices_at_positions(text,difficulty,columns) if index<len(cells))
    if not selected:
        selected.update(index for index in cell_indices_at_positions(original_text,difficulty,columns) if index<len(cells))
    for when in times:
        if event_indices:
            selected.add(min(event_indices,key=lambda i:abs(float(Fraction(cells[i]['start']))-when)))
    # Include immediate neighbours: slide tails and simultaneous hand conflicts
    # can be reported at the receiving cell rather than their launching cell.
    expanded=set(selected)
    event_positions={index:position for position,index in enumerate(event_indices)}
    for index in selected:
        position=event_positions.get(index)
        if position is None:continue
        for neighbour in (position-1,position+1):
            if 0<=neighbour<len(event_indices):expanded.add(event_indices[neighbour])
    return {cells[index]['start'] for index in expanded}

def patch_conflicts(text,difficulty,target_starts):
    """Replace only implicated cells with rotating single taps; keep all others."""
    cells=parse_chart(text,difficulty);rendered=[];event=0;pattern=(1,4,7,2,5,8,3,6)
    for cell in cells:
        prefix,content=_cell_prefix(cell['text'])
        if cell['objects']:
            if cell['start'] in target_starts:content=str(pattern[event%len(pattern)])+','
            event+=1
        rendered.append(prefix+content)
    body=cells[0]['controls']+''.join(rendered)+'E\n'
    return re.sub(rf'(?ms)(^&inote_{difficulty}=)([^&]*)(?=^&|\Z)',lambda m:m[1]+body,text,count=1)

def fit_candidate(model,audio,source,difficulty,level,device,seed,target_starts=None):
    cells=parse_chart(source,difficulty)
    if hasattr(model,'set_sustain_timing'):model.set_sustain_timing(cells[0]['start'],cells[0]['bpm'])
    from context_transformer_v4 import ContextChartTransformer043
    plan=summarize(cells,audio,SR,HOP,multiscale=isinstance(model,ContextChartTransformer043))
    global_plan=global_audio_plan(audio)
    generator=torch.Generator(device=device).manual_seed(seed)
    rendered=[];cursor=0;guidance=None
    if hasattr(model,'reset_guidance'):model.reset_guidance(cells)
    mert_bar_inputs=None
    if hasattr(model,'mert_window') and hasattr(model,'set_mert_bar_features'):
        model.set_mert_bar_features(plan['bar_times'])
        mert_bar_inputs=model.mert_bar_inputs(len(plan['bar_audio']))
    amp=torch.autocast('cuda',dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if device.type=='cuda' and torch.cuda.get_device_capability()[0]>=7 else nullcontext()
    with torch.inference_mode(),amp:
        for window in training_windows(cells,max_tokens=1024,seconds=12):
            start,end=Fraction(window['start']),Fraction(window['end']);chunk=[]
            while cursor<len(cells) and Fraction(cells[cursor]['start'])<end:
                chunk.append(cells[cursor]);cursor+=1
            left=max(0,int((float(start)-2)*SR/HOP));right=min(len(audio),int((float(end)+2)*SR/HOP)+1)
            if right-left<4:raise ValueError('Source Fit timing is outside audio')
            inputs=dict(audio=torch.tensor(audio[left:right][None],device=device),audio_lengths=torch.tensor([right-left],device=device),
                global_audio=torch.tensor(global_plan[None],device=device),
                metadata=torch.tensor([metadata_vector(dict(bpm=window['bpm'],level=level,difficulty=difficulty),max(0,float(start))/(len(audio)*HOP/SR))],device=device),
                bar_audio=torch.tensor(plan['bar_audio'][None],device=device),bar_lengths=torch.tensor([len(plan['bar_audio'])],device=device))
            if hasattr(model,'mert_window'):
                mert_local,mert_global=model.mert_window(float(start),float(end))
                inputs.update(
                    mert_audio=torch.tensor(mert_local[None],device=device),
                    mert_lengths=torch.tensor([len(mert_local)],device=device,dtype=torch.long),
                    global_mert=torch.tensor(mert_global[None],device=device),
                    global_mert_lengths=torch.tensor([len(mert_global)],device=device,dtype=torch.long))
                if mert_bar_inputs is not None:
                    inputs.update(mert_bar_inputs)
            if hasattr(model,'set_phrase_context'):
                model.set_phrase_context(window,rendered)
            memory,padding,predicted_plan,_=model.encode_context(**inputs)
            if hasattr(model,'make_guidance'):guidance=model.make_guidance(predicted_plan[0].float().cpu().numpy(),cells)
            history=[BOS]+encode(chunk[0]['controls'])[:-1]
            for cell in chunk:
                prefix,raw=_cell_prefix(cell['text'])
                history+=encode(prefix)[:-1]
                regenerate=cell['objects'] and (target_starts is None or cell['start'] in target_starts)
                content=sample_cell(model,memory,padding,history,cell['bpm'],generator,cell=cell,guidance=guidance) if regenerate else raw
                if not regenerate and guidance is not None:guidance.commit(cell,cell['objects'])
                history+=encode(content)[:-1]
                if len(history)>2048:raise ValueError('Generated Fit window exceeded token budget')
                rendered.append(prefix+content)
    body=cells[0]['controls']+''.join(rendered)+'E\n'
    return re.sub(rf'(?ms)(^&inote_{difficulty}=)([^&]*)(?=^&|\Z)',lambda m:m[1]+body,source,count=1)

def main():
    parser=argparse.ArgumentParser()
    for name in ('checkpoint','audio','output'):parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--source',type=Path)
    parser.add_argument('--mode',choices=['audio','fit'],default='audio');parser.add_argument('--difficulty',type=int,default=5)
    parser.add_argument('--level',type=float,default=12);parser.add_argument('--attempts',type=int,default=5)
    parser.add_argument('--bpm',type=float,default=0)
    parser.add_argument('--offset',type=float)
    args=parser.parse_args()
    checkpoint=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    if checkpoint.get('schema')!=SCHEMA or checkpoint.get('alphabet')!=ALPHABET:raise ValueError('V3 checkpoint schema mismatch; no V2 fallback')
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type=='cuda':torch.set_float32_matmul_precision('high')
    model=MusicalChartTransformer(ModelConfig(**checkpoint['model_config'])).to(device).eval()
    model.load_state_dict(checkpoint['model'])
    audio=extract_audio(args.audio)
    if args.mode=='fit':
        if args.source is None:parser.error('Fit mode requires --source')
        source=apply_fit_metadata(read_text(args.source),args.difficulty,args.level,args.offset)
        timing_source='manual' if args.offset is not None else 'source_chart'
        detected_bpm=None
    else:
        bpm,offset,detected_bpm,timing_source=detect_audio_timing(audio,args.bpm,args.offset)
        event_steps,_=plan_audio_events(model,audio,bpm,offset,args.level,args.difficulty,device)
        source=audio_skeleton(args.audio.stem,bpm,offset,args.level,args.difficulty,len(audio)*HOP/SR,set(event_steps))
    cells=parse_chart(source,args.difficulty)
    if args.mode=='fit' and args.bpm and abs(cells[0]['bpm']-args.bpm)>1e-6:
        # Fit owns the original time map. A UI value is only a hint/check and
        # must never rewrite controls or abort an otherwise valid source chart.
        print(json.dumps(dict(warning='Fit 模式已忽略手填 BPM，以原谱时间轴为准',
                              requested_bpm=args.bpm,source_bpm=cells[0]['bpm']),ensure_ascii=False),flush=True)
    resolved_offset=field(source,f'first_{args.difficulty}') or field(source,'first') or '0'
    print(json.dumps(dict(timing=dict(bpm=cells[0]['bpm'],detected_bpm=detected_bpm,
                                      offset_seconds=float(resolved_offset),offset_source=timing_source,
                                      attacks=sum(bool(c['objects']) for c in cells))),
                     ensure_ascii=False),flush=True)
    contract=dict(event_times=[c['start'] for c in cells if c['objects']],audio_seconds=len(audio)*HOP/SR)
    last_candidate=None
    def generate(attempt,feedback):
        nonlocal last_candidate
        print(json.dumps(dict(attempt=attempt,previous_findings=feedback),ensure_ascii=False),flush=True)
        targets=conflict_starts(last_candidate,args.difficulty,feedback) if last_candidate and feedback else set()
        if attempt==args.attempts and last_candidate and feedback:
            last_candidate=patch_conflicts(last_candidate,args.difficulty,targets or {c['start'] for c in cells if c['objects']})
            print(json.dumps(dict(correction='strict_targeted_fallback',cells=len(targets)),ensure_ascii=False),flush=True)
        else:
            basis=last_candidate if targets else source
            last_candidate=fit_candidate(model,audio,basis,args.difficulty,args.level,device,20260904+attempt,
                                         target_starts=targets or None)
            if targets:print(json.dumps(dict(correction='targeted_resample',cells=len(targets)),ensure_ascii=False),flush=True)
        return last_candidate
    result=generate_with_retry(generate,args.output,args.difficulty,Path(__file__).with_name('muri-checker.json'),attempts=args.attempts,contract=contract)
    print(json.dumps(dict(requested_output=str(args.output),playability='passed' if result['passed'] else 'rejected',**result),ensure_ascii=False),flush=True)
    if not result['passed']:raise SystemExit(2)

if __name__=='__main__':main()
