"""Independent syntax-token training entry. Never accepts v2 caches/checkpoints.

build: --source path/to/charts --cache NEW_DIR --build-cache
train: --cache NEW_DIR --output NEW_DIR --train --epochs 15
No training runs unless --train is explicitly supplied.
"""
import argparse
from collections import OrderedDict
from contextlib import nullcontext
from dataclasses import asdict
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import random
import time
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from chart_schema_v2 import read_text, discover_difficulties, field, level_value, metadata_vector
from chart_schema_v3 import SCHEMA, ALPHABET, BOS, EOS, VOCAB_SIZE, parse_chart, training_windows
from dataset_v2 import extract_audio, global_audio_plan, SR, HOP
from model_v2 import ChartTransformerV2, ModelConfig

class IssueLog(list):
    """Persist reasons immediately; a stopped cache still has a diagnosis."""
    def __init__(self,cache):
        super().__init__();self.path=cache/'issues.jsonl';self.errors=0;self.excluded=0
        self.skipped_empty_tail=0
    def append(self,item):
        item=dict(item)
        if item.get('category')=='excluded':self.excluded+=1
        elif item.get('category')=='skipped_empty_tail':self.skipped_empty_tail+=1
        else:item['category']='error';self.errors+=1
        with self.path.open('a',encoding='utf-8',newline='\n') as log:
            log.write(json.dumps(item,ensure_ascii=False)+'\n')
        if item['category']!='skipped_empty_tail':
            super().append(item)


def _empty_chart_tail(cells, start):
    """Only trailing rests qualify, never a later attack or an unfinished hold/slide."""
    from mct_v4_core import object_tail
    boundary = Fraction(start)
    for cell in reversed(cells):
        if not cell['objects']:
            continue
        onset = Fraction(cell['start'])
        if onset >= boundary:
            return False
        for obj in cell['objects']:
            if obj['kind'] in ('hold', 'touch_hold', 'slide'):
                end = onset + object_tail(obj, cell['bpm']) * 60 / Fraction(str(cell['bpm']))
                if end > boundary:
                    return False
    return True

def dump(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')

def build_cache(source, cache, max_songs=0, max_tokens=2048, window_seconds=12,
                progress=None, control=None, semantic_structure=True,multiscale_audio=False,
                mert_audio=False,mert_model=None,mert_device='auto',section_annotations=None):
    if cache.exists() and any(cache.iterdir()):
        raise ValueError('Use a NEW empty v3 cache directory')
    paths = sorted(source.rglob('maidata.txt'))
    if max_songs:
        paths = paths[:max_songs]
    if not paths:
        raise ValueError('No maidata.txt source files')
    cache.mkdir(parents=True, exist_ok=True)
    records, failures, profiles = [], IssueLog(cache), []
    manual_sections = 0
    began=time.time()
    from structure_analyzer_v041 import ANALYZER
    from musical_structure import MULTISCALE_AUDIO_SCHEMA
    from mert_audio import (FEATURE_RATE, HIDDEN_SIZE, MODEL_ID, MODEL_REVISION, MERT_BAR_ALIGNMENT,
                            SCHEMA as MERT_SCHEMA)
    mert_contract = dict(mert_audio_schema=MERT_SCHEMA if mert_audio else None,
                         mert_model=MODEL_ID, mert_revision=MODEL_REVISION,
                         mert_features=HIDDEN_SIZE, mert_rate=int(FEATURE_RATE) if mert_audio else None,
                         mert_bar_alignment=MERT_BAR_ALIGNMENT if mert_audio else None)
    mert_extractor=None
    if mert_audio:
        from mert_audio import MERTExtractor
        mert_extractor=MERTExtractor(mert_device,mert_model)
        if mert_model:
            mert_contract['mert_local_model_sha256'] = mert_extractor.local_model_sha256
    dump(cache/'schema.json', dict(schema=SCHEMA, alphabet=ALPHABET, complete=False,
         max_tokens=max_tokens,semantic_structure=ANALYZER if semantic_structure else None,
         bar_audio_schema=MULTISCALE_AUDIO_SCHEMA if multiscale_audio else 'bar-mean80-v1',
         **mert_contract))
    def report_boundary(completed, next_chart=None):
        if progress:
            progress(dict(stage='cache',batch=completed,batches=len(paths),elapsed_seconds=time.time()-began,
                          samples=len(records),failures=failures.errors,excluded=failures.excluded,
                          skipped_empty_tail=failures.skipped_empty_tail,current=str(next_chart or ''),
                          message='正在解析谱面与音频' if next_chart else '已扫描全部曲目，正在保存切片索引'))

    for number, chart in enumerate(paths):
        # Control may block indefinitely on pause. Publish the previous song's
        # counts first, including skipped charts that used an early continue.
        report_boundary(number, chart)
        if control: control()
        text = read_text(chart)
        if '宴' in chart.parent.name or field(text,'catcode') == '宴':
            failures.append(dict(chart=str(chart), category='excluded',reason='Excluded banquet chart'))
            continue
        tracks = sorted(p for p in chart.parent.iterdir() if p.is_file() and p.suffix.lower() in ('.mp3','.wav','.flac','.ogg','.m4a'))
        exact = [p for p in tracks if p.stem.lower() == 'track']
        if len(exact) == 1:
            track = exact[0]
        elif len(tracks) == 1:
            track = tracks[0]
        else:
            failures.append(dict(chart=str(chart), reason='Missing/ambiguous audio'))
            continue
        windows = []
        musical_by_diff={}
        profile_start=len(profiles)
        for diff in discover_difficulties(text):
            if diff < 2:
                continue
            try:
                cells = parse_chart(text,diff)
                current = list(training_windows(cells,max_tokens=max_tokens,seconds=window_seconds))
                from training_constraints import build_constraints,window_constraints
                marks,exemptions=build_constraints(cells)
                cursor=0
                for window in current:
                    chunk={}
                    while cursor<len(cells) and Fraction(cells[cursor]['start'])<Fraction(window['end']):
                        chunk[cells[cursor]['start']]=cells[cursor];cursor+=1
                    window['forbidden_tokens']=window_constraints(window,chunk,marks)
                musical_by_diff[diff]=cells
                span=float(Fraction(cells[-1]['end'])-Fraction(cells[0]['start']))
                profiles.append(dict(chart=str(chart),difficulty=diff,level=level_value(text,diff),
                    bpm=float(cells[0]['bpm']),
                    constraint_exemptions=exemptions,
                    duration_seconds=span,event_count=sum(bool(c['objects']) for c in cells),
                    object_count=sum(len(c['objects']) for c in cells),
                    events_per_second=sum(bool(c['objects']) for c in cells)/max(span,.001),
                    first_seconds=float(Fraction(cells[0]['start']))))
                windows.extend(dict(window, difficulty=diff, level=level_value(text,diff)) for window in current)
            except (ValueError, ZeroDivisionError) as exc:
                from chart_schema_v3 import ExcludedSyntax
                failures.append(dict(chart=str(chart),difficulty=diff,category='excluded' if isinstance(exc,ExcludedSyntax) else 'error',reason=str(exc)))
        if not windows:
            continue
        try:
            audio = extract_audio(track)
            if not len(audio) or not np.isfinite(audio).all():
                raise ValueError('Empty/nonfinite audio')
        except Exception as exc:
            failures.append(dict(chart=str(chart), reason='Audio: '+str(exc)))
            continue
        sections=None;structure_file=None
        if semantic_structure:
            from section_labels_v043 import adjacent, load, normalize
            captured = (section_annotations or {}).get(str(chart.resolve()).casefold())
            sidecar = adjacent(chart) if section_annotations is None else None
            try:
                if captured:
                    sections = normalize(captured['segments'], len(audio)*HOP/SR)
                elif sidecar is not None:
                    sections = load(sidecar, len(audio)*HOP/SR)
            except ValueError as exc:
                raise ValueError(f'{chart.parent} 的段落标注无效：{exc}') from exc
        manual_structure = sections is not None
        manual_sections += manual_structure
        # Equal audio bytes across folders/difficulties stay in one split.
        digest = hashlib.sha256()
        with track.open('rb') as stream:
            for block in iter(lambda: stream.read(1024*1024), b''):
                digest.update(block)
        identity = digest.hexdigest()
        audio_file = identity+'.npy'
        if not (cache/audio_file).exists():
            np.save(cache/audio_file,audio.astype(np.float16))
            np.save(cache/(identity+'.global.npy'),global_audio_plan(audio).astype(np.float16))
        mert_file=mert_global_file=None
        semantic=semantic_global=None
        if mert_extractor is not None:
            mert_file=identity+'.mert.npy'
            mert_global_file=identity+'.mert-global.npy'
            if not (cache/mert_file).exists() or not (cache/mert_global_file).exists():
                if progress:
                    progress(dict(stage='mert',batch=number,batches=len(paths),
                                  current=str(track),message='正在提取 MERT 75 Hz 语义特征'))
                try:
                    semantic,semantic_global=mert_extractor.extract_file(track)
                except Exception as exc:
                    raise RuntimeError(f'MERT extraction failed for {track}: {type(exc).__name__}: {exc}') from exc
                np.save(cache/mert_file,semantic.astype(np.float16))
                np.save(cache/mert_global_file,semantic_global.astype(np.float16))
            else:
                semantic=np.load(cache/mert_file,mmap_mode='r',allow_pickle=False)
                semantic_global=np.load(
                    cache/mert_global_file,mmap_mode='r',allow_pickle=False)
        split = ('validation' if int(identity[:8],16)%10 == 0 else 'test' if int(identity[:8],16)%10 == 1 else 'train')
        for profile in profiles[profile_start:]:
            profile.update(split=split,audio_sha256=identity)
        if semantic_structure and sections is None:
            try:
                if progress:progress(dict(stage='structure',batch=number,batches=len(paths),current=str(track),
                                          message='正在识别音乐段落'))
                from structure_analyzer_v041 import analyze
                structure_root=Path(__file__).parents[1]/'output-mct-v4'/'structure-cache'
                structure=analyze(track,structure_root,device='cuda' if torch.cuda.is_available() else 'cpu')
                sections=structure['segments'];structure_file=str((structure_root/(identity+'.structure.json')).resolve())
            except Exception as exc:
                failures.append(dict(chart=str(chart),reason='Song structure: '+str(exc)))
                del profiles[profile_start:]
                continue
        from musical_structure import summarize
        plan_files={}
        for diff,cells in musical_by_diff.items():
            plan_file=hashlib.sha256((str(chart.resolve())+str(diff)+text).encode('utf-8')).hexdigest()+'.plan.npz'
            plan_data=summarize(cells,audio,SR,HOP,sections,multiscale=multiscale_audio)
            if semantic is not None:
                from mert_audio import pool_bars
                plan_data['mert_bar_audio']=pool_bars(semantic,plan_data['bar_times'])
            np.savez_compressed(cache/plan_file,**plan_data)
            plan_files[diff]=plan_file
        for window in windows:
            start, end = float(Fraction(window['start'])), float(Fraction(window['end']))
            if end <= 0 or start >= len(audio)*HOP/SR:
                issue=dict(chart=str(chart),difficulty=window['difficulty'],reason='Window outside audio',start=start,end=end)
                if start >= len(audio)*HOP/SR and _empty_chart_tail(musical_by_diff[window['difficulty']],window['start']):
                    issue.update(category='skipped_empty_tail',reason='Trailing rests outside audio')
                failures.append(issue)
                continue
            records.append(dict(window, chart=str(chart), audio_file=audio_file, split=split,
                                plan_file=plan_files[window['difficulty']],
                                manual_structure=manual_structure,
                                structure_file=structure_file,audio_sha256=identity, audio_frames=len(audio),
                                mert_file=mert_file,mert_global_file=mert_global_file))
        print(f'cache songs={number+1}/{len(paths)} windows={len(records)} errors={failures.errors} '
              f'excluded={failures.excluded} skipped_empty_tail={failures.skipped_empty_tail}',flush=True)
    report_boundary(len(paths))
    (cache/'index.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in records),encoding='utf-8')
    dump(cache/'failures.json',failures)
    dump(cache/'issue_summary.json',dict(errors=failures.errors,excluded=failures.excluded,
                                          skipped_empty_tail=failures.skipped_empty_tail))
    dump(cache/'official_profiles.json',profiles)
    dump(cache/'train_profiles.json',[p for p in profiles if p.get('split')=='train'])
    summary=dict(schema=SCHEMA,alphabet=ALPHABET,complete=True,max_tokens=max_tokens,windows=len(records),
                 skipped_empty_tail=failures.skipped_empty_tail,
                 manual_section_songs=manual_sections,
                 constraint_policy='counterfactual-hold-overlap-and-route-v1',
                 forbidden_tokens=sum(len(r['forbidden_tokens']) for r in records),
                 constraint_exemptions=sum(p['constraint_exemptions'] for p in profiles),
                 semantic_structure=ANALYZER if semantic_structure else None,
                 bar_audio_schema=MULTISCALE_AUDIO_SCHEMA if multiscale_audio else 'bar-mean80-v1',
                 source=str(source),window_seconds=window_seconds,sample_rate=SR,hop_length=HOP,
                 feature='64 mel + 12 chroma + onset/rms/centroid/zcr',
                 bpm_coverage=dict(min=min((p['bpm'] if 'bpm' in p else 0 for p in profiles),default=0),
                                   max=max((p['bpm'] if 'bpm' in p else 0 for p in profiles),default=0)),
                 splits={s:sum(r['split']==s for r in records) for s in ('train','validation','test')},
                 **mert_contract)
    dump(cache/'schema.json',summary)
    if mert_extractor is not None:
        mert_extractor.close()
    return summary

def _open_audio_map(path):
    """Read the NPY header and map the same file handle on a cold cache miss."""
    fmt = np.lib.format
    with path.open('rb') as stream:
        version = fmt.read_magic(stream)
        if version in ((1, 0), (2, 0)):
            header = fmt.read_array_header_1_0 if version == (1, 0) else fmt.read_array_header_2_0
            shape, fortran, dtype = header(stream)
            if dtype.hasobject or dtype.kind != 'f' or len(shape) != 2 or min(shape) <= 0:
                raise ValueError(f'Invalid local audio features: {path.name}')
            return np.memmap(stream, dtype=dtype, mode='r', offset=stream.tell(),
                             shape=shape, order='F' if fortran else 'C')
    # Let NumPy handle any later header versions without private APIs.
    return np.load(path, mmap_mode='r', allow_pickle=False)


class SyntaxDataset(Dataset):
    # Worker-local limits. A song normally uses two maps, one for each stream.
    fast_io = False
    _MAP_LIMIT = 64
    _GLOBAL_LIMIT = 64 * 1024 * 1024

    def __init__(self, cache, split, *, load_index=True):
        self.cache=cache
        self._plans=OrderedDict()
        self._plan_bytes=0
        self._globals=OrderedDict()
        self._maps = OrderedDict()
        self._global_bytes = 0
        self.schema=schema=json.loads((cache/'schema.json').read_text(encoding='utf-8'))
        if schema.get('schema') != SCHEMA or schema.get('alphabet') != ALPHABET or not schema.get('complete'):
            raise ValueError('Incomplete or incompatible cache; v2 cannot be used')
        if load_index:
            with (cache/'index.jsonl').open(encoding='utf-8') as stream:
                self.records=[r for line in stream if (r:=json.loads(line))['split']==split]

    def __getstate__(self):
        state = self.__dict__.copy()
        if self.fast_io or state.get('_maps'):
            # Spawn must never pickle an entire mapped song into a Windows worker.
            state.update(_maps=OrderedDict(), _globals=OrderedDict(), _global_bytes=0,
                         _plans=OrderedDict(), _plan_bytes=0)
        return state

    def _local_audio(self, name):
        if not self.fast_io:
            return np.load(self.cache/name, mmap_mode='r', allow_pickle=False)
        if name in self._maps:
            self._maps.move_to_end(name)
            return self._maps[name]
        if len(self._maps) >= self._MAP_LIMIT:
            # A MERT slice in the current batch can still own a view. Never
            # close an evicted map by hand while a caller may be reading it.
            self._maps.popitem(last=False)
        array = _open_audio_map(self.cache/name)
        self._maps[name] = array
        return array

    def _chart_plan(self, name):
        # Neighboring windows share the whole chart. Keep a small per-loader
        # cache and return independent arrays to augmentation and callers.
        if name in self._plans:
            self._plans.move_to_end(name)
            arrays, _ = self._plans[name]
        else:
            with np.load(self.cache/name, allow_pickle=False) as archive:
                arrays = {key: archive[key] for key in archive.files}
            size = sum(value.nbytes for value in arrays.values())
            limit = 128 * 1024 * 1024
            if size <= limit:
                capacity = 512 if self.fast_io else 128
                while self._plans and (self._plan_bytes + size > limit or len(self._plans) >= capacity):
                    _, (_, evicted) = self._plans.popitem(last=False)
                    self._plan_bytes -= evicted
                self._plans[name] = arrays, size
                self._plan_bytes += size
        return {key: value.copy() for key,value in arrays.items()}
    def _global_audio(self, name, *, readonly=False):
        if name in self._globals:
            self._globals.move_to_end(name)
            return self._globals[name].view() if readonly else self._globals[name].copy()
        array=np.load(self.cache/name,allow_pickle=False)
        # Whole-song summaries are small (MERT 32 x 1024). Keep these in
        # bounded RAM instead of holding one additional file per song open.
        if readonly:
            array.setflags(write=False)
        capacity = 2048 if self.fast_io else 256
        if not self.fast_io or array.nbytes <= self._GLOBAL_LIMIT:
            while self._globals and (len(self._globals) >= capacity or
                                     (self.fast_io and self._global_bytes + array.nbytes > self._GLOBAL_LIMIT)):
                _, evicted = self._globals.popitem(last=False)
                self._global_bytes -= evicted.nbytes
            self._globals[name] = array
            self._global_bytes += array.nbytes
        return array.view() if readonly else array.copy()
    def __len__(self): return len(self.records)
    def __getitem__(self,index):
        r=self.records[index]
        start,end=float(Fraction(r['start'])),float(Fraction(r['end']))
        audio=self._local_audio(r['audio_file'])
        global_audio=self._global_audio(r['audio_sha256']+'.global.npy')
        plan=self._chart_plan(r['plan_file'])
        left=max(0,int((start-2)*SR/HOP));right=min(len(audio),int((end+2)*SR/HOP)+1)
        bpm=float(r['bpm'])
        return dict(**plan,tokens=r['tokens'],forbidden_tokens=r['forbidden_tokens'],audio=audio[left:right].copy(),global_audio=global_audio,
                    metadata=metadata_vector(dict(bpm=bpm,level=r['level'],difficulty=r['difficulty']),max(0,start)/(len(audio)*HOP/SR)))

def collate(batch):
    n=len(batch);t=max(len(r['tokens']) for r in batch);a=max(len(r['audio']) for r in batch)
    previous=torch.zeros(n,t,dtype=torch.long);target=previous.clone()
    audio=torch.zeros(n,a,80);lengths=torch.zeros(n,dtype=torch.long)
    for i,r in enumerate(batch):
        ids=torch.tensor(r['tokens']);target[i,:len(ids)]=ids
        previous[i,0]=BOS;previous[i,1:len(ids)]=ids[:-1]
        lengths[i]=len(r['audio']);audio[i,:lengths[i]]=torch.as_tensor(r['audio'].astype(np.float32))
    plan={}
    if 'forbidden_tokens' in batch[0]:
        forbidden=torch.zeros(n,t,VOCAB_SIZE,dtype=torch.bool)
        for i,r in enumerate(batch):
            for pos,token in r['forbidden_tokens']:forbidden[i,pos,token]=True
        plan['forbidden_tokens']=forbidden
    if 'bar_audio' in batch[0]:
        bars=max(len(r['bar_audio']) for r in batch)
        plan['bar_lengths']=torch.tensor([len(r['bar_audio']) for r in batch],dtype=torch.long)
        for key in ('bar_audio','plan_target','rhythm_target','plan_valid'):
            dtype=torch.bool if key=='plan_valid' else torch.float32
            plan[key]=torch.zeros((n,bars,*batch[0][key].shape[1:]),dtype=dtype)
            for i,r in enumerate(batch):plan[key][i,:len(r[key])]=torch.as_tensor(r[key])
    return dict(**plan,audio=audio,audio_lengths=lengths,
                global_audio=torch.tensor(np.stack([r['global_audio'] for r in batch]),dtype=torch.float32),
                metadata=torch.tensor([r['metadata'] for r in batch],dtype=torch.float32),
                previous={'token':previous},target=target)

class SyntaxEmbedding(nn.Module):
    def __init__(self,d):
        super().__init__();self.embedding=nn.Embedding(VOCAB_SIZE,d,padding_idx=0);self.norm=nn.LayerNorm(d)
    def forward(self,fields): return self.norm(self.embedding(fields['token']))

class SyntaxTransformer(ChartTransformerV2):
    def __init__(self,config):
        super().__init__(config)
        self.compound_embedding=SyntaxEmbedding(config.d_model)
        self.heads=nn.ModuleDict({'token':nn.Linear(config.d_model,VOCAB_SIZE)})

def train(args):
    from v3_worker import train as musical_train, Reporter
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError('Use a NEW empty output directory; old weights are never overwritten')
    args.output.mkdir(parents=True,exist_ok=True)
    return musical_train(dict(batch_size=args.batch_size,gradient_accumulation=8,epochs=args.epochs,
        learning_rate=args.lr,weight_decay=.01,num_workers=2,clip_grad_norm=1.,hours=8,compile=False),
        args.cache,args.output,Reporter(args.output))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path);p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--output',type=Path);p.add_argument('--build-cache',action='store_true');p.add_argument('--train',action='store_true')
    p.add_argument('--max-songs',type=int,default=0);p.add_argument('--max-tokens',type=int,default=2048)
    p.add_argument('--epochs',type=int,default=15);p.add_argument('--batch-size',type=int,default=1);p.add_argument('--lr',type=float,default=0.0002)
    a=p.parse_args()
    if a.max_tokens<32 or a.max_tokens>8192 or a.epochs<1 or a.batch_size<1 or a.lr<=0: p.error('Invalid training limits')
    if a.build_cache:
        if not a.source: p.error('--source required')
        print(build_cache(a.source,a.cache,a.max_songs,a.max_tokens))
    if a.train:
        if not a.output: p.error('--output required')
        train(a)
