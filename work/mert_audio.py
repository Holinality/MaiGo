"""Pinned MERT-v1-330M extraction for MaiGo!!!!! training and inference.

The extraction approach is adapted from ChroMAI's MIT-licensed MERT adapter:
block 8 is captured directly, chunks carry context frames, and only float16
frames are persisted. MERT weights retain their upstream model-card terms.
"""
from __future__ import annotations

from pathlib import Path
import hashlib
import math
import tempfile
import time
import zipfile

import numpy as np


MODEL_ID = 'm-a-p/MERT-v1-330M'
MODEL_REVISION = '5240c2708a5acaee1007f43fb9735c7dcd0b78c9'
SAMPLE_RATE = 24000
FRAME_HOP = 320
FEATURE_RATE = SAMPLE_RATE / FRAME_HOP
FEATURE_LAYER = 8
HIDDEN_SIZE = 1024
GLOBAL_FRAMES = 32
CHUNK_FRAMES = 750
CONTEXT_FRAMES = 75
MERT_BAR_ALIGNMENT = 'chart-bar-mean-v1'
SCHEMA = 'mct-mert-v1-330m-block8-1024-75hz-c750-x75-bars-v3'
ROOT = Path(__file__).resolve().parents[1]
MODEL_CACHE = ROOT / '.runtime' / 'mert' / 'model'
FEATURE_CACHE = ROOT / '.runtime' / 'mert' / 'features'


class MERTLayerReady(Exception):
    pass


def _file_sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _local_model_sha256(folder):
    if not folder.is_dir():
        raise ValueError(f'MERT local model directory does not exist: {folder}')
    digest = hashlib.sha256(b'maigo-mert-local-model-v1\0')
    files = 0
    for path in sorted(folder.rglob('*'), key=lambda path: path.as_posix()):
        relative = path.relative_to(folder)
        if any(part.startswith('.') or part == '__pycache__' for part in relative.parts):
            continue
        if path.is_file():
            digest.update(relative.as_posix().encode('utf-8') + b'\0')
            digest.update(bytes.fromhex(_file_sha256(path)))
            files += 1
    if not files:
        raise ValueError(f'MERT local model directory is empty: {folder}')
    return digest.hexdigest()


def _feature_path(audio_digest, local_digest=None):
    if local_digest is None:
        source = SCHEMA, MODEL_ID, MODEL_REVISION, audio_digest
    else:
        source = SCHEMA, 'local-model-v1', local_digest, audio_digest
    identity = hashlib.sha256('\0'.join(source).encode('utf-8')).hexdigest()
    return FEATURE_CACHE / (identity + '.npz')


def cached_local_features(audio_digest):
    '''Read only the pinned encoder cache, without loading weights.'''
    cached = _load_cached_features(_feature_path(audio_digest))
    return cached[0] if cached is not None else None


def _load_cached_features(path):
    for attempt in range(7):
        try:
            with path.open('rb') as stream, np.load(stream, allow_pickle=False) as value:
                local, global_features = value['local'], value['global_features']
            break
        except (FileNotFoundError, KeyError, TypeError, ValueError, EOFError, zipfile.BadZipFile):
            return None
        except PermissionError:
            # Windows can briefly deny reads while another worker replaces the cache.
            if attempt == 6:
                raise
            time.sleep(min(.025 * 2 ** attempt, .2))
    if (local.ndim != 2 or not len(local) or local.shape[1] != HIDDEN_SIZE
            or global_features.shape != (GLOBAL_FRAMES, HIDDEN_SIZE)
            or local.dtype != np.float16 or global_features.dtype != np.float16
            or not np.isfinite(local).all() or not np.isfinite(global_features).all()):
        return None
    return local, global_features


def _publish_features(path, local, global_features):
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
                dir=path.parent, prefix=path.name + '.', suffix='.tmp', delete=False) as stream:
            temporary = Path(stream.name)
            np.savez(stream, local=local, global_features=global_features)
        for attempt in range(7):
            # Prefer a complete result from another process that already won.
            cached = _load_cached_features(path)
            if cached is not None:
                return cached
            try:
                temporary.replace(path)
                return local, global_features
            except PermissionError:
                # Windows may temporarily deny replacement while a reader has
                # the destination open. Never remove another writer's file.
                if attempt == 6:
                    raise
                time.sleep(min(.025 * 2 ** attempt, .2))
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def validate_schema(schema):
    """Reject partial or stale MERT cache contracts before training resumes."""
    expected = {
        'mert_audio_schema': SCHEMA,
        'mert_model': MODEL_ID,
        'mert_revision': MODEL_REVISION,
        'mert_features': HIDDEN_SIZE,
        'mert_rate': int(FEATURE_RATE),
        'mert_bar_alignment': MERT_BAR_ALIGNMENT,
    }
    if not isinstance(schema, dict):
        raise ValueError('MERT cache schema is missing')
    wrong = [name for name, value in expected.items() if schema.get(name) != value]
    if wrong:
        raise ValueError('MERT cache contract mismatch: ' + ', '.join(wrong))
    if 'mert_local_model_sha256' in schema:
        digest = schema['mert_local_model_sha256']
        if (not isinstance(digest, str) or len(digest) != 64
                or any(char not in '0123456789abcdef' for char in digest)):
            raise ValueError('MERT cache contract mismatch: mert_local_model_sha256')
        expected['mert_local_model_sha256'] = digest
    return expected


def available():
    try:
        import torch
        import torchaudio
        import transformers
        import huggingface_hub
        return dict(available=True, torch=torch.__version__, torchaudio=torchaudio.__version__,
                    transformers=transformers.__version__, huggingface_hub=huggingface_hub.__version__)
    except Exception as error:
        return dict(available=False, error=f'{type(error).__name__}: {error}')


def _resolve_device(torch, requested):
    if requested == 'auto':
        return 'cuda' if torch.cuda.is_available() else 'cpu'
    if requested not in ('cuda', 'cpu'):
        raise ValueError('MERT device must be auto, cuda or cpu')
    if requested == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('MERT requested CUDA, but CUDA is unavailable')
    return requested


def pool_global(local, bins=GLOBAL_FRAMES):
    """Pool semantic frames into a fixed song-level timeline."""
    local = np.asarray(local)
    if local.ndim != 2 or local.shape[1] != HIDDEN_SIZE:
        raise ValueError(f'Expected MERT frames with {HIDDEN_SIZE} channels')
    edges = np.linspace(0, len(local), int(bins) + 1, dtype=np.int64)
    result = np.zeros((int(bins), HIDDEN_SIZE), dtype=np.float16)
    for index, (left, right) in enumerate(zip(edges[:-1], edges[1:])):
        if right <= left:
            right = min(len(local), left + 1)
        result[index] = local[left:right].astype(np.float32).mean(0)
    return result


def frame_times(count):
    return (np.arange(int(count), dtype=np.float64) * FRAME_HOP + 199.5) / SAMPLE_RATE


def pool_bars(local, bar_times):
    """Pool MERT frames by the exact authored bar intervals of a chart."""
    local = np.asarray(local, dtype=np.float16)
    if local.ndim != 2 or local.shape[1] != HIDDEN_SIZE:
        raise ValueError(f'Expected MERT frames with {HIDDEN_SIZE} channels')
    intervals = np.asarray(bar_times, dtype=np.float64)
    if intervals.ndim != 2 or intervals.shape[1] != 2 or len(intervals) == 0:
        raise ValueError('MERT bar alignment requires nonempty start/end intervals')
    if np.any(~np.isfinite(intervals)) or np.any(intervals[:, 1] < intervals[:, 0]):
        raise ValueError('MERT bar intervals are invalid')
    times = frame_times(len(local))
    result = np.zeros((len(intervals), HIDDEN_SIZE), dtype=np.float16)
    for index, (left_second, right_second) in enumerate(intervals):
        left = int(np.searchsorted(times, left_second, side='left'))
        right = int(np.searchsorted(times, right_second, side='right'))
        if right <= left:
            center = (left_second + right_second) * .5
            left = int(np.clip(np.searchsorted(times, center, side='left'),
                               0, len(local) - 1))
            right = left + 1
        left = int(np.clip(left, 0, len(local) - 1))
        right = int(np.clip(right, left + 1, len(local)))
        result[index] = local[left:right].astype(np.float32).mean(0)
    return result


def window(local, global_features, start_seconds, end_seconds,
           before_seconds=2., after_seconds=2.):
    left = max(0, int(math.floor((float(start_seconds) - before_seconds) * FEATURE_RATE)))
    right = min(len(local), int(math.ceil((float(end_seconds) + after_seconds) * FEATURE_RATE)))
    if right <= left:
        raise ValueError('MERT window has no frames')
    return (np.asarray(local[left:right], dtype=np.float16),
            np.asarray(global_features, dtype=np.float16))


class MERTExtractor:
    def __init__(self, device='auto', model_path=None):
        import torch
        self.torch = torch
        self.device = _resolve_device(torch, str(device))
        self.model_path = Path(model_path).resolve() if model_path else None
        self.local_model_sha256 = _local_model_sha256(self.model_path) if self.model_path else None
        self.model = None
        self.processor = None

    def _load_first_eight(self, source, kwargs):
        import torch
        from transformers import AutoConfig, AutoModel
        config = AutoConfig.from_pretrained(source, **kwargs)
        if getattr(config, 'deepnorm', False):
            return None
        if self.model_path is None:
            from huggingface_hub import hf_hub_download
            path = hf_hub_download(MODEL_ID, 'pytorch_model.bin', revision=MODEL_REVISION,
                                   cache_dir=str(MODEL_CACHE),
                                   local_files_only=kwargs.get('local_files_only', False))
        else:
            path = self.model_path / 'pytorch_model.bin'
            if not path.is_file():
                return None
        config.num_hidden_layers = FEATURE_LAYER
        mapping = getattr(config, 'auto_map', {})
        model_class = None
        if 'AutoModel' in mapping:
            from transformers.dynamic_module_utils import get_class_from_dynamic_module
            code_kwargs = {key: value for key, value in kwargs.items()
                           if key in ('revision', 'cache_dir', 'local_files_only')}
            model_class = get_class_from_dynamic_module(mapping['AutoModel'], source, **code_kwargs)
        with torch.device('meta'):
            model = model_class(config) if model_class is not None else \
                AutoModel.from_config(config, trust_remote_code=True)
        try:
            state = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
        except RuntimeError as error:
            if 'mmap' not in str(error).lower():
                raise
            state = torch.load(path, map_location='cpu', weights_only=True)
        selected = {}
        prefix = 'encoder.pos_conv_embed.conv.'
        aliases = {
            prefix + 'weight_g': prefix + 'parametrizations.weight.original0',
            prefix + 'weight_v': prefix + 'parametrizations.weight.original1',
        }
        for name, value in state.items():
            if name.startswith('encoder.layers.') and int(name.split('.')[2]) >= FEATURE_LAYER:
                continue
            key = aliases.get(name, name)
            if key in selected:
                raise ValueError('Duplicate MERT positional-convolution weight: ' + key)
            selected[key] = value
        model.load_state_dict(selected, strict=True, assign=True)
        return model

    def _encoder(self):
        if self.model is not None:
            return self.model, self.processor
        import torch
        from transformers import AutoModel, Wav2Vec2FeatureExtractor
        kwargs = dict(trust_remote_code=True)
        source = str(self.model_path) if self.model_path else MODEL_ID
        if self.model_path is None:
            kwargs.update(revision=MODEL_REVISION, cache_dir=str(MODEL_CACHE))
            # Transformers also probes optional files this pinned model never shipped.
            # Keep a complete installation usable on a disconnected computer.
            snapshot = MODEL_CACHE / ('models--' + MODEL_ID.replace('/', '--')) / 'snapshots' / MODEL_REVISION
            required = ('config.json', 'preprocessor_config.json', 'configuration_MERT.py',
                        'modeling_MERT.py', 'pytorch_model.bin')
            if all((snapshot / name).is_file() for name in required):
                kwargs['local_files_only'] = True
        processor = Wav2Vec2FeatureExtractor.from_pretrained(source, **kwargs)
        load_kwargs = dict(kwargs, attn_implementation='eager')
        model = self._load_first_eight(source, load_kwargs)
        if model is None:
            model, loading = AutoModel.from_pretrained(
                source, output_loading_info=True, **load_kwargs)
            missing = set(loading.get('missing_keys', []))
            unexpected = set(loading.get('unexpected_keys', []))
            prefix = 'encoder.pos_conv_embed.conv.'
            modern = {
                prefix + 'parametrizations.weight.original0',
                prefix + 'parametrizations.weight.original1',
            }
            legacy = {prefix + 'weight_g', prefix + 'weight_v'}
            if missing == modern and unexpected == legacy and not loading.get('mismatched_keys'):
                if self.model_path is None:
                    from huggingface_hub import hf_hub_download
                    weight_path = hf_hub_download(
                        MODEL_ID, 'pytorch_model.bin', revision=MODEL_REVISION,
                        cache_dir=str(MODEL_CACHE), local_files_only=kwargs.get('local_files_only', False))
                else:
                    weight_path = self.model_path / 'pytorch_model.bin'
                state = torch.load(weight_path, map_location='cpu', weights_only=True)
                state[prefix + 'parametrizations.weight.original0'] = state.pop(prefix + 'weight_g')
                state[prefix + 'parametrizations.weight.original1'] = state.pop(prefix + 'weight_v')
                model.load_state_dict(state, strict=True)
            elif missing or unexpected or loading.get('mismatched_keys') or loading.get('error_msgs'):
                raise ValueError(f'MERT checkpoint did not load exactly: {loading}')
            model.encoder.layers = torch.nn.ModuleList(list(model.encoder.layers[:FEATURE_LAYER]))
        if processor.sampling_rate != SAMPLE_RATE or model.config.hidden_size != HIDDEN_SIZE:
            raise ValueError('Expected MERT-v1-330M at 24 kHz with 1024 hidden dimensions')
        self.model = model.requires_grad_(False).eval().to(self.device)
        self.processor = processor
        return self.model, self.processor

    def extract_signal(self, signal, sample_rate):
        import torch
        import torchaudio
        signal = torch.as_tensor(np.asarray(signal, dtype=np.float32)).flatten()
        if sample_rate != SAMPLE_RATE:
            signal = torchaudio.functional.resample(signal, int(sample_rate), SAMPLE_RATE)
        if len(signal) < 400:
            signal = torch.nn.functional.pad(signal, (0, 400 - len(signal)))
        duration = len(signal) / SAMPLE_RATE
        count = max(1, (len(signal) - 400) // FRAME_HOP + 1)
        times = frame_times(count)
        keep = max(1, int(np.searchsorted(times, duration, side='right')))
        local = np.empty((keep, HIDDEN_SIZE), dtype=np.float16)
        model, processor = self._encoder()
        captured = []

        def capture(_module, _inputs, outputs):
            captured.append(outputs[0].detach())
            raise MERTLayerReady

        hook = model.encoder.layers[FEATURE_LAYER - 1].register_forward_hook(capture)
        try:
            with torch.inference_mode():
                for first in range(0, keep, CHUNK_FRAMES):
                    last = min(first + CHUNK_FRAMES, keep)
                    left = max(0, first - CONTEXT_FRAMES)
                    right = min(count, last + CONTEXT_FRAMES)
                    chunk = signal[left * FRAME_HOP:(right - 1) * FRAME_HOP + 400].numpy()
                    inputs = processor(chunk, sampling_rate=SAMPLE_RATE, return_tensors='pt')
                    inputs = {key: value.to(self.device) for key, value in inputs.items()}
                    captured.clear()
                    try:
                        model(**inputs, output_hidden_states=False)
                    except MERTLayerReady:
                        pass
                    if len(captured) != 1:
                        raise RuntimeError('MERT block-8 capture failed')
                    values = captured[0][0, first - left:last - left].float().cpu().numpy()
                    if values.shape != (last - first, HIDDEN_SIZE):
                        raise RuntimeError('MERT output timeline differs from the pinned frame contract')
                    if not np.isfinite(values).all():
                        raise ValueError('MERT produced nonfinite features')
                    local[first:last] = values
        finally:
            hook.remove()
        return local, pool_global(local)

    def extract_file(self, path):
        path = Path(path).resolve()
        audio_digest = _file_sha256(path)
        FEATURE_CACHE.mkdir(parents=True, exist_ok=True)
        cache = _feature_path(audio_digest, self.local_model_sha256)
        cached = _load_cached_features(cache)
        if cached is not None:
            return cached
        import librosa
        signal, rate = librosa.load(str(path), sr=SAMPLE_RATE, mono=True)
        local, global_features = self.extract_signal(signal, rate)
        return _publish_features(cache, local, global_features)

    def close(self):
        self.model = None
        self.processor = None
        import gc
        gc.collect()
        if self.device == 'cuda' and self.torch.cuda.is_available():
            self.torch.cuda.empty_cache()


def extract_checkpoint_features(audio_path, device, checkpoint, model_path=None):
    """Extract with the encoder that produced the checkpoint's training cache."""
    expected = validate_schema(checkpoint).get('mert_local_model_sha256')
    if expected is not None and not model_path:
        raise ValueError('此检查点使用本地 MERT，请指定训练时使用的模型目录（--mert-model）')
    if expected is None and model_path:
        raise ValueError('此检查点使用官方固定版本的 MERT，请留空本地模型目录')
    path = Path(model_path).expanduser() if model_path else None
    extractor = MERTExtractor(device=device, model_path=path)
    if path is not None and extractor.local_model_sha256 != expected:
        raise ValueError('本地 MERT 模型目录的内容摘要与检查点不一致')
    try:
        return extractor.extract_file(audio_path)
    finally:
        extractor.close()
