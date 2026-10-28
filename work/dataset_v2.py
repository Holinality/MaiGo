# -*- coding: utf-8 -*-
"""Song-safe cache and batching for the v2 compound-event Transformer."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import librosa
import numpy as np
import torch
from torch.utils.data import Dataset

from chart_schema_v2 import (FIELD_SIZES, TICKS_PER_BEAT, chart_identity,
                             discover_difficulties, encode_window, field,
                             metadata_vector, parse_compound_events, read_text,
                             song_split)

SR, HOP = 22050, 256
WINDOW_BEATS, STEP_BEATS = 80, 40


def find_track(folder: Path) -> Path | None:
    for pattern in ("track.*", "*.mp3", "*.wav", "*.flac", "*.ogg", "*.m4a"):
        match = next((item for item in folder.glob(pattern) if item.is_file()), None)
        if match:
            return match
    return None


def extract_audio(path: Path) -> np.ndarray:
    y, _ = librosa.load(str(path), sr=SR, mono=True)
    mel = librosa.power_to_db(librosa.feature.melspectrogram(
        y=y, sr=SR, n_fft=1024, hop_length=HOP, n_mels=64), ref=np.max).T
    chroma = librosa.feature.chroma_stft(y=y, sr=SR, n_fft=1024, hop_length=HOP).T
    onset = librosa.onset.onset_strength(y=y, sr=SR, hop_length=HOP)[:, None]
    rms = librosa.feature.rms(y=y, frame_length=1024, hop_length=HOP)[0][:, None]
    centroid = librosa.feature.spectral_centroid(y=y, sr=SR, n_fft=1024, hop_length=HOP)[0][:, None]
    zcr = librosa.feature.zero_crossing_rate(y, frame_length=1024, hop_length=HOP)[0][:, None]
    size = min(map(len, (mel, chroma, onset, rms, centroid, zcr)))
    features = np.concatenate((mel[:size] / 80.0, chroma[:size],
                               np.log1p(onset[:size]), np.log1p(rms[:size] * 100),
                               np.log1p(centroid[:size]) / 10.0, zcr[:size]), axis=1)
    return features.astype(np.float32)


def tick_to_seconds(tick: int, bpm_changes: list[tuple[int, float]], default_bpm: float,
                    first: float = 0.0) -> float:
    changes = sorted(bpm_changes or [(0, default_bpm)])
    if changes[0][0] > 0:
        changes.insert(0, (0, default_bpm))
    seconds, previous_tick, bpm = first, 0, changes[0][1]
    for change_tick, next_bpm in changes[1:]:
        if tick <= change_tick:
            break
        seconds += (change_tick - previous_tick) / TICKS_PER_BEAT * 60.0 / bpm
        previous_tick, bpm = change_tick, next_bpm
    seconds += (tick - previous_tick) / TICKS_PER_BEAT * 60.0 / bpm
    return seconds


def cache_name(identity: str, start_tick: int) -> str:
    digest = hashlib.sha1(f"{identity}:{start_tick}".encode("utf-8")).hexdigest()[:20]
    return f"{digest}.npz"


def global_audio_plan(audio: np.ndarray, bins: int = 32) -> np.ndarray:
    """Whole-song context used to learn section arcs and motif recurrence."""
    edges = np.linspace(0, len(audio), bins + 1, dtype=int)
    pooled = []
    for left, right in zip(edges[:-1], edges[1:]):
        segment = audio[left:max(left + 1, right)]
        pooled.append(np.mean(segment, axis=0))
    return np.asarray(pooled, dtype=np.float32)


def build_cache(chart_roots: list[Path], cache_dir: Path, max_songs: int = 0,
                include_banquet: bool = False) -> dict:
    if cache_dir.exists() and any(cache_dir.iterdir()):
        raise ValueError('New label parser requires a NEW empty cache directory; existing caches are read-only')
    cache_dir.mkdir(parents=True, exist_ok=True)
    index_path = cache_dir / "index.jsonl"
    records, songs, failures = [], 0, []
    paths = sorted({path.resolve() for root in chart_roots for path in root.rglob("maidata.txt")})
    for maidata in paths:
        if max_songs and songs >= max_songs:
            break
        text = read_text(maidata)
        track = find_track(maidata.parent)
        if not text or not track:
            continue
        if not include_banquet and ("宴" in maidata.parent.name or field(text, "catcode").lower() == "宴"):
            continue
        try:
            audio = extract_audio(track)
            global_plan = global_audio_plan(audio)
        except Exception as exc:
            failures.append({"chart": str(maidata), "error": f"audio: {exc}"})
            continue
        chart_added = False
        for difficulty in discover_difficulties(text):
            if difficulty < 2:
                continue
            try:
                events, meta = parse_compound_events(text, difficulty)
            except Exception as exc:
                failures.append({"chart": str(maidata), "difficulty": difficulty, "error": str(exc)})
                continue
            if len(events) < 16:
                continue
            identity = chart_identity(maidata, difficulty)
            end_tick = events[-1]["tick"] + TICKS_PER_BEAT
            first = float(field(text, "first") or 0.0)
            step = STEP_BEATS * TICKS_PER_BEAT
            window = WINDOW_BEATS * TICKS_PER_BEAT
            for start_tick in range(0, max(1, end_tick), step):
                encoded = encode_window(events, start_tick, start_tick + window)
                event_count = len(encoded["stop"]) - 1
                if event_count < 8 or event_count > 512:
                    continue
                start_sec = tick_to_seconds(start_tick, meta["bpm_changes"], meta["bpm"], first)
                end_sec = tick_to_seconds(start_tick + window, meta["bpm_changes"], meta["bpm"], first)
                f0 = max(0, round(start_sec * SR / HOP))
                f1 = min(len(audio), max(f0 + 8, round(end_sec * SR / HOP)))
                if f0 >= len(audio) or f1 - f0 < 8:
                    continue
                phase = start_tick / max(window, end_tick)
                arrays = {name: np.asarray(values, dtype=np.int16) for name, values in encoded.items()}
                arrays["audio"] = audio[f0:f1].astype(np.float16)
                arrays["global_audio"] = global_plan.astype(np.float16)
                arrays["metadata"] = np.asarray(metadata_vector(meta, phase), dtype=np.float32)
                output = cache_dir / cache_name(identity, start_tick)
                np.savez_compressed(output, **arrays)
                records.append({"path": output.name, "song": str(maidata.parent),
                                "chart": str(maidata), "difficulty": difficulty,
                                "split": song_split(identity), "start_tick": start_tick,
                                "events": event_count, "audio_frames": f1 - f0})
                chart_added = True
        if chart_added:
            songs += 1
        if songs and songs % 25 == 0:
            print(f"cache songs={songs} samples={len(records)}", flush=True)
    index_path.write_text("".join(json.dumps(item, ensure_ascii=False) + "\n" for item in records), encoding="utf-8")
    summary = {"songs": songs, "samples": len(records),
               "label_parser_revision": "20260904-strict-timing",
               "splits": {name: sum(item["split"] == name for item in records)
                          for name in ("train", "validation", "test")},
               "failures": failures[:200], "audio_features": 80,
               "window_beats": WINDOW_BEATS, "step_beats": STEP_BEATS}
    (cache_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


class ChartCacheDataset(Dataset):
    def __init__(self, cache_dir: Path, split: str):
        self.cache_dir = cache_dir
        self.records = [json.loads(line) for line in (cache_dir / "index.jsonl").read_text(encoding="utf-8").splitlines()
                        if line.strip() and json.loads(line)["split"] == split]

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        data = np.load(self.cache_dir / self.records[index]["path"])
        return {name: data[name] for name in data.files}


def collate_compound(batch: list[dict]) -> dict[str, torch.Tensor | dict[str, torch.Tensor]]:
    batch_size = len(batch)
    max_events = max(len(item["stop"]) for item in batch)
    max_audio = max(len(item["audio"]) for item in batch)
    previous = {name: torch.zeros((batch_size, max_events), dtype=torch.long) for name in FIELD_SIZES}
    target = {name: torch.zeros((batch_size, max_events), dtype=torch.long) for name in FIELD_SIZES}
    valid = torch.zeros((batch_size, max_events), dtype=torch.bool)
    audio = torch.zeros((batch_size, max_audio, batch[0]["audio"].shape[1]), dtype=torch.float32)
    audio_lengths = torch.zeros(batch_size, dtype=torch.long)
    metadata = torch.zeros((batch_size, len(batch[0]["metadata"])), dtype=torch.float32)
    global_audio = torch.zeros((batch_size, *batch[0]["global_audio"].shape), dtype=torch.float32)
    for row, item in enumerate(batch):
        length = len(item["stop"])
        valid[row, :length] = True
        for name in FIELD_SIZES:
            values = torch.as_tensor(item[name], dtype=torch.long)
            target[name][row, :length] = values
            if length > 1:
                previous[name][row, 1:length] = values[:-1]
        frames = len(item["audio"])
        audio[row, :frames] = torch.as_tensor(item["audio"], dtype=torch.float32)
        audio_lengths[row] = frames
        metadata[row] = torch.as_tensor(item["metadata"], dtype=torch.float32)
        global_audio[row] = torch.as_tensor(item["global_audio"], dtype=torch.float32)
    return {"audio": audio, "audio_lengths": audio_lengths, "metadata": metadata,
            "global_audio": global_audio, "previous": previous, "target": target, "valid": valid}
