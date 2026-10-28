# -*- coding: utf-8 -*-
"""Constrained full-chart generation for the compound-event Transformer."""
from __future__ import annotations

import argparse
import json
import math
from fractions import Fraction
from pathlib import Path

import librosa
import numpy as np
import torch

from chart_schema_v2 import (DURATIONS, FIELD_SIZES, KINDS, MAX_SLOTS, SHAPES,
                             TICKS_PER_BEAT, ZONES, metadata_vector,
                             parse_compound_events, read_text)
from dataset_v2 import HOP, SR, extract_audio, global_audio_plan
from dataset_v2 import tick_to_seconds
from generation_contracts import canonicalize, exact_grid, fit_spans, slide_routes
from quality_gate import publish_candidate
from model_v2 import ChartTransformerV2, ModelConfig


def detect_bpm(audio: Path) -> float:
    y, _ = librosa.load(str(audio), sr=SR, mono=True)
    onset = librosa.onset.onset_strength(y=y, sr=SR, hop_length=HOP)
    tempo, _ = librosa.beat.beat_track(onset_envelope=onset, sr=SR, hop_length=HOP)
    return float(np.asarray(tempo).reshape(-1)[0])


def choose(logits: torch.Tensor, temperature: float, top_k: int) -> int:
    logits = logits.float() / max(0.1, temperature)
    if top_k <= 1:
        return int(logits.argmax())
    values, indices = torch.topk(logits, min(top_k, logits.numel()))
    return int(indices[torch.multinomial(torch.softmax(values, -1), 1)])


def legalize(row: dict[str, int], previous_keys: list[int]) -> dict[str, int]:
    # Training preserves rare three-object official configurations, but normal
    # generation defaults to arcade-safe single/double actions.
    count = max(1, min(2, row["slot_count"]))
    row["slot_count"] = count
    occupied = set()
    for slot in range(count):
        kind = row[f"kind_{slot}"] or KINDS.index("tap")
        row[f"kind_{slot}"] = kind
        if kind in (KINDS.index("tap"), KINDS.index("hold"), KINDS.index("slide")):
            key = row[f"key_{slot}"] or (1 + ((previous_keys[-1] + 1) % 8) if previous_keys else 1)
            if key in occupied:
                key = next((candidate for candidate in range(1, 9) if candidate not in occupied), key)
            row[f"key_{slot}"] = key; occupied.add(key)
            if kind == KINDS.index("slide"):
                sanitize_slide_geometry(row, slot)
                if row[f"duration_{slot}"] == 0:
                    row[f"duration_{slot}"] = DURATIONS.index(Fraction(1, 2))
                # ID 0 is an explicit zero wait, not a missing-value marker.
        else:
            if row[f"zone_{slot}"] == 0:
                row[f"zone_{slot}"] = ZONES.index("C")
            if row[f"zone_{slot}"] == ZONES.index("C"):
                row[f"index_{slot}"] = 0
    outer = [row[f"key_{slot}"] for slot in range(count) if row[f"key_{slot}"]]
    previous_keys.extend(outer)
    if len(previous_keys) > 8:
        del previous_keys[:-8]
    return row


def circular_distance(left: int, right: int) -> int:
    return min((left - right) % 8, (right - left) % 8)


def sanitize_slide_geometry(row: dict[str, int], slot: int) -> bool:
    """Legacy repair uses verified topology; circles may return to their start."""
    names = [f'{attr}_{slot}' for attr in ('key','shape','end','via')]
    original = tuple(row[name] for name in names)
    if original in slide_routes():
        return False
    candidates = [route for route in slide_routes() if route[0] == original[0]]
    if not candidates:
        raise ValueError('Invalid slide start')
    selected = min(candidates, key=lambda route: (route[1] != original[1], route[2] != original[2],
                                                 route[3] != original[3], route))
    row.update(zip(names, selected))
    return True


def repair_hand_budget(events: list[tuple[int, dict]]) -> int:
    """Downgrade objects that would require more than two sustained hands."""
    active: list[int] = []
    repairs = 0
    for tick, row in sorted(events, key=lambda item: item[0]):
        active = [end for end in active if end > tick]
        for slot in range(row["slot_count"]):
            kind = KINDS[row[f"kind_{slot}"]]
            if kind not in ("hold", "touch_hold", "slide"):
                continue
            duration = DURATIONS[row[f"duration_{slot}"]] or Fraction(1, 2)
            wait = DURATIONS[row[f"wait_{slot}"]] if kind == "slide" else Fraction(0)
            end_tick = tick + round(float(wait + duration) * TICKS_PER_BEAT)
            if len(active) >= 2:
                row[f"kind_{slot}"] = KINDS.index("touch" if kind == "touch_hold" else "tap")
                row[f"duration_{slot}"] = 0
                row[f"wait_{slot}"] = 0
                repairs += 1
            else:
                active.append(end_tick)
    return repairs


def validate_events(events: list[tuple[int, dict]]) -> list[str]:
    errors: list[str] = []
    for tick, row in events:
        seen: set[int] = set()
        if not 1 <= row.get("slot_count", 0) <= 2:
            errors.append(f"tick {tick}: slot_count")
        for slot in range(max(0, min(2, row.get("slot_count", 0)))):
            kind = KINDS[row[f"kind_{slot}"]]
            key = row[f"key_{slot}"]
            if kind in ("tap", "hold", "slide"):
                if not 1 <= key <= 8 or key in seen:
                    errors.append(f"tick {tick}: duplicate/invalid key {key}")
                seen.add(key)
            if kind == "slide":
                end = row[f"end_{slot}"]
                shape = SHAPES[row[f"shape_{slot}"]]
                route = (key, row[f'shape_{slot}'], end, row[f'via_{slot}'])
                if route not in slide_routes():
                    errors.append(f"tick {tick}: invalid slide {key}{shape}{end}")
                if not DURATIONS[row[f"duration_{slot}"]]:
                    errors.append(f"tick {tick}: zero slide duration")
    return errors


def repair_terminal_conflicts(events: list[tuple[int, dict]], bpm: float) -> int:
    """Protect only the terminal judgement approach through tail+200 ms."""
    repairs = 0
    for tick, row in events:
        for slot in range(row["slot_count"]):
            if KINDS[row[f"kind_{slot}"]] != "slide":
                continue
            destination = row[f"end_{slot}"]
            duration = DURATIONS[row[f"duration_{slot}"]] or Fraction(1, 2)
            wait = DURATIONS[row[f"wait_{slot}"]]
            launch = tick + round(float(wait) * TICKS_PER_BEAT)
            tail = launch + round(float(duration) * TICKS_PER_BEAT)
            guard = math.ceil(0.2 * bpm / 60.0 * TICKS_PER_BEAT)
            terminal_entry = max(launch, tail - guard)
            shape = SHAPES[row[f"shape_{slot}"]]
            # Normal slides protect only their actual destination. A w slide
            # has a wide terminal judgement, so also protect both neighbours.
            protected = {destination}
            if shape == "w":
                protected.update({1 + (destination - 2) % 8, 1 + destination % 8})
            for future_tick, future in events:
                if not terminal_entry <= future_tick <= tail + guard:
                    continue
                occupied = {future[f"key_{index}"] for index in range(future["slot_count"])
                            if future[f"key_{index}"]}
                for future_slot in range(future["slot_count"]):
                    key = future[f"key_{future_slot}"]
                    if not key or key not in protected:
                        continue
                    replacement = next((candidate for offset in (2, 6, 3, 5, 4)
                                        if (candidate := 1 + ((key - 1 + offset) % 8)) not in protected
                                        and candidate not in occupied), None)
                    if replacement:
                        occupied.discard(key); occupied.add(replacement)
                        future[f"key_{future_slot}"] = replacement; repairs += 1
                        if KINDS[future[f"kind_{future_slot}"]] == "slide":
                            sanitize_slide_geometry(future, future_slot)
    return repairs


def constrain_logits(logits, row, routes, temperature, top_k):
    """Select dependent fields jointly from allowed support, then zero padding."""
    count = choose(logits['slot_count'][0,-1,1:3],temperature,top_k)+1
    row['slot_count'] = count
    occupied = set()
    for slot in range(count):
        def pick(attr, allowed):
            values = logits[f'{attr}_{slot}'][0,-1,list(allowed)]
            return list(allowed)[choose(values,temperature,top_k)]
        kind = pick('kind',range(1,len(KINDS)))
        row[f'kind_{slot}'] = kind
        if KINDS[kind] == 'slide':
            valid = torch.ones(len(routes),dtype=torch.bool,device=routes.device)
            for key in occupied:
                valid &= routes[:,0] != key
            candidates = routes[valid]
            score = sum(logits[f'{attr}_{slot}'][0,-1].float().log_softmax(-1)[candidates[:,i]]
                        for i,attr in enumerate(('key','shape','end','via')))
            selected = candidates[choose(score,temperature,top_k)].tolist()
            for attr,value in zip(('key','shape','end','via'),selected):
                row[f'{attr}_{slot}'] = value
            occupied.add(selected[0])
        elif KINDS[kind] in ('tap','hold'):
            key=pick('key',[k for k in range(1,9) if k not in occupied])
            row[f'key_{slot}']=key;occupied.add(key)
        else:
            zone=pick('zone',range(1,len(ZONES)))
            row[f'zone_{slot}']=zone
            row[f'index_{slot}']=0 if ZONES[zone]=='C' else pick('index',range(1,9))
        if KINDS[kind] in ('hold','touch_hold','slide'):
            row[f'duration_{slot}']=pick('duration',range(1,len(DURATIONS)))
    return canonicalize(row)


@torch.inference_mode()
def decode_window(model, local_audio, global_audio, meta, device, forced_ticks=None,
                  max_events=512, temperature=0.7, top_k=1):
    model.eval(); fields = {name: [0] for name in FIELD_SIZES}; rows = []
    audio = torch.as_tensor(local_audio, dtype=torch.float32, device=device).unsqueeze(0)
    audio_lengths = torch.tensor([len(local_audio)], device=device)
    whole = torch.as_tensor(global_audio, dtype=torch.float32, device=device).unsqueeze(0)
    metadata = torch.as_tensor(meta, dtype=torch.float32, device=device).unsqueeze(0)
    amp_enabled = device.type == "cuda"
    amp_dtype = torch.bfloat16 if amp_enabled and torch.cuda.is_bf16_supported() else torch.float16
    with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
        memory, memory_padding = model.encode_audio(audio, audio_lengths, whole, metadata)
    previous_keys, previous_tick = [], 0
    target_count = len(forced_ticks) if forced_ticks is not None else None
    routes = torch.tensor(slide_routes(),dtype=torch.long,device=device)
    for step in range(target_count if target_count is not None else max_events):
        previous = {name: torch.tensor([values], dtype=torch.long, device=device)
                    for name, values in fields.items()}
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
            logits = model.decode_events(memory, memory_padding, previous)
        row = {name: choose(value[0, -1], temperature, top_k) for name, value in logits.items()}
        if forced_ticks is not None:
            tick = forced_ticks[step]
            row["shift"] = max(0, min(FIELD_SIZES["shift"] - 1, tick - previous_tick))
            row["stop"] = 0
            previous_tick = tick
        else:
            # Preserve native model ticks. The renderer now represents every
            # integer tick exactly instead of snapping/dropping attacks.
            row["shift"] = max(1, min(FIELD_SIZES["shift"] - 1, row['shift']))
            if step < 8:
                row["stop"] = 0
        if row["stop"]:
            break
        row = constrain_logits(logits,row,routes,temperature,top_k); rows.append(row)
        for name in FIELD_SIZES:
            fields[name].append(row[name])
    return rows


def duration_text(duration_id: int) -> str:
    beats = DURATIONS[max(0, min(len(DURATIONS) - 1, duration_id))]
    if not beats:
        beats = Fraction(1, 2)
    return f"[{4 * beats.denominator}:{beats.numerator}]"


def object_text(row: dict[str, int], slot: int, bpm: float = 120.0) -> str:
    kind = KINDS[row[f"kind_{slot}"]]
    modifier = ("b" if row[f"break_{slot}"] else "") + ("x" if row[f"ex_{slot}"] else "")
    if kind in ("touch", "touch_hold"):
        zone = ZONES[row[f"zone_{slot}"]]; index = row[f"index_{slot}"]
        token = f"{zone}{index if zone != 'C' and index else ''}{modifier}"
        return token + ("h" + duration_text(row[f"duration_{slot}"]) if kind == "touch_hold" else "")
    key = row[f"key_{slot}"]
    if kind == "hold":
        return f"{key}{modifier}h{duration_text(row[f'duration_{slot}'])}"
    if kind == "slide":
        shape = SHAPES[row[f"shape_{slot}"]]; end = row[f"end_{slot}"]; via = row[f"via_{slot}"]
        route = f"V{via or (1 + key % 8)}{end}" if shape == "V" else f"{shape}{end}"
        wait = DURATIONS[row[f'wait_{slot}']]
        duration = duration_text(row[f'duration_{slot}'])
        if wait != 1:
            duration = f"[{float(wait) * 60 / bpm:.12g}##{duration[1:-1]}]"
        return f"{key}{modifier}{route}{duration}"
    return f"{key}{modifier}"


def render(events: list[tuple[int, dict]], bpm: float, title: str, level: float, difficulty: int,
           first: float = 0.0, bpm_changes=None) -> str:
    by_tick = {}
    for tick, row in events:
        if tick in by_tick:
            raise ValueError(f'Duplicate event tick: {tick}')
        local_bpm = bpm
        for change_tick, tempo in sorted(bpm_changes or []):
            if change_tick > tick:
                break
            local_bpm = tempo
        token = "/".join(object_text(row, slot, local_bpm) for slot in range(row["slot_count"]))
        by_tick[tick] = token
    body = exact_grid(by_tick, bpm, bpm_changes)
    return (f"&title={title}\n&artist=\n&first={first:.12g}\n&des=Transformer v2 compound-event\n"
            f"&clock_count=4\n&wholebpm={bpm:g}\n&lv_{difficulty}={level:g}\n"
            f"&des_{difficulty}=Transformer v2 - review required\n&inote_{difficulty}=\n" +
            body + "\nE\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("audio", "fit"), default="audio")
    parser.add_argument("--source", type=Path, help="maidata used for fit-mode sampling times")
    parser.add_argument("--difficulty", type=int, choices=range(1, 8), default=5)
    parser.add_argument("--level", type=float, default=12.0)
    parser.add_argument("--bpm", type=float, default=0.0)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-k", type=int, default=1)
    args = parser.parse_args()
    # Keep restricted checkpoint loading while accepting PyTorch's own version
    # metadata value present in checkpoints created by older releases.
    with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.enable_flash_sdp(True)
        torch.backends.cuda.enable_mem_efficient_sdp(True)
        torch.backends.cuda.enable_cudnn_sdp(True)
    model = ChartTransformerV2(ModelConfig(**checkpoint["model_config"])).to(device)
    model.load_state_dict(checkpoint["model"])
    audio = extract_audio(args.audio); global_plan = global_audio_plan(audio)
    first, tempo_map = 0.0, []
    bpm = args.bpm or detect_bpm(args.audio); meta = metadata_vector(
        {"bpm": bpm, "level": args.level, "difficulty": args.difficulty}, 0.0)
    if args.mode == "fit":
        if not args.source:
            parser.error("fit mode requires --source")
        from chart_schema_v2 import field
        source_text = read_text(args.source)
        source_events, source_meta = parse_compound_events(source_text, args.difficulty)
        first = float(field(source_text, 'first') or 0)
        bpm = source_meta['bpm']
        if args.bpm and not math.isclose(args.bpm, bpm, rel_tol=1e-6):
            parser.error('Fit BPM differs from source: changing it would move the original audio timestamps')
        tempo_map = source_meta['bpm_changes']
        if len({value for _, value in tempo_map}) > 1:
            parser.error('Variable-BPM Fit requires a tempo-aware playability checker; export blocked')
        ticks = [event["tick"] for event in source_events]
        generated = []
        for start_tick, end_tick, owned in fit_spans(ticks):
            begin = tick_to_seconds(start_tick, tempo_map, bpm, first)
            end = tick_to_seconds(end_tick, tempo_map, bpm, first)
            f0, f1 = max(0, round(begin * SR / HOP)), min(len(audio), round(end * SR / HOP))
            if f1 - f0 < 8:
                raise ValueError(f'Fit events at tick {start_tick} lie outside the audio')
            meta = metadata_vector({**source_meta, 'level': args.level},
                                   start_tick / max(80 * TICKS_PER_BEAT, ticks[-1] + TICKS_PER_BEAT))
            rows = decode_window(model, audio[f0:f1], global_plan, meta, device,
                                 forced_ticks=[t - start_tick for t in owned],
                                 temperature=args.temperature, top_k=args.top_k)
            if len(rows) != len(owned):
                raise ValueError('Fit decoder changed the source event count')
            generated.extend(zip(owned, rows))
        title = args.source.parent.name
    else:
        total_beats = len(audio) * HOP / SR * bpm / 60.0
        generated = []; start = 0
        while start < total_beats:
            f0 = round(start * 60 / bpm * SR / HOP); f1 = min(len(audio), round((start + 80) * 60 / bpm * SR / HOP))
            meta = metadata_vector({'bpm': bpm, 'level': args.level, 'difficulty': args.difficulty},
                                   start / max(80, total_beats))
            rows = decode_window(model, audio[f0:f1], global_plan, meta, device,
                                 temperature=args.temperature, top_k=args.top_k)
            tick = round(start * TICKS_PER_BEAT)
            for row in rows:
                tick += row["shift"]
                if tick < min(round((start + 40) * TICKS_PER_BEAT), math.ceil(total_beats * TICKS_PER_BEAT)):
                    generated.append((tick, row))
            start += 40
        title = args.audio.stem
    geometry_repairs = 0
    for _, row in generated:
        for slot in range(row["slot_count"]):
            if KINDS[row[f"kind_{slot}"]] == "slide":
                geometry_repairs += int(sanitize_slide_geometry(row, slot))
    # The old heuristic ignored taps and reserved slide wait time as a hand.
    # It was not a valid playability proof and destroyed chart structure.
    hand_repairs = 0
    # Do not change keys after decoding: edits invalidate other slide geometry
    # and the musical prefix. Independent inspection rejects bad candidates.
    safety_repairs = 0
    validation_errors = validate_events(generated)
    if validation_errors:
        raise RuntimeError("refusing invalid chart export: " + "; ".join(validation_errors[:20]))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    chart_text = render(generated, bpm, title, args.level, args.difficulty, first, tempo_map)
    reparsed, _ = parse_compound_events(chart_text, args.difficulty)
    if [item['tick'] for item in reparsed] != [tick for tick, _ in generated]:
        raise ValueError('Export round-trip moved or dropped event timestamps')
    gate = publish_candidate(chart_text, args.output, args.difficulty,
                               Path(__file__).with_name('muri-checker.json'),schema='v2')
    print(json.dumps({"mode": args.mode, "bpm": bpm,
                      "checkpoint": str(args.checkpoint.resolve()),
                      "checkpoint_epoch": checkpoint.get('epoch'),
                      "events": len(generated), "geometry_repairs": geometry_repairs,
                      "hand_repairs": hand_repairs, "terminal_repairs": safety_repairs,
                      "validation_errors": len(validation_errors),
                      "validation_scope": "local_structure_plus_MaiMuriDX",
                      "temperature": args.temperature, "top_k": args.top_k,
                      "device": str(device), **gate}, ensure_ascii=False))
    if not gate['passed']:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
