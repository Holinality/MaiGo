# -*- coding: utf-8 -*-
"""Loss-aware compound event schema for full maimai chart generation.

Unlike the v1 82-token prototype, one autoregressive step represents one
sampled time point and up to three simultaneous objects.  Spatial attributes,
slide geometry and duration remain supervised instead of being randomized
after generation.
"""
from __future__ import annotations

import math
import re
from fractions import Fraction
from pathlib import Path

TICKS_PER_BEAT = 96  # exact for {4,8,12,16,24,32,48,96}
MAX_SHIFT_BEATS = 8
SHIFT_SIZE = TICKS_PER_BEAT * MAX_SHIFT_BEATS + 1
MAX_SLOTS = 3

KINDS = ("none", "tap", "hold", "slide", "touch", "touch_hold")
SHAPES = ("none", "-", "<", ">", "p", "q", "pp", "qq", "v", "V", "w", "s", "z")
ZONES = ("none", "A", "B", "C", "D", "E")
DURATIONS = (
    Fraction(0), Fraction(1, 16), Fraction(1, 8), Fraction(1, 4),
    Fraction(1, 2), Fraction(3, 4), Fraction(1), Fraction(3, 2),
    Fraction(2), Fraction(3), Fraction(4), Fraction(6), Fraction(8),
)

FIELD_SIZES = {"shift": SHIFT_SIZE, "slot_count": MAX_SLOTS + 1, "stop": 2}
for _slot in range(MAX_SLOTS):
    FIELD_SIZES.update({
        f"kind_{_slot}": len(KINDS), f"key_{_slot}": 9,
        f"shape_{_slot}": len(SHAPES), f"end_{_slot}": 9,
        f"via_{_slot}": 9, f"duration_{_slot}": len(DURATIONS),
        f"wait_{_slot}": len(DURATIONS), f"zone_{_slot}": len(ZONES),
        f"index_{_slot}": 9, f"break_{_slot}": 2, f"ex_{_slot}": 2,
    })


def read_text(path: Path) -> str:
    import utf8_runtime
    for encoding in ("utf-8-sig", "utf-8", "gb18030", "shift_jis"):
        try:
            return path.read_text(encoding=encoding)
        except (OSError, UnicodeDecodeError):
            pass
    return ""


def field(text: str, name: str) -> str:
    match = re.search(rf"(?m)^&{re.escape(name)}=(.*)$", text)
    return match.group(1).strip() if match else ""


def chart_body(text: str, difficulty: int) -> str:
    match = re.search(rf"(?ms)^&inote_{difficulty}=\s*(.*?)(?=^&|\Z)", text)
    return match.group(1) if match else ""


def level_value(text: str, difficulty: int) -> float:
    raw = field(text, f"lv_{difficulty}")
    match = re.match(r"(\d+(?:\.\d+)?)(\+?)", raw)
    return float(match.group(1)) + (0.5 if match.group(2) else 0.0) if match else 10.0


def nearest_duration_id(beats: Fraction | float) -> int:
    value = float(beats)
    return min(range(len(DURATIONS)), key=lambda i: abs(float(DURATIONS[i]) - value))


def note_timing(note: str, bpm: float = 120.0, *, allow_zero: bool = False) -> tuple[Fraction, Fraction]:
    """Return wait/movement in current-BPM beats, including explicit seconds.

    Simai timing forms are verified against MaiMuriDX's duration parser.
    Unsupported durations raise instead of quietly becoming zero labels.
    """
    match = re.search(r'\[([^\]]+)\]', note)
    if not match:
        return Fraction(1), Fraction(0)
    clock = Fraction(str(bpm))
    signature = match[1]
    wait = Fraction(1)
    if '##' in signature:
        seconds, signature = signature.split('##', 1)
        wait = Fraction(seconds) * clock / 60
    explicit_wait = '##' in match[1]
    tempo = clock
    if '#' in signature:
        raw_tempo, signature = signature.split('#', 1)
        if raw_tempo:
            tempo = Fraction(raw_tempo)
            if not explicit_wait:
                wait = clock / tempo
    if ':' in signature:
        denominator, numerator = map(Fraction, signature.split(':',1))
        if denominator<=0:raise ValueError(f'Invalid note timing: {note}')
        duration = 4 * numerator / denominator * clock / tempo
    else:
        duration = Fraction(signature) * clock / 60
    if clock <= 0 or tempo <= 0 or wait < 0 or duration < 0 or (duration == 0 and not allow_zero):
        raise ValueError(f'Invalid note timing: {note}')
    return wait, duration


def duration_from_note(note: str, bpm: float = 120.0) -> Fraction:
    return note_timing(note, bpm)[1]


def empty_object() -> dict[str, int]:
    return {"kind": 0, "key": 0, "shape": 0, "end": 0, "via": 0,
            "duration": 0, "wait": 0, "zone": 0, "index": 0,
            "break": 0, "ex": 0}


def short_arc_shape(start: int, end: int) -> str:
    """Normalize Simai ^ to an equivalent arc without changing its path.

    < and > depend on the starting half, not a fixed rotation direction.
    Verified against Simai documentation and MaiMuriDX's circle aliases.
    """
    if not (1 <= start <= 8 and 1 <= end <= 8):
        raise ValueError('Short arc endpoints must be buttons 1..8')
    clockwise_steps = (end - start) % 8
    if clockwise_steps in (0, 4):
        raise ValueError('Short arc ^ requires a nonzero arc shorter than half a circle')
    clockwise = clockwise_steps < 4
    upper_half = start in (1, 2, 7, 8)
    return '>' if clockwise == upper_half else '<'


def parse_component(component: str, bpm: float = 120.0) -> dict[str, int]:
    # Reject lossy prefix matches: a chain or unknown slide must never become
    # a tap label. New cache builds log and skip unsupported charts explicitly.
    supported = (r'[1-8][bx]*', r'[1-8][bx]*h\[[^\]]+\]',
                 r'[1-8][bx]*(?:pp|qq|[<>^szwvpq\-])[1-8]\[[^\]]+\]',
                 r'[1-8][bx]*V[1-8][1-8]\[[^\]]+\]',
                 r'(?:C|[ABDE][1-8])[bx]*(?:h\[[^\]]+\])?')
    if not any(re.fullmatch(pattern, component) for pattern in supported):
        raise ValueError(f'Unsupported v2 component (refuse lossy label): {component}')
    obj = empty_object()
    obj["break"] = int("b" in re.sub(r"\[[^]]*\]", "", component))
    obj["ex"] = int("x" in re.sub(r"\[[^]]*\]", "", component))
    touch = re.match(r"^([ABCDE])([1-8]?)[bx]*(h)?", component)
    if touch:
        zone, index, hold = touch.groups()
        obj.update(kind=KINDS.index("touch_hold" if hold else "touch"),
                   zone=ZONES.index(zone), index=int(index or 0),
                   duration=nearest_duration_id(duration_from_note(component, bpm)))
        return obj
    slide = re.match(r"^([1-8])[bx]*(pp|qq|[<>^szwVvpq\-])([1-8])([1-8]?)", component)
    if slide:
        start, shape, first_end, second_end = slide.groups()
        if shape == '^':
            shape = short_arc_shape(int(start), int(first_end))
        obj.update(kind=KINDS.index("slide"), key=int(start), shape=SHAPES.index(shape),
                   end=int(second_end or first_end), via=int(first_end) if second_end else 0,
                   duration=nearest_duration_id(duration_from_note(component, bpm)),
                   wait=nearest_duration_id(note_timing(component, bpm)[0]))
        return obj
    hold = re.match(r"^([1-8])[bx]*h", component)
    if hold:
        obj.update(kind=KINDS.index("hold"), key=int(hold.group(1)),
                   duration=nearest_duration_id(duration_from_note(component, bpm)))
        return obj
    tap = re.match(r"^([1-8])", component)
    if tap:
        obj.update(kind=KINDS.index("tap"), key=int(tap.group(1)))
    return obj


def _tick(beat: Fraction) -> int:
    exact = beat * TICKS_PER_BEAT
    return int(round(float(exact)))


def parse_compound_events(text: str, difficulty: int) -> tuple[list[dict], dict]:
    """Parse one chart into ordered compound attack events and metadata."""
    body = chart_body(text, difficulty)
    division, beat, bpm = 4, Fraction(0), 120.0
    events: list[dict] = []
    bpm_changes: list[tuple[int, float]] = []
    quantization_error = 0.0
    body = re.sub(r'(?m)\|\|[^\r\n]*', '', body)
    for raw in body.replace("\r", "").replace("\n", "").split(","):
        raw = raw.strip()
        if any(not value.isdigit() for value in re.findall(r'\{([^}]*)\}', raw)):
            raise ValueError('Unsupported absolute/fractional subdivision; v2 cannot label it losslessly')
        bpm_values = re.findall(r"\((\d+(?:\.\d+)?)\)", raw)
        div_values = re.findall(r"\{(\d+)\}", raw)
        if bpm_values:
            bpm = float(bpm_values[-1])
            bpm_changes.append((_tick(beat), bpm))
        if div_values:
            division = max(1, int(div_values[-1]))
        note = re.sub(r"\([^)]*\)|\{[^}]*\}", "", raw).strip()
        if note == "E":
            break
        if note:
            items = []
            for item in note.split('/'):
                if re.fullmatch(r'[1-8]+', item):
                    items.extend(item)
                elif item:
                    items.append(item)
            if len(items) > MAX_SLOTS:
                raise ValueError('More than three objects: v2 cannot represent this event')
            components = [parse_component(item, bpm) for item in items]
            components = [item for item in components if item["kind"]]
            if components:
                exact_tick = float(beat * TICKS_PER_BEAT)
                tick = int(round(exact_tick))
                quantization_error = max(quantization_error, abs(exact_tick - tick))
                events.append({"tick": tick, "slots": components})
        beat += Fraction(4, division)
    whole = field(text, "wholebpm")
    if not bpm_changes and whole:
        try:
            bpm = float(whole)
        except ValueError:
            pass
    metadata = {"bpm": bpm_changes[0][1] if bpm_changes else bpm,
                "bpm_changes": bpm_changes, "level": level_value(text, difficulty),
                "difficulty": difficulty, "quantization_error_ticks": quantization_error}
    return events, metadata


def encode_window(events: list[dict], start_tick: int, end_tick: int) -> dict[str, list[int]]:
    rows = [item for item in events if start_tick <= item["tick"] < end_tick]
    encoded = {name: [] for name in FIELD_SIZES}
    previous = start_tick
    for item in rows:
        encoded["shift"].append(min(SHIFT_SIZE - 1, max(0, item["tick"] - previous)))
        previous = item["tick"]
        slots = item["slots"][:MAX_SLOTS]
        encoded["slot_count"].append(len(slots))
        encoded["stop"].append(0)
        for slot in range(MAX_SLOTS):
            obj = slots[slot] if slot < len(slots) else empty_object()
            for attr in ("kind", "key", "shape", "end", "via", "duration", "wait", "zone", "index", "break", "ex"):
                encoded[f"{attr}_{slot}"].append(obj[attr])
    encoded["shift"].append(0)
    encoded["slot_count"].append(0)
    encoded["stop"].append(1)
    for slot in range(MAX_SLOTS):
        for attr in ("kind", "key", "shape", "end", "via", "duration", "wait", "zone", "index", "break", "ex"):
            encoded[f"{attr}_{slot}"].append(0)
    return encoded


def discover_difficulties(text: str) -> list[int]:
    return [difficulty for difficulty in range(1, 8) if chart_body(text, difficulty).strip()]


def chart_identity(path: Path, difficulty: int) -> str:
    return f"{path.parent.resolve()}::diff{difficulty}"


def song_split(identity: str) -> str:
    """Song-level deterministic 80/10/10 split; overlapping windows never leak."""
    import hashlib
    value = int(hashlib.sha1(identity.split("::", 1)[0].encode("utf-8")).hexdigest()[:8], 16) % 10
    return "train" if value < 8 else "validation" if value == 8 else "test"


def metadata_vector(meta: dict, phase: float = 0.0, version: float = 0.0) -> list[float]:
    bpm = max(20.0, min(400.0, float(meta.get("bpm", 120.0))))
    level = max(1.0, min(15.0, float(meta.get("level", 10.0))))
    difficulty = max(1, min(7, int(meta.get("difficulty", 5))))
    return [math.log2(bpm) / 9.0, level / 15.0, difficulty / 7.0,
            max(0.0, min(1.0, phase)), max(0.0, min(1.0, version))]
