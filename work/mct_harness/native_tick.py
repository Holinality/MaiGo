"""Cache the native tick loop's invariant geometry and pad transitions."""
from functools import lru_cache
import inspect
from textwrap import dedent


def accelerated_tick(judge, *, contact_schedule=False):
    native=judge.JudgeManager.tick
    try:
        text=dedent(inspect.getsource(native))
    except (OSError,TypeError):
        if contact_schedule:
            raise RuntimeError('GPU contacts require inspectable native tick')
        return native
    replacements=(
        ("for note in self.note_sequence[self.note_pointer:]:",
         "for index in range(self.note_pointer,len(self.note_sequence)):\n        note = self.note_sequence[index]"),
        ("for action in self.action_sequence[self.action_pointer:]:",
         "for index in range(self.action_pointer,len(self.action_sequence)):\n        action = self.action_sequence[index]"),
        ("{p: None for p in Pad}", "_empty_pads.copy()"),
        ("for pad in Pad:\n            if abs(pad.vec - center) <= (pad.radius + radius):\n                next_pad_state |= 1 << pad.value\n                pad_source_dict[pad] = action",
         "for pad, bit in _touch_pads(center, radius):\n            next_pad_state |= bit\n            pad_source_dict[pad] = action"),
        ("for pad in Pad:\n        if pad_down_this_tick & (1 << pad.value):",
         "for pad, bit in _changed_pads(pad_down_this_tick | pad_up_this_tick):\n        if pad_down_this_tick & bit:"),
        ("if pad_up_this_tick & (1 << pad.value):", "if pad_up_this_tick & bit:"),
    )
    for index,(old,new) in enumerate(replacements):
        # Unrecognized upstream versions continue to use the native method.
        if text.count(old)!=(2 if index==2 else 1):
            if contact_schedule:
                raise RuntimeError('GPU contacts require the expected native tick')
            return native
        text=text.replace(old,new)

    if contact_schedule:
        start=text.index("    # 首先计算本tick内的触点")
        end=text.index("    # 出现多押的情况，记录多押无理",start)
        text=text[:start]+(
            "    this_frame_touch_points, next_pad_state, hand_count = "
            "schedule.apply(self, pad_down_source_dict, pad_source_dict)\n\n"
        )+text[end:]
        text=text.replace('def tick(self, elapsed_time: float)',
                          'def tick(self, elapsed_time: float, schedule)',1)

    pads=tuple((pad,1<<pad.value,pad.vec,pad.radius) for pad in judge.Pad)
    pad_bits=tuple((pad,bit) for pad,bit,_,_ in pads)
    empty=dict.fromkeys(pad for pad,_ in pad_bits)

    @lru_cache(maxsize=65536)
    def touch_pads(center,radius):
        return tuple((pad,bit) for pad,bit,vec,pad_radius in pads
                     if abs(vec-center)<=pad_radius+radius)

    @lru_cache(maxsize=2048)
    def changed_pads(bits):
        # Native enum order matters when several touches arrive together.
        return tuple((pad,bit) for pad,bit in pad_bits if bits&bit)

    namespace=dict(native.__globals__,_empty_pads=empty,_touch_pads=touch_pads,_changed_pads=changed_pads)
    exec(compile("from __future__ import annotations\n"+text,judge.__file__,'exec'),namespace)
    return namespace['tick']
