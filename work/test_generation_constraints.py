from __future__ import annotations

from fractions import Fraction

from chart_schema_v2 import DURATIONS, FIELD_SIZES, KINDS, MAX_SLOTS, SHAPES
from generate_transformer_v2 import (legalize, repair_hand_budget,
                                     repair_terminal_conflicts,
                                     sanitize_slide_geometry, validate_events)
from generation_contracts import slide_routes


def blank_row() -> dict[str, int]:
    return {name: 0 for name in FIELD_SIZES}


def slide(start: int, end: int, shape: str = "-", wait: Fraction = Fraction(1),
          duration: Fraction = Fraction(1, 2)) -> dict[str, int]:
    row = blank_row()
    row.update(slot_count=1, stop=0, kind_0=KINDS.index("slide"), key_0=start,
               end_0=end, shape_0=SHAPES.index(shape),
               wait_0=DURATIONS.index(wait), duration_0=DURATIONS.index(duration))
    return row


def tap(key: int) -> dict[str, int]:
    row = blank_row()
    row.update(slot_count=1, stop=0, kind_0=KINDS.index("tap"), key_0=key)
    return row


def test_predicted_slide_wait_is_preserved() -> None:
    row = slide(1, 5, wait=Fraction(1, 2))
    legalize(row, [])
    assert DURATIONS[row["wait_0"]] == Fraction(1, 2)


def test_zero_slide_wait_is_not_replaced() -> None:
    row = slide(1, 5)
    row["wait_0"] = 0
    legalize(row, [])
    assert DURATIONS[row["wait_0"]] == Fraction(0)


def test_normal_slide_does_not_move_adjacent_terminal_note() -> None:
    source, future = slide(1, 5, "-"), tap(4)
    repair_terminal_conflicts([(0, source), (144, future)], bpm=120)
    assert future["key_0"] == 4


def test_w_slide_protects_adjacent_terminal_note() -> None:
    source, future = slide(1, 5, "w"), tap(4)
    repair_terminal_conflicts([(0, source), (144, future)], bpm=120)
    assert future["key_0"] != 4


def test_same_lane_slide_is_canonicalized() -> None:
    row = slide(1, 1, "-")
    assert sanitize_slide_geometry(row, 0)
    assert (1,row['shape_0'],row['end_0'],row['via_0']) in slide_routes()
    assert not validate_events([(0, row)])


def test_fixed_geometry_slide_uses_opposite_terminal() -> None:
    row = slide(2, 5, "w")
    assert sanitize_slide_geometry(row, 0)
    assert row["end_0"] == 6
    assert not validate_events([(0, row)])


def test_via_slide_uses_verified_route() -> None:
    row = slide(1, 5, "V")
    assert sanitize_slide_geometry(row, 0)
    assert SHAPES[row["shape_0"]] == "V"
    assert not validate_events([(0, row)])


def test_more_than_two_sustained_objects_are_downgraded() -> None:
    first, second, third = slide(1, 5), slide(2, 6), slide(3, 7)
    repairs = repair_hand_budget([(0, first), (12, second), (24, third)])
    assert repairs == 1
    assert KINDS[third["kind_0"]] == "tap"


if __name__ == "__main__":
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
        print(f"PASS {test.__name__}")
