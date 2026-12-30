import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from recognize import CLASS_NAMES, classify_vehicle_type, merge_results, read_plate


def test_merge_results():
    assert merge_results("12가3456", "12나3456") == "12가3456"
    assert merge_results("1234568", "123가4568") == "123가4568"
    assert merge_results("123456", "12허3456") == "12허3456"  # not a detector class


def test_classify_vehicle_type():
    assert classify_vehicle_type("12") == "승용차"
    assert classify_vehicle_type("800") == "화물차"
    assert classify_vehicle_type("가1") == "알 수 없는 종류"


def fake_box(name, x):
    value = lambda v: SimpleNamespace(item=lambda: v)
    return SimpleNamespace(
        xyxy=[np.array([x, 10.0, x + 8, 30.0])],
        conf=[value(0.9)],
        cls=[value(CLASS_NAMES.index(name))],
    )


def test_read_plate_sorts_characters_and_survives_empty_ocr():
    boxes = [fake_box("License_Plate", 0)]
    boxes += [fake_box(c, 10 * i) for i, c in reversed(list(enumerate("123가4568")))]
    model = SimpleNamespace(predict=lambda *a, **k: [SimpleNamespace(boxes=boxes)])
    ocr = SimpleNamespace(ocr=lambda *a, **k: [None])
    _, plate = read_plate(model, ocr, Image.new("RGB", (100, 40)))
    assert plate == "123가4568"
