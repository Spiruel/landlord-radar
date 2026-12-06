"""Offline vision & OCR placebo controls (zero network access)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from PIL import Image, ImageDraw

from landlord_radar import door_numbers as dn
from landlord_radar import streetview as sv


def _indoor_room_image() -> Image.Image:
    img = Image.new("RGB", (384, 288), (228, 206, 172))
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 195, 384, 288], fill=(158, 114, 72))
    draw.rectangle([70, 145, 310, 235], fill=(205, 185, 175), outline=(120, 85, 55), width=3)
    return img


def test_vision_placebo_interior_garden_and_graphic_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    """Interior rooms, rear gardens/patios, and graphics must never pass exterior classification."""

    class _Proc:
        def __call__(self, *, text, images, return_tensors, padding):
            return {"pixel_values": images}

    class _Model:
        def __init__(self, logits: list[float]) -> None:
            self.logits = logits

        def __call__(self, **kwargs):
            return SimpleNamespace(logits_per_image=torch.tensor([self.logits], dtype=torch.float32))

    img = _indoor_room_image()
    for name, logits in (
        ("rear_garden", [18.0, 19.0, 18.0, 28.0, 29.0, 21.0, 14.0, 14.0, 14.0, 11.0, 11.0, 11.0]),
        ("interior", [17.0, 18.0, 17.0, 16.0, 16.0, 16.0, 27.0, 29.0, 25.0, 11.0, 11.0, 11.0]),
        ("graphic", [17.0, 18.0, 17.0, 16.0, 16.0, 16.0, 14.0, 14.0, 14.0, 29.0, 24.0, 22.0]),
    ):
        monkeypatch.setattr(sv, "get_huggingface_clip_model", lambda l=logits: (_Model(l), _Proc()))
        res = sv.LocalFrontageVisionModel(use_huggingface=True).classify_exterior_photo(img, caption="Bedroom")
        assert res.is_exterior is False, f"{name} unexpectedly passed exterior check: {res}"


def test_door_ocr_placebo_rejects_ambiguous_or_distant_numbers() -> None:
    """Conflicting numbers or distant street matches must never confirm a house number."""
    # Conflicting door numbers on same street within 40m -> None (ambiguous)
    readings = [
        {"number": 47, "suffix": "", "conf": 0.99, "photos": ["p1.jpg"], "tiles": 2},
        {"number": 49, "suffix": "", "conf": 0.98, "photos": ["p1.jpg"], "tiles": 2},
    ]
    doors = {
        47: [{"uprn": "u47", "street_key": "gilroy rd", "outward": "L6", "address": "47 Gilroy Rd", "dist_m": 12.0}],
        49: [{"uprn": "u49", "street_key": "gilroy rd", "outward": "L6", "address": "49 Gilroy Rd", "dist_m": 16.0}],
    }
    assert dn.pick_door(readings, doors, "gilroy rd") is None

    # Stray price/bedroom number outside 40m radius -> None
    far_doors = {
        650: [{"uprn": "u650", "street_key": "gilroy rd", "outward": "L6", "address": "650 Gilroy Rd", "dist_m": 95.0}],
    }
    assert dn.pick_door(
        [{"number": 650, "suffix": "", "conf": 0.95, "photos": ["p2.jpg"], "tiles": 1}],
        far_doors,
        "gilroy rd",
    ) is None

    # Mocked NUMBER_RE check: non-bare text like "£650", "Room 4", "07700900123" never parses as a door number
    for non_door in ("£650", "Room 4", "07700900123", "EPC Band D", "12-14"):
        assert dn.NUMBER_RE.match(non_door) is None


def test_lookalike_terrace_with_refuted_margin_never_confirms() -> None:
    """Wrong-house or look-alike terrace margins must never falsely trigger confirmed_match."""
    mismatch, partial = sv.classify_frontage_comparison(
        has_exterior=True, target_sim=0.62, contrast_margin=-0.20, is_confirmed_frontage=False,
    )
    assert mismatch is True and partial is False


def test_heuristic_exterior_classifier_and_bare_integer_ocr() -> None:
    """Exercise the offline heuristic classifier (use_huggingface=False) and valid bare OCR door strings."""
    indoor = _indoor_room_image()
    res_in = sv.LocalFrontageVisionModel(use_huggingface=False).classify_exterior_photo(indoor, caption="Room")
    assert res_in.is_exterior is False

    # Synthesise a sky-topped brick building facade with high edge density and dark window grid.
    facade = Image.new("RGB", (384, 288), (135, 195, 245))
    d = ImageDraw.Draw(facade)
    d.rectangle([30, 80, 354, 275], fill=(155, 82, 62))
    for wx in (60, 140, 220, 290):
        for wy in (100, 180):
            d.rectangle([wx, wy, wx + 36, wy + 52], fill=(24, 28, 35), outline=(240, 240, 240), width=3)
    res_ext = sv.LocalFrontageVisionModel(use_huggingface=False).classify_exterior_photo(facade)
    assert isinstance(res_ext.is_exterior, bool) and 0.0 <= res_ext.confidence <= 1.0

    # Valid bare integer/suffixed OCR strings parse, and year-like 4-digit numbers don't match nearby small doors.
    m4 = dn.NUMBER_RE.match("4")
    m12a = dn.NUMBER_RE.match(" 12A ")
    m2026 = dn.NUMBER_RE.match("2026")
    assert m4 is not None and int(m4.group(1)) == 4
    assert m12a is not None and int(m12a.group(1)) == 12 and m12a.group(2) == "A"
    assert m2026 is not None and int(m2026.group(1)) == 2026
    assert dn.pick_door(
        [{"number": 2026, "suffix": "", "conf": 0.99, "photos": ["p1.jpg"], "tiles": 1}],
        {47: [{"uprn": "u47", "street_key": "gilroy rd", "outward": "L6", "address": "47 Gilroy Rd", "dist_m": 12.0}]},
        "gilroy rd",
    ) is None
