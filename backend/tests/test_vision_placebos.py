"""Offline vision & OCR placebo controls (zero network access)."""

from __future__ import annotations

from types import SimpleNamespace

import duckdb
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
