"""Unit tests for the submission frame-window generator."""

import pytest

from app.submission.frame_window import (
    FpsMapError,
    anchor_to_frame,
    forward_block,
    parse_seconds,
)

FPS_MAP = {
    "L21_V001": {"fps": 30.0, "frame_min": 0, "frame_max": 37716},
    "L25_V008": {"fps": 29.97, "frame_min": 0, "frame_max": 36320},
    "L24_V044": {"fps": 26.44, "frame_min": 0, "frame_max": 930},
}


class TestParseSeconds:
    def test_mmss(self):
        assert parse_seconds("12:34") == 754.0
        assert parse_seconds("0:05") == 5.0
        assert parse_seconds("1:00") == 60.0

    def test_mmss_fraction(self):
        assert parse_seconds("12:34.5") == 754.5

    def test_plain_seconds(self):
        assert parse_seconds("754") == 754.0
        assert parse_seconds("754.5") == 754.5

    def test_whitespace(self):
        assert parse_seconds("  12:34  ") == 754.0

    def test_invalid(self):
        for bad in ("abc", "12:99", "", "-5"):
            with pytest.raises(ValueError):
                parse_seconds(bad)


class TestAnchorToFrame:
    def test_bare_number_is_frame_id(self):
        assert anchor_to_frame(FPS_MAP, "L21_V001", "754") == 754

    def test_timestamp_converts_via_fps(self):
        assert anchor_to_frame(FPS_MAP, "L21_V001", "12:34") == 22620  # 754s * 30
        assert anchor_to_frame(FPS_MAP, "L21_V001", "754s") == 22620
        assert anchor_to_frame(FPS_MAP, "L25_V008", "600s") == 17982  # 600 * 29.97

    def test_frame_id_passthrough(self):
        assert anchor_to_frame(FPS_MAP, "L21_V001", 100) == 100
        assert anchor_to_frame(FPS_MAP, "L21_V001", "frame:100") == 100

    def test_clamp_to_frame_range(self):
        # timestamp far beyond the video end clamps to frame_max
        assert anchor_to_frame(FPS_MAP, "L21_V001", "99999") == 37716
        # explicit frame_id beyond max also clamps
        assert anchor_to_frame(FPS_MAP, "L21_V001", "frame:99999") == 37716

    def test_unknown_video(self):
        with pytest.raises(FpsMapError):
            anchor_to_frame(FPS_MAP, "L99_V999", "754")


class TestForwardBlock:
    def test_block_starts_at_anchor_and_is_ascending(self):
        block = forward_block(FPS_MAP, "L21_V001", "754s", 10)
        assert block == [22620, 22621, 22622, 22623, 22624, 22625, 22626, 22627, 22628, 22629]
        assert len(block) == 10

    def test_bare_number_anchor_uses_frame_directly(self):
        block = forward_block(FPS_MAP, "L21_V001", "754", 10)
        assert block == list(range(754, 764))

    def test_before_extends_backwards(self):
        block = forward_block(FPS_MAP, "L21_V001", 22620, 5, before=2)
        assert block == [22618, 22619, 22620, 22621, 22622, 22623, 22624]

    def test_clamped_at_frame_max(self):
        block = forward_block(FPS_MAP, "L21_V001", "frame:37716", 10)
        assert block == [37716]

    def test_k_must_be_positive(self):
        with pytest.raises(ValueError):
            forward_block(FPS_MAP, "L21_V001", "754", 0)

    def test_unknown_video(self):
        with pytest.raises(FpsMapError):
            forward_block(FPS_MAP, "L99_V999", "754", 10)
