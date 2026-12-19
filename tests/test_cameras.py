"""Camera picker plumbing: LiveCamera switching, remembered camera, picker layout."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cameras  # noqa: E402
import hud  # noqa: E402


class FakeCap:
    """Minimal cv2.VideoCapture stand-in: a solid frame whose value is the source."""

    def __init__(self, source, opened=True, frames=True):
        self.source, self.opened, self.frames, self.released = source, opened, frames, False
        self.value = 0

    def isOpened(self):  # noqa: N802
        return self.opened

    def read(self):
        if not self.frames or self.released:
            return False, None
        self.value = (self.value + 1) % 250
        time.sleep(0.005)
        return True, np.full((48, 64, 3), self.value, np.uint8)

    def release(self):
        self.released = True


def make_live(tmp_path, broken=(), silent=()):
    opened: list[FakeCap] = []

    def opener(source, *_args):
        cap = FakeCap(source, opened=source not in broken, frames=source not in silent)
        opened.append(cap)
        return cap

    live = cameras.LiveCamera(64, 48, opener=opener, state_path=tmp_path / "state.json",
                              thumb_grabber=lambda s: np.zeros((48, 64, 3), np.uint8))
    return live, opened


def wait_poll(live, timeout=3.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        result = live.poll()
        if result:
            return result
        time.sleep(0.01)
    raise AssertionError("switch did not finish")


def test_open_and_read(tmp_path):
    live, _ = make_live(tmp_path)
    try:
        assert live.open(0) is None
        assert live.source == 0
        ok, frame = live.read(timeout=1.0)
        assert ok and frame.shape == (48, 64, 3)
    finally:
        live.release()


def test_open_reports_errors(tmp_path):
    live, _ = make_live(tmp_path, broken={3}, silent={4})
    try:
        assert "could not open" in live.open(3)
        assert "gives no image" in live.open(4)
        assert live.source is None and live.label == "no camera"
    finally:
        live.release()


def test_switch_success_releases_old_and_remembers(tmp_path):
    live, opened = make_live(tmp_path)
    try:
        live.open(0)
        assert live.switch(1)
        assert live.switching == 1
        msg, kind = wait_poll(live)
        assert kind == "info" and live.source == 1 and live.switching is None
        assert opened[0].released and not opened[1].released
        assert cameras.remembered_source(tmp_path / "state.json") == 1
    finally:
        live.release()


def test_failed_switch_keeps_current_camera(tmp_path):
    live, opened = make_live(tmp_path, broken={2})
    try:
        live.open(0)
        live.switch(2)
        msg, kind = wait_poll(live)
        assert kind == "error" and "could not open" in msg
        assert live.source == 0 and not opened[0].released
        assert live.read(timeout=1.0)[0]
        assert cameras.remembered_source(tmp_path / "state.json") is None
    finally:
        live.release()


def test_switch_to_same_source_is_a_no_op(tmp_path):
    live, _ = make_live(tmp_path)
    try:
        live.open(0)
        assert not live.switch(0)
    finally:
        live.release()


def test_thumbnails_load_in_background(tmp_path):
    live, _ = make_live(tmp_path)
    try:
        live.open(0)
        live.load_thumbnails([1, 2, cameras.PHONE])
        end = time.monotonic() + 3
        while live.thumbs_loading and time.monotonic() < end:
            time.sleep(0.01)
        assert set(live.thumbs) == {1, 2}   # the phone never gets probed
    finally:
        live.release()


def test_release_closes_the_capture(tmp_path):
    live, opened = make_live(tmp_path)
    live.open(0)
    live.release()
    assert opened[0].released


def test_frozen_image_detection(tmp_path):
    live, _ = make_live(tmp_path)
    try:
        frame = np.zeros((48, 64, 3), np.uint8)
        live.source = 0
        for t in (0.0, 1.0, 2.0, 3.0):
            live.note_frame(frame, 100 + t)
        assert not live.is_frozen(103.0)    # identical since t=1: only 2 s
        live.note_frame(frame, 104.5)
        assert live.is_frozen(104.5)
        live.note_frame(frame + 1, 105.0)   # the image changed
        assert not live.is_frozen(105.0)
    finally:
        live.release()


def test_remembered_source_round_trip(tmp_path):
    path = tmp_path / "state.json"
    assert cameras.remembered_source(path) is None
    cameras.remember_source("phone", path)
    assert cameras.remembered_source(path) == "phone"
    cameras.remember_source(2, path)
    assert cameras.remembered_source(path) == 2
    path.write_text("not json", encoding="utf-8")
    assert cameras.remembered_source(path) is None


def test_list_sources_uses_names_and_adds_phone():
    sources = cameras.list_sources(names={0: "Webcam", 2: "OBS"}, extra="http://x/video")
    assert [s.source for s in sources] == [0, 2, "http://x/video", "phone"]
    assert sources[0].name == "Webcam [0]"


def test_list_sources_without_names_or_probing():
    sources = cameras.list_sources(names={}, probe=False)
    assert [s.source for s in sources] == [0, 1, 2, 3, "phone"]


def test_picker_layout_fits_and_does_not_overlap():
    for n in range(1, 10):
        rects = hud.picker_layout(1040, 540, n)
        assert len(rects) == n
        for x0, y0, x1, y1 in rects:
            assert 0 <= x0 < x1 <= 1040 and 0 <= y0 < y1 <= 540
        for i, a in enumerate(rects):
            for b in rects[i + 1:]:
                assert a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1]


def test_draw_picker_renders_every_state():
    canvas = np.zeros((540, 1040, 3), np.uint8)
    entries = [hud.PickerEntry(0, "Webcam [0]", np.zeros((480, 640, 3), np.uint8), current=True),
               hud.PickerEntry(1, "Other [1]", None, loading=True, switching=True),
               hud.PickerEntry("phone", "Phone (browser)")]
    rects = hud.draw_picker(canvas, entries, selected=1, message="Camera not changed")
    assert len(rects) == 3 and canvas.any()


def test_swap_left_right_is_remembered_per_camera(tmp_path):
    live, _ = make_live(tmp_path)
    try:
        live.open(0)
        assert live.mirror and live.needs_flip           # default: flip (selfie view)
        assert live.toggle_mirror() is False             # M: this camera already mirrors
        assert not live.needs_flip
        live.switch(1)
        wait_poll(live)
        assert live.mirror                               # camera 1 keeps the default
        live.switch(0)
        wait_poll(live)
        assert live.mirror is False                      # camera 0 remembered its swap
        assert cameras.remembered_mirror(0, tmp_path / "state.json") is False
        assert cameras.remembered_mirror(1, tmp_path / "state.json") is None
    finally:
        live.release()


def test_config_mirror_default(tmp_path):
    live = cameras.LiveCamera(64, 48, opener=lambda s, *a: FakeCap(s), mirror=False,
                              state_path=tmp_path / "state.json")
    try:
        live.open(0)
        assert live.mirror is False
    finally:
        live.release()


def test_phone_placeholder_is_always_flipped(tmp_path):
    class Phone(FakeCap):
        connected = False

    live = cameras.LiveCamera(64, 48, opener=lambda s, *a: Phone(s),
                              state_path=tmp_path / "state.json")
    try:
        live.open(cameras.PHONE)
        live.toggle_mirror()
        assert live.needs_flip          # QR placeholder still readable
        live.cap.connected = True
        assert not live.needs_flip      # real phone frames follow the swap
    finally:
        live.release()
