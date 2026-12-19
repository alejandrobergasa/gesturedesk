"""System tray icon: run gesturedesk in the background without a window.

The icon is green when armed and red when disarmed. Its menu arms/disarms,
shows or hides the preview window and quits. pystray runs on its own thread,
so menu clicks are queued as commands that the main loop drains each frame.
"""
from __future__ import annotations

import queue

GREEN = (70, 190, 90)
RED = (220, 70, 70)


def _icon_image(armed: bool):
    from PIL import Image, ImageDraw

    size = 64
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.ellipse((4, 4, size - 4, size - 4), fill=GREEN if armed else RED,
              outline=(255, 255, 255, 255), width=4)
    # A simple open-hand glyph: palm + four fingers + thumb.
    w = (255, 255, 255, 255)
    d.rounded_rectangle((22, 30, 42, 48), radius=5, fill=w)
    for i, top in enumerate((16, 13, 14, 18)):
        x = 22 + i * 5
        d.rounded_rectangle((x, top, x + 4, 34), radius=2, fill=w)
    d.rounded_rectangle((14, 30, 24, 35), radius=2, fill=w)
    return img


class Tray:
    """Tray icon. Menu actions arrive in `commands`: "arm", "window", "mirror", "quit"
    or ("camera", source)."""

    def __init__(self, is_armed, is_window_visible, cameras=None, current_camera=None,
                 is_swapped=None):
        import pystray  # optional dependency: imported only when the tray is used

        self._pystray = pystray
        self.commands: queue.SimpleQueue = queue.SimpleQueue()
        self._is_armed = is_armed
        self._is_window_visible = is_window_visible
        self._cameras = cameras or (lambda: [])          # -> [(source, label), ...]
        self._current_camera = current_camera or (lambda: None)
        self._is_swapped = is_swapped or (lambda: False)
        self._shown: tuple | None = None
        self._armed_shown: bool | None = None
        menu = pystray.Menu(
            pystray.MenuItem("Armed", lambda: self.commands.put("arm"),
                             checked=lambda _item: is_armed()),
            pystray.MenuItem("Show window", lambda: self.commands.put("window"),
                             checked=lambda _item: is_window_visible(), default=True),
            pystray.MenuItem("Camera", pystray.Menu(self._camera_items)),
            pystray.MenuItem("Swap left/right", lambda: self.commands.put("mirror"),
                             checked=lambda _item: self._is_swapped()),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem("Quit", lambda: self.commands.put("quit")),
        )
        self._icon = pystray.Icon("gesturedesk", _icon_image(is_armed()), "gesturedesk", menu)
        self._icon.run_detached()
        self.refresh()

    def _camera_items(self):
        pystray = self._pystray

        def choose(source):
            return lambda: self.commands.put(("camera", source))

        def is_current(source):
            return lambda _item: self._current_camera() == source

        return tuple(pystray.MenuItem(label, choose(source), checked=is_current(source),
                                      radio=True)
                     for source, label in self._cameras())

    def refresh(self) -> None:
        """Update the icon, tooltip and menu when the state they show changes.

        On Windows pystray builds the menu once, so check marks would go stale
        unless the menu is rebuilt."""
        armed = self._is_armed()
        if armed != self._armed_shown:
            self._armed_shown = armed
            self._icon.icon = _icon_image(armed)
            self._icon.title = f"gesturedesk - {'ARMED' if armed else 'disarmed'}"
        state = (armed, self._is_window_visible(), self._current_camera(), self._is_swapped(),
                 tuple(self._cameras()))
        if state != self._shown:
            self._shown = state
            self._icon.update_menu()

    def stop(self) -> None:
        self._icon.stop()
