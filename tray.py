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
    """Tray icon whose menu actions arrive in `commands` ("arm", "window", "quit")."""

    def __init__(self, is_armed, is_window_visible):
        import pystray  # optional dependency: imported only when the tray is used

        self.commands: queue.SimpleQueue[str] = queue.SimpleQueue()
        self._is_armed = is_armed
        self._armed_shown: bool | None = None
        menu = pystray.Menu(
            pystray.MenuItem("Armed", lambda: self.commands.put("arm"),
                             checked=lambda _item: is_armed()),
            pystray.MenuItem("Show window", lambda: self.commands.put("window"),
                             checked=lambda _item: is_window_visible(), default=True),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem("Quit", lambda: self.commands.put("quit")),
        )
        self._icon = pystray.Icon("gesturedesk", _icon_image(is_armed()), "gesturedesk", menu)
        self._icon.run_detached()
        self.refresh()

    def refresh(self) -> None:
        """Update the icon colour and tooltip if the armed state changed."""
        armed = self._is_armed()
        if armed != self._armed_shown:
            self._armed_shown = armed
            self._icon.icon = _icon_image(armed)
            self._icon.title = f"gesturedesk - {'ARMED' if armed else 'disarmed'}"

    def stop(self) -> None:
        self._icon.stop()
