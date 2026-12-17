from __future__ import annotations

from PySide6 import QtCore


class PlaybackController(QtCore.QObject):
    """Timer-based controller that emits a ``tick`` signal at a fixed interval for CP animation."""

    tick = QtCore.Signal()

    def __init__(self, interval_ms: int = 130, parent=None):
        super().__init__(parent)
        self._timer = QtCore.QTimer(self)
        self._timer.setInterval(interval_ms)
        self._timer.timeout.connect(self.tick.emit)

    def start(self) -> None:
        """Start the playback timer."""
        self._timer.start()

    def stop(self) -> None:
        """Stop the playback timer."""
        self._timer.stop()

    def toggle(self) -> bool:
        """Toggle playback state and return ``True`` if now running."""
        if self._timer.isActive():
            self.stop()
            return False
        self.start()
        return True

    def is_running(self) -> bool:
        """Return ``True`` when the playback timer is active."""
        return self._timer.isActive()
