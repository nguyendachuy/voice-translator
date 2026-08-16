"""Overlay phụ đề chạy độc lập với asyncio audio pipeline."""

from __future__ import annotations

import logging
import queue
import threading
from dataclasses import dataclass
from typing import Literal

logger = logging.getLogger(__name__)
_MAX_DISPLAY_CHARS = 360

SubtitlePhase = Literal["raw", "translated"]
SubtitlePipeline = Literal["A", "B"]

_LINE_PREFIXES = {
    ("A", "raw"): "[Bạn nói - VI]",
    ("A", "translated"): "[Bạn nói - EN]",
    ("B", "raw"): "[Đối phương - EN]",
    ("B", "translated"): "[Đối phương - VI]",
}


@dataclass(frozen=True)
class SubtitleUpdate:
    """Một dòng phụ đề mới, được gửi an toàn từ asyncio sang UI thread."""

    pipeline: SubtitlePipeline
    phase: SubtitlePhase
    text: str

    def __post_init__(self) -> None:
        if (self.pipeline, self.phase) not in _LINE_PREFIXES:
            raise ValueError("Loại dòng phụ đề không hợp lệ.")

    @property
    def key(self) -> tuple[SubtitlePipeline, SubtitlePhase]:
        return self.pipeline, self.phase

    def format_line(self, max_chars: int | None = None) -> str:
        text = " ".join(self.text.split()) or "…"
        if max_chars is not None and len(text) > max_chars:
            kept = max(1, (max_chars - 1) // 2)
            text = f"{text[:kept]}…{text[-kept:]}"
        return f"{_LINE_PREFIXES[self.key]}: {text}"


def publish_subtitle(
    subtitle_queue: queue.Queue[SubtitleUpdate] | None, update: SubtitleUpdate
) -> None:
    """Gửi update không block; ưu tiên phụ đề mới nhất khi UI chưa kịp vẽ."""
    if subtitle_queue is None:
        return
    try:
        subtitle_queue.put_nowait(update)
        return
    except queue.Full:
        pass

    try:
        subtitle_queue.get_nowait()
    except queue.Empty:
        return
    try:
        subtitle_queue.put_nowait(update)
    except queue.Full:
        logger.warning("Subtitle queue vẫn đầy sau khi bỏ update cũ.")


class SubtitleOverlay:
    """Cửa sổ phụ đề always-on-top, chạy hoàn toàn trên thread riêng."""

    _POLL_INTERVAL_MS = 100

    def __init__(self, update_queue: queue.Queue[SubtitleUpdate]) -> None:
        self._update_queue = update_queue
        self._stop_requested = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        """Khởi động tkinter mainloop trên một thread riêng."""
        if self._thread is not None and self._thread.is_alive():
            raise RuntimeError("Subtitle overlay đã chạy.")
        self._stop_requested.clear()
        self._thread = threading.Thread(
            target=self._run, name="subtitle-overlay", daemon=False
        )
        self._thread.start()

    def stop(self, timeout_sec: float = 2.0) -> None:
        """Yêu cầu UI thread tự đóng ở lần polling kế tiếp."""
        self._stop_requested.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout_sec)
            if self._thread.is_alive():
                logger.error("Subtitle overlay chưa dừng sau %.1fs.", timeout_sec)

    def _run(self) -> None:
        try:
            import tkinter as tk
        except ImportError:
            logger.exception("Không thể import tkinter cho subtitle overlay.")
            return

        root = tk.Tk()
        root.title("Voice Translator Subtitles")
        root.configure(background="#121212")
        root.overrideredirect(True)
        root.attributes("-topmost", True)
        window_width = 900
        root.geometry(f"{window_width}x150+80+700")

        labels: dict[tuple[SubtitlePipeline, SubtitlePhase], tk.Label] = {}
        for key, prefix in _LINE_PREFIXES.items():
            label = tk.Label(
                root,
                text=f"{prefix}: …",
                anchor="w",
                background="#121212",
                foreground="#f5f5f5",
                font=("Segoe UI", 13),
                padx=14,
                pady=3,
                justify="left",
                wraplength=window_width - 28,
            )
            label.pack(fill="x")
            labels[key] = label

        drag_origin = {"x": 0, "y": 0}

        def begin_drag(event) -> None:
            drag_origin["x"] = event.x
            drag_origin["y"] = event.y

        def drag(event) -> None:
            root.geometry(
                f"+{event.x_root - drag_origin['x']}+{event.y_root - drag_origin['y']}"
            )

        def poll_updates() -> None:
            if self._stop_requested.is_set():
                root.destroy()
                return
            updated = False
            while True:
                try:
                    update = self._update_queue.get_nowait()
                except queue.Empty:
                    break
                labels[update.key].configure(
                    text=update.format_line(max_chars=_MAX_DISPLAY_CHARS)
                )
                updated = True
            if updated:
                root.update_idletasks()
                x, y = root.winfo_x(), root.winfo_y()
                max_height = int(root.winfo_screenheight() * 0.65)
                height = min(max_height, root.winfo_reqheight())
                root.geometry(f"{window_width}x{height}+{x}+{y}")
            root.after(self._POLL_INTERVAL_MS, poll_updates)

        root.bind("<ButtonPress-1>", begin_drag)
        root.bind("<B1-Motion>", drag)
        root.bind("<Escape>", lambda _event: self._stop_requested.set())
        root.after(self._POLL_INTERVAL_MS, poll_updates)
        root.mainloop()
