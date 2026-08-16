import os
import sys

if sys.platform == "win32":
    import nvidia.cublas
    import nvidia.cudnn
    import nvidia.cuda_runtime
    import nvidia.nvjitlink

    dll_dirs = [
        os.path.join(list(nvidia.cublas.__path__)[0], "bin"),
        os.path.join(list(nvidia.cudnn.__path__)[0], "bin"),
        os.path.join(list(nvidia.cuda_runtime.__path__)[0], "bin"),
        os.path.join(list(nvidia.nvjitlink.__path__)[0], "bin"),
    ]
    for dll_dir in dll_dirs:
        if os.path.isdir(dll_dir):
            # os.add_dll_directory chỉ giúp Python/ctypes tìm DLL.
            # CTranslate2 (.pyd biên dịch sẵn) dùng cơ chế LoadLibrary
            # kiểu cũ của Windows, chỉ quét theo biến môi trường PATH —
            # nên BẮT BUỘC phải thêm vào PATH, không chỉ add_dll_directory.
            os.add_dll_directory(dll_dir)
            os.environ["PATH"] = dll_dir + os.pathsep + os.environ.get("PATH", "")
        else:
            print(f"[WARN] Không tìm thấy thư mục DLL: {dll_dir}")

"""
main.py — Entry point của Voice Translator

Cách dùng:
  python main.py                    # Chạy Pipeline A với config mặc định
  python main.py --list-devices     # Liệt kê tất cả thiết bị audio
  python main.py --config my.yaml   # Dùng file config tùy chỉnh
"""

import argparse
import asyncio
import logging
import queue
from pathlib import Path

# Thiết lập sys.path để có thể import từ src/
sys.path.insert(0, str(Path(__file__).parent))

# Force UTF-8 output trên Windows để hiển thị ký tự tiếng Việt đúng.
# Dùng reconfigure() thay vì thay thế object TextIOWrapper mới — thay thế
# object mới gây lỗi "OSError: [WinError 1] Incorrect function" khi ghi
# log từ thread nền (ví dụ trong run_in_executor khi load model), vì
# object mới không xử lý tốt việc flush() đồng thời từ nhiều thread trên
# Windows Console. reconfigure() chỉ đổi encoding của stream gốc, giữ
# nguyên tính thread-safe.
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from src.audio.capture import list_audio_devices
from src.config.loader import load_config
from src.pipeline.pipeline_a import PipelineA
from src.pipeline.pipeline_b import PipelineB
from src.ui.subtitle_overlay import SubtitleOverlay, SubtitleUpdate


def setup_logging(level_str: str = "INFO") -> None:
    """Thiết lập logging với màu sắc và format rõ ràng."""
    level = getattr(logging, level_str.upper(), logging.INFO)

    try:
        import colorlog
        handler = colorlog.StreamHandler()
        handler.setFormatter(colorlog.ColoredFormatter(
            "%(log_color)s%(asctime)s [%(levelname)s]%(reset)s %(name)s: %(message)s",
            datefmt="%H:%M:%S",
            log_colors={
                "DEBUG": "cyan",
                "INFO": "green",
                "WARNING": "yellow",
                "ERROR": "red",
                "CRITICAL": "bold_red",
            },
        ))
    except ImportError:
        # Fallback nếu colorlog chưa cài
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(
            "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
            datefmt="%H:%M:%S",
        ))

    logging.basicConfig(level=level, handlers=[handler])
    # Giảm noise từ thư viện bên ngoài
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("urllib3").setLevel(logging.WARNING)


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Real-time Voice Translator (VI ↔ EN)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ví dụ:
  python main.py                    Chạy các pipeline được bật trong config
  python main.py --list-devices     Xem danh sách thiết bị audio
  python main.py --config my.yaml   Dùng config tùy chỉnh
        """,
    )
    parser.add_argument(
        "--list-devices", "-l",
        action="store_true",
        help="Liệt kê tất cả thiết bị audio và thoát",
    )
    parser.add_argument(
        "--config", "-c",
        type=Path,
        default=None,
        help="Đường dẫn tới file config YAML (mặc định: config.yaml)",
    )
    return parser.parse_args()


async def main() -> None:
    """Hàm main bất đồng bộ."""
    args = parse_args()

    # Hiện danh sách thiết bị và thoát
    if args.list_devices:
        print(list_audio_devices())
        return

    # Load config
    config = load_config(args.config)

    # Thiết lập logging theo config
    log_level = (config.get("logging") or {}).get("level", "INFO")
    setup_logging(log_level)

    logger = logging.getLogger(__name__)
    logger.info("Voice Translator khởi động...")

    pipeline_cfg = config.get("pipeline") or {}
    subtitles_cfg = config.get("subtitles") or {}
    subtitle_overlay: SubtitleOverlay | None = None
    subtitle_queue: queue.Queue[SubtitleUpdate] | None = None
    if subtitles_cfg.get("enabled", False):
        subtitle_queue = queue.Queue(maxsize=100)
        subtitle_overlay = SubtitleOverlay(subtitle_queue)
        subtitle_overlay.start()
        logger.info("Subtitle overlay đã khởi động.")

    enabled_pipelines = []
    if pipeline_cfg.get("enable_pipeline_a", True):
        enabled_pipelines.append(PipelineA(config, subtitle_queue).run())
    if pipeline_cfg.get("enable_pipeline_b", False):
        enabled_pipelines.append(PipelineB(config, subtitle_queue).run())
    if not enabled_pipelines:
        if subtitle_overlay is not None:
            subtitle_overlay.stop()
        raise ValueError(
            "Cả Pipeline A và Pipeline B đều tắt. Bật ít nhất một pipeline trong config."
        )

    logger.info(
        "Khởi động %d pipeline độc lập bằng asyncio.gather.", len(enabled_pipelines)
    )
    if len(enabled_pipelines) == 2:
        logger.warning(
            "Pipeline A và B cùng dùng GPU/model riêng. Theo dõi latency End-to-end "
            "mang nhãn [Pipeline A]/[Pipeline B] để phát hiện tranh chấp tài nguyên."
        )
    try:
        await asyncio.gather(*enabled_pipelines)
    except KeyboardInterrupt:
        logger.info("\nNhận Ctrl+C — đang dừng...")
    finally:
        if subtitle_overlay is not None:
            subtitle_overlay.stop()


if __name__ == "__main__":
    # Setup logging cơ bản trước khi load config (để hiện lỗi load config)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass