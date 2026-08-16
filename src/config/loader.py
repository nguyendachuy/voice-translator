"""
config/loader.py — Đọc và quản lý cấu hình từ config.yaml và .env

Module này chịu trách nhiệm:
- Load file config.yaml (hoặc config.example.yaml nếu chưa có config thật)
- Load API key từ file .env
- Cung cấp object cấu hình duy nhất cho toàn bộ ứng dụng
"""

import os
import logging
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

logger = logging.getLogger(__name__)

# Thư mục gốc của project (2 cấp trên file này: src/config/ → project root)
PROJECT_ROOT = Path(__file__).parent.parent.parent


class AppConfig:
    """Object chứa toàn bộ cấu hình đã được parse."""

    def __init__(self, data: dict):
        self._data = data

    def get(self, *keys: str, default: Any = None) -> Any:
        """
        Truy cập cấu hình theo đường dẫn key lồng nhau.

        Ví dụ: config.get("stt", "faster_whisper", "model_size")
        """
        value = self._data
        for key in keys:
            if not isinstance(value, dict):
                return default
            value = value.get(key, default)
        return value

    def __getitem__(self, key: str) -> Any:
        return self._data[key]

    def __contains__(self, key: str) -> bool:
        return key in self._data


def load_config(config_path: Path | None = None) -> AppConfig:
    """
    Load cấu hình từ file YAML và API key từ .env.

    Thứ tự tìm kiếm file config:
    1. config_path được truyền vào (nếu có)
    2. PROJECT_ROOT/config.yaml
    3. PROJECT_ROOT/config.example.yaml (fallback)

    Returns:
        AppConfig: Object cấu hình đã được load
    """
    # --- Load .env ---
    env_file = PROJECT_ROOT / ".env"
    if env_file.exists():
        load_dotenv(env_file)
        logger.debug(f"Đã load .env từ: {env_file}")
    else:
        logger.debug("Không tìm thấy .env, bỏ qua (OK nếu dùng provider free)")

    # --- Tìm file config ---
    if config_path is None:
        config_yaml = PROJECT_ROOT / "config.yaml"
        config_example = PROJECT_ROOT / "config.example.yaml"

        if config_yaml.exists():
            config_path = config_yaml
        elif config_example.exists():
            config_path = config_example
            logger.warning(
                "Không tìm thấy config.yaml — đang dùng config.example.yaml. "
                "Hãy sao chép config.example.yaml thành config.yaml và điều chỉnh."
            )
        else:
            raise FileNotFoundError(
                "Không tìm thấy config.yaml hoặc config.example.yaml. "
                f"Hãy tạo file config.yaml tại: {PROJECT_ROOT}"
            )

    # --- Đọc YAML ---
    with open(config_path, encoding="utf-8") as f:
        data = yaml.safe_load(f)

    logger.info(f"Đã load config từ: {config_path}")
    return AppConfig(data)


def get_api_key(name: str) -> str | None:
    """
    Lấy API key từ biến môi trường (đã được load từ .env).

    Args:
        name: Tên biến môi trường, ví dụ "OPENAI_API_KEY"

    Returns:
        Giá trị API key hoặc None nếu chưa được set
    """
    value = os.environ.get(name)
    if not value:
        logger.warning(f"API key '{name}' chưa được set trong .env")
    return value or None
