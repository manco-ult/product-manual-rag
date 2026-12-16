"""Resolve configuration from the repository, independent of the launch directory."""
import os
from pathlib import Path

from dotenv import load_dotenv

PACKAGE_DIR = Path(__file__).resolve().parents[1]
PROJECT_DIR = PACKAGE_DIR.parent
ENV_FILE = PACKAGE_DIR / ".env"


def load_environment() -> None:
    # Load before third-party model libraries inspect cache locations.
    load_dotenv(ENV_FILE, override=False)
    for key in ("BGE_M3_PATH", "BGE_RERANKER_LARGE", "HF_HOME", "MODELSCOPE_CACHE",
                "MINERU_FONT_DIR", "MINERU_EXECUTABLE"):
        value = os.getenv(key)
        if value:
            os.environ[key] = str((PROJECT_DIR / Path(value).expanduser()).absolute())


def get_local_base_dir() -> str:
    return str(PACKAGE_DIR / "temp_data")


def get_front_page_dir() -> str:
    return str(PACKAGE_DIR / "front")
