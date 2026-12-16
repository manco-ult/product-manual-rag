"""Keep the model endpoint, key and model names together, separate from storage and MCP."""
import os
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path

from dotenv import dotenv_values

from knowledge.core.paths import PROJECT_DIR


@dataclass(frozen=True)
class ModelSettings:
    base_url: str
    api_key: str = field(repr=False)
    text: str
    vision: str
    item: str


@cache
def model_settings() -> ModelSettings:
    source = os.getenv("MODEL_ENV_FILE")
    if source:
        path = PROJECT_DIR / Path(source).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"找不到模型配置文件 {path}")
        values = dotenv_values(path)
    else:
        values = os.environ

    key = values.get("DEEPSEEK_API_KEY") or values.get("OPENAI_API_KEY")
    url = (values.get("OPENAI_API_BASE") or "").rstrip("/")
    name = values.get("LLM_DEFAULT_MODEL") or values.get("MODEL")
    if not (url and key and name):
        raise ValueError("缺少模型地址、密钥或模型名，请检查 knowledge/.env 或 MODEL_ENV_FILE")
    return ModelSettings(url, key, name, values.get("VL_MODEL") or name,
                         values.get("ITEM_MODEL") or name)
