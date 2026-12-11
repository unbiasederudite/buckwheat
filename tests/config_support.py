"""A valid config, and a config file to load it from."""

import json
from pathlib import Path
from typing import Any

VALID: dict[str, Any] = {
    "session_store": {"type": "in_memory"},
    "models": {
        "small": {"litellm_model_id": "test/small"},
        "large": {"litellm_model_id": "test/large", "litellm_params": {"temperature": 0.2}},
    },
    "agents": {
        "helper": {
            "type": "fakes:EchoAgent",
            "instructions": "Be brief.",
            "model": "small",
        }
    },
}


def write_config(directory: Path, config_data: dict[str, Any]) -> Path:
    path = directory / "config.json"
    path.write_text(json.dumps(config_data))
    return path
