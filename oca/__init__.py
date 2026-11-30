"""Single-GPU colocated Agentic RL for unmodified CLI coding harnesses (OpenCode, Pi, mini-swe-agent)."""
import json
from importlib.resources import files

from .paths import ROOT

_config_path = ROOT / "protocol" / "oca-v5.json"
if not _config_path.is_file():
    _config_path = files("oca._protocol").joinpath("oca-v5.json")
CONFIG = json.loads(_config_path.read_text(encoding="utf-8"))
