import yaml
from pathlib import Path

def load_paths():
    """Load đường dẫn từ file YAML"""
    config_path = Path(__file__).parent.parent / "configs/paths_config.yaml"
    with open(config_path) as f:
        return yaml.safe_load(f)


PATHS = load_paths()