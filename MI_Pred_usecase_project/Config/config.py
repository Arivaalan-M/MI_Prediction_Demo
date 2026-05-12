# Config/config.py
import yaml
from pathlib import Path

_cfg_path = Path(__file__).parent / "config.yaml"
with open(_cfg_path, "r") as f:
    cfg = yaml.safe_load(f)

MODEL_DIR = Path(cfg.get("model_dir", "models"))
REPORT_DIR = Path(cfg.get("report_dir", "results"))
ALLOWED_EXTENSIONS = cfg.get("allowed_extensions", [".csv"])
GRID = cfg.get("grid", {})
TRAINING_CFG = cfg.get("training", {})

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

#SNOW 
SN_INSTANCE = "https://dev371802.service-now.com/"
TABLE_NAME = "u_new_syn_mi_data" #u_new_syn_mi_data
USER = "admin"
PWD = "Tuph@KKM7f^6"
API_BASE = "http://127.0.0.1:8000"