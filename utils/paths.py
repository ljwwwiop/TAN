from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATASET_NAME = "CUHK-PEDES"
DATASET_DIR = PROJECT_DIR.parent / DATASET_NAME / DATASET_NAME
FINETUNE_FILE = PROJECT_DIR.parent / "pretrain_model.pth"
LOG_DIR = PROJECT_DIR / "logs"
