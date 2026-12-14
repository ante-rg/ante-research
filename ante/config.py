import os
from pathlib import Path

from dotenv import load_dotenv
from loguru import logger
from tqdm import tqdm

load_dotenv()

PROJ_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJ_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
INTERIM_DATA_DIR = DATA_DIR / "interim"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
EXTERNAL_DATA_DIR = DATA_DIR / "external"

MODELS_DIR = PROJ_ROOT / "models"

REPORTS_DIR = PROJ_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# Sibling checkout of ante-rg/data-preparation that holds the verified release (read-only).
_data_preparation_dir = os.getenv("ANTE_DATA_PREPARATION_DIR", "../data-preparation")
DATA_PREPARATION_DIR = (PROJ_ROOT / _data_preparation_dir).resolve()
ML_COMMON_DIR = DATA_PREPARATION_DIR / "data" / "ml-common"
POPULATION_DIR = DATA_PREPARATION_DIR / "data" / "processed" / "population"

# Account-level project mapping (`player_id`, `net_id`).
PROJECT_MAP_FILE = EXTERNAL_DATA_DIR / "player_project_map.csv"

# Route loguru through tqdm.write so log lines don't break progress bars.
# https://github.com/Delgan/loguru/issues/135
logger.remove(0)
logger.add(lambda msg: tqdm.write(msg, end=""), colorize=True)
