from pathlib import Path
import os

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DATASET_DIR = DATA_DIR / "raw" / "dataset"
MODEL_DIR = BASE_DIR / "models"
DATABASE_PATH = BASE_DIR / "physcape.sqlite3"

CLASSES = ["Empty", "Low", "Medium", "High"]
ZONES = ["Entrance", "Lobby", "Corridor", "Conference Room"]
THINGSPEAK_CHANNEL_ID = os.getenv("THINGSPEAK_CHANNEL_ID")
THINGSPEAK_READ_API_KEY = os.getenv("THINGSPEAK_READ_API_KEY")
