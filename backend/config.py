import os
from pathlib import Path
from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env", override=True)

DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://user:pass@localhost:5432/camsearch")
DATA_DIR = Path(os.getenv("DATA_DIR", str(ROOT_DIR / "data")))
VIDEO_DIR = Path(os.getenv("VIDEO_DIR", str(DATA_DIR / "videos")))
FRONTEND_DIR = ROOT_DIR / "frontend"

APP_USER = os.getenv("APP_USER", "admin")
APP_PASSWORD = os.getenv("APP_PASSWORD", "admin")
SESSION_SECRET = os.getenv("SESSION_SECRET", "change-me")
APP_TZ = os.getenv("APP_TZ", "Asia/Kolkata")
EMBED_DIM = int(os.getenv("EMBED_DIM", "512"))
DETECTOR_WEIGHTS = os.getenv("DETECTOR_WEIGHTS", "rtdetr-l.pt")

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434").rstrip("/")
OLLAMA_KEEP_ALIVE = os.getenv("OLLAMA_KEEP_ALIVE", "0")
VLM_MODEL = os.getenv("VLM_MODEL", "qwen2.5vl:3b")
LLM_MODEL = os.getenv("LLM_MODEL", "").strip() or VLM_MODEL

EMBED_MODEL = os.getenv("EMBED_MODEL", "ViT-B-32")
EMBED_PRETRAINED = os.getenv("EMBED_PRETRAINED", "openai")

