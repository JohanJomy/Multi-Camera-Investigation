# Multi-Camera Investigation

Local, human-in-the-loop multi-camera video search and investigative assistance system built with FastAPI, PostgreSQL (`pgvector`), RT-DETR, ByteTrack, Ollama (VLM), and plain HTML/CSS/JS + Leaflet (OpenStreetMap).

> **Decision-support only.** The system never asserts identity or guilt; investigators must visually verify every candidate sighting.

---

## Currently Implemented
- **Authentication & Audit Log:** Session-cookie login (`APP_USER` / `APP_PASSWORD`) with PostgreSQL audit logging.
- **Cases & Cameras:** Create cases, place cameras on an OpenStreetMap (Leaflet) map, and link local video files (start time in IST; duration, FPS, resolution, and end time computed via `ffprobe`).
- **Video Ingestion Pipeline:**
  1. `detect_track`: **RT-DETR** (`rtdetr-l.pt`, FP16 on CUDA when available) + **ByteTrack** tracking into `tracklet`s.
  2. `select_crops`: Quality gate + Laplacian sharpness/size/confidence scoring, saving top crops per tracklet under `data/crops/`.
  3. `vlm_tag`: Local/tunneled **Ollama VLM** (`qwen2.5vl:3b`) structured attribute extraction + cross-crop voting (including best-effort `plate_number` for vehicles).
- **Settings:** Per-case tunable sliders and class selectors (`RT-DETR`, `ByteTrack`, `Crop Selection`, `VLM`).
- **Intermediate Results Viewer:** Step frame-by-frame through processed footage across stages (`RT-DETR`, `ByteTrack`, `Crop Selection`, `VLM`) with bounding boxes, `★ Best` crop markers, crop thumbnails, and extracted attributes.

*(Planned next: CLIP embeddings + `pgvector` search, OSRM routing, query parsing, ranked results, and verification.)*

---

## Prerequisites (New Linux Machine)
- **Git**
- **Docker & Docker Compose** (`docker.io` / `docker-compose-v2`) — runs PostgreSQL 16 + `pgvector`
- **Python 3.11+** with `python3-venv`
- **FFmpeg** (`ffmpeg`, provides `ffprobe`)
- **Ollama** — either installed locally or running on a GPU server reachable over SSH
- *(Optional)* **NVIDIA GPU + driver** for faster RT-DETR inference

Install system tools on Ubuntu/Debian:
```bash
sudo apt update
sudo apt install -y git docker.io docker-compose-v2 python3-venv ffmpeg
```

---

## Setup & Run on a New Machine

### 1. Clone the repository
```bash
git clone https://github.com/JohanJomy/Multi-Camera-Investigation.git
cd Multi-Camera-Investigation
```

### 2. Start PostgreSQL + `pgvector`
`docker-compose.yml` starts `pgvector/pgvector:pg16` and automatically applies `db/schema.sql` on first boot:
```bash
docker compose up -d
```

### 3. Configure `.env`
```bash
cp .env.example .env
```
Edit `.env` as needed:
- `DATABASE_URL=postgresql://user:pass@localhost:5432/camsearch` (matches `docker-compose.yml`)
- `APP_USER=admin` / `APP_PASSWORD=admin`
- `OLLAMA_URL=http://localhost:11434` *(or `http://localhost:11435` if using an SSH tunnel)*
- `OLLAMA_KEEP_ALIVE=5m` *(keeps the VLM loaded in GPU VRAM between crops)*
- `VLM_MODEL=qwen2.5vl:3b`

### 4. Set up Python virtual environment & dependencies
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r backend/requirements.txt
```
*(If PyTorch doesn't detect your NVIDIA GPU due to a CUDA version mismatch, reinstall `torch` and `torchvision` for your driver's CUDA version from pytorch.org, e.g. `cu121` or `cu126`.)*

### 5. Set up Ollama (Local or Remote GPU Server)
- **Local Ollama:**
  ```bash
  curl -fsSL https://ollama.com/install.sh | sh
  ollama pull qwen2.5vl:3b
  ```
- **Remote GPU Server via SSH Tunnel:**
  On the server, install Ollama and run `ollama pull qwen2.5vl:3b`. Then on your machine, keep a tunnel open in a separate terminal:
  ```bash
  ssh -N -L 11435:localhost:11434 <user>@<server-ip>
  ```
  and set `OLLAMA_URL=http://localhost:11435` in `.env`.

### 6. Start the FastAPI server
```bash
cd backend
uvicorn main:app --reload
```
*(The first time you process a video, Ultralytics will download `rtdetr-l.pt` automatically.)*

### 7. Open the App
Visit **http://localhost:8000** in your browser and sign in with `admin` / `admin`.

---

## Notes & Known Limitations
- **Licence note:** Object detection and ByteTrack use Ultralytics (`rtdetr-l.pt` / `BYTETracker`), which is licensed under **AGPL-3.0**.
- **Base map tiles:** The browser fetches OpenStreetMap tiles directly (`frontend/vendor/` serves Leaflet locally). All other processing runs locally / on your self-hosted Ollama server.
- **VLM accuracy:** Small 3B VLMs can misread colours under poor lighting or miss distant/blurry number plates; all extracted attributes should be verified visually.
- **Tracker splits:** ByteTrack may split a single person/vehicle into separate tracklets after long occlusions.

