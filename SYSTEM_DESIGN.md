# SYSTEM_DESIGN.md

**Project:** Automated Multi-Camera Search and Retrieval with Attribute-Based Filtering and Retrieval-Augmented Storage for Investigative Assistance
**Version:** 2 (no fine-tuning; fully local; plain HTML/CSS frontend)
**Audience:** a coding agent. Treat this file as the single source of truth. Where something is ambiguous, pick the simplest option consistent with this document, note the choice in `DECISIONS.md`, and continue.

---

## 0. Read this first

### 0.1 What the system does
An investigator creates a **case**, registers **cameras** (with a map location) and points the system at a **local video file** per camera with a known start time. The system samples frames, detects and tracks people and vehicles, tags each tracklet with attributes using a small local VLM, embeds it, and stores everything in PostgreSQL (pgvector). The investigator then searches with **text and/or a reference image** (optionally with an **anchor** location and time). The system filters, ranks, checks travel plausibility using precomputed OSRM travel times, and shows a ranked list. Clicking a result shows a map with the predicted numbered route, an LLM-written reasoning, and a verification panel where the investigator confirms or rejects each sighting.

### 0.2 Hard rules (never violate)
1. **Human in the loop.** The system never states identity or guilt. UI and LLM text use the words "candidate", "sighting", "possible match". Never "suspect", "found him", "identified".
2. **No single do-everything model.** Each job has its own component behind an interface: detector, tracker, VLM (attributes), LLM (query parsing and reasoning), embedder (vectors). Models are chosen in config, never hard-coded in logic.
3. **Everything runs locally.** No cloud API calls. The only network use allowed is fetching OSM map tiles in the browser (see 9.4).
4. **Fine-tuning is out of scope.** Leave the hook: every embedding and attribute row carries `model_version`, so a fine-tuned model can be dropped in later.
5. **Inferred routes are drawn dashed and labelled "inferred path".** Sightings are the evidence; routes are only a hypothesis.
6. **Constrained output.** All VLM/LLM outputs that feed the database must use JSON-schema constrained decoding and be validated in code against the vocabularies in section 6. Invalid values become `unknown` (or are dropped for the query parser); never store free text in a filterable field.

### 0.3 Out of scope for now
Fine-tuning, n8n, alerts, report export, retention jobs, dedicated licence-plate OCR pipeline (best-effort VLM `plate_number` only), live camera streams, multi-user accounts, a JS framework, fancy styling.

### 0.4 Assumptions made (change in config if wrong)
| # | Assumption | Where it is configurable |
|---|---|---|
| A1 | Embedding model is a CLIP-family image-text model (default ViT-B/32 via `open_clip`, 512-d). It is a fifth, separate component because the vector search needs one shared text/image space. | `EMBED_MODEL`, `EMBED_DIM` |
| A2 | VLM and LLM are served locally through Ollama's HTTP API. Pick the exact model tags from what Ollama offers: a small (about 4-8B) vision-capable model for the VLM, a small (about 3-4B) instruct model for the LLM. The LLM may be the same weights as the VLM running text-only. | `VLM_MODEL`, `LLM_MODEL`, `OLLAMA_URL` |
| A3 | Cameras belong to a case (camera rows have `case_id`). | schema |
| A4 | One GPU/CPU box. Heavy stages run one at a time (detect, then VLM, then embed). | `OLLAMA_KEEP_ALIVE` |
| A5 | Timezone for display and input is IST. Stored as UTC `timestamptz`. | `APP_TZ` |
| A6 | Videos are read from disk by path (browsers cannot expose file paths). The UI offers a dropdown of files in `VIDEO_DIR` plus a free-text absolute-path box. | `VIDEO_DIR` |
| A7 | Persons are assumed able to move on foot, run, or ride a bicycle by default. Enabling motor vehicles for persons is a setting. | settings |

---

## 1. Technology stack

| Layer | Choice | Notes |
|---|---|---|
| Frontend | Plain HTML + CSS + vanilla JS, one HTML file per page, no build step | Leaflet (bundled locally under `frontend/vendor/`) for maps. No styling effort beyond a readable basic stylesheet. |
| Backend | Python 3.11+, FastAPI, Uvicorn | Serves the JSON API and the static frontend from one process. |
| Database | PostgreSQL 16 + `pgvector` extension | Plain Postgres, not Supabase. Use `psycopg[binary]` (v3) and the `pgvector` Python package; raw SQL in repository modules. |
| Object detector | RT-DETR | Runs on sampled frames. |
| Tracker | ByteTrack | Runs on the sampled stream (about 5 fps). |
| Attribute extractor | Local small VLM via Ollama | Runs on crops only, never on full frames. |
| Query parser and reasoner | Local small LLM via Ollama | Text to attribute JSON; short result explanations. |
| Embedder | CLIP-family model (see A1) | Image tower for crops and query images; text tower for text queries. |
| Maps and routing | OpenStreetMap + OSRM (self-hosted, Docker) | One `osrm-routed` instance per profile: car, foot, bike. |
| Video IO | OpenCV (frames), `ffprobe` (duration, fps) | |

Implementation notes for the detector and tracker (pick whichever is simpler, keep them behind the interfaces in 5.2):
- Ultralytics provides both RT-DETR and a built-in ByteTrack (`model.track(..., tracker="bytetrack.yaml")`). It is the fastest to build with; note its AGPL licence in the README.
- Alternative: Hugging Face `transformers` RT-DETR plus `supervision.ByteTrack`.

---

## 2. Architecture

```mermaid
flowchart TB
  subgraph FE["Frontend: static HTML/CSS/JS + Leaflet"]
    P1[login] --> P2[create case] --> P3[cameras + videos]
    P3 --> P4[query]
    P3 --> P7[intermediate results]
    P4 --> P6[ranked results + route map + verification]
    P5[settings]
  end

  subgraph BE["FastAPI backend"]
    API[REST API + auth + audit]
    ING[Ingestion worker<br/>single job at a time]
    SRCH[Search service<br/>parse - filter - rank - validate - chain]
    RT[Route service<br/>precompute + anchor lookup]
  end

  subgraph ML["Local models (behind interfaces)"]
    DET[RT-DETR]
    TRK[ByteTrack]
    VLM[small VLM via Ollama]
    LLM[small LLM via Ollama]
    EMB[CLIP-family embedder]
  end

  subgraph STORE["Storage"]
    PG[(PostgreSQL + pgvector)]
    FS[(Disk: videos, crops, query images)]
    OSRM[(OSRM car / foot / bike)]
  end

  FE <--> API
  API --> ING --> DET --> TRK --> VLM
  ING --> EMB
  ING --> PG
  ING --> FS
  API --> SRCH --> LLM
  SRCH --> EMB
  SRCH --> VLM
  SRCH --> PG
  API --> RT --> OSRM
  RT --> PG
```

Two phases:
- **Index once** (per video): sample, detect, track, pick best crops, tag, embed, store.
- **Search on demand** (per query): parse, pre-filter, vector search, score, spatiotemporal validate, chain, rank, explain, verify.

---

## 3. Database schema (PostgreSQL)

Conventions: UUID primary keys (`gen_random_uuid()`), all timestamps `timestamptz` in UTC, `created_at` defaults to `now()`. The embedding dimension below (512) must equal `EMBED_DIM`; generate the DDL from config so changing the model changes the column type (and requires re-embedding).

```sql
CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pgcrypto;

-- 3.1 Cases ---------------------------------------------------------------
CREATE TABLE cases (
  id            uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  case_number   text NOT NULL UNIQUE,
  title         text NOT NULL,
  description   text,
  investigator  text NOT NULL,              -- name entered in the form
  status        text NOT NULL DEFAULT 'open' CHECK (status IN ('open','closed')),
  created_by    text NOT NULL,              -- logged-in username
  created_at    timestamptz NOT NULL DEFAULT now()
);

-- 3.2 Cameras and videos ----------------------------------------------------
CREATE TABLE camera (
  id          uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  case_id     uuid NOT NULL REFERENCES cases(id) ON DELETE CASCADE,
  name        text NOT NULL,
  lat         double precision NOT NULL,
  lon         double precision NOT NULL,
  label_no    int  NOT NULL,                -- short number shown in UI (1,2,3...) unique per case
  created_at  timestamptz NOT NULL DEFAULT now(),
  UNIQUE (case_id, name),
  UNIQUE (case_id, label_no)
);

CREATE TABLE video (
  id              uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  camera_id       uuid NOT NULL REFERENCES camera(id) ON DELETE CASCADE,
  case_id         uuid NOT NULL REFERENCES cases(id) ON DELETE CASCADE,  -- denormalised
  file_path       text NOT NULL,
  start_time      timestamptz NOT NULL,     -- entered by the user
  duration_s      double precision NOT NULL,-- from ffprobe
  end_time        timestamptz NOT NULL,     -- = start_time + duration_s (computed, never typed)
  fps             double precision NOT NULL,
  width           int NOT NULL,
  height          int NOT NULL,
  n_frames        bigint NOT NULL,
  sample_fps_used double precision,         -- set when ingestion finishes
  status          text NOT NULL DEFAULT 'registered'
                  CHECK (status IN ('registered','queued','running','done','failed')),
  created_at      timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE ingest_job (
  id          uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  video_id    uuid NOT NULL REFERENCES video(id) ON DELETE CASCADE,
  stage       text NOT NULL DEFAULT 'queued'
              CHECK (stage IN ('queued','detect_track','select_crops','vlm_tag','embed','done','failed')),
  progress    real NOT NULL DEFAULT 0,      -- 0..1 within the current stage
  message     text,
  settings_snapshot jsonb NOT NULL,         -- the ingestion settings actually used
  started_at  timestamptz,
  finished_at timestamptz
);

-- 3.3 Detections, tracklets, crops, attributes, embeddings -------------------
CREATE TABLE tracklet (
  id            uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  case_id       uuid NOT NULL REFERENCES cases(id) ON DELETE CASCADE,
  camera_id     uuid NOT NULL REFERENCES camera(id) ON DELETE CASCADE,
  video_id      uuid NOT NULL REFERENCES video(id) ON DELETE CASCADE,
  track_key     int  NOT NULL,              -- id given by ByteTrack, unique within the video
  subject_type  text NOT NULL CHECK (subject_type IN ('person','vehicle')),
  det_class     text NOT NULL,              -- person|bicycle|car|motorcycle|bus|truck
  first_frame   int NOT NULL,
  last_frame    int NOT NULL,
  first_seen    timestamptz NOT NULL,
  last_seen     timestamptz NOT NULL,
  n_detections  int NOT NULL,
  quality       real NOT NULL DEFAULT 0,    -- 0..1, quality of the best crop (see 5.4)
  caption       text,                       -- one sentence from the VLM (best crop)
  status        text NOT NULL DEFAULT 'pending'
                CHECK (status IN ('pending','tagged','failed')),
  vlm_model     text,
  created_at    timestamptz NOT NULL DEFAULT now(),
  UNIQUE (video_id, track_key)
);
CREATE INDEX tracklet_case_type_idx ON tracklet (case_id, subject_type, status);
CREATE INDEX tracklet_time_idx      ON tracklet (case_id, first_seen, last_seen);
CREATE INDEX tracklet_camera_idx    ON tracklet (camera_id);

CREATE TABLE detection (                    -- one row per detected box per sampled frame
  id          bigserial PRIMARY KEY,
  video_id    uuid NOT NULL REFERENCES video(id) ON DELETE CASCADE,
  tracklet_id uuid REFERENCES tracklet(id) ON DELETE SET NULL,  -- null if the track was discarded as too short
  frame_idx   int  NOT NULL,                -- index in the ORIGINAL video
  ts          timestamptz NOT NULL,
  x1 real NOT NULL, y1 real NOT NULL, x2 real NOT NULL, y2 real NOT NULL,   -- pixels in original frame
  det_class   text NOT NULL,
  det_conf    real NOT NULL,
  track_key   int
);
CREATE INDEX detection_video_frame_idx ON detection (video_id, frame_idx);
CREATE INDEX detection_tracklet_idx    ON detection (tracklet_id);

CREATE TABLE tracklet_crop (                -- the best crops chosen for the VLM/embedder
  id            uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  tracklet_id   uuid NOT NULL REFERENCES tracklet(id) ON DELETE CASCADE,
  detection_id  bigint NOT NULL REFERENCES detection(id) ON DELETE CASCADE,
  rank          int  NOT NULL,              -- 1 = best
  crop_path     text NOT NULL,
  sharpness     real NOT NULL,
  area_px       int  NOT NULL,
  quality       real NOT NULL,
  UNIQUE (tracklet_id, rank)
);

CREATE TABLE attribute (                    -- long format: one row per (tracklet, key, value)
  id          bigserial PRIMARY KEY,
  tracklet_id uuid NOT NULL REFERENCES tracklet(id) ON DELETE CASCADE,
  key         text NOT NULL,                -- e.g. upper_clothing_colour
  value       text NOT NULL,                -- from the vocabulary in section 6 (may be 'unknown')
  confidence  real NOT NULL,                -- vote share across the tracklet's crops, 0..1
  model_version text NOT NULL
);
CREATE INDEX attribute_lookup_idx ON attribute (key, value);
CREATE INDEX attribute_tracklet_idx ON attribute (tracklet_id);

CREATE TABLE embedding (
  id            uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  tracklet_id   uuid NOT NULL REFERENCES tracklet(id) ON DELETE CASCADE,
  model_version text NOT NULL,
  vec           vector(512) NOT NULL,       -- L2-normalised; dimension = EMBED_DIM
  UNIQUE (tracklet_id, model_version)
);
CREATE INDEX embedding_hnsw_idx ON embedding USING hnsw (vec vector_cosine_ops);

-- 3.4 Precomputed routes between cameras --------------------------------------
CREATE TABLE camera_route (
  from_camera  uuid NOT NULL REFERENCES camera(id) ON DELETE CASCADE,
  to_camera    uuid NOT NULL REFERENCES camera(id) ON DELETE CASCADE,
  profile      text NOT NULL CHECK (profile IN ('foot','bike','car')),
  distance_m   double precision NOT NULL,
  duration_s   double precision NOT NULL,   -- as returned by OSRM for that profile
  geometry     jsonb,                       -- GeoJSON LineString (lon,lat), null for fallback
  source       text NOT NULL CHECK (source IN ('osrm','fallback_haversine')),
  computed_at  timestamptz NOT NULL DEFAULT now(),
  PRIMARY KEY (from_camera, to_camera, profile)
);

CREATE TABLE camera_link_override (         -- optional: adjacent / overlapping cameras
  from_camera  uuid NOT NULL REFERENCES camera(id) ON DELETE CASCADE,
  to_camera    uuid NOT NULL REFERENCES camera(id) ON DELETE CASCADE,
  min_seconds  double precision NOT NULL,   -- replaces the computed minimum travel time
  PRIMARY KEY (from_camera, to_camera)
);

-- 3.5 Settings ---------------------------------------------------------------
CREATE TABLE settings (
  case_id    uuid REFERENCES cases(id) ON DELETE CASCADE,  -- NULL row = global defaults
  key        text NOT NULL,
  value      jsonb NOT NULL,
  updated_at timestamptz NOT NULL DEFAULT now(),
  PRIMARY KEY (case_id, key)
);
-- Resolution order: case row, else global row, else the default in code (section 8).

-- 3.6 Searches, results, review ------------------------------------------------
CREATE TABLE search (
  id               uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  case_id          uuid NOT NULL REFERENCES cases(id) ON DELETE CASCADE,
  created_by       text NOT NULL,
  query_text       text,
  query_image_path text,
  query_bbox       jsonb,                   -- [x1,y1,x2,y2] of the chosen subject in the query image
  subject_type     text CHECK (subject_type IN ('person','vehicle')),
  parsed_attributes jsonb NOT NULL DEFAULT '{}'::jsonb,   -- {key: value} from text and image
  anchor_camera_id uuid REFERENCES camera(id),
  anchor_lat       double precision,
  anchor_lon       double precision,
  anchor_time      timestamptz,
  settings_snapshot jsonb NOT NULL,         -- every setting used, for reproducibility
  n_candidates     int,
  status           text NOT NULL DEFAULT 'done' CHECK (status IN ('running','done','failed')),
  created_at       timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE search_result (
  id             uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  search_id      uuid NOT NULL REFERENCES search(id) ON DELETE CASCADE,
  tracklet_id    uuid NOT NULL REFERENCES tracklet(id) ON DELETE CASCADE,
  rank           int  NOT NULL,
  score_total    real NOT NULL,
  s_embedding    real NOT NULL,             -- normalised 0..1
  s_attribute    real,                      -- null if the query named no attributes
  s_spatiotemporal real,                    -- null if not computable
  s_quality      real NOT NULL,
  details        jsonb NOT NULL,            -- per-field attribute match, raw cosine, gap vs travel time, mode used
  best_chain     uuid[],                    -- ordered search_result ids of the best route through this result
  duplicates     int NOT NULL DEFAULT 0,    -- near-duplicate tracklets merged into this one
  reasoning      text,                      -- cached LLM explanation (null until requested)
  review_status  text NOT NULL DEFAULT 'unreviewed'
                 CHECK (review_status IN ('unreviewed','confirmed','rejected')),
  review_note    text,
  reviewed_by    text,
  reviewed_at    timestamptz,
  UNIQUE (search_id, tracklet_id)
);
CREATE INDEX search_result_rank_idx ON search_result (search_id, rank);

-- 3.7 Audit -------------------------------------------------------------------
CREATE TABLE audit_log (
  id         bigserial PRIMARY KEY,
  ts         timestamptz NOT NULL DEFAULT now(),
  username   text NOT NULL,
  action     text NOT NULL,                 -- login, case_create, camera_add, ingest_start, search, explain, review ...
  entity     text,
  entity_id  text,
  payload    jsonb
);
```

The audit log is written directly by the backend, in the same transaction as the action it records.

---

## 4. Disk layout (paths stored in the DB are relative to `DATA_DIR`)

```
data/
  videos/                  # VIDEO_DIR: source videos the user points at (not copied)
  crops/{video_id}/{tracklet_id}_{rank}.jpg
  queries/{search_or_upload_id}.jpg
```
Full frames for the intermediate-results page are **not stored**; they are re-read from the video by frame index on request (5.9).

---

## 5. Backend components

### 5.1 Module layout
```
backend/app/
  main.py            # app, static mount, routers, startup checks
  config.py          # env + defaults
  db.py              # connection pool, helpers
  auth.py            # hardcoded login, session cookie
  vocab.py           # attribute vocabularies and colour neighbours (section 6)
  routers/           # auth, cases, cameras, videos, jobs, routes, settings, queries, searches, results, intermediate, media
  services/
    video_io.py      # ffprobe, frame iterator, frame-by-index reader
    detector.py      # Detector interface + RT-DETR implementation
    tracker.py       # Tracker interface + ByteTrack implementation
    crops.py         # quality gate, scoring, crop writing
    vlm.py           # VlmClient (Ollama), schema-constrained attribute extraction
    llm.py           # LlmClient (Ollama): query parsing, reasoning
    embedder.py      # Embedder interface + CLIP-family implementation
    attributes.py    # voting across crops, validation against vocab
    ingest.py        # the ingestion pipeline and job runner
    routing.py       # OSRM client, camera_route precompute, anchor lookup, mode times
    search.py        # parse, pre-filter, vector search, dedupe
    scoring.py       # normalisation and score fusion
    chains.py        # spatiotemporal edges and best-chain DP
    reasoning.py     # fact bundle + LLM explanation with template fallback
```

### 5.2 Interfaces (so models are swappable)
```python
class Detector:   def detect(self, frame_bgr) -> list[Det]            # Det: x1,y1,x2,y2,cls,conf
class Tracker:    def update(self, dets, frame_idx) -> list[TrackedDet] # adds track_key
class VlmClient:  def extract(self, crop_jpeg, subject_type, det_class) -> dict   # validated attribute dict + caption
class LlmClient:  def parse_query(self, text) -> dict                   # {subject_type?, attributes{}}
                  def explain(self, facts: dict) -> str
class Embedder:   def image(self, crops) -> np.ndarray                  # (n, D), L2-normalised
                  def text(self, text) -> np.ndarray                    # (D,), L2-normalised
```
Each implementation exposes `model_version` (string such as `"clip-vit-b32@openai"`), which is written to `attribute.model_version` and `embedding.model_version`.

### 5.3 Ingestion pipeline (per video, one job at a time)

Run as a background worker thread/queue inside the FastAPI process; progress lives in `ingest_job`. Stages run sequentially so models can be loaded and unloaded to save memory.

**Stage 1: detect_track**
1. Open the video; read `fps` and `n_frames`.
2. **Frame sampling:** `step = max(1, round(fps / sample_fps))`. Process frames where `frame_idx % step == 0`. With `sample_fps = 5` this yields about 5 frames per second of footage.
3. **Timestamp:** `ts = video.start_time + frame_idx / fps` seconds. Do not count samples to derive time (this stays correct for odd frame rates).
4. Run the detector on each sampled frame; keep only classes in `det_classes` (COCO: person, bicycle, car, motorcycle, bus, truck) with `conf >= det_conf`.
5. Feed detections to the tracker in order. Configure the tracker's lost-track buffer in *sampled frames* (default 10, which is about 2 s at 5 fps).
6. Insert one `detection` row per box (batch insert). Group by `track_key`.
7. Discard tracks shorter than `min_tracklet_len` sampled frames (their detection rows keep `tracklet_id = NULL`). For the rest, insert a `tracklet` row and set `detection.tracklet_id`.
8. `subject_type`: `person` if `det_class == person`, else `vehicle`. A rider and a motorcycle are separate tracklets; that is acceptable.

**Stage 2: select_crops** (per tracklet)
1. For each detection of the tracklet, apply the **quality gate**; skip it if any applies:
   - box touches the frame border (within `edge_margin_px`)
   - crop smaller than `min_crop_px_person` / `min_crop_px_vehicle` (w, h)
   - `det_conf < crop_min_conf`
2. For the rest compute: `sharpness = var(Laplacian(gray_crop))`, then `sharp_norm = min(1, sharpness / sharp_ref)` (default `sharp_ref = 150`); `size_norm = min(1, area / area_ref)` (default `area_ref = 96*192` for person, `128*128` for vehicle); `quality = det_conf * sharp_norm * size_norm`.
3. Take the top `crops_per_tracklet` (default 3) by quality, expand each box by `crop_padding` (default 8%) and write JPEGs. Insert `tracklet_crop` rows. Set `tracklet.quality` to the best crop's quality.
4. If a tracklet has no crop passing the gate, relax the gate once (ignore the edge rule and halve the minimum size); if still none, mark the tracklet `failed`.

**Stage 3: vlm_tag** (per tracklet, per crop)
1. Call `VlmClient.extract()` once **per crop** with the subject-type schema from section 6 (constrained JSON). Pass the COCO class as a hint in the prompt.
2. Validate every value against `vocab.py`; replace invalid values with `unknown`.
3. **Vote across crops** per field: the value with the most votes (ignoring `unknown` unless all are unknown) wins; `confidence = votes_for_winner / n_crops`. If only one crop exists, `confidence = 0.5`. For array fields (accessories) keep items that appear in at least half the crops, each with its own confidence.
4. Write `attribute` rows. Store the caption from the best-quality crop in `tracklet.caption`. Set `tracklet.status = 'tagged'`, `vlm_model`.
5. If the VLM call fails twice for a crop, skip that crop; if all fail, mark the tracklet `failed`.

**Stage 4: embed**
1. `Embedder.image(crops)` for the tracklet's crops, mean them, L2-normalise, insert one `embedding` row.

Finish: set `video.status = 'done'` and `video.sample_fps_used`. Re-ingesting a video deletes its previous detections, tracklets, crops, attributes and embeddings first.

### 5.4 Quality score
`tracklet.quality` (0..1) is the best crop's `det_conf * sharp_norm * size_norm`. It is used as the quality term in ranking (5.8) and for choosing crops.

### 5.5 Route precompute (camera to camera)

Run in the background whenever a camera is added, moved or deleted, and on demand via `POST /api/cases/{id}/routes/recompute`.

OSRM runs three instances (one dataset and port per profile): car, foot, bike (see section 10). For every ordered pair of cameras in the case and each profile:
1. One `table` call per profile (annotations `duration,distance`) gives the full matrix.
2. One `route` call per ordered pair per profile (`overview=full&geometries=geojson`) gives the geometry.
3. **Sanity and fallback:** if OSRM returns no route, or `route_distance > max_detour_ratio * haversine_distance` (default 3.0, suggesting missing OSM paths), store `source = 'fallback_haversine'`, `geometry = NULL`, `distance_m = haversine * 1.3`, `duration_s = distance_m / fallback_speed[profile]` with `fallback_speed = {foot: 1.4, bike: 4.5, car: 8.0}` m/s. In the UI flag these pairs as "approximate".
4. Upsert into `camera_route`. Coordinates in OSRM URLs are `lon,lat` order.

**Derived modes** (computed at query time from the stored rows, so tuning speeds needs no recompute):

| Mode | Source | Time |
|---|---|---|
| walk | foot | `duration_s` |
| run | foot | `distance_m / run_speed_mps` (default 4.5) |
| bicycle | bike | `duration_s` |
| motorcycle | car | `duration_s * moto_factor` (default 0.9) |
| car | car | `duration_s` |

**Which modes apply:** `person_modes` (default `[walk, run, bicycle]`) and a vehicle-type map `vehicle_mode_map` (default: sedan/hatchback/suv/van/bus/truck/auto_rickshaw/other/unknown -> car; motorcycle/scooter -> motorcycle; bicycle -> bicycle).
`t_min(A -> B, subject) = min over applicable modes of mode_time` (then, if a `camera_link_override` exists for the pair, use `min(t_min, min_seconds)`).

**Anchor that is a free map point** (not a camera): at search time call OSRM `table` per profile once with the anchor as the source and all case cameras as destinations (cheap; local). Treat the result like a row of `camera_route`. If the anchor is a registered camera, just read `camera_route`.

### 5.6 Query handling (`POST /api/cases/{id}/searches`)

Inputs: `text` (optional), image (optional, uploaded via the two-step flow in 5.10), `subject_type` (required when only an image is given and no detection decides it), optional anchor (camera or map point, plus time). At least one of text or image is required.

1. **Text path.** `LlmClient.parse_query(text)` returns `{subject_type?, attributes{key: value}}` using the same vocabularies (constrained JSON). Rules for the prompt:
   - include only fields the text explicitly states; leave others out (not `unknown`);
   - map synonyms to vocabulary (maroon to red, tee to t_shirt, bag to backpack only if the text says "backpack" or "bag", lungi to mundu_lungi, two-wheeler to motorcycle);
   - validate in code; drop any value not in the vocabulary.
2. **Image path.** Take the chosen crop (5.10). Run `VlmClient.extract` on it (same schema) and `Embedder.image` on it.
3. **Merge attributes:** image-derived attributes first, then override with anything stated in the text. Store the result in `search.parsed_attributes`. Mark each attribute with its source (`text` or `image`); text-sourced fields count as stronger evidence (weight 1.0) than image-derived fields (weight 0.7) in the attribute score.
4. **Query vectors:** `q_img` (if image), `q_txt = Embedder.text(text)` (if text). If both exist: `q_sim = (1 - text_image_mix) * cos(q_img, v) + text_image_mix * cos(q_txt, v)`; if one exists, use it.
5. **Candidate retrieval**
   - Hard filter: `tracklet.case_id`, `status = 'tagged'`, `subject_type`.
   - `prefilter_mode`:
     - `strict`: also require a matching `attribute` row for each named field in `hard_filter_fields` (default: the main colour field) with `confidence >= attr_conf_min`;
     - `relaxed` (default): require the main colour field's value to be in the same colour family or neighbour as the query (neighbours in section 6), when the query names it;
     - `off`: only the hard filter.
   - **Auto-relax:** if fewer than `min_candidates` (default 20) survive, drop to the next looser mode and record that in `search.settings_snapshot` and `details`.
   - Vector search over the survivors, ordered by cosine distance, `LIMIT vector_top_k` (default 300). Example:
   ```sql
   WITH cand AS (
     SELECT t.id FROM tracklet t
     WHERE t.case_id = :case AND t.status = 'tagged' AND t.subject_type = :stype
       AND (:colour_filter_off OR EXISTS (
             SELECT 1 FROM attribute a
             WHERE a.tracklet_id = t.id AND a.key = :colour_key
               AND a.value = ANY(:allowed_colours)
               AND a.confidence >= :attr_conf_min))
   )
   SELECT e.tracklet_id, 1 - (e.vec <=> :qvec) AS cos_sim
   FROM embedding e JOIN cand ON cand.id = e.tracklet_id
   WHERE e.model_version = :model_version
   ORDER BY e.vec <=> :qvec
   LIMIT :top_k;
   ```
   For small data Postgres will use an exact scan; that is fine. If the HNSW index is used with a filter and returns fewer rows than expected, raise `hnsw.ef_search` (set with `SET LOCAL`).
6. If both text and image are given, compute the second similarity in Python from the fetched vectors (fetch `vec` for the candidates).

### 5.7 Near-duplicate collapse
After retrieval, merge tracklets that are on the same camera, whose time ranges are within `dedupe_window_s` (default 5 s) and whose embedding cosine is at least `dedupe_sim` (default 0.92). Keep the highest-quality one and add the others to its `duplicates` count.

### 5.8 Scoring

For each remaining candidate compute four terms, each in 0..1:

1. **`s_embedding`**: raw cosine (or the mix in 5.6), min-max normalised across the candidate list for this query (if all equal, set to 1).
2. **`s_attribute`** (only if the query names at least one attribute): weighted mean over the named fields of a per-field score
   - exact match: 1.0
   - same family / colour neighbour: 0.5
   - candidate value `unknown`, or field missing: 0.3
   - mismatch: 0.0
   multiplied by `(0.5 + 0.5 * candidate_confidence)`, and weighted by source (text 1.0, image 0.7). For array fields (accessories) use Jaccard-style overlap on the named items. Store per-field results in `details.attribute_match`.
3. **`s_quality`**: `tracklet.quality`.
4. **`s_spatiotemporal`**: computed after the hard validation in 5.9 (below); `null` if neither an anchor nor any chain information exists.

**Fusion:** `base = Σ(w_i * s_i) / Σ(w_i)` over the terms 1-3 that are present (renormalise when `s_attribute` is absent). Chains are built on `base` (5.9). Then `score_total = (Σ_{1,2,4}(w_i * s_i) + w_quality * s_quality) / Σ(w_i over present terms)`, i.e. the same weighted mean with the spatiotemporal term included. Use `weights_image` when an image query exists, otherwise `weights_text` (defaults in section 8).

### 5.9 Spatiotemporal validation and chains

Notation: for a sighting `X`, `X.first`, `X.last` are its times and `X.cam` its camera. An **anchor** has `first = last = anchor_time` and a location (camera or point).

**A. Hard rule (the only thing that removes candidates).** A move from `A` to `B` is **feasible** if
```
dt = B.first - A.last                      (seconds)
t_eff = t_min(A.cam -> B.cam, subject) * (1 - tolerance_pct/100)
feasible  <=>  A.cam == B.cam  ?  dt >= -clock_slack_s
                               :  dt >= t_eff - clock_slack_s
```
It is deliberately one-sided: arriving sooner than physically possible is impossible, arriving later always is possible. `tolerance_pct` and `clock_slack_s` are the "error values" in the settings page.

**B. Anchor mode.** For each candidate compute feasibility against the anchor in the direction given by `anchor_direction` (`after`: anchor to candidate; `before`: candidate to anchor; `both`: feasible if either direction is). **Remove infeasible candidates.** For survivors:
```
r  = |dt| / t_eff                              (if t_eff == 0 then r = large)
ramp = clamp((r - 1) / soft_margin, 0, 1)
decay = 1 if |dt| <= long_gap_s else exp(-(|dt| - long_gap_s) / long_gap_s)
s_spatiotemporal = ramp * decay
```
Record `details.gap = {dt_s, t_min_s, mode, route_source}`.

**C. No-anchor mode.** Hard-removal is not possible with one candidate alone, so nothing is removed. Build the chain graph (D) and set `s_spatiotemporal` = 1.0 if the candidate is in the top chain, 0.6 if it has at least one feasible edge, 0.3 otherwise.

**D. Chain graph and best route.**
- Nodes: the candidates (plus the anchor node if present, with a large fixed bonus `base = 10` so any chain that can contain it does).
- Sort nodes by `first`. Add an edge `i -> j` (i earlier than j) if feasible (A), `j.first - i.last <= max_gap_s` (default 3600) and the cameras differ. (Same-camera consecutive sightings are not edges; they are different candidate nodes, not route steps.)
- Dynamic programming over the DAG (edges only go forward in time):
  ```
  f[i] = base[i] + max(0, max_{j->i} f[j])     (best chain ending at i; keep argmax pointers)
  g[i] = base[i] + max(0, max_{i->k} g[k])     (best chain starting at i; keep argmax pointers)
  best chain through i = f[i] + g[i] - base[i]  (reconstruct by following pointers both ways)
  ```
- For every result store `best_chain` (ordered `search_result` ids, including the anchor as a pseudo-entry when present, in `details.anchor_in_chain = true`). Also compute the global top `top_chains` chains (default 3) for the optional "alternative routes" selector.
- Complexity: at most `vector_top_k` nodes, so about 45k pair checks; each is a dictionary lookup in an in-memory copy of `camera_route`. Load that table once per search.

**E. Final ranking.** Compute `score_total`, sort descending, assign `rank`, keep `final_top_n` (default 50), write `search_result` rows.

### 5.10 Query image flow (two steps)
1. `POST /api/queries/detect` (multipart image) -> runs the detector on the image and returns `{image_id, width, height, boxes:[{idx,x1,y1,x2,y2,cls,conf}]}`. If no boxes, return `boxes: []` and the UI lets the user pick the subject type and treat the whole image as the crop.
2. The query page draws the image with clickable boxes (single box: preselected). The search request then includes `image_id` and the chosen `box_idx` (or `null` for whole image) and `subject_type`.

### 5.11 Reasoning (`POST /api/results/{id}/reasoning`)
- Build a **facts-only** JSON: query text/parsed attributes; per-field attribute match results (matched, family-match, mismatched, unknown); the four scores (raw and normalised); camera names and times; anchor gap vs minimum travel time and the mode used; position in the best chain; number of merged duplicates; whether the route is approximate.
- Prompt the LLM (constrained to `{"reasoning": string}`): at most 3 sentences, plain English, **use only the facts given**, mention any mismatch or `unknown`, and end by noting the investigator must verify visually. No identity claims.
- Cache in `search_result.reasoning`. If the LLM fails or output fails validation, fall back to a deterministic template built from the same facts.
- The UI always shows the numeric breakdown next to the text, so the explanation is checkable.

### 5.12 Auth
Hardcoded credentials from env (`APP_USER`, `APP_PASSWORD`). `POST /api/login` sets a signed session cookie (Starlette `SessionMiddleware`, secret in env). All `/api/*` except login require it; static pages redirect to `login.html` on a 401 from `/api/me`. Log login and logout to `audit_log`.

---

## 6. Attribute schemas and vocabularies (`vocab.py` is the source of truth)

All colour fields share one palette:
`black, white, grey, silver, red, orange, yellow, green, blue, purple, pink, brown, beige, multicolour, unknown`

**Colour neighbours** (partial credit 0.5 in scoring; also the allowed set in the `relaxed` pre-filter):
red-pink, red-orange, red-brown, orange-yellow, orange-brown, blue-purple, pink-purple, black-grey, grey-silver, grey-white, silver-white, white-beige, beige-brown, beige-yellow

### 6.1 Person schema
| Key | Type | Allowed values |
|---|---|---|
| `upper_clothing_type` | enum | `t_shirt, shirt, hoodie, jacket, sweater, kurta, saree, dress, uniform, sleeveless, other, unknown` |
| `upper_clothing_colour` | enum | palette |
| `lower_clothing_type` | enum | `jeans, trousers, shorts, skirt, mundu_lungi, salwar_churidar, leggings, other, unknown` |
| `lower_clothing_colour` | enum | palette |
| `clothing_pattern` | enum | `solid, striped, checked, printed, unknown` |
| `footwear_type` | enum | `shoes, sandals, barefoot, unknown` |
| `activity` | enum | `walking, standing, running, sitting, riding, unknown` |
| `accessories` | array of enum | `backpack, shoulder_bag, handbag, luggage, id_lanyard, cap_hat, helmet, glasses, mask, umbrella, scarf_dupatta` (empty array = none visible) |
| `hair` | enum | `short, long, bald, covered, unknown` |
| `facial_hair` | enum | `none, beard, moustache, stubble, unknown` |
| `apparent_age_group` | enum | `child, adult, elderly, unknown` (soft; see note) |
| `apparent_gender` | enum | `male, female, unknown` (soft; see note) |
| `caption` | string | one sentence, max 160 chars; not filterable |

Note: `apparent_age_group` and `apparent_gender` are **appearance-based guesses**. Keep them behind the setting `enable_soft_biometrics` (default `false`). When off, do not request or store them. When on, use them only as score boosts (never hard filters) and label them "apparent" in the UI.

Main colour field for person pre-filtering: `upper_clothing_colour`.

### 6.2 Vehicle schema
| Key | Type | Allowed values |
|---|---|---|
| `vehicle_type` | enum | `hatchback, sedan, suv, van, bus, truck, motorcycle, scooter, auto_rickshaw, bicycle, other, unknown` |
| `vehicle_role` | enum | `private, taxi_cab, delivery, goods_carrier, school_bus, emergency, unknown` |
| `colour` | enum | palette |
| `view` | enum | `front, rear, side, front_three_quarter, rear_three_quarter, unknown` |
| `headlights_on` | bool | true/false |
| `rider_helmet` | enum | `true, false, unknown` (for motorcycles/scooters) |
| `plate_visible` | bool | true/false |
| `plate_number` | string | uppercase alphanumeric (max 16 chars) if clearly legible, else `unknown` |
| `distinguishing_marks` | string | max 60 chars, optional; not filterable |
| `caption` | string | one sentence, max 160 chars |

Main colour field for vehicle pre-filtering: `colour`.

### 6.3 Prompting rules (VLM)
- System prompt: describe only what is clearly visible; answer `unknown` rather than guess; ignore the background; one subject per image.
- Pass the schema through Ollama's `format` parameter (JSON schema). Temperature 0.
- Verify in a smoke test (milestone M2) that the chosen model accepts an image together with a `format` schema. If not, fall back to: plain JSON prompt, strict parse, up to 2 retries, then `unknown` for the whole record.

---

## 7. REST API

All JSON unless noted; errors use standard HTTP codes with `{"detail": "..."}`. IDs are UUIDs.

| Method and path | Purpose |
|---|---|
| `POST /api/login`, `POST /api/logout`, `GET /api/me` | session |
| `POST /api/cases`, `GET /api/cases`, `GET /api/cases/{id}` | create and read cases |
| `GET /api/videofiles` | list files in `VIDEO_DIR` (for the dropdown) |
| `POST /api/cases/{id}/cameras` | `{name, lat, lon}`; assigns `label_no`; triggers route recompute |
| `GET /api/cases/{id}/cameras` | cameras with their videos and ingest status |
| `PATCH /api/cameras/{id}`, `DELETE /api/cameras/{id}` | edit or remove; triggers route recompute |
| `POST /api/cameras/{id}/videos` | `{file_path, start_time}`; runs `ffprobe`; returns the video with computed `end_time` |
| `DELETE /api/videos/{id}` | remove video and derived data |
| `POST /api/videos/{id}/ingest` | start ingestion; returns `job_id` |
| `GET /api/jobs/{id}` | stage, progress, message |
| `POST /api/cases/{id}/routes/recompute`, `GET /api/cases/{id}/routes` | route matrix status and rows |
| `GET /api/cases/{id}/settings`, `PUT /api/cases/{id}/settings`, `GET /api/settings/defaults` | tunables (section 8) |
| `POST /api/queries/detect` | upload query image; returns boxes (5.10) |
| `POST /api/cases/{id}/searches` | run a search; returns `search_id` |
| `GET /api/cases/{id}/searches` | past searches |
| `GET /api/searches/{id}` | search metadata, parsed attributes, anchor |
| `GET /api/searches/{id}/results` | ranked list (thumbnail path, camera, time, scores, top matched attributes, review status) |
| `GET /api/results/{id}` | full detail: scores, per-field match, gap info, crops, attributes, chain |
| `POST /api/results/{id}/reasoning` | generate or return cached explanation |
| `GET /api/results/{id}/route` | ordered nodes of the best chain (camera, label_no, lat, lon, time, result_id, thumbnail) plus per-segment GeoJSON, gap and minimum travel time, `approximate` flag |
| `POST /api/results/{id}/review` | `{status: confirmed|rejected, note}` |
| `GET /api/cameras/{id}/videos` | videos of a camera |
| `GET /api/videos/{id}/frames` | `{frame_indices[], fps, sample_fps_used, start_time}` (sampled frames; optional `?search_id=` to restrict to tracklets in that search's results) |
| `GET /api/videos/{id}/frame/{frame_idx}.jpg` | the frame, read on demand from the video |
| `GET /api/videos/{id}/detections?frame_idx=N` | boxes in that frame with `detection_id`, `tracklet_id`, class, conf, track_key |
| `GET /api/detections/{id}` | detection plus its tracklet: attributes with confidences, caption, crops, quality, time range, `selected_for_vlm`, and (if `search_id` given) its score |
| `GET /media/{relative_path}` | serve crops and query images from `DATA_DIR` (no directory traversal) |

Ingestion and route precompute are long-running; return immediately and poll `GET /api/jobs/{id}`.

---

## 8. Settings (tunable variables)

Stored in the `settings` table (case row overrides the global row, which overrides the code default). `GET /api/settings/defaults` returns this whole table. The settings page groups them as below; each field shows its description and default. Settings marked **(ingest)** only apply to videos ingested afterwards and the page must say so.

**Ingestion (ingest)**
| Key | Default | Meaning |
|---|---|---|
| `sample_fps` | 5 | frames per second of footage sent to the detector |
| `det_conf` | 0.40 | detector confidence threshold |
| `det_classes` | `[person,bicycle,car,motorcycle,bus,truck]` | classes kept |
| `track_high_thresh` / `track_low_thresh` / `new_track_thresh` | 0.5 / 0.1 / 0.6 | ByteTrack thresholds |
| `track_buffer_frames` | 10 | sampled frames before a lost track is dropped |
| `match_thresh` | 0.8 | ByteTrack association threshold |
| `min_tracklet_len` | 2 | minimum sampled frames for a tracklet |
| `crops_per_tracklet` | 3 | best crops sent to the VLM and embedded |
| `crop_min_conf` | 0.5 | minimum detector confidence for a crop |
| `min_crop_px_person` / `min_crop_px_vehicle` | `[48,96]` / `[64,64]` | minimum crop size (w, h) |
| `edge_margin_px` | 4 | boxes within this distance of the border are skipped |
| `crop_padding` | 0.08 | box expansion |
| `enable_soft_biometrics` | false | request apparent age and gender |

**Retrieval**
| Key | Default | Meaning |
|---|---|---|
| `prefilter_mode` | `relaxed` | `strict` / `relaxed` / `off` |
| `hard_filter_fields` | main colour field | used by `strict` |
| `attr_conf_min` | 0.5 | minimum attribute confidence for hard filtering |
| `min_candidates` | 20 | auto-relax threshold |
| `vector_top_k` | 300 | candidates kept after vector search |
| `final_top_n` | 50 | results shown |
| `text_image_mix` | 0.3 | weight of text similarity when both text and image are given |
| `dedupe_window_s` / `dedupe_sim` | 5 / 0.92 | near-duplicate merge |

**Ranking weights**
| Key | Default |
|---|---|
| `weights_image` | `{embedding: 0.5, attribute: 0.3, spatiotemporal: 0.1, quality: 0.1}` |
| `weights_text` | `{embedding: 0.3, attribute: 0.5, spatiotemporal: 0.1, quality: 0.1}` |

The page shows each preset's weights with sliders and displays their sum; weights are renormalised on use.

**Spatiotemporal**
| Key | Default | Meaning |
|---|---|---|
| `clock_slack_s` | 30 | allowance for camera clock drift (the "error value") |
| `tolerance_pct` | 30 | the minimum travel time is shortened by this percentage before comparing (leniency for routing error) |
| `soft_margin` | 0.5 | how quickly the spatiotemporal fit ramps up above the minimum time |
| `long_gap_s` | 1800 | gaps beyond this reduce the soft fit |
| `max_gap_s` | 3600 | longest allowed edge in a chain |
| `anchor_direction` | `both` | `after` / `before` / `both` |
| `person_modes` | `[walk,run,bicycle]` | modes a person may use; add `motorcycle`, `car` to allow vehicles |
| `vehicle_mode_map` | see 5.5 | vehicle type to mode |
| `run_speed_mps` | 4.5 | speed for `run` |
| `moto_factor` | 0.9 | motorcycle time as a share of car time |
| `max_detour_ratio` | 3.0 | route longer than this times straight-line triggers fallback |
| `top_chains` | 3 | alternative routes kept |

**Explanation**
| Key | Default |
|---|---|
| `reasoning_enabled` | true |

Changing route-related settings never needs a recompute, except changing camera positions. Changing a search setting affects new searches only (each search stores a `settings_snapshot`).

---

## 9. Frontend (plain HTML + CSS + vanilla JS)

One shared `style.css` (simple, readable, no framework), one shared `common.js` (fetch wrapper, nav bar, auth check, time formatting in `APP_TZ`). Pages are static files under `frontend/`, taking the case or search id from the query string. The nav bar has **Home** (plus the clickable **Multi-Camera Investigation** title) and **Logout** on the cases home page, and adds **Cameras, Query, Intermediate, Settings** (scoped to `?case={id}`) once a case is selected.

### 9.1 `login.html`
Username and password form -> `POST /api/login` -> redirect to `case_new.html`. Credentials are hardcoded server-side (5.12).

### 9.2 `case_new.html` (create case)
Form: case number, title, description, investigator name. Submit -> `POST /api/cases` -> redirect to `cameras.html?case={id}`. Below the form, a list of existing cases linking to their camera pages.

### 9.3 `cameras.html?case=` (cameras and videos)
- **Add camera form:** name; a **Leaflet map** (OSM tiles). Clicking the map drops a marker and fills read-only `lat` and `lon` fields (also editable by hand). Submit -> `POST .../cameras`. The camera gets a number.
- **Camera list:** each camera shows its number, name, lat/lon, and its videos.
- **Add video (per camera):** a dropdown of files in `VIDEO_DIR` (`GET /api/videofiles`) or a typed absolute path, and a **start time** (`datetime-local`, interpreted in `APP_TZ`). On submit the backend runs `ffprobe` and the page shows the **calculated end time** (`start + duration`), duration, fps and resolution; the user never types the end time.
- **Process button** per video -> `POST .../ingest`, then poll the job and show stage and progress bar. Status badge: registered / running / done / failed.
- **Route status panel:** shows whether the travel-time matrix is current for this case, with a "Recompute" button and a table of pairs where the source is `fallback_haversine` flagged "approximate".
- A map showing all cameras of the case with their numbers.

### 9.4 Maps note
Leaflet and its images are served locally from `frontend/vendor/`. OSM **tile images** are fetched from the public tile server by the browser, so the demo machine needs internet for the base map (include the OSM attribution and keep request volume small, per the tile usage policy). Everything else, including routing, works offline. If a fully offline demo is needed, switch the tile URL in config to a local tile source.

### 9.5 `query.html?case=` (search)
- **Text box** for the description (optional if an image is given).
- **Image upload** (optional): after choosing a file the page calls `/api/queries/detect`, draws the image with clickable boxes, and the user picks the subject. If nothing is detected, a subject-type selector appears and the whole image is used.
- **Subject type** selector (person / vehicle), auto-filled from the detection or the parsed text, editable.
- **Optional anchor:** a toggle that reveals either "pick a camera" (dropdown) or "pick a point on the map" (Leaflet click -> lat/lon), plus an anchor **time** (`datetime-local`) and the direction (before / after / both).
- Submit -> `POST .../searches` (show a spinner; the call is synchronous) -> redirect to `results.html?search={id}`.
- A list of past searches for the case.

### 9.6 `settings.html?case=` (tunables)
Renders every setting in section 8 grouped under headings, with current value, default, description, and a "Reset to default" per field. Save -> `PUT .../settings`. Highlight the **ingest** group with the note "applies to videos processed after saving".

### 9.7 `results.html?search=` (ranked results, route map, verification)
- **Header:** the query (text, image thumbnail, parsed attributes shown as chips), anchor if any, count of candidates.
- **Ranked table:** rank, thumbnail, camera (number and name), time, subject type, total score (bar), the four sub-scores, top matched attributes, review badge (unreviewed / confirmed / rejected), duplicates merged.
- **Clicking a row opens a modal** with two panels:
  1. **Left: explanation.** The numeric breakdown (per-term scores, per-field attribute match table, gap vs minimum travel time and the mode used) and the **LLM reasoning** (fetched via `POST .../reasoning` on open; show "generating..." then the text; cached after first call).
  2. **Right: map.** Leaflet map showing the **best chain** for this result (`GET /api/results/{id}/route`):
     - **numbered markers** (1, 2, 3 ... in time order) at the camera locations; the anchor, if present, is marked "A" in a different colour;
     - **dashed polylines** between consecutive nodes using the stored route geometry, labelled "inferred path"; where the route is `fallback_haversine`, draw a straight dashed line labelled "approximate";
     - on each segment, a small label with the observed gap and the minimum travel time (for example "gap 4m10s, min 2m20s by foot");
     - the currently opened result's marker is highlighted.
  3. **Clicking a numbered marker** opens a **verification panel** for that node's result: the crop (and the full frame with its box, via the frame endpoint), time, camera, attributes with confidence, scores, reasoning (if generated), a note box, and **Confirm / Reject** buttons -> `POST .../review`. The result's badge in the table updates.
- Optional: an "alternative routes" selector showing the top chains.
- Wording: always "candidate", "sighting", "inferred path". A fixed line on the page: "Decision-support only. Verify every candidate visually."

### 9.8 `intermediate.html?case=` (demo of the pipeline's intermediate output)
- Pick a **camera** (list with numbers), then one of its **videos**; optionally pick a past **search** to restrict to the tracklets in that search's results ("matched only").
- **Frame viewer:** shows one sampled frame at a time (`GET /api/videos/{id}/frame/{idx}.jpg`) with an SVG/canvas overlay of **boxes around every detected item** (`GET .../detections?frame_idx=`), coloured by tracklet and labelled with the tracklet short id and class. Controls: Previous / Next, Play/Pause (auto-advance at the sampled rate), a slider, and the current frame time (`start_time + idx/fps`).
- **Clicking a box** opens a side panel (`GET /api/detections/{id}`): class, detector confidence, box, tracklet id, time range, number of detections, quality, which crops were chosen for the VLM (thumbnails), **the attributes with confidences**, the caption, the model versions, and, if a search is selected, its score and rank.
- Frames are read on demand from the video file, so nothing is pre-stored.

---

## 10. Infrastructure

### 10.1 `docker-compose.yml`
Services: `postgres` (image with pgvector, e.g. `pgvector/pgvector:pg16`, volume for data), and three `osrm` services using the official `osrm/osrm-backend` image: `osrm-car` (port 5000), `osrm-foot` (5001), `osrm-bike` (5002), each mounting its prepared data directory. Ollama runs on the host (default `http://localhost:11434`).

### 10.2 OSRM data preparation (`scripts/prepare_osrm.sh`)
1. Download an OpenStreetMap extract covering the area (for example a regional `.osm.pbf` from Geofabrik), optionally clip to the campus/city bounding box with `osmium extract` to keep it small.
2. For each profile run the OSRM pipeline with the profile's Lua file (`car.lua`, `foot.lua`, `bicycle.lua`): `osrm-extract`, `osrm-partition`, `osrm-customize` (MLD), producing one dataset per profile in its own directory.
3. Start one `osrm-routed --algorithm mld` per dataset on its port. Each instance serves only its dataset, so use one URL base per profile in config (`OSRM_CAR_URL`, `OSRM_FOOT_URL`, `OSRM_BIKE_URL`).
4. **Check OSM coverage of the campus** (internal roads and footpaths). Missing paths cause the 5.5 fallback; add them in OSM or accept approximate flags.

### 10.3 `.env.example`
```
DATABASE_URL=postgresql://user:pass@localhost:5432/camsearch
DATA_DIR=./data
VIDEO_DIR=./data/videos
APP_USER=admin
APP_PASSWORD=admin
SESSION_SECRET=change-me
APP_TZ=Asia/Kolkata
OLLAMA_URL=http://localhost:11434
OLLAMA_KEEP_ALIVE=0          # unload models after use when VRAM is tight
VLM_MODEL=                    # set to a small vision-capable model available in Ollama
LLM_MODEL=                    # set to a small instruct model available in Ollama
EMBED_MODEL=ViT-B-32
EMBED_PRETRAINED=openai
EMBED_DIM=512
DETECTOR_WEIGHTS=rtdetr-l.pt
OSRM_CAR_URL=http://localhost:5000
OSRM_FOOT_URL=http://localhost:5001
OSRM_BIKE_URL=http://localhost:5002
```

---

## 11. Build order and acceptance checks

Build in this order; each milestone must pass its check before the next begins. Where work is parallelised, the shared contracts are: section 3 (schema), section 6 (vocabularies), section 7 (API shapes) and `model_version` strings.

| # | Milestone | Done when |
|---|---|---|
| M0 | Infra | `docker compose up` gives Postgres with the schema applied and three OSRM instances answering a test route between two campus points. |
| M1 | Auth, cases, cameras, videos | Login works; a case and two cameras can be created via the pages (map click fills lat/lon); a video registers and shows the computed end time; routes between cameras are computed and visible, with fallback pairs flagged. |
| M2 | Model smoke tests | A script runs: detector on one frame, tracker on a short clip, VLM on one person crop and one vehicle crop with the schema (valid JSON, vocabulary-valid), LLM parse of "red hoodie and black backpack", embedder on an image and a text, and cosine between a matching image/text pair is higher than a non-matching pair. |
| M3 | Ingestion | A sample video ingests end to end; `detection`, `tracklet`, `tracklet_crop`, `attribute`, `embedding` rows exist; re-running replaces them; progress shows in the UI. |
| M4 | Intermediate page | Frames step with boxes; clicking a box shows attributes and tracklet details. |
| M5 | Search backend | Text-only, image-only, text+image and anchored searches return ranked results; the hard spatiotemporal rule removes an artificially impossible candidate in a test; chains are returned. |
| M6 | Results page | List, modal, reasoning, numbered route map with dashed inferred paths, marker click opens verification, confirm/reject persists and appears in `audit_log`. |
| M7 | Settings page | Every setting in section 8 is editable and measurably changes behaviour (for example `sample_fps`, weights, `clock_slack_s`). |
| M8 | Evaluation | A small labelled set from the pilot footage is built (about 100-200 crops with true attributes; a few tracklet-level ground-truth identities). Report attribute accuracy per field, Rank-1/Rank-5 and mAP for image queries, top-k hit rate for text queries, and the precision change from enabling the spatiotemporal filter. |

### 11.1 Tests worth writing
- Unit: timestamp calculation from frame index; the quality gate; vote aggregation; vocabulary validation; colour neighbour scoring; feasibility rule edge cases (same camera, overlap, slack); chain DP on a hand-made graph; mode time derivation.
- Integration: ingestion on a 20-second clip; a search over seeded rows with known answers.
- Seed script (`scripts/seed_fake.py`) inserting fake tracklets, attributes and random normalised vectors so the search and UI can be developed before ingestion is ready.

---

## 12. Known limitations to state in the README and in the demo
- Colour tagging by a small VLM is unreliable under poor lighting; the pre-filter is therefore relaxed by default and colour neighbours earn partial credit.
- The embedder is a general image-text model, not trained for person or vehicle re-identification, so same-subject matching across cameras is moderate; the attribute and spatiotemporal terms carry much of the ranking. A Re-ID-trained or fine-tuned embedder can replace it later via `model_version`.
- The tracker can split one person into two tracklets after an occlusion; both remain searchable candidates.
- Routing quality depends on OSM coverage; pairs using the fallback are marked approximate.
- Inferred paths are hypotheses, not evidence.
