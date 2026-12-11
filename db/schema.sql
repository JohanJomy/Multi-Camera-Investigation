CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pgcrypto;

-- 3.1 Cases ---------------------------------------------------------------
CREATE TABLE IF NOT EXISTS cases (
  id            uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  case_number   text NOT NULL UNIQUE,
  title         text NOT NULL,
  description   text,
  investigator  text NOT NULL,
  status        text NOT NULL DEFAULT 'open' CHECK (status IN ('open','closed')),
  created_by    text NOT NULL,
  created_at    timestamptz NOT NULL DEFAULT now()
);

-- 3.2 Cameras and videos ----------------------------------------------------
CREATE TABLE IF NOT EXISTS camera (
  id          uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  case_id     uuid NOT NULL REFERENCES cases(id) ON DELETE CASCADE,
  name        text NOT NULL,
  lat         double precision NOT NULL,
  lon         double precision NOT NULL,
  label_no    int  NOT NULL,
  created_at  timestamptz NOT NULL DEFAULT now(),
  UNIQUE (case_id, name),
  UNIQUE (case_id, label_no)
);

CREATE TABLE IF NOT EXISTS video (
  id              uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  camera_id       uuid NOT NULL REFERENCES camera(id) ON DELETE CASCADE,
  case_id         uuid NOT NULL REFERENCES cases(id) ON DELETE CASCADE,
  file_path       text NOT NULL,
  start_time      timestamptz NOT NULL,
  duration_s      double precision NOT NULL,
  end_time        timestamptz NOT NULL,
  fps             double precision NOT NULL,
  width           int NOT NULL,
  height          int NOT NULL,
  n_frames        bigint NOT NULL,
  sample_fps_used double precision,
  status          text NOT NULL DEFAULT 'registered'
                  CHECK (status IN ('registered','queued','running','done','failed')),
  created_at      timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS ingest_job (
  id          uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  video_id    uuid NOT NULL REFERENCES video(id) ON DELETE CASCADE,
  stage       text NOT NULL DEFAULT 'queued'
              CHECK (stage IN ('queued','detect_track','select_crops','vlm_tag','embed','done','failed')),
  progress    real NOT NULL DEFAULT 0,
  message     text,
  settings_snapshot jsonb NOT NULL,
  started_at  timestamptz,
  finished_at timestamptz
);

-- 3.3 Detections, tracklets, crops, attributes, embeddings -------------------
CREATE TABLE IF NOT EXISTS tracklet (
  id            uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  case_id       uuid NOT NULL REFERENCES cases(id) ON DELETE CASCADE,
  camera_id     uuid NOT NULL REFERENCES camera(id) ON DELETE CASCADE,
  video_id      uuid NOT NULL REFERENCES video(id) ON DELETE CASCADE,
  track_key     int  NOT NULL,
  subject_type  text NOT NULL CHECK (subject_type IN ('person','vehicle')),
  det_class     text NOT NULL,
  first_frame   int NOT NULL,
  last_frame    int NOT NULL,
  first_seen    timestamptz NOT NULL,
  last_seen     timestamptz NOT NULL,
  n_detections  int NOT NULL,
  quality       real NOT NULL DEFAULT 0,
  caption       text,
  status        text NOT NULL DEFAULT 'pending'
                CHECK (status IN ('pending','tagged','failed')),
  vlm_model     text,
  created_at    timestamptz NOT NULL DEFAULT now(),
  UNIQUE (video_id, track_key)
);
CREATE INDEX IF NOT EXISTS tracklet_case_type_idx ON tracklet (case_id, subject_type, status);
CREATE INDEX IF NOT EXISTS tracklet_time_idx      ON tracklet (case_id, first_seen, last_seen);
CREATE INDEX IF NOT EXISTS tracklet_camera_idx    ON tracklet (camera_id);

CREATE TABLE IF NOT EXISTS detection (
  id          bigserial PRIMARY KEY,
  video_id    uuid NOT NULL REFERENCES video(id) ON DELETE CASCADE,
  tracklet_id uuid REFERENCES tracklet(id) ON DELETE SET NULL,
  frame_idx   int  NOT NULL,
  ts          timestamptz NOT NULL,
  x1 real NOT NULL, y1 real NOT NULL, x2 real NOT NULL, y2 real NOT NULL,
  det_class   text NOT NULL,
  det_conf    real NOT NULL,
  track_key   int
);
CREATE INDEX IF NOT EXISTS detection_video_frame_idx ON detection (video_id, frame_idx);
CREATE INDEX IF NOT EXISTS detection_tracklet_idx    ON detection (tracklet_id);

CREATE TABLE IF NOT EXISTS tracklet_crop (
  id            uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  tracklet_id   uuid NOT NULL REFERENCES tracklet(id) ON DELETE CASCADE,
  detection_id  bigint NOT NULL REFERENCES detection(id) ON DELETE CASCADE,
  rank          int  NOT NULL,
  crop_path     text NOT NULL,
  sharpness     real NOT NULL,
  area_px       int  NOT NULL,
  quality       real NOT NULL,
  UNIQUE (tracklet_id, rank)
);

CREATE TABLE IF NOT EXISTS attribute (
  id          bigserial PRIMARY KEY,
  tracklet_id uuid NOT NULL REFERENCES tracklet(id) ON DELETE CASCADE,
  key         text NOT NULL,
  value       text NOT NULL,
  confidence  real NOT NULL,
  model_version text NOT NULL
);
CREATE INDEX IF NOT EXISTS attribute_lookup_idx ON attribute (key, value);
CREATE INDEX IF NOT EXISTS attribute_tracklet_idx ON attribute (tracklet_id);

CREATE TABLE IF NOT EXISTS embedding (
  id            uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  tracklet_id   uuid NOT NULL REFERENCES tracklet(id) ON DELETE CASCADE,
  model_version text NOT NULL,
  vec           vector(512) NOT NULL,
  UNIQUE (tracklet_id, model_version)
);
CREATE INDEX IF NOT EXISTS embedding_hnsw_idx ON embedding USING hnsw (vec vector_cosine_ops);

-- 3.4 Precomputed routes between cameras --------------------------------------
CREATE TABLE IF NOT EXISTS camera_route (
  from_camera  uuid NOT NULL REFERENCES camera(id) ON DELETE CASCADE,
  to_camera    uuid NOT NULL REFERENCES camera(id) ON DELETE CASCADE,
  profile      text NOT NULL CHECK (profile IN ('foot','bike','car')),
  distance_m   double precision NOT NULL,
  duration_s   double precision NOT NULL,
  geometry     jsonb,
  source       text NOT NULL CHECK (source IN ('osrm','fallback_haversine')),
  computed_at  timestamptz NOT NULL DEFAULT now(),
  PRIMARY KEY (from_camera, to_camera, profile)
);

CREATE TABLE IF NOT EXISTS camera_link_override (
  from_camera  uuid NOT NULL REFERENCES camera(id) ON DELETE CASCADE,
  to_camera    uuid NOT NULL REFERENCES camera(id) ON DELETE CASCADE,
  min_seconds  double precision NOT NULL,
  PRIMARY KEY (from_camera, to_camera)
);

-- 3.5 Settings ---------------------------------------------------------------
CREATE TABLE IF NOT EXISTS settings (
  case_id    uuid REFERENCES cases(id) ON DELETE CASCADE,
  key        text NOT NULL,
  value      jsonb NOT NULL,
  updated_at timestamptz NOT NULL DEFAULT now(),
  PRIMARY KEY (case_id, key)
);

-- 3.6 Searches, results, review ------------------------------------------------
CREATE TABLE IF NOT EXISTS search (
  id               uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  case_id          uuid NOT NULL REFERENCES cases(id) ON DELETE CASCADE,
  created_by       text NOT NULL,
  query_text       text,
  query_image_path text,
  query_bbox       jsonb,
  subject_type     text CHECK (subject_type IN ('person','vehicle')),
  parsed_attributes jsonb NOT NULL DEFAULT '{}'::jsonb,
  anchor_camera_id uuid REFERENCES camera(id),
  anchor_lat       double precision,
  anchor_lon       double precision,
  anchor_time      timestamptz,
  settings_snapshot jsonb NOT NULL,
  n_candidates     int,
  status           text NOT NULL DEFAULT 'done' CHECK (status IN ('running','done','failed')),
  created_at       timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS search_result (
  id             uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  search_id      uuid NOT NULL REFERENCES search(id) ON DELETE CASCADE,
  tracklet_id    uuid NOT NULL REFERENCES tracklet(id) ON DELETE CASCADE,
  rank           int  NOT NULL,
  score_total    real NOT NULL,
  s_embedding    real NOT NULL,
  s_attribute    real,
  s_spatiotemporal real,
  s_quality      real NOT NULL,
  details        jsonb NOT NULL,
  best_chain     uuid[],
  duplicates     int NOT NULL DEFAULT 0,
  reasoning      text,
  review_status  text NOT NULL DEFAULT 'unreviewed'
                 CHECK (review_status IN ('unreviewed','confirmed','rejected')),
  review_note    text,
  reviewed_by    text,
  reviewed_at    timestamptz,
  UNIQUE (search_id, tracklet_id)
);
CREATE INDEX IF NOT EXISTS search_result_rank_idx ON search_result (search_id, rank);

-- 3.7 Audit -------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS audit_log (
  id         bigserial PRIMARY KEY,
  ts         timestamptz NOT NULL DEFAULT now(),
  username   text NOT NULL,
  action     text NOT NULL,
  entity     text,
  entity_id  text,
  payload    jsonb
);

