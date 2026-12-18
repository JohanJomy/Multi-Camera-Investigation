import json
import subprocess
from contextlib import asynccontextmanager
from datetime import datetime, timedelta
from pathlib import Path
from uuid import UUID

import cv2
from fastapi import Depends, FastAPI, HTTPException, Response, status
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.middleware.sessions import SessionMiddleware

import auth
import config
import crops
import db
import ingest
import queries
import settings_svc

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".ts", ".m4v", ".webm"}


@asynccontextmanager
async def lifespan(_app: FastAPI):
    db.init_pool()
    ingest.mark_stale_jobs_failed()
    yield
    db.close_pool()


app = FastAPI(title="Multi-Camera Investigation API", lifespan=lifespan)
app.add_middleware(SessionMiddleware, secret_key=config.SESSION_SECRET)
app.include_router(auth.router)
app.include_router(settings_svc.router)
app.include_router(ingest.router)
app.include_router(queries.router)


class CaseCreate(BaseModel):
    case_number: str
    title: str
    description: str | None = None
    investigator: str


class CameraCreate(BaseModel):
    name: str
    lat: float
    lon: float


class CameraUpdate(BaseModel):
    name: str | None = None
    lat: float | None = None
    lon: float | None = None


class VideoCreate(BaseModel):
    file_path: str
    start_time: datetime


def _probe_video(file_path: Path) -> dict:
    cmd = [
        "ffprobe",
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(file_path),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=500, detail="ffprobe not found on system PATH"
        ) from exc
    except subprocess.CalledProcessError as exc:
        raise HTTPException(
            status_code=400, detail=f"ffprobe failed for {file_path}"
        ) from exc

    info = json.loads(proc.stdout or "{}")
    vstream = next(
        (s for s in info.get("streams", []) if s.get("codec_type") == "video"),
        None,
    )
    if not vstream:
        raise HTTPException(status_code=400, detail="No video stream found in file")

    duration_s = float(
        vstream.get("duration") or info.get("format", {}).get("duration") or 0
    )
    if duration_s <= 0:
        raise HTTPException(status_code=400, detail="Could not determine video duration")

    rate_str = vstream.get("r_frame_rate") or vstream.get("avg_frame_rate") or "0/1"
    num, _, den = rate_str.partition("/")
    fps = float(num) / float(den or 1) if float(den or 0) != 0 else 0.0
    width = int(vstream.get("width") or 0)
    height = int(vstream.get("height") or 0)
    nb_frames = vstream.get("nb_frames")
    n_frames = int(nb_frames) if nb_frames and str(nb_frames).isdigit() else round(duration_s * fps)

    return {
        "duration_s": duration_s,
        "fps": fps,
        "width": width,
        "height": height,
        "n_frames": n_frames,
    }


@app.get("/")
def root():
    return RedirectResponse(url="/login.html")


@app.post("/api/cases", status_code=status.HTTP_201_CREATED)
def create_case(body: CaseCreate, user: str = Depends(auth.require_user)):
    with db.get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT 1 FROM cases WHERE case_number = %s", (body.case_number,))
            if cur.fetchone():
                raise HTTPException(status_code=409, detail="Case number already exists")

            cur.execute(
                """
                INSERT INTO cases (case_number, title, description, investigator, created_by)
                VALUES (%s, %s, %s, %s, %s)
                RETURNING *
                """,
                (body.case_number, body.title, body.description, body.investigator, user),
            )
            row = cur.fetchone()
            db.write_audit(cur, user, "case_create", "case", row["id"], {"case_number": body.case_number})
        conn.commit()
    return row


@app.get("/api/cases")
def list_cases(user: str = Depends(auth.require_user)):
    with db.get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT * FROM cases ORDER BY created_at DESC")
            return cur.fetchall()


@app.get("/api/cases/{case_id}")
def get_case(case_id: UUID, user: str = Depends(auth.require_user)):
    with db.get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT * FROM cases WHERE id = %s", (case_id,))
            row = cur.fetchone()
            if not row:
                raise HTTPException(status_code=404, detail="Case not found")
            return row


@app.get("/api/videofiles")
def list_video_files(user: str = Depends(auth.require_user)):
    vdir = config.VIDEO_DIR
    if not vdir.exists() or not vdir.is_dir():
        return []
    files = [
        str(p)
        for p in sorted(vdir.rglob("*"))
        if p.is_file() and p.suffix.lower() in VIDEO_EXTS
    ]
    return files


@app.get("/api/browse")
def browse_local_files(path: str | None = None, user: str = Depends(auth.require_user)):
    target = Path(path).expanduser() if path else Path.home()
    try:
        target = target.resolve()
    except OSError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid path: {exc}") from exc

    if not target.exists() or not target.is_dir():
        raise HTTPException(status_code=404, detail=f"Directory not found: {target}")

    dirs: list[dict] = []
    files: list[dict] = []
    try:
        entries = sorted(target.iterdir(), key=lambda p: p.name.lower())
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=f"Permission denied: {target}") from exc

    for entry in entries:
        if entry.name.startswith("."):
            continue
        if entry.is_dir():
            dirs.append({"name": entry.name, "path": str(entry)})
        elif entry.is_file() and entry.suffix.lower() in VIDEO_EXTS:
            files.append({"name": entry.name, "path": str(entry)})

    parent = str(target.parent) if target.parent != target else None
    return {"current": str(target), "parent": parent, "dirs": dirs, "files": files}


@app.post("/api/cases/{case_id}/cameras", status_code=status.HTTP_201_CREATED)
def add_camera(case_id: UUID, body: CameraCreate, user: str = Depends(auth.require_user)):
    with db.get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT 1 FROM cases WHERE id = %s", (case_id,))
            if not cur.fetchone():
                raise HTTPException(status_code=404, detail="Case not found")

            cur.execute(
                "SELECT COALESCE(MAX(label_no), 0) + 1 AS next_no FROM camera WHERE case_id = %s",
                (case_id,),
            )
            next_no = cur.fetchone()["next_no"]

            cur.execute(
                """
                INSERT INTO camera (case_id, name, lat, lon, label_no)
                VALUES (%s, %s, %s, %s, %s)
                RETURNING *
                """,
                (case_id, body.name, body.lat, body.lon, next_no),
            )
            cam = cur.fetchone()
            db.write_audit(cur, user, "camera_add", "camera", cam["id"], {"name": body.name, "label_no": next_no})
        conn.commit()
    return cam


@app.get("/api/cases/{case_id}/cameras")
def list_cameras(case_id: UUID, user: str = Depends(auth.require_user)):
    with db.get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT * FROM camera WHERE case_id = %s ORDER BY label_no ASC",
                (case_id,),
            )
            cameras = cur.fetchall()
            cur.execute(
                "SELECT * FROM video WHERE case_id = %s ORDER BY start_time ASC",
                (case_id,),
            )
            videos = cur.fetchall()
            cur.execute(
                """
                SELECT DISTINCT ON (j.video_id) j.*
                FROM ingest_job j
                JOIN video v ON v.id = j.video_id
                WHERE v.case_id = %s
                ORDER BY j.video_id, j.started_at DESC NULLS LAST, j.id DESC
                """,
                (case_id,),
            )
            jobs = cur.fetchall()

    job_by_video = {j["video_id"]: j for j in jobs}
    by_cam: dict[UUID, list] = {}
    for v in videos:
        v["latest_job"] = job_by_video.get(v["id"])
        by_cam.setdefault(v["camera_id"], []).append(v)
    for c in cameras:
        c["videos"] = by_cam.get(c["id"], [])
    return cameras


@app.patch("/api/cameras/{camera_id}")
def update_camera(camera_id: UUID, body: CameraUpdate, user: str = Depends(auth.require_user)):
    updates = {k: v for k, v in body.model_dump().items() if v is not None}
    if not updates:
        raise HTTPException(status_code=400, detail="No fields to update")

    set_clause = ", ".join(f"{k} = %s" for k in updates)
    values = list(updates.values()) + [camera_id]

    with db.get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(f"UPDATE camera SET {set_clause} WHERE id = %s RETURNING *", values)
            cam = cur.fetchone()
            if not cam:
                raise HTTPException(status_code=404, detail="Camera not found")
            db.write_audit(cur, user, "camera_update", "camera", camera_id, updates)
        conn.commit()
    return cam


@app.delete("/api/cameras/{camera_id}")
def delete_camera(camera_id: UUID, user: str = Depends(auth.require_user)):
    with db.get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT id FROM video WHERE camera_id = %s", (camera_id,))
            video_ids = [r["id"] for r in cur.fetchall()]
            cur.execute("DELETE FROM camera WHERE id = %s RETURNING id", (camera_id,))
            row = cur.fetchone()
            if not row:
                raise HTTPException(status_code=404, detail="Camera not found")
            db.write_audit(cur, user, "camera_delete", "camera", camera_id)
        conn.commit()
    for vid in video_ids:
        crops.clear_video_crops(vid)
    return {"ok": True}


@app.post("/api/cameras/{camera_id}/videos", status_code=status.HTTP_201_CREATED)
def add_video(camera_id: UUID, body: VideoCreate, user: str = Depends(auth.require_user)):
    path = Path(body.file_path).expanduser()
    if not path.is_file():
        raise HTTPException(status_code=400, detail=f"Video file not found: {body.file_path}")

    meta = _probe_video(path)
    end_time = body.start_time + timedelta(seconds=meta["duration_s"])

    with db.get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT id, case_id FROM camera WHERE id = %s", (camera_id,))
            cam = cur.fetchone()
            if not cam:
                raise HTTPException(status_code=404, detail="Camera not found")

            cur.execute(
                """
                INSERT INTO video (
                    camera_id, case_id, file_path, start_time, duration_s,
                    end_time, fps, width, height, n_frames
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                RETURNING *
                """,
                (
                    camera_id,
                    cam["case_id"],
                    str(path),
                    body.start_time,
                    meta["duration_s"],
                    end_time,
                    meta["fps"],
                    meta["width"],
                    meta["height"],
                    meta["n_frames"],
                ),
            )
            video = cur.fetchone()
            db.write_audit(cur, user, "video_add", "video", video["id"], {"file_path": str(path)})
        conn.commit()
    return video


@app.delete("/api/videos/{video_id}")
def delete_video(video_id: UUID, user: str = Depends(auth.require_user)):
    with db.get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM video WHERE id = %s RETURNING id", (video_id,))
            row = cur.fetchone()
            if not row:
                raise HTTPException(status_code=404, detail="Video not found")
            db.write_audit(cur, user, "video_delete", "video", video_id)
        conn.commit()
    crops.clear_video_crops(video_id)
    return {"ok": True}


@app.get("/api/cases/{case_id}/routes")
def get_routes(case_id: UUID, user: str = Depends(auth.require_user)):
    with db.get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT r.*, c1.name AS from_camera_name, c2.name AS to_camera_name
                FROM camera_route r
                JOIN camera c1 ON c1.id = r.from_camera
                JOIN camera c2 ON c2.id = r.to_camera
                WHERE c1.case_id = %s
                ORDER BY c1.label_no, c2.label_no, r.profile
                """,
                (case_id,),
            )
            rows = cur.fetchall()
    return {"status": "current" if rows else "not_computed", "routes": rows}


@app.post("/api/cases/{case_id}/routes/recompute")
def recompute_routes(case_id: UUID, user: str = Depends(auth.require_user)):
    return {
        "status": "not_configured",
        "detail": "OSRM routing is not configured yet.",
    }


@app.get("/api/videos/{video_id}/frames")
def get_video_frames(video_id: UUID, user: str = Depends(auth.require_user)):
    with db.get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT * FROM video WHERE id = %s", (video_id,))
            video = cur.fetchone()
            if not video:
                raise HTTPException(status_code=404, detail="Video not found")

    sample_fps_used = video["sample_fps_used"]
    if video["status"] != "done" or not sample_fps_used:
        return {
            "frame_indices": [],
            "fps": video["fps"],
            "sample_fps_used": sample_fps_used,
            "start_time": video["start_time"],
            "status": video["status"],
        }

    step = max(1, round(float(video["fps"]) / float(sample_fps_used)))
    frame_indices = list(range(0, int(video["n_frames"]), step))
    return {
        "frame_indices": frame_indices,
        "fps": video["fps"],
        "sample_fps_used": sample_fps_used,
        "start_time": video["start_time"],
        "status": video["status"],
    }


@app.get("/api/videos/{video_id}/frame/{frame_idx}.jpg")
def get_video_frame_jpg(video_id: UUID, frame_idx: int, user: str = Depends(auth.require_user)):
    with db.get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT file_path FROM video WHERE id = %s", (video_id,))
            video = cur.fetchone()
            if not video:
                raise HTTPException(status_code=404, detail="Video not found")

    cap = cv2.VideoCapture(video["file_path"])
    try:
        if not cap.isOpened():
            raise HTTPException(status_code=500, detail="Could not open video file")
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, frame = cap.read()
        if not ok or frame is None:
            raise HTTPException(status_code=404, detail=f"Frame {frame_idx} not found")
        ok_enc, buf = cv2.imencode(".jpg", frame)
        if not ok_enc:
            raise HTTPException(status_code=500, detail="Failed to encode frame as JPEG")
        return Response(content=buf.tobytes(), media_type="image/jpeg")
    finally:
        cap.release()


@app.get("/api/videos/{video_id}/detections")
def get_video_detections(video_id: UUID, frame_idx: int, user: str = Depends(auth.require_user)):
    with db.get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT d.id, d.tracklet_id, d.frame_idx, d.ts, d.x1, d.y1, d.x2, d.y2,
                       d.det_class, d.det_conf, d.track_key,
                       tc.rank AS crop_rank, tc.quality AS crop_quality
                FROM detection d
                LEFT JOIN tracklet_crop tc ON tc.detection_id = d.id
                WHERE d.video_id = %s AND d.frame_idx = %s
                ORDER BY d.det_conf DESC
                """,
                (video_id, frame_idx),
            )
            return cur.fetchall()


@app.get("/api/detections/{detection_id}")
def get_detection_detail(detection_id: int, user: str = Depends(auth.require_user)):
    with db.get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT * FROM detection WHERE id = %s", (detection_id,))
            det = cur.fetchone()
            if not det:
                raise HTTPException(status_code=404, detail="Detection not found")

            tracklet = None
            crops_list = []
            attrs_list = []
            embedding_model = None
            if det["tracklet_id"]:
                cur.execute("SELECT * FROM tracklet WHERE id = %s", (det["tracklet_id"],))
                tracklet = cur.fetchone()
                cur.execute(
                    """
                    SELECT id, detection_id, rank, crop_path, sharpness, area_px, quality
                    FROM tracklet_crop
                    WHERE tracklet_id = %s
                    ORDER BY rank ASC
                    """,
                    (det["tracklet_id"],),
                )
                crops_list = cur.fetchall()
                cur.execute(
                    """
                    SELECT key, value, confidence, model_version
                    FROM attribute
                    WHERE tracklet_id = %s
                    ORDER BY id ASC
                    """,
                    (det["tracklet_id"],),
                )
                attrs_list = cur.fetchall()
                cur.execute(
                    "SELECT model_version FROM embedding WHERE tracklet_id = %s LIMIT 1",
                    (det["tracklet_id"],),
                )
                emb_row = cur.fetchone()
                embedding_model = emb_row["model_version"] if emb_row else None
            return {
                "detection": det,
                "tracklet": tracklet,
                "crops": crops_list,
                "attributes": attrs_list,
                "embedding_model": embedding_model,
            }


@app.get("/media/{relative_path:path}")
def serve_media(relative_path: str, user: str = Depends(auth.require_user)):
    base = config.DATA_DIR.resolve()
    target = (base / relative_path).resolve()
    if not target.is_relative_to(base) or not target.is_file():
        raise HTTPException(status_code=404, detail="Media file not found")
    return FileResponse(target)


app.mount("/", StaticFiles(directory=str(config.FRONTEND_DIR), html=True), name="frontend")

