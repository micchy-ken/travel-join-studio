from __future__ import annotations

import hashlib
import json
import mimetypes
import os
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.ffmpeg_engine import (
    AUDIO_EXTENSIONS,
    VIDEO_EXTENSIONS,
    ExportRequest,
    SegmentRequest,
    determine_base_spec,
    generate_thumbnail,
    is_clip_compatible,
    natural_sort_key,
    probe_media,
    run_export_pipeline,
)

MEDIA_ROOT = Path(os.environ.get("MEDIA_ROOT", "/media/videos")).resolve()
BGM_ROOT = Path(os.environ.get("BGM_ROOT", "/media/bgm")).resolve()
OUTPUT_ROOT = Path(os.environ.get("OUTPUT_ROOT", "/media/output")).resolve()
CACHE_ROOT = Path(os.environ.get("CACHE_ROOT", "/tmp/travel_join_cache")).resolve()

STATIC_DIR = Path(__file__).resolve().parent / "static"
PROJECT_STATE_FILENAME = "_travel_join_project.json"

for d in (MEDIA_ROOT, BGM_ROOT, OUTPUT_ROOT, CACHE_ROOT):
    d.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="Travel Join Studio", version="1.0.0")

# In-memory caches & job registry
_probe_cache: dict[str, tuple[float, int, dict]] = {}
_probe_lock = threading.Lock()
_jobs: dict[str, dict[str, Any]] = {}
_jobs_lock = threading.Lock()
_executor = ThreadPoolExecutor(max_workers=2)


def _safe_resolve(root: Path, rel_path: str) -> Path:
    rel = (rel_path or ".").strip().lstrip("/\\")
    if rel in ("", "."):
        return root
    candidate = (root / rel).resolve()
    if not candidate.is_relative_to(root):
        raise HTTPException(status_code=400, detail="不正なパスです。")
    return candidate


def _probe_cached(file_path: Path) -> dict:
    st = file_path.stat()
    key = str(file_path.resolve())
    with _probe_lock:
        hit = _probe_cache.get(key)
        if hit and hit[0] == st.st_mtime and hit[1] == st.st_size:
            return hit[2]
    meta = probe_media(file_path)
    with _probe_lock:
        _probe_cache[key] = (st.st_mtime, st.st_size, meta)
    return meta


def _list_video_files(folder_path: Path) -> list[Path]:
    if not folder_path.exists() or not folder_path.is_dir():
        return []
    files = [
        p
        for p in folder_path.iterdir()
        if p.is_file()
        and not p.name.startswith(".")
        and not p.name.startswith("_")
        and p.suffix.lower() in VIDEO_EXTENSIONS
    ]
    files.sort(key=lambda p: natural_sort_key(p.name))
    return files


def _stream_file_range(file_path: Path, request: Request, default_mime: str = "application/octet-stream"):
    if not file_path.exists() or not file_path.is_file():
        raise HTTPException(status_code=404, detail="ファイルが見つかりません。")

    file_size = file_path.stat().st_size
    mime_type, _ = mimetypes.guess_type(str(file_path))
    content_type = mime_type or default_mime
    range_header = request.headers.get("range")

    if not range_header:
        return FileResponse(file_path, media_type=content_type)

    try:
        range_val = range_header.strip().lower().replace("bytes=", "")
        start_s, end_s = range_val.split("-", 1)
        start = int(start_s) if start_s else 0
        end = int(end_s) if end_s else min(start + 2 * 1024 * 1024 - 1, file_size - 1)
        end = min(end, file_size - 1)
        if start > end or start >= file_size:
            raise HTTPException(status_code=416, detail="Requested range not satisfiable")
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid Range header")

    chunk_size = end - start + 1

    def iter_file():
        with open(file_path, "rb") as f:
            f.seek(start)
            remaining = chunk_size
            while remaining > 0:
                data = f.read(min(262144, remaining))
                if not data:
                    break
                remaining -= len(data)
                yield data

    headers = {
        "Content-Range": f"bytes {start}-{end}/{file_size}",
        "Accept-Ranges": "bytes",
        "Content-Length": str(chunk_size),
    }
    return StreamingResponse(iter_file(), status_code=206, headers=headers, media_type=content_type)


class SegmentItemPayload(BaseModel):
    uid: str
    filename: str
    excluded: bool = False
    in_sec: float = 0.0
    out_sec: float = 0.0
    trim_mode: str = "copy"  # "copy" | "exact"
    note: str = ""


class ProjectStatePayload(BaseModel):
    folder: str = "."
    segments: list[SegmentItemPayload]
    audio_mode: str = "mix"  # "orig_only" | "mix" | "bgm_only"
    bgm_name: Optional[str] = None
    orig_volume: float = 1.0
    bgm_volume: float = 0.25
    bgm_loop: bool = True
    fade_in_sec: float = 0.5
    fade_out_sec: float = 3.0
    vertical_fill: str = "black"
    output_filename: str = ""


class ExportPayload(BaseModel):
    folder: str = "."
    segments: list[SegmentItemPayload]
    audio_mode: str = "mix"
    bgm_name: Optional[str] = None
    orig_volume: float = Field(default=1.0, ge=0.0, le=3.0)
    bgm_volume: float = Field(default=0.25, ge=0.0, le=2.0)
    bgm_loop: bool = True
    fade_in_sec: float = Field(default=0.5, ge=0.0, le=10.0)
    fade_out_sec: float = Field(default=3.0, ge=0.0, le=15.0)
    vertical_fill: str = "black"
    output_filename: str = "youtube_joined.mp4"


@app.get("/", response_class=HTMLResponse)
def serve_index():
    index_file = STATIC_DIR / "index.html"
    if not index_file.exists():
        return HTMLResponse("<h1>UIが見つかりません</h1>", status_code=500)
    return HTMLResponse(index_file.read_text(encoding="utf-8"))


@app.get("/api/folders")
def list_folders():
    """Return available folders under MEDIA_ROOT containing video files."""
    folders = []

    root_videos = _list_video_files(MEDIA_ROOT)
    if root_videos:
        folders.append({"path": ".", "label": "ルートフォルダ（マウント直下）", "video_count": len(root_videos)})

    # Scan up to depth 2 for convenience
    for child in sorted(MEDIA_ROOT.iterdir(), key=lambda p: natural_sort_key(p.name)):
        if not child.is_dir() or child.name.startswith(".") or child.name.startswith("_"):
            continue
        vids = _list_video_files(child)
        if vids:
            rel = child.relative_to(MEDIA_ROOT).as_posix()
            folders.append({"path": rel, "label": rel, "video_count": len(vids)})
        for grandchild in sorted(child.iterdir(), key=lambda p: natural_sort_key(p.name)):
            if not grandchild.is_dir() or grandchild.name.startswith(".") or grandchild.name.startswith("_"):
                continue
            gvids = _list_video_files(grandchild)
            if gvids:
                rel = grandchild.relative_to(MEDIA_ROOT).as_posix()
                folders.append({"path": rel, "label": rel, "video_count": len(gvids)})

    if not folders:
        folders.append({"path": ".", "label": "ルートフォルダ（動画なし）", "video_count": 0})

    return {
        "media_root": str(MEDIA_ROOT),
        "bgm_root": str(BGM_ROOT),
        "output_root": str(OUTPUT_ROOT),
        "folders": folders,
    }


@app.get("/api/folders/clips")
def get_folder_clips(folder: str = Query(".")):
    """
    Scan all sequential clips in the folder, probe metadata, determine base lossless spec,
    and merge with any saved _travel_join_project.json state.
    """
    folder_path = _safe_resolve(MEDIA_ROOT, folder)
    if not folder_path.exists() or not folder_path.is_dir():
        raise HTTPException(status_code=404, detail="フォルダが見つかりません。")

    video_files = _list_video_files(folder_path)
    clips_meta = []
    for vf in video_files:
        try:
            meta = _probe_cached(vf)
            clips_meta.append(meta)
        except Exception as e:
            clips_meta.append(
                {
                    "name": vf.name,
                    "size_bytes": vf.stat().st_size,
                    "duration": 0.0,
                    "has_video": False,
                    "has_audio": False,
                    "video_codec": "",
                    "width": 0,
                    "height": 0,
                    "fps": 0.0,
                    "pix_fmt": "",
                    "rotation": 0,
                    "error": str(e),
                }
            )

    base_spec = determine_base_spec(clips_meta)
    meta_by_name = {}
    for m in clips_meta:
        compat, reasons = is_clip_compatible(m, base_spec)
        m_enriched = {
            **m,
            "compatible": compat,
            "mismatch_reasons": reasons,
        }
        meta_by_name[m["name"]] = m_enriched

    # Build default sequential timeline (seg001, seg002, ...)
    default_segments = [
        {
            "uid": f"seg_{idx + 1}",
            "filename": m["name"],
            "excluded": False,
            "in_sec": 0.0,
            "out_sec": m["duration"],
            "trim_mode": "copy",
            "note": "",
        }
        for idx, m in enumerate(clips_meta)
    ]

    saved_state = None
    state_file = folder_path / PROJECT_STATE_FILENAME
    if state_file.exists():
        try:
            saved_state = json.loads(state_file.read_text(encoding="utf-8"))
            # Filter out segments whose source files no longer exist, and append any newly added files
            valid_saved = [s for s in saved_state.get("segments", []) if s.get("filename") in meta_by_name]
            existing_files = {s["filename"] for s in valid_saved}
            for m in clips_meta:
                if m["name"] not in existing_files:
                    valid_saved.append(
                        {
                            "uid": f"seg_new_{uuid.uuid4().hex[:6]}",
                            "filename": m["name"],
                            "excluded": False,
                            "in_sec": 0.0,
                            "out_sec": m["duration"],
                            "trim_mode": "copy",
                            "note": "",
                        }
                    )
            saved_state["segments"] = valid_saved
        except Exception:
            saved_state = None

    return {
        "folder": folder,
        "base_spec": base_spec,
        "files": list(meta_by_name.values()),
        "segments": saved_state["segments"] if saved_state else default_segments,
        "saved_settings": {
            "audio_mode": saved_state.get("audio_mode", "mix") if saved_state else "mix",
            "bgm_name": saved_state.get("bgm_name") if saved_state else None,
            "orig_volume": saved_state.get("orig_volume", 1.0) if saved_state else 1.0,
            "bgm_volume": saved_state.get("bgm_volume", 0.25) if saved_state else 0.25,
            "bgm_loop": saved_state.get("bgm_loop", True) if saved_state else True,
            "fade_in_sec": saved_state.get("fade_in_sec", 0.5) if saved_state else 0.5,
            "fade_out_sec": saved_state.get("fade_out_sec", 3.0) if saved_state else 3.0,
            "vertical_fill": saved_state.get("vertical_fill", "black") if saved_state else "black",
            "output_filename": saved_state.get("output_filename", "") if saved_state else "",
        },
        "has_saved_project": saved_state is not None,
    }


@app.post("/api/project/save")
def save_project(payload: ProjectStatePayload):
    folder_path = _safe_resolve(MEDIA_ROOT, payload.folder)
    if not folder_path.exists() or not folder_path.is_dir():
        raise HTTPException(status_code=404, detail="フォルダが見つかりません。")
    state_file = folder_path / PROJECT_STATE_FILENAME
    state_file.write_text(
        json.dumps(payload.model_dump(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return {"ok": True, "saved_to": str(state_file)}


@app.delete("/api/project/reset")
def reset_project(folder: str = Query(".")):
    folder_path = _safe_resolve(MEDIA_ROOT, folder)
    state_file = folder_path / PROJECT_STATE_FILENAME
    if state_file.exists():
        state_file.unlink()
    return {"ok": True}


@app.get("/api/media/stream")
def stream_video(request: Request, folder: str = Query("."), name: str = Query(...)):
    folder_path = _safe_resolve(MEDIA_ROOT, folder)
    video_path = _safe_resolve(folder_path, name)
    return _stream_file_range(video_path, request, default_mime="video/mp4")


@app.get("/api/media/thumb")
def get_thumbnail(folder: str = Query("."), name: str = Query(...)):
    folder_path = _safe_resolve(MEDIA_ROOT, folder)
    video_path = _safe_resolve(folder_path, name)
    if not video_path.exists():
        raise HTTPException(status_code=404, detail="動画が見つかりません。")
    digest = hashlib.sha1(str(video_path).encode("utf-8")).hexdigest()[:16]
    thumb_path = CACHE_ROOT / "thumbs" / f"{digest}.jpg"
    generate_thumbnail(video_path, thumb_path)
    if not thumb_path.exists():
        raise HTTPException(status_code=500, detail="サムネイル生成に失敗しました。")
    return FileResponse(thumb_path, media_type="image/jpeg")


@app.get("/api/bgm")
def list_bgm(folder: str = Query(".")):
    """List BGM files from BGM_ROOT and optionally audio files inside the selected video folder."""
    items = []
    seen = set()

    def collect(dir_path: Path, prefix: str = ""):
        if not dir_path.exists() or not dir_path.is_dir():
            return
        for p in sorted(dir_path.iterdir(), key=lambda x: natural_sort_key(x.name)):
            if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in AUDIO_EXTENSIONS:
                key = f"{prefix}{p.name}"
                if key in seen:
                    continue
                seen.add(key)
                try:
                    meta = _probe_cached(p)
                    dur = meta.get("duration", 0.0)
                except Exception:
                    dur = 0.0
                items.append(
                    {
                        "id": key,
                        "name": p.name,
                        "source": "folder" if prefix else "bgm",
                        "duration": dur,
                        "size_bytes": p.stat().st_size,
                    }
                )

    collect(BGM_ROOT, prefix="")
    try:
        folder_path = _safe_resolve(MEDIA_ROOT, folder)
        if folder_path != BGM_ROOT:
            collect(folder_path, prefix="folder:")
    except HTTPException:
        pass

    return {"bgm_files": items}


def _resolve_bgm_path(bgm_id: Optional[str], folder: str) -> Optional[Path]:
    if not bgm_id:
        return None
    if bgm_id.startswith("folder:"):
        fname = bgm_id[len("folder:") :]
        folder_path = _safe_resolve(MEDIA_ROOT, folder)
        return _safe_resolve(folder_path, fname)
    return _safe_resolve(BGM_ROOT, bgm_id)


@app.post("/api/bgm/upload")
async def upload_bgm(file: UploadFile = File(...)):
    if not file.filename:
        raise HTTPException(status_code=400, detail="ファイル名が空です。")
    ext = Path(file.filename).suffix.lower()
    if ext not in AUDIO_EXTENSIONS:
        raise HTTPException(status_code=400, detail=f"対応していない音声形式です: {ext}")
    safe_name = Path(file.filename).name
    dest = _safe_resolve(BGM_ROOT, safe_name)
    content = await file.read()
    dest.write_bytes(content)
    return {"ok": True, "id": safe_name, "name": safe_name}


@app.get("/api/bgm/stream")
def stream_bgm(request: Request, id: str = Query(...), folder: str = Query(".")):
    bgm_path = _resolve_bgm_path(id, folder)
    if not bgm_path or not bgm_path.exists():
        raise HTTPException(status_code=404, detail="BGMが見つかりません。")
    return _stream_file_range(bgm_path, request, default_mime="audio/mpeg")


def _run_export_job(job_id: str, export_req: ExportRequest):
    def on_progress(pct: int, msg: str):
        with _jobs_lock:
            if job_id in _jobs:
                _jobs[job_id]["progress"] = pct
                _jobs[job_id]["message"] = msg

    try:
        with _jobs_lock:
            _jobs[job_id]["status"] = "running"
        result = run_export_pipeline(export_req, progress_cb=on_progress)
        with _jobs_lock:
            _jobs[job_id]["status"] = "done"
            _jobs[job_id]["progress"] = 100
            _jobs[job_id]["message"] = "書き出しが完了しました！"
            _jobs[job_id]["result"] = result
            _jobs[job_id]["finished_at"] = time.time()
    except Exception as exc:
        with _jobs_lock:
            _jobs[job_id]["status"] = "error"
            _jobs[job_id]["error"] = str(exc)
            _jobs[job_id]["message"] = f"エラーが発生しました: {exc}"
            _jobs[job_id]["finished_at"] = time.time()


@app.post("/api/export")
def start_export(payload: ExportPayload):
    folder_path = _safe_resolve(MEDIA_ROOT, payload.folder)
    if not folder_path.exists() or not folder_path.is_dir():
        raise HTTPException(status_code=404, detail="フォルダが見つかりません。")

    active_items = [s for s in payload.segments if not s.excluded]
    if not active_items:
        raise HTTPException(status_code=400, detail="書き出し対象のクリップが1つも残っていません。")

    seg_reqs: list[SegmentRequest] = []
    for item in active_items:
        vp = _safe_resolve(folder_path, item.filename)
        if not vp.exists():
            raise HTTPException(status_code=404, detail=f"動画が見つかりません: {item.filename}")
        meta = _probe_cached(vp)
        in_sec = max(0.0, float(item.in_sec))
        out_sec = float(item.out_sec) if item.out_sec > in_sec else float(meta.get("duration") or 0.0)
        seg_reqs.append(
            SegmentRequest(
                file_path=vp,
                in_sec=in_sec,
                out_sec=out_sec,
                trim_mode="exact" if item.trim_mode == "exact" else "copy",
                meta=meta,
            )
        )

    bgm_path = None
    if payload.audio_mode in ("mix", "bgm_only"):
        bgm_path = _resolve_bgm_path(payload.bgm_name, payload.folder)
        if not bgm_path or not bgm_path.exists():
            raise HTTPException(status_code=400, detail="BGMファイルを選択してください。")

    raw_out = Path(payload.output_filename.strip() or "youtube_joined.mp4").name
    if not raw_out.lower().endswith(".mp4"):
        raw_out += ".mp4"
    output_path = _safe_resolve(OUTPUT_ROOT, raw_out)

    job_id = uuid.uuid4().hex[:12]
    with _jobs_lock:
        _jobs[job_id] = {
            "job_id": job_id,
            "status": "queued",
            "progress": 0,
            "message": "ジョブを準備しています...",
            "output_filename": raw_out,
            "started_at": time.time(),
            "result": None,
            "error": None,
        }

    req = ExportRequest(
        segments=seg_reqs,
        output_path=output_path,
        audio_mode=payload.audio_mode,
        bgm_path=bgm_path,
        orig_volume=payload.orig_volume,
        bgm_volume=payload.bgm_volume,
        bgm_loop=payload.bgm_loop,
        fade_in_sec=payload.fade_in_sec,
        fade_out_sec=payload.fade_out_sec,
        vertical_fill="blur" if payload.vertical_fill == "blur" else "black",
    )
    _executor.submit(_run_export_job, job_id, req)
    return {"job_id": job_id, "output_filename": raw_out}


@app.get("/api/export/{job_id}")
def get_export_status(job_id: str):
    with _jobs_lock:
        job = _jobs.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="ジョブが見つかりません。")
        return dict(job)


@app.get("/api/outputs")
def list_outputs():
    items = []
    if OUTPUT_ROOT.exists():
        files = sorted(
            [p for p in OUTPUT_ROOT.iterdir() if p.is_file() and p.suffix.lower() == ".mp4"],
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for p in files[:30]:
            st = p.stat()
            try:
                dur = _probe_cached(p).get("duration", 0.0)
            except Exception:
                dur = 0.0
            items.append(
                {
                    "name": p.name,
                    "size_bytes": st.st_size,
                    "duration": dur,
                    "mtime": st.st_mtime,
                }
            )
    return {"outputs": items}


@app.get("/api/outputs/download/{filename}")
def download_output(filename: str):
    target = _safe_resolve(OUTPUT_ROOT, Path(filename).name)
    if not target.exists():
        raise HTTPException(status_code=404, detail="出力ファイルが見つかりません。")
    return FileResponse(target, media_type="video/mp4", filename=target.name)


if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
