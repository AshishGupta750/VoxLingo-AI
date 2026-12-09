import asyncio
import json
from pathlib import Path
import shutil
import time
from typing import Dict, List, Optional, Set
import librosa
from fastapi import APIRouter, BackgroundTasks, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from pydantic import BaseModel
from loguru import logger

from backend.config import settings
from backend.database.db import get_connection, get_voice_profile, init_db, list_voice_profiles
from backend.services.audio_capture import MicrophoneCaptureService
from backend.services.real_time_pipeline import RealTimeTranslationPipeline
from backend.services.video_dubbing import DUB_JOBS, MovieVideoDubbingService

router = APIRouter()

pipeline: Optional[RealTimeTranslationPipeline] = None
dubbing_service: Optional[MovieVideoDubbingService] = None
active_websockets: Set[WebSocket] = set()


async def broadcast_ws_event(payload: Dict) -> None:
    if not active_websockets:
        return
    dead: List[WebSocket] = []
    msg = json.dumps(payload, ensure_ascii=False)
    for ws in list(active_websockets):
        try:
            await ws.send_text(msg)
        except Exception:
            dead.append(ws)
    for ws in dead:
        active_websockets.discard(ws)


def initialize_services(loop: asyncio.AbstractEventLoop) -> None:
    global pipeline, dubbing_service
    init_db()
    if pipeline is None:
        pipeline = RealTimeTranslationPipeline()
        pipeline.set_event_callback(broadcast_ws_event, loop=loop)
    if dubbing_service is None:
        dubbing_service = MovieVideoDubbingService(
            asr=pipeline.asr,
            translator=pipeline.translator,
            emotion_detector=pipeline.emotion_detector,
            profile_service=pipeline.profile_service,
            tts=pipeline.tts,
        )


class LiveConfigRequest(BaseModel):
    source_lang: Optional[str] = None
    target_lang: Optional[str] = None
    mode: Optional[str] = None
    voice_mode: Optional[str] = None
    profile_id: Optional[str] = None
    play_locally: Optional[bool] = None
    using_headphones: Optional[bool] = None
    mic_device_index: Optional[int] = None


@router.get("/health")
def health_check():
    return {
        "status": "ok",
        "app": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "device": settings.DEVICE,
        "languages": settings.SUPPORTED_LANGUAGES,
    }


@router.get("/dashboard/stats")
def get_dashboard_stats():
    init_db()
    with get_connection() as conn:
        total_turns = conn.execute("SELECT COUNT(*) FROM translation_sessions").fetchone()[0]
        avg_lat = conn.execute("SELECT AVG(latency_ms) FROM translation_sessions").fetchone()[0]
        recent_rows = conn.execute(
            "SELECT * FROM translation_sessions ORDER BY id DESC LIMIT 25"
        ).fetchall()
        emo_dist_rows = conn.execute(
            "SELECT detected_emotion, COUNT(*) as cnt FROM translation_sessions GROUP BY detected_emotion"
        ).fetchall()

    return {
        "total_sessions": int(total_turns or 0),
        "avg_latency_ms": round(float(avg_lat or 0.0), 1),
        "live_status": pipeline.latest_status if pipeline else {},
        "emotion_distribution": {r["detected_emotion"]: r["cnt"] for r in emo_dist_rows},
        "recent_turns": [dict(r) for r in recent_rows],
    }


@router.get("/devices")
def get_audio_devices():
    return {"input_devices": MicrophoneCaptureService.list_input_devices()}


@router.post("/live/configure")
def configure_live_session(req: LiveConfigRequest):
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Pipeline not initialized")
    updated = pipeline.configure(**req.model_dump(exclude_none=True))
    return {"status": "configured", "live_status": updated}


@router.post("/live/start")
def start_live_session():
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Pipeline not initialized")
    pipeline.start()
    return {"status": "started", "live_status": pipeline.latest_status}


@router.post("/live/stop")
def stop_live_session():
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Pipeline not initialized")
    pipeline.stop()
    return {"status": "stopped", "live_status": pipeline.latest_status}


@router.post("/live/interrupt")
def interrupt_live_playback():
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Pipeline not initialized")
    pipeline.interrupt_playback()
    return {"status": "interrupted"}


@router.get("/voice-profiles")
def api_list_voice_profiles():
    return {"profiles": list_voice_profiles()}


@router.post("/voice-profiles/enroll")
async def api_enroll_voice_profile(
    speaker_name: str = Form(...),
    gender: str = Form("male"),
    primary_language: str = Form("en"),
    consent_verified: bool = Form(...),
    consent_note: str = Form(...),
    audio_file: UploadFile = File(...),
):
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Pipeline not initialized")
    if not consent_verified:
        raise HTTPException(status_code=403, detail="Explicit speaker consent is mandatory.")

    temp_upload = settings.OUTPUTS_DIR / f"upload_{audio_file.filename}"
    with open(temp_upload, "wb") as f:
        shutil.copyfileobj(audio_file.file, f)

    try:
        wav, sr = librosa.load(str(temp_upload), sr=16000, mono=True)
        record = pipeline.profile_service.enroll_voice_profile(
            speaker_name=speaker_name,
            audio=wav,
            sample_rate=sr,
            consent_verified=consent_verified,
            consent_note=consent_note,
            gender=gender,
            primary_language=primary_language,
        )
        return {"status": "enrolled", "profile": record}
    except PermissionError as pe:
        raise HTTPException(status_code=403, detail=str(pe))
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    finally:
        if temp_upload.exists():
            temp_upload.unlink()


@router.post("/voice-profiles/{profile_id}/preview")
def api_preview_voice_profile(
    profile_id: str,
    text: str = Form("Hello! This is a preview of my authorized voice profile in VoxLingo AI."),
    language: str = Form("en"),
    emotion: str = Form("happy"),
):
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Pipeline not initialized")
    prof = get_voice_profile(profile_id)
    if not prof:
        raise HTTPException(status_code=404, detail="Voice profile not found")

    preview_path = settings.OUTPUTS_DIR / f"preview_{profile_id}_{language}.wav"
    res = pipeline.tts.synthesize(
        text=text,
        language=language,
        emotion=emotion,
        voice_profile=prof,
        save_path=preview_path,
    )
    return {
        "preview_url": f"/api/outputs/{preview_path.name}",
        "speaker_similarity": res.speaker_similarity,
        "latency_ms": res.inference_time_ms,
    }


@router.delete("/voice-profiles/{profile_id}")
def api_delete_voice_profile(profile_id: str):
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Pipeline not initialized")
    deleted = pipeline.profile_service.remove_profile(profile_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Profile not found")
    return {"status": "deleted", "profile_id": profile_id}


def _run_dub_background(
    job_id: str,
    saved_input: Path,
    target_lang: str,
    src_arg: Optional[str],
    spk_map: Dict[str, str],
) -> None:
    try:
        dubbing_service.dub_video(
            input_media_path=saved_input,
            target_lang=target_lang,
            source_lang=src_arg,
            speaker_profile_map=spk_map,
            job_id=job_id,
        )
    except Exception as exc:
        logger.error(f"Background dubbing failed for {job_id}: {exc}")


@router.post("/dubbing/start")
async def api_start_dub_video(
    background_tasks: BackgroundTasks,
    media_file: UploadFile = File(...),
    target_lang: str = Form("hi"),
    source_lang: str = Form("auto"),
    speaker_profile_map_json: str = Form("{}"),
):
    if dubbing_service is None:
        raise HTTPException(status_code=503, detail="Dubbing service not initialized")

    upload_dir = settings.OUTPUTS_DIR / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)
    saved_input = upload_dir / media_file.filename
    with open(saved_input, "wb") as f:
        shutil.copyfileobj(media_file.file, f)

    job_id = f"dub_{int(time.time() * 1000)}"
    spk_map = json.loads(speaker_profile_map_json) if speaker_profile_map_json.strip() else {}
    src_arg = None if source_lang == "auto" else source_lang

    DUB_JOBS[job_id] = {
        "job_id": job_id,
        "status": "processing",
        "progress_pct": 2,
        "stage": "Queued video for neural dubbing...",
        "report": None,
        "error": None,
    }
    background_tasks.add_task(_run_dub_background, job_id, saved_input, target_lang, src_arg, spk_map)
    return {"job_id": job_id, "status": "processing", "progress_pct": 2}


@router.get("/dubbing/status/{job_id}")
def api_get_dub_status(job_id: str):
    job = DUB_JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Dubbing job not found")
    return job


@router.get("/outputs/{filename}")
def serve_output_file(filename: str):
    target = settings.OUTPUTS_DIR / filename
    if not target.exists():
        raise HTTPException(status_code=404, detail="Output file not found")
    return FileResponse(str(target))


@router.websocket("/ws/live")
async def live_translation_websocket(websocket: WebSocket):
    await websocket.accept()
    active_websockets.add(websocket)
    if pipeline:
        await websocket.send_text(json.dumps({"type": "status", **pipeline.latest_status}))
    try:
        while True:
            raw = await websocket.receive_text()
            cmd = json.loads(raw)
            action = cmd.get("action")
            if action == "start" and pipeline:
                pipeline.start()
            elif action == "stop" and pipeline:
                pipeline.stop()
            elif action == "interrupt" and pipeline:
                pipeline.interrupt_playback()
            elif action == "configure" and pipeline:
                pipeline.configure(**cmd.get("params", {}))
    except WebSocketDisconnect:
        active_websockets.discard(websocket)
