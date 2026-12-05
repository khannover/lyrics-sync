import json
import shutil
import uuid
import logging
import asyncio
import time
import re
import subprocess
import os
from pathlib import Path
from io import BytesIO
from zipfile import ZipFile
from contextlib import asynccontextmanager
from urllib.parse import quote, urlparse

from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from starlette.background import BackgroundTask
from mutagen import MutagenError
from mutagen.mp3 import MP3, HeaderNotFoundError

from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded
from slowapi.middleware import SlowAPIMiddleware

from app.alignment import (
    AlignmentResult,
    TextTranscriptionResult,
    align_lyrics_to_audio,
    is_placeholder_lyrics,
    transcribe_audio_to_text,
    transcribe_audio_with_metadata,
)
from app.async_jobs import (
    create_job,
    get_job,
    ack_job,
    cleanup_protected_names,
    prune_jobs,
    queue_stats,
    start_worker,
    stop_worker,
)
from app.sylt_writer import write_sylt_tag, write_lrc_file
from app.lyrics_tag_reader import extract_lyrics_from_mp3, strip_style_preamble
from app.audio_analyzer import analyze_audio_profile
from app.content_filter import evaluate_content_rating

logger = logging.getLogger(__name__)

WORK_DIR = Path("/tmp/lyric-sync")
WORK_DIR.mkdir(parents=True, exist_ok=True)
CLEANUP_INTERVAL_SECONDS = 600
MAX_TEMP_AGE_SECONDS = 3600

def _get_client_ip(request: Request) -> str:
    forwarded_for = request.headers.get("x-forwarded-for")
    if forwarded_for:
        return forwarded_for.split(",", 1)[0].strip()

    return get_remote_address(request)


def _normalize_callback_url(callback_url: str) -> str:
    url = (callback_url or "").strip()
    if not url:
        raise HTTPException(status_code=400, detail="callback_url is required.")
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise HTTPException(
            status_code=400,
            detail="callback_url must be a valid http or https URL.",
        )
    return url


def _verify_internal_token(request: Request) -> None:
    expected = os.environ.get("LYRIC_SYNC_CALLBACK_SECRET", "").strip()
    if expected and request.headers.get("X-Lyrics-Sync-Token", "") != expected:
        raise HTTPException(status_code=401, detail="Invalid lyrics-sync token")


limiter = Limiter(key_func=_get_client_ip)
MAX_CONCURRENT_JOBS = max(1, int(os.environ.get("MAX_CONCURRENT_JOBS", "1")))
semaphore = asyncio.Semaphore(MAX_CONCURRENT_JOBS)
waiting_jobs = 0
alignment_active = 0
active_job_ids: set[str] = set()
SYNC_RATE_LIMIT = os.environ.get("SYNC_RATE_LIMIT", "60/hour")
SYNC_MP3_ONLY_RATE_LIMIT = os.environ.get("SYNC_MP3_ONLY_RATE_LIMIT", SYNC_RATE_LIMIT)
# Async job enqueue is cheap (queues work) and idempotent by track_id — allow large libraries.
SYNC_JOBS_RATE_LIMIT = os.environ.get("SYNC_JOBS_RATE_LIMIT", "1000/hour")
# Audio profile extraction (metadata, acoustic features, ONNX genre) is lightweight (~1s) — allow large batch ingestion.
AUDIO_ANALYZE_RATE_LIMIT = os.environ.get("AUDIO_ANALYZE_RATE_LIMIT", "50000/hour")


def _configure_logging() -> None:
    level_name = os.environ.get("LOG_LEVEL", "INFO").upper()
    level = getattr(logging, level_name, logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        force=True,
    )


def _job_log(job_id: str, event: str, **fields) -> None:
    parts = [f"[sync] job={job_id}", event]
    for key, value in fields.items():
        parts.append(f"{key}={value}")
    logger.info(" ".join(parts))


def _register_job(job_id: str) -> None:
    active_job_ids.add(job_id)


def _unregister_job(job_id: str) -> None:
    active_job_ids.discard(job_id)


def _touch_job_dir(job_dir: Path) -> None:
    try:
        os.utime(job_dir, None)
    except OSError:
        pass


def _assert_audio_ready(job_id: str, mp3_path: Path, job_dir: Path) -> None:
    if mp3_path.exists():
        return

    try:
        listing = ", ".join(sorted(p.name for p in job_dir.iterdir()))
    except OSError as exc:
        listing = f"<unreadable: {exc}>"

    raise FileNotFoundError(
        f"Input audio file not found before alignment: {mp3_path} "
        f"(job_dir listing: {listing or 'empty'})"
    )


async def _run_alignment(
    job_id: str,
    mp3_path: Path,
    lyrics_text: str,
    job_dir: Path,
    timestamp_mode: str = "line",
) -> AlignmentResult:
    global waiting_jobs, alignment_active
    lyrics_text, prompt_found = strip_style_preamble(lyrics_text)
    if prompt_found:
        _job_log(job_id, "stage=stripped_style_prompt", prompt=prompt_found)
    line_count = len([line for line in lyrics_text.splitlines() if line.strip()])
    _job_log(
        job_id,
        "stage=queued",
        file=mp3_path.name,
        lines=line_count,
        waiting=waiting_jobs,
        slots=MAX_CONCURRENT_JOBS,
    )

    waiting_jobs += 1
    started = time.monotonic()
    acquired_slot = False
    try:
        async with semaphore:
            waiting_jobs -= 1
            acquired_slot = True
            alignment_active += 1
            try:
                _touch_job_dir(job_dir)
                _assert_audio_ready(job_id, mp3_path, job_dir)
                mp3_bytes = mp3_path.stat().st_size
                _job_log(
                    job_id,
                    "stage=align_start",
                    file=mp3_path.name,
                    mp3_bytes=mp3_bytes,
                )
                synced = await asyncio.to_thread(
                    align_lyrics_to_audio,
                    str(mp3_path),
                    lyrics_text,
                    job_dir=str(job_dir),
                    job_id=job_id,
                    timestamp_mode=timestamp_mode,
                )
                _job_log(
                    job_id,
                    "stage=align_finished",
                    file=mp3_path.name,
                    elapsed=f"{time.monotonic() - started:.1f}s",
                    lines=len(synced.lines),
                )
                return synced
            finally:
                alignment_active -= 1
    except BaseException as exc:
        if not acquired_slot:
            waiting_jobs = max(0, waiting_jobs - 1)
        if isinstance(exc, Exception):
            _job_log(
                job_id,
                "stage=align_failed",
                file=mp3_path.name,
                elapsed=f"{time.monotonic() - started:.1f}s",
            )
        raise



async def _run_transcription(
    job_id: str,
    mp3_path: Path,
    job_dir: Path,
    *,
    language: str | None = None,
) -> TextTranscriptionResult:
    global waiting_jobs, alignment_active
    _job_log(
        job_id,
        "stage=queued_transcription",
        file=mp3_path.name,
        waiting=waiting_jobs,
        slots=MAX_CONCURRENT_JOBS,
    )

    waiting_jobs += 1
    started = time.monotonic()
    acquired_slot = False
    try:
        async with semaphore:
            waiting_jobs -= 1
            acquired_slot = True
            alignment_active += 1
            try:
                _touch_job_dir(job_dir)
                _assert_audio_ready(job_id, mp3_path, job_dir)
                _job_log(
                    job_id,
                    "stage=transcribe_start",
                    file=mp3_path.name,
                    language_hint=language or "auto",
                )
                result = await asyncio.to_thread(
                    transcribe_audio_with_metadata,
                    str(mp3_path),
                    str(job_dir),
                    job_id=job_id,
                    language=language,
                )
                return result
            finally:
                alignment_active -= 1
    except BaseException as exc:
        if not acquired_slot:
            waiting_jobs = max(0, waiting_jobs - 1)
        if isinstance(exc, Exception):
            _job_log(
                job_id,
                "stage=transcribe_failed",
                file=mp3_path.name,
                elapsed=f"{time.monotonic() - started:.1f}s",
            )
        raise


def _content_disposition_attachment(filename: str) -> str:
    """Build a Content-Disposition value that is safe for non-ASCII filenames."""
    # Header fallback for legacy clients: keep only ASCII printable chars.
    ascii_fallback = re.sub(r"[^\x20-\x7E]", "_", filename).replace('"', "")
    if not ascii_fallback.strip():
        ascii_fallback = "download.zip"

    # RFC 5987 encoding for full UTF-8 filename support.
    utf8_encoded = quote(filename, safe="")
    return f"attachment; filename=\"{ascii_fallback}\"; filename*=UTF-8''{utf8_encoded}"


def _word_level_sylt_entries(alignment: AlignmentResult) -> list[tuple[str, int]]:
    entries: list[tuple[str, int]] = []
    for timing in sorted(alignment.word_timings, key=lambda item: (item.line_index, item.word_index)):
        word = (timing.word or "").strip()
        if word and timing.matched and int(timing.start_ms) >= 0:
            entries.append((word, int(timing.start_ms)))
    return entries


def _build_word_sidecar_payload(alignment: AlignmentResult) -> dict:
    grouped: dict[int, list[dict]] = {}
    for timing in sorted(alignment.word_timings, key=lambda item: (item.line_index, item.word_index)):
        grouped.setdefault(timing.line_index, []).append(
            {
                "word_index": timing.word_index,
                "word": timing.word,
                "start_ms": int(timing.start_ms),
                "end_ms": int(timing.end_ms),
                "matched": bool(timing.matched),
                "confidence": timing.confidence,
            }
        )

    lines = []
    for line_index, (text, start_ms) in enumerate(alignment.lines):
        words = grouped.get(line_index, [])
        line_start = min((word["start_ms"] for word in words), default=int(start_ms))
        lines.append(
            {
                "line_index": line_index,
                "text": text,
                "start_ms": line_start,
                "words": words,
            }
        )

    report = alignment.report or {}
    return {
        "version": 1,
        "timestamp_mode": "word",
        "language": alignment.detected_language or report.get("language") or "unknown",
        "transcription_pass": alignment.transcription_pass,
        "quality": alignment.quality,
        "warnings": list(alignment.warnings),
        "lines": lines,
    }


def _mp3_upload_stem(original_filename: str) -> str:
    """Stem from upload filename (Path treats .mp3/.MP3 suffix case-sensitively on Linux)."""
    return Path(original_filename or "track.mp3").stem or "track"


def _synced_mp3_download_name(original_filename: str) -> str:
    """Derive download filename from upload name (case-insensitive .mp3 suffix)."""
    return f"{_mp3_upload_stem(original_filename)}_synced.mp3"


def _ensure_taggable_mp3(input_path: Path, job_dir: Path) -> Path:
    """
    Return a valid MP3 path that mutagen can tag.

    Some generators/exporters produce files with .mp3 extension that are not
    actual MPEG-frame MP3 streams. In that case we transcode once via ffmpeg.
    """
    try:
        MP3(str(input_path))
        return input_path
    except (HeaderNotFoundError, MutagenError) as exc:
        logger.warning(
            "Input is not a directly taggable MP3 (%s), normalizing via ffmpeg: %s",
            exc,
            input_path.name,
        )

    normalized_path = job_dir / "input_normalized.mp3"
    cmd = [
        "ffmpeg",
        "-y",
        "-i", str(input_path),
        "-vn",
        "-c:a", "libmp3lame",
        "-b:a", "192k",
        str(normalized_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
    if result.returncode != 0 or not normalized_path.exists():
        raise HTTPException(
            status_code=400,
            detail="Uploaded file is not a valid MP3 stream and could not be converted.",
        )

    try:
        MP3(str(normalized_path))
    except Exception:
        raise HTTPException(
            status_code=400,
            detail="Uploaded audio could not be normalized into a valid MP3.",
        )

    return normalized_path


def _cleanup_stale_work_items(
    work_dir: Path,
    *,
    now: float,
    max_age_seconds: float,
    protected_names: set[str],
) -> list[str]:
    """Delete stale temp files and job folders under *work_dir*.

    Returns the basenames that were removed (dirs and files).
    """
    removed: list[str] = []
    if not work_dir.exists():
        return removed

    for item in work_dir.iterdir():
        try:
            mtime = item.stat().st_mtime
        except FileNotFoundError:
            continue

        if (now - mtime) <= max_age_seconds:
            continue

        if item.name in protected_names:
            continue

        if item.is_dir():
            logger.info("Cleaning up old job folder: %s", item.name)
            shutil.rmtree(item, ignore_errors=True)
        else:
            logger.info("Cleaning up old temp file: %s", item.name)
            item.unlink(missing_ok=True)
        removed.append(item.name)

    return removed


@asynccontextmanager
async def lifespan(app: FastAPI):
    _configure_logging()
    logger.info("Lyrics sync service started")

    # Background cleanup task
    async def cleanup_loop():
        logger.info("Starting background cleanup task...")
        while True:
            try:
                await asyncio.sleep(CLEANUP_INTERVAL_SECONDS)
                removed = _cleanup_stale_work_items(
                    WORK_DIR,
                    now=time.time(),
                    max_age_seconds=MAX_TEMP_AGE_SECONDS,
                    protected_names=active_job_ids | cleanup_protected_names(),
                )
                if removed:
                    pruned = prune_jobs(removed)
                    logger.info(
                        "Cleanup removed %d stale item(s) (%d pruned from memory): %s",
                        len(removed),
                        pruned,
                        ", ".join(removed),
                    )
            except asyncio.CancelledError:
                break
            except Exception:
                logger.exception("Error in cleanup task")

    cleanup_task = asyncio.create_task(cleanup_loop())
    await start_worker()
    yield
    await stop_worker()
    cleanup_task.cancel()
    await asyncio.gather(cleanup_task, return_exceptions=True)

app = FastAPI(
    title="Lyrics Sync Service",
    description="Synchronize lyrics to MP3 audio using Whisper forced alignment.",
    version="1.0.0",
    lifespan=lifespan,
)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)
app.add_middleware(SlowAPIMiddleware)


STATIC_DIR = Path(__file__).resolve().parent / "static"


# ─── Serve index.html and static assets ───
@app.get("/", include_in_schema=False)
async def root():
    index_file = STATIC_DIR / "index.html"
    if not index_file.is_file():
        raise HTTPException(status_code=404, detail="index.html not found")
    return FileResponse(index_file, headers={"Cache-Control": "no-cache, must-revalidate"})


@app.get("/static/{file_path:path}", include_in_schema=False)
async def serve_static(file_path: str):
    target = (STATIC_DIR / file_path).resolve()
    if not str(target).startswith(str(STATIC_DIR.resolve())):
        raise HTTPException(status_code=403, detail="Access denied")
    if not target.is_file():
        raise HTTPException(status_code=404, detail="File not found")
    return FileResponse(target, headers={"Cache-Control": "no-cache, must-revalidate"})


# ─── All your existing endpoints below (unchanged) ───

@app.post("/sync", summary="Upload MP3 + lyrics, get back ZIP with synced MP3 + LRC")
@limiter.limit(SYNC_RATE_LIMIT)
async def sync_lyrics(
    request: Request,
    mp3: UploadFile = File(..., description="MP3 audio file"),
    lyrics: UploadFile = File(..., description="Plain-text lyrics file (UTF-8)"),
    embed_mode: str = Form(
        default="overwrite",
        description='Embedding mode: "overwrite" overwrites USLT/TXXX with LRC-timestamped text; "sylt_only" adds only the SYLT frame without touching plain lyrics.',
    ),
    timestamp_mode: str = Form(
        default="line",
        description='Timestamp precision: "line" keeps current line sync, "word" also emits word-level timing sidecar and writes word-level SYLT.',
    ),
):
    if not mp3.filename.lower().endswith(".mp3"):
        raise HTTPException(status_code=400, detail="Please upload an .mp3 file.")
    if embed_mode not in ("overwrite", "sylt_only"):
        raise HTTPException(status_code=400, detail='embed_mode must be "overwrite" or "sylt_only".')
    if timestamp_mode not in ("line", "word"):
        raise HTTPException(status_code=400, detail='timestamp_mode must be "line" or "word".')

    job_id = str(uuid.uuid4())
    job_dir = WORK_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    _register_job(job_id)
    request_started = time.monotonic()
    client_ip = _get_client_ip(request)

    try:
        _job_log(
            job_id,
            "stage=request_start",
            endpoint="/sync",
            client=client_ip,
            file=mp3.filename,
            embed_mode=embed_mode,
            timestamp_mode=timestamp_mode,
        )

        mp3_path = job_dir / "input.mp3"
        lyrics_path = job_dir / "lyrics.txt"

        with open(mp3_path, "wb") as f:
            shutil.copyfileobj(mp3.file, f)

        if mp3_path.stat().st_size == 0:
            raise HTTPException(status_code=400, detail="Uploaded MP3 file is empty.")

        mp3_path = _ensure_taggable_mp3(mp3_path, job_dir)

        with open(lyrics_path, "wb") as f:
            shutil.copyfileobj(lyrics.file, f)

        lyrics_text = lyrics_path.read_text(encoding="utf-8", errors="replace").strip()
        if not lyrics_text:
            raise HTTPException(status_code=400, detail="Lyrics file is empty.")

        alignment = await _run_alignment(job_id, mp3_path, lyrics_text, job_dir, timestamp_mode=timestamp_mode)
        synced = alignment.lines
        sylt_entries = _word_level_sylt_entries(alignment) if timestamp_mode == "word" else []

        base_name = _mp3_upload_stem(mp3.filename or "track.mp3")
        output_mp3 = job_dir / f"{base_name}_synced.mp3"
        output_lrc = job_dir / f"{base_name}_synced.lrc"

        _job_log(job_id, "stage=tagging_start", file=mp3_path.name)
        shutil.copy2(mp3_path, output_mp3)
        write_sylt_tag(
            str(output_mp3),
            synced,
            sylt_lyrics=sylt_entries or None,
            embed_mode=embed_mode,
        )
        write_lrc_file(str(output_lrc), synced)
        response_headers = {
            "Content-Disposition": _content_disposition_attachment(f"{base_name}_synced.zip"),
            "X-Sync-Quality": alignment.quality,
        }
        if alignment.warnings:
            response_headers["X-Sync-Warning"] = "; ".join(alignment.warnings)
        _job_log(job_id, "stage=tagging_done", file=mp3_path.name)

        zip_buffer = BytesIO()
        with ZipFile(zip_buffer, "w") as zf:
            zf.write(output_mp3, f"{base_name}_synced.mp3")
            zf.write(output_lrc, f"{base_name}_synced.lrc")
            if alignment.report:
                zf.writestr(
                    f"{base_name}_sync_report.json",
                    json.dumps(alignment.report, ensure_ascii=False),
                )
            if timestamp_mode == "word" and alignment.word_timings:
                zf.writestr(
                    f"{base_name}_synced.words.json",
                    json.dumps(_build_word_sidecar_payload(alignment), ensure_ascii=False),
                )
        zip_buffer.seek(0)

        _job_log(
            job_id,
            "stage=request_done",
            endpoint="/sync",
            file=mp3.filename,
            elapsed=f"{time.monotonic() - request_started:.1f}s",
            zip_bytes=zip_buffer.getbuffer().nbytes,
        )

        return StreamingResponse(
            zip_buffer,
            media_type="application/zip",
            headers=response_headers,
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("[sync] job=%s stage=request_failed", job_id)
        raise HTTPException(status_code=500, detail=f"Alignment failed: {e}")
    finally:
        _unregister_job(job_id)
        shutil.rmtree(job_dir, ignore_errors=True)


@app.post(
    "/sync/jobs",
    summary="Queue async lyric sync; results POST to callback_url when done",
    status_code=202,
)
@limiter.limit(SYNC_JOBS_RATE_LIMIT)
async def enqueue_sync_job(
    request: Request,
    mp3: UploadFile = File(..., description="MP3 audio file"),
    lyrics: UploadFile = File(..., description="Plain-text lyrics file (UTF-8)"),
    track_id: str = Form(..., description="Client track identifier for idempotency"),
    callback_url: str = Form(..., description="Webhook URL for completion payload"),
    manual: bool = Form(default=False, description="Manual sync — save fallback-quality LRC"),
):
    if not mp3.filename.lower().endswith(".mp3"):
        raise HTTPException(status_code=400, detail="Please upload an .mp3 file.")
    if not (track_id or "").strip():
        raise HTTPException(status_code=400, detail="track_id is required.")
    callback_url = _normalize_callback_url(callback_url)

    upload_dir = WORK_DIR / f"upload-{uuid.uuid4()}"
    upload_dir.mkdir(parents=True, exist_ok=True)
    mp3_path = upload_dir / "input.mp3"
    lyrics_path = upload_dir / "lyrics.txt"

    try:
        with open(mp3_path, "wb") as f:
            shutil.copyfileobj(mp3.file, f)
        if mp3_path.stat().st_size == 0:
            raise HTTPException(status_code=400, detail="Uploaded MP3 file is empty.")

        with open(lyrics_path, "wb") as f:
            shutil.copyfileobj(lyrics.file, f)
        if not lyrics_path.read_text(encoding="utf-8", errors="replace").strip():
            raise HTTPException(status_code=400, detail="Lyrics file is empty.")

        job = create_job(
            track_id=track_id.strip(),
            callback_url=callback_url,
            manual=bool(manual),
            mp3_path=mp3_path,
            lyrics_path=lyrics_path,
        )
        payload = {
            "job_id": job.job_id,
            "track_id": job.track_id,
            "status": job.status,
            "manual": job.manual,
        }
        return JSONResponse(status_code=202, content=payload)
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        logger.exception("[async] enqueue_failed track=%s", track_id)
        raise HTTPException(status_code=500, detail=f"Failed to queue sync job: {exc}")
    finally:
        shutil.rmtree(upload_dir, ignore_errors=True)


@app.get("/sync/jobs/{job_id}", summary="Poll async lyric-sync job status")
async def get_sync_job(job_id: str, request: Request):
    _verify_internal_token(request)
    job = get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return job


@app.post("/sync/jobs/{job_id}/ack", summary="Acknowledge durable result consumption")
async def acknowledge_sync_job(job_id: str, request: Request):
    _verify_internal_token(request)
    job = ack_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return {"status": "acked", "job_id": job_id, "callback_status": job["callback_status"]}


@app.post("/sync/mp3-only", summary="Upload MP3 + lyrics, get back only the tagged MP3")
@limiter.limit(SYNC_MP3_ONLY_RATE_LIMIT)
async def sync_lyrics_mp3_only(
    request: Request,
    mp3: UploadFile = File(..., description="MP3 audio file"),
    lyrics: UploadFile = File(..., description="Plain-text lyrics file (UTF-8)"),
    embed_mode: str = Form(
        default="overwrite",
        description='Embedding mode: "overwrite" overwrites USLT/TXXX with LRC-timestamped text; "sylt_only" adds only the SYLT frame without touching plain lyrics.',
    ),
    timestamp_mode: str = Form(
        default="line",
        description='Timestamp precision: "line" keeps current line sync, "word" writes word-level SYLT.',
    ),
):
    if not mp3.filename.lower().endswith(".mp3"):
        raise HTTPException(status_code=400, detail="Please upload an .mp3 file.")
    if embed_mode not in ("overwrite", "sylt_only"):
        raise HTTPException(status_code=400, detail='embed_mode must be "overwrite" or "sylt_only".')
    if timestamp_mode not in ("line", "word"):
        raise HTTPException(status_code=400, detail='timestamp_mode must be "line" or "word".')

    job_id = str(uuid.uuid4())
    job_dir = WORK_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    _register_job(job_id)
    request_started = time.monotonic()
    client_ip = _get_client_ip(request)
    cleanup_scheduled = False

    try:
        _job_log(
            job_id,
            "stage=request_start",
            endpoint="/sync/mp3-only",
            client=client_ip,
            file=mp3.filename,
            embed_mode=embed_mode,
            timestamp_mode=timestamp_mode,
        )

        mp3_path = job_dir / "input.mp3"
        lyrics_path = job_dir / "lyrics.txt"

        with open(mp3_path, "wb") as f:
            shutil.copyfileobj(mp3.file, f)

        if mp3_path.stat().st_size == 0:
            raise HTTPException(status_code=400, detail="Uploaded MP3 file is empty.")

        mp3_path = _ensure_taggable_mp3(mp3_path, job_dir)

        with open(lyrics_path, "wb") as f:
            shutil.copyfileobj(lyrics.file, f)

        lyrics_text = lyrics_path.read_text(encoding="utf-8", errors="replace").strip()
        if not lyrics_text:
            raise HTTPException(status_code=400, detail="Lyrics file is empty.")

        alignment = await _run_alignment(job_id, mp3_path, lyrics_text, job_dir, timestamp_mode=timestamp_mode)
        synced = alignment.lines
        sylt_entries = _word_level_sylt_entries(alignment) if timestamp_mode == "word" else []

        output_path = job_dir / "output.mp3"
        _job_log(job_id, "stage=tagging_start", file=mp3_path.name)
        shutil.copy2(mp3_path, output_path)
        write_sylt_tag(
            str(output_path),
            synced,
            sylt_lyrics=sylt_entries or None,
            embed_mode=embed_mode,
        )
        _job_log(job_id, "stage=tagging_done", file=mp3_path.name)

        _job_log(
            job_id,
            "stage=request_done",
            endpoint="/sync/mp3-only",
            file=mp3.filename,
            elapsed=f"{time.monotonic() - request_started:.1f}s",
            mp3_bytes=output_path.stat().st_size,
        )

        download_name = _synced_mp3_download_name(mp3.filename or "track.mp3")
        response_headers = {
            "Content-Disposition": _content_disposition_attachment(download_name),
            "X-Sync-Quality": alignment.quality,
        }
        if alignment.warnings:
            response_headers["X-Sync-Warning"] = "; ".join(alignment.warnings)
        cleanup_scheduled = True
        return FileResponse(
            path=str(output_path),
            media_type="audio/mpeg",
            filename=re.sub(r"[^\x20-\x7E]", "_", download_name),
            headers=response_headers,
            background=BackgroundTask(shutil.rmtree, job_dir, True),
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("[sync] job=%s stage=request_failed", job_id)
        raise HTTPException(status_code=500, detail=f"Alignment failed: {e}")
    finally:
        _unregister_job(job_id)
        if not cleanup_scheduled:
            shutil.rmtree(job_dir, ignore_errors=True)


@app.post(
    "/lyrics/from-mp3",
    summary="Extract embedded lyrics from an MP3 file",
)
@limiter.limit(SYNC_RATE_LIMIT)
async def lyrics_from_mp3(
    request: Request,
    mp3: UploadFile = File(..., description="MP3 audio file"),
):
    if not mp3.filename.lower().endswith(".mp3"):
        raise HTTPException(status_code=400, detail="Please upload an .mp3 file.")

    job_id = str(uuid.uuid4())
    job_dir = WORK_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    request_started = time.monotonic()

    try:
        _job_log(
            job_id,
            "stage=request_start",
            endpoint="/lyrics/from-mp3",
            file=mp3.filename,
        )

        mp3_path = job_dir / "input.mp3"
        with open(mp3_path, "wb") as f:
            shutil.copyfileobj(mp3.file, f)

        if mp3_path.stat().st_size == 0:
            raise HTTPException(status_code=400, detail="Uploaded MP3 file is empty.")

        _job_log(
            job_id,
            "stage=extract_start",
            file=mp3.filename,
            mp3_bytes=mp3_path.stat().st_size,
        )
        result = await asyncio.to_thread(extract_lyrics_from_mp3, str(mp3_path))
        result["content_rating"] = evaluate_content_rating(result.get("plain_lyrics"))
        _job_log(
            job_id,
            "stage=request_done",
            endpoint="/lyrics/from-mp3",
            file=mp3.filename,
            elapsed=f"{time.monotonic() - request_started:.1f}s",
            found=",".join(k for k, v in result.get("sources", {}).items() if v) or "none",
        )
        return result
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("[sync] job=%s stage=request_failed", job_id)
        raise HTTPException(status_code=500, detail=f"Lyrics extraction failed: {e}")
    finally:
        shutil.rmtree(job_dir, ignore_errors=True)



@app.post(
    "/lyrics/extract",
    summary="Extract embedded lyrics, or transcribe from audio if none exist"
)
@limiter.limit(SYNC_RATE_LIMIT)
async def extract_or_transcribe_lyrics(
    request: Request,
    mp3: UploadFile = File(..., description="MP3 audio file"),
    language: str | None = Form(
        default=None,
        description="Optional ISO-639-1 language code (e.g. 'fr', 'de', 'en'). Omit for per-segment multilingual auto-detection.",
    ),
):
    if not mp3.filename.lower().endswith(".mp3"):
        raise HTTPException(status_code=400, detail="Please upload an .mp3 file.")

    normalized_language = (language or "").strip().lower() or None
    if normalized_language and not re.fullmatch(r"[a-z]{2,3}", normalized_language):
        raise HTTPException(
            status_code=400,
            detail="language must be a valid 2- or 3-letter ISO language code (e.g. 'fr', 'de', 'en').",
        )

    job_id = str(uuid.uuid4())
    job_dir = WORK_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    _register_job(job_id)
    request_started = time.monotonic()
    client_ip = _get_client_ip(request)

    try:
        _job_log(
            job_id,
            "stage=request_start",
            endpoint="/lyrics/extract",
            client=client_ip,
            file=mp3.filename,
            language_hint=normalized_language or "auto",
        )

        mp3_path = job_dir / "input.mp3"
        with open(mp3_path, "wb") as f:
            shutil.copyfileobj(mp3.file, f)

        if mp3_path.stat().st_size == 0:
            raise HTTPException(status_code=400, detail="Uploaded MP3 file is empty.")

        # 1. Try to extract existing embedded lyrics
        _job_log(
            job_id,
            "stage=extract_tags_start",
            file=mp3.filename,
            mp3_bytes=mp3_path.stat().st_size,
        )
        tag_result = await asyncio.to_thread(extract_lyrics_from_mp3, str(mp3_path))
        
        embedded_plain = tag_result.get("plain_lyrics")
        embedded_lrc = tag_result.get("timed_lyrics_lrc")
        embedded_is_placeholder = is_placeholder_lyrics(embedded_plain) and not embedded_lrc
        if embedded_is_placeholder and embedded_plain:
            _job_log(
                job_id,
                "stage=ignore_placeholder_embedded",
                file=mp3.filename,
                embedded_preview=embedded_plain.strip()[:40],
            )
        has_embedded = bool((embedded_plain and not embedded_is_placeholder) or embedded_lrc)
        if has_embedded:
            _job_log(
                job_id,
                "stage=request_done",
                endpoint="/lyrics/extract",
                file=mp3.filename,
                elapsed=f"{time.monotonic() - request_started:.1f}s",
                source="embedded",
            )
            return {
                "source": "embedded",
                "plain_lyrics": tag_result.get("plain_lyrics"),
                "timed_lyrics_lrc": tag_result.get("timed_lyrics_lrc"),
                "genres": tag_result.get("genres", []),
                "style_tags": tag_result.get("style_tags", []),
                "style_prompt_raw": tag_result.get("style_prompt_raw"),
                "bpm": tag_result.get("bpm"),
                "content_rating": evaluate_content_rating(tag_result.get("plain_lyrics")),
                "notes": tag_result.get("notes"),
            }

        # 2. If no embedded lyrics, convert to WAV and transcribe using Whisper
        mp3_path = _ensure_taggable_mp3(mp3_path, job_dir)
        _job_log(
            job_id,
            "stage=transcribe_fallback",
            file=mp3.filename,
            language_hint=normalized_language or "auto",
        )
        transcription = await _run_transcription(
            job_id,
            mp3_path,
            job_dir,
            language=normalized_language,
        )
        transcribed_text = transcription.text

        _job_log(
            job_id,
            "stage=request_done",
            endpoint="/lyrics/extract",
            file=mp3.filename,
            elapsed=f"{time.monotonic() - request_started:.1f}s",
            source="transcription",
            detected_language=transcription.detected_language,
        )
        return {
            "source": "transcription",
            "plain_lyrics": transcribed_text,
            "timed_lyrics_lrc": None,
            "detected_language": transcription.detected_language,
            "language_probability": (
                round(transcription.language_probability, 3)
                if transcription.language_probability is not None
                else None
            ),
            "multilingual": transcription.multilingual,
            "llm_polished": transcription.llm_polished,
            "transcription_backend": transcription.transcription_backend,
            "gemini_rescued_spans": transcription.gemini_rescued_spans,
            "genres": tag_result.get("genres", []),
            "style_tags": tag_result.get("style_tags", []),
            "style_prompt_raw": tag_result.get("style_prompt_raw"),
            "bpm": tag_result.get("bpm"),
            "content_rating": evaluate_content_rating(transcribed_text),
            "notes": "Lyrics transcribed from audio using AI.",
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.exception("[sync] job=%s stage=request_failed", job_id)
        raise HTTPException(status_code=500, detail=f"Lyrics extraction/transcription failed: {e}")
    finally:
        _unregister_job(job_id)
        shutil.rmtree(job_dir, ignore_errors=True)


@app.post(
    "/audio/analyze",
    summary="Multi-tier audio analysis: metadata, acoustic features, neural genres, copyright fingerprint, and AI provenance",
)
@limiter.limit(AUDIO_ANALYZE_RATE_LIMIT)
async def analyze_audio(
    request: Request,
    mp3: UploadFile = File(..., description="MP3 audio file"),
    include_signal: bool = Form(default=True, description="Extract acoustic signal features (BPM, key, energy)"),
    force_neural: bool = Form(default=False, description="Always run Tier 3 ONNX neural genre classifier"),
    top_k_genres: int = Form(default=5, description="Number of top neural genre predictions"),
    include_fingerprint: bool = Form(default=True, description="Generate Chromaprint / AcoustID copyright fingerprint"),
    include_ai_provenance: bool = Form(default=True, description="Detect Suno/Udio/AI watermark and spectral artifacts"),
):
    ext = Path(mp3.filename or "audio.mp3").suffix.lower()
    allowed_audio_exts = (".mp3", ".wav", ".flac", ".ogg", ".m4a")
    if ext not in allowed_audio_exts:
        raise HTTPException(
            status_code=400,
            detail=f"Please upload a supported audio file ({', '.join(allowed_audio_exts)}).",
        )

    job_id = str(uuid.uuid4())
    job_dir = WORK_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    request_started = time.monotonic()
    client_ip = _get_client_ip(request)

    try:
        _job_log(
            job_id,
            "stage=request_start",
            endpoint="/audio/analyze",
            client=client_ip,
            file=mp3.filename,
        )

        audio_file_path = job_dir / f"input{ext}"
        with open(audio_file_path, "wb") as f:
            shutil.copyfileobj(mp3.file, f)

        if audio_file_path.stat().st_size == 0:
            raise HTTPException(status_code=400, detail="Uploaded audio file is empty.")

        result = await asyncio.to_thread(
            analyze_audio_profile,
            str(audio_file_path),
            include_signal=include_signal,
            force_neural=force_neural,
            top_k_genres=top_k_genres,
            include_fingerprint=include_fingerprint,
            include_ai_provenance=include_ai_provenance,
        )

        _job_log(
            job_id,
            "stage=request_done",
            endpoint="/audio/analyze",
            file=mp3.filename,
            elapsed=f"{time.monotonic() - request_started:.1f}s",
            primary_genre=result.get("primary_genre"),
            bpm=result.get("bpm"),
        )
        return result
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("[audio] job=%s stage=request_failed", job_id)
        raise HTTPException(status_code=500, detail=f"Audio analysis failed: {e}")
    finally:
        shutil.rmtree(job_dir, ignore_errors=True)




@app.get("/queue", summary="Returns current number of waiting jobs")
async def get_queue():
    async_stats = queue_stats()
    return {
        "waiting_jobs": waiting_jobs,
        "total_slots": MAX_CONCURRENT_JOBS,
        "active_jobs": alignment_active,
        "async_jobs": async_stats,
    }


@app.get("/health")
async def health():
    usage = shutil.disk_usage(WORK_DIR)
    return {
        "status": "ok",
        "version": app.version,
        "max_concurrent_jobs": MAX_CONCURRENT_JOBS,
        "alignment": {
            "waiting_jobs": waiting_jobs,
            "active_jobs": alignment_active,
            "total_slots": MAX_CONCURRENT_JOBS,
        },
        "async_jobs": queue_stats(),
        "disk": {
            "total_gb": round(usage.total / (2**30), 2),
            "used_gb": round(usage.used / (2**30), 2),
            "free_gb": round(usage.free / (2**30), 2),
        },
    }