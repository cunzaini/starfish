"""Local inference server for OCTOPUS dynamic contrastive decoding.

Serves a streaming (NDJSON) version of ``lfm_octopus.engine.generate`` for a
single image, plus the AMBER demo samples, and hosts the static frontend in
the repository root (so ``/live.html`` works).

Run with::

    python server.py                       # 127.0.0.1:8765, device cpu
    python server.py --port 9000 --device cpu --threads 8

The model (LiquidAI LFM2.5-VL-450M, transformers safetensors) and the router
``eye.pt`` are loaded exactly once, in a background thread, while
``GET /api/status`` reports ``loading`` / ``ready`` / ``error``.

Only one generation may run at a time; a second ``POST /api/generate`` gets
HTTP 409 while the first one is streaming.

Nothing here writes to the OCTOPUS reference checkout: it is imported
read-only (``sys.path.insert``) and the demo HTML is only read.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import io
import json
import logging
import os
import re
import sys
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

import torch
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from starlette.background import BackgroundTask

logger = logging.getLogger("octopus")

# --------------------------------------------------------------------------
# Defaults / configuration
# --------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OCTOPUS_ROOT = Path(os.environ.get("STARFISH_ENGINE_ROOT", os.environ.get("OCTOPUS_ROOT", str(PROJECT_ROOT))))
DEFAULT_MODEL = os.environ.get("STARFISH_MODEL", "LiquidAI/LFM2.5-VL-450M")
DEFAULT_EYE = Path(os.environ.get("STARFISH_EYE", str(PROJECT_ROOT / "weights" / "eye.pt")))
DEFAULT_DEMO = Path(os.environ.get("STARFISH_DEMO", str(PROJECT_ROOT / "samples" / "demo.html")))
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8765

# ``lfm_octopus/data.py`` defines these; that module needs nltk, which is not a
# runtime dependency of the server, so the two values are pinned here.
PROMPT = "Describe this image."
SEED = 1208

# Only used before bootstrap() has imported lfm_octopus.engine.
METHODS_FALLBACK = ("No action", "AvisC", "VCD", "M3ID", "ICD", "MFCD")

SERVER_DIR = Path(__file__).resolve().parent
SITE_DIR = SERVER_DIR.parent

CONFIG = {
    "octopus_root": DEFAULT_OCTOPUS_ROOT,
    "model": DEFAULT_MODEL,
    "eye": DEFAULT_EYE,
    "demo": DEFAULT_DEMO,
    "device": "cpu",
    "threads": 0,
}

# Filled by bootstrap() before the HTTP server starts.
METHODS: tuple[str, ...] = ()
ENGINE = None   # lfm_octopus.engine
LIVE = None     # live_engine

DECODER = None
EYE = None

STATUS = {"state": "loading", "device": "cpu", "error": None}
STATUS_LOCK = threading.Lock()
GEN_LOCK = threading.Lock()      # only one generation at a time

_SAMPLES_LOCK = threading.Lock()
_SAMPLES = None                  # {"rows": [...], "by_id": {...}}

RUN_DATA_RE = re.compile(
    r'<script[^>]*type="application/json"[^>]*id="run-data"[^>]*>(.*?)</script>',
    re.S,
)


# --------------------------------------------------------------------------
# Setup helpers
# --------------------------------------------------------------------------
def resolve_device(requested: str) -> str:
    """This demo intentionally runs on CPU only."""
    if requested != "cpu":
        raise ValueError("This Starfish demo is configured for CPU-only inference")
    return "cpu"


def bootstrap(octopus_root: Path) -> None:
    """Make the OCTOPUS package importable and load the shared modules."""
    global METHODS, ENGINE, LIVE
    root = Path(octopus_root).resolve()
    if not root.is_dir():
        raise SystemExit(f"OCTOPUS root not found: {root}")
    if not (root / "lfm_octopus" / "engine.py").is_file():
        raise SystemExit(f"lfm_octopus/engine.py not found under {root}")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from lfm_octopus import engine as octopus_engine  # noqa: E402
    import live_engine as live  # noqa: E402  (needs the path above)

    ENGINE = octopus_engine
    LIVE = live
    METHODS = tuple(octopus_engine.METHODS)


def _load_model() -> None:
    """Load Decoder + Eye once (background thread at startup)."""
    global DECODER, EYE
    device = STATUS["device"]
    try:
        started = time.perf_counter()
        logger.info("loading %s on %s ...", CONFIG["model"], device)
        decoder = ENGINE.Decoder(device=device, model_path=str(CONFIG["model"]))
        eye = ENGINE.Eye(decoder.hidden_size).to(decoder.device).eval()
        eye.load_state_dict(torch.load(str(CONFIG["eye"]), map_location=decoder.device,
                                       weights_only=True))
        with STATUS_LOCK:
            DECODER, EYE = decoder, eye
            STATUS["state"] = "ready"
            STATUS["error"] = None
        logger.info("model ready on %s in %.1fs", decoder.device, time.perf_counter() - started)
    except Exception as exc:  # keep the server up so /api/status can report it
        logger.exception("model load failed")
        with STATUS_LOCK:
            STATUS["state"] = "error"
            STATUS["error"] = f"{type(exc).__name__}: {exc}"


# --------------------------------------------------------------------------
# Samples (parsed lazily out of the exported demo page)
# --------------------------------------------------------------------------
def _parse_samples() -> dict:
    path = Path(CONFIG["demo"])
    if not path.is_file():
        logger.warning("demo page not found: %s", path)
        return {"rows": [], "by_id": {}}
    text = path.read_text(encoding="utf-8")
    match = RUN_DATA_RE.search(text)
    if match is None:
        logger.warning("no run-data block in %s", path)
        return {"rows": [], "by_id": {}}
    data = json.loads(match.group(1))
    rows = []
    for item in data.get("samples", []):
        rows.append({
            "id": int(item["id"]),
            "image": item.get("image") or "",
            "truth": list(item.get("truth") or []),
            "captions": {str(k): str(v) for k, v in (item.get("captions") or {}).items()},
        })
    logger.info("loaded %d samples from %s", len(rows), path)
    return {"rows": rows, "by_id": {row["id"]: row for row in rows}}


def samples() -> dict:
    global _SAMPLES
    with _SAMPLES_LOCK:
        if _SAMPLES is None:
            try:
                _SAMPLES = _parse_samples()
            except Exception:
                logger.exception("could not parse %s", CONFIG["demo"])
                _SAMPLES = {"rows": [], "by_id": {}}
        return _SAMPLES


def sample_row(sample_id: int) -> dict:
    row = samples()["by_id"].get(int(sample_id))
    if row is None:
        raise HTTPException(status_code=404, detail=f"unknown sample id {sample_id}")
    return row


def sample_image(row: dict) -> Image.Image:
    url = row.get("image") or ""
    if "," not in url:
        raise HTTPException(status_code=500, detail=f"sample {row['id']} has no image")
    payload = base64.b64decode(url.split(",", 1)[1])
    with Image.open(io.BytesIO(payload)) as image:
        return image.convert("RGB")


# --------------------------------------------------------------------------
# App
# --------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(_: FastAPI):
    threading.Thread(target=_load_model, name="model-loader", daemon=True).start()
    yield


app = FastAPI(title="Starfish live server", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
    allow_credentials=False,
)


def _status_snapshot() -> dict:
    with STATUS_LOCK:
        state = STATUS["state"]
        error = STATUS["error"]
    return {
        "state": state,
        "device": STATUS["device"],
        "model": str(CONFIG["model"]),
        "eye": str(CONFIG["eye"]),
        "methods": list(METHODS or METHODS_FALLBACK),
        "busy": GEN_LOCK.locked(),
        "error": error,
        "torch": torch.__version__,
    }


@app.get("/api/status")
async def api_status():
    return _status_snapshot()


@app.get("/api/samples")
async def api_samples():
    return [{"id": row["id"], "truth": row["truth"]} for row in samples()["rows"]]


@app.get("/api/samples/{sample_id}")
async def api_sample(sample_id: int):
    row = sample_row(sample_id)
    return {"id": row["id"], "truth": row["truth"], "captions": row["captions"]}


@app.get("/api/samples/{sample_id}/image")
async def api_sample_image(sample_id: int):
    row = sample_row(sample_id)
    url = row.get("image") or ""
    if "," not in url:
        raise HTTPException(status_code=404, detail=f"sample {sample_id} has no image")
    payload = base64.b64decode(url.split(",", 1)[1])
    return Response(content=payload, media_type="image/jpeg",
                    headers={"Cache-Control": "public, max-age=86400"})


def _line(payload: dict) -> str:
    return json.dumps(payload, ensure_ascii=False) + "\n"


def _advance(iterator):
    """``next()`` that survives asyncio's StopIteration restriction."""
    try:
        return True, next(iterator)
    except StopIteration:
        return False, None


@app.post("/api/generate")
async def api_generate(
    request: Request,
    image: UploadFile | None = File(None),
    sample_id: int | None = Form(None),
    question: str = Form(PROMPT),
    policy: str = Form("eye"),
    allowed_actions: str | None = Form(None),
    max_tokens: int = Form(64),
    seed: int = Form(SEED),
):
    snapshot = _status_snapshot()
    if snapshot["state"] != "ready":
        return JSONResponse(
            {"error": f"model is {snapshot['state']}", "detail": snapshot["error"]},
            status_code=503,
        )
    if not GEN_LOCK.acquire(blocking=False):
        return JSONResponse({"error": "busy", "detail": "another generation is running"},
                            status_code=409)

    released = False

    def release() -> None:
        nonlocal released
        if not released:
            released = True
            GEN_LOCK.release()

    try:
        try:
            policy_value = LIVE.normalise_policy(policy)
            parsed_actions = json.loads(allowed_actions) if allowed_actions is not None else None
            if allowed_actions is not None and not isinstance(parsed_actions, list):
                raise ValueError("allowed_actions must be a nonempty JSON array")
            selected_actions = LIVE.normalise_allowed_actions(parsed_actions)
            if isinstance(policy_value, int) and policy_value not in selected_actions:
                raise ValueError("forced policy must be included in allowed_actions")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from None
        if not 1 <= int(max_tokens) <= 128:
            raise HTTPException(status_code=400, detail="max_tokens must be 1..128")
        question = (question or PROMPT).strip() or PROMPT

        payload = await image.read() if image is not None else None
        if payload:
            try:
                with Image.open(io.BytesIO(payload)) as handle:
                    picture = handle.convert("RGB")
            except Exception as exc:
                raise HTTPException(status_code=400, detail=f"could not read image: {exc}") from None
        elif sample_id is not None:
            row = sample_row(sample_id)
            picture = sample_image(row)
        else:
            raise HTTPException(status_code=400, detail="provide 'image' or 'sample_id'")

        started = time.perf_counter()
        batch = DECODER.batch([picture], [question], [int(seed)])
        stream = LIVE.stream_generate(batch, policy_value, eye=EYE, seed=int(seed),
                                      max_tokens=int(max_tokens), allowed_actions=selected_actions)
        logger.info("generate: policy=%s allowed_actions=%s max_tokens=%d question=%r size=%s",
                    policy_value, selected_actions, int(max_tokens), question, picture.size)

        began = False

        def finish(_=None) -> None:
            try:
                stream.close()
            except Exception:
                pass
            release()
            logger.info("generate finished in %.1fs", time.perf_counter() - started)

        async def ndjson():
            nonlocal began
            began = True
            pending = None
            try:
                yield _line({
                    "type": "start",
                    "device": snapshot["device"],
                    "policy": policy_value,
                    "allowed_actions": list(selected_actions),
                    "question": question,
                    "image_size": [picture.size[0], picture.size[1]],
                })
                while True:
                    if await request.is_disconnected():
                        logger.info("client disconnected, stopping generation")
                        break
                    pending = asyncio.ensure_future(asyncio.to_thread(_advance, stream))
                    # shield: a cancelled request must not orphan the worker step
                    more, event = await asyncio.shield(pending)
                    if not more:
                        break
                    yield _line(event)
            except Exception as exc:  # report inside the stream, never break it silently
                logger.exception("generation failed")
                yield _line({"type": "error", "message": f"{type(exc).__name__}: {exc}"})
            finally:
                # Keep the lock until a step still running in the worker thread
                # has finished, so two generations never touch the model at once.
                if pending is not None and not pending.done():
                    pending.add_done_callback(finish)
                else:
                    finish()

        def release_if_unstarted() -> None:
            # If the client vanished before the body was iterated, the
            # generator's finally never runs; release here instead.
            if not began:
                release()

        return StreamingResponse(
            ndjson(),
            media_type="application/x-ndjson",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            background=BackgroundTask(release_if_unstarted),
        )
    except Exception:
        release()
        raise


# Static frontend last, so /api/* wins over the catch-all mount.
if SITE_DIR.is_dir():
    app.mount("/", StaticFiles(directory=str(SITE_DIR), html=True), name="site")
else:  # pragma: no cover
    logger.warning("static directory missing: %s", SITE_DIR)


# --------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------
def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Starfish live inference server")
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--device", default="cpu", choices=["cpu"],
                        help="CPU-only inference")
    parser.add_argument("--model", default=DEFAULT_MODEL,
                        help="local model directory or Hugging Face model id (env STARFISH_MODEL)")
    parser.add_argument("--eye", type=Path, default=DEFAULT_EYE,
                        help="router checkpoint (default: weights/eye.pt; env STARFISH_EYE)")
    parser.add_argument("--demo", type=Path, default=DEFAULT_DEMO,
                        help="optional external AMBER demo HTML (env STARFISH_DEMO)")
    parser.add_argument("--octopus-root", type=Path, default=DEFAULT_OCTOPUS_ROOT,
                        help="root containing lfm_octopus; defaults to this repository")
    parser.add_argument("--threads", type=int, default=0,
                        help="torch.set_num_threads(N); 0 keeps the default")
    return parser.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    root = args.octopus_root.resolve()
    CONFIG["octopus_root"] = root
    CONFIG["model"] = args.model
    CONFIG["eye"] = args.eye
    CONFIG["demo"] = args.demo
    CONFIG["device"] = args.device
    CONFIG["threads"] = args.threads

    if args.threads > 0:
        torch.set_num_threads(args.threads)
        logger.info("torch threads: %d", args.threads)

    bootstrap(root)
    STATUS["device"] = resolve_device(args.device)

    import uvicorn

    shown = "127.0.0.1" if args.host in ("0.0.0.0", "::", "") else args.host
    logger.info("Starfish live server: http://%s:%d/  (UI: http://%s:%d/live.html)",
                shown, args.port, shown, args.port)
    logger.info("device=%s model=%s eye=%s",
                STATUS["device"], CONFIG["model"], CONFIG["eye"])
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
