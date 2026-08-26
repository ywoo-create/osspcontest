from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Optional

import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .detection_engine import DetectionEngine
from .yamnet_service import YAMNetService


BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = BASE_DIR / "frontend"

# 빠른 반응용 설정.
# YAMNet first score frame needs about 0.975 s; use a 1.00 s rolling window.
WINDOW_SECONDS = 1.00
HOP_SECONDS = 0.20

app = FastAPI(title="SoundAlert Responsive YAMNet")

engine = DetectionEngine()
yamnet: Optional[YAMNetService] = None


def get_yamnet() -> YAMNetService:
    global yamnet
    if yamnet is None:
        yamnet = YAMNetService(engine.target_labels)
    return yamnet


@app.on_event("startup")
async def load_model_on_startup():
    # 서버 실행 후 첫 경고 때 모델 로딩 때문에 지연되지 않도록 미리 로드
    loop = asyncio.get_running_loop()
    await loop.run_in_executor(None, get_yamnet)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": yamnet is not None,
        "window_seconds": WINDOW_SECONDS,
        "hop_seconds": HOP_SECONDS,
        "target_labels": len(engine.target_labels),
    }


@app.get("/")
def home():
    return FileResponse(FRONTEND_DIR / "index.html")


app.mount(
    "/static",
    StaticFiles(directory=FRONTEND_DIR),
    name="static",
)


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()

    sample_rate = 48000
    sensitivity = 0.85  # 기본값: 높은 민감도

    # 최대 최근 window만 유지하는 ring-like buffer
    audio_buffer = np.empty(0, dtype=np.float32)
    new_samples_since_inference = 0

    await websocket.send_json({
        "type": "status",
        "message": "ready",
        "window_seconds": WINDOW_SECONDS,
        "hop_seconds": HOP_SECONDS,
    })

    try:
        while True:
            message = await websocket.receive()

            if message.get("text") is not None:
                payload = json.loads(message["text"])

                if payload.get("type") == "config":
                    sample_rate = int(
                        payload.get("sampleRate", sample_rate)
                    )
                    sensitivity = float(
                        payload.get("sensitivity", sensitivity)
                    )

                    await websocket.send_json({
                        "type": "status",
                        "message": "configured",
                        "sampleRate": sample_rate,
                        "sensitivity": sensitivity,
                    })
                    continue

                if payload.get("type") == "ping":
                    await websocket.send_json({"type": "pong"})
                    continue

            binary = message.get("bytes")
            if binary is None:
                continue

            chunk = np.frombuffer(binary, dtype=np.float32)
            if chunk.size == 0:
                continue

            # 새 데이터를 뒤에 붙이고 최근 1.05초보다 조금 넉넉하게만 보관
            audio_buffer = np.concatenate((audio_buffer, chunk))
            max_buffer = int(sample_rate * (WINDOW_SECONDS + 0.25))

            if audio_buffer.size > max_buffer:
                audio_buffer = audio_buffer[-max_buffer:]

            new_samples_since_inference += chunk.size

            window_samples = int(sample_rate * WINDOW_SECONDS)
            hop_samples = int(sample_rate * HOP_SECONDS)

            if (
                audio_buffer.size >= window_samples
                and new_samples_since_inference >= hop_samples
            ):
                # backlog를 만들지 않고 '가장 최근' 오디오를 즉시 분석
                segment = np.array(
                    audio_buffer[-window_samples:],
                    dtype=np.float32,
                    copy=True,
                )
                new_samples_since_inference = 0

                try:
                    target_scores, raw_top, rms = await asyncio.to_thread(
                        get_yamnet().predict,
                        segment,
                        sample_rate,
                        8,
                    )

                    result = engine.analyze(
                        target_scores=target_scores,
                        raw_top5=raw_top,
                        sensitivity=sensitivity,
                    ).to_dict()

                    result.update({
                        "type": "analysis",
                        "rms": round(rms, 5),
                        "window_seconds": WINDOW_SECONDS,
                        "hop_seconds": HOP_SECONDS,
                    })

                    await websocket.send_json(result)

                except Exception as exc:
                    await websocket.send_json({
                        "type": "error",
                        "message": f"YAMNet 분석 오류: {exc}",
                    })

    except WebSocketDisconnect:
        return
