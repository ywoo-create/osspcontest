# backend/main.py
# 실시간 오디오 입력 데이터를 받아 YAMNet으로 소리 분류를 수행하는 FastAPI 서버

from pathlib import Path
import csv

import numpy as np
import scipy.signal
import tensorflow as tf
import tensorflow_hub as hub

from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import HTMLResponse


# =========================
# 1. 기본 설정
# =========================

BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_PATH = BASE_DIR / "frontend" / "index.html"

YAMNET_MODEL_URL = "https://tfhub.dev/google/yamnet/1"
TARGET_SAMPLE_RATE = 16000

app = FastAPI(title="YAMNet Sound Classification Server")


# =========================
# 2. YAMNet 모델 로드
# =========================

print("YAMNet 모델을 불러오는 중입니다...")
yamnet_model = hub.load(YAMNET_MODEL_URL)
print("YAMNet 모델 로드 완료")


def load_class_names(class_map_csv_path):
    """
    YAMNet의 521개 AudioSet 클래스 이름을 불러오는 함수
    """
    class_names = []

    if isinstance(class_map_csv_path, bytes):
        class_map_csv_path = class_map_csv_path.decode("utf-8")

    with tf.io.gfile.GFile(class_map_csv_path) as csvfile:
        reader = csv.DictReader(csvfile)
        for row in reader:
            class_names.append(row["display_name"])

    return class_names


class_map_path = yamnet_model.class_map_path().numpy()
CLASS_NAMES = load_class_names(class_map_path)


# =========================
# 3. YAMNet 결과를 우리 프로젝트용 이름으로 변환
# =========================

def convert_to_project_label(yamnet_label):
    """
    YAMNet의 영어 라벨을 우리 프로젝트 화면에 맞는 한국어 감지명으로 변환한다.
    여기서는 네 담당 파트에서 최소한의 분류명 변환까지만 수행한다.
    """

    label = yamnet_label.lower()

    if any(word in label for word in ["car", "vehicle", "engine", "motorcycle", "truck", "bus"]):
        return {
            "detectedSound": "🚗 차량 접근",
            "projectCategory": "outdoor_warning"
        }

    if any(word in label for word in ["siren", "emergency vehicle", "police car", "ambulance"]):
        return {
            "detectedSound": "🚨 사이렌 감지",
            "projectCategory": "outdoor_warning"
        }

    if any(word in label for word in ["fire alarm", "smoke detector", "alarm"]):
        return {
            "detectedSound": "🔥 경보음 감지",
            "projectCategory": "emergency_alarm"
        }

    if any(word in label for word in ["doorbell", "ding-dong", "knock"]):
        return {
            "detectedSound": "🔔 초인종/문소리 감지",
            "projectCategory": "indoor_alarm"
        }

    if any(word in label for word in ["telephone", "ringtone", "phone", "beep", "timer"]):
        return {
            "detectedSound": "📱 생활 알림음 감지",
            "projectCategory": "indoor_alarm"
        }

    return {
        "detectedSound": f"🔊 {yamnet_label}",
        "projectCategory": "unknown"
    }


# =========================
# 4. 오디오 전처리
# =========================

def resample_audio(waveform, original_sample_rate):
    """
    브라우저에서 받은 오디오를 YAMNet 입력 형식인 16kHz mono waveform으로 변환한다.
    """

    waveform = np.asarray(waveform, dtype=np.float32)

    if waveform.size == 0:
        return waveform

    # 너무 큰 값이 들어오는 경우 방지
    max_value = np.max(np.abs(waveform))
    if max_value > 1.0:
        waveform = waveform / max_value

    if original_sample_rate != TARGET_SAMPLE_RATE:
        target_length = int(round(len(waveform) * TARGET_SAMPLE_RATE / original_sample_rate))
        waveform = scipy.signal.resample(waveform, target_length).astype(np.float32)

    return waveform


# =========================
# 5. YAMNet 분류 함수
# =========================

def classify_with_yamnet(waveform):
    """
    YAMNet으로 소리를 분류하고 top 결과를 반환한다.
    """

    scores, embeddings, spectrogram = yamnet_model(waveform)

    scores_np = scores.numpy()

    # 여러 프레임의 결과를 평균내서 최종 점수 계산
    mean_scores = np.mean(scores_np, axis=0)

    top_indices = np.argsort(mean_scores)[::-1][:5]

    top_results = []
    for idx in top_indices:
        top_results.append({
            "label": CLASS_NAMES[idx],
            "confidence": float(mean_scores[idx])
        })

    best = top_results[0]
    converted = convert_to_project_label(best["label"])

    return {
        "yamnetLabel": best["label"],
        "detectedSound": converted["detectedSound"],
        "projectCategory": converted["projectCategory"],
        "confidence": round(best["confidence"] * 100, 2),
        "top5": [
            {
                "label": item["label"],
                "confidence": round(item["confidence"] * 100, 2)
            }
            for item in top_results
        ]
    }


# =========================
# 6. 웹 화면 제공
# =========================

@app.get("/", response_class=HTMLResponse)
def home():
    return FRONTEND_PATH.read_text(encoding="utf-8")


# =========================
# 7. 예측 API
# =========================

@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    sample_rate: int = Form(...)
):
    """
    웹에서 보낸 Float32 오디오 데이터를 받아 YAMNet으로 분류한다.
    """

    audio_bytes = await file.read()

    # frontend에서 Float32Array buffer로 보냈기 때문에 float32로 복원
    waveform = np.frombuffer(audio_bytes, dtype=np.float32).copy()

    waveform = resample_audio(waveform, sample_rate)

    if waveform.size < TARGET_SAMPLE_RATE:
        return {
            "error": "오디오 길이가 너무 짧습니다. 1초 이상 녹음해 주세요."
        }

    result = classify_with_yamnet(waveform)

    return result
