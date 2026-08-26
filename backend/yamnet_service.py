from __future__ import annotations

import os
import shutil
import tarfile
import threading
import urllib.request
from pathlib import Path
from typing import Dict, List, Tuple

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import scipy.signal
import tensorflow as tf


TARGET_SAMPLE_RATE = 16000

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_ROOT / "model" / "yamnet"
MODEL_FILE = MODEL_DIR / "saved_model.pb"

MODEL_URL = (
    "https://tfhub.dev/google/yamnet/1"
    "?tf-hub-format=compressed"
)

# Official YAMNet/AudioSet output indexes.
# Keeping only project-relevant classes removes the need for tensorflow_hub's
# class_map_path() helper and avoids tensorflow_hub/pkg_resources issues.
TARGET_CLASS_INDEXES = {
    "Crying, sobbing": 19,
    "Baby cry, infant cry": 20,
    "Whimper": 21,
    "Wail, moan": 22,

    "Bell": 195,
    "Chime": 200,

    "Vehicle": 294,
    "Motor vehicle (road)": 300,
    "Car": 301,
    "Vehicle horn, car horn, honking": 302,
    "Toot": 303,
    "Car alarm": 304,
    "Car passing by": 308,
    "Truck": 310,
    "Air horn, truck horn": 312,
    "Reversing beeps": 313,
    "Emergency vehicle": 316,
    "Police car (siren)": 317,
    "Ambulance (siren)": 318,
    "Fire engine, fire truck (siren)": 319,

    "Doorbell": 349,
    "Ding-dong": 350,
    "Microwave oven": 362,

    "Alarm": 382,
    "Telephone bell ringing": 384,
    "Ringtone": 385,
    "Alarm clock": 389,
    "Siren": 390,
    "Civil defense siren": 391,
    "Buzzer": 392,
    "Smoke detector, smoke alarm": 393,
    "Fire alarm": 394,

    "Explosion": 420,
    "Burst, pop": 428,
    "Boom": 430,
    "Crack": 434,
    "Glass": 435,
    "Shatter": 437,
    "Bang": 460,
    "Smash, crash": 463,
    "Breaking": 464,

    "Beep, bleep": 475,
    "Ping": 476,
    "Ding": 477,
}


def _safe_extract(tar: tarfile.TarFile, destination: Path) -> None:
    destination = destination.resolve()

    for member in tar.getmembers():
        target = (destination / member.name).resolve()
        if destination != target and destination not in target.parents:
            raise RuntimeError("Unsafe path detected in YAMNet archive.")

    tar.extractall(destination)


def ensure_yamnet_model() -> Path:
    if MODEL_FILE.exists():
        return MODEL_DIR

    print("[SoundAlert] YAMNet model is not cached yet.")
    print("[SoundAlert] Downloading YAMNet once...")

    temp_archive = PROJECT_ROOT / "_yamnet_download.tar.gz"
    temp_dir = PROJECT_ROOT / "_yamnet_extract"

    if temp_archive.exists():
        temp_archive.unlink()
    if temp_dir.exists():
        shutil.rmtree(temp_dir, ignore_errors=True)

    temp_dir.mkdir(parents=True, exist_ok=True)

    request = urllib.request.Request(
        MODEL_URL,
        headers={
            "User-Agent": "Mozilla/5.0 SoundAlert/1.0",
        },
    )

    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            with temp_archive.open("wb") as output:
                shutil.copyfileobj(response, output)

        with tarfile.open(temp_archive, "r:gz") as archive:
            _safe_extract(archive, temp_dir)

        # Usually saved_model.pb is at archive root. Search recursively as fallback.
        candidates = list(temp_dir.rglob("saved_model.pb"))
        if not candidates:
            raise RuntimeError(
                "YAMNet download completed, but saved_model.pb was not found."
            )

        model_root = candidates[0].parent

        if MODEL_DIR.exists():
            shutil.rmtree(MODEL_DIR, ignore_errors=True)

        MODEL_DIR.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(model_root, MODEL_DIR)

        if not MODEL_FILE.exists():
            raise RuntimeError("YAMNet model installation verification failed.")

        print("[SoundAlert] YAMNet model cached successfully.")
        return MODEL_DIR

    finally:
        if temp_archive.exists():
            temp_archive.unlink()
        if temp_dir.exists():
            shutil.rmtree(temp_dir, ignore_errors=True)


class YAMNetService:
    def __init__(self, target_labels=None):
        model_dir = ensure_yamnet_model()

        print("[SoundAlert] Loading YAMNet with TensorFlow SavedModel...")
        self.model = tf.saved_model.load(str(model_dir))
        self.lock = threading.Lock()

        allowed = set(target_labels or TARGET_CLASS_INDEXES.keys())
        self.target_indexes = {
            label: index
            for label, index in TARGET_CLASS_INDEXES.items()
            if label in allowed
        }

        missing = sorted(allowed - set(self.target_indexes))
        if missing:
            print("[SoundAlert] Rule labels without fixed YAMNet index:", missing)

        print(
            "[SoundAlert] YAMNet ready. "
            f"Project classes: {len(self.target_indexes)}"
        )

    @staticmethod
    def prepare_waveform(
        waveform: np.ndarray,
        sample_rate: int,
    ) -> np.ndarray:
        x = np.asarray(waveform, dtype=np.float32).reshape(-1)

        if x.size == 0:
            return x

        x = x - float(np.mean(x))

        sample_rate = int(sample_rate)
        if sample_rate != TARGET_SAMPLE_RATE:
            gcd = int(np.gcd(sample_rate, TARGET_SAMPLE_RATE))
            up = TARGET_SAMPLE_RATE // gcd
            down = sample_rate // gcd

            x = scipy.signal.resample_poly(
                x,
                up,
                down,
            ).astype(np.float32)

        peak = float(np.max(np.abs(x))) if x.size else 0.0
        if peak > 1.0:
            x = x / peak

        return np.clip(x, -1.0, 1.0).astype(np.float32)

    @staticmethod
    def rms(waveform: np.ndarray) -> float:
        if waveform.size == 0:
            return 0.0

        return float(
            np.sqrt(
                np.mean(
                    np.square(waveform, dtype=np.float32)
                )
            )
        )

    @staticmethod
    def aggregate_event_score(values: np.ndarray) -> float:
        """
        Short alarm/horn events disappear with simple mean pooling.
        This version weights peak evidence heavily while retaining p90/mean
        to suppress one-frame random spikes.
        """
        values = np.asarray(values, dtype=np.float32)

        if values.size == 0:
            return 0.0

        max_score = float(np.max(values))
        p90 = float(np.percentile(values, 90))
        mean_score = float(np.mean(values))

        combined = (
            0.68 * max_score
            + 0.22 * p90
            + 0.10 * mean_score
        )

        return float(np.clip(combined, 0.0, 1.0))

    def predict(
        self,
        waveform: np.ndarray,
        sample_rate: int,
        raw_top_k: int = 8,
    ) -> Tuple[Dict[str, float], List[dict], float]:
        x = self.prepare_waveform(waveform, sample_rate)
        level = self.rms(x)

        # YAMNet needs roughly 0.975 s to produce its first score frame.
        if x.size < 15600 or level < 0.0015:
            return {}, [], level

        tensor = tf.convert_to_tensor(x, dtype=tf.float32)

        with self.lock:
            output = self.model(tensor)

        if isinstance(output, (tuple, list)):
            scores = output[0]
        elif isinstance(output, dict):
            # Defensive fallback for SavedModel signature variants.
            candidates = [
                value
                for value in output.values()
                if hasattr(value, "shape")
                and value.shape.rank == 2
                and value.shape[-1] == 521
            ]
            if not candidates:
                raise RuntimeError(
                    "Could not identify YAMNet 521-class score output."
                )
            scores = candidates[0]
        else:
            raise RuntimeError(
                f"Unexpected YAMNet output type: {type(output)!r}"
            )

        matrix = np.asarray(scores.numpy(), dtype=np.float32)

        if matrix.ndim != 2 or matrix.shape[1] != 521:
            raise RuntimeError(
                f"Unexpected YAMNet score shape: {matrix.shape}"
            )

        target_scores: Dict[str, float] = {}

        for label, index in self.target_indexes.items():
            target_scores[label] = self.aggregate_event_score(
                matrix[:, index]
            )

        ranked = sorted(
            target_scores.items(),
            key=lambda item: item[1],
            reverse=True,
        )

        top_results = [
            {
                "label": label,
                "confidence": round(score * 100, 2),
            }
            for label, score in ranked[:raw_top_k]
        ]

        return target_scores, top_results, level
