from dataclasses import dataclass, asdict
from typing import Dict, List


@dataclass
class SoundPrediction:
    label: str
    confidence: float


@dataclass
class DetectionResult:
    situation: str
    display_name: str
    confidence: float
    danger_score: float
    danger_level: int
    color: str
    action: str
    yamnet_label: str
    alert_detected: bool
    dangerous: bool
    persistence: int
    top5: List[Dict]

    def to_dict(self) -> Dict:
        return asdict(self)
