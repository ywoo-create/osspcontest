from dataclasses import dataclass, asdict
from typing import Dict


@dataclass
class SoundPrediction:
    """
    YAMNet에서 전달받는 하나의 소리 예측 결과.

    예:
        label = "Vehicle horn, car horn, honking"
        confidence = 0.92
    """

    label: str
    confidence: float


@dataclass
class AnalysisResult:
    """
    Danger & Action Engine의 최종 결과.

    이 객체는 나중에 FastAPI를 통해
    React로 전달할 수 있다.
    """

    situation: str
    display_name: str
    danger_score: float
    danger_level: int
    color: str
    action: str
    direction: str

    def to_dict(self) -> Dict:
        """
        JSON 응답으로 보내기 편하게 Dictionary로 변환.
        """

        return asdict(self)