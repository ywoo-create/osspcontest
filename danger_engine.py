import json
from pathlib import Path
from typing import List, Dict, Optional

from .models import SoundPrediction, AnalysisResult


RULE_FILE = Path(__file__).parent / "sound_rules.json"


class DangerEngine:
    """
    YAMNet의 소리 분류 결과를 받아
    위험 상황과 위험도를 판단하는 엔진.
    """

    def __init__(self, rule_file: Optional[Path] = None):

        if rule_file is None:
            rule_file = RULE_FILE

        self.rule_file = Path(rule_file)

        self.rules = self._load_rules()

        # label -> rule 형태로 빠르게 찾을 수 있도록
        self.label_map = self._build_label_map()

    # ======================================================
    # 규칙 로드
    # ======================================================

    def _load_rules(self) -> List[Dict]:

        with open(
            self.rule_file,
            "r",
            encoding="utf-8"
        ) as file:

            data = json.load(file)

        return data["rules"]

    # ======================================================
    # Label 검색용 Dictionary 생성
    # ======================================================

    def _build_label_map(self) -> Dict[str, Dict]:

        label_map = {}

        for rule in self.rules:

            for label in rule["labels"]:

                label_map[label] = rule

        return label_map

    # ======================================================
    # 위험도 계산
    # ======================================================

    @staticmethod
    def calculate_danger_score(
        base_danger: float,
        confidence: float,
        persistence: int = 1,
        multiple_sounds: int = 1
    ) -> float:

        """
        위험도 계산.

        기본:

            base_danger × confidence

        추가:

            같은 소리가 반복되면 보정
            여러 위험 소리가 동시에 발생하면 보정
        """

        # confidence 범위 제한
        confidence = max(
            0.0,
            min(float(confidence), 1.0)
        )

        # 기본 위험도
        score = base_danger * confidence

        # 지속적으로 감지되는 상황
        if persistence >= 3:

            score += 10

        elif persistence >= 2:

            score += 5

        # 여러 위험 소리가 동시에 발생
        if multiple_sounds >= 2:

            score += 5

        # 0 ~ 100 제한
        score = max(
            0.0,
            min(score, 100.0)
        )

        return round(score, 1)

    # ======================================================
    # 위험 단계 / 색상
    # ======================================================

    @staticmethod
    def get_danger_level(score: float):

        """
        위험도에 따른 UI 상태.

        0 ~ 29   : green
        30 ~ 59  : yellow
        60 ~ 79  : orange
        80 ~ 100 : red
        """

        if score >= 80:

            return 4, "red"

        elif score >= 60:

            return 3, "orange"

        elif score >= 30:

            return 2, "yellow"

        else:

            return 1, "green"

    # ======================================================
    # YAMNet 결과와 규칙 매칭
    # ======================================================

    def _match_predictions(
        self,
        predictions: List[SoundPrediction]
    ):

        matched = []

        for prediction in predictions:

            label = prediction.label

            if label in self.label_map:

                rule = self.label_map[label]

                matched.append(
                    {
                        "prediction": prediction,
                        "rule": rule
                    }
                )

        return matched

    # ======================================================
    # 메인 분석
    # ======================================================

    def analyze(
        self,
        predictions: List[SoundPrediction],
        direction: str = "unknown",
        persistence: int = 1
    ) -> AnalysisResult:

        """
        YAMNet 결과를 받아 최종 위험 상황을 반환한다.

        parameters
        ----------
        predictions:
            [
                SoundPrediction(
                    label="Vehicle horn, car horn, honking",
                    confidence=0.92
                )
            ]

        direction:
            "left"
            "right"
            "center"
            "unknown"

        persistence:
            동일한 위험 소리가 연속으로 감지된 횟수
        """

        # --------------------------------------------------
        # 1. 규칙과 매칭
        # --------------------------------------------------

        matched = self._match_predictions(
            predictions
        )

        # --------------------------------------------------
        # 2. 위험 소리가 없을 경우
        # --------------------------------------------------

        if not matched:

            return AnalysisResult(
                situation="unknown",
                display_name="일반 소리",
                danger_score=0.0,
                danger_level=1,
                color="green",
                action="특별한 조치가 필요하지 않습니다.",
                direction=direction
            )

        # --------------------------------------------------
        # 3. 가장 위험한 소리 선택
        # --------------------------------------------------

        matched.sort(
            key=lambda item:
                item["rule"]["base_danger"]
                * item["prediction"].confidence,
            reverse=True
        )

        best = matched[0]

        prediction = best["prediction"]

        rule = best["rule"]

        # --------------------------------------------------
        # 4. 위험도 계산
        # --------------------------------------------------

        danger_score = self.calculate_danger_score(

            base_danger=rule["base_danger"],

            confidence=prediction.confidence,

            persistence=persistence,

            multiple_sounds=len(matched)
        )

        # --------------------------------------------------
        # 5. 위험 단계와 색상
        # --------------------------------------------------

        danger_level, color = self.get_danger_level(
            danger_score
        )

        # --------------------------------------------------
        # 6. 결과 반환
        # --------------------------------------------------

        return AnalysisResult(

            situation=rule["situation"],

            display_name=rule["display_name"],

            danger_score=danger_score,

            danger_level=danger_level,

            color=color,

            action=rule["action"],

            direction=direction
        )