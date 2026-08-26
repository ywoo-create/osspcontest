from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Optional

from .models import DetectionResult


RULE_FILE = Path(__file__).parent / "sound_rules.json"


class DetectionEngine:
    """
    YAMNet label score를 사용자에게 보여줄 '상황'으로 변환한다.

    최초 알림은 현재 window score만 사용하여 즉시 발생한다.
    최근 결과 smoothing은 최초 alert의 조건으로 사용하지 않는다.
    """

    def __init__(self, rule_file: Path = RULE_FILE):
        with Path(rule_file).open("r", encoding="utf-8") as file:
            self.rules = json.load(file)["rules"]

        self.target_labels = set()
        for rule in self.rules:
            self.target_labels.update(rule.get("primary_labels", []))
            self.target_labels.update(rule.get("support_labels", []))

        self.last_situation: Optional[str] = None
        self.persistence = 0
        self.last_alert: Optional[DetectionResult] = None
        self.hold_until = 0.0

        # 전자레인지 컨텍스트:
        # Microwave oven이 최근 감지되었다면 뒤의 beep/ping을
        # 전자레인지 알림으로 해석할 수 있도록 기억한다.
        self.microwave_seen_until = 0.0

    @staticmethod
    def _level(score: float):
        if score >= 80:
            return 4, "red"
        if score >= 60:
            return 3, "orange"
        if score >= 30:
            return 2, "yellow"
        return 1, "green"

    @staticmethod
    def _danger_score(
        base_danger: float,
        confidence: float,
        persistence: int,
    ) -> float:
        # confidence가 낮아도 화재/사이렌 같은 고위험 사건은
        # 사용자에게 의미 있는 위험도로 보이도록 최소 반영치를 둔다.
        confidence = max(0.0, min(float(confidence), 1.0))
        score = base_danger * confidence

        if persistence >= 3:
            score += 8
        elif persistence >= 2:
            score += 4

        return round(max(0.0, min(score, 100.0)), 1)

    @staticmethod
    def _rule_score(rule: dict, scores: Dict[str, float]) -> dict:
        primary_values = [
            (label, float(scores.get(label, 0.0)))
            for label in rule.get("primary_labels", [])
        ]
        support_values = [
            (label, float(scores.get(label, 0.0)))
            for label in rule.get("support_labels", [])
        ]

        primary_values.sort(key=lambda item: item[1], reverse=True)
        support_values.sort(key=lambda item: item[1], reverse=True)

        best_primary_label, primary_score = (
            primary_values[0] if primary_values else ("Unknown", 0.0)
        )
        _, support_score = (
            support_values[0] if support_values else ("Unknown", 0.0)
        )

        # YAMNet이 유사 label들에 score를 나눠주는 경우를 보완한다.
        # 단 support가 primary를 대신하지 못하도록 bonus 상한을 둔다.
        combined = min(
            1.0,
            primary_score + min(0.12, support_score * 0.22)
        )

        threshold = float(rule.get("threshold", 0.30))
        weak_threshold = float(
            rule.get("weak_threshold", threshold * 0.6)
        )
        support_trigger = float(
            rule.get("support_trigger_threshold", 1.10)
        )

        matched = (
            primary_score >= threshold
            or (
                primary_score >= weak_threshold
                and combined >= threshold
            )
            or support_score >= support_trigger
        )

        trigger_label = best_primary_label
        trigger_score = combined

        if (
            support_score >= support_trigger
            and support_score > primary_score
        ):
            trigger_label = support_values[0][0]
            trigger_score = support_score

        return {
            "matched": matched,
            "score": trigger_score,
            "primary_score": primary_score,
            "support_score": support_score,
            "label": trigger_label,
        }

    def analyze(
        self,
        target_scores: Dict[str, float],
        raw_top5: List[dict],
        sensitivity: float = 1.0,
    ) -> DetectionResult:
        now = time.monotonic()

        # 민감도:
        # 0.75 = 더 민감, 1.0 = 기본, 1.15 = 보수적
        sensitivity = max(0.65, min(float(sensitivity), 1.25))

        # 규칙 threshold를 복사 후 민감도 적용
        candidates = []

        for original in self.rules:
            rule = dict(original)
            rule["threshold"] = float(rule["threshold"]) * sensitivity
            rule["weak_threshold"] = float(
                rule.get("weak_threshold", rule["threshold"] * 0.6)
            ) * sensitivity

            info = self._rule_score(rule, target_scores)

            if info["matched"]:
                candidates.append((rule, info))

        # 최근 전자레인지 자체 감지 여부 기억
        microwave_score = float(target_scores.get("Microwave oven", 0.0))
        if microwave_score >= 0.15:
            self.microwave_seen_until = now + 12.0

        # 최근 전자레인지가 감지됐고 beep/ping/ding이 발생하면
        # generic notification보다 microwave context에 우선권을 준다.
        notification_labels = [
            "Beep, bleep", "Ping", "Ding", "Buzzer"
        ]
        notification_score = max(
            [float(target_scores.get(label, 0.0))
             for label in notification_labels],
            default=0.0,
        )

        if (
            now <= self.microwave_seen_until
            and notification_score >= 0.22 * sensitivity
        ):
            microwave_rule = next(
                rule for rule in self.rules
                if rule["situation"] == "microwave"
            )
            candidates.append(
                (
                    microwave_rule,
                    {
                        "matched": True,
                        "score": notification_score,
                        "primary_score": microwave_score,
                        "support_score": notification_score,
                        "label": "Beep, bleep",
                    }
                )
            )

        if candidates:
            # 단순 confidence가 아니라 base danger도 같이 고려
            candidates.sort(
                key=lambda item:
                    item[0]["base_danger"] * item[1]["score"],
                reverse=True,
            )

            rule, info = candidates[0]
            situation = rule["situation"]

            if situation == self.last_situation:
                self.persistence += 1
            else:
                self.last_situation = situation
                self.persistence = 1

            confidence = float(info["score"])
            danger_score = self._danger_score(
                rule["base_danger"],
                confidence,
                self.persistence,
            )

            # 고위험 이벤트는 threshold를 넘는 순간 최소 주의 단계 이상으로 표시.
            # "YAMNet은 잡았는데 화면이 안전으로 보이는" 문제 방지.
            if rule["base_danger"] >= 90 and danger_score < 80:
                # 화재/재난/폭발은 매칭되는 순간 즉시 빨간 위험 단계
                danger_score = 80.0
            elif rule["base_danger"] >= 75 and danger_score < 60:
                # 차량 경적/유리 파손 등은 즉시 주의 단계 이상
                danger_score = 60.0
            elif rule["base_danger"] >= 60 and danger_score < 30:
                danger_score = 30.0

            danger_level, color = self._level(danger_score)

            result = DetectionResult(
                situation=situation,
                display_name=rule["display_name"],
                confidence=round(confidence * 100, 2),
                danger_score=danger_score,
                danger_level=danger_level,
                color=color,
                action=rule["action"],
                yamnet_label=info["label"],
                alert_detected=True,
                dangerous=rule["base_danger"] >= 60,
                persistence=self.persistence,
                top5=raw_top5[:5],
            )

            self.last_alert = result
            self.hold_until = now + float(
                rule.get("hold_seconds", 2.5)
            )
            return result

        # 경고가 사라진 바로 다음 window에서 화면이 즉시 안전으로
        # 돌아가 깜빡이는 문제 방지. 단, 최초 경고 발생에는 영향 없음.
        if self.last_alert is not None and now < self.hold_until:
            held = DetectionResult(**self.last_alert.to_dict())
            held.persistence = self.persistence
            held.top5 = raw_top5[:5]
            return held

        self.last_situation = None
        self.persistence = 0
        self.last_alert = None

        best_raw = raw_top5[0] if raw_top5 else {
            "label": "Unknown",
            "confidence": 0.0,
        }

        return DetectionResult(
            situation="unknown",
            display_name="일반 소리",
            confidence=float(best_raw["confidence"]),
            danger_score=0.0,
            danger_level=1,
            color="green",
            action="현재 등록된 위험/생활 알림 소리는 감지되지 않았습니다.",
            yamnet_label=str(best_raw["label"]),
            alert_detected=False,
            dangerous=False,
            persistence=0,
            top5=raw_top5[:5],
        )
