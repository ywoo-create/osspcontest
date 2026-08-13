import json
from pathlib import Path
from typing import Dict, Optional


RULE_FILE = Path(__file__).parent / "sound_rules.json"


class ActionEngine:
    """
    감지된 상황에 맞는 사용자 행동을 결정하는 모듈.
    """

    def __init__(
        self,
        rule_file: Optional[Path] = None
    ):

        if rule_file is None:

            rule_file = RULE_FILE

        self.rule_file = Path(rule_file)

        self.actions = self._load_actions()

    # ======================================================
    # JSON에서 행동 규칙 읽기
    # ======================================================

    def _load_actions(self) -> Dict:

        with open(
            self.rule_file,
            "r",
            encoding="utf-8"
        ) as file:

            data = json.load(file)

        actions = {}

        for rule in data["rules"]:

            actions[
                rule["situation"]
            ] = rule["action"]

        return actions

    # ======================================================
    # 행동 반환
    # ======================================================

    def get_action(
        self,
        situation: str
    ) -> str:

        return self.actions.get(

            situation,

            "주변 상황을 확인하세요."
        )