# SoundAlert FAST STABLE

실행은 `START.cmd` 하나만 사용하세요.

새 Conda 환경을 만들지 않으며 현재 Anaconda Python을 그대로 사용합니다.
`tensorflow_hub` 패키지를 제거하고 TensorFlow SavedModel을 직접 로드하도록 변경했습니다.

## 반응 속도

- 최근 약 1.00초 오디오 분석
- 약 0.20초 간격 재분석
- 위험 규칙 threshold를 넘은 현재 결과에서 즉시 UI 갱신
- 경고 발생 후 잠깐 score가 떨어져도 2~5초 hold
- 짧은 경적/벨/비프음을 위해 max score 비중 강화

## 첫 실행

YAMNet SavedModel이 없으면 공식 TF Hub 압축 모델을 한 번 다운로드해
`model/yamnet` 폴더에 저장합니다.

이후 실행에서는 해당 모델을 다시 다운로드하지 않습니다.
