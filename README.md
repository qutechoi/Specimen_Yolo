# 검체 카운터 (Specimen YOLO)

사진 속 검체(튜브, 컵, 바이알 등) 개수를 세는 웹앱입니다. YOLOE 모델이 브라우저 안에서 직접 돌아가므로 사진이 기기 밖으로 나가지 않습니다.

**바로 쓰기: https://qutechoi.github.io/Specimen_Yolo/**

## 사용 방법

1. **설명·촬영** — 어떤 검체인지 적고, 카메라로 촬영하거나 사진을 선택합니다.
2. **자르기** — 검체가 있는 부분만 남도록 모서리를 끌어 잘라냅니다.
3. **개수 세기** — 검체 1~3개를 드래그해 네모로 표시하고 "개수 세기"를 누르면 같은 모양을 모두 찾아 번호를 붙입니다.
   - 민감도 슬라이더로 더 많이/적게 잡도록 조절합니다(다시 분석하지 않고 즉시 반영).
   - "탭해서 수정"에서 빠진 것은 탭해 추가하고, 잘못 잡힌 것은 탭해 지웁니다.
   - 한 번 지정한 예시는 검체 설명 이름으로 저장되어, 같은 설명으로 다음 사진을 찍으면 예시 지정 없이 바로 셉니다.
4. 결과는 기록(브라우저 저장소)에 남기고 CSV나 표시가 그려진 이미지로 내보낼 수 있습니다.

## 왜 "예시 지정" 방식인가

처음에는 설명 문구만으로 검체를 찾는 방식(YOLO-World, YOLOE 텍스트 프롬프트)을 시험했지만, 검사실 검체에서는 수십 개 중 몇 개만 찾는 수준이었습니다. 같은 사진에서 검체 하나를 예시로 알려 주는 YOLOE의 시각 프롬프트 방식이 훨씬 잘 찾아서 이를 채택했습니다.

그래도 학습 없이 쓰는 범용 모델이라 빽빽하게 붙어 있거나 가려진 검체는 일부 놓칩니다(시험 사진 기준 대략 70~90%를 자동으로 찾음). **자동 결과는 반드시 눈으로 확인하고 탭으로 보정하세요.** 특정 검체를 보정 없이 정확히 세려면 그 검체 사진으로 YOLO를 추가 학습시킨 전용 모델이 필요합니다.

## 구성

| 파일 | 내용 |
| --- | --- |
| `index.html`, `style.css`, `app.js` | 앱 본체 (빌드 과정 없음) |
| `models/yoloe-11s-vp.onnx` | YOLOE-11s 검출부 + 시각 프롬프트 인코더 (약 46MB) |
| `vendor/` | onnxruntime-web 1.20.1 (WASM) |
| `tools/export_yoloe.py` | 모델을 ONNX로 내보내는 스크립트 |

모델 다시 만들기:

```bash
pip install ultralytics onnx onnxruntime onnxslim
python tools/export_yoloe.py   # yoloe-11s-vp.onnx 생성 → models/ 로 복사
```

로컬 실행: `python -m http.server` 후 http://localhost:8000 접속 (카메라는 localhost 또는 HTTPS에서만 동작).

## 라이선스

AGPL-3.0. 검출 모델은 [Ultralytics YOLOE](https://docs.ultralytics.com/models/yoloe/)(AGPL-3.0) 가중치를 변환한 것이며, 추론에는 [ONNX Runtime Web](https://onnxruntime.ai/)(MIT)을 사용합니다.
