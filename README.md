# HearAI | 음성 감정 분류 모델 개발 기록

[임승우](https://github.com/WooSeung00) · 2025년 캡스톤디자인 · 2학기 팀장 · 음성 감정 분류 및 웹 통합<br>
[HandBridge 프로젝트](https://github.com/2025HearAIFall) · [학습·평가 코드](Voice_Emotion_Classification/scripts) · [모델 파일](Voice_Emotion_Classification/model) · [웹 통합 코드](https://github.com/2025HearAIFall/Model_pipeline)

같은 “괜찮아”라는 말도 부드럽게 말할 때와 화를 내며 말할 때 느낌이 다릅니다. HandBridge에서는 음성을 글로 옮길 때 사라지는 말투의 단서를 전달하기 위해, 자막 옆에 **목소리에서 추정한 감정**을 함께 표시했습니다.

저는 음성 데이터 전처리부터 모델 학습·평가, 실제 마이크 시험, ONNX 변환을 담당했습니다. 2학기에는 팀원과 함께 음성·수어 모델을 웹 채팅에 연결하고 통합 과정의 오류를 수정했습니다.

| 개발하면서 확인한 질문 | 확인한 결과 |
|---|---|
| 학습에 참여하지 않은 화자의 음성도 분류할 수 있을까? | 화자별로 분리한 CNN-GRU 테스트 세트에서 **정확도 68.51%, Macro F1 0.68** |
| 어떤 감정을 자주 혼동할까? | 5MB 모델 검증 세트에서 슬픔 230건 중 **32건을 공포로 분류** |
| 발화 전체의 정보를 반영한 모델은 어떤 결과를 냈을까? | 양방향 GRU에 어텐션 풀링을 결합한 모델의 **테스트 정확도 87.87%, Macro F1 0.88** |
| 웹 추론과 경량화에 어떤 파일을 썼을까? | 웹 서버는 ONNX 모델을 사용했고, 별도 INT8 실험에서 PyTorch 가중치 크기를 **70.4% 축소** |

## 1. 데이터셋을 바꾸고 평가 기준을 정한 과정

### 3가지 감정으로 시작한 실험

처음에는 영어 음성 데이터셋 TESS에서 행복·슬픔·분노 세 감정을 골랐습니다. 음색이 시간에 따라 어떻게 달라지는지 나타내는 특징인 MFCC를 추출하고, 작은 CNN으로 세 감정 중 하나를 예측했습니다.

한국어로 확장하면서 [AI Hub 대화 음성 데이터](https://aihub.or.kr/aihubdata/data/view.do?dataSetSn=263)의 음성 파일과 상황 라벨을 연결했습니다. CNN 뒤에 GRU를 붙여 시간에 따른 변화를 학습했지만, 초기 실험에서 학습 정확도는 약 20%에 머물렀습니다. 이후 문장 번호로 감정 라벨을 구분할 수 있는 [감정 분류용 데이터셋](https://aihub.or.kr/aihubdata/data/view.do?dataSetSn=259)으로 바꿨습니다.

[초기 3종 분류 코드](Old_Model/LibrosaModel_test/train.py) · [대화 음성 전처리](Old_Model/LibrosaEmotionTrain/scripts/preprocess.py) · [데이터셋 변경 기록](https://github.com/2025HearAIFall/System/commit/7f026f03205cf2bc191fadbad95010d2ead63cc6)

### 학습과 테스트의 격차를 보고 화자별로 데이터 분리

약 30명의 음성으로 진행한 초기 실험에서 학습 정확도는 81.01%였지만 테스트 정확도는 약 5~6%였습니다. 실제 사용자는 학습할 때 듣지 못한 목소리로 말합니다. 그래서 **같은 화자의 녹음이 학습과 평가에 함께 들어가지 않도록** 데이터 분할 기준부터 정했습니다.

파일명 `070-021`을 예로 들면 앞의 `070`은 화자 ID라서 이 화자의 모든 녹음은 검증 세트에 들어갑니다. 뒤의 `021`은 문장 번호로, 1~50번에 해당하므로 행복으로 분류합니다.

| 구분 | 화자 ID | 화자 수 | 음성 라벨 수 | 용도 |
|---|---|---:|---:|---|
| 학습 | 000–069 | 70 | 7,163 | 가중치 학습 |
| 검증 | 070–084 | 15 | 1,613 | 모델 선택과 학습 종료 시점 결정 |
| 테스트 | 085–099 | 15 | 1,575 | 학습 후 성능 평가 |
| **합계** | **000–099** | **100** | **10,351** | |

[공개 CSV](Voice_Emotion_Classification/data)에서 세 집합의 화자 ID는 서로 겹치지 않습니다. 테스트 세트는 감정마다 225건씩입니다. 실제 학습 시에는 해당 MFCC 파일이 있는 항목만 불러옵니다. 데이터 규모와 모델 구조도 함께 바뀌었기 때문에 초기 성능 차이를 한 가지 원인으로 설명하기는 어렵습니다.

[초기 실험 기록](https://github.com/2025HearAIFall/System/blob/06426ad8e116f7a9dbe044fdc248f8d857b27293/README.md#L14-L47) · [화자 분할 코드](Voice_Emotion_Classification/scripts/split_labels_by_speaker.py#L12-L23) · [평가 절차를 추가한 커밋](https://github.com/2025HearAIFall/System/commit/bc17f9098eafa6944e8d0e057f44631cf65b3356)

## 2. 음성 파일을 모델 입력으로 만들기

| 단계 | 구현 | 결과 |
|---|---|---|
| [음성 추출](Voice_Emotion_Classification/scripts/convert_to_wav.py) | FFmpeg로 `.m2ts` 영상에서 오디오만 추출 | 16 kHz, 모노, 16비트 PCM WAV |
| [감정 라벨 생성](Voice_Emotion_Classification/scripts/extract_mfcc.py#L8-L28) | 문장 번호 1~350을 50개씩 일곱 구간으로 나눔 | 행복·놀람·중립·공포·혐오·분노·슬픔 |
| [특징 추출](Voice_Emotion_Classification/scripts/extract_mfcc.py#L30-L43) | librosa로 40개 MFCC 계수를 추출하고 발화별 평균과 표준편차로 정규화 | 길이가 다른 `40 × T` 배열 |
| [입력 길이 통일](Voice_Emotion_Classification/scripts/train_10mb.py#L72-L87) | 128프레임보다 짧으면 뒤를 0으로 채우고, 길면 앞 128프레임을 사용 | 샘플당 `1 × 40 × 128` 텐서 |

문장 번호를 감정 이름으로 바꾸는 순서와 모델이 출력하는 일곱 숫자의 순서는 다릅니다. 학습 코드는 감정 이름을 알파벳순으로 정렬해 인덱스를 부여합니다. 이 차이가 웹 API를 연결할 때 중요한 점검 항목이 됐습니다.

## 3. 기본 CNN-GRU와 웹 API 연동 · 6월

### 학습에 쓰지 않은 화자의 음성으로 테스트하기

CNN 두 층으로 음성 특징을 추출하고, 양방향 GRU 두 층으로 발화의 앞뒤 맥락을 읽었습니다. 검증 정확도가 7에포크 동안 개선되지 않으면 학습을 멈추고, 별도로 분리한 테스트 세트에서 정확도와 감정별 정밀도·재현율·F1을 계산했습니다.

| 학습 정확도 | 검증 정확도 | 테스트 정확도 | 테스트 Macro F1 |
|---:|---:|---:|---:|
| 91.09% | 64.04% | **68.51%** | **0.68** |

Macro F1은 감정별 F1 점수를 동일한 비중으로 평균한 값입니다. 위 수치는 [당시 학습·평가 기록](https://github.com/2025HearAIFall/System/blob/06426ad8e116f7a9dbe044fdc248f8d857b27293/README.md#L51-L55)에 남긴 결과입니다.

[기본 모델 학습](Voice_Emotion_Classification/scripts/train.py) · [테스트 평가](Voice_Emotion_Classification/scripts/evaluate_model.py#L71-L99) · [모델 구조와 평가 방식 변경 기록](https://github.com/2025HearAIFall/System/commit/28c1543920ebdb40b47e4e5799290c6939ad6479)

### 같은 WAV 파일을 웹 API에 넣었을 때 예측이 어긋난 문제

학습한 모델을 FastAPI에 연결한 뒤, 저장된 음성 파일이 웹에서 예상한 감정으로 표시되는지 확인했습니다. 학습 코드와 API 코드를 같은 입력부터 따라가며 세 가지를 맞췄습니다.

| 점검 지점 | 수정 내용 | 확인할 수 있는 코드 |
|---|---|---|
| 샘플링 레이트 | API에서도 음성을 16 kHz로 읽도록 통일 | [음성 로드](Emotion_Webpage_Test/emotion_api_server.py#L71-L73) |
| 특징값의 범위 | 추론에서도 발화별 MFCC 평균을 빼고 표준편차로 나눈 뒤 길이를 조정 | [정규화와 길이 조정](Emotion_Webpage_Test/emotion_api_server.py#L74-L82) |
| 출력 인덱스 | 학습에서 정한 클래스 순서에 맞춰 API의 감정 이름을 다시 매핑 | [학습 라벨](Voice_Emotion_Classification/scripts/train.py#L20-L23) · [API 라벨](Emotion_Webpage_Test/emotion_api_server.py#L61-L69) |

예를 들어 행복은 문장 번호 구간에서 첫 번째이지만, 모델에서는 `anger → disgust → fear → happiness` 순서이므로 **인덱스 3**입니다. 이 순서를 잘못 적용하면 모델이 올바른 숫자를 출력해도 화면에는 다른 감정이 나타납니다.

수정 후 학습에 썼던 WAV 샘플로 API 응답을 점검했습니다. 이 시험은 파일 입력부터 감정 표시까지의 연결을 확인한 것으로, 새 화자에 대한 성능은 위 테스트 세트에서 따로 평가했습니다.

[API 연동과 추론 오류 수정 커밋](https://github.com/2025HearAIFall/System/commit/39bb86eba566623be95644e5c97673d40a5dce6b) · [단독 시험 화면](Emotion_Webpage_Test/components/EmotionSubtitleUI.jsx)

## 4. 5MB급 모델에서 발견한 오분류 · 9~10월

실시간 사용을 염두에 두고 모델 크기와 분류 성능을 함께 살폈습니다. CNN 채널을 32·64에서 64·128로 늘리고, GRU의 방향별 은닉 크기를 128에서 204로 키웠습니다. 학습 중 일부 입력에는 시간 구간이나 MFCC 계수를 가리는 SpecAugment를 적용했습니다.

### 학습 곡선에서 보인 차이

![5MB 모델의 훈련 후반에는 학습 정확도가 약 95%까지 오르지만 검증 정확도는 70% 부근에 머문다](Voice_Emotion_Classification/figures/train_val_acc_5mb_final_v2.png)

후반부에 학습 정확도는 약 95%까지 올랐지만, 검증 정확도는 70% 안팎에서 오르내렸습니다. 학습 곡선만으로는 어떤 감정이 특히 어려운지 알 수 없어 검증 결과를 감정별로 나눠 봤습니다.

### 실제 감정과 예측을 대조한 결과

![5MB 모델 Final v2 검증 혼동행렬. 행은 실제 감정, 열은 예측 감정이다](Voice_Emotion_Classification/figures/cm_val_5mb_final_v2.png)

행은 실제 감정, 열은 예측 감정입니다. 대각선의 정답 수를 합치면 **1,154 / 1,613건으로 검증 정확도는 71.54%**입니다. 아래 표의 재현율은 해당 감정의 전체 샘플 중 맞힌 비율입니다.

| 실제 감정 | 정답 / 전체 | 재현율 | 가장 많이 잘못 예측한 감정 |
|---|---:|---:|---|
| 분노 | 185 / 230 | 80.4% | 행복 16건 |
| 혐오 | 132 / 230 | 57.4% | 공포 25건 |
| 공포 | 174 / 230 | 75.7% | 놀람 14건 |
| 행복 | 153 / 230 | 66.5% | 중립 19건 |
| 중립 | 191 / 232 | 82.3% | 공포 13건 |
| 슬픔 | 143 / 230 | 62.2% | 공포 32건 |
| 놀람 | 176 / 231 | 76.2% | 공포 22건 |

가장 큰 단일 오분류는 **슬픔을 공포로 예측한 32건**이었습니다. 반대 방향인 공포를 슬픔으로 예측한 경우는 13건입니다. 혐오도 25건이 공포로 분류됐습니다. 다음 모델을 평가할 때는 전체 정확도와 함께 이 두 감정의 재현율과 공포로 쏠리는 오분류가 줄었는지 확인할 필요가 있습니다.

[5MB 모델 개발 기록](https://github.com/2025HearAIFall/System/commit/2f832db0759dd6c1cbff6eb643d9031b2155e961) · [검증 혼동행렬 생성 코드](Voice_Emotion_Classification/scripts/train_5mb.py#L335-L357) · [별도 테스트 평가 코드](Voice_Emotion_Classification/scripts/evaluate_model_5mb.py)

## 5. 녹음한 목소리로 시험하기 · 10월

파일 기반 평가 이후에는 마이크로 직접 말했을 때 어떤 음성이 모델에 들어가는지 확인했습니다. 기본 CNN-GRU를 사용하는 [마이크 시험 프로그램](Real_Voice_Test/mic_emotion_test.py)과 [MFCC 시각화 도구](Real_Voice_Test/visualize_mfcc.py)를 만들었습니다.

| 도구 | 입력과 출력 | 점검 목적 |
|---|---|---|
| `mic_emotion_test.py` | 약 3초간 녹음해 가장 높은 확률의 감정과 상위 3개 후보를 출력 | 예측 1순위와 다음 후보의 확률이 얼마나 가까운지 확인 |
| `visualize_mfcc.py` | WAV 파일을 읽어 가로축은 시간, 세로축은 MFCC 계수로 표시 | 정규화와 길이 조정 뒤 실제 모델에 전달되는 구간 확인 |

마이크 시험은 [10월 9일](https://github.com/2025HearAIFall/Meeting_Notes/blob/main/1009_회의록.md)과 [10월 23일 회의록](https://github.com/2025HearAIFall/Meeting_Notes/blob/main/1023_회의록.md)에 기록했습니다. 실제 발화에 대한 별도의 정답 라벨과 집계표는 없어 마이크 시험 결과를 정확도로 표시하지 않았습니다.

## 6. 마지막 시점에서 발화 전체로 · 11월

[5MB 모델](Voice_Emotion_Classification/scripts/train_5mb.py#L157-L163)은 양방향 GRU의 마지막 시점 출력인 `out[:, -1, :]`을 분류기에 전달했습니다. 짧은 발화는 입력 뒤쪽에 0이 채워지고, 감정을 드러내는 단서가 문장의 앞이나 중간에 나타날 수도 있습니다. 다음 모델에서는 **모든 시점의 평균과, 모델이 중요하게 본 시점에 더 큰 가중치를 준 평균**을 함께 사용했습니다.

```mermaid
flowchart TD
    A["MFCC · 40개 계수 × 128프레임"] --> B["분리 합성곱과 SE 블록 · 시간축 축소"]
    B --> C["3층 양방향 GRU · 32시점 × 512차원"]
    C --> D["시간축 평균 · 512차원"]
    C --> E["어텐션 가중 평균 · 512차원"]
    D --> F["두 벡터 결합 · 1,024차원"]
    E --> F
    F --> G["분류기 · 7가지 감정"]
```

| 구분 | 기본 CNN-GRU | 5MB급 CNN-GRU | 어텐션 모델 |
|---|---|---|---|
| 특징 추출 | CNN 32 → 64 | CNN 64 → 128 | Depthwise Separable CNN 64 → 320, SE 블록 |
| 양방향 GRU | 2층, 방향별 128 | 2층, 방향별 204 | 3층, 방향별 256 |
| 분류에 쓰는 정보 | 마지막 시점 | 마지막 시점 | 전체 평균과 어텐션 가중 평균 |
| 저장된 FP32 가중치 | 1.78 MiB | 4.73 MiB | 15.71 MiB |

어텐션 모델은 입력의 시간 해상도를 두 차례 줄이고, SE 블록으로 채널별 가중치를 조절합니다. 학습에는 AdamW와 코사인 학습률 스케줄을 사용했고 검증 정확도가 10에포크 동안 개선되지 않으면 중단하도록 했습니다.

[11월 2일 개발 기록](https://github.com/2025HearAIFall/System/commit/06426ad8e116f7a9dbe044fdc248f8d857b27293)에 남긴 결과는 **학습 정확도 96.7%, 검증 정확도 86.9%**입니다. 기본 모델과 같은 테스트 세트 1,575건으로 평가한 결과는 **테스트 정확도 87.87%, Macro F1 0.88**입니다. 합성곱 구조와 GRU 크기, 학습 설정도 함께 변경했기 때문에 어텐션만의 효과를 따로 계산할 수 없습니다.

[어텐션 풀링 구현](Voice_Emotion_Classification/scripts/train_10mb.py#L128-L142) · [모델 전체 구조](Voice_Emotion_Classification/scripts/train_10mb.py#L147-L195) · [학습 및 검증 루프](Voice_Emotion_Classification/scripts/train_10mb.py#L231-L301)

## 7. 웹 추론용 ONNX 변환과 INT8 경량화

학습한 PyTorch 모델에서 두 가지 파일을 만들었습니다. 웹 채팅에는 ONNX Runtime에서 읽을 수 있는 모델을 내보냈고, 별도로 CPU 환경에서 가중치 크기를 줄이기 위해 GRU와 Linear 계층에 동적 INT8 양자화를 적용했습니다.

| [저장된 파일](Voice_Emotion_Classification/model) | 크기 | 사용 목적 |
|---|---:|---|
| `cnn_gru_attn_10mb.pt` | 15.71 MiB | PyTorch 원본 가중치 |
| `cnn_gru_attn_10mb.onnx` | 15.69 MiB | HandBridge 서버의 감정 추론 |
| `cnn_gru_attn_10mb_dynamic_int8.pth` | 4.64 MiB | 동적 양자화 실험용 PyTorch 가중치 |

원본과 양자화 파일을 바이트 단위로 비교하면 **16,471,519 → 4,870,046바이트로 약 70.4% 감소**했습니다. 파일명의 `10mb`는 개발 당시 버전명입니다. 양자화 후 정확도와 지연시간은 별도 측정이 필요합니다.

[ONNX 내보내기](Voice_Emotion_Classification/scripts/train_10mb.py#L311-L325) · [동적 양자화](Voice_Emotion_Classification/scripts/train_10mb.py#L327-L336) · [통합 서버가 불러오는 모델](https://github.com/2025HearAIFall/Model_pipeline/blob/main/backend/inference.py#L132-L165)

## 8. HandBridge 채팅방에 연결하기

10월에 팀의 시연 방향이 [모바일에서 웹으로 바뀌면서](https://github.com/2025HearAIFall/Meeting_Notes/blob/main/1016_회의록.md) 음성 감정 모델을 수어 번역과 함께 사용할 수 있도록 팀원과 통합했습니다. 6월의 FastAPI 예제는 음성 파일 한 개를 시험하는 용도였고, 최종 웹 채팅은 Flask-SocketIO로 같은 방의 참가자에게 결과를 전송합니다.

1. [브라우저](https://github.com/2025HearAIFall/Model_pipeline/blob/main/frontend/assets/script.js#L94-L132)에서 약 5초간 음성을 녹음하고 WebM 파일을 보냅니다.
2. [서버](https://github.com/2025HearAIFall/Model_pipeline/blob/main/backend/app%28서버모드%29.py#L203-L241)가 녹음 파일을 Whisper에 전달해 한국어 문장을 받아씁니다.
3. [감정 추론 모듈](https://github.com/2025HearAIFall/Model_pipeline/blob/main/backend/inference.py#L143-L163)이 같은 녹음의 MFCC를 추출하고 ONNX Runtime으로 일곱 감정의 점수를 계산합니다.
4. 서버가 문장과 추정 감정을 한 메시지로 묶으면 [채팅 화면](https://github.com/2025HearAIFall/Model_pipeline/blob/main/frontend/assets/script.js#L54-L66)에 자막과 감정이 함께 표시됩니다.

2학기 팀장으로 모델 통합과 오류 수정에 참여하고 졸업작품전 발표를 맡았습니다. 팀은 2025년 Fairday에서 장려상을 받았습니다.

[모델 통합 및 역할 분담](https://github.com/2025HearAIFall/Meeting_Notes/blob/main/1104_회의록.md) · [발표 기록](https://github.com/2025HearAIFall/Meeting_Notes/blob/main/1120_회의록.md) · [수상 기록](https://github.com/2025HearAIFall/Meeting_Notes/blob/main/README.md#L56-L58) · [웹 실행 안내](https://github.com/2025HearAIFall/Model_pipeline)

## 9. 남은 한계와 다음 실험

- **발화 끝부분의 정보** — 브라우저는 약 5초를 녹음하지만 감정 모델은 앞 128프레임만 사용합니다. 16 kHz에서 512샘플 간격으로 특징을 추출하므로 약 4.1초 분량입니다. 감정이 끝부분에서 바뀌는 문장을 골라 앞 구간만 쓸 때와 여러 구간의 예측을 합칠 때의 차이를 확인할 필요가 있습니다.
- **같은 조건에서의 평가** — 기본 모델의 68.51%와 어텐션 모델의 87.87%는 같은 테스트 세트의 결과이고, 5MB 모델의 71.54%는 검증 결과입니다. 5MB 모델과 양자화 버전도 같은 테스트 세트에서 평가해 Macro F1과 감정별 재현율을 비교해야 합니다.
- **실제 사용 환경** — 마이크 종류와 주변 소음을 바꾸어 오분류를 집계하고, 녹음 시간과 전처리·추론·메시지 전송 시간을 나눠 측정해야 합니다. 화면에 표시하는 감정은 음성에서 추정한 결과로, 화자의 실제 감정과 다를 수 있습니다.

## 10. 실험을 따라가는 순서

학습에는 Python, PyTorch, librosa, NumPy, pandas, scikit-learn, Matplotlib과 FFmpeg를 사용했습니다. 마이크 시험에는 PyAudio가 필요합니다. 원본 음성과 MFCC 배열은 별도로 준비하고, 실행 전에 각 스크립트의 Windows 절대 경로를 로컬 환경에 맞춰야 합니다.

| 순서 | 실행 파일 | 확인할 내용 |
|---|---|---|
| 1. 데이터 준비 | [convert_to_wav.py](Voice_Emotion_Classification/scripts/convert_to_wav.py) → [extract_mfcc.py](Voice_Emotion_Classification/scripts/extract_mfcc.py) | `data/raw`의 영상에서 WAV, MFCC 배열, `labels.csv` 생성 |
| 2. 데이터 분리 | [split_labels_by_speaker.py](Voice_Emotion_Classification/scripts/split_labels_by_speaker.py) | 세 CSV의 화자 ID 중복 여부와 라벨 수 |
| 3. 기본 모델 | [train.py](Voice_Emotion_Classification/scripts/train.py) → [evaluate_model.py](Voice_Emotion_Classification/scripts/evaluate_model.py) | 테스트 정확도와 감정별 분류 결과 |
| 4. 5MB 모델 | [train_5mb.py](Voice_Emotion_Classification/scripts/train_5mb.py) → [evaluate_model_5mb.py](Voice_Emotion_Classification/scripts/evaluate_model_5mb.py) | 학습 시 생성하는 검증 그래프와 별도 테스트 결과 |
| 5. 어텐션 모델 | [train_10mb.py](Voice_Emotion_Classification/scripts/train_10mb.py) | 학습·검증 후 PyTorch 가중치 저장, ONNX 내보내기, INT8 양자화 |
| 6. 실제 입력 | [마이크 시험](Real_Voice_Test/mic_emotion_test.py) · [웹 통합](https://github.com/2025HearAIFall/Model_pipeline) | 단독 마이크 시험은 기본 모델, 채팅 서버는 어텐션 ONNX 모델 사용 |

학습과 전처리 스크립트는 지정한 경로에 같은 이름으로 결과를 저장합니다. 기존 가중치와 그래프를 보존하려면 실험용 사본에서 실행하세요.
