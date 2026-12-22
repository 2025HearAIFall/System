# HearAI | 음성 감정 분류

[HandBridge](https://github.com/2025HearAIFall)에서 음성을 자막으로 표시할 때 말투에 담긴 감정을 함께 전달하기 위한 모델입니다. 16 kHz 음성에서 40차원 MFCC를 추출해 분노·혐오·공포·행복·중립·슬픔·놀람 중 하나를 추정합니다.

**담당** [임승우](https://github.com/WooSeung00) · 음성 감정 모델 개발 및 팀 통합 파이프라인 공동 구현

[학습 코드](https://github.com/2025HearAIFall/System/tree/main/Voice_Emotion_Classification/scripts) · [모델 파일](https://github.com/2025HearAIFall/System/tree/main/Voice_Emotion_Classification/model) · [웹 통합 코드](https://github.com/2025HearAIFall/Model_pipeline)

## 모델과 평가 결과

| 모델 | 평가 데이터 | 개발 당시 기록한 성능 |
|---|---|---|
| CNN-GRU | 테스트 세트 | 정확도 **68.51%**, Macro F1 **0.68** |
| DS-Conv + 양방향 GRU + Attention Pooling | 검증 세트 | 정확도 **86.9%** |

두 점수는 서로 다른 데이터 분할에서 측정했습니다. 개선 모델의 테스트 정확도와 INT8 변환 후 정확도는 이 표에 포함하지 않았습니다.

### 모델을 개선한 과정

초기 실험에서는 학습 정확도가 81.01%였지만 테스트 정확도는 약 5~6%에 그쳤습니다. 이후 화자를 기준으로 데이터를 분리하고, 검증 정확도를 기준으로 학습을 멈추도록 했습니다. 데이터 구성과 모델이 함께 바뀌어 각 변경의 효과를 따로 측정하지는 못했습니다.

- **CNN-GRU** — CNN으로 음성 특징을 추출하고 양방향 GRU로 시간에 따른 변화를 학습했습니다.
- **어텐션 모델** — 학습 중에 MFCC 계수와 시간 구간 일부를 가리는 SpecAugment를 적용했습니다. 시간축 전체의 단순 평균과 각 시점의 중요도를 반영한 가중 평균을 결합해 감정을 분류했습니다.

[기본 모델 평가 코드](https://github.com/2025HearAIFall/System/blob/main/Voice_Emotion_Classification/scripts/evaluate_model.py) · [개선 모델 학습 코드](https://github.com/2025HearAIFall/System/blob/main/Voice_Emotion_Classification/scripts/train_10mb.py)

## 데이터 구성

[AI Hub 감정 분류용 데이터셋](https://aihub.or.kr/aihubdata/data/view.do?dataSetSn=259)을 사용했습니다. 등록된 파일명에서 화자 ID를 추출해 같은 화자가 여러 세트에 들어가지 않도록 분리했습니다.

| 구분 | 화자 ID 범위 | 화자 ID 수 | 라벨 수 |
|---|---|---:|---:|
| 학습 | 000–069 | 70 | 7,163 |
| 검증 | 070–084 | 15 | 1,613 |
| 테스트 | 085–099 | 15 | 1,575 |
| **합계** | **000–099** | **100** | **10,351** |

위 표는 [공개 CSV](https://github.com/2025HearAIFall/System/tree/main/Voice_Emotion_Classification/data)와 [화자 분할 코드](Voice_Emotion_Classification/scripts/split_labels_by_speaker.py#L12-L23) 기준입니다. 학습 코드는 MFCC 파일이 존재하는 항목만 불러옵니다.

## 웹 추론과 경량화

[통합 서버](https://github.com/2025HearAIFall/Model_pipeline/blob/main/backend/inference.py#L132-L165)는 ONNX Runtime의 CPU 실행 환경에서 감정을 분류합니다. MFCC를 정규화하고 시간축을 128프레임으로 맞춘 뒤, 모델 출력에서 확률이 가장 높은 감정 하나를 선택합니다.

| 파일 | 크기 | 용도 |
|---|---:|---|
| `cnn_gru_attn_10mb.pt` | 15.71 MiB | 개선 모델의 PyTorch 가중치 |
| `cnn_gru_attn_10mb.onnx` | 15.69 MiB | 웹 통합 서버에서 불러오는 ONNX 모델 |
| `cnn_gru_attn_10mb_dynamic_int8.pth` | 4.64 MiB | GRU와 Linear 계층을 동적으로 양자화한 별도 PyTorch 가중치 |

[변환 코드](https://github.com/2025HearAIFall/System/blob/main/Voice_Emotion_Classification/scripts/train_10mb.py#L311-L336)에서 ONNX 내보내기와 동적 양자화를 각각 수행합니다. 파일명에 들어 있는 `10mb`는 모델 버전을 구분하는 이름입니다.

## 실험을 따라가려면

1. 원본 음성 데이터를 별도로 준비하고 각 스크립트의 로컬 경로를 실행 환경에 맞게 지정합니다.
2. `convert_to_wav.py`와 `extract_mfcc.py`로 음성을 변환하고 특징과 라벨을 생성합니다.
3. `split_labels_by_speaker.py`로 화자별로 분할한 뒤 위 표와 비교합니다.
4. 기본 모델은 `train.py`와 `evaluate_model.py`로 학습·평가합니다. 개선 모델의 학습·검증과 내보내기는 `train_10mb.py`에 있습니다.

저장소의 `Real_Voice_Test`와 `Emotion_Webpage_Test`는 기본 모델을 사용하는 단독 시험용 예제입니다. 최종 웹 채팅의 음성 처리는 [Model_pipeline](https://github.com/2025HearAIFall/Model_pipeline)에서 확인할 수 있습니다.
