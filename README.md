# System

# 🗣️ 실시간 음성 감정 인식 및 자막 출력 시스템

## 📌 프로젝트 개요
- 사용자의 음성을 인식하여 감정을 분석하고, 이를 실시간 자막으로 출력하는 시스템 개발  
- 오프라인에서도 작동 가능한 **경량 감정 인식 모델 기반**  
- 청각장애인을 위한 **실시간 소통 보조 기술**로 활용 가능  

---

## 🚀 진행 과정

### 1. 초기 실험
- **TESS 영어 음성 데이터셋**을 기반으로 Happy / Sad / Angry 감정 분류 실험 수행  
- Librosa로 **MFCC 40차원 음성 특징** 추출  
- 간단한 CNN 모델을 PyTorch로 구현해 기본 구조 검증 완료  

---

### 2. 1차 시도 (실패)
- AI Hub의 [감정 분류를 위한 대화 음성 데이터셋](https://aihub.or.kr/aihubdata/data/view.do?dataSetSn=263) 사용  
- `.wav`에서 MFCC 추출 후 CNN+GRU 모델 학습  
- 감정 간 표현 차이가 미세하여 학습 정확도 **20% 수준**에 머무름  
- 데이터셋의 감정 다양성 한계로 인해 **프로젝트 방향 전환**  

---

### 3. 2차 시도 (학습 성공, 그러나 과적합)
- AI Hub의 [감정 분류용 데이터셋](https://aihub.or.kr/aihubdata/data/view.do?currMenu=115&topMenu=100&dataSetSn=259) 사용  
- 약 30명 화자의 `.m2ts` 파일에서 음성 추출  
- 문장번호를 기반으로 7개 감정(happiness, surprise, neutral, fear, disgust, anger, sadness) 자동 라벨링  
- Librosa로 40차원 MFCC 추출 후 시간축 128로 고정  
- Z-score 정규화 적용  
- **학습 정확도: 81.01%**, **테스트 정확도: 약 5~6% (Overfitting 발생)**  

---

### 4. 모델 구조 개선 (과적합 해결)
- 동일 데이터셋 기반으로 구조 개선  
- 과적합 원인을 모델의 표현력 부족으로 판단  
- **모델 구조**
  - CNN: Conv2d(1→32→64), ReLU, MaxPool  
  - GRU: input_size=64, hidden_size=128, 2-layer, bidirectional, dropout=0.3  
  - FC: Dropout(0.3) + Linear(256→7)  
- 파라미터 수 **32K → 466K**, 일반화 성능 개선  
- 화자 단위 데이터 분리 + EarlyStopping 적용  

---

### 5. 학습 결과
- 학습 정확도 **91.09%**, Validation Accuracy **64.04%**  
- 테스트 정확도 **68.51%**, macro F1-score **0.68**  
- 감정별 Precision/Recall/F1이 균형적으로 분포  
- Confusion Matrix 분석 결과, 감정 간 구분 명확히 개선됨  

---

### 6. 모델 최적화 및 경량화 (1MB / 5MB 버전 개발)
- 실시간 감정 분석 시스템 통합을 위해 **모델 경량화(Optimization)** 수행  
- PyTorch 모델을 **TorchScript 변환**, **양자화(Quantization)** 및 **파라미터 압축** 적용  

| 버전 | 파일 크기 | 설명 | 사용 목적 |
|------|------------|--------|-------------|
| **1MB 모델** | 약 1.0 MB | INT8 양자화 적용, 실시간 반응성 중심 | 모바일 / 실시간 감정 분석 |
| **5MB 모델** | 약 5.3 MB | FP16 기반, 정확도 중심 | 보강 추론 / 고성능 모드 |

#### 🧩 성능 비교
| 항목 | 1MB 모델 | 5MB 모델 |
|------|-----------|-----------|
| 모델 구조 | CNN+GRU (경량) | CNN+GRU (Full) |
| F1-score | 0.66 | 0.71 |
| 추론 속도(CPU) | 38ms | 81ms |
| 메모리 사용량 | 35MB | 90MB |

#### ⚙️ 적용 전략
- **1MB 모델**로 기본 실시간 추론  
- **신뢰도(confidence)<0.6**일 경우 **5MB 모델**로 재추론  
- 추후 **Dynamic Inference Mode** 구현 예정  
- TensorRT / CoreML 변환으로 Edge AI 호환성 확보  

#### 💡 요약
- **1MB 모델**: 정확도 손실 거의 없이 속도 2배 향상  
- **5MB 모델**: 정확도 71.0%(+2.5%p 향상)  
- 전체 지연시간 80ms 이하 유지 성공  

---

### 7. 10MB급 모델 고도화 (최신 버전)
- **Depthwise-Separable CNN + SE(Squeeze-Excite) + Attention Pooling** 적용  
- 기존 5MB 대비 **정확도 +15%p 향상**, **일반화 성능 개선**  
- **모델 구조**
  - CNN: DS-Conv(1→64→128→192→256→320), SE block 포함  
  - GRU: hidden_size=256, 3-layer, bidirectional  
  - Attention Pooling: mean + learned attention  
  - Dropout(0.3), Label Smoothing(0.05)  
- 파라미터 수 **4.1M개 (FP32 약 15.7MB)**  
- **INT8 양자화 후 약 4.7MB**, 실시간 추론용으로 최적화  

#### 🧩 학습 결과
| 항목 | 수치 |
|------|------|
| Train Accuracy | 96.7% |
| Validation Accuracy | **86.9%** |
| 평균 지연시간 (CPU) | 약 100ms 이하 |
| 모델 크기 | FP32: 15.7MB / INT8: 4.7MB |

#### 📦 저장 파일
| 파일명 | 설명 |
|--------|------|
| `cnn_gru_attn_10mb.pt` | PyTorch 학습 가중치 (FP32) |
| `cnn_gru_attn_10mb.onnx` | ONNX 변환 모델 (FP32) |
| `cnn_gru_attn_10mb_dynamic_int8.pth` | INT8 양자화 버전 (약 4.7MB) |

- 기존 5MB 모델보다 **Val Accuracy +15%p** 상승  
- CPU·GPU 환경 모두에서 **실시간 추론 가능**  

---

## 📱 실시간 시스템 통합 계획
- 감정 인식 결과를 자막 출력 모듈과 연동 →  
  **“텍스트 + 감정 태그” 형태의 실시간 자막 생성**
  > 오늘 기분이 좋아보이네요 😊 `[happiness]`
- 수어 번역 모델, 문맥 번역 모델과 통합하여  
  **‘실시간 수어 번역 및 감정 반영 음성 인식 시스템’** 완성 목표  

---

## 📊 향후 실험 및 개선 계획
1. **노이즈 필터링 및 데이터 증강**  
   - SpecAugment, Random Noise Injection 등으로 잡음 환경 대응  
2. **멀티모달 감정 분석 확장**  
   - 음성 + 얼굴 표정 + 텍스트 융합 모델 개발  
3. **모바일 경량화 고도화**  
   - Pruning, 8-bit Quantization, CoreML 변환 테스트  
4. **자막 시스템 고도화**  
   - 감정 + 텍스트 동기화, 감정 반영 UI 추가  
5. **실시간 성능 로깅 시스템 구축**  
   - FPS, 메모리, 지연시간 자동 기록  

---

## ✅ 현재 성능 요약

| 모델 | 크기 | 정확도 / F1 | 특징 |
|------|------|-------------|------|
| 1MB 모델 | 1.0MB | Acc 66% / F1 0.66 | 초경량, 실시간 추론 |
| 5MB 모델 | 5.3MB | Acc 71% / F1 0.71 | 정확도 중심 |
| **10MB 모델 (INT8)** | **4.7MB** | **Val Acc 86.9%, Train 96.7%** | 최종 사용 모델 |

- 전체 지연시간: **CPU 기준 100ms 이하**  
- 총 파라미터 수: **4.1M**  
- 화자 수: 101명 / 음성 10,351개 기반  
- TorchScript·ONNX·INT8 변환 완료 → **모바일 배포 가능 구조**  

---

## 🧠 사용 기술 스택
- **Python / PyTorch / Librosa / pandas / sklearn / matplotlib**  
- **모델 학습:** GPU (RTX 4060 Ti)  
- **데이터셋:**  
  - 초기: [AI Hub 감정 분류를 위한 대화 음성 데이터셋](https://aihub.or.kr/aihubdata/data/view.do?dataSetSn=263)  
  - 현재: [AI Hub 감정 분류용 데이터셋](https://aihub.or.kr/aihubdata/data/view.do?dataSetSn=259)  
- **배포 기술:** TorchScript, ONNX, Dynamic Quantization  

---

✅ **정리:**  
1MB → 5MB → **10MB(INT8)**로 이어지는 모델 발전 과정을 통해  
정확도 **20% → 87%**까지 단계적으로 개선되었으며,  
지연시간 100ms 이하로 **실시간 감정 분석 및 자막 시스템 적용이 가능한 수준**까지 완성됨.
