# ECF-YOLOv7-tiny Real-IAD 실행

## 공식 소스와 비교 범위

공식 저장소의 커밋 `3c336a8a8d94e85783ec16b8e6b38da922ab626c`와 `cfg/training/ecf-yolov7-tiny.yaml`을 사용한다. 이 설정은 `tiny-s`와 별개인 ECF-YOLOv7-tiny다. 논문은 WACV 2025 학회 논문이며 기획서의 Q1 저널 조건과 차이가 있다. 현재 결과는 팀 후보 모델의 기술 검증이다. [공식 저장소와 논문 링크](https://github.com/dbacea/ecf-yolov7-tiny/tree/3c336a8a8d94e85783ec16b8e6b38da922ab626c)

Python 3.12.3, Torch 2.5.1+cu124, torchvision 0.20.1+cu124, NumPy 1.26.4 공통 환경에서 공식 `train.py` import와 47클래스 모델 초기화를 통과했다. 공식 requirements의 NumPy `<1.24` 제약과 기존 Python 3.10 레시피는 별개다. 공통 런처가 공식 COCO 데이터셋 경로를 사용하지 않아 공식 로더의 오래된 데이터 처리 의존성을 통과할 필요가 없다. 검증한 CUDA 경로에는 별도 환경이나 upstream 수정이 필요하지 않았다. 초기화에서 공식 `torch.meshgrid`의 향후 API 변경 경고가 나왔다.

## 공통 입출력과 학습

`train_ecf_yolov7_tiny.py`는 공식 `train.py`에서 가져온 Model, ComputeLossOTA, EMA, cosine 계수와 공식 NMS를 사용한다. 실제 반복·로더·Validation·체크포인트는 공통 비교 런처가 관리한다. 공식 standalone 학습기의 COCO cache, 자동 anchor 조정, 가중치 다운로드, W&B와 중복 평가를 우회한다. 모델은 무작위 초기화하며, FP32와 SGD/Nesterov, 물리 배치당 업데이트 1회를 사용한다. 공식 고정 anchor 및 손실 스케일링을 유지한다.

- 원본 이미지 전체의 448×448 공통 letterbox를 사용한다. 공식 로더 letterbox, 추가 resize, multiscale을 적용하지 않는다.
- 어댑터의 RGB `uint8 NCHW`와 라벨 `[batch, class, cx, cy, w, h]`를 사용하며 클래스 ID는 0–46이다. Box 좌표는 448 canvas 기준 normalized CXCYWH다. 학습기에서 `float / 255`를 한 번만 적용한다.
- Mosaic, MixUp, 상하·좌우 Flip, HSV, translate, scale, copy/paste 등 이미지 증강을 끈다.
- Validation은 공식 class-aware NMS(confidence 사전 필터 0.001, IoU 0.65)를 적용하고 공통 Geometry로 원본 XYXY를 복원한 뒤 최대 100개를 사용한다. epoch별 COCO mAP로 체크포인트를 선택한다. 사전 필터는 운영 임계값 보정과 별개다.
- 선택된 Train 21,000장, Validation 4,500장 모두 47클래스를 포함하며 이미지·참조 마스크 누락은 0건이었다. Validation 정상 3,106장에 대해 독립 평가 승인이 없어 아래 실행은 기존 MV 정상 박스를 사용하는 진단 모드다.

## 소규모 검증

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  .venv/bin/python project/scripts/train_ecf_yolov7_tiny.py \
  --smoke --diagnostic --batch-size 2 --epochs 50
```

RTX 3070에서 실제 Train 2장(클래스 42, 21)의 CUDA forward, OTA loss(배치 합산 0.241769), backward, SGD bias 변경을 확인했다. 피크 VRAM은 PyTorch 할당 1,623.1 MiB 및 예약 1,660.0 MiB였다. 정상·불량 Validation 각각 1장에서 12,348×52 decode 출력과 정답 박스 원본 좌표 왕복 오차 0.002 px 이내를 확인했다. 1스텝 초기 모델은 기준 confidence 필터에서 검출이 0건이었고, 검증용 0.000001에서 두 표본 모두 NMS 후 원본 좌표의 유효 박스 300개가 나왔다. 이 낮은 점수 필터는 smoke 검증에만 사용했다.

## 전체 학습

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  .venv/bin/python project/scripts/train_ecf_yolov7_tiny.py \
  --train --diagnostic --batch-size 2 --epochs 50
```

학습은 에포크당 10,500 Train 스텝과 Validation 4,500장을 수행한다. 저장 경로는 `workspace/ecf_yolov7_tiny_runs/`이며 MV의 디스크 검사, 최신·Validation 최고 체크포인트 보존, 디스크 부족 안전 정지를 적용한다. Test 평가와 전체 Validation 에포크는 이번 검증에서 실행하지 않았다.
