# MCDD의 Real-IAD 독립 구현

## 근거와 확인 한계

- 논문 DOI는 10.1109/TIM.2025.3602566이며 IEEE 문서 번호는 11151817이다. 이번 점검에서 IEEE 원문 및 보충자료를 확보하지 못했다. 본문 수식 번호나 보충 구현을 검증한 것으로 기록하지 않는다. [IEEE Xplore](https://ieeexplore.ieee.org/document/11151817/) · [Crossref 메타데이터](https://api.crossref.org/works/10.1109/TIM.2025.3602566)
- 저자 GitHub 공개 트리 609d301eef0eafe877e8714a50695dc5807543dc에는 README, 데이터 안내, 인용·라이선스 등만 있고 공개 릴리스는 없다. README의 TBD 명령은 실행하지 않았다. 아래 확인 사항은 저자가 공개한 구조 설명에 근거한다. [저자 저장소](https://github.com/ShawnQiuu/MCDD/tree/609d301eef0eafe877e8714a50695dc5807543dc)

| 구성 | 공개 자료에서 확인 | Real-IAD 조건 | 본문 검증 전 독립 구현 선택 |
|---|---|---|---|
| 특징 추출 | 동결 ResNet-34 처음 세 스테이지, 논문 입력 256 | RGB 전체 프레임을 공통 448 letterbox로 변환. 단일 모델과 정상 제품 Train 10,500장 | torchvision layer1/2/3과 로컬 ImageNet 가중치, ImageNet 정규화. 공식 가중치 파일 자체는 미확인 |
| CHAB | 얕은·중간 특징의 EMA 계열 융합, 깊은 특징 추가, 채널·공간 조절 | 448에서 14×14 기저 선택 | 계층별 1×1 투영과 평균 풀링, 그룹별 축 풀링·국소 조절, 깊은 특징 합, 전역 채널 및 공간 게이트. 공식 EMA 내부식과 기저 폭 미확인 |
| NAFE | PixelShuffle, 평균·최대 공간 풀링, 학습 가능한 attention-gated Gaussian noise. 보고 σ=0.2 | 검증 및 평가에서 결정적 맵 사용 | σ를 0.2로 초기화하고 학습 중에만 가산. noise의 학습 가능 항, 게이트의 부호·정확한 위치 미확인 |
| HPR 및 Hilbert | Visual Mamba 계열 양방향 글로벌 분기와 그래프 어텐션 로컬 분기 합산 | 실제 특징 격자 28/56/112 정사각을 사용 | PyTorch 입력 의존 대각 SSM에 독립 정·역 방향 파라미터 사용. 표준 Hilbert를 상위 2의 거듭제곱 격자에서 만든 뒤 바깥 좌표를 제거하고 역순열로 복원. 원 논문의 스캔 방향·가중치·경계 조건 미확인 |
| 로컬 그래프 | 그래프 어텐션 합성곱으로 근거리 상관 모델링 | 희소 가장자리만 저장 | 유효한 8방향 격자 이웃과 자기 연결, 안쪽 차수 최대 9. 콘텐츠 k-NN 여부, 이웃 반경, 어텐션 식, 계층 간 간선 정의 미확인 |
| 손실 | 동결 특징과 학습 투영 특징 간 3계층 제곱 오차 제약 및 복원 | 공통 패딩 마스크는 평가에 적용 | CHAB 기저에서 복원 단계와 별도 투영 헤드를 두고 계층별 평균 MSE 합. 복원은 계층별 평균 cosine distance 합, 제약 가중치는 1.0. 원 논문의 결합식·가중치·정규화 미확인 |
| 점수 | 디코더 복원으로 픽셀·영상 점수를 계산 | 원본 격자 복원, 패딩 제외, Val에서만 임계값, 제품 C1~C5 Max | 계층별 cosine distance를 448에 올려 동일 가중 평균하고 유효 영역 최대값을 영상 점수로 사용. 공식 맵 결합·평활화·영상 집계 미확인 |

그래프 정의, 스캔 세부 사항, 학습 목표와 점수의 선택은 성능 및 이상 위치를 바꿀 수 있다. 이 구현은 공개 구조에 근거한 독립 구현이며, 논문 수치 재현 또는 공식 구현과의 동등성이 확인되지 않았다. 보고 결과에는 이 구분을 명시한다.

## 256과 448의 격자 및 메모리

| 입력 | CHAB 기저 | ResNet-34 스테이지 | 디코더 Hilbert 길이 | 로컬 유효 간선 |
|---|---|---|---|---|
| 256 | 8×8 | 64×64, 32×32, 16×16 | 256, 1,024, 4,096 | 2,116, 8,836, 36,100 |
| 448 | 14×14 | 112×112, 56×56, 28×28 | 784, 3,136, 12,544 | 6,724, 27,556, 111,556 |

길이와 간선은 디코더 실행 순서다. 448의 Hilbert 순회는 각각 32/64/128 격자에서 유효 좌표만 추린다. 잘린 격자에서 모든 좌표가 정확히 한 번 나타나며 양방향 순열은 원래 좌표에 복원된다. 각 격자에 Manhattan 거리 1을 넘는 전환이 5개 있고 최대 거리는 각각 7, 15, 31이다. 이 경계 동작은 CPU 인덱스에서 확인했다.

로컬 분기는 9개 이웃 방향의 마스크된 점수를 사용하므로 점수 공간은 `O(9HW)`다. 112×112의 FP32 점수 버퍼 한 개는 약 0.43 MiB이며, 전체 쌍 조합은 약 600 MiB다. 채널별 값·그래디언트와 SSM 중간 텐서, 백본 활성화는 이 수치에 포함되지 않는다. CUDA 실측 피크는 아래 GPU 검증 기록을 참조한다.

## CPU에서 검증한 범위

기존 Python 3.12.3, Torch 2.5.1+cu124, torchvision 0.20.1+cu124, NumPy 1.26.4를 사용했다. 설치나 환경 수정 없이 64×64 합성 이미지에서 동결 백본, 복원·manifold loss, backward와 AdamW 업데이트, 평가 시 결정적 score map을 검증한다. 작은 합성 Validation 배치로 MV의 원본 맵 복원, 패딩 제외, 이미지·픽셀 지표, C1~C5 Max, Validation 임계값, 임시 파일 정리를 점검한다. MV가 호출하는 NumPy 2의 `trapezoid`는 NumPy 1.26에서 평가 호출 동안 동일 적분 방식의 `trapz`로 연결한다.

```bash
cd /path/to/relearn
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  .venv/bin/python -m pytest -q tests/test_mcdd.py
```

## RTX 3070의 실제 448 검증

공식 torchvision ResNet-34 ImageNet state dict를 사용했다. 이 작업 폴더에서는 Git 제외 경로 `workspace/inputs/weights/resnet34-b627a593.pth`에 보관하고 SHA-256 `b627a593bcbe140c234610266fe4f8ae95ea42fc881d091c9b6052e6b1d0590f`를 확인했다. 이 실행기는 가중치를 자동 다운로드하지 않는다. 분기에는 PyTorch 연산만 사용하므로 Mamba 확장이나 휠을 설치할 필요가 없다. 향후 별도 Mamba backend를 선택할 경우에는 격리 환경에서 해당 CUDA 연산의 forward/backward를 먼저 검증한다.

```bash
cd /path/to/relearn
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  .venv/bin/python project/scripts/train_mcdd.py smoke \
  --config project/configs/mcdd.json --device cuda \
  --data-root /path/to/MV/dataset \
  --encoder-weights workspace/inputs/weights/resnet34-b627a593.pth
```

실제 Train 정상 제품 한 장, batch 1, FP32에서 forward, loss, backward, AdamW 업데이트 한 번을 검증했다. 총 loss는 3.749205, 복원 loss 3.055978, manifold loss 0.693227이다. 피크 VRAM은 PyTorch 할당 150.36 MiB, 예약 164.00 MiB다. 정상·불량 Validation 각 한 장의 448×448 score map이 각각 1024×1024 원본 좌표로 복원됐고 전 영역의 값이 유한했다. 두 실제 표본은 정사각형이며, 비정사각형 입력의 패딩 제외는 합성 CPU 테스트에서 별도로 검증했다. 실제 백본 및 복원 특징 맵은 64×112×112, 128×56×56, 256×28×28이고, CHAB 기저는 32×14×14다. CUDA에서 사용한 디코더 Hilbert 길이는 784, 3,136, 12,544였다.

`workspace/mcdd_runs/run_20261201T011032_1a8f4d607fdf4b8ca19cccbc1f7f15b6/smoke.json`에 결과가 있다. 첫 실행은 공통 Train 어댑터 배치에서 평가용 `records` 키를 기대해 `KeyError`로 종료됐다. 기존 Train 배치의 `path`로 원본 레코드를 확인하도록 수정한 뒤 통과했다. 448 해상도를 유지했다.

## 전체 학습 명령

기존 선정 CSV와 joined CSV에서 분할·라벨·원본 경로가 일치하는지 확인했다. Train은 10품목 각 1,050장으로 총 10,500장이고 Validation은 4,500장이다. Train과 Validation의 이미지 및 참조 마스크 파일 누락은 0건이다. GPU 단일 배치와 Validation 표본 2장까지만 실행했다.

```bash
cd /path/to/relearn
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  .venv/bin/python project/scripts/train_mcdd.py train \
  --config project/configs/mcdd.json --device cuda \
  --data-root /path/to/MV/dataset \
  --encoder-weights workspace/inputs/weights/resnet34-b627a593.pth
```

기본 설정은 batch 2, 50에포크다. `smoke` 검증은 batch 1을 사용한다. MV 디스크 검사, 최신·Validation 최고 체크포인트 보존, 검증 임시 맵 정리 정책이 적용된다. 재개는 `--resume`으로 명시한다. `evaluate --split test`는 체크포인트 SHA-256 및 Validation ID에 묶인 Threshold bundle을 요구한다. 전체 학습, 전체 Validation 지표 계산, Test 평가는 이번에 실행하지 않았다.
