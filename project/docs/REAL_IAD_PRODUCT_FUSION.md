# Real-IAD 제품 단위 퓨전

C1–C5의 시점별 점수에서 제품별 최댓값을 구한다. Validation에서 여섯 모델 중 세 모델을 고르는 20개 조합을 비교했다. 모델별 점수를 로지스틱 회귀로 보정하고 공통 가중치와 품목별 가중치를 비교했다. 미검률 5% 이하에서 제품 Micro F1이 가장 높았던 품목별 가중치 설정은 RT-DETRv2-S, Dinomaly-Small, MCDD를 결합했다.

| 평가 범위 | 제품 수 | 미검률 | 제품 Micro F1 |
| --- | ---: | ---: | ---: |
| 설정 선택에 사용한 Validation | 900 | 4.67% (21/450) | 91.67% |
| 고정 설정을 적용한 기존 검토 Test | 900 | 6.67% (30/450) | 89.89% |
| 고정 설정을 적용한 Canonical Test 후보 | 609 | 8.36% (29/347) | 91.79% |

후보 목록에서 기존 Train·Validation·Test와 제품 ID, 원본 경로 또는 이미지 해시가 겹치는 제품을 제외했다. Dinomaly-Small 체크포인트의 전체 학습·선택 이력을 확인해야 후보 평가의 독립성을 판단할 수 있다. 두 Test 범위 모두 미검률 목표 5%를 넘겼다.

## 실행 순서

공통 Real-IAD 목록과 이미지, 모델별 체크포인트 및 upstream 소스, 기존 검토 자료가 필요하다. 각 스크립트의 `--help`에서 인자와 기본 경로를 확인할 수 있다.

1. `prepare_fusion_holdout.py`로 후보 목록을 고정한다.
2. `score_product_fusion.py`로 모델별 Validation 점수를 산출한다. 기존 다수결 비교용 RT-DETRv2-S 표는 `--legacy-rtdetrv2`로 별도 산출한다.
3. `fit_product_fusion.py`에 Validation 점수, 고정 후보 목록, `--legacy-rtdetr`로 RT-DETRv2-S 표, `--legacy-dinomaly-errors`로 기존 Dinomaly 오류 CSV를 전달한다.
4. `score_product_fusion.py --holdout-manifest`로 후보를 채점하고 `apply_product_fusion.py`로 Validation에서 동결한 설정을 적용한다.
5. 기존 Test를 탐색하려면 `review_product_fusion.py --downloads`로 기존 검토 자료를 읽고, `score_product_fusion.py --reviewed-test`로 채점한 뒤 `compare_reviewed_product_fusion.py`로 판정 변화를 비교한다.
