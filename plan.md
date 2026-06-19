# ViT 과제 실행 계획 (plan)

> **목표** — CIFAR-10에서 ViT를 학습·분석하고, 모든 주장을 본인 plot으로 근거화한 리포트 제출
> **산출물** — 코드(.ipynb) · 리포트(.pdf) · 결과 그림 · 실험 로그(csv) · README
> **환경** — RTX 4090 / batch 256 / bf16 / epoch 30(최종 40) / seed 42
> **예상 총 시간** — 학습(GPU) 약 1~1.5h + 코딩·리포트 작업 별도

---

## 한눈에 보기

| Phase | 내용 | 산출 Figure | GPU 시간 | 의존 |
|:--:|---|---|:--:|:--:|
| 0 | 결정 사항 확정 | — | — | — |
| 1 | 환경 · 데이터 셋업 | Fig 1, 2 | — | 0 |
| 2 | 파이프라인 smoke test | — | ~5분 | 1 |
| 3 | Baselines (ViT · CNN) | Fig 3, 4, 8, 9 | ~6분 | 2 |
| 4 | Patch size 비교 | Fig 6 (+6b~d) | ~20분 | 3 |
| 5 | Model capacity 비교 | Fig 7 (+7b~d) | ~20분 | 3 |
| 6 | Twist (Modified ViT) | Fig 10 | ~6분 | 3 |
| 7 | CNN vs ViT 종합 + 리포트 | Fig 5 (+5b~d) | — | 3~6 |
| 8 | 제출 점검 | — | — | 7 |

---

## Phase 0 — 결정 사항 (가장 먼저)

> 이 3개를 먼저 못 박아야 뒤 실험이 일관됨. 나중에 바꾸면 재학습 발생.

- [ ] **Baseline 규모** — embedding dim ____, depth ____, heads ____
- [ ] **Capacity 변경 요소 2개** — 예: depth {2,4,6} × embedding {128,256}
- [ ] **Twist 종류 1개** — 예: CLS→mean pooling / PE 제거 / stronger aug / hybrid
- [ ] **가설 H1~H3** — 각 가설이 검증될 Figure 번호까지 지정

---

## Phase 1 — 환경 · 데이터 셋업

**할 일**
- torchvision CIFAR-10 다운로드 (`download=True`)
- split: train 45,000 / val 5,000 / test 10,000 (seed 42)
- Normalize: mean (0.4914, 0.4822, 0.4465) / std (0.2470, 0.2435, 0.2616)
- 환경 정보 표 출력 (Python·PyTorch 버전 포함)

**산출**
- Figure 1: dataset sample grid
- Figure 2: patch 분할 시각화

**완료 기준** — DataLoader가 정상 배치 반환 + Fig 1, 2 렌더 완료

---

## Phase 2 — 파이프라인 smoke test

> 본 학습 전에 **1 epoch**으로 전체 흐름(학습→로그 저장→plot)을 한 번에 검증.
> 여기서 버그를 잡아야 긴 run에서 안 터짐.

**할 일**
- ViT·CNN 각각 1 epoch만 학습
- loss/acc 기록 → csv 저장 → learning curve plot 함수 동작 확인
- confusion matrix · wrong prediction 함수 동작 확인

**완료 기준** — 모든 plot 함수가 에러 없이 그림을 출력

---

## Phase 3 — Baselines

**할 일**
- ViT baseline (patch 4, Phase 0 규모) 30 epoch 학습
- CNN/ResNet baseline 30 epoch 학습
- 두 모델의 param count · training time 기록

**산출**
- Figure 3: ViT learning curve (train loss / val acc / train vs val acc)
- Figure 4: CNN learning curve
- Figure 8: confusion matrix
- Figure 9: correct / wrong prediction examples

**완료 기준** — 수렴 epoch · train-val gap · 오류 최다 class를 plot에서 읽을 수 있음

> **주의** — test acc만 있고 learning curve 없으면 −10, confusion matrix 없으면 −5

---

## Phase 4 — Patch size 비교

**할 일**
- patch size 2 / 4 / 8 / 16 중 **최소 3개** 학습 (그 외 설정은 baseline 고정)
- 각 run의 token 수 · accuracy · training time을 표로 정리

**산출**
- Figure 6: patch size별 test accuracy bar
- Figure 6b: training time bar / 6c: token 수 bar / 6d: train-val curve

**완료 기준** — accuracy 해석에 token 수·시간·misclass 중 **둘 이상**이 함께 붙음

> **주의** — patch 2는 token 256개로 가장 느림(전체 시간의 큰 비중). 시간 부족 시 2를 마지막에.

---

## Phase 5 — Model capacity 비교

**할 일**
- Phase 0에서 정한 **2요소** 조합으로 4~5개 run 학습
- 각 run의 param count · training time · train-val gap 기록

**산출**
- Figure 7: param count vs accuracy scatter
- Figure 7b: training time vs accuracy / 7c: train-val gap bar / 7d: learning curve

**완료 기준** — "크게 = 항상 좋음?" / "overfitting 먼저 나타나는 조건"을 plot으로 답함

> **주의** — lr·batch 변경은 capacity 실험 아님. depth·embedding·head 등 구조 변경이어야 함.

---

## Phase 6 — Twist (Modified ViT)

**할 일**
- Phase 0에서 정한 twist 적용 모델 학습
- baseline과 동일 조건에서 비교 (twist 효과만 분리)

**산출**
- Figure 10: twist 근거 plot (twist 종류에 맞게)

**완료 기준** — twist가 epoch/lr/batch 변경이 아닌 구조·토큰·PE·aug·hybrid·viz 변경

> **주의** — baseline 없이 twist만 하면 최대 60점.

---

## Phase 7 — CNN vs ViT 종합 + 리포트

**할 일**
- Phase 3 결과로 CNN vs ViT 비교 plot 생성
- `ViT_실험설계_템플릿.md`의 빈칸을 결과·해석으로 채움
- Discussion에서 H1~H3 검증 + 한계 서술

**산출**
- Figure 5: accuracy bar / 5b: confusion matrix / 5c: param bar / 5d: training time bar

**완료 기준** — 모든 해석 문장에 대응 Figure 번호가 붙어 있음

---

## Phase 8 — 제출 점검

- [ ] Figure 1~10 모두 존재 + 번호·caption
- [ ] 모든 해석이 plot/table 근거
- [ ] learning curve · confusion matrix · wrong prediction 포함
- [ ] param count 또는 training time 포함
- [ ] README에 실행 방법·환경·실험 목록
- [ ] 제출물 5종: 코드 · 리포트(.pdf) · 그림 · 로그 · README

---

## 진행 보드

```
Phase 0  결정      [ ]
Phase 1  셋업      [ ]
Phase 2  smoke     [ ]
Phase 3  baseline  [ ]
Phase 4  patch     [ ]
Phase 5  capacity  [ ]
Phase 6  twist     [ ]
Phase 7  리포트    [ ]
Phase 8  제출      [ ]
```

---

## 감점 요약 (상시 참고)

| 문제 | 감점 |
|---|---|
| plot 없는 성능 해석 | 해당 해석 0점 |
| baseline 없이 twist만 | 최대 60점 |
| learning curve 없음 | −10 |
| confusion matrix 없음 | −5 |
| 실험 조건 누락 | −5 ~ −15 |
| 외부 결과를 본인 것처럼 | 0점 가능 |
| README 문장만 요약 | 최대 40점 |
