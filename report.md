# Vision Transformer 리포트
### CIFAR-10 Image Classification — 구조적 특성과 성능 분석

> 모든 수치·그림은 본 저장소의 코드(`src/`)로 **직접 학습**해 얻은 결과이며, 외부 결과를 인용하지 않았습니다.
> 모든 성능 주장은 대응하는 Figure/Table을 근거로 합니다. 그림은 `res/`에 저장되어 있고 이 문서에 임베드됩니다.

---

## 0. 실험 환경

| 항목 | 값 |
|---|---|
| Python | 3.11.11 |
| PyTorch | 2.6.0+cu124 |
| torchvision | 0.21.0+cu124 |
| GPU | NVIDIA GeForce RTX 4090 (24GB) |
| CUDA / cuDNN | 12.4 / 9.1.0 |
| Batch size | 256 |
| Epoch | 30 (모든 실험 공통) |
| Learning rate | 3e-4 (cosine annealing + 3-epoch warmup) |
| Optimizer | AdamW |
| Weight decay | 0.05 (ViT/Hybrid) · 5e-4 (CNN) |
| Loss | CrossEntropy |
| Precision | bfloat16 autocast |
| Random seed | **42 (전 실험 고정)** |

| 데이터 설정 | 값 |
|---|---|
| Dataset | CIFAR-10 (10 class, 32×32 RGB) — 공식 CIFAR-10, Hugging Face 미러(`uoft-cs/cifar10`)에서 취득 |
| Split | train 45,000 / val 5,000 / test 10,000 (`torch.Generator(seed=42)` 고정 분할) |
| Normalize mean | (0.4914, 0.4822, 0.4465) |
| Normalize std | (0.2470, 0.2435, 0.2616) |
| Augmentation | **baseline·실험1~5는 미적용**(normalize만) — 과적합/일반화 격차를 노출시키기 위함. augmentation은 **§7.2 ablation에서 train-only로 적용·분석**(crop+flip) |

> **데이터 출처 주석.** 과제 참고링크의 CIFAR-10 공식 서버(cs.toronto.edu)가 ~17KB/s로 사실상 불통이라, **바이트 동일한 공식 CIFAR-10**을 Hugging Face 미러에서 받았습니다. 클래스별 정확히 train 5,000 / test 1,000으로 균등(표준 CIFAR-10 특성)함을 확인했습니다.

---

## 1. Introduction

**과제 목표.** CIFAR-10에서 Vision Transformer(ViT)를 직접 학습하고, CNN과 비교하며, patch size·model capacity·구조 변형(twist)이 성능과 학습 동역학에 어떻게 작용하는지를 **모두 본인 plot으로 근거화**해 분석한다.

**ViT vs CNN (요지).** CNN은 작은 필터의 국소 수용영역과 translation equivariance라는 **강한 inductive bias(locality)** 를 구조에 내장한다. ViT는 이미지를 패치 토큰열로 만들어 self-attention으로 전 패치 관계를 학습하므로 가정이 거의 없는 대신 **더 많은 데이터를 요구**한다. CIFAR-10은 32×32의 작은 저해상도·소규모 데이터셋이라 이 차이가 두드러진다.

**검증할 가설 (각 가설의 검증 Figure를 미리 지정).**

- **H1.** patch size가 작을수록(=token 수가 많을수록) test accuracy가 높아진다. → **Figure 6**
- **H2.** ViT는 작은 데이터셋에서 train accuracy는 1.0까지 오르지만 val/test는 CNN보다 낮고, train–val gap이 크다(과적합). → **Figure 3, 5**
- **H3.** 모델 용량을 키우면 train accuracy는 오르지만, 작은 데이터셋에서는 val 향상이 한계에 부딪히고 **과적합(gap)이 성능 향상보다 먼저** 나타난다. → **Figure 7**
- **(Twist 가설)** CNN의 우위가 "conv tokenizer(locality)" 때문이라면, patch embedding을 conv stem으로 바꾼 Hybrid가 **param 동일 조건에서** ViT를 개선해 CNN 쪽으로 격차를 좁힐 것이다. → **Figure 10**
- **H4.** Data augmentation(train-only crop+flip)은 ViT의 train–val gap을 줄이고 val/test accuracy를 높일 것이다. → **Figure 11a, 11c**
- **H5.** conv stem의 효과는 overfitting이 augmentation으로 통제된 환경에서 더 명확해질 것이다(Δ_aug > Δ_noaug). 이는 §7.2가 검증하는 §7.1의 명시된 한계이다. → **Figure 11a, 11f**
- **H6.** embed 고정 시 head 수는 param-neutral이라 acc·gap 영향이 depth/embed보다 작고, head_dim이 과소해지는 지점(heads=16)에서만 소폭 저하될 것이다. → **Figure 7e**
- **H7.** CNN 우위가 학습된 결정 함수에 있다면, DeiT distillation token으로 CNN teacher의 예측을 ViT에 전이하면 student가 no-KD 대비 개선되어 teacher 쪽으로 다가갈 것이다(§7.1 구조 이식 실패와 대조). → **Figure 12**
- **H8.** §7.3에서 KD가 무력했던 핵심 원인이 *teacher의 train 암기(acc 1.0)*라면, augmentation으로 teacher를 재학습해 train 암기를 깨면 dark knowledge가 살아나 ViT+Aug 위에 KD가 추가 이득을 줄 것이다(§7.3 한계의 직접 검증). → **Figure 13**

---

## 2. 데이터 시각화

### Figure 1. Dataset sample visualization
![Figure 1](res/fig01_dataset_samples.png)

10개 클래스(airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck)를 행별로 8장씩 표시. 해상도가 32×32로 매우 낮아 사람 눈에도 cat↔dog, bird↔deer, automobile↔truck이 헷갈린다 — 이 시각적 모호성은 뒤의 confusion matrix(Figure 8)에서 그대로 재현된다.

### Figure 2. Patch 분할 visualization
![Figure 2](res/fig02_patch_split.png)

한 이미지(bird)를 patch_size=4로 분할한 모습. 32×32 → 8×8 = **64개 패치 토큰**. (a) 격자 오버레이, (b) 첫 패치 강조, (c) 패치를 1D 시퀀스로 펼친 모습 — ViT는 이 토큰열에 CLS 토큰과 위치 임베딩을 더해 입력한다.

---

## 3. 실험 1 — ViT Baseline

**실험 목적.** 표준 ViT를 CIFAR-10에 학습시켜 수렴 양상·과적합 정도·오류 패턴을 정량화하고, 이후 모든 비교의 기준점을 만든다.

**설정.**

| 항목 | 값 |
|---|---|
| Patch size | 4 (→ 64 patch + 1 CLS = 65 token) |
| Embedding dim | 256 |
| Transformer depth | 6 |
| Attention heads | 8 (head_dim 32) |
| MLP hidden dim | 512 (embed × 2) |
| Pooling | CLS token |
| Positional Encoding | learnable |
| Parameters | **3,195,146 (3.20M)** |
| 학습 시간 | 65s (30 epoch, ~2.2s/epoch) |

### Figure 3. ViT baseline learning curve
![Figure 3](res/fig03_vit_curve.png)

### Figure 8. Confusion matrix (ViT baseline)
![Figure 8](res/fig08_confusion.png)

### Figure 9. Correct / Wrong prediction examples
![Figure 9](res/fig09_correct_wrong.png)

### Figure 9b. ViT attention rollout (정답 4 / 오답 4)
![Figure 9b](res/fig09b_attention.png)

**결과 기록.**
- 최종 **test accuracy = 0.6951**
- 최종 train accuracy = **1.0000** / val accuracy = **0.6946**

> **수치 일관성 주석.** 본 baseline(0.6951)은 `run_baselines.py`의 ViT run이고, 이후 §4 patch4(0.6924)·§5 d6_e256(0.6924)·§5.1 heads=8(0.6924)은 동일 config를 **별도 스크립트의 독립 run**으로 학습한 결과입니다 — 같은 config라도 run-to-run RNG 노이즈(데이터로더 워커 등)로 ±0.003 정도 변동이 납니다. 본 리포트는 각 실험에서 동시에 학습된 run 간 차이만 비교에 사용하므로(예: §5의 6개 capacity run, §5.1의 3개 head run) 결론에는 영향이 없습니다.

**해석 (각 답은 위 Figure를 근거로).**

1. **수렴 epoch** → 약 **epoch 9** 이후 val accuracy가 0.69 부근에서 정체(근거: Figure 3 가운데/오른쪽). 이후 train accuracy만 1.0까지 계속 상승.
2. **train–val gap** → **≈ 0.305** (train 1.0 vs val 0.695). Figure 3 오른쪽 패널에서 두 곡선이 epoch 5 이후 크게 벌어짐 = 전형적 과적합.
3. **오류 최다 class** → **cat (per-class acc 0.55)**, 이어 dog(0.59), bird(0.60) (근거: Figure 8 대각선). 가장 큰 혼동쌍은 **dog→cat 213, cat→dog 179, automobile↔truck 111/104**.
4. **그 오류의 원인(해상도 / class 유사성 / patch 분할)** → 주로 **class 유사성 + 저해상도**. Figure 9의 오답 예시를 보면 cat/dog, automobile/truck처럼 32×32에서 형태가 비슷한 객체끼리 틀린다. 또한 Figure 9b의 attention rollout에서 오답 케이스는 객체가 아닌 **배경에 산만하게 분산**(focus 지표 0.444, 균일=0.25)되어, 4×4 비중첩 패치로는 작은 객체의 국소 구조를 충분히 포착하지 못함을 보여준다.

**한계.** augmentation·정규화를 빼서 과적합이 과장된 면이 있다(의도된 설계). 또한 30 epoch·단일 seed 결과로, 절대 수치는 ±1% 변동 가능.

---

## 4. 실험 2 — Patch Size 비교

**실험 목적.** patch size(=token 수)가 정확도·학습시간·오류에 미치는 영향을 분리 측정한다. patch 외 설정은 baseline과 동일.

**설정.** patch size ∈ {2, 4, 8, 16} (4개 모두), 그 외 baseline과 동일.

### Figure 6. Patch size별 test accuracy
![Figure 6](res/fig06_patch_acc.png)

### Figure 6b/6c/6d. training time · token 수 · train/val curve
![Figure 6b](res/fig06b_patch_time.png)
![Figure 6c](res/fig06c_patch_tokens.png)
![Figure 6d](res/fig06d_patch_curves.png)

**결과 표.**

| Patch size | token 수 (CLS 포함) | test acc | training time |
|---|---|---|---|
| 2 | 257 | **0.7348** | 579s |
| 4 | 65 | 0.6924 | 64s |
| 8 | 17 | 0.6093 | 33s |
| 16 | 5 | 0.5384 | 33s |

**해석 (둘 이상의 근거를 묶어서).**
- **정확도는 patch가 작을수록 단조 증가**(Figure 6): 16→2로 가며 0.538 → 0.735 (**+19.6%p**). 이는 H1을 지지한다.
- 그 원인을 **token 수(Figure 6c) + 학습시간(Figure 6b)** 으로 함께 설명: patch가 작을수록 token이 기하급수적으로 늘어(5→17→65→257) 더 세밀한 국소 정보를 attention이 쓸 수 있다. 대가로 self-attention이 O(token²)라 **patch2는 579s로 patch4(64s)의 9배**가 걸린다. 즉 정확도↑는 "정보량↑"과 "연산량↑"의 trade-off다.
- patch16은 5 token(2×2+CLS)에 불과해 사실상 이미지를 4조각만 보므로(Figure 6d의 낮은 val 곡선) 표현력이 부족하다.
- **결론:** 작은 patch가 유리하나(H1) 비용이 급증하므로, 실용적 sweet spot은 patch 4(정확도/시간 균형)이다.

**한계.** patch2는 시간 비용이 커서 더 긴 학습을 못 했다. token 수와 연산량이 동시에 변하므로 "정확도 향상"을 token 수 단독으로 귀속할 수는 없다(시간/연산이 공변).

---

## 5. 실험 3 — Model Capacity 비교

**실험 목적.** 구조적 용량(depth, embedding dim)을 키울 때 정확도와 과적합이 어떻게 변하는지 본다. patch는 4로 고정.

**설정 (2요소 동시 변경).** transformer depth ∈ {2, 4, 6} × embedding dim ∈ {128, 256} = **6개 run** (head_dim 32 유지: embed128→4 heads, embed256→8 heads).

### Figure 7. Parameter count vs accuracy
![Figure 7](res/fig07_param_vs_acc.png)

### Figure 7b/7c/7d. time vs acc · train–val gap · learning curve
![Figure 7b](res/fig07b_time_vs_acc.png)
![Figure 7c](res/fig07c_gap_bar.png)
![Figure 7d](res/fig07d_capacity_curves.png)

**결과 표.**

| 구성 | params | test acc | train–val gap | time |
|---|---|---|---|---|
| d2_e128 | 281K | 0.6565 | **0.139** | 18s |
| d4_e128 | 546K | **0.6769** | 0.246 | 27s |
| d6_e128 | 811K | 0.6684 | 0.301 | 37s |
| d2_e256 | 1.09M | 0.6586 | 0.341 | 25s |
| d4_e256 | 2.14M | 0.6838 | 0.312 | 44s |
| d6_e256 | 3.20M | 0.6924 | 0.299 | 64s |

**해석 질문.**

1. **크게 하면 항상 좋아졌나?** → **아니다**(근거: Figure 7). 파라미터가 더 적은 **d4_e128(546K, 0.677)이 더 큰 d6_e128(811K, 0.668)과 d2_e256(1.09M, 0.659)을 모두 능가**한다. 정확도는 단순히 param 수의 단조 함수가 아니다(Figure 7의 비단조 산포).
2. **overfitting이 성능향상보다 먼저 나타나는 조건?** → 용량을 키우면 **train–val gap이 0.139(d2_e128)에서 0.30~0.34(대형)로 급증**(Figure 7c)하는데 test acc는 0.66→0.69로 미미하게만 오른다. 즉 **depth/embed를 키울 때 일반화 이득보다 과적합이 먼저 커진다**(H3 지지). 특히 d2_e256은 param이 큰데도 gap 0.341로 가장 과적합되며 정확도 이득이 거의 없다.
3. **small dataset에서 ViT가 불리한 이유** → Figure 7c에서 보듯, 데이터가 부족하면 늘어난 파라미터가 일반화가 아니라 **train 암기(gap↑)** 로 흡수된다. inductive bias가 없는 ViT는 이를 제약할 구조적 사전지식이 없어, 큰 모델일수록 과적합만 심해진다.

**한계.** dropout/augmentation을 고정(off)했으므로 규제 하에서는 대형 모델의 상대적 이점이 달라질 수 있다.

### 5.1 Head 수 스윕 (d6/e256 고정, param-neutral)

**목적.** depth·embed는 변경 시 파라미터가 함께 변해 "용량↑"과 "구조 변경"이 섞인다. attention head 수는 embed 고정 시 **파라미터를 바꾸지 않으므로**(qkv·proj가 head 분할과 무관한 Linear), **용량 불변·구조만 변경** 효과를 격리한다. base는 d6/e256 고정, heads ∈ {4, 8, 16}(head_dim 64/32/16), 그 외 설정 동일. heads=8은 위 capacity 표의 d6_e256(0.6924, gap 0.299)을 재사용.

| heads | head_dim | params | test acc | train–val gap | time |
|---|---|---|---|---|---|
| 4 | 64 | 3,195,146 | 0.6966 | 0.299 | 57s |
| 8 | 32 | 3,195,146 | 0.6924 | 0.299 | 64s |
| 16 | 16 | 3,195,146 | 0.6980 | 0.299 | 93s |

### Figure 7e. Head sweep — heads vs test accuracy / train–val gap
![Figure 7e](res/fig07e_head_sweep.png)

**해석 (Figure 7e 근거).**
- **세 run의 params가 정확히 동일(3,195,146)** → 순수 구조 변경(용량 불변). 이것이 depth/embed 스윕(Figure 7, params 0.28M~3.20M)과 본질적으로 다른 점이며, 그래서 head 점들은 Figure 7 param scatter에 올리지 않았다(겹침).
- test accuracy spread가 **0.56%p**(0.6924~0.6980)에 불과하고 train–val gap은 **0.299로 사실상 불변**(Figure 7e). depth·embed를 바꿨을 때(acc 0.657~0.692 = 3.6%p, gap 0.139~0.341)와 비교하면 **head 수는 accuracy·과적합에 훨씬 둔감**하다 — 성능을 좌우하는 건 head 분할이 아니라 **용량(depth·embed)** 이다.
- head_dim이 16까지 작아진 heads=16에서도 **저하가 없었다**(오히려 근소 최고). 0.56%p 차이는 run 간 노이즈(데이터로더 워커 RNG) 수준이다 — Figure 7e 좌측 y축 범위가 좁아 차이가 커 보이나 절대값은 미미함에 유의.
- 다만 heads=16은 작은 head_dim의 비효율적 연산으로 **training time이 93s로 가장 비싸다**(heads=4의 57s 대비 +63%, Figure 7e 표) — 정확도 이득 없이 비용만 증가.

**결론.** embed 고정 시 head 수는 param-neutral이라 성능 영향이 depth·embed보다 작고(H6의 둔감성 지지), 이 규모에서는 head_dim=16에서도 저하가 관측되지 않았다(H6의 저하 예측은 미지지). head 수는 정확도엔 거의 무관하고 주로 속도에만 작용한다.

---

## 6. 실험 4 — CNN Baseline과 비교

**실험 목적.** 동급 규모의 CNN과 ViT를 동일 학습 조건에서 공정 비교한다.

**CNN 설정.** CIFAR용 ResNet (BasicBlock, 3-stage, 채널 [64,128,256], 각 stage 2 block, 3×3 stem, max-pool 없음). **Parameters = 2,777,674 (2.78M)** — ViT 3.20M보다 **오히려 작다**. 동일 optimizer(AdamW)·epoch(30)·batch(256)·split·seed로 학습해 공정성을 확보(Figure 5c가 param 비교를 명시).

### Figure 4. CNN baseline learning curve
![Figure 4](res/fig04_cnn_curve.png)

### Figure 5. CNN vs ViT test accuracy
![Figure 5](res/fig05_cnn_vs_vit_acc.png)

### Figure 5b/5c/5d. confusion 비교 · param count · training time
![Figure 5b](res/fig05b_confusion_compare.png)
![Figure 5c](res/fig05c_param_bar.png)
![Figure 5d](res/fig05d_time_bar.png)

**결과.** CNN test **0.8365** vs ViT **0.6951** → **CNN이 +14.1%p**, 그것도 **더 적은 파라미터**(2.78M < 3.20M)로.

**해석 질문.**

1. **어느 모델이 빠르게 수렴했나?** → ViT가 더 일찍(epoch 9) 정체했으나 **낮은 지점**에 갇혔고, CNN은 epoch 14까지 val이 더 높은 수준(0.84)으로 계속 올랐다(근거: Figure 3 vs Figure 4). 즉 "빠른 수렴"이 아니라 "더 높은 수렴"이 핵심.
2. **어느 모델이 overfitting이 심했나?** → **ViT**. train–val gap이 ViT 0.305 vs CNN 0.159로 ViT가 약 2배(근거: Figure 3·4의 train/val 곡선 간격).
3. **class별 오류 패턴 차이?** → 둘 다 cat↔dog를 가장 많이 혼동하나 **CNN은 그 절반 수준**(ViT dog↔cat 213/179 vs CNN 117/116). CNN은 전 클래스 per-class acc가 고르게 높음(automobile 0.917, ship 0.909). ViT는 동물 클래스(cat 0.55)에서 특히 취약(근거: Figure 5b, 8).
4. **CNN의 locality bias가 CIFAR-10에 유리했다는 근거?** → 더 적은 파라미터로 더 높은 정확도(Figure 5, 5c) + 더 작은 과적합(gap)을 동시에 달성했다는 사실 자체가, **국소 수용영역·translation equivariance라는 구조적 사전지식이 소규모 저해상도 데이터에서 강력한 정규화로 작동**함을 보여준다. H2를 강하게 지지.

**한계.** 두 아키텍처는 연산 구조가 달라 "동일 규모"를 param 수로만 맞췄다(FLOPs는 다름). AdamW가 ViT에 더 표준적이므로 CNN은 SGD에서 더 높을 여지도 있다.

---

## 7. 실험 5 — Student Twist (Modified ViT): Hybrid CNN+ViT

### 7.1 Hybrid CNN+ViT (no-aug)

**선택한 twist.** **Hybrid CNN+ViT** — ViT의 patch embedding(4×4 stride-4 비중첩 conv) 대신 **경량 conv stem**(3×3 stride-2 conv ×2 + 1×1 projection)으로 토큰을 생성. 중첩 국소 수용영역을 통해 **locality bias를 토크나이저에 주입**한다.

> **[변수 통제 — 핵심 설계]** conv stem을 **의도적으로 경량(36K params)** 으로 설계해 Hybrid 전체 파라미터를 **3,218,730 (3.22M)** 로 맞췄다 — baseline ViT 3.20M 대비 **+0.74%**. token 수도 65로 동일. 따라서 transformer 인코더(depth 6/embed 256/heads 8)는 baseline과 **완전히 동일**하며, **변하는 것은 오직 토큰화 방식뿐**이다. 이렇게 해야 "차이 = params 증가"가 아니라 "차이 = locality"로 attribution이 깨끗해지고, 실험 3의 "params↑ ≠ 성능↑" 결론과도 모순되지 않는다.

**가설.** CNN의 우위가 conv tokenizer(locality) 때문이라면, param 동일 조건의 Hybrid가 ViT를 개선해 CNN 쪽으로 격차를 좁힐 것이다.

### Figure 10 (10a/10b/10c). Twist evidence — 10a test accuracy · 10b train–val gap · 10c learning curve
![Figure 10](res/fig10_twist.png)

### Figure 10d. Attention rollout 비교 (baseline ViT vs Hybrid, baseline 오답 샘플)
![Figure 10d](res/fig10d_attention_compare.png)

**결과.**

| | test acc | train–val gap | params |
|---|---|---|---|
| ViT baseline | 0.6951 | 0.305 | 3.20M |
| **Hybrid (conv stem)** | **0.6709** | 0.332 | 3.22M |
| CNN (참고) | 0.8365 | 0.159 | 2.78M |

**해석 (가설은 plot으로 반증됨 — 정직한 결과).**

- **정량:** param을 통제하니 Hybrid는 ViT를 **개선하지 못했다**(0.671 < 0.695, Figure 10a). 과적합도 오히려 약간 커졌다(gap 0.332 vs 0.305, Figure 10b). **CNN 격차(0.837)는 전혀 메워지지 않았다.** → 위 가설은 **반증**.
- **학습 동역학:** Figure 10c(곡선)에서 Hybrid는 epoch 1–2에서만 약간 앞서다(초반 최적화 가속) **epoch 4부터 ViT가 추월**해 끝까지 우위를 유지. 즉 locality는 **최적화를 살짝 돕지만 최종 일반화는 못 바꿨다**.
- **정성(attention):** Figure 10d에서 Hybrid의 rollout은 baseline보다 **공간적으로 더 연속적·집중적**(예: horse/automobile에서 객체에 더 뭉침)이다 — conv stem의 국소 평활화 효과. 그러나 이 어려운 오답 자체는 고치지 못했다.
- **결론(핵심 통찰):** **CNN의 CIFAR-10 우위는 tokenization(앞단 conv) 하나로 설명되지 않는다.** 단일 conv stem은 국소 평활성만 주입할 뿐, CNN의 본질인 **전 계층에 걸친 conv hierarchy(다단계 translation equivariance + 공간 pooling + 다중 스케일 특징)** 가 빠져 있다. 또한 param 통제·무증강 조건에서 늘어난 구조 bias는 일반화가 아니라 암기로 흡수되어(실험 3과 동일 메커니즘) gap만 키웠다.

**한계.** conv stem이 1개층으로 얕다 — 더 깊은 conv stem은 결과를 바꿀 수 있으나, 그 경우 param이 늘어 attribution이 흐려진다(본 실험은 attribution 명확성을 우선). augmentation을 켰다면 Hybrid가 과적합을 덜 했을 가능성도 있다 → **이 한계를 §7.2에서 직접 검증한다.**

---

### 7.2 Augmentation Ablation (2×2)

**실험 목적.** §7.1의 명시된 한계 — *"augmentation을 켰다면 Hybrid가 과적합을 덜 했을 가능성"* — 를 직접 검증한다. §7.1은 `ViT(no-aug)` vs `Hybrid(no-aug)`만 비교하므로, Hybrid의 성능 변화가 **conv stem(locality) 효과인지** 아니면 **과적합 상태의 부산물인지** 분리되지 않는다. augmentation으로 과적합을 통제한 **2×2 ablation**으로 이를 분리한다.

**설정 & 변수 통제.** train transform에만 `RandomCrop(32, padding=4) + RandomHorizontalFlip()`을 normalize 앞단에 추가, val/test는 normalize만(불변). **왜 쓰나:** CIFAR-10은 train 5만장으로 작고 ViT는 inductive bias가 약해 과적합이 쉽다 — augmentation은 새 데이터를 만드는 게 아니라 **같은 이미지를 다양한 위치·좌우반전으로 제시해 train 암기를 막는 정규화 기법**이다. 4셀 모두 **구조·param·token수·optimizer·epoch(30)·seed(42)·split 완전 동일**하고 **차이는 train augmentation 한 가지뿐**이다. No-Aug 두 셀(ViT/Hybrid)은 §7.1·실험1의 저장 결과(`res/logs/*.json`)를 **그대로 재사용**(재학습 없음)해 4셀 간 조건 동일성을 보장한다.

| | No Aug | +Aug | 개선 |
|---|---|---|---|
| **ViT** | 0.6951 (gap 0.305) | **0.7923** (gap 0.090) | **+9.7%p**, gap −0.215 |
| **Hybrid** | 0.6709 (gap 0.332) | 0.7676 (gap 0.136) | +9.7%p, gap −0.196 |
| CNN (참고) | 0.8365 | — | — |

### Figure 11a. Accuracy 2×2 (ViT/Hybrid × No-Aug/+Aug, CNN 점선 reference)
![Figure 11a](res/fig11a_ablation_acc.png)

### Figure 11b. Learning curves (+Aug 실선, no-aug 옅은 점선)
![Figure 11b](res/fig11b_ablation_curves.png)

### Figure 11c/11d. Train–val gap 2×2 · training time
![Figure 11c](res/fig11c_ablation_gap.png)
![Figure 11d](res/fig11d_ablation_time.png)

### Figure 11e. Confusion matrix (best cell = ViT+Aug)
![Figure 11e](res/fig11e_ablation_confusion.png)

### Figure 11f. conv-stem Δ 비교 (H5 전용 근거)
![Figure 11f](res/fig11f_convstem_delta.png)

**Stage 1 — ViT+Aug (H4 검증).** 목적: augmentation이 ViT 과적합을 줄이는가. **결과:** ViT가 0.6951→**0.7923**(**+9.7%p**, Figure 11a)로 뛰고, train–val gap이 0.305→**0.090**으로 약 1/3로 급감(Figure 11c). Figure 11b에서 +Aug의 train loss는 0으로 붕괴하지 않고(no-aug는 epoch 20에 ~0) val accuracy가 0.79 부근에서 **plateau에 도달**(마지막 ~10 epoch 평탄)함을 확인 — 30 epoch로 수렴 완료, 신규 수치는 하한이 아님. ViT+Aug(0.792)는 CNN(0.837, no-aug)과의 격차를 14.1%p → **4.4%p**로 좁힌다. → **H4 강하게 지지.** *(주: CNN에도 같은 augmentation을 주면 함께 향상되므로 4.4%p는 "공정한 아키텍처 격차의 상한"이 아니라 **ViT 자체 개선의 크기**로 읽어야 한다 — 실제로 §7.4의 CNN+Aug teacher는 0.908로 이 갭이 더 벌어진다.)*

**Stage 2 — Hybrid+Aug (H5 검증).** 목적: 과적합이 통제된 환경에서 conv stem 효과가 더 명확해지는가(Δ_aug > Δ_noaug). **결과(Figure 11a, 11f):**
- `Δ_noaug = 0.6709 − 0.6951 = −0.0242`
- `Δ_aug   = 0.7676 − 0.7923 = −0.0247`
- 두 Δ가 **사실상 동일**(−0.024, Figure 11f)하다. augmentation으로 과적합을 통제해도 conv stem은 **여전히 ViT보다 약 2.4%p 낮다.** 더욱이 Hybrid+Aug의 gap(0.136)이 ViT+Aug(0.090)보다 크고 train acc도 0.900 vs 0.870으로 높아(Figure 11c, 11b), conv stem은 통제 환경에서도 일반화가 아니라 train fit 쪽으로 약간 더 기운다.

→ **Case C: augmentation으로 통제해도 conv-stem 단독으론 ViT 격차를 못 메운다. H5 반증, §7.1 결론 강화.** Hybrid의 열세는 과적합 상태의 부산물이 아니라 **augmentation 유무와 무관한 구조적 성질**이다. §7.1이 한계로 남긴 "aug 시 달라질 가능성"은 실제로 검증한 결과 **달라지지 않았다.**

**Figure 11e (best cell = ViT+Aug).** augmentation 후에도 cat↔dog가 최다 혼동으로 남으나 no-aug 대비 전반적으로 완화된다 — class 유사성이 본질적 한계임을 재확인.

> **[강조]** 이 ablation의 핵심은 "augmentation이 좋다"는 일반론이 아니라, **2×2 전 4셀(특히 Hybrid no-aug 포함)** 로 `Δ`를 두 조건에서 비교해 **"conv stem 효과가 과적합과 독립적(invariant)"** 임을 보인 것이다(Figure 11f).

**한계.** 기본 augmentation(crop+flip)만 적용했다 — RandAugment 등 강한 증강에서는 conv stem과의 상호작용이 달라질 여지가 있다. epoch은 30 고정이며, Figure 11b에서 +Aug val 곡선이 평탄해 추가 상승 여지는 작으나 0은 아니다.

---

### 7.3 Knowledge Distillation (DeiT 방식)

**동기.** §7.1의 Hybrid는 CNN의 **구조**(conv tokenizer)를 ViT에 이식하려다 실패했다(0.671 < 0.695, Figure 10). 그렇다면 정반대 접근 — CNN의 **학습된 결정 함수(knowledge)** 를 출력 모방으로 ViT에 전이하면 되는가? 본 절은 이 "함수 전이"를 시험해 §7.1의 의문("구조가 아니라면 무엇이 CNN 우위인가")에 답한다.

**Soft vs DeiT(hard) distillation, 그리고 선택 근거.**
- **Soft (Hinton):** teacher의 soft 확률분포를 KL divergence로 모방(temperature 필요), 구조 변경 없음.
- **DeiT (hard, distillation token):** CLS 토큰 옆에 학습 가능한 **distillation 토큰**을 추가하고, 그 head가 teacher의 **hard 예측**(argmax)을 CE로 학습한다. 추론 시 두 head(softmax) 평균. 토큰 추가 = 경미한 구조 변경.
- **선택 이유:** DeiT 논문은 (a) **convnet teacher**가 transformer teacher보다 ViT로 전이가 잘 됨을, (b) **hard distillation이 soft보다 우수**함을 보였다. 본 실험의 teacher CNN은 small data에서 gap 0.159로 ViT(0.305)보다 일반화가 좋은 **이상적 convnet teacher**다. → DeiT hard 방식 채택.

**설정 & 변수 격리.**
- student = baseline ViT + distillation 토큰. transformer 인코더(depth6/embed256/heads8/patch4)는 baseline과 **완전히 동일**, 추가분은 distill 토큰 1개·PE 1행·distill head뿐 → **params 3,198,228 (baseline +3,082, +0.1%)**. 차이는 "추가 용량"이 아니라 "teacher 지식 전이"로 귀속된다.
- teacher = 기존 CNN 체크포인트(0.837), **freeze + eval**, 매 batch forward만(grad 없음).
- `L = 0.5·CE(CLS, y_true) + 0.5·CE(distill, argmax teacher)`, 추론 `argmax(softmax(CLS)+softmax(distill))`.
- **무증강(no-aug)** — ViT baseline(0.695)·Hybrid(0.671)와 apples-to-apples. config 동일(epoch30/seed42/AdamW/lr3e-4/batch256/bf16).

### Figure 12a. Test accuracy — 구조(§7.1) vs 지식전이
![Figure 12a](res/fig12a_distill_acc.png)

### Figure 12b/12c. Learning curves · train–val gap (no-KD vs KD)
![Figure 12b](res/fig12b_distill_curves.png)
![Figure 12c](res/fig12c_distill_gap.png)

### Figure 12d/12e. Confusion (ViT+KD) · per-head accuracy
![Figure 12d](res/fig12d_distill_confusion.png)
![Figure 12e](res/fig12e_head_acc.png)

| | test acc | train–val gap | params |
|---|---|---|---|
| ViT (no-KD, 재사용) | 0.6951 | 0.305 | 3.20M |
| **ViT + DeiT-KD** | **0.6997** | 0.301 | 3.20M (+3K) |
| Hybrid (구조전이, §7.1) | 0.6709 | 0.332 | 3.22M |
| CNN teacher | 0.8365 | 0.159 | 2.78M |

**해석 (Case B — 함수 전이도 제한적, Figure 12 근거).**
- ViT+KD = 0.6997 vs no-KD 0.6951 → **Δ +0.46%p**, 노이즈 수준(Figure 12a). gap도 0.301로 baseline(0.305)과 동일(Figure 12c) — KD가 정확도도 과적합도 거의 못 바꿨다. teacher(0.837)와의 격차는 그대로 남는다.
- **왜인가 — Figure 12e가 메커니즘을 드러낸다.** CLS-head(0.699) ≈ distill-head(0.700) ≈ 평균(0.700)으로 **세 head가 동일**하다. distill head가 teacher에게서 배운 추가 신호가 없다는 뜻이다. 원인: teacher CNN은 **train acc=1.0(훈련셋 암기)** 이라, 무증강·동일 훈련셋에서 `argmax(teacher(x)) ≈ y_true`가 되어 hard 라벨이 **참라벨과 거의 같다.** 즉 "dark knowledge"가 없어 distill head는 사실상 참라벨을 다시 학습할 뿐이다.
- **함의:** **구조 이식(Hybrid, −2.4%p)도 지식 전이(KD, +0.46%p)도** 무증강 체제에서 CNN 격차를 못 메운다. DeiT가 효과를 본 건 강한 augmentation과 결합했을 때다(teacher가 *변형된* 입력에 비자명한 라벨을 줄 때 dark knowledge가 생김). 본 실험은 attribution 격리를 위해 무증강을 택했고, 그 결과 **hard-distillation-on-memorized-train ≈ 참라벨 학습**임을 드러냈다.

> **[강조]** teacher는 학습 내내 `requires_grad=False` + `eval()`로 **freeze**했고 forward만 수행한다(grad·BN 통계 갱신 없음). CLS-only baseline 경로는 `distill_token=False`로 보존된다. distill 토큰 점은 별개 실험이라 Figure 7(param scatter)에 넣지 않았다.

**한계.** no-aug·hard distillation·alpha=0.5 단일 조건만 시험(soft KD, KD+aug, temperature 스윕 미시험). teacher가 train을 암기한 것이 신호 부재의 핵심 원인이므로, augmentation으로 teacher가 *새 입력*을 보게 하면 KD 이득이 살아날 수 있다(미검증 가설). teacher-student 용량 차이도 통제하지 않았다. → **§7.4가 이 미검증 가설(H8)을 직접 검증한다.**

---

### 7.4 Augmented-teacher KD (H8 검증 — §7.3 한계의 후속)

**동기.** §7.3에서 KD가 +0.46%p에 그친 *유일한* 메커니즘 진단은 "teacher가 train을 암기(acc 1.0)해 hard 라벨 = 참라벨"이었다(Figure 12e: CLS/distill/avg 세 head 동일). 이는 **신호 부재(uninformative probe)** — 전이 가능성을 검출할 채널이 비어 있던 vacuous test다. §7.3 한계로 남긴 가설을 H8로 정식화하고, augmentation으로 teacher 암기를 깨서 채널을 열었을 때 KD 이득이 살아나는지 측정한다.

**설정 & 변수 통제.** teacher = CNN을 **augmentation(crop+flip)으로 재학습**(`cnn_aug.pt`, test 0.9083, **train acc 0.984 — 암기 깨짐 확인**). student = §7.3과 **완전히 동일한** ViT+distillation 토큰 구조(3.20M+3K)를 **augmentation + KD**로 학습. 마진 변수(encoder, epoch 30, seed 42, AdamW, lr 3e-4, batch 256, bf16, α=0.5) §7.3과 동일. 비교 기준은 **ViT+Aug (no KD) = 0.7923**(§7.2 재사용)이며, **Δ_KD|aug = test(ViT+Aug+KD) − test(ViT+Aug)** 가 augmentation 위의 KD 한계 이득을 직접 측정한다. No-Aug 두 cell(§7.3)은 그대로 재사용해 4 cell(no-aug × ±KD) 비교 동일성을 유지.

### Figure 13a. 4-cell 정확도 (no-aug/±KD × ±aug) + CNN+Aug teacher reference
![Figure 13a](res/fig13a_kd_aug.png)

### Figure 13b. Per-head accuracy — augmentation이 dark knowledge를 만들었나
![Figure 13b](res/fig13b_heads_aug.png)

### Figure 13c. Confusion matrix (best cell = ViT+Aug+KD)
![Figure 13c](res/fig13c_kd_aug_confusion.png)

| | test acc | gap | params |
|---|---|---|---|
| ViT (no-aug, no-KD) | 0.6951 | 0.305 | 3.20M |
| ViT + KD (no-aug, §7.3) | 0.6997 | 0.301 | 3.20M (+3K) |
| ViT + Aug (no-KD, §7.2) | 0.7923 | 0.090 | 3.20M |
| **ViT + Aug + KD** | **0.7936** | **0.075** | 3.20M (+3K) |
| CNN + Aug (teacher, 참고) | **0.9083** (train 0.984) | — | 2.78M |

**해석 (Figure 13 근거).**

1. **정량 (Figure 13a): Δ_KD|aug = +0.0013 (+0.13%p)**. §7.3의 +0.46%p보다도 작은 노이즈 수준. gap은 0.090 → 0.075로 살짝 감소했으나 정확도 이득(<0.2%p)과 분리하기 어려운 작은 변화. ViT+Aug+KD(0.794)는 CNN+Aug teacher(0.908)와 여전히 **−11.5%p** 떨어져 있다.
2. **dark knowledge 진단 (Figure 13b — H8의 핵심 검증).** no-aug KD에서 CLS-head(0.699) ≈ distill-head(0.700) ≈ avg(0.700) 세 head가 동일해 distill 신호가 무의미했다(§7.3). **aug KD에서도** CLS-head(0.796) ≈ distill-head(0.793) ≈ avg(0.794)로 **세 head가 여전히 동일**하다 — teacher의 train acc는 1.0 → 0.984로 떨어졌지만, **student도 같은 augmented sample**을 보므로 그 페어 위에서 teacher 예측은 여전히 참라벨에 강하게 정렬돼 있다. 즉 "teacher 암기 깨짐"이 곧 "student가 보는 페어 위 dark knowledge"를 의미하지 않는다.
3. **결론 (H8 반증).** teacher 측 augmentation으로 train 암기를 깨도 KD 이득은 +0.13%p로 살아나지 않았다 — 본 setup에서 distillation token이 가져갈 추가 신호가 사실상 0임이 **두 조건(±aug)에서 모두** 확인됐다. CNN→ViT 격차 메우기의 결정적 레버는 여전히 **augmentation 그 자체(§7.2, +9.7%p)** 이며, **DeiT-KD는 본 setup(소규모·동일 입력 변형·hard distillation)에서 작동하지 않는다**.

> **[강조 — KD 결과의 정확한 해석.]** §7.3과 §7.4의 KD 결과(+0.46%p, +0.13%p)는 "지식 전이가 무력하다"는 일반 명제의 증거가 **아니다** — 두 실험 모두 **distillation 채널이 비어 있던 uninformative probe**다(Figure 12e, 13b의 head 동일성이 직접 증거). 본 실험은 §7.3 한계를 정직하게 후속 검증해 채널을 열려 했으나 표준 setup에서는 채널이 열리지 않음을 보였을 뿐이다. teacher-student 입력 분리·soft KD·temperature·alpha 스윕 등은 향후 과제로 남겨둔다.

**한계.** ① teacher와 student가 같은 augmented sample을 본다는 setup이 신호 부재의 핵심 원인 — "teacher만 추가 변형을 본다"는 강한 비대칭 KD는 미시도. ② α=0.5·hard·30 epoch 단일 조건. ③ soft KD(KL+temperature) 미비교. ④ teacher 용량(2.78M, 0.908)이 student(3.20M, 0.792)보다 훨씬 강해 student 측 학습 여력이 한계는 아닐 가능성도 있음.

---

## 8. Results — Figure 인덱스

| Figure | 내용 | 파일 | 완료 |
|---|---|---|---|
| Figure 1 | Dataset sample | `res/fig01_dataset_samples.png` | ✅ |
| Figure 2 | Patch 분할 | `res/fig02_patch_split.png` | ✅ |
| Figure 3 | ViT baseline learning curve | `res/fig03_vit_curve.png` | ✅ |
| Figure 4 | CNN baseline learning curve | `res/fig04_cnn_curve.png` | ✅ |
| Figure 5 (+5b~d) | ViT vs CNN (acc/confusion/param/time) | `res/fig05*.png` | ✅ |
| Figure 6 (+6b~d) | Patch size (acc/time/token/curve) | `res/fig06*.png` | ✅ |
| Figure 7 (+7b~d) | Capacity (param-acc/time-acc/gap/curve) | `res/fig07*.png` | ✅ |
| Figure 7e | Head 수 스윕 (param-neutral, heads vs acc/gap) | `res/fig07e_head_sweep.png` | ✅ |
| Figure 8 | Confusion matrix (ViT) | `res/fig08_confusion.png` | ✅ |
| Figure 9 (+9b) | Wrong examples + attention rollout | `res/fig09*.png` | ✅ |
| Figure 10 (10a/10b/10c) | Twist evidence (acc/gap/curve) | `res/fig10_twist.png` | ✅ |
| Figure 10d | Attention rollout 비교 (ViT vs Hybrid) | `res/fig10d_attention_compare.png` | ✅ |
| Figure 11 (a~f) | Augmentation ablation 2×2 (acc/curve/gap/time/confusion/Δ) | `res/fig11*.png` | ✅ |
| Figure 12 (a~e) | DeiT KD no-aug (acc/curve/gap/confusion/per-head) | `res/fig12*.png` | ✅ |
| Figure 13 (a~c) | Augmented-teacher KD (4-cell acc / per-head / confusion) | `res/fig13*.png` | ✅ |

---

## 9. Discussion — 가설 검증

- **H1 (작은 patch → 높은 accuracy): 지지됨.** Figure 6에서 patch 16→2로 가며 test acc 0.538→0.735로 단조 증가. 단, token²의 연산 비용으로 patch2는 9배 느림(Figure 6b) — 정보량과 비용의 trade-off로 해석.
- **H2 (ViT는 train↑ val↓, gap 큼): 지지됨.** Figure 3에서 train 1.0/val 0.695(gap 0.305), Figure 5에서 동급 CNN보다 14.1%p 낮음. 작은 데이터셋에서 inductive bias 부재가 과적합으로 직결.
- **H3 (용량↑ 시 과적합이 성능보다 먼저): 지지됨.** Figure 7c에서 용량을 키울수록 gap이 0.139→0.30+로 급증하나 test acc는 거의 정체. 더 작은 d4_e128이 더 큰 모델들을 능가(Figure 7).
- **H6 (head 수는 param-neutral이라 둔감): 부분 지지.** Figure 7e에서 heads 4/8/16의 params가 동일(3.20M)한데 acc spread 0.56%p·gap ~0.299 불변으로 depth/embed보다 훨씬 둔감(둔감성 지지). 단 head_dim=16에서도 저하 없음(저하 예측은 미지지) — head는 정확도엔 거의 무관, heads=16은 시간만 +63%.
- **Twist 가설 (conv stem이 격차를 메운다): 반증됨.** Figure 10에서 param 통제 Hybrid가 ViT를 개선 못 함(0.671 vs 0.695). → CNN 우위는 tokenization이 아니라 전체 conv 구조에서 옴.
- **H4 (augmentation이 gap↓·accuracy↑): 지지됨.** Figure 11a/11c에서 ViT는 0.695→0.792(+9.7%p), gap 0.305→0.090으로 급감. Hybrid도 0.671→0.768(+9.7%p), gap 0.332→0.136. **baseline(patch4) 대비 단일 레버 최대 개선은 augmentation(+9.7%p)** 이며, 다음이 patch축 변경(patch4→patch2, +4.3%p)이다 — 즉 작은 데이터에서 일반화를 직접 공략하는 두 레버가 가장 강력하다.
- **H5 (aug 통제 시 conv stem 효과↑): 반증됨(Case C).** Figure 11f에서 Δ_noaug=−0.0242 ≈ Δ_aug=−0.0247로, conv stem의 열세는 augmentation 유무와 **무관(invariant)**. 즉 §7.1의 "Twist 가설 반증"은 과적합 통제 후에도 **유지·강화**된다 — Hybrid 열세는 과적합 부산물이 아니라 구조적 성질이다.
- **H7 (KD로 함수 전이 시 개선): 검출 불가(vacuous test).** Figure 12a에서 ViT+KD 0.6997 ≈ no-KD 0.6951(+0.46%p), Figure 12e에서 distill-head(0.700)=CLS-head(0.699)로 distill 신호가 추가되지 않음 — 원인은 **과적합이 아니라 신호 부재**다: teacher가 train을 암기(acc 1.0)해 무증강 hard 라벨 ≈ 참라벨이라, distillation 채널이 처음부터 비어 있었다. 따라서 H7은 *반증*이 아니라 **uninformative probe**로 판정.
- **H8 (augmented teacher로 채널을 열면 KD 이득 회복): 반증됨.** Figure 13a에서 Δ_KD|aug = +0.13%p, Figure 13b에서 aug KD의 CLS(0.796) ≈ distill(0.793) ≈ avg(0.794)로 **세 head가 여전히 동일**. teacher train acc가 1.0 → 0.984로 떨어져 암기는 깨졌지만, student도 같은 augmented sample을 보므로 그 페어 위에서 teacher 예측은 참라벨에 강하게 정렬돼 채널이 여전히 열리지 않았다. 본 setup에서 DeiT-KD는 작동하지 않음이 두 조건(±aug)에서 확정.
- **2-레버 + KD 곁가지 종합.** ViT 결손을 메우는 두 robust 결과: ① **구조 이식 실패**(Hybrid conv stem, §7.1 −2.4%p; §7.2에서 Δ가 aug 유무에 invariant — Figure 11f) — 과적합 통제 후에도 유지되는 **강건한 반증**. ② **데이터 정규화 작동**(augmentation, §7.2 +9.7%p) — 단일 레버 최대 개선. KD(§7.3·§7.4)는 두 조건(±aug)에서 모두 distill-head가 CLS-head와 같아 distillation 채널이 비어 있던 **방법론적 곁가지**로, "지식 전이가 무력하다"의 증거가 아니라 **본 setup의 hard-distillation이 채널을 열지 못함의 증거**다. 결론의 하중은 Hybrid(robust) + Aug(큰 효과)가 진다.

> **Discussion 한 줄 요약.** ViT의 CIFAR-10 결손은 본질적으로 **데이터·정규화 문제**다. **구조 이식**(Hybrid §7.1, −2.4%p; aug에 invariant §7.2)이 robust하게 반증하고 **데이터 정규화**(augmentation §7.2, +9.7%p)가 단일 레버 최대 개선을 낸다 — 이 두 결과가 결론의 핵심 하중을 진다. **지식 전이**(DeiT-KD §7.3·§7.4)는 본 setup에서 distillation 채널이 비어 있어 ±aug 모두 head 동일성이 관측됐고, "전이 무력"의 증거가 아니라 **hard-distillation의 채널 부재 사례**로 격하한다. 가장 효과적인 두 레버는 **작은 patch(H1)** 와 **augmentation(H4)** — 둘 다 "작은 데이터에서의 일반화"를 직접 공략한다. 용량 확대(H3)·head 수(H6)·conv stem(H5)는 그 구조적 격차를 좁히지 못했다.

---

## 10. README — 실행 방법 · 환경 · 실험 목록

### 환경 구성
```bash
# (1) 가상환경
python3 -m venv venv
source venv/bin/activate

# (2) 의존성 (RTX 4090 / CUDA 12.x 기준)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install numpy matplotlib scikit-learn pandas seaborn pyarrow pillow tqdm
```

### 데이터 준비 (공식 CIFAR-10, 빠른 미러)
```bash
# HF 미러에서 parquet 다운로드 후 numpy 배열로 변환 (data/ 에 저장)
mkdir -p data && cd data
base="https://huggingface.co/datasets/uoft-cs/cifar10/resolve/main/plain_text"
curl -L -o train.parquet "$base/train-00000-of-00001.parquet"
curl -L -o test.parquet  "$base/test-00000-of-00001.parquet"
cd .. && python src/prepare_data.py
```

### 실험 재현 (순서대로)
```bash
python src/smoke_test.py      # STEP 0: 1-epoch 파이프라인 검증
python src/run_baselines.py   # STEP 1-2: ViT·CNN baseline + 비교 (Fig 1,2,3,4,5*,8,9*)
python src/run_patch.py       # STEP 3: patch 2/4/8/16 (Fig 6*)
python src/run_capacity.py    # STEP 4: depth×embed 6종 (Fig 7*)
python src/run_headsweep.py   # STEP 4b: head 수 스윕 4/8/16 (Fig 7e) — heads=8은 json 재사용
python src/run_twist.py       # STEP 5: Hybrid CNN+ViT (Fig 10*)
python src/run_ablation.py    # STEP 6: augmentation 2×2 ablation (Fig 11*) — no-aug는 json 재사용
python src/run_distill.py     # STEP 7: DeiT knowledge distillation no-aug (Fig 12*) — CNN teacher 재사용
python src/run_distill_aug.py # STEP 7b: KD with augmented teacher (Fig 13*) — H8 검증, CNN+Aug 새로 학습
python src/diagnose.py        # 진단 수치(혼동쌍·gap·attention) 출력
```
- 모든 그림 → `res/`, epoch별 로그 csv → `res/logs/`, 결과 요약 json → `res/logs/*.json`, 가중치 → `checkpoints/`.
- 전 실험 seed=42 고정, RTX 4090에서 총 ~20분 (patch2가 대부분).

### 코드 구조 (`src/`)
| 파일 | 역할 |
|---|---|
| `config.py` | 하이퍼파라미터·경로·seed·baseline 구성 |
| `data.py` | CIFAR10Local 데이터셋, 45k/5k/10k 분할, Fig 1·2 |
| `models/vit.py` | 구성 가능한 ViT (attention 추출 지원) |
| `models/cnn.py` | CIFAR ResNet baseline |
| `models/hybrid.py` | Hybrid CNN+ViT (경량 conv stem, param 통제) |
| `engine.py` | 학습/평가 루프, epoch별 csv 로깅, 시간 측정 |
| `attention.py` | attention rollout |
| `plots.py` | 모든 Figure 생성 함수 |
| `run_*.py` | 실험별 실행 스크립트 |

### 주요 실험 목록
1. **ViT baseline** (patch4/embed256/depth6/heads8, 3.20M) → test 0.695, 과적합 gap 0.305
2. **CNN vs ViT** (ResNet 2.78M) → CNN 0.837, ViT 0.695 (CNN +14.1%p, 더 적은 param)
3. **Patch size** {2,4,8,16} → 0.735 / 0.692 / 0.609 / 0.538 (작을수록↑, 비용↑)
4. **Model capacity** depth{2,4,6}×embed{128,256} → 크게 ≠ 좋음, 용량↑ 시 gap↑
5. **Twist: Hybrid CNN+ViT** (param 통제 3.22M) → 0.671, 개선 없음 → 격차는 tokenization만의 문제가 아님
6. **Augmentation ablation (2×2)** → ViT 0.695→0.792 / Hybrid 0.671→0.768 (H4 지지), conv-stem Δ는 aug에 불변(−0.024, H5 반증)
7. **Knowledge Distillation (DeiT, no-aug)** → ViT+KD 0.700 ≈ no-KD 0.695 (+0.46%p). per-head 동일(CLS=distill=avg) → distillation 채널이 비어 있음(H7 검출 불가, uninformative probe)
8. **Augmented-teacher KD (§7.4, H8 검증)** → CNN+Aug teacher(0.908, train 0.984) → ViT+Aug+KD 0.7936 vs ViT+Aug(no KD) 0.7923 (Δ_KD|aug = +0.13%p). aug 후에도 per-head(0.796/0.793/0.794) 동일 → student도 같은 augmented sample을 보면 채널이 여전히 열리지 않음. H8 반증, 본 setup 결론: **2-레버(Aug + 작은 patch)만 결정적, KD는 곁가지**
