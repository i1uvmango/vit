# ViT on CIFAR-10 — 구조적 특성과 성능 분석

CIFAR-10에서 Vision Transformer를 직접 학습하고 CNN과 비교하며, patch size · model capacity · 구조 변형(Hybrid CNN+ViT)의 영향을 **모두 본인 plot으로 근거화**한 실험.

📄 **전체 리포트 → [report.md](report.md)** (모든 Figure·해석·가설 검증 포함)

## 결과 요약

| 실험 | 핵심 결과 |
|---|---|
| ViT baseline | test **0.695**, train 1.0 / val 0.695 → 과적합 gap **0.305** |
| CNN vs ViT | CNN **0.837** vs ViT 0.695 (**+14.1%p**, 더 적은 param 2.78M < 3.20M) |
| Patch size {2,4,8,16} | 0.735 / 0.692 / 0.609 / 0.538 — **작을수록↑**, patch2는 9배 느림 |
| Model capacity | **크게 ≠ 좋음**; 용량↑ 시 과적합(gap)이 성능보다 먼저 증가 |
| Twist: Hybrid CNN+ViT | param 통제(3.22M) 시 **개선 없음**(0.671) → 격차는 tokenization만의 문제가 아님 |
| Augmentation ablation (2×2) | crop+flip로 ViT 0.695→**0.792**·Hybrid 0.671→0.768 (gap 대폭↓, H4✓); conv-stem Δ는 aug에 **불변**(−0.024, H5✗) → Hybrid 열세는 구조적 |
| Knowledge Distillation (DeiT) | CNN teacher→ViT 함수 전이도 **무개선**(0.695→0.700, +0.46%p); teacher가 train 암기→dark knowledge 부재. 구조·지식 전이 모두 실패, **데이터 정규화(aug)만 유효** |

## 빠른 시작
```bash
python3 -m venv venv && source venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install numpy matplotlib scikit-learn pandas seaborn pyarrow pillow tqdm

# 데이터(공식 CIFAR-10, HF 미러) 준비
mkdir -p data && cd data
base="https://huggingface.co/datasets/uoft-cs/cifar10/resolve/main/plain_text"
curl -L -o train.parquet "$base/train-00000-of-00001.parquet"
curl -L -o test.parquet  "$base/test-00000-of-00001.parquet"
cd .. && python src/prepare_data.py

# 실험 재현
python src/run_baselines.py   # ViT·CNN baseline (Fig 1-5,8,9)
python src/run_patch.py       # patch size (Fig 6)
python src/run_capacity.py    # capacity depth×embed (Fig 7)
python src/run_headsweep.py   # head 수 스윕 4/8/16, param-neutral (Fig 7e)
python src/run_twist.py       # Hybrid CNN+ViT (Fig 10)
python src/run_ablation.py    # augmentation 2×2 ablation (Fig 11)
python src/run_distill.py     # DeiT knowledge distillation (Fig 12)
```

## 구조
```
src/      코드 (config, data, models/{vit,cnn,hybrid}, engine, attention, plots, run_*)
res/      모든 결과 figure (fig01~fig10) + logs/ (epoch별 csv, 결과 json)
data/     CIFAR-10 numpy 배열
checkpoints/  학습된 가중치
report.md     전체 리포트
```

- 환경: Python 3.11 / PyTorch 2.6 / RTX 4090, **seed=42 고정**, 전 실험 30 epoch / AdamW / batch 256.
- 데이터: 공식 CIFAR-10 (45,000 train / 5,000 val / 10,000 test, seed 42 분할).
