#!/usr/bin/env bash
# 기획서의 실험 계획을 순서대로 실행하는 스크립트.
# 사용법: bash run_experiments.sh
# 각 실험 결과는 runs/<실험이름>/ 에 저장되고, 마지막에 비교표(runs/summary.md)를 만든다.
set -e
EPOCHS=${EPOCHS:-10}

# ---- STEP 1. 기준 모델 (9장) ----
python train.py --model cnn_basic --optimizer sgd --no-aug --epochs "$EPOCHS"

# ---- STEP 2. 튜닝 (10장): 기법을 하나씩 더하며 효과 확인 ----
python train.py --model cnn_basic --optimizer adam --no-aug --epochs "$EPOCHS"   # + Adam
python train.py --model cnn_tuned --optimizer adam --no-aug --epochs "$EPOCHS"   # + 층 추가, BatchNorm, Dropout
python train.py --model cnn_tuned --optimizer adam --aug    --epochs "$EPOCHS"   # + 데이터 증강

# ---- STEP 3. 사전학습 모델 (11장) ----
python train.py --model resnet18     --mode transfer --optimizer adam --epochs "$EPOCHS"  # 전이학습
python train.py --model resnet18     --mode finetune --optimizer adam --epochs "$EPOCHS"  # 파인튜닝
python train.py --model mobilenet_v3 --mode finetune --optimizer adam --epochs "$EPOCHS"  # 가벼운 모델

python compare_runs.py
