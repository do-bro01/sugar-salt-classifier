"""모델 학습 + 평가 스크립트.

사용법 (예시):
    python train.py --model cnn_basic --optimizer sgd --no-aug        # STEP 1 기준 모델
    python train.py --model cnn_tuned --optimizer adam                # STEP 2 튜닝
    python train.py --model resnet18 --mode finetune --optimizer adam # STEP 3 전이학습

결과는 runs/<실험이름>/ 에 저장된다.
    best.pth       검증 정확도가 가장 높았던 시점의 가중치 (웹앱에서 사용)
    history.csv    에폭별 손실/정확도
    curves.png     학습 곡선 그래프
    results.json   최종 평가 지표 (compare_runs.py가 모아서 표로 만든다)
"""
import argparse
import copy
import csv
import json
import random
import time
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # 창을 띄우지 않고 파일로만 그래프 저장
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import MaxNLocator

# 그래프의 한글이 깨지지 않도록, 설치된 한글 글꼴 중 하나를 고른다 (맥 → 윈도우 → 리눅스 순)
_installed = {f.name for f in font_manager.fontManager.ttflist}
plt.rcParams["font.family"] = next(
    (f for f in ["AppleGothic", "Malgun Gothic", "NanumGothic"] if f in _installed), "DejaVu Sans")
plt.rcParams["axes.unicode_minus"] = False
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from config import CLASSES, DATASET_DIR, IMAGENET_MEAN, IMAGENET_STD, RUNS_DIR, SEED
from data import FrameDataset, build_transforms
from models import MODEL_NAMES, PRETRAINED_MODELS, build_model, count_params


def get_device() -> torch.device:
    """사용할 장치 선택: NVIDIA GPU(cuda) > 맥 GPU(mps) > CPU"""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed: int) -> None:
    """수업의 torch_seed()와 같은 역할: 실행할 때마다 결과가 같도록 난수를 고정한다."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def default_lr(model: str, mode: str, optimizer: str) -> float:
    """학습률 기본값. 처음부터 학습하는 CNN은 크게, 사전학습 모델 파인튜닝은 작게 잡는다."""
    if model not in PRETRAINED_MODELS:
        return 0.01 if optimizer == "sgd" else 0.001
    if mode == "transfer":  # 새로 붙인 마지막 층만 학습하므로 조금 커도 된다
        return 0.001
    return 0.001 if optimizer == "sgd" else 0.0001


def run_epoch(net, loader, criterion, device, optimizer=None):
    """한 에폭을 돈다. optimizer가 있으면 학습, 없으면 평가만 한다.

    Returns:
        (평균 손실, 정확도, 각 샘플의 클래스 확률 배열)
    """
    training = optimizer is not None
    net.train(training)
    total_loss, correct, n = 0.0, 0, 0
    all_probs = []

    with torch.set_grad_enabled(training):
        for inputs, labels in tqdm(loader, leave=False, desc="train" if training else "eval"):
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = net(inputs)                  # 예측 계산
            loss = criterion(outputs, labels)      # 손실 계산
            if training:
                optimizer.zero_grad()              # 경사 초기화
                loss.backward()                    # 경사 계산
                optimizer.step()                   # 파라미터 수정

            total_loss += loss.item() * len(labels)
            correct += (outputs.argmax(1) == labels).sum().item()
            n += len(labels)
            all_probs.append(torch.softmax(outputs, 1).detach().cpu().numpy())

    return total_loss / n, correct / n, np.concatenate(all_probs)


def evaluate_split(net, root: Path, eval_tf, criterion, device, batch_size: int) -> dict | None:
    """한 분할(test 등)을 평가해 프레임 단위 / 세션 단위 정확도를 계산한다."""
    if not root.is_dir():
        return None
    ds = FrameDataset(root, eval_tf)
    if len(ds) == 0:
        return None
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)
    _, frame_acc, probs = run_epoch(net, loader, criterion, device)
    labels = np.array(ds.targets)
    preds = probs.argmax(1)

    # 세션 단위: 한 영상의 모든 프레임 확률을 평균 내서 판정 (웹앱과 같은 방식)
    by_session = defaultdict(list)
    for sid, p, y in zip(ds.session_ids(), probs, labels):
        by_session[sid].append((p, y))
    sess_correct = 0
    for items in by_session.values():
        mean_prob = np.mean([p for p, _ in items], axis=0)
        sess_correct += int(mean_prob.argmax() == items[0][1])

    # 혼동 행렬: confusion[정답][예측]
    confusion = [[int(((labels == t) & (preds == p)).sum()) for p in range(len(CLASSES))]
                 for t in range(len(CLASSES))]
    return {
        "frame_acc": round(float(frame_acc), 4),
        "session_acc": round(sess_correct / len(by_session), 4),
        "n_frames": len(ds),
        "n_sessions": len(by_session),
        "confusion": confusion,
    }


# 그래프 색: 색약이 있어도 구분되는지 검증된 파랑/주황 조합, 글자는 회색 계열
SERIES_COLORS = {"train": "#257de0", "val": "#f47230"}
TEXT_PRIMARY, TEXT_SECONDARY, GRID = "#191919", "#666666", "#e6e6e6"


def plot_curves(history: list[dict], path: Path, title: str) -> None:
    """손실과 정확도 학습 곡선을 저장한다 (수업의 evaluate_history와 같은 그림)."""
    epochs = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, metric, label in [(axes[0], "loss", "손실(loss)"), (axes[1], "acc", "정확도(accuracy)")]:
        for split in ["train", "val"]:
            ys = [h[f"{split}_{metric}"] for h in history]
            ax.plot(epochs, ys, color=SERIES_COLORS[split], linewidth=2, label=split)
            # 선 끝에 이름을 직접 붙여서 범례를 보지 않아도 구분되게 한다
            ax.annotate(split, (epochs[-1], ys[-1]), xytext=(6, 0), textcoords="offset points",
                        va="center", fontsize=9, color=TEXT_SECONDARY)
        ax.set_title(label, color=TEXT_PRIMARY, loc="left")
        ax.set_xlabel("epoch", color=TEXT_SECONDARY)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))  # 에폭은 정수만 표시
        ax.grid(color=GRID, linewidth=0.8)
        ax.tick_params(colors=TEXT_SECONDARY)
        for side in ["top", "right"]:
            ax.spines[side].set_visible(False)
        for side in ["left", "bottom"]:
            ax.spines[side].set_color("#cccccc")
        ax.legend(frameon=False, labelcolor=TEXT_PRIMARY)
    fig.suptitle(title, color=TEXT_PRIMARY)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="설탕/소금 분류 모델 학습")
    parser.add_argument("--model", choices=MODEL_NAMES, default="cnn_basic")
    parser.add_argument("--mode", choices=["finetune", "transfer"], default="finetune",
                        help="사전학습 모델의 학습 방식 (CNN 모델에서는 무시)")
    parser.add_argument("--optimizer", choices=["sgd", "adam"], default="sgd")
    parser.add_argument("--lr", type=float, default=None, help="학습률 (생략하면 모델별 기본값)")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--img-size", type=int, default=224, help="모델 입력 크기")
    parser.add_argument("--resize", type=int, default=256, help="자르기 전에 짧은 변을 맞출 크기")
    parser.add_argument("--aug", action=argparse.BooleanOptionalAction, default=True,
                        help="데이터 증강 사용 여부 (--no-aug 로 끔)")
    parser.add_argument("--data", type=Path, default=DATASET_DIR)
    parser.add_argument("--runs", type=Path, default=RUNS_DIR)
    parser.add_argument("--name", default=None, help="실험 이름 (생략하면 설정으로 자동 생성)")
    parser.add_argument("--workers", type=int, default=0, help="DataLoader 작업 프로세스 수")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    is_pretrained = args.model in PRETRAINED_MODELS
    mode = args.mode if is_pretrained else "scratch"
    lr = args.lr or default_lr(args.model, mode, args.optimizer)
    name = args.name or f"{args.model}_{mode}_{args.optimizer}_{'aug' if args.aug else 'noaug'}"
    out_dir = args.runs / name
    out_dir.mkdir(parents=True, exist_ok=True)

    set_seed(args.seed)
    device = get_device()
    print(f"[{name}] device={device}, lr={lr}")

    # ---- 데이터 ----
    train_tf, eval_tf = build_transforms(args.img_size, args.resize, args.aug)
    train_ds = FrameDataset(args.data / "train", train_tf)
    val_ds = FrameDataset(args.data / "val", eval_tf)
    if len(train_ds) == 0 or len(val_ds) == 0:
        raise SystemExit("학습/검증 데이터가 없습니다. split_dataset.py를 먼저 실행하세요.")
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.workers)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.workers)
    counts = np.bincount(train_ds.targets, minlength=len(CLASSES))
    print(f"학습 {len(train_ds)}장 {dict(zip(CLASSES, counts.tolist()))}, 검증 {len(val_ds)}장")

    # ---- 모델, 손실 함수, 최적화 함수 ----
    net = build_model(args.model, mode=args.mode, pretrained=True).to(device)
    trainable, total = count_params(net)
    print(f"파라미터: 학습 대상 {trainable:,} / 전체 {total:,}")

    # 클래스별 프레임 수가 다르면 적은 클래스의 손실에 더 큰 가중치를 준다
    class_weights = torch.tensor(counts.sum() / (len(CLASSES) * np.maximum(counts, 1)),
                                 dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    params = [p for p in net.parameters() if p.requires_grad]  # 전이학습이면 마지막 층만
    if args.optimizer == "sgd":
        optimizer = optim.SGD(params, lr=lr, momentum=0.9)
    else:
        optimizer = optim.Adam(params, lr=lr)

    # ---- 학습 ----
    history = []
    best = {"val_acc": -1.0, "val_loss": float("inf"), "epoch": 0, "state": None}
    start = time.time()
    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_acc, _ = run_epoch(net, train_loader, criterion, device, optimizer)
        va_loss, va_acc, _ = run_epoch(net, val_loader, criterion, device)
        history.append({"epoch": epoch, "train_loss": tr_loss, "train_acc": tr_acc,
                        "val_loss": va_loss, "val_acc": va_acc})
        print(f"Epoch [{epoch}/{args.epochs}] loss: {tr_loss:.4f} acc: {tr_acc:.4f} "
              f"val_loss: {va_loss:.4f} val_acc: {va_acc:.4f}")

        # 검증 정확도가 가장 높은 시점을 저장 (같으면 손실이 더 낮은 쪽)
        if va_acc > best["val_acc"] or (va_acc == best["val_acc"] and va_loss < best["val_loss"]):
            best = {"val_acc": va_acc, "val_loss": va_loss, "epoch": epoch,
                    "state": copy.deepcopy({k: v.cpu() for k, v in net.state_dict().items()})}
    train_time = time.time() - start

    # ---- 저장 ----
    # 웹앱이 같은 모델을 다시 만들 수 있도록 설정값을 가중치와 함께 저장한다
    torch.save({
        "model": args.model, "mode": args.mode, "classes": CLASSES,
        "img_size": args.img_size, "resize": args.resize,
        "mean": IMAGENET_MEAN, "std": IMAGENET_STD,
        "state_dict": best["state"],
    }, out_dir / "best.pth")

    with open(out_dir / "history.csv", "w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)
    plot_curves(history, out_dir / "curves.png", name)

    # ---- 가장 좋았던 가중치로 테스트 ----
    net.load_state_dict(best["state"])
    results = {
        "name": name, "model": args.model, "mode": mode, "optimizer": args.optimizer,
        "lr": lr, "aug": args.aug, "epochs": args.epochs, "batch_size": args.batch_size,
        "trainable_params": trainable, "total_params": total,
        "best_epoch": best["epoch"], "best_val_acc": round(best["val_acc"], 4),
        "train_time_sec": round(train_time, 1), "device": str(device),
        "test": evaluate_split(net, args.data / "test", eval_tf, criterion, device, args.batch_size),
        "test_unseen": evaluate_split(net, args.data / "test_unseen", eval_tf, criterion, device,
                                      args.batch_size),
    }
    with open(out_dir / "results.json", "w", encoding="utf-8") as fp:
        json.dump(results, fp, ensure_ascii=False, indent=2)

    print(f"\n최고 검증 정확도 {best['val_acc']:.4f} (epoch {best['epoch']}), 학습 시간 {train_time:.0f}초")
    for key in ["test", "test_unseen"]:
        r = results[key]
        if r:
            print(f"{key:<12} 프레임 정확도 {r['frame_acc']:.4f} ({r['n_frames']}장), "
                  f"세션 정확도 {r['session_acc']:.4f} ({r['n_sessions']}세션)")
    print(f"결과 저장: {out_dir}")


if __name__ == "__main__":
    main()
