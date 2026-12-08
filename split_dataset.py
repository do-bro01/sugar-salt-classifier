"""추출한 프레임을 "세션 단위"로 train / val / test / test_unseen 으로 나눈다.

왜 세션 단위인가?
    같은 영상에서 0.5초 간격으로 뽑은 프레임은 거의 똑같다. 프레임 단위로 무작위로
    나누면 거의 같은 사진이 학습과 테스트에 동시에 들어가서 정확도가 부풀려진다.
    그래서 한 세션(한 번 덜어서 찍은 영상)의 프레임은 반드시 한 곳에만 넣는다.

나누는 규칙:
    - config.TEST_ONLY_PRODUCTS 의 제품 → 전부 test_unseen (처음 보는 제품 평가용)
    - 나머지 제품 → 제품마다 세션을 섞은 뒤 VAL_RATIO, TEST_RATIO 만큼 val, test로
    (현재 설정은 TEST_RATIO = 0, TEST_ONLY_PRODUCTS = [] 이라 train / val 로만 나뉜다.
     테스트는 학습에 없는 배경에서 따로 찍은 frames_test/ 로 한다.)

결과 폴더 (ImageFolder와 같은 구조):
    dataset/<split>/<클래스>/<제품>_<세션>_<원본프레임이름>.jpg
    dataset/split.csv   ← 어떤 세션이 어디로 갔는지 기록

사용법:
    python split_dataset.py
"""
import argparse
import csv
import os
import random
import shutil
from collections import defaultdict
from pathlib import Path

from config import CLASSES, DATASET_DIR, FRAMES_DIR, SEED, TEST_ONLY_PRODUCTS, TEST_RATIO, VAL_RATIO

SPLITS = ["train", "val", "test", "test_unseen"]


def split_counts(n: int) -> tuple[int, int]:
    """세션 n개에서 val, test로 보낼 개수를 정한다. 세션이 적어도 val은 최소 1개 확보."""
    if n >= 3:
        n_val = max(1, round(n * VAL_RATIO))
        n_test = max(1, round(n * TEST_RATIO)) if TEST_RATIO > 0 else 0
    elif n == 2:
        n_val, n_test = 1, 0
    else:
        n_val, n_test = 0, 0
    return n_val, n_test


def link_or_copy(src: Path, dst: Path) -> None:
    """하드링크로 만들어 디스크 용량을 아끼고, 안 되면 복사한다."""
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def main() -> None:
    parser = argparse.ArgumentParser(description="세션 단위 데이터 분할")
    parser.add_argument("--src", type=Path, default=FRAMES_DIR, help="프레임 폴더")
    parser.add_argument("--out", type=Path, default=DATASET_DIR, help="분할 결과 폴더")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    # dataset 폴더는 매번 새로 만든다 (이전 분할 결과가 섞이지 않게)
    if args.out.exists():
        shutil.rmtree(args.out)

    # (클래스, 제품) → 세션 폴더 목록
    groups: dict[tuple[str, str], list[Path]] = defaultdict(list)
    for cls in CLASSES:
        for sess_dir in sorted((args.src / cls).glob("*_s*")):
            if sess_dir.is_dir() and any(sess_dir.glob("*.jpg")):
                product = sess_dir.name.rsplit("_", 1)[0]
                groups[(cls, product)].append(sess_dir)

    if not groups:
        raise SystemExit(f"프레임이 없습니다. 먼저 extract_frames.py를 실행하세요: {args.src}")

    rng = random.Random(args.seed)
    rows = []  # split.csv에 기록할 내용
    counts = defaultdict(lambda: defaultdict(int))  # counts[split][cls] = 프레임 수
    sess_counts = defaultdict(lambda: defaultdict(int))  # 세션 수

    for (cls, product), sessions in sorted(groups.items()):
        sessions = sorted(sessions)
        if product in TEST_ONLY_PRODUCTS:
            assignment = {s: "test_unseen" for s in sessions}
        else:
            rng.shuffle(sessions)
            n_val, n_test = split_counts(len(sessions))
            assignment = {}
            for i, s in enumerate(sessions):
                if i < n_val:
                    assignment[s] = "val"
                elif i < n_val + n_test:
                    assignment[s] = "test"
                else:
                    assignment[s] = "train"
            if len(sessions) < 3 and TEST_RATIO > 0:
                print(f"[주의] {product}: 세션이 {len(sessions)}개뿐이라 test에 넣지 못했습니다")

        for sess_dir, split in sorted(assignment.items()):
            dst_dir = args.out / split / cls
            dst_dir.mkdir(parents=True, exist_ok=True)
            frames = sorted(sess_dir.glob("*.jpg"))
            for f in frames:
                # 파일 이름 앞에 "<제품>_<세션>_" 을 붙여 두면 나중에 세션별 정확도를 계산할 수 있다
                link_or_copy(f, dst_dir / f"{sess_dir.name}_{f.name}")
            rows.append({"class": cls, "product": product, "session": sess_dir.name,
                         "split": split, "frames": len(frames)})
            counts[split][cls] += len(frames)
            sess_counts[split][cls] += 1

    # ---- 분할 기록 저장 ----
    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / "split.csv", "w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=["class", "product", "session", "split", "frames"])
        writer.writeheader()
        writer.writerows(rows)

    # ---- 요약 출력 ----
    print("=== 분할 결과 (세션 수 / 프레임 수) ===")
    print(f"{'split':<12}" + "".join(f"{c:>18}" for c in CLASSES))
    for split in SPLITS:
        cells = "".join(f"{sess_counts[split][c]:>8}세션 {counts[split][c]:>6}장" for c in CLASSES)
        print(f"{split:<12}{cells}")

    # 학습 데이터의 클래스 불균형 경고 (학습 때 손실 가중치로 보정은 하지만 알고는 있어야 함)
    tr = [counts["train"][c] for c in CLASSES]
    if min(tr) > 0 and max(tr) / min(tr) > 1.5:
        print(f"\n[주의] 학습 데이터 클래스 비율이 {max(tr) / min(tr):.1f}배 차이 납니다. "
              "적은 쪽 세션을 더 촬영하는 것을 권장합니다.")
    print(f"\n분할 기록: {args.out / 'split.csv'}")


if __name__ == "__main__":
    main()
