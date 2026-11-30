"""runs/*/results.json 을 모아 실험 비교표를 만든다.

사용법:
    python compare_runs.py

결과는 화면에 출력되고 runs/summary.md 로도 저장된다 (README, PPT에 붙여 넣기용).
"""
import argparse
import json
from pathlib import Path

from config import RUNS_DIR


def pct(value) -> str:
    """0.9512 → '95.1%', 값이 없으면 '-'"""
    return f"{value * 100:.1f}%" if isinstance(value, (int, float)) else "-"


def main() -> None:
    parser = argparse.ArgumentParser(description="실험 결과 비교표 만들기")
    parser.add_argument("--runs", type=Path, default=RUNS_DIR, help="학습 결과 폴더")
    args = parser.parse_args()

    rows = []
    for path in sorted(args.runs.glob("*/results.json")):
        r = json.loads(path.read_text(encoding="utf-8"))
        test, unseen = r.get("test") or {}, r.get("test_unseen") or {}
        rows.append([
            r["name"], r["model"], r["mode"], r["optimizer"], "O" if r["aug"] else "X",
            f"{r['trainable_params']:,}", pct(r["best_val_acc"]),
            pct(test.get("frame_acc")), pct(test.get("session_acc")),
            pct(unseen.get("frame_acc")), pct(unseen.get("session_acc")),
            f"{r['train_time_sec']:.0f}s",
        ])
    if not rows:
        raise SystemExit("runs 폴더에 결과가 없습니다. train.py를 먼저 실행하세요.")

    header = ["실험", "모델", "방식", "최적화", "증강", "학습 파라미터", "검증",
              "테스트(프레임)", "테스트(세션)", "처음 보는 제품(프레임)", "처음 보는 제품(세션)", "학습 시간"]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    table = "\n".join(lines)
    print(table)
    (args.runs / "summary.md").write_text(table + "\n", encoding="utf-8")
    print(f"\n저장: {args.runs / 'summary.md'}")


if __name__ == "__main__":
    main()
