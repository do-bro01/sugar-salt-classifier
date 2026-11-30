"""촬영한 영상(또는 사진)에서 학습용 프레임을 뽑는 스크립트.

사용법:
    python extract_frames.py                     # raw_videos 전체 처리
    python extract_frames.py --fps 3 --blur-ratio 0.5

파일 이름 규칙 (이 규칙을 지켜야 세션 단위 분할이 가능하다):
    raw_videos/<클래스>/<제품코드>_s<세션번호>[_자유메모].<확장자>

    예) raw_videos/salt/salt1_s01_black_light.MOV
        raw_videos/sugar/sugar2_s12.mp4
        raw_videos/salt/salt3_s04_photo1.HEIC   (사진도 같은 세션으로 묶을 수 있음)

결과:
    frames/<클래스>/<제품코드>_<세션>/<원본파일명>_f0001.jpg
"""
import argparse
import re
from collections import defaultdict
from pathlib import Path

import cv2

from config import CLASSES, FRAME_SHORT_SIDE, FRAMES_DIR, RAW_DIR
from video_utils import IMAGE_EXT, VIDEO_EXT, filter_blurry, read_image, read_video_frames

# "salt1_s03_메모" → product="salt1", session="3"
NAME_RE = re.compile(r"^(?P<product>[a-z]+\d+)_s(?P<session>\d+)", re.IGNORECASE)


def parse_name(path: Path) -> tuple[str, str] | None:
    """파일 이름에서 (제품코드, 세션) 을 꺼낸다. 규칙에 맞지 않으면 None."""
    m = NAME_RE.match(path.stem)
    if not m:
        return None
    product = m.group("product").lower()
    session = f"s{int(m.group('session')):02d}"  # s1 → s01 로 통일
    return product, session


def save_rgb(path: Path, img_rgb) -> None:
    """RGB 배열을 JPEG로 저장한다 (OpenCV는 BGR 순서를 쓰므로 변환 후 저장)."""
    cv2.imwrite(str(path), cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])


def main() -> None:
    parser = argparse.ArgumentParser(description="영상/사진에서 학습용 프레임 추출")
    parser.add_argument("--src", type=Path, default=RAW_DIR, help="촬영 원본 폴더")
    parser.add_argument("--out", type=Path, default=FRAMES_DIR, help="프레임 저장 폴더")
    parser.add_argument("--fps", type=float, default=2.0, help="1초에 뽑을 프레임 수")
    parser.add_argument("--trim", type=float, default=0.5, help="영상 앞뒤로 버릴 시간(초)")
    parser.add_argument("--short-side", type=int, default=FRAME_SHORT_SIDE,
                        help="저장할 프레임의 짧은 변 크기(px). 0이면 원본 크기 유지")
    parser.add_argument("--blur-ratio", type=float, default=0.5,
                        help="영상 선명도 중앙값의 이 비율보다 흐린 프레임은 버림 (0이면 끔)")
    args = parser.parse_args()

    short_side = args.short_side or None
    stats = defaultdict(lambda: {"sessions": set(), "frames": 0, "dropped": 0})
    skipped = []

    for cls in CLASSES:
        cls_dir = args.src / cls
        if not cls_dir.is_dir():
            print(f"[경고] 폴더가 없습니다: {cls_dir}")
            continue

        for src in sorted(cls_dir.iterdir()):
            ext = src.suffix.lower()
            if ext not in VIDEO_EXT | IMAGE_EXT:
                continue
            parsed = parse_name(src)
            if parsed is None:
                skipped.append(f"{src.name} (이름 규칙 불일치)")
                continue
            product, session = parsed
            # 소금 폴더에 sugar1 영상이 들어가는 실수를 막는다
            if not product.startswith(cls):
                skipped.append(f"{src.name} ({cls} 폴더에 다른 클래스의 제품코드)")
                continue

            out_dir = args.out / cls / f"{product}_{session}"
            out_dir.mkdir(parents=True, exist_ok=True)
            # 같은 원본을 다시 처리할 때 예전 결과가 섞이지 않도록 먼저 지운다
            for old in out_dir.glob(f"{src.stem}_f*.jpg"):
                old.unlink()

            if ext in VIDEO_EXT:
                frames = [img for _, img in read_video_frames(src, args.fps, args.trim, short_side)]
                keep, _ = filter_blurry(frames, args.blur_ratio)
            else:
                frames = [read_image(src, short_side)]
                keep = [0]

            for n, i in enumerate(keep, start=1):
                save_rgb(out_dir / f"{src.stem}_f{n:04d}.jpg", frames[i])

            key = (cls, product)
            stats[key]["sessions"].add(session)
            stats[key]["frames"] += len(keep)
            stats[key]["dropped"] += len(frames) - len(keep)
            print(f"  {cls}/{src.name}: {len(keep)}장 저장 (흐린 프레임 {len(frames) - len(keep)}장 제외)")

    # ---- 요약 출력 ----
    print("\n=== 추출 결과 ===")
    print(f"{'클래스':<6} {'제품':<8} {'세션':>4} {'프레임':>6} {'제외':>5}")
    totals = defaultdict(int)
    for (cls, product), s in sorted(stats.items()):
        print(f"{cls:<6} {product:<8} {len(s['sessions']):>4} {s['frames']:>6} {s['dropped']:>5}")
        totals[cls] += s["frames"]
    for cls in CLASSES:
        print(f"→ {cls} 전체: {totals[cls]}장")
    if skipped:
        print("\n[건너뛴 파일]")
        for s in skipped:
            print("  -", s)


if __name__ == "__main__":
    main()
