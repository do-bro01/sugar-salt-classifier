"""영상과 사진을 읽고, 흐린 프레임을 걸러내는 공통 함수.

프레임 추출(extract_frames.py)과 웹앱 추론(predict.py)이 같은 함수를 써야
학습 때와 데모 때의 전처리가 똑같아진다. 그래서 따로 모아 두었다.
"""
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

try:
    # 아이폰 기본 사진 형식(HEIC)도 PIL로 열 수 있게 등록한다
    import pillow_heif

    pillow_heif.register_heif_opener()
except ImportError:  # pillow-heif가 없으면 HEIC만 못 열고 나머지는 정상 동작
    pass

VIDEO_EXT = {".mov", ".mp4", ".m4v", ".avi", ".mkv"}
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".heic", ".heif", ".webp"}


def sharpness(img_rgb: np.ndarray) -> float:
    """라플라시안 분산으로 선명도를 계산한다.

    경계가 또렷할수록 라플라시안(2차 미분) 값의 분산이 커진다.
    접사 촬영은 조금만 흔들려도 초점이 나가므로, 이 값으로 흐린 프레임을 거른다.
    """
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def resize_short_side(img_rgb: np.ndarray, short_side: int | None) -> np.ndarray:
    """짧은 변이 short_side가 되도록 줄인다. 원본이 더 작으면 키우지 않는다."""
    h, w = img_rgb.shape[:2]
    if short_side is None or min(h, w) <= short_side:
        return img_rgb
    scale = short_side / min(h, w)
    new_size = (round(w * scale), round(h * scale))
    return cv2.resize(img_rgb, new_size, interpolation=cv2.INTER_AREA)


def video_duration(path: str | Path) -> float:
    """영상 길이(초)를 반환한다. 알 수 없으면 0."""
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 0
    total = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    cap.release()
    return total / fps if fps > 0 else 0.0


def read_video_frames(
    path: str | Path,
    fps: float = 2.0,
    trim_sec: float = 0.5,
    short_side: int | None = None,
) -> list[tuple[float, np.ndarray]]:
    """영상에서 초당 fps장씩 프레임을 뽑는다.

    Args:
        path: 영상 파일 경로
        fps: 1초에 뽑을 프레임 수
        trim_sec: 앞뒤로 잘라낼 시간(초). 녹화 버튼을 누를 때의 흔들림을 버린다.
        short_side: 저장 용량을 줄이기 위해 짧은 변을 이 크기로 줄인다 (None이면 원본 크기)

    Returns:
        (영상 속 시각(초), RGB 이미지 배열) 의 리스트
    """
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(f"영상을 열 수 없습니다: {path}")

    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    step = max(1, round(src_fps / fps))  # 몇 프레임마다 한 장씩 뽑을지

    # 영상이 충분히 길 때만 앞뒤를 자른다 (짧은 영상은 통째로 사용)
    skip = int(trim_sec * src_fps)
    if total > 4 * skip:
        start, end = skip, total - skip
    else:
        start, end = 0, total if total > 0 else 10**9

    frames = []
    idx = 0
    while idx < end:
        # grab()은 디코딩만 하고 이미지 변환은 하지 않아서 빠르다.
        # 실제로 쓸 프레임만 retrieve()로 꺼낸다.
        if not cap.grab():
            break
        if idx >= start and (idx - start) % step == 0:
            ok, bgr = cap.retrieve()
            if ok:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                frames.append((idx / src_fps, resize_short_side(rgb, short_side)))
        idx += 1
    cap.release()
    return frames


def read_image(path: str | Path, short_side: int | None = None) -> np.ndarray:
    """사진 파일을 RGB 배열로 읽는다. 아이폰 사진의 회전 정보(EXIF)도 반영한다."""
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        return resize_short_side(np.array(im), short_side)


def filter_blurry(images: list[np.ndarray], ratio: float) -> tuple[list[int], list[float]]:
    """같은 영상 안에서 상대적으로 흐린 프레임을 골라낸다.

    조명이나 배경에 따라 선명도 값의 절대 크기가 달라지므로, 고정된 기준 대신
    "그 영상의 선명도 중앙값 × ratio" 보다 낮은 프레임을 흐리다고 본다.

    Returns:
        (남길 프레임의 인덱스 리스트, 전체 프레임의 선명도 리스트)
    """
    scores = [sharpness(img) for img in images]
    if ratio <= 0 or len(images) < 3:
        return list(range(len(images))), scores
    threshold = ratio * float(np.median(scores))
    keep = [i for i, s in enumerate(scores) if s >= threshold]
    return keep, scores
