"""학습된 모델로 영상/사진을 판정하는 추론 모듈.

웹앱(app.py)이 이 모듈을 불러서 쓰고, 터미널에서 바로 실행할 수도 있다.

사용법:
    python predict.py 영상.MOV 사진.jpg                   # 가장 성능 좋은 모델 자동 선택
    python predict.py --ckpt runs/resnet18_finetune_adam_aug/best.pth 영상.MOV
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from config import CLASS_KO, FRAME_SHORT_SIDE, RUNS_DIR, WEIGHTS_DIR
from data import build_transforms
from models import build_model
from video_utils import IMAGE_EXT, filter_blurry, read_image, read_video_frames, resize_short_side, video_duration


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class Predictor:
    """best.pth 하나를 불러와 이미지 묶음의 클래스 확률을 계산한다."""

    def __init__(self, ckpt_path: str | Path, device: torch.device | None = None):
        # weights_only=True: 가중치와 기본 자료형만 읽어서 안전하게 불러온다
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        self.classes: list[str] = ckpt["classes"]
        # Grad-CAM이 모델 종류와 입력 크기를 알아야 해서 함께 기억해 둔다
        self.model_name: str = ckpt["model"]
        self.img_size: int = ckpt["img_size"]
        self.resize: int = ckpt["resize"]
        self.device = device or get_device()
        # pretrained=False: 학습된 가중치로 바로 덮어쓰므로 ImageNet 가중치를 받을 필요가 없다
        self.net = build_model(ckpt["model"], ckpt["mode"], pretrained=False,
                               num_classes=len(self.classes))
        self.net.load_state_dict(ckpt["state_dict"])
        self.net.to(self.device).eval()
        # 학습 때와 똑같은 평가용 전처리
        _, self.transform = build_transforms(ckpt["img_size"], ckpt["resize"], aug=False)

    @torch.no_grad()
    def predict_arrays(self, images: list[np.ndarray], batch_size: int = 32) -> np.ndarray:
        """RGB 배열 리스트 → 클래스 확률 배열 (N, 클래스 수)"""
        probs = []
        for i in range(0, len(images), batch_size):
            batch = torch.stack([self.transform(Image.fromarray(img)) for img in images[i:i + batch_size]])
            logits = self.net(batch.to(self.device))
            probs.append(torch.softmax(logits, 1).cpu().numpy())
        return np.concatenate(probs)


def _summarize(predictor: Predictor, times: list[float], frames: list[np.ndarray],
               dropped: int = 0) -> dict:
    """프레임별 확률을 구하고 평균 내서 최종 판정을 만든다."""
    probs = predictor.predict_arrays(frames)
    mean_prob = probs.mean(axis=0)  # 세션 단위 평가와 같은 방식: 프레임 확률의 평균
    return {
        "times": times,
        "frames": frames,
        "probs": probs,
        "mean_prob": mean_prob,
        "label": predictor.classes[int(mean_prob.argmax())],
        "dropped": dropped,
    }


def analyze_video(predictor: Predictor, path: str | Path, fps: float = 2.0,
                  max_frames: int = 60, blur_ratio: float = 0.5) -> dict:
    """영상을 판정한다. 학습 데이터를 만들 때와 같은 방식으로 프레임을 뽑고 흐린 프레임을 거른다."""
    duration = video_duration(path)
    if duration * fps > max_frames:  # 긴 영상은 간격을 넓혀 max_frames장만 고르게 뽑는다
        fps = max_frames / duration
    sampled = read_video_frames(path, fps=fps, trim_sec=0.3, short_side=FRAME_SHORT_SIDE)
    if not sampled:
        raise ValueError("영상에서 프레임을 읽지 못했습니다. 파일 형식을 확인해 주세요.")
    images = [img for _, img in sampled]
    keep, _ = filter_blurry(images, blur_ratio)
    return _summarize(predictor, [sampled[i][0] for i in keep], [images[i] for i in keep],
                      dropped=len(images) - len(keep))


def analyze_image(predictor: Predictor, img_rgb: np.ndarray) -> dict:
    """사진 한 장을 판정한다. 학습 프레임과 같은 배율이 되도록 먼저 크기를 맞춘다."""
    return _summarize(predictor, [0.0], [resize_short_side(img_rgb, FRAME_SHORT_SIDE)])


def list_checkpoints(runs_dir: Path = RUNS_DIR) -> list[tuple[str, Path]]:
    """사용할 수 있는 모델 목록: [(표시 이름, 경로), ...]

    weights/ 의 데모용 모델을 맨 앞에 두고, 그 뒤에 runs/ 의 실험 모델을 성능 좋은 순서로 붙인다.
    """
    demo = [(f"[데모용] {p.stem}", p) for p in sorted(WEIGHTS_DIR.glob("*.pth"))]
    found = []
    for ckpt in runs_dir.glob("*/best.pth"):
        score, desc = (0.0, 0.0, 0.0), ""
        res_path = ckpt.parent / "results.json"
        if res_path.exists():
            res = json.loads(res_path.read_text(encoding="utf-8"))
            test = res.get("test") or {}
            # 테스트 세션 정확도 → 테스트 프레임 정확도 → 검증 정확도 순으로 기준을 잡는다
            score = (test.get("session_acc", 0.0), test.get("frame_acc", 0.0), res.get("best_val_acc", 0.0))
            if test:
                desc = f" · 테스트 {test.get('frame_acc', 0):.0%}"
            else:
                desc = f" · 검증 {res.get('best_val_acc', 0):.0%}"
        found.append((score, f"{ckpt.parent.name}{desc}", ckpt))
    found.sort(key=lambda x: x[0], reverse=True)
    return demo + [(label, path) for _, label, path in found]


def main() -> None:
    parser = argparse.ArgumentParser(description="설탕/소금 판정")
    parser.add_argument("files", nargs="+", type=Path, help="영상 또는 사진 파일")
    parser.add_argument("--ckpt", type=Path, default=None, help="사용할 best.pth (생략하면 최고 성능 모델)")
    args = parser.parse_args()

    ckpt = args.ckpt
    if ckpt is None:
        candidates = list_checkpoints()
        if not candidates:
            raise SystemExit("runs 폴더에 학습된 모델이 없습니다. train.py를 먼저 실행하세요.")
        ckpt = candidates[0][1]
    predictor = Predictor(ckpt)
    print(f"모델: {ckpt}")

    for f in args.files:
        if f.suffix.lower() in IMAGE_EXT:
            result = analyze_image(predictor, read_image(f))
        else:
            result = analyze_video(predictor, f)
        conf = float(result["mean_prob"].max())
        print(f"{f.name}: {CLASS_KO[result['label']]} ({conf:.1%}, 프레임 {len(result['frames'])}장)")


if __name__ == "__main__":
    main()
