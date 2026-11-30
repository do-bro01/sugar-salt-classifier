"""Grad-CAM: 모델이 이미지의 어느 부분을 보고 판단했는지 히트맵으로 보여준다.

원리 (Selvaraju et al., 2017)
    1. 마지막 합성곱 층이 만든 특징 지도 A_k (채널 k개) 를 저장한다.
    2. 목표 클래스 점수 y_c 를 A_k 로 미분한 기울기(gradient)를 구한다. (수업의 역전파와 같은 계산)
    3. 기울기를 위치별로 평균 내면 "채널 k가 클래스 c 판단에 얼마나 중요했는지" 가중치 α_k 가 된다.
    4. CAM = ReLU(Σ_k α_k · A_k)  → 판단에 도움이 된 위치만 남긴 지도
    5. 입력 크기로 키워 원본 이미지 위에 겹친다.

사용법:
    python gradcam.py 영상.MOV 사진.jpg                       # 최고 성능 모델로 docs/gradcam/ 에 저장
    python gradcam.py --ckpt runs/xxx/best.pth --out 결과폴더 파일...

결과 이미지는 [모델이 본 이미지 | Grad-CAM 겹친 이미지] 를 나란히 붙인 PNG이며,
발표 자료나 README에 그대로 쓸 수 있다.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms

from config import CLASS_KO, FRAME_SHORT_SIDE, ROOT
from predict import Predictor, list_checkpoints
from video_utils import IMAGE_EXT, read_image, read_video_frames, resize_short_side, video_duration


def get_target_layer(model_name: str, net: nn.Module) -> nn.Module:
    """모델별로 Grad-CAM에 쓸 '마지막 합성곱 블록의 출력' 층을 고른다.

    마지막 합성곱 층은 공간 정보(어디에 무엇이 있는지)를 유지하면서도
    가장 높은 수준의 특징(결정 모양 등)을 담고 있어서 Grad-CAM에 가장 알맞다.
    """
    if model_name == "cnn_basic":
        return net.features[8]        # 마지막 Conv 뒤의 ReLU 출력 (56×56)
    if model_name == "cnn_tuned":
        return net.features[2][5]     # 세 번째 블록의 마지막 ReLU 출력 (56×56)
    if model_name == "resnet18":
        return net.layer4             # 마지막 잔차 블록 출력 (7×7)
    if model_name == "mobilenet_v3":
        return net.features[-1]       # 마지막 1×1 Conv 블록 출력 (7×7)
    raise ValueError(f"Grad-CAM 대상 층이 정의되지 않은 모델: {model_name}")


class GradCAM:
    """Predictor(학습된 모델)에 붙여서 쓰는 Grad-CAM 계산기."""

    def __init__(self, predictor: Predictor):
        self.p = predictor
        self.layer = get_target_layer(predictor.model_name, predictor.net)
        # 모델이 실제로 본 이미지(리사이즈 후 가운데 자르기)를 겹쳐 그리기용으로 만든다
        self.view = transforms.Compose([
            transforms.Resize(predictor.resize),
            transforms.CenterCrop(predictor.img_size),
        ])

    def compute(self, images: list[np.ndarray], target: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        """여러 장의 Grad-CAM을 한 번에 계산한다.

        Args:
            images: RGB 배열 리스트
            target: 설명할 클래스 번호. None이면 각 이미지의 예측 클래스를 설명한다.

        Returns:
            (cams: (N, H, W) 0~1 사이 값, probs: (N, 클래스 수))
        """
        store = {}

        def save_activation(_module, _inputs, output):
            store["act"] = output
            # 출력 텐서에 hook을 걸어 역전파 때 이 위치의 기울기를 받아 둔다
            output.register_hook(lambda grad: store.__setitem__("grad", grad))

        handle = self.layer.register_forward_hook(save_activation)
        try:
            x = torch.stack([self.p.transform(Image.fromarray(img)) for img in images]).to(self.p.device)
            # 전이학습 모델은 앞쪽 층의 파라미터가 고정되어 있어 계산 그래프가 끊길 수 있다.
            # 입력에 requires_grad를 켜서 대상 층까지 기울기가 흐르게 한다.
            x.requires_grad_(True)
            with torch.enable_grad():
                logits = self.p.net(x)
                classes = logits.argmax(1) if target is None else torch.full(
                    (len(images),), target, device=logits.device)
                # 각 이미지의 목표 클래스 점수를 더해 한 번에 역전파 (이미지끼리는 서로 영향 없음)
                score = logits.gather(1, classes[:, None]).sum()
                self.p.net.zero_grad(set_to_none=True)
                score.backward()
        finally:
            handle.remove()

        act, grad = store["act"].detach(), store["grad"].detach()
        weights = grad.mean(dim=(2, 3), keepdim=True)           # α_k: 채널별 중요도
        cam = torch.relu((weights * act).sum(dim=1))            # Σ α_k·A_k 후 ReLU
        cam = cam - cam.amin(dim=(1, 2), keepdim=True)          # 이미지마다 0~1로 정규화
        cam = cam / (cam.amax(dim=(1, 2), keepdim=True) + 1e-8)
        cam = torch.nn.functional.interpolate(                   # 입력 크기(224×224)로 키우기
            cam[:, None], size=(self.p.img_size, self.p.img_size), mode="bilinear", align_corners=False
        )[:, 0]
        probs = torch.softmax(logits.detach(), 1)
        return cam.cpu().numpy(), probs.cpu().numpy()

    def model_view(self, img_rgb: np.ndarray) -> np.ndarray:
        """모델이 실제로 본 영역(리사이즈 + 가운데 자르기)을 RGB 배열로 돌려준다."""
        return np.array(self.view(Image.fromarray(img_rgb)))

    @staticmethod
    def overlay(view_rgb: np.ndarray, cam: np.ndarray, strength: float = 0.6) -> np.ndarray:
        """히트맵을 이미지 위에 겹친다.

        중요도가 높은 곳일수록 색을 진하게 덮고, 낮은 곳은 원본이 그대로 보이게 해서
        결정의 모양과 히트맵을 함께 확인할 수 있게 했다.
        (색상표는 밝기가 고르게 변하는 INFERNO: 어두운 보라 → 주황 → 밝은 노랑)
        """
        heat = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
        heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB).astype(np.float32)
        alpha = (strength * cam)[..., None]
        out = view_rgb.astype(np.float32) * (1 - alpha) + heat * alpha
        return out.clip(0, 255).astype(np.uint8)

    def explain(self, images: list[np.ndarray], target: int | None = None) -> list[dict]:
        """이미지마다 {view, overlay, cam, probs} 를 만든다 (웹앱과 CLI가 공통으로 사용)."""
        cams, probs = self.compute(images, target)
        results = []
        for img, cam, prob in zip(images, cams, probs):
            view = self.model_view(img)
            results.append({"view": view, "overlay": self.overlay(view, cam), "cam": cam, "probs": prob})
        return results


def pair_image(view: np.ndarray, overlay: np.ndarray) -> np.ndarray:
    """[모델이 본 이미지 | Grad-CAM] 을 흰 간격을 두고 나란히 붙인다 (웹앱 갤러리용)."""
    gap = np.full((view.shape[0], 8, 3), 255, np.uint8)
    return np.concatenate([view, gap, overlay], axis=1)


def side_by_side(view: np.ndarray, overlay: np.ndarray, lines: list[str]) -> np.ndarray:
    """[원본 | Grad-CAM] 위에 설명 글자(여러 줄)를 넣은 발표용 이미지."""
    body = pair_image(view, overlay)
    bar = np.full((10 + 22 * len(lines), body.shape[1], 3), 255, np.uint8)
    # OpenCV는 한글을 그리지 못하므로 캡션은 영어/숫자로만 쓴다
    for k, text in enumerate(lines):
        cv2.putText(bar, text, (6, 24 + 22 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (25, 25, 25), 1, cv2.LINE_AA)
    return np.concatenate([bar, body], axis=0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Grad-CAM 이미지 저장")
    parser.add_argument("files", nargs="+", type=Path, help="영상 또는 사진 파일")
    parser.add_argument("--ckpt", type=Path, default=None, help="사용할 best.pth (생략하면 최고 성능 모델)")
    parser.add_argument("--out", type=Path, default=ROOT / "docs" / "gradcam", help="저장 폴더")
    parser.add_argument("--frames", type=int, default=4, help="영상에서 고를 프레임 수")
    args = parser.parse_args()

    ckpt = args.ckpt
    if ckpt is None:
        candidates = list_checkpoints()
        if not candidates:
            raise SystemExit("학습된 모델이 없습니다. train.py를 먼저 실행하세요.")
        ckpt = candidates[0][1]
    predictor = Predictor(ckpt)
    cam = GradCAM(predictor)
    args.out.mkdir(parents=True, exist_ok=True)
    print(f"모델: {ckpt} ({predictor.model_name})")

    for f in args.files:
        if f.suffix.lower() in IMAGE_EXT:
            images = [resize_short_side(read_image(f), FRAME_SHORT_SIDE)]
        else:
            # 영상 전체에서 고르게 args.frames 장을 뽑는다
            dur = max(video_duration(f), 1e-3)
            frames = read_video_frames(f, fps=max(args.frames / dur, 0.1), trim_sec=0.3,
                                       short_side=FRAME_SHORT_SIDE)
            idx = np.linspace(0, len(frames) - 1, min(args.frames, len(frames))).round().astype(int)
            images = [frames[i][1] for i in dict.fromkeys(idx)]

        for n, r in enumerate(cam.explain(images), start=1):
            cls = predictor.classes[int(r["probs"].argmax())]
            lines = [f"{f.stem} #{n}  pred: {cls} {r['probs'].max():.0%}",
                     "left: model input / right: Grad-CAM"]
            out_path = args.out / f"{f.stem}_cam{n}.png"
            Image.fromarray(side_by_side(r["view"], r["overlay"], lines)).save(out_path)
            print(f"  {out_path.name}: {CLASS_KO[cls]} {r['probs'].max():.0%}")
    print(f"저장 폴더: {args.out}")


if __name__ == "__main__":
    main()
