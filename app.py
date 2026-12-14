"""맛보지 않고 구별하는 AI - 로컬 웹앱.

실행:
    python app.py
브라우저가 자동으로 열린다 (기본 주소 http://127.0.0.1:7860).

구성:
    서버  : FastAPI. 판정은 predict.py, 판단 근거는 gradcam.py 를 그대로 쓴다.
    화면  : web/ 의 HTML·CSS·JS (직접 만든 화면, 인터넷 없이도 동작)

판정 과정을 화면에 실시간으로 보여주기 위해 /api/analyze 는 결과를 한 번에 보내지 않고
한 줄짜리 JSON(NDJSON)을 단계마다 흘려보낸다.
    start  → 분석할 프레임 수
    frame  → 프레임별 설탕 확률과 작은 미리보기 (몇 장씩 묶어서 계산)
    cam    → 판단 근거(Grad-CAM) 이미지
    done   → 최종 판정
"""
import argparse
import base64
import json
import tempfile
import threading
import webbrowser
from pathlib import Path

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from config import CLASS_KO, FRAME_SHORT_SIDE, ROOT, RUNS_DIR
from gradcam import GradCAM
from predict import Predictor, list_checkpoints
from video_utils import (IMAGE_EXT, VIDEO_EXT, filter_blurry, read_image, read_video_frames,
                         resize_short_side, video_duration)

# 확신도가 이 값보다 낮으면 "판단이 어렵다"고 솔직하게 표시한다
UNSURE_THRESHOLD = 0.65
# 판단 근거(Grad-CAM)를 보여줄 최대 프레임 수
CAM_FRAMES = 6
# 영상에서 뽑는 프레임 (학습 데이터를 만들 때와 같은 초당 2장, 최대 60장)
FPS, MAX_FRAMES, BLUR_RATIO = 2.0, 60, 0.5
# 프레임 확률을 몇 장씩 묶어 계산해서 화면에 흘려보낼지
CHUNK = 4

WEB_DIR = ROOT / "web"
ICON_DIR = ROOT / "assets" / "icons"

_predictors: dict[str, Predictor] = {}  # 같은 모델을 매번 다시 읽지 않도록 저장해 둔다
_cams: dict[str, GradCAM] = {}
_lock = threading.Lock()  # 판정은 한 번에 하나씩 (GPU 메모리를 나눠 쓰지 않도록)


def get_predictor(path: str) -> Predictor:
    if path not in _predictors:
        _predictors[path] = Predictor(path)
    return _predictors[path]


def get_cam(path: str) -> GradCAM:
    if path not in _cams:
        _cams[path] = GradCAM(get_predictor(path))
    return _cams[path]


def to_data_url(img_rgb: np.ndarray, size: int = 320, quality: int = 82) -> str:
    """RGB 배열 → 화면에 바로 넣을 수 있는 JPEG data URL (가운데 정사각형으로 잘라 축소)."""
    h, w = img_rgb.shape[:2]
    c = min(h, w)
    sq = img_rgb[(h - c) // 2:(h + c) // 2, (w - c) // 2:(w + c) // 2]
    sq = cv2.resize(sq, (size, size), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(sq, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()


MODEL_KO = {"cnn_basic": "기본 CNN", "cnn_tuned": "개선 CNN", "resnet18": "ResNet18", "mobilenet_v3": "MobileNetV3"}
MODE_KO = {"scratch": "처음부터 학습", "transfer": "전이학습", "finetune": "파인튜닝"}


def pretty_label(label: str) -> str:
    """'resnet18_finetune_adam_aug · 테스트 100%' → 'ResNet18 파인튜닝 · Adam · 증강 · 테스트 100%'"""
    name, _, rest = label.partition(" · ")
    prefix = ""
    if name.startswith("[데모용] "):
        prefix, name = "데모용 · ", name[len("[데모용] "):]
    for key, ko in MODEL_KO.items():
        if name.startswith(key + "_"):
            parts = name[len(key) + 1:].split("_")  # [방식, 최적화, 증강]
            words = [ko] + [MODE_KO.get(parts[0], parts[0])] if parts else [ko]
            if len(parts) > 1:
                words.append({"adam": "Adam", "sgd": "SGD"}.get(parts[1], parts[1]))
            if len(parts) > 2 and parts[2] == "aug":
                words.append("증강")
            name = " ".join(words[:2]) + "".join(f" · {w}" for w in words[2:])
            break
    return prefix + name + (f" · {rest}" if rest else "")


def line(obj: dict) -> bytes:
    return (json.dumps(obj, ensure_ascii=False) + "\n").encode()


def load_frames(path: Path, kind: str) -> tuple[list[float], list[np.ndarray], int]:
    """영상이면 프레임을 뽑아 흐린 것을 거르고, 사진이면 한 장을 학습 배율로 맞춘다."""
    if kind == "image":
        return [0.0], [read_image(path, FRAME_SHORT_SIDE)], 0
    fps = FPS
    duration = video_duration(path)
    if duration * fps > MAX_FRAMES:  # 긴 영상은 간격을 넓혀 MAX_FRAMES장만 고르게 뽑는다
        fps = MAX_FRAMES / duration
    sampled = read_video_frames(path, fps=fps, trim_sec=0.3, short_side=FRAME_SHORT_SIDE)
    if not sampled:
        raise ValueError("영상에서 프레임을 읽지 못했어요. 파일 형식을 확인해 주세요.")
    images = [img for _, img in sampled]
    keep, _ = filter_blurry(images, BLUR_RATIO)
    return [sampled[i][0] for i in keep], [images[i] for i in keep], len(images) - len(keep)


def analyze_stream(path: Path, kind: str, ckpt: str):
    """판정 과정을 단계별 JSON 한 줄씩 만들어 낸다."""
    try:
        with _lock:
            predictor = get_predictor(ckpt)
            yield line({"type": "status", "text": "프레임을 읽고 있어요"})
            times, frames, dropped = load_frames(path, kind)
            yield line({"type": "start", "kind": kind, "n": len(frames), "dropped": dropped})

            probs = []
            for s in range(0, len(frames), CHUNK):
                p = predictor.predict_arrays(frames[s:s + CHUNK])
                for k, pr in enumerate(p):
                    i = s + k
                    probs.append(pr)
                    yield line({"type": "frame", "i": i, "t": round(float(times[i]), 2),
                                "sugar": round(float(pr[predictor.classes.index("sugar")]), 4),
                                "thumb": to_data_url(frames[i], 240)})

            probs = np.array(probs)
            mean = probs.mean(axis=0)  # 학습 때 세션 평가와 같은 방식: 프레임 확률의 평균
            idx = int(mean.argmax())
            label = predictor.classes[idx]

            # 판단 근거: 최종 판정 클래스를 기준으로 고르게 고른 프레임의 Grad-CAM
            yield line({"type": "status", "text": "판단 근거를 그리고 있어요"})
            picks = list(dict.fromkeys(np.linspace(0, len(frames) - 1, min(len(frames), CAM_FRAMES))
                                       .round().astype(int).tolist()))
            explained = get_cam(ckpt).explain([frames[i] for i in picks], target=idx)
            yield line({"type": "cam", "items": [
                {"i": i, "t": round(float(times[i]), 2), "view": to_data_url(r["view"], 320),
                 "overlay": to_data_url(r["overlay"], 320)} for i, r in zip(picks, explained)]})

            sugar = float(mean[predictor.classes.index("sugar")])
            yield line({"type": "done", "label": label, "label_ko": CLASS_KO[label],
                        "sugar": round(sugar, 4), "conf": round(float(mean[idx]), 4),
                        "unsure": bool(mean[idx] < UNSURE_THRESHOLD), "n": len(frames),
                        "dropped": dropped})
    except Exception as e:  # 화면에 이유를 보여주고 끝낸다
        yield line({"type": "error", "text": str(e) or e.__class__.__name__})
    finally:
        path.unlink(missing_ok=True)


def create_app(runs_dir: Path) -> FastAPI:
    app = FastAPI(title="맛보지 않고 구별하는 AI")

    def model_list() -> list[dict]:
        return [{"id": str(p), "label": pretty_label(label)} for label, p in list_checkpoints(runs_dir)]

    # 화면 파일을 고친 뒤 브라우저가 예전 CSS·JS를 캐시에서 꺼내 쓰면 새 HTML과 섞여 화면이 깨진다.
    # 그래서 화면 파일은 매번 최신인지 확인하게 하고, CSS·JS 주소에 수정 시각을 붙인다.
    @app.middleware("http")
    async def no_stale_assets(request, call_next):
        response = await call_next(request)
        if not request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-cache"
        return response

    @app.get("/", response_class=HTMLResponse)
    def index():
        html = (WEB_DIR / "index.html").read_text(encoding="utf-8")
        for name in ("app.css", "app.js"):
            version = int((WEB_DIR / name).stat().st_mtime)
            html = html.replace(f"/static/{name}\"", f"/static/{name}?v={version}\"")
        return html

    @app.get("/api/models")
    def models():
        return model_list()

    @app.post("/api/analyze")
    async def analyze(file: UploadFile = File(...), model: str = Form("")):
        ids = {m["id"] for m in model_list()}
        if not ids:
            raise HTTPException(400, "학습된 모델이 없어요. train.py로 먼저 학습해 주세요.")
        ckpt = model if model in ids else next(iter(m["id"] for m in model_list()))
        ext = Path(file.filename or "").suffix.lower()
        if ext in VIDEO_EXT:
            kind = "video"
        elif ext in IMAGE_EXT:
            kind = "image"
        else:
            raise HTTPException(400, "영상(MOV, MP4)이나 사진(JPG, PNG, HEIC) 파일을 올려 주세요.")
        # OpenCV는 파일 경로로만 영상을 읽을 수 있어서 임시 파일로 저장한다
        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
            while chunk := await file.read(1 << 20):
                tmp.write(chunk)
        return StreamingResponse(analyze_stream(Path(tmp.name), kind, ckpt),
                                 media_type="application/x-ndjson")

    app.mount("/icons", StaticFiles(directory=ICON_DIR), name="icons")
    app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")
    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="설탕/소금 판별 웹앱")
    parser.add_argument("--runs", type=Path, default=RUNS_DIR, help="학습 결과 폴더")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--no-browser", action="store_true", help="브라우저를 자동으로 열지 않음")
    args = parser.parse_args()

    url = f"http://127.0.0.1:{args.port}"
    if not args.no_browser:
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    print(f"웹앱 주소: {url}")
    uvicorn.run(create_app(args.runs), host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
