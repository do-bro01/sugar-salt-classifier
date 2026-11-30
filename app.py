"""맛보지 않고 구별하는 AI - 로컬 웹앱 (Gradio).

실행:
    python app.py
브라우저가 자동으로 열린다 (기본 주소 http://127.0.0.1:7860).

화면 구성:
    왼쪽  : 접사 영상 또는 사진 입력, 모델 선택
    오른쪽: 최종 판정, 클래스별 확률, 시간에 따른 설탕 확률 그래프
    아래  : 실제로 분석한 프레임과 프레임별 판정
"""
import argparse
from pathlib import Path

import gradio as gr
import numpy as np
import pandas as pd

from config import CLASS_KO, RUNS_DIR
from predict import Predictor, analyze_image, analyze_video, list_checkpoints

# 확신도가 이 값보다 낮으면 "판단이 어렵다"고 솔직하게 표시한다
UNSURE_THRESHOLD = 0.65

_predictors: dict[str, Predictor] = {}  # 같은 모델을 매번 다시 읽지 않도록 저장해 둔다


def get_predictor(ckpt_path: str) -> Predictor:
    if ckpt_path not in _predictors:
        _predictors[ckpt_path] = Predictor(ckpt_path)
    return _predictors[ckpt_path]


# ---------------------------------------------------------------------------
# 결과 화면 만들기
# ---------------------------------------------------------------------------
def verdict_html(result: dict, source: str) -> str:
    """최종 판정 카드 (HTML)."""
    idx = int(result["mean_prob"].argmax())
    conf = float(result["mean_prob"][idx])
    label = result["label"]
    n = len(result["frames"])
    detail = f"프레임 {n}장 분석" if source == "video" else "사진 1장 분석"
    if result["dropped"]:
        detail += f" · 흐린 프레임 {result['dropped']}장 제외"

    if conf < UNSURE_THRESHOLD:
        return (f'<div class="verdict unsure"><div class="v-eyebrow">판정 결과</div>'
                f'<div class="v-main">판단이 어려워요</div>'
                f'<div class="v-sub">{CLASS_KO[label]} 쪽으로 조금 기울었어요 ({conf:.0%}) · {detail}</div>'
                f'<div class="v-tip">초점이 맞도록 더 가까이, 천천히 다시 찍어 보세요</div></div>')
    return (f'<div class="verdict {label}"><div class="v-eyebrow">판정 결과</div>'
            f'<div class="v-main">{CLASS_KO[label]}입니다</div>'
            f'<div class="v-sub">확신도 {conf:.0%} · {detail}</div></div>')


def prob_table(result: dict) -> pd.DataFrame | None:
    """시간에 따른 설탕 확률 (영상일 때만 그래프로 보여준다)."""
    if len(result["frames"]) < 2:
        return None
    sugar_idx = 1  # config.CLASSES 순서: salt=0, sugar=1
    return pd.DataFrame({
        "시간(초)": np.round(result["times"], 2),
        "설탕 확률": np.round(result["probs"][:, sugar_idx], 3),
    })


def gallery_items(result: dict, limit: int = 12) -> list[tuple[np.ndarray, str]]:
    """분석한 프레임 중 최대 limit장을 고르게 골라 프레임별 판정과 함께 보여준다."""
    n = len(result["frames"])
    picks = np.linspace(0, n - 1, min(n, limit)).round().astype(int)
    items = []
    for i in dict.fromkeys(picks):  # 중복 제거 (순서 유지)
        p = result["probs"][i]
        cls = "sugar" if p[1] >= p[0] else "salt"
        caption = f"{result['times'][i]:.1f}초 · {CLASS_KO[cls]} {p.max():.0%}"
        items.append((result["frames"][i], caption))
    return items


def to_outputs(result: dict, source: str):
    """판정 결과를 화면 컴포넌트 순서에 맞춰 반환한다."""
    label_probs = {CLASS_KO["sugar"]: float(result["mean_prob"][1]),
                   CLASS_KO["salt"]: float(result["mean_prob"][0])}
    table = prob_table(result)
    # 결과가 나오기 전에는 숨겨 두었던 칸들을 보이게 바꾼다
    return (verdict_html(result, source),
            gr.update(value=label_probs, visible=True),
            gr.update(value=table, visible=table is not None),
            gr.update(value=gallery_items(result), visible=True))


# ---------------------------------------------------------------------------
# 버튼 동작
# ---------------------------------------------------------------------------
def run_video(video_path: str | None, ckpt_label: str, choices: dict):
    if not video_path:
        raise gr.Error("영상을 먼저 올려 주세요.")
    if not ckpt_label:
        raise gr.Error("학습된 모델이 없습니다. train.py로 먼저 학습해 주세요.")
    result = analyze_video(get_predictor(choices[ckpt_label]), video_path)
    return to_outputs(result, "video")


def run_image(image: np.ndarray | None, ckpt_label: str, choices: dict):
    if image is None:
        raise gr.Error("사진을 먼저 올려 주세요.")
    if not ckpt_label:
        raise gr.Error("학습된 모델이 없습니다. train.py로 먼저 학습해 주세요.")
    result = analyze_image(get_predictor(choices[ckpt_label]), image)
    return to_outputs(result, "image")


# ---------------------------------------------------------------------------
# 화면 구성
# ---------------------------------------------------------------------------
CSS = """
.app-header h1 { font-size: 2.2rem; font-weight: 800; margin: 0; }
.app-header p  { color: var(--body-text-color-subdued); margin: 4px 0 0 0; }
.verdict { border-radius: 16px; padding: 24px 28px; border: 2px solid transparent; }
.verdict .v-eyebrow { font-size: 0.85rem; font-weight: 700; letter-spacing: 0.08em; opacity: 0.8; }
.verdict .v-main { font-size: 2.6rem; font-weight: 800; line-height: 1.2; margin-top: 4px; }
.verdict .v-sub  { font-size: 1rem; margin-top: 6px; }
.verdict .v-tip  { font-size: 0.95rem; margin-top: 10px; }
.verdict.sugar  { background: #FBF1E3; border-color: #E9A94F; color: #6B3D06; }
.verdict.salt   { background: #E6EEF8; border-color: #8DB4EA; color: #173A66; }
.verdict.unsure { background: #F1F1EF; border-color: #C9C9C4; color: #333333; }
.verdict.empty  { background: transparent; border: 2px dashed #C9C9C4; color: #4A5568; }
.guide { display: flex; flex-direction: column; gap: 14px; margin-top: 16px; }
.guide .g-step { display: flex; align-items: flex-start; gap: 14px; }
.guide .g-num { flex: none; width: 30px; height: 30px; border-radius: 50%; background: #16202E; color: #F6F5F1;
                font-weight: 700; display: flex; align-items: center; justify-content: center; }
.guide .g-title { font-weight: 700; color: #16202E; }
.guide .g-desc  { font-size: 0.92rem; color: #5F6B7C; margin-top: 2px; }
"""

# 결과가 나오기 전 오른쪽에 보여줄 사용 방법 안내
EMPTY_VERDICT = """
<div class="verdict empty">
  <div class="v-eyebrow">사용 방법</div>
  <div class="guide">
    <div class="g-step"><div class="g-num">1</div><div>
      <div class="g-title">가루를 검은 종이나 흰 종이에 얇게 펴기</div>
      <div class="g-desc">화면이 결정으로 가득 차도록 넓게 펴 주세요</div></div></div>
    <div class="g-step"><div class="g-num">2</div><div>
      <div class="g-title">가까이에서 10초 정도 천천히 촬영</div>
      <div class="g-desc">화면을 길게 눌러 초점을 고정하면 더 정확해요</div></div></div>
    <div class="g-step"><div class="g-num">3</div><div>
      <div class="g-title">영상을 올리고 판별하기</div>
      <div class="g-desc">프레임마다 판정한 뒤 평균을 내서 최종 결과를 보여줘요</div></div></div>
  </div>
</div>
"""

TIPS_MD = """
- **초점**: 결정 하나하나의 모서리가 보일 만큼 가까이, 화면을 길게 눌러 초점 고정
- **움직임**: 아주 천천히. 흐린 프레임은 자동으로 빠지지만 많으면 판정에 쓰는 장수가 줄어요
- **화면 구성**: 포장지, 숟가락이 같이 찍히지 않게 결정만 가득 차게
- **HDR 끄기**: 폰의 HDR 동영상 설정을 끄면 색이 바래지 않아요
"""


def build_app(runs_dir: Path) -> gr.Blocks:
    checkpoints = list_checkpoints(runs_dir)
    choices = {label: str(path) for label, path in checkpoints}

    with gr.Blocks(title="맛보지 않고 구별하는 AI") as demo:
        choices_state = gr.State(choices)
        gr.HTML('<div class="app-header"><h1>🧂 맛보지 않고 구별하는 AI</h1>'
                '<p>접사로 찍은 하얀 결정이 설탕인지 소금인지 판정합니다</p></div>')

        with gr.Row(equal_height=False):
            # ---- 입력 ----
            with gr.Column(scale=5):
                with gr.Tabs():
                    with gr.Tab("🎥 영상"):
                        video_in = gr.Video(label="접사 영상", sources=["upload", "webcam"], height=360)
                        video_btn = gr.Button("판별하기", variant="primary", size="lg")
                    with gr.Tab("📷 사진"):
                        image_in = gr.Image(label="접사 사진", type="numpy",
                                            sources=["upload", "webcam", "clipboard"], height=360)
                        image_btn = gr.Button("판별하기", variant="primary", size="lg")
                with gr.Accordion("📸 촬영 팁", open=False):
                    gr.Markdown(TIPS_MD)
                model_dd = gr.Dropdown(
                    choices=list(choices), value=next(iter(choices), None), label="사용할 모델",
                    info="성능이 좋은 순서로 정렬되어 있어요" if choices else "학습된 모델이 없습니다")

            # ---- 결과 (처음에는 사용 방법만 보이고, 판별 후 나머지가 나타남) ----
            with gr.Column(scale=6):
                verdict_out = gr.HTML(EMPTY_VERDICT)
                label_out = gr.Label(label="클래스별 확률", num_top_classes=2, show_heading=False,
                                     visible=False)
                plot_out = gr.LinePlot(x="시간(초)", y="설탕 확률", y_lim=[0, 1],
                                       tooltip=["시간(초)", "설탕 확률"], height=280,
                                       label="시간에 따른 설탕 확률",
                                       caption="0.5보다 높으면 설탕, 낮으면 소금 쪽입니다",
                                       visible=False)

        gallery_out = gr.Gallery(label="분석한 프레임 (프레임별 판정)", columns=6, rows=1, height=260,
                                 object_fit="cover", visible=False)

        outputs = [verdict_out, label_out, plot_out, gallery_out]
        video_btn.click(run_video, [video_in, model_dd, choices_state], outputs)
        image_btn.click(run_image, [image_in, model_dd, choices_state], outputs)
    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="설탕/소금 판별 웹앱")
    parser.add_argument("--runs", type=Path, default=RUNS_DIR, help="학습 결과 폴더")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()

    demo = build_app(args.runs)
    demo.launch(server_port=args.port, inbrowser=True, footer_links=[],
                theme=gr.themes.Soft(primary_hue="blue"), css=CSS)


if __name__ == "__main__":
    main()
