"""맛보지 않고 구별하는 AI - 로컬 웹앱 (Gradio).

실행:
    python app.py
브라우저가 자동으로 열린다 (기본 주소 http://127.0.0.1:7860).

화면 구성:
    왼쪽  : 접사 영상 또는 사진 입력, 촬영 팁, 모델 선택
    오른쪽: 최종 판정, 클래스별 확률, 시간에 따른 설탕 확률 그래프
    아래  : 분석한 프레임과 프레임별 판정, Grad-CAM 판단 근거

아이콘은 모두 assets/icons/ 의 직접 그린 SVG를 쓴다.
"""
import argparse
from pathlib import Path

import gradio as gr
import numpy as np
import pandas as pd

from config import CLASS_KO, ROOT, RUNS_DIR
from gradcam import GradCAM
from predict import Predictor, analyze_image, analyze_video, list_checkpoints

# 확신도가 이 값보다 낮으면 "판단이 어렵다"고 솔직하게 표시한다
UNSURE_THRESHOLD = 0.65
# 판단 근거(Grad-CAM)를 보여줄 최대 프레임 수
CAM_FRAMES = 6

ICON_DIR = ROOT / "assets" / "icons"
ICONS = {p.stem: p.read_text(encoding="utf-8") for p in ICON_DIR.glob("*.svg")}

_predictors: dict[str, Predictor] = {}  # 같은 모델을 매번 다시 읽지 않도록 저장해 둔다
_cams: dict[str, GradCAM] = {}


def get_predictor(ckpt_path: str) -> Predictor:
    if ckpt_path not in _predictors:
        _predictors[ckpt_path] = Predictor(ckpt_path)
    return _predictors[ckpt_path]


def get_cam(ckpt_path: str) -> GradCAM:
    if ckpt_path not in _cams:
        _cams[ckpt_path] = GradCAM(get_predictor(ckpt_path))
    return _cams[ckpt_path]


def icon(name: str, cls: str = "ic") -> str:
    """직접 만든 SVG 아이콘을 HTML 안에 넣는다."""
    return f'<span class="{cls}">{ICONS.get(name, "")}</span>'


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
        body = (f'<div class="v-eyebrow">판정 결과</div>'
                f'<div class="v-main">판단이 어려워요</div>'
                f'<div class="v-sub">{CLASS_KO[label]} 쪽으로 조금 기울었어요 ({conf:.0%}) · {detail}</div>'
                f'<div class="v-tip">초점이 맞도록 더 가까이, 천천히 다시 찍어 보세요</div>')
        return f'<div class="verdict unsure">{icon("unsure", "v-icon")}<div>{body}</div></div>'
    body = (f'<div class="v-eyebrow">판정 결과</div>'
            f'<div class="v-main">{CLASS_KO[label]}입니다</div>'
            f'<div class="v-sub">확신도 {conf:.0%} · {detail}</div>')
    return f'<div class="verdict {label}">{icon(label, "v-icon")}<div>{body}</div></div>'


def prob_table(result: dict) -> pd.DataFrame | None:
    """시간에 따른 설탕 확률 (영상일 때만 그래프로 보여준다)."""
    if len(result["frames"]) < 2:
        return None
    sugar_idx = 1  # config.CLASSES 순서: salt=0, sugar=1
    return pd.DataFrame({
        "시간(초)": np.round(result["times"], 2),
        "설탕 확률": np.round(result["probs"][:, sugar_idx], 3),
    })


def even_picks(n: int, limit: int) -> list[int]:
    """0 ~ n-1 에서 최대 limit개를 고르게 고른다 (중복 없이, 순서 유지)."""
    return list(dict.fromkeys(np.linspace(0, n - 1, min(n, limit)).round().astype(int).tolist()))


def gallery_items(result: dict, limit: int = 12) -> list[tuple[np.ndarray, str]]:
    """분석한 프레임 중 최대 limit장을 고르게 골라 프레임별 판정과 함께 보여준다."""
    items = []
    for i in even_picks(len(result["frames"]), limit):
        p = result["probs"][i]
        cls = "sugar" if p[1] >= p[0] else "salt"
        caption = f"{result['times'][i]:.1f}초 · {CLASS_KO[cls]} {p.max():.0%}"
        items.append((result["frames"][i], caption))
    return items


def cam_items(result: dict, cam: GradCAM) -> list[tuple[np.ndarray, str]]:
    """최종 판정(예: 설탕)의 근거를 프레임별 Grad-CAM으로 보여준다."""
    picks = even_picks(len(result["frames"]), CAM_FRAMES)
    target = cam.p.classes.index(result["label"])
    explained = cam.explain([result["frames"][i] for i in picks], target=target)
    items = []
    for i, r in zip(picks, explained):
        # 히트맵이 반투명하게 겹쳐 있어 결정 모양도 함께 보인다
        items.append((r["overlay"], f"{result['times'][i]:.1f}초 · 판단 근거"))
    return items


def cam_header(label: str) -> str:
    """Grad-CAM 구역 제목, 설명, 색상 범례."""
    return (f'<div class="sec">{icon("heat", "sec-ic")}<div class="sec-txt">'
            f'<div class="sec-t">판단 근거 (Grad-CAM)</div>'
            f'<div class="sec-d">모델이 <b>{CLASS_KO[label]}</b>(이)라고 판단할 때 크게 영향을 준 위치예요. '
            f'결정 위가 밝으면 결정 모양을 보고 판단한 것이고, 배경이나 종이 가장자리가 밝으면 '
            f'엉뚱한 단서를 본 거예요.</div></div>'
            f'<div class="cbar"><span>영향 낮음</span><div class="cbar-g"></div><span>영향 높음</span></div></div>')


def to_outputs(result: dict, source: str, cam: GradCAM):
    """판정 결과를 화면 컴포넌트 순서에 맞춰 반환한다.

    결과가 나오기 전에는 숨겨 두었던 칸들을 보이게 바꾼다.
    """
    label_probs = {CLASS_KO["sugar"]: float(result["mean_prob"][1]),
                   CLASS_KO["salt"]: float(result["mean_prob"][0])}
    table = prob_table(result)
    return (
        verdict_html(result, source),
        gr.update(value=label_probs, visible=True),
        gr.update(value=table, visible=table is not None),
        gr.update(visible=True),
        gr.update(value=gallery_items(result), visible=True),
        gr.update(value=cam_header(result["label"]), visible=True),
        gr.update(value=cam_items(result, cam), visible=True),
    )


# ---------------------------------------------------------------------------
# 버튼 동작
# ---------------------------------------------------------------------------
def run_video(video_path: str | None, ckpt_label: str, choices: dict):
    if not video_path:
        raise gr.Error("영상을 먼저 올려 주세요.")
    if not ckpt_label:
        raise gr.Error("학습된 모델이 없습니다. train.py로 먼저 학습해 주세요.")
    path = choices[ckpt_label]
    result = analyze_video(get_predictor(path), video_path)
    return to_outputs(result, "video", get_cam(path))


def run_image(image: np.ndarray | None, ckpt_label: str, choices: dict):
    if image is None:
        raise gr.Error("사진을 먼저 올려 주세요.")
    if not ckpt_label:
        raise gr.Error("학습된 모델이 없습니다. train.py로 먼저 학습해 주세요.")
    path = choices[ckpt_label]
    result = analyze_image(get_predictor(path), image)
    return to_outputs(result, "image", get_cam(path))


# ---------------------------------------------------------------------------
# 화면 구성
# ---------------------------------------------------------------------------
CSS = """
.app-header { display: flex; align-items: center; gap: 16px; }
.app-header .logo svg { width: 64px; height: 56px; display: block; }
.app-header h1 { font-size: 2.2rem; font-weight: 800; margin: 0; color: #16202E; }
.app-header p  { color: #5F6B7C; margin: 4px 0 0 0; }

.in-h, .sec { display: flex; align-items: center; gap: 10px; font-weight: 700; color: #16202E; }
.in-h .ic svg, .sec-ic svg { width: 24px; height: 24px; display: block; }
.sec { align-items: flex-start; gap: 12px; padding: 4px 2px; }
.sec .sec-txt { flex: 1; }
.sec .sec-t { font-size: 1.05rem; }
.sec .sec-d { font-weight: 400; font-size: 0.92rem; color: #4A5568; margin-top: 2px; }

.cbar { display: flex; align-items: center; gap: 8px; font-size: 0.82rem; font-weight: 400;
        color: #4A5568; white-space: nowrap; margin-top: 4px; }
.cbar-g { width: 140px; height: 12px; border-radius: 6px; border: 1px solid #C9C9C4;
          background: linear-gradient(90deg, #F6F5F1 0%, #932667 35%, #DD513A 60%, #FCA50A 80%, #FCFFA4 100%); }

.verdict { display: flex; align-items: center; gap: 20px; border-radius: 16px; padding: 24px 28px;
           border: 2px solid transparent; }
.verdict .v-icon svg { width: 64px; height: 64px; display: block; }
.verdict .v-eyebrow { font-size: 0.85rem; font-weight: 700; letter-spacing: 0.08em; opacity: 0.8; }
.verdict .v-main { font-size: 2.6rem; font-weight: 800; line-height: 1.2; margin-top: 4px; }
.verdict .v-sub  { font-size: 1rem; margin-top: 6px; }
.verdict .v-tip  { font-size: 0.95rem; margin-top: 10px; }
.verdict.sugar  { background: #FBF1E3; border-color: #E9A94F; color: #6B3D06; }
.verdict.salt   { background: #E6EEF8; border-color: #8DB4EA; color: #173A66; }
.verdict.unsure { background: #F1F1EF; border-color: #C9C9C4; color: #333333; }
.verdict.empty  { display: block; background: transparent; border: 2px dashed #C9C9C4; color: #4A5568; }

.guide { display: flex; flex-direction: column; gap: 14px; margin-top: 16px; }
.guide .g-step { display: flex; align-items: flex-start; gap: 14px; }
.guide .g-num { flex: none; width: 30px; height: 30px; border-radius: 50%; background: #16202E; color: #F6F5F1;
                font-weight: 700; display: flex; align-items: center; justify-content: center; }
.guide .g-title { font-weight: 700; color: #16202E; }
.guide .g-desc  { font-size: 0.92rem; color: #5F6B7C; margin-top: 2px; }

.tips { display: flex; flex-direction: column; gap: 12px; }
.tips .tip { display: flex; align-items: flex-start; gap: 12px; }
.tips .ic svg { width: 26px; height: 26px; display: block; flex: none; }
.tips .t-title { font-weight: 700; color: #16202E; }
.tips .t-desc  { font-size: 0.9rem; color: #5F6B7C; }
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
      <div class="g-desc">프레임마다 판정한 뒤 평균을 내서 최종 결과와 판단 근거를 보여줘요</div></div></div>
  </div>
</div>
"""

TIPS = [
    ("focus", "초점 고정", "결정 하나하나의 모서리가 보일 만큼 가까이, 화면을 길게 눌러 초점을 고정해요"),
    ("move", "천천히 움직이기", "흐린 프레임은 자동으로 빠지지만, 많으면 판정에 쓰는 장수가 줄어요"),
    ("frame", "결정만 가득 차게", "포장지나 숟가락이 같이 찍히지 않게 화면을 결정으로 채워요"),
    ("hdr", "HDR 동영상 끄기", "폰의 HDR 동영상 설정을 끄면 색이 바래지 않아요"),
]
TIPS_HTML = '<div class="tips">' + "".join(
    f'<div class="tip">{icon(name)}<div><div class="t-title">{title}</div>'
    f'<div class="t-desc">{desc}</div></div></div>' for name, title, desc in TIPS) + "</div>"

FRAMES_HEADER = (f'<div class="sec">{icon("frames", "sec-ic")}<div class="sec-txt">'
                 f'<div class="sec-t">분석한 프레임</div>'
                 f'<div class="sec-d">영상에서 뽑은 프레임과 프레임별 판정이에요</div></div></div>')

# 직접 그린 아이콘이 어두운 배경에서 안 보이지 않도록 밝은 테마로 고정한다
FORCE_LIGHT_JS = """
() => {
  const url = new URL(window.location);
  if (url.searchParams.get('__theme') !== 'light') {
    url.searchParams.set('__theme', 'light');
    window.location.href = url.href;
  }
}
"""


def build_app(runs_dir: Path) -> gr.Blocks:
    checkpoints = list_checkpoints(runs_dir)
    choices = {label: str(path) for label, path in checkpoints}

    with gr.Blocks(title="맛보지 않고 구별하는 AI") as demo:
        choices_state = gr.State(choices)
        gr.HTML(f'<div class="app-header">{icon("logo", "logo")}<div>'
                f'<h1>맛보지 않고 구별하는 AI</h1>'
                f'<p>접사로 찍은 하얀 결정이 설탕인지 소금인지 판정합니다</p></div></div>')

        with gr.Row(equal_height=False):
            # ---- 입력 ----
            with gr.Column(scale=5):
                with gr.Tabs():
                    with gr.Tab("영상"):
                        gr.HTML(f'<div class="in-h">{icon("video")}접사 영상</div>')
                        video_in = gr.Video(show_label=False, sources=["upload", "webcam"], height=340)
                        video_btn = gr.Button("판별하기", variant="primary", size="lg",
                                              icon=str(ICON_DIR / "scan.svg"))
                    with gr.Tab("사진"):
                        gr.HTML(f'<div class="in-h">{icon("photo")}접사 사진</div>')
                        image_in = gr.Image(show_label=False, type="numpy",
                                            sources=["upload", "webcam", "clipboard"], height=340)
                        image_btn = gr.Button("판별하기", variant="primary", size="lg",
                                              icon=str(ICON_DIR / "scan.svg"))
                with gr.Accordion("촬영 팁", open=False):
                    gr.HTML(TIPS_HTML)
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

        frames_head = gr.HTML(FRAMES_HEADER, visible=False)
        gallery_out = gr.Gallery(show_label=False, columns=6, rows=1, height=240,
                                 object_fit="cover", visible=False)
        cam_head = gr.HTML(visible=False)
        cam_out = gr.Gallery(show_label=False, columns=6, rows=1, height=240, object_fit="cover",
                             visible=False)

        outputs = [verdict_out, label_out, plot_out, frames_head, gallery_out, cam_head, cam_out]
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
                theme=gr.themes.Soft(primary_hue="blue"), css=CSS, js=FORCE_LIGHT_JS)


if __name__ == "__main__":
    main()
