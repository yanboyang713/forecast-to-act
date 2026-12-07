#!/usr/bin/env python3
"""Create a timed 7-minute presentation and embed the measured MP4 demo."""
import json
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "deliverables" / "Forecast_to_Act_Presentation.pptx"
VIDEO = ROOT / "deliverables" / "Forecast_to_Act_Demo.mp4"
RESULTS = json.loads((ROOT / "results/temporal_trial_new/prediction_metrics.json").read_text())
PHYSICS = json.loads((ROOT / "results/temporal_trial_new/physics_summary.json").read_text())

NAVY = RGBColor(13, 20, 32)
PANEL = RGBColor(22, 34, 51)
WHITE = RGBColor(242, 246, 251)
MUTED = RGBColor(172, 187, 204)
CYAN = RGBColor(48, 201, 215)
GOLD = RGBColor(255, 194, 77)
GREEN = RGBColor(105, 212, 163)
GRAY = RGBColor(94, 111, 128)
BLUE = RGBColor(69, 137, 210)
ORANGE = RGBColor(220, 137, 47)


def rgb(hex_value):
    hex_value = hex_value.lstrip("#")
    return RGBColor(*(int(hex_value[i:i+2], 16) for i in (0, 2, 4)))


def add_text(slide, x, y, w, h, text, size=18, color=WHITE, bold=False,
             align=PP_ALIGN.LEFT, font="Aptos", margin=0.05):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.clear()
    tf.word_wrap = True
    tf.margin_left = Inches(margin)
    tf.margin_right = Inches(margin)
    tf.margin_top = Inches(margin)
    tf.margin_bottom = Inches(margin)
    for i, line in enumerate(text.split("\n")):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = line
        p.alignment = align
        p.font.name = font
        p.font.size = Pt(size)
        p.font.bold = bold
        p.font.color.rgb = color
        p.space_after = Pt(7)
    return box


def add_rect(slide, x, y, w, h, color=PANEL, line=None, radius=True):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE
    shape = slide.shapes.add_shape(shape_type, Inches(x), Inches(y), Inches(w), Inches(h))
    shape.fill.solid()
    shape.fill.fore_color.rgb = color
    shape.line.color.rgb = line or color
    return shape


def add_notes(slide, text):
    try:
        slide.notes_slide.notes_text_frame.text = text
    except Exception:
        pass


def base_slide(prs, title, section, timing, n):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    bg = slide.background.fill
    bg.solid()
    bg.fore_color.rgb = NAVY
    add_text(slide, .55, .28, 10.5, .34, section.upper(), 10, CYAN, True)
    add_text(slide, .55, .65, 12.1, .62, title, 27, WHITE, True)
    add_rect(slide, .55, 1.34, 12.2, .025, CYAN, radius=False)
    add_text(slide, .55, 7.1, 10.8, .2, f"Forecast-to-Act  •  {timing}", 9, MUTED)
    add_text(slide, 12.0, 7.08, .55, .22, str(n), 9, MUTED, align=PP_ALIGN.RIGHT)
    return slide


def bullet_list(slide, x, y, w, items, size=19, spacing=.6, color=WHITE):
    for i, item in enumerate(items):
        yy = y + i * spacing
        add_text(slide, x, yy, .28, .38, "•", size + 2, CYAN, True)
        add_text(slide, x + .32, yy, w - .32, .48, item, size, color)


def metric_card(slide, x, y, w, heading, value, caption, accent=CYAN):
    add_rect(slide, x, y, w, 1.28)
    add_text(slide, x + .16, y + .13, w - .32, .25, heading.upper(), 10, accent, True)
    add_text(slide, x + .16, y + .42, w - .32, .42, value, 25, WHITE, True)
    add_text(slide, x + .16, y + .91, w - .32, .25, caption, 10, MUTED)


def main():
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    prs.core_properties.title = "Forecast-to-Act: temporal risk prediction for robot tasks"
    prs.core_properties.author = "Boyang Yan; Austin Song"
    prs.core_properties.subject = "Seven-minute project presentation with embedded ManiSkill demo"

    # 1. Title (0:20)
    s = prs.slides.add_slide(prs.slide_layouts[6])
    s.background.fill.solid(); s.background.fill.fore_color.rgb = NAVY
    add_text(s, .9, 1.25, 11.4, .8, "Forecast-to-Act", 39, WHITE, True)
    add_text(s, .95, 2.12, 11.2, .55, "Can execution history improve robot failure prediction?", 23, CYAN)
    add_text(s, .95, 3.15, 10.5, .45, "Boyang Yan  •  Austin Song", 20, WHITE, True)
    add_text(s, .95, 3.7, 10.5, .35, "University of Virginia  |  ManiSkill PushCube-v1", 15, MUTED)
    add_text(s, .95, 6.98, 10.8, .22, "7-minute presentation • demo video embedded on slide 6", 10, MUTED)
    add_notes(s, "0:20. Introduce the project and the two research questions. State clearly that this is simulated robot physics, not hardware.")

    # 2. Motivation (0:40)
    s = base_slide(prs, "A snapshot may miss a developing failure", "Motivation", "0:20–1:00 • 40 sec", 2)
    add_rect(s, .75, 1.72, 5.65, 3.95)
    add_text(s, 1.05, 2.0, 5.0, .42, "Current state", 21, GOLD, True)
    add_text(s, 1.05, 2.62, 4.95, 1.0, "Where is the cube and\nwhere is the robot now?", 24, WHITE, True)
    add_text(s, 1.05, 4.15, 4.9, .9, "Simple, fast baseline; may miss motion trends.", 16, MUTED)
    add_rect(s, 6.85, 1.72, 5.65, 3.95)
    add_text(s, 7.15, 2.0, 5.0, .42, "Temporal history", 21, CYAN, True)
    add_text(s, 7.15, 2.62, 4.95, 1.0, "Is progress improving,\nstalling, or becoming noisy?", 24, WHITE, True)
    add_text(s, 7.15, 4.15, 4.9, .9, "Potentially earlier warning; may also create false alarms.", 16, MUTED)
    add_text(s, .9, 6.1, 11.6, .5, "RQ1: Does history improve prediction?  |  RQ2: Do better predictions improve decisions?", 16, WHITE, True)
    add_notes(s, "0:40. Explain why history could help, and why prediction quality alone is not enough. Introduce RQ1 and RQ2.")

    # 3. Related work / positioning (0:40)
    s = base_slide(prs, "Prior work links risk forecasts to action", "Background", "1:00–1:40 • 40 sec", 3)
    bullet_list(s, .9, 1.75, 11.5, [
        "RAP and CVaR-MPC make predicted uncertainty or tail risk matter to planning.",
        "FIPER and distance-aware monitoring use temporal signals for runtime failure prediction.",
        "Proactive help-seeking work asks when a robot should request assistance.",
        "Our course study isolates state-only vs. engineered temporal features in PushCube.",
    ], 18, .78)
    add_rect(s, 1.0, 5.35, 11.1, .85, color=RGBColor(29, 47, 64))
    add_text(s, 1.25, 5.52, 10.6, .5, "Scope: one controller, one task, supervised episode-outcome labels, no validated recovery maneuver.", 15, GOLD, True)
    add_notes(s, "0:40. Name RAP as Risk-Aware Prediction for Robust Planning. Differentiate this project from FIPER: our comparison is a small supervised feature study, not a reproduction or a new runtime monitor.")

    # 4. Formulation + features (0:50)
    s = base_slide(prs, "Compare the present with six-step history", "Method", "1:40–2:30 • 50 sec", 4)
    add_text(s, .9, 1.62, 11.6, .45, "7 pose-derived features at each control step", 17, CYAN, True)
    add_text(s, 1.0, 2.13, 11.2, .74, "Cube-to-goal x/y  •  TCP-to-cube x/y/z  •  goal distance  •  TCP distance", 17, WHITE)
    add_rect(s, .95, 3.15, 5.3, 1.65)
    add_text(s, 1.2, 3.38, 4.8, .35, "Current-state MLP", 20, WHITE, True)
    add_text(s, 1.2, 3.93, 4.8, .48, "7 inputs  →  (32, 16)  →  risk", 16, MUTED)
    add_rect(s, 7.05, 3.15, 5.3, 1.65)
    add_text(s, 7.3, 3.38, 4.8, .35, "Temporal-feature MLP", 20, WHITE, True)
    add_text(s, 7.3, 3.93, 4.8, .62, "21 inputs: current + trend + variability\n35-feature rich and larger-network comparisons", 15, MUTED)
    add_text(s, 1.1, 5.35, 11.2, .63, "Label: eventual episode non-success by timeout/termination; not failure in a fixed future horizon H.", 17, GOLD, True)
    add_notes(s, "0:50. Walk through the state features and six-observation window. Explicitly distinguish eventual outcome from a fixed-horizon future event.")

    # 5. Experimental setup (0:40)
    s = base_slide(prs, "The new comparison uses disjoint physics episodes", "Experiment", "2:30–3:10 • 40 sec", 5)
    metric_card(s, .8, 1.8, 3.65, "Train", "400 episodes", "35 failures • seeds 500000–500399", CYAN)
    metric_card(s, 4.85, 1.8, 3.65, "Validation", "100 episodes", "9 failures • seeds 600000–600099", GOLD)
    metric_card(s, 8.9, 1.8, 3.65, "Test", "100 episodes", "9 failures • seeds 700000–700099", GREEN)
    bullet_list(s, 1.0, 3.55, 11.4, [
        "ManiSkill 3.0.1 PushCube-v1 • SAPIEN 3.0.3 CPU PhysX • Panda",
        "Geometric approach-and-push • 20 Hz control • 100 Hz physics • 50-step timeout",
        "Per-episode Gaussian pose-estimate noise: 0, 5, 12, or 25 mm",
    ], 16, .68)
    add_notes(s, "0:40. Describe task, controller, noise, split and label. Point out that only nine of 100 test episodes failed.")

    # 6. Embedded demo (57.5s, part of the 7-minute talk)
    s = prs.slides.add_slide(prs.slide_layouts[6])
    s.background.fill.solid(); s.background.fill.fore_color.rgb = NAVY
    # Movie occupies the full 16:9 slide; MP4 is embedded in the PPTX package.
    s.shapes.add_movie(str(VIDEO), Inches(0), Inches(0), prs.slide_width, prs.slide_height,
                       poster_frame_image=str(ROOT / "results/temporal_trial_new/demo_poster.png"), mime_type="video/mp4")
    add_rect(s, .35, .25, 4.3, .42, color=NAVY)
    add_text(s, .5, .28, 4.0, .28, "DEMO VIDEO • CLICK TO PLAY • 57 SEC", 11, CYAN, True)
    add_notes(s, "3:10–4:08. Play the embedded demo in full (57.5 s). It shows actual ManiSkill CPU physics from held-out test seeds, slowed 10x for visibility. One episode succeeds; one times out. The predictor metrics shown later are computed separately; no recovery intervention is depicted.")

    # 7. Results (1:10)
    s = base_slide(prs, "Temporal models lead selected metrics, not all metrics", "Held-out Results", "4:08–5:18 • 70 sec", 7)
    s.shapes.add_picture(str(ROOT / "results/temporal_trial_new/model_comparison.png"), Inches(.65), Inches(1.55), width=Inches(8.1))
    add_rect(s, 9.0, 1.68, 3.45, 4.55)
    add_text(s, 9.25, 1.92, 2.95, .35, "Best observed scores", 17, CYAN, True)
    add_text(s, 9.25, 2.48, 2.95, 1.02, "AUROC / AUPRC\nTemporal-large\n0.858 / 0.815", 16, WHITE, True)
    add_text(s, 9.25, 3.78, 2.95, .82, "F1\nTemporal-rich\n0.683", 16, WHITE, True)
    add_text(s, 9.25, 4.92, 2.95, 1.02, "Best calibration\nCurrent-state\nBrier 0.153 • ECE 0.099", 14, GOLD, True)
    add_notes(s, "1:10. Summarize the four models. The larger temporal model has the best test AUROC and AUPRC; rich temporal has highest F1; current-state has better probability calibration. Emphasize overlapping episode-bootstrap AUROC intervals and just nine failed episodes.")

    # 8. Example traces (0:40)
    s = base_slide(prs, "The same temporal sensitivity can catch risk—or false alarm", "Qualitative Analysis", "5:18–5:58 • 40 sec", 8)
    s.shapes.add_picture(str(ROOT / "results/temporal_trial_new/risk_trace_examples.png"), Inches(.65), Inches(1.55), width=Inches(12.0))
    add_text(s, .95, 6.25, 11.4, .42, "Dashed thresholds were selected on validation windows; the right panel is a successful episode flagged by temporal risk.", 13, GOLD)
    add_notes(s, "0:40. The failed example is seed 700009; both models rise. The successful example is seed 700029: the temporal score crosses its low validation threshold, while current-state does not. This illustrates why episode-level false alerts matter.")

    # 9. Decision/limitations (0:45)
    s = base_slide(prs, "A good warning score is not yet a better policy", "Decision Implications", "5:58–6:43 • 45 sec", 9)
    bullet_list(s, .9, 1.7, 11.6, [
        "All models alerted on 9/9 failed test episodes, but 29–50/91 successful episodes also alerted.",
        "New predictor test episodes did not receive interventions; no closed-loop benefit is established.",
        "The earlier pilot used oracle state substitution and validation selected no intervention.",
        "Window-level F1 selected thresholds, while alerts and false alarms are counted per episode.",
    ], 17, .78)
    add_rect(s, 1.0, 5.4, 11.0, .78, color=RGBColor(29, 47, 64))
    add_text(s, 1.25, 5.55, 10.5, .45, "Next: episode-aware training and thresholds, more diverse failures, fresh test seeds, validated recovery.", 15, CYAN, True)
    add_notes(s, "0:45. Be direct about limitations. The new data compare predictions only. The earlier sensing intervention was privileged and not a recovery action. Do not imply temporal is definitively best.")

    # 10. Conclusion / future work (0:30)
    s = base_slide(prs, "History is promising; the advantage is not yet reliable", "Takeaway", "6:43–7:13 • 30 sec", 10)
    add_text(s, .95, 1.8, 11.3, .85, "Temporal features changed risk ranking and alert behavior, but gains depended on the metric and did not consistently generalize.", 23, WHITE, True)
    bullet_list(s, 1.05, 3.35, 11.3, [
        "Use more episode-diverse failure data and repeated model seeds.",
        "Tune episode-level operating points on validation only.",
        "Define a future-horizon event and test a real recovery behavior.",
    ], 17, .7)
    add_notes(s, "0:30. State the honest takeaway and the three next experiments. Invite questions.")

    # 11. Q&A (not included in seven-minute speaking time)
    s = base_slide(prs, "Questions?", "Q&A", "7:13 • Q&A", 11)
    bullet_list(s, 1.0, 1.8, 11.3, [
        "Why is the label eventual failure instead of a fixed future horizon?",
        "Why do temporal models have worse calibration and many false alerts?",
        "What experiment would establish that temporal information improves decisions?",
    ], 18, .9)
    add_notes(s, "Suggested Q&A: explain the environment's available success/timeout labels; describe the threshold and class-prevalence issue; propose episode-aware validation and a fresh closed-loop physics evaluation.")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    prs.save(OUT)
    print(f"Saved {OUT} ({len(prs.slides)} slides). Talk timing: about 7 min 13 sec including embedded demo.")


if __name__ == "__main__":
    main()
