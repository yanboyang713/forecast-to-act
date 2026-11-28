#!/usr/bin/env python3
"""Render a self-contained short demo from real saved PushCube test seeds."""
import json
import subprocess
import sys
from pathlib import Path

import gymnasium as gym
import mani_skill.envs  # noqa: F401
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiment import PushController, poses, sample_noise


OUT = ROOT / "deliverables" / "Forecast_to_Act_Demo.mp4"
WIDTH, HEIGHT, FPS = 1280, 720, 20
BG = (13, 20, 32)
WHITE = (239, 244, 250)
MUTED = (169, 185, 203)
CYAN = (74, 215, 230)
GOLD = (255, 195, 83)


def font(size, bold=False):
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/TTF/DejaVuSans.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


FONTS = {s: font(s, bold=s >= 30) for s in (20, 24, 28, 34, 44, 52)}


def card(title, lines, tag="FORECAST-TO-ACT"):
    im = Image.new("RGB", (WIDTH, HEIGHT), BG)
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((70, 68, 1210, 652), radius=30, fill=(22, 34, 51), outline=(46, 69, 91), width=2)
    d.text((112, 106), tag, fill=CYAN, font=FONTS[24])
    d.text((112, 178), title, fill=WHITE, font=FONTS[44])
    y = 274
    for line in lines:
        d.text((116, y), line, fill=MUTED if line.startswith("•") else WHITE, font=FONTS[28])
        y += 58
    return im


def title_card():
    im = Image.new("RGB", (WIDTH, HEIGHT), BG)
    d = ImageDraw.Draw(im)
    d.text((104, 182), "Forecast-to-Act", fill=WHITE, font=FONTS[52])
    d.text((108, 268), "Time-Series Risk-Aware Decisions for Robot Tasks", fill=CYAN, font=FONTS[28])
    d.text((108, 408), "Boyang Yan  •  Austin Song", fill=WHITE, font=FONTS[28])
    d.text((108, 470), "University of Virginia", fill=MUTED, font=FONTS[24])
    return im


def sim_frame(rgb, seed, noise, step, label, outcome=None):
    frame = Image.new("RGB", (WIDTH, HEIGHT), BG)
    d = ImageDraw.Draw(frame)
    scene = Image.fromarray(rgb).convert("RGB")
    scene.thumbnail((900, 630), Image.Resampling.LANCZOS)
    frame.paste(scene, (24 + (900 - scene.width) // 2, 70 + (620 - scene.height) // 2))
    d.rounded_rectangle((22, 18, 1258, 68), radius=12, fill=(22, 34, 51))
    d.text((44, 29), label, fill=CYAN, font=FONTS[24])
    d.rounded_rectangle((946, 88, 1256, 648), radius=20, fill=(22, 34, 51), outline=(46, 69, 91), width=2)
    d.text((974, 116), "PUSHCUBE-V1", fill=CYAN, font=FONTS[24])
    d.text((974, 176), f"Seed  {seed}", fill=WHITE, font=FONTS[24])
    d.text((974, 228), f"Pose noise  {noise * 1000:.0f} mm", fill=WHITE, font=FONTS[24])
    d.text((974, 280), f"Step  {step:02d} / 50", fill=WHITE, font=FONTS[24])
    d.line((974, 330, 1228, 330), fill=(64, 85, 108), width=2)
    d.text((974, 358), "Controller", fill=MUTED, font=FONTS[20])
    d.text((974, 390), "Geometric push", fill=WHITE, font=FONTS[24])
    d.text((974, 435), "Gripper closed", fill=WHITE, font=FONTS[24])
    if outcome:
        d.rounded_rectangle((970, 510, 1230, 568), radius=12, fill=(29, 70, 76) if outcome == "SUCCESS" else (82, 54, 42))
        d.text((992, 526), outcome, fill=CYAN if outcome == "SUCCESS" else GOLD, font=FONTS[24])
    d.text((974, 600), "Playback slowed 10×", fill=MUTED, font=FONTS[20])
    return frame


def capture_episode(env, seed, expected_success, label):
    noise = sample_noise(seed)
    obs, _ = env.reset(seed=int(seed))
    controller = PushController()
    frames = []
    success = False
    for step in range(1, 51):
        cube, goal, tcp = poses(obs)
        rng = np.random.default_rng(seed + 9173)
        # Match experiment.py: the per-episode noise stream advances once per step.
        for _ in range(step - 1):
            rng.normal(0.0, noise, size=(2, 3))
        noisy = rng.normal(0.0, noise, size=(2, 3))
        action = controller.act(cube + noisy[0], goal, tcp + noisy[1]).reshape(1, -1)
        obs, _, terminated, truncated, info = env.step(action)
        success = bool(np.asarray(info.get("success", False)).reshape(-1)[0])
        render = env.render()
        if hasattr(render, "detach"):
            render = render.detach().cpu().numpy()
        rgb = np.asarray(render)[0]
        frames.append(sim_frame(rgb, seed, noise, step, label))
        if success or bool(np.asarray(terminated).reshape(-1)[0]) or bool(np.asarray(truncated).reshape(-1)[0]):
            break
    if success != expected_success:
        raise RuntimeError(f"Seed {seed} outcome changed: expected {expected_success}, got {success}")
    end = "SUCCESS" if success else "TIMEOUT / NON-SUCCESS"
    frames[-1] = sim_frame(np.asarray(render.detach().cpu().numpy() if hasattr(render, "detach") else render)[0],
                           seed, noise, len(frames), label, end)
    return frames, success, noise


def main():
    data = np.load(ROOT / "results" / "test_new.npz", allow_pickle=True)["records"].tolist()
    index = {int(r["seed"]): r for r in data}
    success_seed = next(int(r["seed"]) for r in data if r["success"] and float(r["noise"]) >= 0.02)
    fail_seed = next(int(r["seed"]) for r in data if not r["success"])
    env = gym.make("PushCube-v1", num_envs=1, obs_mode="state_dict",
                   control_mode="pd_ee_delta_pos", sim_backend="physx_cpu",
                   render_mode="rgb_array")
    try:
        good, _, good_noise = capture_episode(env, success_seed, True, "BASELINE CONTROLLER • SUCCESSFUL TEST EPISODE")
        bad, _, bad_noise = capture_episode(env, fail_seed, False, "BASELINE CONTROLLER • TIMEOUT TEST EPISODE")
    finally:
        env.close()

    poster = ROOT / "results" / "temporal_trial_new" / "demo_poster.png"
    poster.parent.mkdir(parents=True, exist_ok=True)
    good[0].save(poster)

    stream = []
    def hold(image, seconds):
        stream.extend([image] * round(seconds * FPS))
    hold(title_card(), 2.0)
    hold(card("What this project asks", [
        "Does motion history improve early failure prediction?",
        "Does a risk score lead to better robot decisions?",
        "Compare current state with temporal features.",
    ]), 5.0)
    hold(card("Simulator and controller", [
        "ManiSkill PushCube-v1 • Panda arm • CPU PhysX",
        "20 Hz control • 100 Hz simulation • 50-step timeout",
        "Perceived cube/tool pose noise: 0–25 mm per episode",
        "Geometric approach-and-push controller; closed gripper",
    ]), 5.0)
    for frame in good:
        hold(frame, 0.5)
    hold(card("A successful baseline rollout", [
        f"Seed {success_seed} • {good_noise * 1000:.0f} mm pose-estimate noise",
        "The cube reaches the goal under the fixed controller.",
        "This is simulator footage; playback is slowed 10×.",
    ], tag="REAL MANISKILL CPU PHYSICS"), 4.0)
    for frame in bad:
        hold(frame, 0.5)
    hold(card("What the predictor results say", [
        "On a separate 100-episode test split, 9 episodes failed.",
        "Larger temporal model: AUROC 0.858; current-state: 0.846.",
        "Temporal calibration and false alerts remain a problem.",
        "Evidence is mixed; no model wins every metric.",
    ]), 6.0)
    hold(card("Scope and limitations", [
        "Labels are eventual task outcomes, not fixed-horizon failures.",
        "Inputs use simulator pose fields with injected noise.",
        "The new split has no closed-loop recovery evaluation.",
        "Simulation results do not establish hardware performance.",
    ]), 5.0)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen([
        "ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{WIDTH}x{HEIGHT}", "-r", str(FPS), "-i", "-", "-an",
        "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(OUT),
    ], stdin=subprocess.PIPE)
    for frame in stream:
        proc.stdin.write(np.asarray(frame, dtype=np.uint8).tobytes())
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError("ffmpeg failed while encoding MP4")
    print(json.dumps({"output": str(OUT), "seconds": round(len(stream) / FPS, 1),
                      "poster": str(poster),
                      "success_seed": success_seed, "success_noise_m": good_noise,
                      "failure_seed": fail_seed, "failure_noise_m": bad_noise,
                      "frames": len(stream)}, indent=2))


if __name__ == "__main__":
    main()
