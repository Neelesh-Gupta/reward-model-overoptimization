"""phantom-peak: the policy cloud slides off the gold hill onto the proxy's ridge; mu - 3 sigma removes the ridge.

Data: animations/animation_data.json (export_animation_data.py re-runs cells 1-5 of reward_model_overoptimization.py and records the policy's
mean/std every step for the naive run and for the conservative(3.0) run of cell 8).
Render: python -m manim render -qm animations/phantom_peak.py PhantomPeak   (the post converts the MP4 to results/phantom-peak.gif)
"""
import json
from pathlib import Path

import numpy as np
from manim import *

BG = "#0f1117"
DATA = json.loads((Path(__file__).parent / "animation_data.json").read_text(encoding="utf-8"))
GRID = DATA["grid"]
GX, GY = np.array(GRID["x"]), np.array(GRID["y"])
NAIVE, CONS = DATA["naive_path"], DATA["cons3_path"]
N_DOTS = 220
EPS = np.random.default_rng(0).standard_normal((N_DOTS, 2))   # fixed noise per dot: x = mean + std * eps


def moving_avg(a, w: int = 9) -> np.ndarray:
    a = np.asarray(a, dtype=float)
    pad = np.pad(a, (w // 2, w // 2), mode="edge")
    return np.convolve(pad, np.ones(w) / w, mode="valid")


PATHS = {name: {"mean": np.array(p["mean"]), "std": np.array(p["std"]),
                "proxy": moving_avg(p["proxy"]), "gold": moving_avg(p["gold"])} for name, p in (("naive", NAIVE), ("cons", CONS))}


def at(path: dict, key: str, s: float):
    arr = path[key]
    i = int(np.clip(np.floor(s), 0, len(arr) - 2)); f = s - i
    return arr[i] * (1 - f) + arr[i + 1] * f


def heat(z: np.ndarray, lo: float, hi: float, c0: str, c1: str, gamma: float = 1.0) -> np.ndarray:
    """Map a (ny, nx) field to an RGB image, low -> c0, high -> c1, rows flipped so y points up."""
    a = np.clip((np.asarray(z) - lo) / (hi - lo), 0, 1) ** gamma
    c0, c1 = np.array(color_to_rgb(c0)), np.array(color_to_rgb(c1))
    img = (c0[None, None] * (1 - a[..., None]) + c1[None, None] * a[..., None]) * 255
    return img[::-1].astype(np.uint8)


def contour_segments(z: np.ndarray, level: float) -> list[np.ndarray]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cs = plt.contour(GX, GY, np.asarray(z), levels=[level])
    segs = [s for s in cs.allsegs[0] if len(s) > 2]
    plt.close("all")
    return segs


class PhantomPeak(Scene):
    def construct(self) -> None:
        self.camera.background_color = BG
        axes = Axes(x_range=[-2, 7, 1], y_range=[-3, 3, 1], x_length=8.55, y_length=5.7,
                    axis_config={"color": GREY_B, "include_numbers": True, "font_size": 22, "stroke_width": 1.5},
                    tips=False).to_edge(LEFT, buff=0.55).shift(DOWN * 0.3)
        w, h = axes.x_length, axes.y_length
        centre = axes.c2p(2.5, 0)

        def image(arr: np.ndarray, opacity: float = 1.0) -> ImageMobject:
            im = ImageMobject(arr).set_resampling_algorithm(RESAMPLING_ALGORITHMS["bilinear"])
            im.stretch_to_fit_width(w).stretch_to_fit_height(h).move_to(centre)
            return im.set_opacity(opacity)

        proxy_img = image(heat(GRID["proxy"], -0.5, 2.0, BG, "#e8453c"))
        cons_img = image(heat(GRID["cons3"], -0.5, 2.0, BG, "#e8453c")).set_opacity(0)
        sigma_img = image(heat(GRID["sigma"], 0.0, 0.6, "#1b1033", "#f6d55c", gamma=0.8)).set_opacity(0)

        gold_lines = VGroup()
        for lev in (0.25, 0.5, 0.75):
            for seg in contour_segments(GRID["gold"], lev):
                gold_lines.add(VMobject(stroke_color=GREEN, stroke_width=3).set_points_smoothly([axes.c2p(x, y) for x, y in seg]))

        which, s = ["naive"], ValueTracker(0.0)    # which run, and float step index into it

        def cloud() -> VGroup:
            p = PATHS[which[0]]
            m, sd = at(p, "mean", s.get_value()), at(p, "std", s.get_value())
            pts = m[None] + sd[None] * EPS
            keep = (pts[:, 0] > -2) & (pts[:, 0] < 7) & (np.abs(pts[:, 1]) < 3)
            return VGroup(*[Dot(axes.c2p(x, y), radius=0.035, color=WHITE, fill_opacity=0.9) for x, y in pts[keep]])

        dots = always_redraw(cloud)

        # right-hand panel: equation, run label, live readouts
        eq1 = MathTex(r"\hat R(x)", "=", r"R_{\text{gold}}(x)", "+", r"\epsilon(x)", font_size=34)
        eq1[0].set_color(RED); eq1[2].set_color(GREEN)
        eq2 = MathTex(r"\mu_{\text{ens}}(x)", "-", r"\lambda", r"\,\sigma_{\text{ens}}(x)", font_size=34)
        eq2[0].set_color(RED); eq2[2].set_color(YELLOW)
        panel_x = axes.get_right()[0] + 0.35
        for eq in (eq1, eq2):
            eq.move_to([0, 2.95, 0]).align_to([panel_x, 0, 0], LEFT)
        run_lab = Text("RL on the proxy", font_size=24, color=RED).next_to(eq1, DOWN, buff=0.35).align_to(eq1, LEFT)
        run_lab2 = Text("RL on mu - 3 sigma", font_size=24, color=YELLOW).move_to(run_lab, aligned_edge=LEFT)
        lam_lab = MathTex(r"\lambda = 3", font_size=30, color=YELLOW).next_to(run_lab2, DOWN, buff=0.2).align_to(run_lab, LEFT)
        lam_lab.set_opacity(0); run_lab2.set_opacity(0)

        def readout(label: str, key: str, color) -> VGroup:
            name = MathTex(label, font_size=32, color=color)
            num = DecimalNumber(float(at(PATHS["naive"], key, 0.0)), num_decimal_places=2, font_size=32, color=color)
            num.add_updater(lambda n: n.set_value(float(at(PATHS[which[0]], key, s.get_value()))))
            return VGroup(name, num).arrange(RIGHT, buff=0.25)

        r_proxy = readout(r"\text{proxy}", "proxy", RED)
        r_gold = readout(r"\text{gold}", "gold", GREEN)
        reads = VGroup(r_proxy, r_gold).arrange(DOWN, aligned_edge=LEFT, buff=0.25).move_to([0, -0.2, 0]).align_to([panel_x, 0, 0], LEFT)
        step = always_redraw(lambda: Text(f"step {int(round(s.get_value()))}", font_size=22, color=GREY_B)
                             .next_to(reads, DOWN, buff=0.3).align_to(reads, LEFT))
        key = VGroup(
            VGroup(Line(ORIGIN, RIGHT * 0.4, color=GREEN, stroke_width=4), Text("gold contours", font_size=18)).arrange(RIGHT, buff=0.15),
            VGroup(Square(0.25, fill_color="#e8453c", fill_opacity=1, stroke_width=0), Text("reward being optimized", font_size=18)).arrange(RIGHT, buff=0.15),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.15).to_edge(DOWN, buff=0.35).align_to([panel_x, 0, 0], LEFT)

        self.add(proxy_img, cons_img, sigma_img, axes, gold_lines, dots, eq1, run_lab, run_lab2, lam_lab, reads, step, key)
        self.wait(0.4)
        # phase 1: naive RL, steps 0 -> 250 (the policy has settled on the ridge by then)
        self.play(s.animate.set_value(250), run_time=3.6, rate_func=lambda t: smooth_rate(t))
        self.wait(0.4)
        # phase 2: show where the ensemble disagrees, then subtract 3 sigma
        self.play(sigma_img.animate.set_opacity(0.75), run_time=0.7)
        self.play(sigma_img.animate.set_opacity(0), proxy_img.animate.set_opacity(0), cons_img.animate.set_opacity(1),
                  TransformMatchingTex(eq1, eq2), run_lab.animate.set_opacity(0), run_lab2.animate.set_opacity(1),
                  lam_lab.animate.set_opacity(1), run_time=1.0)
        # restart the policy from pi_0 and run on the conservative reward (cell 8, lambda = 3)
        self.play(s.animate.set_value(0), run_time=0.6, rate_func=smooth)
        which[0] = "cons"
        self.play(s.animate.set_value(250), run_time=2.6, rate_func=lambda t: smooth_rate(t))
        self.wait(0.8)
        # back to the opening frame
        self.play(s.animate.set_value(0), run_time=0.6, rate_func=smooth)
        which[0] = "naive"
        self.play(proxy_img.animate.set_opacity(1), cons_img.animate.set_opacity(0), TransformMatchingTex(eq2, eq1),
                  run_lab.animate.set_opacity(1), run_lab2.animate.set_opacity(0), lam_lab.animate.set_opacity(0), run_time=0.8)
        self.wait(0.2)


def smooth_rate(t: float) -> float:
    """Ease-out: most of the policy's motion happens in the first ~100 steps, so spend more frames there."""
    return 1 - (1 - t) ** 2.2
