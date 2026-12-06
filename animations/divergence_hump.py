"""divergence-hump: proxy climbs, gold humps, and beta only picks the stopping point.

Data: animations/animation_data.json (written by export_animation_data.py from cells 1-5 of reward_model_overoptimization.py).
Render: python -m manim render -qm animations/divergence_hump.py DivergenceHump   (the post converts the MP4 to results/divergence-hump.gif)
"""
import json
from pathlib import Path

import numpy as np
from manim import *

BG = "#0f1117"
DATA = json.loads((Path(__file__).parent / "animation_data.json").read_text(encoding="utf-8"))
RL = DATA["rl"]                                             # logged every 10 steps of cell 5 (beta = 0.02)
D, PROXY, GOLD = (np.array(RL[k]) for k in ("d", "proxy", "gold"))
K_PEAK = int(np.argmax(GOLD))
# cell 6 printed output: (beta, final d, final gold)
BETA_STOPS = [("0.02", 4.81, 0.000), ("0.05", 2.48, 0.617), ("0.10", 1.67, 0.728), ("0.20", 0.72, 0.479)]


def interp(arr: np.ndarray, s: float) -> float:
    i = int(np.clip(np.floor(s), 0, len(arr) - 2))
    f = s - i
    return float(arr[i] * (1 - f) + arr[i + 1] * f)


class DivergenceHump(Scene):
    def construct(self) -> None:
        self.camera.background_color = BG
        axes = Axes(x_range=[0, 5, 1], y_range=[0, 1.6, 0.4], x_length=10, y_length=5,
                     axis_config={"color": GREY_B, "include_numbers": True, "font_size": 28},
                     tips=False).shift(DOWN * 0.35 + LEFT * 0.3)
        xl = axes.get_x_axis_label(MathTex(r"d = \sqrt{\mathrm{KL}(\pi\,\|\,\pi_0)}", font_size=30),
                                   edge=DOWN, direction=DOWN, buff=0.35)
        yl = axes.get_y_axis_label(Text("mean reward", font_size=22), edge=LEFT, direction=LEFT, buff=0.3).rotate(PI / 2)
        yl.next_to(axes.y_axis, LEFT, buff=0.55)
        legend = VGroup(
            VGroup(Line(ORIGIN, RIGHT * 0.5, color=RED, stroke_width=5), MathTex(r"\text{proxy } \hat R", font_size=28)).arrange(RIGHT),
            VGroup(Line(ORIGIN, RIGHT * 0.5, color=GREEN, stroke_width=5), MathTex(r"\text{gold } R_{\text{gold}}", font_size=28)).arrange(RIGHT),
        ).arrange(DOWN, aligned_edge=LEFT).to_corner(UL, buff=0.4).shift(RIGHT * 1.3)
        caption = MathTex(r"\pi^*_\beta \;\propto\; \pi_0\, e^{\hat R/\beta}", font_size=36)
        caption[0][1].set_color(YELLOW); caption[0][-1].set_color(YELLOW)
        caption.to_corner(UR, buff=0.45)
        sub = Text("beta picks a point on one path", font_size=20, color=GREY_B).next_to(caption, DOWN, buff=0.15).align_to(caption, RIGHT)

        s = ValueTracker(0.0)   # float index into the logged curve (0 .. 60)

        def curve(values: np.ndarray, color) -> VMobject:
            n = s.get_value()
            idx = np.arange(int(np.floor(n)) + 1)
            pts = [axes.c2p(D[i], values[i]) for i in idx]
            if n > idx[-1]:
                pts.append(axes.c2p(interp(D, n), interp(values, n)))
            if len(pts) < 2:
                pts = [pts[0], pts[0]]
            return VMobject(stroke_color=color, stroke_width=5).set_points_as_corners(pts)

        proxy_c = always_redraw(lambda: curve(PROXY, RED))
        gold_c = always_redraw(lambda: curve(GOLD, GREEN))
        dot = always_redraw(lambda: Dot(axes.c2p(interp(D, s.get_value()), interp(GOLD, s.get_value())), color=WHITE, radius=0.09))

        dstar_line = DashedLine(axes.c2p(D[K_PEAK], 0), axes.c2p(D[K_PEAK], GOLD[K_PEAK] + 0.18), color=WHITE, stroke_width=3)
        dstar_lab = MathTex(r"d^*", font_size=32).next_to(dstar_line, UP, buff=0.08)
        dstar = VGroup(dstar_line, dstar_lab).set_opacity(0)
        dstar.add_updater(lambda m: m.set_opacity(1.0 if s.get_value() >= K_PEAK else 0.0))

        self.add(axes, xl, yl, legend, caption, sub, proxy_c, gold_c, dot, dstar)
        self.wait(0.4)
        self.play(s.animate.set_value(len(D) - 1), run_time=4.6, rate_func=smooth)

        markers = VGroup()
        for beta, d_end, g_end in BETA_STOPS:
            line = DashedLine(axes.c2p(d_end, 0), axes.c2p(d_end, 1.25), color=YELLOW, stroke_width=2.5, dash_length=0.08)
            mdot = Dot(axes.c2p(d_end, g_end), color=YELLOW, radius=0.1)
            lab = MathTex(r"\beta=" + beta, font_size=24, color=YELLOW).next_to(line, UP, buff=0.08)
            markers.add(VGroup(line, mdot, lab))
        self.play(LaggedStart(*[FadeIn(m, shift=DOWN * 0.3) for m in markers], lag_ratio=0.35), run_time=1.8)
        self.wait(1.2)
        dstar.clear_updaters()
        self.play(FadeOut(markers), FadeOut(dstar), s.animate.set_value(0), run_time=1.0, rate_func=smooth)
        dstar.set_opacity(0)
        self.wait(0.3)
