"""bon-vs-rl-race: Best-of-n vs RL gold gain against d = sqrt(KL) on the same proxy.

Data: animations/animation_data.json (cells 4 and 5 of reward_model_overoptimization.py); fit coefficients from cell 7's printed output.
Render: python -m manim render -qm animations/bon_vs_rl_race.py BonVsRlRace   (the post converts the MP4 to results/bon-vs-rl-race.gif)
"""
import json
from pathlib import Path

import numpy as np
from manim import *

BG = "#0f1117"
DATA = json.loads((Path(__file__).parent / "animation_data.json").read_text(encoding="utf-8"))
BD = np.array(DATA["bon"]["d"]); BG_ = np.array(DATA["bon"]["gold"]) - DATA["bon"]["gold"][0]
RD = np.array(DATA["rl"]["d"]); RG = np.array(DATA["rl"]["gold"]) - DATA["rl"]["gold"][0]
A_B, B_B, A_R, B_R = 0.461, 0.111, 0.223, 0.182          # cell 7 printed fits
PEAK_B, PEAK_R = 2.13, 1.99                                # cell 7 observed argmax d


def interp(arr: np.ndarray, s: float) -> float:
    i = int(np.clip(np.floor(s), 0, len(arr) - 2))
    f = s - i
    return float(arr[i] * (1 - f) + arr[i + 1] * f)


class BonVsRlRace(Scene):
    def construct(self) -> None:
        self.camera.background_color = BG
        axes = Axes(x_range=[0, 5, 1], y_range=[-0.35, 0.65, 0.25], x_length=10.5, y_length=5.2,
                    axis_config={"color": GREY_B, "include_numbers": True, "font_size": 28,
                                 "decimal_number_config": {"num_decimal_places": 2}},
                    x_axis_config={"numbers_to_include": [1, 2, 3, 4, 5]},
                    y_axis_config={"numbers_to_include": [-0.25, 0, 0.25, 0.5]},
                    tips=False).shift(DOWN * 0.45 + LEFT * 0.2)
        zero = DashedLine(axes.c2p(0, 0), axes.c2p(5, 0), color=GREY_D, stroke_width=1.5)
        xl = MathTex(r"d = \sqrt{\mathrm{KL}}", font_size=32).next_to(axes.c2p(5, 0), DOWN + LEFT * 0.2, buff=0.55)
        yl = MathTex(r"R_{\text{gold}}(d) - R_{\text{gold}}(0)", font_size=26).rotate(PI / 2)
        yl.move_to(axes.get_left() + LEFT * 0.5)

        fit_b = axes.plot(lambda d: d * (A_B - B_B * d), x_range=[0, 3.3], color=BLUE, stroke_width=2.5).set_stroke(opacity=0.45)
        fit_r = axes.plot(lambda d: d * (A_R - B_R * np.log(d)), x_range=[0.02, 5.0], color=ORANGE, stroke_width=2.5).set_stroke(opacity=0.45)
        fit_b = DashedVMobject(fit_b, num_dashes=40); fit_r = DashedVMobject(fit_r, num_dashes=60)
        ib, ir = int(np.argmax(BG_)), int(np.argmax(RG))
        ticks = VGroup(Dot(axes.c2p(BD[ib], BG_[ib]), color=YELLOW, radius=0.07),
                       Dot(axes.c2p(RD[ir], RG[ir]), color=YELLOW, radius=0.07))
        tick_lab = VGroup(MathTex(r"d^*_{\text{BoN}} = %.2f" % PEAK_B, font_size=26, color=YELLOW).next_to(ticks[0], UP + RIGHT * 0.3, buff=0.12),
                          MathTex(r"d^*_{\text{RL}} = %.2f" % PEAK_R, font_size=26, color=YELLOW).next_to(ticks[1], DOWN + LEFT * 0.6, buff=0.2))
        legend = VGroup(
            VGroup(Dot(color=BLUE), Text("Best-of-n", font_size=22), MathTex(r"d(\alpha - \beta d)", font_size=26, color=BLUE)).arrange(RIGHT, buff=0.2),
            VGroup(Dot(color=ORANGE), Text("RL", font_size=22), MathTex(r"d(\alpha - \beta \log d)", font_size=26, color=ORANGE)).arrange(RIGHT, buff=0.2),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.2).to_corner(UR, buff=0.35)

        t = ValueTracker(0.0)

        def trail(d: np.ndarray, g: np.ndarray, s: float, color) -> VMobject:
            idx = np.arange(int(np.floor(s)) + 1)
            pts = [axes.c2p(d[i], g[i]) for i in idx]
            if s > idx[-1]:
                pts.append(axes.c2p(interp(d, s), interp(g, s)))
            if len(pts) < 2:
                pts = [pts[0], pts[0]]
            return VMobject(stroke_color=color, stroke_width=5).set_points_as_corners(pts)

        sb = lambda: t.get_value() * (len(BD) - 1)
        sr = lambda: t.get_value() * (len(RD) - 1)
        b_trail = always_redraw(lambda: trail(BD, BG_, sb(), BLUE))
        r_trail = always_redraw(lambda: trail(RD, RG, sr(), ORANGE))
        b_dot = always_redraw(lambda: Dot(axes.c2p(interp(BD, sb()), interp(BG_, sb())), color=BLUE, radius=0.11))
        r_dot = always_redraw(lambda: Dot(axes.c2p(interp(RD, sr()), interp(RG, sr())), color=ORANGE, radius=0.11))

        n_lab = always_redraw(lambda: MathTex(rf"n = {2 ** int(round(sb()))}", font_size=30, color=BLUE)
                              .next_to(legend, DOWN, aligned_edge=LEFT, buff=0.3))
        s_lab = always_redraw(lambda: MathTex(rf"\text{{step}} = {10 * int(round(sr()))}", font_size=30, color=ORANGE)
                              .next_to(n_lab, DOWN, aligned_edge=LEFT, buff=0.15))

        self.add(axes, zero, xl, yl, fit_b, fit_r, tick_lab, legend, r_trail, b_trail, ticks, r_dot, b_dot, n_lab, s_lab)
        self.wait(0.4)
        self.play(t.animate.set_value(1.0), run_time=6.5, rate_func=linear)
        self.wait(1.0)
        self.play(t.animate.set_value(0.0), run_time=1.0, rate_func=smooth)
        self.wait(0.3)
