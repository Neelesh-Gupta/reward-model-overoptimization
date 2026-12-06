"""goodhart-selection: selecting on a proxy M = G + eps overstates the goal G; heavy-tailed error makes it worse.

Same setup as cell 3 (a) and (b) of reward_model_overoptimization.py: G ~ N(0, 1), eps either N(0, 1) or Student-t(2.5)/sqrt(5).
Render: python -m manim render -qm animations/goodhart_selection.py GoodhartSelection   (the post converts the MP4 to results/goodhart-selection.gif)
"""
import numpy as np
from manim import *

BG = "#0f1117"
N = 1500
rng = np.random.default_rng(4)   # a typical draw: over 30 seeds the heavy-tailed ratio at the top 0.4% has median ~0.1
G = rng.standard_normal(N)
E_GAUSS = rng.standard_normal(N)
E_HEAVY = rng.standard_t(2.5, N) / np.sqrt(5.0)          # Student-t(2.5) has variance 5 -> unit variance
LQ_START, LQ_END = np.log10(0.5), np.log10(0.004)       # keep the top 50% ... top 0.4% by proxy


class GoodhartSelection(Scene):
    def construct(self) -> None:
        self.camera.background_color = BG
        axes = Axes(x_range=[-4, 10, 2], y_range=[-4, 4, 2], x_length=10.2, y_length=5.6,
                    axis_config={"color": GREY_B, "include_numbers": True, "font_size": 24, "stroke_width": 1.5},
                    tips=False).shift(DOWN * 0.45 + LEFT * 0.9)
        xl = MathTex(r"\text{proxy } M", font_size=30).next_to(axes.c2p(10, -4), UP + LEFT * 0.1, buff=0.15)
        yl = MathTex(r"\text{goal } G", font_size=30).next_to(axes.c2p(-4, 4), RIGHT, buff=0.2)

        promise = DashedLine(axes.c2p(-4, -4), axes.c2p(4, 4), color=GREY_B, stroke_width=2)
        promise_lab = Text("what the proxy promises", font_size=18, color=GREY_B).next_to(axes.c2p(4, 4), RIGHT, buff=0.1)
        reg = Line(axes.c2p(-4, -2), axes.c2p(8, 4), color=TEAL, stroke_width=3)
        reg_lab = MathTex(r"k = \tfrac{\sigma_G^2}{\sigma_G^2+\sigma_\epsilon^2} = 0.5", font_size=26, color=TEAL)
        reg_lab.move_to(axes.c2p(8.3, 2.3))

        q_lq, h = ValueTracker(LQ_START), ValueTracker(0.0)       # selection harshness, error tail weight

        def proxy() -> np.ndarray:
            return G + (1 - h.get_value()) * E_GAUSS + h.get_value() * E_HEAVY

        def kept_mask(m: np.ndarray) -> np.ndarray:
            k = max(1, int(round(10 ** q_lq.get_value() * N)))
            return m >= np.sort(m)[-k]

        dots = VGroup(*[Dot(radius=0.028, color=GREY_C) for _ in range(N)])

        def place(group: VGroup) -> None:
            m = proxy(); kept = kept_mask(m)
            for d, mi, gi, ki in zip(group, m, G, kept):
                d.move_to(axes.c2p(np.clip(mi, -4, 10), np.clip(gi, -4, 4)))
                d.set_fill(ORANGE if ki else GREY_D, opacity=0.95 if ki else 0.55 if -4 <= mi <= 10 else 0)
        place(dots)
        dots.add_updater(place)

        def threshold() -> Line:
            m = proxy(); x = float(np.clip(np.sort(m)[-max(1, int(round(10 ** q_lq.get_value() * N)))], -4, 10))
            return DashedLine(axes.c2p(x, -4), axes.c2p(x, 4), color=YELLOW, stroke_width=3)
        thr = always_redraw(threshold)

        def gains() -> tuple[float, float]:
            m = proxy(); kept = kept_mask(m)
            return float(m[kept].mean() - m.mean()), float(G[kept].mean() - G.mean())

        marker = always_redraw(lambda: Dot(axes.c2p(*np.clip(gains(), [-4, -4], [10, 4])), radius=0.11,
                                           color=WHITE).set_stroke(BLACK, 2, background=True))

        title = MathTex(r"M(x) = G(x) + \epsilon(x)", font_size=36).to_corner(UL, buff=0.35)
        lab_g = Text("Gaussian error", font_size=22, color=TEAL)
        lab_h = Text("heavy-tailed error, same variance", font_size=22, color=ORANGE)
        for lab in (lab_g, lab_h):
            lab.next_to(title, DOWN, aligned_edge=LEFT, buff=0.15)
        lab_g.add_updater(lambda m: m.set_opacity(1 - h.get_value()))
        lab_h.add_updater(lambda m: m.set_opacity(h.get_value()))
        lab_h.set_opacity(0)

        ratio_name = Text("gold gain / proxy gain", font_size=22)
        ratio = DecimalNumber(0.5, num_decimal_places=2, font_size=34, color=WHITE)
        ratio.add_updater(lambda d: d.set_value(gains()[1] / gains()[0]))
        kept_name = Text("kept", font_size=22)
        kept_pct = DecimalNumber(50, num_decimal_places=1, unit=r"\%", font_size=30, color=ORANGE)
        kept_pct.add_updater(lambda d: d.set_value(10 ** q_lq.get_value() * 100))
        panel = VGroup(VGroup(ratio_name, ratio).arrange(DOWN, aligned_edge=LEFT, buff=0.1),
                       VGroup(kept_name, kept_pct).arrange(DOWN, aligned_edge=LEFT, buff=0.1)
                       ).arrange(DOWN, aligned_edge=LEFT, buff=0.35).to_corner(UR, buff=0.4)
        ratio.set_value(gains()[1] / gains()[0])

        self.add(axes, xl, yl, promise, promise_lab, reg, reg_lab, dots, thr, marker, title, lab_g, lab_h, panel)
        self.wait(0.4)
        self.play(q_lq.animate.set_value(LQ_END), run_time=3.0, rate_func=smooth)
        self.wait(0.5)
        self.play(q_lq.animate.set_value(LQ_START), h.animate.set_value(1.0), run_time=1.2, rate_func=smooth)
        self.play(q_lq.animate.set_value(LQ_END), run_time=3.0, rate_func=smooth)
        self.wait(0.7)
        self.play(q_lq.animate.set_value(LQ_START), h.animate.set_value(0.0), run_time=1.2, rate_func=smooth)
        self.wait(0.2)
