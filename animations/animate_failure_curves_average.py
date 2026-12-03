"""Seven problems fall off a cliff; the whole benchmark slides slowly."""
import numpy as np
from scipy import stats
from manim import *

config.background_color = "#0f1117"
F = "Segoe UI"
LAMS = stats.gamma.ppf([0.2, 0.35, 0.5, 0.65, 0.8, 0.9, 0.97], 0.4, scale=0.2)
LO = np.log10(0.02)


class CurvesAverage(Scene):
    def construct(self):
        ax = Axes(x_range=[0, 4, 1], y_range=[LO, 0.1, 1], x_length=10.6, y_length=4.9,
                  axis_config={"color": GREY_B, "include_tip": False, "include_ticks": False}).shift(DOWN * 0.25 + RIGHT * 0.3)
        pt = lambda lx, ly: ax.c2p(lx, ly)
        ticks = VGroup()
        for e, s in enumerate(["1", "10", "100", "1,000", "10,000"]):
            ticks.add(Text(s, font=F, font_size=22, color=GREY_B).next_to(pt(e, LO), DOWN, buff=0.15))
        for v, s in ((1, "100%"), (0.1, "10%"), (0.02, "2%")):
            ticks.add(Text(s, font=F, font_size=22, color=GREY_B).next_to(pt(0, np.log10(v)), LEFT, buff=0.15))
            ticks.add(DashedLine(pt(0, np.log10(v)), pt(4, np.log10(v)), color=GREY_E, stroke_width=1))
        xl = Text("number of tries k", font=F, font_size=24, color=GREY_A).next_to(pt(2, LO), DOWN, buff=0.55)
        yl = Text("failure rate", font=F, font_size=24, color=GREY_A).rotate(PI / 2).next_to(pt(0, LO / 2), LEFT, buff=0.95)

        fail = lambda lx, lam: -lam * 10**lx / np.log(10)          # log10 of exp(-lam k)
        mix = lambda lx: -0.4 * np.log10(1 + 0.2 * 10**lx)
        curves = VGroup()
        for lam in LAMS:
            end = min(4, np.log10(-LO * np.log(10) / lam))
            curves.add(ax.plot(lambda x, lam=lam: fail(x, lam), x_range=[0, end, end / 120], color=GREY_B, stroke_width=2.5))
        blue = ax.plot(mix, x_range=[0, 4, 0.02], color=BLUE, stroke_width=7)

        title = VGroup(Text("single problems: fall off a cliff", font=F, font_size=26, color=GREY_B),
                       Text("whole benchmark: a slow slide", font=F, font_size=26, color=BLUE),
                       MathTex(r"(1+sk)^{-b}", color=BLUE, font_size=38)).arrange(RIGHT, buff=0.6).to_edge(UP, buff=0.3)
        params = MathTex(r"b=0.4,\ s=0.2", color=GREY_B, font_size=30).next_to(pt(4, LO), DOWN, buff=0.55).shift(LEFT * 0.6)

        t = ValueTracker(0)
        line = always_redraw(lambda: DashedLine(pt(t.get_value(), LO), pt(t.get_value(), 0.06), color=YELLOW, stroke_width=2))
        dots = always_redraw(lambda: VGroup(*[
            Dot(pt(t.get_value(), fail(t.get_value(), l)), radius=0.07, color=GREY_A)
            for l in LAMS if fail(t.get_value(), l) >= LO],
            Dot(pt(t.get_value(), mix(t.get_value())), radius=0.14, color=BLUE).set_stroke(WHITE, 2)))
        lab = always_redraw(lambda: Text(f"k = {float(f'{10**t.get_value():.2g}'):,.0f}", font=F, font_size=26, color=YELLOW)
                            .next_to(pt(min(max(t.get_value(), 0.3), 3.75), 0.06), UP, buff=0.08))
        self.add(ax, ticks, xl, yl, curves, blue, title, params, line, dots, lab)
        self.wait(0.5)
        self.play(t.animate.set_value(4), run_time=4, rate_func=smooth)
        self.wait(0.5)
        self.play(t.animate.set_value(0), run_time=3, rate_func=smooth)
