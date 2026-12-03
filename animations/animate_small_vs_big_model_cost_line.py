"""As traffic grows, the same-cost line drops and the small model sinks below the target line."""
import numpy as np
from manim import *

config.background_color = "#0f1117"
F = "Segoe UI"
acc = lambda N, k: (1 - 0.2 * N**-0.5) * (1 - (1 + 0.2 * k * N**1.5) ** -0.4)
BIG = acc(10.0, 1.0)
tries = lambda N, R: (100 + 10 * R - N**2) / (R * N)
LX, HX, LY, HY = np.log10(0.7), np.log10(30), np.log10(500), 6.3


def target_tokens(N):
    q = BIG / (1 - 0.2 * N**-0.5)
    return 1000 * ((1 - q) ** -2.5 - 1) / (0.2 * N**1.5)


class CostLineTilts(Scene):
    def construct(self):
        ax = Axes(x_range=[LX, HX, 1], y_range=[LY, HY, 1], x_length=10.4, y_length=5.0,
                  axis_config={"color": GREY_B, "include_tip": False, "include_ticks": False}).shift(DOWN * 0.45 + RIGHT * 0.5)
        ax.y_axis.set_opacity(0)
        pt = lambda N, tok: ax.c2p(np.log10(N), np.log10(tok))
        deco = VGroup(Line(ax.c2p(LX, LY), ax.c2p(LX, HY), color=GREY_B, stroke_width=2))
        for v in (1, 3, 10, 30):
            deco.add(Text(str(v), font=F, font_size=22, color=GREY_B).next_to(pt(v, 500), DOWN, buff=0.15))
        for v, s in ((1e3, "1,000"), (1e4, "10,000"), (1e5, "100,000"), (1e6, "1 million")):
            deco.add(Text(s, font=F, font_size=20, color=GREY_B).next_to(pt(0.7, v), LEFT, buff=0.12))
            deco.add(Line(pt(0.7, v), pt(30, v), color=GREY_E, stroke_width=1))
        deco.add(Text("model size N (small model = 1)", font=F, font_size=24, color=GREY_A).next_to(ax, DOWN, buff=0.5))
        deco.add(Text("tokens per query", font=F, font_size=24, color=GREY_A).rotate(PI / 2).next_to(ax, LEFT, buff=1.45))

        orange = ParametricFunction(lambda u: pt(10**u, target_tokens(10**u)), t_range=[LX, np.log10(15), 0.01],
                                    color=ORANGE, stroke_width=5)
        ol = Text("same accuracy as\nthe big model", font=F, font_size=22, color=ORANGE).move_to(pt(1.35, 2e3))
        big = Square(0.24, color=WHITE, fill_color=ORANGE, fill_opacity=1, stroke_width=2).move_to(pt(10, 1000))
        bl = Text("big model, 1 try", font=F, font_size=22, color=ORANGE).next_to(big, UR, buff=0.12)

        lr = ValueTracker(-0.5)
        R = lambda: 10 ** lr.get_value()
        blue = always_redraw(lambda: ParametricFunction(
            lambda u: pt(10**u, 1000 * tries(10**u, R())), t_range=[LX, 1, 0.01], color=BLUE, stroke_width=5))
        dot = always_redraw(lambda: Dot(pt(1, 1000 * tries(1, R())), radius=0.14, color=BLUE).set_stroke(WHITE, 2))
        sl = Text("dot: small model, many tries", font=F, font_size=22, color=BLUE)
        bc = VGroup(sl, Text("line: same cost", font=F, font_size=22, color=BLUE)).arrange(DOWN, aligned_edge=LEFT, buff=0.15)
        bc.move_to(pt(15, 7e5))
        eq = MathTex(r"k_{\text{afford}} = M + \frac{M^2-1}{R}", font_size=38).to_corner(UL, buff=0.35)
        rl = always_redraw(lambda: Text(f"traffic R = {R():.1f}", font=F, font_size=30, color=YELLOW).move_to([0.6, 3.45, 0]))

        def verdict():
            win = acc(1, tries(1, R())) > BIG
            return Text("small model wins" if win else "big model wins", font=F, font_size=30,
                        color=GREEN if win else ORANGE).move_to([4.6, 3.45, 0])

        self.add(ax, deco, orange, ol, big, bl, blue, dot, bc, eq, rl, always_redraw(verdict))
        self.wait(0.6)
        self.play(lr.animate.set_value(1.3), run_time=4, rate_func=smooth)
        self.wait(0.8)
        self.play(lr.animate.set_value(-0.5), run_time=3.2, rate_func=smooth)
