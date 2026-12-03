"""Two voting races: the lead of the right answer grows, or is lost."""
import numpy as np
from manim import *

config.background_color = "#0f1117"
F = "Segoe UI"
K = 201
U = np.random.default_rng(0).random(K)          # one run; both panels use the same random draws


def walk(p_right: float, p_rival: float) -> np.ndarray:
    steps = np.where(U < p_right, 1, np.where(U < p_right + p_rival, -1, 0))
    return np.concatenate([[0], np.cumsum(steps)])


class VoteRace(Scene):
    def construct(self):
        k, fade = ValueTracker(0), ValueTracker(1)
        panels = VGroup()
        for x0, p0, p1, color, verdict in ((-3.45, .35, .25, BLUE, "the lead grows"), (3.6, .25, .35, ORANGE, "the lead is lost")):
            ax = Axes(x_range=[0, 201, 100], y_range=[-30, 30, 10], x_length=5.6, y_length=4.3,
                      axis_config={"color": GREY_B, "include_tip": False, "include_ticks": False}).move_to([x0, -0.25, 0])
            ax.x_axis.set_opacity(0)
            zero = DashedLine(ax.c2p(0, 0), ax.c2p(201, 0), color=GREY_B, stroke_width=2)
            ticks = VGroup(*[Text(s, font=F, font_size=20, color=GREY_B).next_to(ax.c2p(0, v), LEFT, buff=0.12)
                             for v, s in ((-30, "-30"), (0, "0"), (30, "+30"))])
            drift = DashedLine(ax.c2p(0, 0), ax.c2p(201, 201 * (p0 - p1)), color=GREY_A, stroke_width=2, dash_length=0.06)
            head = Text(f"right {p0:.0%}, top wrong {p1:.0%}", font=F, font_size=28).next_to(ax, UP, buff=0.3)
            foot = Text(verdict, font=F, font_size=30, color=color).next_to(ax, DOWN, buff=0.55)
            votes = Text("votes", font=F, font_size=22, color=GREY_A).next_to(ax, DOWN, buff=0.12)
            w = walk(p0, p1)
            pts = [ax.c2p(i, w[i]) for i in range(K + 1)]

            def path(pts=pts, color=color):
                n = max(1, int(k.get_value()))
                m = VMobject(color=color, stroke_width=4).set_points_as_corners(pts[:n + 1])
                m.set_fill(opacity=0).set_stroke(opacity=fade.get_value())
                return VGroup(m, Dot(pts[n], radius=0.09, color=color).set_opacity(fade.get_value()))

            self.add(ax, zero, ticks, drift, head, foot, votes, always_redraw(path))
        ylab = Text("lead of the right answer", font=F, font_size=22, color=GREY_A).rotate(PI / 2).to_edge(LEFT, buff=0.12).shift(DOWN * 0.25)
        lab = always_redraw(lambda: Text(f"k = {int(k.get_value())}", font=F, font_size=30, color=YELLOW).to_edge(UP, buff=0.2))
        key = Text("dotted: average drift", font=F, font_size=20, color=GREY_A).to_corner(UR, buff=0.25)
        self.add(ylab, lab, key)
        self.wait(0.4)
        self.play(k.animate.set_value(K), run_time=6, rate_func=linear)
        self.wait(1)
        self.play(fade.animate.set_value(0), run_time=0.6)
        k.set_value(0)
        self.play(fade.animate.set_value(1), run_time=0.4)
