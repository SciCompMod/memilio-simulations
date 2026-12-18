"""House style of the figures, and what the figure scripts share: colours, rcParams, saving, panel
letters, legends, the dumbbell plot and the inputs of the result figures. Importing this module
configures matplotlib.

House style: axis and tick labels, legends and the panel titles that name a variable or a
configuration, nothing else; titles and notes belong in the LaTeX caption.
"""

from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt                                       # noqa: E402

from lib import (CONFIGS, LABEL, MECHANISMS, REGIMES, Missing, analysis_dir, load_analysis,  # noqa: E402
                 of_pool, pool_dir, pool_of, record)

#: Categorical slots, assigned in fixed order and never cycled (blue, orange, aqua, yellow).
C = {"ct": "#2a78d6", "bin": "#eb6834", "third": "#1baf7a", "fourth": "#eda100"}
INK, INK2, INK3, GRID = "#1b1a16", "#55524a", "#85806f", "#dcd8cc"
#: Figures without channels: the model in ink, published data in dark grey with open markers.
MODEL_INK, DATA_INK = INK, INK2
#: Harm in the heat maps (a rejected rank test, Delta at or below zero, lost coverage): brown, light to dark.
HARM, HARM_LIGHT = "#8c510a", "#d9b77e"
#: Diverging scale of those heat maps, harm through white to fine, and the scale of harm alone.
HARM_FINE = [(0, HARM), (0.25, HARM_LIGHT), (0.5, "#ffffff"), (1, GRID)]
HARM_ONLY = ["#ffffff", HARM_LIGHT, HARM]
DASH = (0, (3, 3))
CHANNEL = {"ct": "Ct channel", "bin": "count channel"}
#: Blue and orange mean the Ct and the count channel in every figure, so the sampling mechanisms take
#: other slots: green / magenta / dark purple, all pairs OKLab dE >= 8 under simulated protan,
#: deutan and tritan vision.
MECH_COLOUR = dict(zip(MECHANISMS, ("#1b9e77", "#c2185b", "#4b3a8c")))
#: Redundant encodings, so that no figure relies on hue alone (colour-vision deficiency, greyscale print):
#: channels by marker and line style, configurations by marker.
CHANNEL_MARKER = {"ct": "o", "bin": "s"}
CHANNEL_LS = {"ct": "-", "bin": (0, (4, 2))}
CONFIG_MARKER = {"survey": "o", "diagnostic": "^", "pooled": "s", "concat": "s"}
#: Pooled is a lighter tint of concat's purple (same hue, lightness 0.65), since both hold both streams.
POOLED_COLOUR = "#8670db"
#: Style of a configuration drawn as a series: colour, line style, marker and marker face.
CONFIG_STYLE = {c: dict(color=col, ls="-", marker=CONFIG_MARKER[c], mfc=col)
                for c, col in {**MECH_COLOUR, "pooled": POOLED_COLOUR}.items()}
#: Colour map of the per-day Ct histograms.
CT_CMAP = ["#ffffff", "#bcd3f2", C["ct"], "#123c6e"]

#: Arial for text and for the letters of formulas (PLOS accepts Arial, Times and Symbol in figures).
FONT = {"font.family": "sans-serif", "font.sans-serif": ["Arial"], "mathtext.fontset": "custom",
        "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold"}

plt.rcParams.update({
    **FONT,
    "figure.dpi": 150, "savefig.bbox": "tight", "pdf.fonttype": 42,
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "axes.edgecolor": INK3, "axes.linewidth": 0.8, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "legend.fontsize": 8,
})


def log_axis(ax, lo, hi, steps=(1, 2, 5)):
    """A log x-axis labelled in plain numbers: ticks at `steps` times powers of ten (default 1-2-5;
    (1,) for decades) inside the data's range [lo, hi], thinned to four; no minor labels."""
    ax.set_xscale("log")
    inside = [t for t in (st * 10.0 ** e for e in range(-6, 7) for st in steps) if lo <= t <= hi]
    if len(inside) > 4:
        inside = [inside[i] for i in dict.fromkeys(np.linspace(0, len(inside) - 1, 4).round().astype(int))]
    if inside:
        ax.set_xticks(inside)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())



# ── inputs and drawing helpers ─────────────────────────────────────────────────────────────────

def save(fig, out, name, png, svg=False, bbox=None):
    """`fig` as <out>/<name>.pdf, plus .png (200 dpi) with `png` and .svg with `svg`; closes the figure.
    `bbox` (a Bbox in inches) crops every file. The files count as written by the running section
    (lib.record)."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.pdf", bbox_inches=bbox)
    record(out / f"{name}.pdf")
    if svg:                      # for editing in Inkscape: text stays text, every group keeps its gid
        with plt.rc_context({"svg.fonttype": "none"}):
            fig.savefig(out / f"{name}.svg", bbox_inches=bbox)
        record(out / f"{name}.svg")
    if png:
        fig.savefig(out / f"{name}.png", dpi=200, bbox_inches=bbox)
        record(out / f"{name}.png")
    plt.close(fig)
    print(f"  {out / name}.pdf")


def ink_on(rgba, dark=INK):
    """Text colour on a cell of colour `rgba`: white on a dark cell, `dark` otherwise."""
    return "white" if 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2] < 0.45 else dark


def letter(ax, k, x=-0.02, y=1.04, size=10, **kw):
    """Panel letter `k` (an index into a-f, or a string) above the top left of `ax`."""
    ax.text(x, y, "abcdef"[k] if isinstance(k, int) else k, transform=ax.transAxes, fontsize=size,
            weight="bold", ha=kw.pop("ha", "right"), va=kw.pop("va", "bottom"), color=INK, **kw)


def legend_top(fig, ax, y=1.06, **kw):
    """`ax`'s legend centred above `fig`, in two columns."""
    fig.legend(*ax.get_legend_handles_labels(), loc="upper center", ncol=2, bbox_to_anchor=(0.5, y), **kw)


def dumbbells(data, value, xlabel, annotate=None):
    """Per regime: each configuration's two channels joined by a line, count first. value(channel
    summary) gives the x position; annotate(ax, row, x_count, x_ct, summary), if given, draws extra
    marks. Returns (fig, axes)."""
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.0), sharey=True, sharex=True)
    for ax, reg in zip(axes, REGIMES):
        cfgs = [c for c in CONFIGS if c in data[reg]]
        for i, c in enumerate(cfgs):
            ch = data[reg][c]["summary"]["channels"]
            vb, vc = value(ch["bin"]), value(ch["ct"])
            ax.plot([vb, vc], [i, i], color=GRID, lw=2.2, zorder=1)
            for v, lab in ((vb, "bin"), (vc, "ct")):
                ax.scatter([v], [i], color=C[lab], marker=CHANNEL_MARKER[lab], s=28, zorder=2,
                           label=CHANNEL[lab] if i == 0 else None)
            if annotate:
                annotate(ax, i, vb, vc, data[reg][c]["summary"])
        ax.set_yticks(range(len(cfgs)), [LABEL[c] for c in cfgs])
        ax.set_title(f"{reg} regime", loc="left")
        ax.set_xlabel(xlabel)
        ax.set_ylim(len(cfgs) - 0.4, -0.6)
    return fig, axes


class Inputs:
    """The full-model analyses the result figures read, loaded once: get() is {regime: analysis} and
    raises Missing unless every regime has it."""

    def __init__(self, a):
        self.a, self._cache = a, None

    def get(self):
        """{regime: load_analysis} of the full model; a Missing is cached and raised again on every call."""
        if self._cache is None:
            try:
                self._cache = {reg: load_analysis(self.dir(reg)) for reg in REGIMES}
            except Missing as e:
                self._cache = e
        if isinstance(self._cache, Exception):
            raise self._cache
        return self._cache

    def dir(self, reg):
        """The full model's analysis directory of `reg` under --root, --seed, --analysis."""
        return analysis_dir(self.a.root, reg, "full", self.a.seed, self.a.analysis)

    def exp(self, reg):
        """The Experiment of the pool that analysis belongs to."""
        return of_pool(pool_of(self.dir(reg)))[0]

    def pool(self, reg):
        """(Experiment, seed) of a full-model pool under --root, from the run file it was generated under."""
        return of_pool(pool_dir(self.a.root, reg, "full", self.a.seed))


def figure_sections(figures):
    """{name: section} for run_sections: each draws figures[name] (fn(inputs, out, png)) into --figures."""
    def section(fn):
        def sec(a, run, out):
            fn(Inputs(a), Path(a.figures), a.png)
            plt.close("all")
        return sec
    return {name: section(fn) for name, fn in figures.items()}
