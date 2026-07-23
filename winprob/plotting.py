"""Charts: the paper's Figure 1 win-probability graphic and Figure 5 weights.

Color encodes polarity (which team ends up winning) as a diverging pair of
team-colored poles around a neutral gray "draw" midpoint. Pole pairs are
validated with the dataviz palette validator; the light neutral's low
contrast is relieved, as mandated, by direct in-band labels, white gaps
between marks, and the per-frame CSV table written next to every figure.
"""
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator, ScalarFormatter

from . import T_FRAMES
from .frames import HALF

DRAW_COLOR = "#D8D8D8"
FALLBACK_POLES = ("#B8860B", "#2B5CAD")  # validated warm/cool pair
TEAM_COLORS = {
    "Argentina": "#2E86C9", "England": "#C8102E", "France": "#24519B",
    "Spain": "#B8202E", "Brazil": "#1E8A44", "Netherlands": "#C75B12",
    "Portugal": "#A6001A", "Mexico": "#1E7A46", "Germany": "#B8860B",
    "Uruguay": "#37789F", "Croatia": "#9A2B37", "Morocco": "#8A1E1E",
    "Belgium": "#A31621", "Italy": "#26619C", "United States": "#24519B",
    "Colombia": "#C99700", "Japan": "#26619C", "Norway": "#B8202E",
}
_INK, _MUTED = "#333333", "#666666"


def _rgb(hexcolor):
    return np.array([int(hexcolor[i:i + 2], 16) for i in (1, 3, 5)], dtype=float)


def team_poles(home, away):
    """Team colors for the two poles; falls back to the validated generic
    pair when a team is unknown or the two colors would be too similar."""
    ch, ca = TEAM_COLORS.get(home), TEAM_COLORS.get(away)
    if ch is None or ca is None or np.linalg.norm(_rgb(ch) - _rgb(ca)) < 100:
        return FALLBACK_POLES
    return ch, ca


def _minute_to_frame(minute, dur):
    if minute <= 45:
        return HALF * minute / dur[1]
    return HALF + HALF * (minute - 45) / dur[2]


def _place_band_label(ax, x, lo, hi, text, color):
    """Direct label inside a band, at its widest smoothed point."""
    thick = hi - lo
    k = np.ones(7) / 7.0
    smooth = np.convolve(thick, k, mode="same")
    smooth[:8] = smooth[91:] = 0  # keep labels clear of the plot edges
    t_star = int(np.argmax(smooth))
    if smooth[t_star] < 0.08:
        return
    ax.text(x[t_star], (lo[t_star] + hi[t_star]) / 2.0, text,
            ha="center", va="center", fontsize=13, fontweight="semibold",
            color=color, zorder=5)


def plot_win_probability(probs, home, away, dur, annotations, out_path,
                         title="", subtitle=""):
    """The paper's Figure 1: per-frame stacked win/draw/loss probabilities.

    probs: (T_FRAMES, 3) columns = home win, draw, away win.
    dur: {1: minutes, 2: minutes} real half durations incl. stoppage.
    annotations: goal/red-card dicts from live.load_match_events.
    """
    home_c, away_c = team_poles(home, away)
    p_home, p_draw, p_away = probs[:, 0], probs[:, 1], probs[:, 2]
    x = np.arange(1, T_FRAMES + 1, dtype=float)

    fig, ax = plt.subplots(figsize=(12.8, 4.3), dpi=150)
    bar_kw = dict(width=0.84, linewidth=0.6, edgecolor="white", zorder=2)
    ax.bar(x, p_away, color=away_c, **bar_kw)
    ax.bar(x, p_draw, bottom=p_away, color=DRAW_COLOR, **bar_kw)
    ax.bar(x, p_home, bottom=p_away + p_draw, color=home_c, **bar_kw)

    score = [0, 0]
    for ann in sorted(annotations, key=lambda a: a["frame"]):
        xline = ann["frame"] - 0.5
        if ann["kind"] == "goal":
            score[0 if ann["team"] == home else 1] += 1
            ax.axvline(xline, color="#8a8a8a", lw=1.0, ls=(0, (5, 4)), zorder=3)
            ax.text(xline, 1.045, f"{score[0]}:{score[1]}", ha="center",
                    fontsize=10, color=_INK, clip_on=False)
        elif ann["kind"] == "red":
            ax.axvline(xline, color="#8a8a8a", lw=1.0, ls=(0, (5, 4)), zorder=3)
            ax.plot([xline], [1.05], marker="s", markersize=5, color="#C0392B",
                    clip_on=False, zorder=4)

    _place_band_label(ax, x, p_away + p_draw, np.ones(T_FRAMES),
                      f"{home} wins", "white")
    _place_band_label(ax, x, p_away, p_away + p_draw, "Draw", "#4a4a4a")
    _place_band_label(ax, x, np.zeros(T_FRAMES), p_away, f"{away} wins", "white")

    ticks = [(15, "15"), (30, "30"), (45, "HT"), (60, "60"),
             (75, "75"), (90, "90 min")]
    ax.set_xticks([_minute_to_frame(m, dur) if m != 45 else HALF + 0.5
                   for m, _ in ticks])
    ax.set_xticklabels([lbl for _, lbl in ticks])
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(["20%", "40%", "60%", "80%", "100%"])
    ax.tick_params(colors=_MUTED, labelsize=10, length=0)
    ax.set_xlim(0.3, T_FRAMES + 0.7)
    ax.set_ylim(0, 1)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.axhline(0, color="#bbbbbb", lw=0.8, zorder=1)
    if title:
        ax.set_title(title, loc="left", fontsize=12.5, color=_INK, pad=30)
    if subtitle:
        ax.text(0, -0.155, subtitle, transform=ax.transAxes, fontsize=9.5,
                color=_MUTED, va="top")

    fig.tight_layout()
    fig.savefig(out_path, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return out_path


# Diverging poles for weight polarity (validated blue<->red pair, gray midpoint).
RAISES, LOWERS = "#2a78d6", "#e34948"  # positive weight raises / negative lowers

# Human-readable name + one-line meaning for each game-state feature.
FEATURE_LABELS = {
    "game_time":        ("Game time", "share of the match elapsed"),
    "score_diff":       ("Score differential", "current goal lead (+) or deficit (−)"),
    "rating_diff":      ("Elo rating differential", "pre-match strength gap, per Elo point"),
    "team_goals":       ("Team goals so far", "goals this team has already scored"),
    "reds":             ("Red-card differential", "own reds minus opponent's reds"),
    "yellows":          ("Opponent yellow cards", "yellows shown to the opponent"),
    "opportunities":    ("Scoring opportunities", "chances created, per frame"),
    "attacking_passes": ("Attacking passes", "final-third passes (rolling mean)"),
    "xt":               ("Expected threat (xT)", "ball-progression value (rolling mean)"),
    "duel_strength":    ("Duel win rate", "share of duels won (rolling mean)"),
}


def plot_coefficients(model, out_path, feature_sd=None):
    """Time-varying feature weights: posterior mean +-1 sd across the 100 frames.

    A polished take on the paper's Figure 5. Each panel plots one feature's
    raw coefficient a_t on the log scoring-intensity scale; blue means the
    feature raises a team's chance of scoring next, red means it lowers it.

    Panels are ordered by *standardized* importance: the effect on the
    log-intensity of a 1-sd change in the feature (raw weight x the feature's
    spread in the data), which puts features on different numeric scales on a
    common footing. Without `feature_sd` (a {feature: sd} mapping) the ordering
    falls back to the raw weight, which over-ranks tiny-range features (xT) and
    buries wide-range ones (Elo differential).
    """
    mean, sd = model.coefficient_summary()          # (T, F) each
    feats = model.features
    time_avg = mean.mean(axis=0)                     # raw weight per feature
    standardized = feature_sd is not None
    fsd = (np.array([feature_sd[f] for f in feats]) if standardized
           else np.ones(len(feats)))
    effect = time_avg * fsd                          # effect per 1-sd of feature
    order = np.argsort(-np.abs(effect))              # most influential first
    x = np.arange(1, T_FRAMES + 1)

    ncols = 2
    nrows = (len(feats) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(11.5, 2.1 * nrows + 1.9),
                             dpi=200, sharex=True)
    axes = np.ravel(axes)
    xticks = [1, 25, HALF, 75, T_FRAMES]
    xticklabels = ["KO", "25", "HT", "75", "FT"]

    for slot, ax in enumerate(axes):
        if slot >= len(feats):
            ax.axis("off")
            continue
        i = order[slot]
        m, s = mean[:, i], sd[:, i]
        avg = time_avg[i]
        color = RAISES if avg >= 0 else LOWERS

        ax.axhspan(-1e6, 1e6, color="#fbfaf8", zorder=0)  # faint panel surface
        ax.fill_between(x, m - s, m + s, color=color, alpha=0.15, lw=0, zorder=1)
        ax.axhline(0, color="#b4b4af", lw=0.9, ls=(0, (2, 2)), zorder=2)
        ax.axvline(HALF, color="#dcdcd6", lw=0.9, zorder=1)  # halftime marker
        ax.plot(x, m, color=color, lw=2.2, solid_capstyle="round", zorder=4)

        name, desc = FEATURE_LABELS.get(feats[i], (feats[i], ""))
        ax.set_title(f"{name}", fontsize=11.5, color=_INK, loc="left",
                     fontweight="semibold", pad=16)
        ax.text(0.0, 1.06, desc, transform=ax.transAxes, fontsize=8.5,
                color=_MUTED, va="bottom")
        back = dict(facecolor="white", alpha=0.8, edgecolor="none", pad=1.5)
        primary = f"per-SD {effect[i]:+.2f}" if standardized else f"avg {avg:+.2f}"
        ax.text(0.985, 0.94, primary, transform=ax.transAxes,
                ha="right", va="top", fontsize=9.5, color=_INK,
                fontweight="bold", bbox=back, zorder=6)
        if standardized:
            ax.text(0.985, 0.74, f"raw {avg:+.3f}", transform=ax.transAxes,
                    ha="right", va="top", fontsize=7.6, color=_MUTED,
                    bbox=back, zorder=6)
        ax.text(0.015, 0.94, f"#{slot + 1}", transform=ax.transAxes, ha="left",
                va="top", fontsize=8.5, color="#a7a7a2", fontweight="semibold",
                bbox=back, zorder=6)

        # y-limits from a robust band envelope (2nd–98th pct) unioned with the
        # mean line and zero, so a single unconstrained frame (e.g. the unused
        # final frame, whose weight the data never pins down) can't blow out the
        # scale and flatten the panel — most visible on the Elo differential.
        hi = max(np.percentile(m + s, 98), m.max(), 0.0)
        lo = min(np.percentile(m - s, 2), m.min(), 0.0)
        pad = 0.16 * max(hi - lo, 1e-4)
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_xlim(1, T_FRAMES)
        ax.set_xticks(xticks)
        if slot >= len(feats) - ncols:
            ax.set_xticklabels(xticklabels)
        fmt = ScalarFormatter(useOffset=False)   # plain labels, no 1e-3 offset
        fmt.set_scientific(False)
        ax.yaxis.set_major_formatter(fmt)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5, prune=None))
        ax.tick_params(colors=_MUTED, labelsize=8.5, length=0)
        ax.margins(x=0)
        ax.grid(axis="y", color="#ededea", lw=0.7, zorder=0)
        ax.set_axisbelow(True)
        for side, spine in ax.spines.items():
            spine.set_visible(side == "bottom")
            spine.set_color("#d9d9d4")
            spine.set_linewidth(0.8)

    # ---- title block ----------------------------------------------------
    from scipy.special import expit
    beta, ha = float(np.mean(model.beta)), float(np.mean(model.ha))
    boost = 100.0 * (expit(beta + ha) / expit(beta) - 1.0)
    order_by = ("standardized effect" if standardized else "raw weight")
    fig.text(0.008, 0.978, "What moves a team's scoring intensity",
             fontsize=16, color=_INK, fontweight="bold", ha="left", va="top")
    fig.text(0.008, 0.958,
             "Each panel plots one feature's raw coefficient $a_t$ (posterior "
             "mean ±1 sd) across the 100 game frames, on the log scoring-intensity "
             "scale: positive (blue) raises the chance of scoring next, negative "
             f"(red) lowers it. Panels are ordered by {order_by} — the effect of a "
             "1-SD change in the feature (top-right), which compares features on a "
             "common footing.",
             fontsize=9.5, color=_MUTED, ha="left", va="top", wrap=True)

    # ---- footer note ----------------------------------------------------
    caveat = (
        "‘per-SD’ = raw weight × the feature’s spread in the data. Pre-match Elo "
        "strength ranks first — its per-point weight is tiny, but Elo gaps span "
        "hundreds of points; xT’s large raw weight reflects its very small numeric "
        "range. The current score mainly acts through the Skellam offset, not a weight."
        if standardized else
        "Panels ordered by |raw weight|; vertical scales differ per panel."
    )
    fig.text(0.008, 0.008,
             f"Global terms  ·  intercept β ≈ {beta:.2f}   "
             f"home advantage Ha ≈ {ha:+.2f}  (≈ {boost:.0f}% higher scoring "
             f"rate at home).   {caveat}   Model: {len(feats)} features.",
             fontsize=7.6, color=_MUTED, ha="left", va="bottom", wrap=True)

    fig.tight_layout(rect=(0, 0.026, 1, 0.917))
    fig.subplots_adjust(hspace=0.62, wspace=0.14)
    fig.savefig(out_path, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return out_path
