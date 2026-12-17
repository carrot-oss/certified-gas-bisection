"""E6 figure: realised false-certification rate vs delta (per pivot, end to end, exact).

Reads Result/e6a_perpivot.csv, e6b_endtoend.csv, e6d_exact.csv; writes Result/fig_e6_calibration.png.
"""
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                   # noqa: E402
import numpy as np                                                # noqa: E402
import pandas as pd                                               # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'Result')
BLUE, ORANGE, GREEN, GRAY = '#2a78d6', '#eb6834', '#2f9e6f', '#8a8984'


def main():
    a = pd.read_csv(os.path.join(OUT, 'e6a_perpivot.csv'))
    b = pd.read_csv(os.path.join(OUT, 'e6b_endtoend.csv'))
    d = pd.read_csv(os.path.join(OUT, 'e6d_exact.csv'))
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.7))

    # (a) every configuration: realised rate / delta
    ax = axes[0]
    rng = np.random.default_rng(0)
    series = [('per pivot, adversarial (A)', a[a.regime == 'adversarial'], 'observed_rate', BLUE, -0.12),
              ('end to end, adversarial start (B)', b[b.start == 'adversarial'], 'observed_rate', ORANGE, 0.0),
              ('end to end, exact worst start (D)', d, 'exact_worst', GREEN, 0.12)]
    deltas = sorted(a.delta.unique())
    for lab, df, col, c, off in series:
        x = np.array([deltas.index(v) for v in df.delta]) + off + rng.uniform(-.04, .04, len(df))
        ax.scatter(x, df[col] / df.delta, s=6, alpha=.35, color=c, label=lab, linewidths=0)
    ax.axhline(1.0, color=GRAY, lw=1.2, ls='--')
    ax.text(len(deltas) - 0.55, 1.02, 'rate = δ', fontsize=8, color='#555', va='bottom', ha='right')
    ax.set_xticks(range(len(deltas)), [f'{v:g}' for v in deltas])
    ax.set_xlabel('target δ')
    ax.set_ylabel('false-certification rate / δ')
    ax.set_ylim(-0.03, 1.12)
    ax.set_title('(a) all 1,020 configurations per series', fontsize=9)
    ax.grid(alpha=.25)

    # (b) end-to-end minus worst per-pivot risk (exact)
    ax = axes[1]
    ratio = d.exact_worst / d.perpivot_max
    ax.scatter(d.perpivot_max / d.delta, d.exact_worst / d.delta, s=8, alpha=.4, color=GREEN,
               linewidths=0)
    ax.plot([0, 1], [0, 1], color=GRAY, lw=1, ls=':')
    ax.axhline(1.0, color=GRAY, lw=1.2, ls='--')
    ax.set_xlabel('largest per-pivot risk Λ*(B) / δ')
    ax.set_ylabel('exact end-to-end risk / δ')
    ax.set_xlim(-0.03, 1.05)
    ax.set_ylim(-0.03, 1.12)
    ax.set_title(f'(b) end to end vs per pivot (max ratio {ratio.max():.2f})', fontsize=9)
    ax.grid(alpha=.25)

    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=3, fontsize=8, frameon=False, markerscale=3)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(os.path.join(OUT, 'fig_e6_calibration.png'), dpi=200, facecolor='white')


if __name__ == '__main__':
    main()
