"""Figure 2: (a) Equitable Representation, U-Net and thresholding IoU by test region with the pass mark;
(b) Epistemic Humility, share of pixels the U-Net called water with >= 90% confidence that are water, by region and pooled.
Usage: make_figure.py RESULTS OUTSTEM   (RESULTS holds summary_unet.csv and calibration90_by_region.csv)"""
import sys, os, json, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
R, OUT = sys.argv[1], sys.argv[2]
GREEN, RED, GREY, INK = '#009E73', '#b42318', '#6b7280', '#111827'
s = pd.read_csv(os.path.join(R, 'summary_unet.csv')).set_index('country')
c = pd.read_csv(os.path.join(R, 'calibration90_by_region.csv'), index_col=0)
overall = json.load(open(os.path.join(R, 'summary_unet.json')))
s = s.drop(index=[k for k in ['Bolivia'] if k in s.index])
s = s[s.chips > 0].sort_values('ml')
pm = 0.8 * 0.6580                                          # pass mark: 80% of overall test IoU
regions = list(s.index); y = range(len(regions)); lab = [r.replace('-', ' ') for r in regions]
plt.rcParams.update({'font.size': 7, 'font.family': 'sans-serif', 'axes.linewidth': 0.6})
fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.2, 3.4), sharey=True, gridspec_kw=dict(wspace=0.08))
for i, r in enumerate(regions):
    v = s.loc[r]; col = GREEN if v.ml >= pm else RED
    ax.plot([v.ml_lo, v.ml_hi], [i + 0.15] * 2, color=col, lw=1.0); ax.plot(v.ml, i + 0.15, 'o', color=col, ms=4.2, zorder=3)
    ax.plot([v.thr_lo, v.thr_hi], [i - 0.15] * 2, color=GREY, lw=1.0); ax.plot(v.thr, i - 0.15, 's', color=GREY, ms=3.6, zorder=3)
    w = c.loc[r]; colb = RED if w.water_right < 0.85 else GREEN
    bx.plot([w.water_right_lo, w.water_right_hi], [i, i], color=colb, lw=1.0); bx.plot(w.water_right, i, 'o', color=colb, ms=4.2, zorder=3)
P_ = c.loc['POOLED test']; yp = len(regions) + 0.3
bx.plot([P_.water_right_lo, P_.water_right_hi], [yp, yp], color=INK, lw=1.0); bx.plot(P_.water_right, yp, 'D', color=INK, ms=4, zorder=3)
ax.plot(0.6580, yp, 'D', color=INK, ms=4, zorder=3); ax.plot(0.5545, yp, 's', color=GREY, ms=3.6, zorder=3)
ax.axvline(pm, color='black', ls='--', lw=0.7); ax.text(pm - 0.01, -0.9, 'pass mark', fontsize=6.3, ha='right', va='center')
bx.axvline(0.90, color='black', ls='--', lw=0.7); bx.text(0.89, -0.9, 'stated 90%', fontsize=6.3, ha='right', va='center')
ax.set_yticks(list(y) + [yp]); ax.set_yticklabels(lab + ['All test regions'])
ax.get_yticklabels()[-1].set_fontweight('bold')
ax.set_ylim(-1.3, yp + 0.7); ax.set_xlim(0, 1); bx.set_xlim(0, 1.0)
ax.set_xlabel('Agreement with hand labels (IoU)'); bx.set_xlabel('Confident water calls that are water')
for a in (ax, bx):
    a.spines[['top', 'right']].set_visible(False); a.grid(axis='x', color='#e5e7eb', lw=0.5); a.set_axisbelow(True); a.tick_params(length=2)
ax.plot([], [], 'o', color=GREEN, ms=4, label='U-Net, meets pass mark'); ax.plot([], [], 'o', color=RED, ms=4, label='U-Net, below pass mark')
ax.plot([], [], 's', color=GREY, ms=3.6, label='Thresholding')
ax.legend(loc='lower left', bbox_to_anchor=(-0.02, 1.02), ncol=2, frameon=False, fontsize=6.2, handletextpad=0.3, columnspacing=0.8)
bx.plot([], [], 'o', color=GREEN, ms=4, label='within 5 points of 90%'); bx.plot([], [], 'o', color=RED, ms=4, label='more than 5 points below')
bx.legend(loc='lower left', bbox_to_anchor=(0.0, 1.02), ncol=1, frameon=False, fontsize=6.2, handletextpad=0.3, columnspacing=0.8)
fig.text(0.01, 0.97, 'a', fontsize=9, fontweight='bold', va='top'); fig.text(0.56, 0.97, 'b', fontsize=9, fontweight='bold', va='top')
fig.subplots_adjust(left=0.15, right=0.98, top=0.83, bottom=0.13)
fig.savefig(OUT + '.pdf'); fig.savefig(OUT + '.png', dpi=300); print('saved', OUT)
