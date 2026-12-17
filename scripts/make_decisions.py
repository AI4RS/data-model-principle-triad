"""Region-by-region decisions (decisions_MODEL.csv, used by table_s2.py) and a per-model overview figure:
IoU of the model and thresholding by region with 95% CIs and the 80% pass mark. Usage: make_decisions.py OUT MODEL FIGSTEM"""
import sys, os, json
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
OUT, MODEL, FIG = sys.argv[1], sys.argv[2], sys.argv[3]
NAME = {'unet': 'U-Net', 'vit': 'ViT', 'pixel': 'Classifier'}[MODEL]
T = pd.read_csv(os.path.join(OUT, f'summary_{MODEL}.csv')); J = json.load(open(os.path.join(OUT, f'summary_{MODEL}.json')))
pm, pmt = J['pass_mark_ml'], J['pass_mark_thr']
overall_clear = J['global_diff_ci'][0] > 0
def decide(r):
    # Benefit case (Environmental Reflexivity): if the overall gain over thresholding is clear, the model is used except
    # where it is clearly worse; otherwise only where it is clearly better. Equitable Representation: maps carry a
    # low-confidence label wherever the method in use falls below its own pass mark. Bolivia has no labelled training images.
    use = (r.diff_hi >= 0) if overall_clear else (r.diff_lo > 0)
    if use: return 'Use ' + (NAME if MODEL != 'pixel' else 'classifier') + ('; low confidence' if r.ml < pm else '')
    if r.country == 'Bolivia': return 'Thresholding; collect labels'
    return 'Thresholding; low confidence' if r.thr < pmt else 'Keep thresholding'
T['decision'] = T.apply(decide, axis=1)
T.to_csv(os.path.join(OUT, f'decisions_{MODEL}.csv'), index=False)
T = pd.concat([T[T.country != 'Bolivia'].sort_values('ml', ascending=False), T[T.country == 'Bolivia']]).reset_index(drop=True)
names = [('Bolivia\n(not in training)' if c == 'Bolivia' else c.replace('-', ' ')) for c in T.country]
GREEN, RED, GREY = '#009E73', '#b42318', '#6b7280'
plt.rcParams.update({'font.size': 7, 'font.family': 'sans-serif', 'axes.linewidth': 0.6})
fig = plt.figure(figsize=(7.2, 3.7))
ax = fig.add_axes([0.14, 0.16, 0.44, 0.70]); bx = fig.add_axes([0.80, 0.16, 0.18, 0.70])
y = np.arange(len(T))[::-1]
for i, r in T.iterrows():
    yy = y[i]; col = GREEN if r.ml >= pm else RED
    ax.plot([r.ml_lo, r.ml_hi], [yy + 0.15] * 2, color=col, lw=1.0)
    ax.plot(r.ml, yy + 0.15, 'o', color=col, ms=4.2, zorder=3)
    ax.plot([r.thr_lo, r.thr_hi], [yy - 0.15] * 2, color=GREY, lw=1.0)
    ax.plot(r.thr, yy - 0.15, 's', mfc='white', mec=GREY, ms=3.8, zorder=3)
    ax.text(1.03, yy, r.decision, va='center', ha='left', fontsize=6.6, transform=ax.get_yaxis_transform(),
            color=(RED if 'low' in r.decision or 'collect' in r.decision else ('#111827' if r.decision.startswith('Use') else GREY)))
ax.axhline(0.5, color='#d1d5db', lw=0.6); bx.axhline(0.5, color='#d1d5db', lw=0.6)
ax.axvline(pm, color='black', ls='--', lw=0.7); ax.text(pm + 0.01, len(T) - 0.35, 'pass mark', fontsize=6.3, va='bottom')
ax.set_yticks(y); ax.set_yticklabels(names); ax.set_xlim(0, 1); ax.set_ylim(-0.7, len(T) - 0.2)
ax.set_xlabel('Flood-map overlap with hand labels (IoU)')
ax.spines[['top', 'right']].set_visible(False)
ax.plot([], [], 'o', color=GREEN, ms=4, label=NAME + ', at or above pass mark'); ax.plot([], [], 'o', color=RED, ms=4, label=NAME + ', below pass mark')
ax.plot([], [], 's', mfc='white', mec=GREY, ms=3.8, label='Thresholding (existing method)')
ax.legend(loc='lower left', bbox_to_anchor=(-0.02, 1.04), ncol=3, frameon=False, fontsize=6.2, handletextpad=0.3, columnspacing=1.0)
fig.text(0.01, 0.97, 'a', fontsize=9, fontweight='bold', va='top')
ax.text(1.03, 1.0, 'Decision', transform=ax.transAxes, fontsize=6.8, fontweight='bold', va='bottom')
d = (T.ml_confident - T.ml).to_numpy()
bx.barh(y, d, color=[RED if v < 0 else GREEN for v in d], height=0.6)
bx.axvline(0, color='black', lw=0.6); bx.set_yticks(y); bx.set_yticklabels([]); bx.set_ylim(-0.7, len(T) - 0.2)
bx.set_xlabel('Change in IoU when only\nconfident pixels are kept'); bx.spines[['top', 'right']].set_visible(False)
fig.text(0.775, 0.97, 'b', fontsize=9, fontweight='bold', va='top')
fig.savefig(FIG + '.pdf'); fig.savefig(FIG + '.png', dpi=200)
print(T[['country', 'ml', 'thr', 'decision']].round(3).to_string(index=False))
