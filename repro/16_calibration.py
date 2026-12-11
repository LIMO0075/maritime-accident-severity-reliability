"""Calibration of the facts-only models: calibration-in-the-large, observed/expected, slope (95% bootstrap intervals),
Brier versus a constant prediction (training base rate), and a reliability plot (S2 primary, S4 sensitivity)."""
from common import *
import pickle, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
P = pickle.load(open(os.path.join(DATA, 'ladder_preds.pkl'), 'rb'))
ca = pd.read_pickle(os.path.join(DATA, 'canada.pkl')); ca = ca[ca.yr >= 2014]; uk = pd.read_pickle(os.path.join(DATA, 'uk.pkl')); uk = uk[uk.commercial]
trmean = {'Canada': ca.y_main[ca.yr <= 2021].mean(), 'UK commercial': uk.y_vs[uk.Year_Reported <= 2023].mean()}
keys = [('Canada', 'Canada', 'y_main', 'S2 (primary)'), ('Canada', 'Canada, S4 base (draft rung 1)', 'y_main', 'S4 (sensitivity)'),
        ('UK commercial', 'UK commercial', 'y_vs', 'S2 (primary)'), ('UK commercial', 'UK commercial, S4 base (draft rung 1)', 'y_vs', 'S4 (sensitivity)')]
rows = []; rng = np.random.default_rng(3)
for ds, key, lab, setname in keys:
    for kind in ['LR', 'GB']:
        y, p = P[(key, lab, '1 facts at report time', kind)]
        bs = []
        for _ in range(N_BOOT):
            i = rng.integers(0, len(y), len(y))
            if y[i].sum() > 1: bs.append((cal_slope(y[i], p[i]), citl(y[i], p[i])))
        bs = np.array(bs); bc = brier_score_loss(y, np.full(len(y), trmean[ds])); b = brier_score_loss(y, p)
        rows.append(dict(dataset=ds, set=setname, model=kind, n_test=len(y), n_severe=int(y.sum()), observed_rate=round(y.mean(), 4), mean_predicted=round(p.mean(), 4),
                         obs_over_exp=round(y.mean() / p.mean(), 2), citl=round(citl(y, p), 2), citl_lo=round(np.percentile(bs[:, 1], 2.5), 2), citl_hi=round(np.percentile(bs[:, 1], 97.5), 2),
                         cal_slope=round(cal_slope(y, p), 2), slope_lo=round(np.percentile(bs[:, 0], 2.5), 2), slope_hi=round(np.percentile(bs[:, 0], 97.5), 2),
                         Brier=round(b, 4), Brier_constant=round(bc, 4), Brier_skill=round(1 - b / bc, 3)))
t = pd.DataFrame(rows); save(t, 'table_calibration.csv'); pd.set_option('display.width', 250); print(t.to_string(index=False))
# reliability plot: fifths of predicted risk, observed share with Wilson 95% intervals
B, A, MUT, GRID, INK = '#2a78d6', '#1baf7a', '#52514e', '#e6e5e0', '#0b0b0b'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.edgecolor': GRID, 'axes.labelcolor': MUT, 'xtick.color': MUT, 'ytick.color': MUT, 'axes.spines.top': False, 'axes.spines.right': False})
def wilson(k, n, z=1.96):
    ph = k / n; d = 1 + z * z / n; c = (ph + z * z / (2 * n)) / d; h = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / d; return c - h, c + h
fig, axs = plt.subplots(1, 2, figsize=(10.4, 4.6))
for ax, (ds, key2, lab, col, title) in zip(axs, [('Canada', 'Canada', 'y_main', B, 'Canada (TSB)'), ('UK commercial', 'UK commercial', 'y_vs', A, 'UK (MAIB, commercial)')]):
    mx = 0
    for key, ls, mk, name in [(key2, '-', 'o', 'F2 (primary)'), (key2 + ', S4 base (draft rung 1)', '--', 's', 'F4 (sensitivity)')]:
        y, p = P[(key, lab, '1 facts at report time', 'LR')]; o = np.argsort(p); bins = np.array_split(o, 5)
        xs = [p[i].mean() for i in bins]; ys = [y[i].mean() for i in bins]; lo, hi = zip(*[wilson(y[i].sum(), len(i)) for i in bins])
        ax.plot(xs, ys, ls, marker=mk, color=col, lw=2 if ls == '-' else 1.4, ms=6, mec='#fcfcfb', mew=1.5, label=name, alpha=1 if ls == '-' else .7)
        if ls == '-': ax.vlines(xs, lo, hi, color=col, lw=1)
        mx = max(mx, max(xs), max(hi))
    lim = mx * 1.08; ax.plot([0, lim], [0, lim], color=MUT, lw=1, ls=(0, (3, 3))); ax.set_xlim(0, lim); ax.set_ylim(0, lim)
    ax.set_xlabel('Mean predicted risk (fifths of test cases)'); ax.set_ylabel('Observed share severe'); ax.grid(color=GRID, lw=.8); ax.set_axisbelow(True)
    ax.set_title(title, loc='left', color=INK, fontsize=10.5); ax.legend(frameon=False, fontsize=8.5, loc='upper left')
fig.suptitle('Facts-only models: calibration on later cases (vertical bars: 95% interval of observed share, F2)', x=.01, ha='left', fontsize=11, color=INK)
fig.tight_layout(); fig.savefig(os.path.join(FIG, 'fig4_calibration.png'), dpi=200); print('fig4 saved')
