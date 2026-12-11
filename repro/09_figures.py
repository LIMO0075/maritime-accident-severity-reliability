"""Figures 2-6 built only from files in results/ and data/."""
from common import *
import pickle, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
B, O, A = '#2a78d6', '#eb6834', '#1baf7a'; INK = '#0b0b0b'; MUT = '#52514e'; GRID = '#e6e5e0'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.edgecolor': GRID, 'axes.labelcolor': MUT, 'xtick.color': MUT, 'ytick.color': MUT, 'axes.spines.top': False, 'axes.spines.right': False})
R = lambda f: pd.read_csv(os.path.join(RES, f))
L = R('table2_ladder_all.csv'); K = R('table_korkmaz.csv')
def lad(ds, lab, pos):
    x = L[(L.dataset == ds) & (L.label == lab) & (L.model == 'LR')]; return [(p, r.AUROC, r.AUROC_lo, r.AUROC_hi) for p, (_, r) in zip(pos, x.iterrows())]
ca = lad('Canada', 'y_main', [0, 1, 3]); uk = lad('UK commercial', 'y_vs', [0, 1, 2, 3])
ko = [(i, r.AUROC) for i, (_, r) in enumerate(K[(K.model == 'Bag') & (K.scheme == '10x10 CV') & (~K.rung.str.startswith('1s'))].iterrows())]
fig, ax = plt.subplots(figsize=(7.2, 4.4)); ax.axhline(.5, color=GRID, lw=1); ax.text(3.08, .505, 'coin flip', color=MUT, fontsize=8, va='bottom', ha='right')
def pl(d, c, name, off):
    xs = [t[0] + off for t in d]; ys = [t[1] for t in d]
    ax.plot(xs, ys, '-', color=c, lw=2, zorder=2); ax.plot(xs, ys, 'o', color=c, ms=7, mec='#fcfcfb', mew=2, zorder=3)
    if len(d[0]) > 2: ax.vlines(xs, [t[2] for t in d], [t[3] for t in d], color=c, lw=1.2, zorder=1)
    ax.text(xs[-1] + .08, ys[-1], name, color=INK, fontsize=9, va='center')
pl(ca, B, 'Canada (TSB)', -.06); pl(uk, A, 'UK (MAIB, commercial)', 0); pl(ko, O, 'Published-study dataset\n(223 cases)', .06)
ax.set_xticks(range(4)); ax.set_xticklabels(['1 Facts known\nat report time', '2 + Accident\ntype', '3 + Damage / sank /\ninvestigation findings', '4 + Deaths, injuries,\npollution'], fontsize=8.5)
ax.set_ylim(.45, 1.03); ax.set_xlim(-.3, 4.45); ax.set_ylabel('AUROC on later / held-out cases'); ax.grid(axis='y', color=GRID, lw=.8); ax.set_axisbelow(True)
ax.set_title('Performance rises as the model is allowed to see more of the outcome', loc='left', color=INK, fontsize=11, pad=12)
fig.text(.01, .01, 'Rung 1 = vessel characteristics + date and location (F2). Canada, UK: logistic regression, time-split test, 95% bootstrap interval.\nPublished-study dataset (223 cases): bagged trees, repeated 10-fold CV. Canada has no rung 3; its rung 4 adds all consequence fields.', fontsize=7.5, color=MUT, va='bottom')
fig.tight_layout(rect=(0, .07, 1, 1)); fig.savefig(os.path.join(FIG, 'fig2_ladder.png'), dpi=200); plt.close()
T = R('table3_oversampling.csv'); order = ['223-case table, all inputs', '223-case table, facts only', 'UK commercial, facts only', 'Canada, facts only']
T = T.set_index('dataset').loc[order]
fig, ax = plt.subplots(figsize=(7.2, 4.4)); w = .26
for i, (col, lab, cc) in enumerate([('leaky_CV_AUROC', 'Oversample, then cross-validate (leaky)', O), ('inside_folds_CV_AUROC', 'Oversample inside each fold (honest)', B), ('heldout_AUROC', 'Untouched held-out test', A)]):
    xs = np.arange(4) + (i - 1) * (w + .03); ax.bar(xs, T[col], w, color=cc, label=lab, zorder=2)
    for xx, yy in zip(xs, T[col]): ax.text(xx, yy + .012, f'{yy:.2f}', ha='center', fontsize=7.5, color=INK)
ax.axhline(.5, color=MUT, lw=1, ls=(0, (3, 3)), zorder=1); ax.set_xticks(range(4)); ax.set_xticklabels(['Published-study\ndataset (223 cases),\nall inputs', 'Published-study\ndataset (223 cases),\nfacts only', 'UK MAIB\ncommercial,\nfacts only', 'Canada TSB,\nfacts only'], fontsize=8.5)
ax.set_ylim(.4, 1.1); ax.set_ylabel('AUROC'); ax.grid(axis='y', color=GRID, lw=.8); ax.set_axisbelow(True); ax.legend(frameon=False, fontsize=8, loc='upper center', bbox_to_anchor=(.5, -.2))
ax.set_title('Oversampling before cross-validation inflates the score', loc='left', color=INK, fontsize=11, pad=12); fig.tight_layout(); fig.savefig(os.path.join(FIG, 'fig3_oversampling.png'), dpi=200); plt.close()
P = pickle.load(open(os.path.join(DATA, 'ladder_preds.pkl'), 'rb'))
fig, ax = plt.subplots(figsize=(5.6, 4.8)); lim = .07
for key, c, n in [(('Canada', 'y_main', '1 facts at report time', 'LR'), B, 'Canada (TSB)'), (('UK commercial', 'y_vs', '1 facts at report time', 'LR'), A, 'UK (MAIB, commercial)')]:
    y, p = P[key]; o = np.argsort(p); b = np.array_split(o, 5); ax.plot([p[i].mean() for i in b], [y[i].mean() for i in b], '-o', color=c, lw=2, ms=7, mec='#fcfcfb', mew=2, label=n)
ax.plot([0, lim], [0, lim], color=MUT, lw=1, ls=(0, (3, 3))); ax.text(lim * .98, lim * .9, 'perfect\ncalibration', fontsize=8, color=MUT, ha='right')
ax.set_xlim(0, lim); ax.set_ylim(0, lim); ax.set_xlabel('Predicted probability of severe (mean per fifth of cases)'); ax.set_ylabel('Observed share severe')
ax.grid(color=GRID, lw=.8); ax.set_axisbelow(True); ax.legend(frameon=False, fontsize=9, loc='upper left'); ax.set_title('Facts-only models: calibration on later cases', loc='left', color=INK, fontsize=11, pad=10)
fig.tight_layout(); fig.savefig(os.path.join(FIG, 'fig4_calibration.png'), dpi=200); plt.close()
M = R('table5_transfer_matched.csv'); v = 'T-S2 (primary) common label, same vessel groups, vessel + basic occurrence'
g = lambda d, e: M[(M.version == v) & (M.model == 'LR') & (M.direction == d) & (M.experiment.str.startswith(e))].iloc[0]
bars = [g('UK -> Canada', 'local'), g('UK -> Canada', 'external ('), g('Canada -> UK', 'local'), g('Canada -> UK', 'external (')]
fig, ax = plt.subplots(figsize=(6.6, 4.4)); cols = [B, O, A, O]
for i, r in enumerate(bars):
    ax.bar(i, r.AUROC, .55, color=cols[i], zorder=2); ax.vlines(i, r.AUROC_lo, r.AUROC_hi, color=INK, lw=1.2, zorder=3); ax.text(i, r.AUROC_hi + .012, f'{r.AUROC:.2f}', ha='center', fontsize=8.5, color=INK)
ax.axhline(.5, color=MUT, lw=1, ls=(0, (3, 3))); ax.text(3.45, .505, 'coin flip', fontsize=8, color=MUT, ha='right', va='bottom')
ax.set_xticks(range(4)); ax.set_xticklabels(['Canada model\n(local)', 'UK model\n(transferred)', 'UK model\n(local)', 'Canada model\n(transferred)'], fontsize=8.5)
ax.set_ylim(.4, .95); ax.set_ylabel('AUROC (shared variables only)'); ax.grid(axis='y', color=GRID, lw=.8); ax.set_axisbelow(True)
ax.text(0.5, .93, 'Tested on Canada 2022+', ha='center', fontsize=8.5, color=MUT); ax.text(2.5, .93, 'Tested on UK 2024+', ha='center', fontsize=8.5, color=MUT); ax.axvline(1.5, color=GRID, lw=1)
ax.set_title('Transferred models rank worse than local models on the same records', loc='left', color=INK, fontsize=11, pad=10)
fig.text(.01, .01, 'Same destination test records for local and transferred models. Logistic regression; severe = death or total loss;\nfishing, cargo, passenger and service vessels; 8 shared vessel and occurrence variables (T-F2); 95% bootstrap intervals.', fontsize=7.5, color=MUT)
fig.tight_layout(rect=(0, .07, 1, 1)); fig.savefig(os.path.join(FIG, 'fig5_transfer.png'), dpi=200); plt.close()
D = R('decision_curve.csv'); Cf = R('conformal.csv')
fig, ax = plt.subplots(1, 3, figsize=(13, 3.9))
for i, (k, col, title) in enumerate([('Canada', B, 'Canada TSB'), ('UK', O, 'UK MAIB (commercial)')]):
    x = D[D.dataset == k]; a = ax[i]; prev = Cf[Cf.dataset == k].iloc[0]
    a.plot(x.threshold * 100, x.net_benefit_model, color=col, lw=2, label='Facts-only model'); a.plot(x.threshold * 100, x.net_benefit_treat_all, color='#777', ls='--', label='Treat everyone as severe'); a.axhline(0, color='k', lw=.8, label='Treat no one')
    a.set_ylim(-0.005, x.net_benefit_model.max() * 1.15); a.set_xlabel('Risk threshold (%)'); a.set_ylabel('Net benefit'); a.set_title(f'{title} — test base rate {prev.test_severe / prev.n_test:.1%}', fontsize=10)
    if i == 0: a.legend(frameon=False, fontsize=8)
a = ax[2]; xx = np.arange(len(Cf)); w = .2
for j, (cn, cc, lab) in enumerate([('share_not-severe_only', '#9aa5b1', 'Set = not-severe only'), ('share_both', A, 'Set = both'), ('share_severe_only', O, 'Set = severe only')]):
    a.bar(xx + (j - 1) * w * 1.1, Cf[cn], w, color=cc, label=lab)
a.set_xticks(xx); a.set_xticklabels(Cf.dataset); a.set_ylabel('Share of test reports'); a.set_ylim(0, .95); a.set_title('Conformal sets (90% per-class coverage)', fontsize=10); a.legend(frameon=False, fontsize=8, loc='upper left')
plt.tight_layout(); plt.savefig(os.path.join(FIG, 'fig6_dca_conformal.png'), dpi=200); plt.close(); print('figures done')
