"""Paper version of the X_odd bifurcation diagram, drawn from saved data (no recomputation).

Reads branches_xodd.csv and branch_events_xodd.csv (trace_branches.py) and full_space_events.csv
(full_space_spectrum.py). Branches are labelled directly on the curves; the A-B branch (traced from
both A and B, so stored twice) is drawn once. Panel (a): whole window with the bifurcation
eigenvalues mu_{m,k} marked on the top axis. Panel (b): zoom on the A-B branch with the fold and the
symmetry-breaking bifurcations into the full space.

Usage:  python plot_bifurcation.py        Output: bifurcation_xodd.png, bifurcation_xodd.pdf
"""
import numpy as np, pandas as pd
from scipy.special import jn_zeros
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

plt.rcParams.update({'font.size': 11, 'axes.labelsize': 12, 'legend.fontsize': 10})
df = pd.read_csv('branches_xodd.csv')
ev = pd.read_csv('branch_events_xodd.csv')
fs = pd.read_csv('full_space_events.csv')

STYLE = {'u_sc':   dict(color='#8c564b', lw=1.8, label=r'$u_{sc}$'),
         'odd-m3': dict(color='#d62728', lw=1.8, label='D3 (odd-m3)'),
         'odd-k2': dict(color='#2ca02c', lw=1.8, ls='--', label='radial-node dipole (odd-k2)'),
         'odd-m5': dict(color='#9467bd', lw=1.8, label='odd-m5'),
         'new-A':  dict(color='k', lw=2.4, label='A–B branch')}
MU = {r'$\mu_{1,1}$': jn_zeros(1, 1)[-1]**2, r'$\mu_{3,1}$': jn_zeros(3, 1)[-1]**2,
      r'$\mu_{1,2}$': jn_zeros(1, 2)[-1]**2, r'$\mu_{5,1}$': jn_zeros(5, 1)[-1]**2}

def branch(name):
    # join the two continuation directions into one ordered curve
    lo = df[(df.branch == name) & (df.direction == -1)].sort_values('step', ascending=False)
    hi = df[(df.branch == name) & (df.direction == 1)].sort_values('step')
    if name == 'new-A':            # direction +1 from A passes the fold and returns along the B side
        return hi.lam.values, hi.L2.values, lo.lam.values, lo.L2.values
    g = pd.concat([lo, hi]); return g.lam.values, g.L2.values, None, None

def at0(name):
    g = df[(df.branch == name) & np.isclose(df.lam, 0)]; return float(g.L2.iloc[0])

fold = ev[ev.kind == 'fold'].iloc[0]
bp = ev[ev.kind == 'branch point']
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 5.2), gridspec_kw=dict(width_ratios=[1.35, 1]))

for ax in (a1, a2):
    for name, st in STYLE.items():
        x, y, x2, y2 = branch(name)
        ax.plot(x, y, **st)
        if x2 is not None: ax.plot(x2, y2, **{k: v for k, v in st.items() if k != 'label'})
    ax.axvline(0, color='0.6', ls=':', lw=0.8, zorder=0)
    ax.plot(fold.lam, fold.L2, 's', ms=8, mfc='w', mec='k', mew=1.5, zorder=5)
    for s, n in (('A', 'new-A'), ('B', 'new-B')):
        ax.plot(0, at0(n), 'o', ms=7, color='k', zorder=6)
    ax.plot(fs.lam_star, fs.L2, '^', ms=8, mfc='w', mec='#1f77b4', mew=1.6, zorder=6)
    ax.set_xlabel(r'$\lambda$'); ax.set_ylabel(r'$\|u\|_{L^2}$'); ax.grid(alpha=0.25)

# (a) whole window
a1.set_xlim(-20, 82); a1.set_ylim(-0.2, 9.6)
for _, b in bp.iterrows(): a1.plot(b.lam, b.L2, 'o', ms=7, mfc='w', mec='k', mew=1.5, zorder=5)
for lab, m in MU.items(): a1.axvline(m, color='0.8', lw=0.7, zorder=0)
top = a1.secondary_xaxis('top'); top.set_xticks(list(MU.values())); top.set_xticklabels(list(MU.keys()))
for name, (x, y, ha) in {'u_sc': (6, 2.2, 'right'), 'odd-m3': (31, 3.7, 'left'),
                          'odd-k2': (44, 2.9, 'left'), 'odd-m5': (62, 5.6, 'left')}.items():
    a1.annotate(STYLE[name]['label'].split(' (')[0], (x, y), color=STYLE[name]['color'], ha=ha, fontsize=11)
a1.annotate('A–B branch', (-18.5, 5.2), fontsize=11)
a1.annotate('fold', (fold.lam, fold.L2), (24, 5.9), fontsize=10, arrowprops=dict(arrowstyle='-', lw=0.7))
a1.annotate('branch point', (bp.lam.iloc[0], bp.L2.iloc[0]), (-6, 9.25), fontsize=10,
            arrowprops=dict(arrowstyle='-', lw=0.7))
a1.set_title(r'(a) Branches in $X_{\mathrm{odd}}$', loc='left')
a1.plot([-5, 20, 20, -5, -5], [4.6, 4.6, 7.4, 7.4, 4.6], color='0.4', lw=0.8, ls='--')

# (b) zoom on the A-B branch
a2.set_xlim(-5, 20.5); a2.set_ylim(4.6, 7.4)
a2.annotate('A', (0, at0('new-A')), (-2.6, 7.05), fontsize=13, weight='bold',
            arrowprops=dict(arrowstyle='-', lw=0.7))
a2.annotate('B', (0, at0('new-B')), (-2.2, 5.15), fontsize=13, weight='bold',
            arrowprops=dict(arrowstyle='-', lw=0.7))
a2.annotate(r'fold $\lambda^*\approx18.54$', (fold.lam, fold.L2), (12.5, 4.72), fontsize=10,
            ha='center', arrowprops=dict(arrowstyle='-', lw=0.7))
off = {'new-A': (3, 7.2), 'new-B': (9.5, 5.55), 'odd-m3': (-4.6, 6.1)}
for _, e in fs.iterrows():
    a2.annotate(rf'$\lambda\approx{e.lam_star:.2f}$', (e.lam_star, e.L2), off[e.branch], fontsize=9.5,
                color='#1f77b4', arrowprops=dict(arrowstyle='-', lw=0.7, color='#1f77b4'))
a2.set_title('(b) Zoom: A–B branch', loc='left')

h = [plt.Line2D([], [], **STYLE[n]) for n in STYLE]
h += [plt.Line2D([], [], ls='', marker='s', ms=8, mfc='w', mec='k', mew=1.5, label=r'fold (in $X_{\mathrm{odd}}$)'),
      plt.Line2D([], [], ls='', marker='o', ms=7, mfc='w', mec='k', mew=1.5, label=r'branch point (in $X_{\mathrm{odd}}$)'),
      plt.Line2D([], [], ls='', marker='^', ms=8, mfc='w', mec='#1f77b4', mew=1.6, label='symmetry-breaking (full space)')]
fig.legend(handles=h, loc='lower center', ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.01))
plt.tight_layout(rect=(0, 0.1, 1, 1))
plt.savefig('bifurcation_xodd.png', dpi=200); plt.savefig('bifurcation_xodd.pdf')
print('saved bifurcation_xodd.png, bifurcation_xodd.pdf')
