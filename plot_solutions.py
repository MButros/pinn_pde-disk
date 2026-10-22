"""Paper version of the solution gallery at lambda = 0 (Figure 'fig:new'), drawn from saved coefficients.

Reads reference_coefficients.csv (u_sc), reference_higher.csv (odd-m3, odd-k2) and reference_new.csv
(new-A, new-B). Each panel shows u with its own symmetric colour scale (colour bar), the nodal lines
in black and the unit circle, and is labelled with its name, ||u||_L2, max|u| and the Morse index in
X_odd. The two new solutions are marked as such.

Usage:  python plot_solutions.py        Output: new_solutions.png, new_solutions.pdf
"""
import numpy as np, pandas as pd
from scipy.special import jn_zeros, jv
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

plt.rcParams.update({'font.size': 11})
LAM = 0.
# (file, branch in file, panel title, Morse index in X_odd)
PANELS = [('reference_coefficients.csv', 'angular', r'$u_{\mathrm{sc}}$', 1),
          ('reference_higher.csv', 'odd-m3', r'$D_3$ solution', 2),
          ('reference_higher.csv', 'odd-k2', 'radial-node dipole', 3),
          ('reference_new.csv', 'new-A', 'A (new)', 3),
          ('reference_new.csv', 'new-B', 'B (new)', 2)]

def fb_eval(labels, coefs, rr, tt):
    u = np.zeros_like(rr)
    for (m, k, kind), c in zip(labels, coefs):
        z0 = jn_zeros(m, k)[-1]
        f = jv(m, z0*rr)/np.sqrt((2*np.pi if m == 0 else np.pi)*jv(m+1, z0)**2/2)
        u += c*f*(np.cos(m*tt) if kind == 'cos' else np.sin(m*tt) if kind == 'sin' else 1)
    return u

r = np.linspace(0, 1, 161); t = np.linspace(0, 2*np.pi, 361)
RR, TT = np.meshgrid(r, t, indexing='ij'); X, Y = RR*np.cos(TT), RR*np.sin(TT)
fig, axs = plt.subplots(1, 5, figsize=(15, 3.9))
for i, (ax, (f, br, title, morse)) in enumerate(zip(axs, PANELS)):
    g = pd.read_csv(f); g = g[(g.branch == br) & np.isclose(g.lam, LAM)]
    u = fb_eval(list(zip(g.m, g.k, g.kind)), g.coef.values, RR, TT)
    v = np.abs(u).max(); L2 = np.linalg.norm(g.coef.values)    # orthonormal basis: ||u|| = |coefficients|
    cf = ax.contourf(X, Y, u, levels=np.linspace(-v, v, 41), cmap='RdBu_r')
    ax.contour(X, Y, u, levels=[0], colors='k', linewidths=1.0)
    ax.add_patch(plt.Circle((0, 0), 1, fill=False, color='k', lw=1.2))
    ax.set_aspect('equal'); ax.set_xlim(-1.04, 1.04); ax.set_ylim(-1.04, 1.04); ax.axis('off')
    ax.set_title(f'({"abcde"[i]}) {title}', fontsize=12, weight='bold' if 'new' in title else 'normal')
    ax.text(0, -1.17, rf'$\|u\|_{{L^2}}={L2:.3f}$,  $\max|u|={v:.2f}$' + '\n' + rf'Morse index in $X_{{\mathrm{{odd}}}}$: {morse}',
            ha='center', va='top', fontsize=10)
    cb = fig.colorbar(cf, ax=ax, fraction=0.046, pad=0.02, ticks=[-v, 0, v], shrink=0.8)
    cb.ax.set_yticklabels([f'{-v:.1f}', '0', f'{v:.1f}']); cb.ax.tick_params(labelsize=9)
plt.tight_layout(w_pad=1.0)
plt.savefig('new_solutions.png', dpi=200, bbox_inches='tight'); plt.savefig('new_solutions.pdf', bbox_inches='tight')
print('saved new_solutions.png, new_solutions.pdf')
