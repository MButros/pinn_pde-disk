"""Morse indices of the reference solutions restricted to X_odd (cos(m theta), m odd) at lambda = 0.

Within X_odd the Hessian of E has 1 negative eigenvalue at u_sc, 2 at odd-m3, 3 at odd-k2 and 4 at
odd-m5. This ordering motivates the minimax ladder in rd2_newton.py: Nehari (level 1) finds u_sc,
the peak selection on span{u_sc, v} (minimax1) targets index-2 solutions such as odd-m3, and
span{u_sc, u_m3, v} (minimax2) targets index-3 solutions such as odd-k2.

Reads reference_coefficients.csv (notebook Section 8.2) and reference_higher.csv
(higher_references.py). Usage:  python morse_odd.py
"""
import sys
import numpy as np, pandas as pd
from numpy.polynomial.legendre import leggauss
from scipy.special import jn_zeros
sys.argv = sys.argv[:1]                     # rd2_unanchored parses sys.argv at import
import rd2_unanchored as R

N_RAD, M_MAX, LAM = 12, 15, 0.
z, w = leggauss(128); r = (z+1)/2; wr = w/2
t = 2*np.pi*np.arange(256)/256
RR, TT = np.meshgrid(r, t, indexing='ij')
W = (wr[:, None]*r[:, None]*np.full((1, 256), 2*np.pi/256)).ravel()
labels = [(m, k, 'cos') for m in range(1, M_MAX+1, 2) for k in range(1, N_RAD+1)]
B = np.column_stack([R.fb_eval([l], [1.], RR, TT).ravel() for l in labels])
mu = np.array([jn_zeros(m, k)[-1]**2 for m, k, _ in labels])

def morse_odd(lab, coef):
    u = R.fb_eval(lab, coef, RR, TT).ravel()
    hv = np.linalg.eigvalsh(np.diag(mu-LAM) - 3*B.T@((W*u**2)[:, None]*B))
    return int((hv < -1e-6*np.abs(hv).max()).sum()), np.sort(hv)[:5]

ref = pd.concat([pd.read_csv('reference_coefficients.csv'), pd.read_csv('reference_higher.csv')])
ref = ref[np.isclose(ref.lam, LAM) & (ref.branch != 'radial')]
rows = []
for name, g in ref.groupby('branch'):
    idx, low = morse_odd(list(zip(g.m, g.k, g.kind)), g.coef.values)
    rows.append(dict(branch={'angular': 'sign-changing'}.get(name, name), morse_index_odd=idx,
                     lowest_eigenvalues=np.round(low, 2).tolist()))
print(pd.DataFrame(rows).sort_values('morse_index_odd').to_string(index=False))
