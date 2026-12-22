"""Full-space Hessian spectrum along the A–B branch (and the primary X_odd branches for comparison).

Solutions in X_odd are odd in x and even in y, so u^2 contains only cos(2j theta) and the Hessian
H = diag(mu - lambda) - 3 int u^2 phi_i phi_j is block diagonal over four parity classes:
    CO  cos(m theta), m odd   (= X_odd)          CE  cos(m theta), m even (incl. radial)
    SO  sin(m theta), m odd   (contains d/dtheta u, the rotation zero mode)
    SE  sin(m theta), m even, m >= 2
The branch is followed by natural continuation in lambda inside X_odd (basis (14, 21)) from the
lambda = 0 solutions up to just below the fold and down to lambda = -20. At each point the negative
eigenvalues of each block are counted (the rotation zero mode in SO is reported separately). A
change of count in CE, SO or SE away from the fold is a symmetry-breaking bifurcation, i.e. a
connection of the branch to solutions outside X_odd in the full space.

Each event is refined as the root of the crossing eigenvalue.
Usage:    python full_space_spectrum.py [n_rad=14] [m_max=21]
Outputs:  full_space_spectrum.csv, full_space_events.csv (basis (14, 21), used for the figures), or
          full_space_spectrum_<n_rad>_<m_max>.csv, full_space_events_<n_rad>_<m_max>.csv otherwise.
The branch points move with the basis: lambda* on the A side is -1.6856 in (14, 21), -1.7912 in
(20, 29) and -1.7957 in (26, 37); on the B side 12.2020, 12.2010, 12.2010; on the D3 branch
-2.8407, -2.8589, -2.8596. The per-block negative counts do not change.
"""
import sys
import numpy as np, pandas as pd
from numpy.polynomial.legendre import leggauss
from scipy.special import jn_zeros
from scipy.linalg import solve
ARGS = dict(a.split('=', 1) for a in sys.argv[1:] if '=' in a); sys.argv = sys.argv[:1]
import rd2_unanchored as R

N_RAD, M_MAX = int(ARGS.get('n_rad', 14)), int(ARGS.get('m_max', 21))
QR, QT = 160, 320                             # exact in theta for the quartic integrals up to m_max = 79
SUFFIX = '' if (N_RAD, M_MAX) == (14, 21) else f'_{N_RAD}_{M_MAX}'
_z, _w = leggauss(QR); _r = (_z+1)/2; _wr = _w/2; _t = 2*np.pi*np.arange(QT)/QT
RQ, TQ = [a.ravel() for a in np.meshgrid(_r, _t, indexing='ij')]
WQ = (_wr[:, None]*_r[:, None]*np.full((1, QT), 2*np.pi/QT)).ravel()
BLOCKS = {'CO': lambda m, kind: kind == 'cos' and m % 2 == 1,
          'CE': lambda m, kind: (kind == 'cos' and m % 2 == 0) or kind == 'radial',
          'SO': lambda m, kind: kind == 'sin' and m % 2 == 1,
          'SE': lambda m, kind: kind == 'sin' and m % 2 == 0}
ALL = [(m, k, kind) for m in range(M_MAX+1) for k in range(1, N_RAD+1)
       for kind in (['radial'] if m == 0 else ['cos', 'sin'])]
blk = {b: [l for l in ALL if f(l[0], l[2])] for b, f in BLOCKS.items()}
Bm = {b: np.column_stack([R.fb_eval([l], [1.], RQ, TQ) for l in L]) for b, L in blk.items()}
MU = {b: np.array([jn_zeros(m, k)[-1]**2 for m, k, _ in L]) for b, L in blk.items()}
B, mu = Bm['CO'], MU['CO']

def res(a, lam): u = B@a; return (mu-lam)*a - B.T@(WQ*u**3)
def jac(a, lam): u = B@a; return np.diag(mu-lam) - 3*B.T@((WQ*u**2)[:, None]*B)
def newton(a, lam):
    for _ in range(40):
        g = res(a, lam); e = np.linalg.norm(g)
        if e < 1e-10: return a, True
        d = solve(jac(a, lam), g, assume_a='sym'); s = 1.
        while s > 1e-8 and np.linalg.norm(res(a-s*d, lam)) >= e: s /= 2
        if s <= 1e-8: break
        a = a-s*d
    return a, np.linalg.norm(res(a, lam)) < 1e-8

def spectrum(a, lam):
    u2 = (B@a)**2; out = {}
    for b in BLOCKS:
        H = np.diag(MU[b]-lam) - 3*Bm[b].T@((WQ*u2)[:, None]*Bm[b])
        hv = np.linalg.eigvalsh(H); tol = 1e-6*np.abs(hv).max()
        out[f'{b}_neg'] = int((hv < -tol).sum()); out[f'{b}_zero'] = int((np.abs(hv) <= tol).sum())
        nz = hv[np.abs(hv) > tol]
        out[f'{b}_min_abs'] = float(np.min(np.abs(nz)))
    return out

def start(name):
    for f, br in (('reference_new.csv', name), ('reference_higher.csv', name), ('reference_coefficients.csv', 'angular')):
        g = pd.read_csv(f); g = g[(g.branch == br) & np.isclose(g.lam, 0.)]
        if len(g): c = dict(zip(zip(g.m, g.k, g.kind), g.coef)); return np.array([c.get(l, 0.) for l in blk['CO']])
    raise KeyError(name)

if __name__ == '__main__':
    rows = []
    paths = {'new-A': np.r_[np.arange(0, 18.41, 0.4), np.arange(-1, -20.1, -1)],
             'new-B': np.r_[np.arange(0, 18.41, 0.4), np.arange(-1, -20.1, -1)],
             'odd-m3': np.r_[np.arange(0, -20.1, -2)], 'u_sc': np.r_[np.arange(0, -20.1, -2)]}
    for name, lams in paths.items():
        a0, _ = newton(start(name if name != 'u_sc' else 'angular'), 0.); a = a0
        for lam in lams:
            if lam == 0 or (lam < 0 and lams[list(lams).index(lam)-1] >= 0): a = a0
            a, ok = newton(a, lam)
            if not ok: print(f'{name}: Newton failed at lambda={lam:.2f}'); break
            rows.append(dict(branch=name, lam=float(lam), L2=float(np.linalg.norm(a)), **spectrum(a, lam)))
    df = pd.DataFrame(rows).sort_values(['branch', 'lam'])
    df.to_csv(f'full_space_spectrum{SUFFIX}.csv', index=False)
    pd.set_option('display.width', 250)
    show = df[df.lam.isin([-20., -10., 0., 10.]) | (df.lam > 18.)]
    print(show.to_string(index=False, float_format='%.3g'))
    ev = []
    for name, g in df.groupby('branch'):
        g = g.sort_values('lam')
        for b in BLOCKS:
            c = g[f'{b}_neg'].values
            for i in np.nonzero(np.diff(c))[0]:
                ev.append(dict(branch=name, block=b, lam_between=(g.lam.values[i], g.lam.values[i+1]),
                               neg_before=c[i], neg_after=c[i+1]))
    ev = pd.DataFrame(ev)
    print('\nIndex changes along branches (bifurcations within the block):')
    print(ev.to_string(index=False) if len(ev) else 'none')
    # Refine each event as the root of the crossing eigenvalue itself (Newton along the branch).
    # Earlier versions bisected on the negative count with the tolerance of spectrum(), which locates
    # the point where the crossing eigenvalue equals -1e-6 max|eig| (about -0.005), not zero, and
    # shifted lambda* by up to 0.02. In SO the rotation mode d/dtheta u is projected out first, so
    # the k-th eigenvalue, k = min(neg_before, neg_after), is the one that changes sign.
    from scipy.optimize import brentq
    m_co = np.array([m for m, _, _ in blk['CO']])            # SO has the same (m, k) order as CO
    def crossing(block, lam, a, k):
        u2 = (B@a)**2
        H = np.diag(MU[block]-lam) - 3*Bm[block].T@((WQ*u2)[:, None]*Bm[block])
        if block == 'SO':                                     # d/dtheta cos(m theta) = -m sin(m theta)
            t = -m_co*a; t /= np.linalg.norm(t)
            P = np.linalg.svd(np.eye(len(t))-np.outer(t, t))[0][:, :-1]; H = P.T@H@P
        return np.linalg.eigvalsh(H)[k]
    refined = []
    for _, e in ev.iterrows():
        lo, hi = e.lam_between; a, _ = newton(start(e.branch if e.branch != 'u_sc' else 'angular'), 0.)
        for lam in np.linspace(0, lo, 30)[1:]: a, _ = newton(a, lam)      # continue to lo
        k = int(min(e.neg_before, e.neg_after)); cache = {'a': a}
        def f(lam):
            cache['a'], ok = newton(cache['a'], lam); assert ok; return crossing(e.block, lam, cache['a'], k)
        ls = brentq(f, lo, hi, xtol=1e-12)
        refined.append(dict(branch=e.branch, block=e.block, lam_star=ls,
                            L2=float(np.linalg.norm(cache['a'])), neg_before=e.neg_before, neg_after=e.neg_after))
    ev = pd.DataFrame(refined)
    print(f'\nRefined bifurcation points (basis ({N_RAD}, {M_MAX})):')
    print(ev.to_string(index=False, float_format='%.5g') if len(ev) else 'none')
    ev.to_csv(f'full_space_events{SUFFIX}.csv', index=False)
