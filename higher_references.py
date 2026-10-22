"""Galerkin references for higher solutions in X_odd (odd in x, even in y) at lambda = 0.

Each branch is followed by natural continuation from its bifurcation point mu = j_{m,k}^2 down to
lambda = 0, inside the smallest invariant subspace that contains it:
  odd-m3  lead (3,1,cos), modes cos(m theta) with m = 3 (mod 6)      [D3-type, 6 nodal domains]
  odd-m5  lead (5,1,cos), modes cos(m theta) with m = 5 (mod 10)     [D5-type, 10 nodal domains]
  odd-k2  lead (1,2,cos), all odd m                                   [dipole with a radial node]
Exact L2 normalization as in the notebook (Section 8.1), basis (n_r, m_max) = (14, 21) so that the
m = 15, 21 harmonics of the D3/D5 branches are present. Appends to reference_higher.csv and reports the
relative strong residual and the full-basis Morse index (cosine and sine modes, m <= m_max).
"""
import numpy as np, pandas as pd
from numpy.polynomial.legendre import leggauss
from scipy.special import jv, jn_zeros
from scipy.linalg import solve

N_RAD, M_MAX = 14, 21
QR, QT = 160, 320
LAM = 0.

z, w = leggauss(QR); r = (z+1)/2; wr = w/2
t = 2*np.pi*np.arange(QT)/QT
R, T = np.meshgrid(r, t, indexing='ij'); R, T = R.ravel(), T.ravel()
W = (wr[:, None]*r[:, None]*np.full((1, QT), 2*np.pi/QT)).ravel()
rng = np.random.default_rng(0)
r_test = np.sqrt(rng.random(4000)); t_test = 2*np.pi*rng.random(4000)

def labels_for(keep):
    return [(m, k, kind) for m in range(M_MAX+1) for k in range(1, N_RAD+1)
            for kind in (['radial'] if m == 0 else ['cos', 'sin']) if keep(m, kind)]

def basis(labels, rr, tt):
    cols = []
    for m, k, kind in labels:
        z0 = jn_zeros(m, k)[-1]; f = jv(m, z0*rr)/np.sqrt((2*np.pi if m == 0 else np.pi)*jv(m+1, z0)**2/2)
        cols.append(f*np.cos(m*tt) if kind == 'cos' else f*np.sin(m*tt) if kind == 'sin' else f)
    return np.column_stack(cols)

def system(labels):
    B = basis(labels, R, T); mu = np.array([jn_zeros(m, k)[-1]**2 for m, k, _ in labels])
    def res(a, lam): u = B@a; return (mu-lam)*a - B.T@(W*u**3)
    def jac(a, lam): u = B@a; return np.diag(mu-lam) - 3*B.T@((W*u**2)[:, None]*B)
    return B, mu, res, jac

def newton(res, jac, a, lam, tol=1e-10):
    for _ in range(60):
        g = res(a, lam); err = np.linalg.norm(g)
        if err < tol: return a, True
        d = solve(jac(a, lam), g, assume_a='sym'); s = 1.
        while s > 1e-8 and np.linalg.norm(res(a-s*d, lam)) >= err: s /= 2
        if s <= 1e-8: break
        a = a-s*d
    return a, np.linalg.norm(res(a, lam)) < 1e-8

BRANCHES = {'odd-m3': ((3, 1), lambda m, kind: kind == 'cos' and m % 6 == 3),
            'odd-m5': ((5, 1), lambda m, kind: kind == 'cos' and m % 10 == 5),
            'odd-k2': ((1, 2), lambda m, kind: kind == 'cos' and m % 2 == 1)}

full_labels = labels_for(lambda m, kind: True)
Bf, muf, resf, jacf = system(full_labels)
rows, summary = [], []
for name, ((m0, k0), keep) in BRANCHES.items():
    labels = labels_for(keep); B, mu, res, jac = system(labels)
    lead = labels.index((m0, k0, 'cos')); mu0 = mu[lead]
    a = np.zeros(len(labels)); start = mu0-0.1
    a[lead] = np.sqrt((mu0-start)/np.sum(W*B[:, lead]**4))
    hist = []                                       # accepted (lambda, a) for the secant predictor
    for lam in np.linspace(start, LAM, 120):
        if len(hist) >= 2:
            pred = a+(lam-hist[-1][0])*(hist[-1][1]-hist[-2][1])/(hist[-1][0]-hist[-2][0])
        else:                                       # amplitude law A ~ sqrt(mu - lambda) near bifurcation
            pred = a*np.sqrt((mu0-lam)/(mu0-(hist[-1][0] if hist else start)))
        a, ok = newton(res, jac, pred, lam)
        if not ok or abs(a[lead]) < 1e-6:
            raise RuntimeError(f'{name}: continuation failed at lambda={lam:.3f}')
        a = np.sign(a[lead])*a
        hist.append((lam, a.copy()))
    Bt = basis(labels, r_test, t_test); u = Bt@a; lap = -Bt@(mu*a)
    rel = np.sqrt(np.mean((lap+LAM*u+u**3)**2))/np.sqrt(np.mean(lap**2))
    pos = dict(zip(labels, a)); af = np.array([pos.get(l, 0.) for l in full_labels])
    hv = np.linalg.eigvalsh(jacf(af, LAM)); tol = 1e-6*np.max(np.abs(hv))
    summary.append(dict(branch=name, bifurcation=mu0, L2=np.linalg.norm(a), u_max=np.abs(B@a).max(),
                        strong_relative=rel, full_residual=np.linalg.norm(resf(af, LAM)),
                        morse_index=int(np.sum(hv < -tol)), near_zero=int(np.sum(np.abs(hv) <= tol))))
    rows += [dict(branch=name, lam=LAM, m=m, k=k, kind=kind, coef=c) for (m, k, kind), c in zip(labels, a)]

print(pd.DataFrame(summary).to_string(float_format='%.4g'))
pd.DataFrame(rows).to_csv('reference_higher.csv', index=False)
print('saved reference_higher.csv')
