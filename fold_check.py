"""Locate the fold (saddle-node) joining new-A and new-B on a larger X_odd basis.

Natural continuation upward in lambda from new-A and from new-B at lambda = 0 on the basis
(n_r, m_max) = (18, 27) (confirm_new_solutions.setup) until Newton fails; the fold lambda* lies
between the last converged values, where the two solutions approach each other. The pseudo-arclength
trace on (14, 21) (trace_branches.py) gives lambda* ~ 18.53.

Usage:  python fold_check.py
"""
import numpy as np, pandas as pd
import confirm_new_solutions as C

labels, B, WQ, mu = C.setup(18, 27)
ref = pd.read_csv('reference_new.csv')
def start(name):
    g = ref[ref.branch == name]; c = dict(zip(zip(g.m, g.k, g.kind), g.coef))
    return np.array([c.get(l, 0.) for l in labels])
C.LAM = 0.
res = lambda a, lam: (mu-lam)*a - B.T@(WQ*(B@a)**3)
jac = lambda a, lam: np.diag(mu-lam) - 3*B.T@((WQ*(B@a)**2)[:, None]*B)
def newton(a, lam):
    for _ in range(40):
        g = res(a, lam); e = np.linalg.norm(g)
        if e < 1e-10: return a, True
        d = np.linalg.solve(jac(a, lam), g); s = 1.
        while s > 1e-8 and np.linalg.norm(res(a-s*d, lam)) >= e: s /= 2
        if s <= 1e-8: break
        a = a-s*d
    return a, np.linalg.norm(res(a, lam)) < 1e-8
last = {}
for name in ('new-A', 'new-B'):
    a, _ = newton(start(name), 0.); lam, step = 0., 1.
    while step > 1e-3:
        b, ok = newton(a, lam+step)
        same = ok and np.linalg.norm(b-a)/np.linalg.norm(a) < 0.1
        if same: a, lam = b, lam+step
        else: step /= 2
    hv = np.linalg.eigvalsh(jac(a, lam))
    last[name] = (lam, a)
    print(f'{name}: last converged lambda = {lam:.4f}, ||u|| = {np.linalg.norm(a):.4f}, '
          f'smallest |eigenvalue| = {np.min(np.abs(hv)):.3f}, Morse = {(hv < 0).sum()}')
(la, aa), (lb, ab) = last['new-A'], last['new-B']
print(f'fold lambda* ~ {max(la, lb):.3f}; distance between the two branches there: '
      f'{np.linalg.norm(aa-ab)/np.linalg.norm(aa):.3f}')
