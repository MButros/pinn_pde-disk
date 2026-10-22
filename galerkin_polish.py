"""Independent check of PINN solutions: Galerkin Newton started from the PINN field.

For each run saved by rd2_newton.py (<tag>_fields.npz + <tag>.csv), project u onto the Fourier–Bessel
basis of X_odd (cos(m theta), m odd, (n_r, m_max) = (14, 21)), run damped Newton on the Galerkin
equations in that subspace, and report whether it converges, how far the converged solution is
from the PINN field (relative L2), its strong residual, its Morse index within X_odd and in the full
basis, and its distance to the known references. A PINN run that Newton polishes to a nearby
Galerkin solution is confirmed as an approximation of a true (discretized) solution.

Usage:  python galerkin_polish.py <tag> [all] [lam=<lambda>]   e.g.  python galerkin_polish.py minimax1_lam0 all
        (default: only resolved runs that match no reference, i.e. label 'other')
"""
import sys, numpy as np, pandas as pd
from numpy.polynomial.legendre import leggauss
from scipy.special import jv, jn_zeros
from scipy.linalg import solve
ARGS = sys.argv[1:]; sys.argv = sys.argv[:1]     # rd2_unanchored parses sys.argv at import
import rd2_unanchored as R

TAG = ARGS[0]; ALL = 'all' in ARGS[1:]
LAM = float(next((a[4:] for a in ARGS[1:] if a.startswith('lam=')), 0.))
N_RAD, M_MAX, QR, QT = 14, 21, 160, 320

z, w = leggauss(QR); r = (z+1)/2; wr = w/2
t = 2*np.pi*np.arange(QT)/QT
RQ, TQ = np.meshgrid(r, t, indexing='ij'); RQ, TQ = RQ.ravel(), TQ.ravel()
WQ = (wr[:, None]*r[:, None]*np.full((1, QT), 2*np.pi/QT)).ravel()
rng = np.random.default_rng(0); r_test = np.sqrt(rng.random(4000)); t_test = 2*np.pi*rng.random(4000)

def labels_for(keep):
    return [(m, k, kind) for m in range(M_MAX+1) for k in range(1, N_RAD+1)
            for kind in (['radial'] if m == 0 else ['cos', 'sin']) if keep(m, kind)]

def basis(labels, rr, tt):
    return np.column_stack([R.fb_eval([l], [1.], rr, tt) for l in labels])

odd = labels_for(lambda m, kind: kind == 'cos' and m % 2 == 1)
full = labels_for(lambda m, kind: True)
B = basis(odd, RQ, TQ); mu = np.array([jn_zeros(m, k)[-1]**2 for m, k, _ in odd])
Bf = basis(full, RQ, TQ); muf = np.array([jn_zeros(m, k)[-1]**2 for m, k, _ in full])
Bp = basis(odd, R.RR.ravel(), R.TT.ravel())                     # PINN fields live on R's polar grid
Bt = basis(odd, r_test, t_test)

def res(a): u = B@a; return (mu-LAM)*a - B.T@(WQ*u**3)
def jac(a): u = B@a; return np.diag(mu-LAM) - 3*B.T@((WQ*u**2)[:, None]*B)
def newton(a):
    for _ in range(60):
        g = res(a); err = np.linalg.norm(g)
        if err < 1e-10: return a, True
        d = solve(jac(a), g, assume_a='sym'); s = 1.
        while s > 1e-8 and np.linalg.norm(res(a-s*d)) >= err: s /= 2
        if s <= 1e-8: break
        a = a-s*d
    return a, np.linalg.norm(res(a)) < 1e-8

def morse(H):
    hv = np.linalg.eigvalsh(H); tol = 1e-6*np.abs(hv).max()
    return int((hv < -tol).sum()), int((np.abs(hv) <= tol).sum())

df = pd.read_csv(f'rd2_newton_{TAG}.csv'); F = np.load(f'rd2_newton_{TAG}_fields.npz')
ref_df = pd.concat([pd.read_csv(f) for f in ('reference_coefficients.csv', 'reference_higher.csv', 'reference_new.csv')])
ref_df = ref_df[np.isclose(ref_df.lam, LAM)]
refs = {{'angular': 'sign-changing'}.get(n, n): R.fb_eval(list(zip(g.m, g.k, g.kind)), g.coef.values, R.RR, R.TT)
        for n, g in ref_df.groupby('branch')}
rows = []
for i, row in df.iterrows():
    if not ALL and row.label != 'other': continue
    u = F['u_pol'][i]
    a0 = Bp.T@(R.WPOL.ravel()*u.ravel())                         # L2 projection (orthonormal basis)
    a, ok = newton(a0)
    u_g = (Bp@a).reshape(u.shape)
    shift = np.sqrt(np.sum(R.WPOL*(u_g-u)**2)/np.sum(R.WPOL*u_g**2))
    ut = Bt@a; lap = -Bt@(mu*a); strong = np.sqrt(np.mean((lap+LAM*ut+ut**3)**2))/np.sqrt(np.mean(lap**2))
    pos = dict(zip(odd, a)); af = np.array([pos.get(l, 0.) for l in full]); uf = Bf@af
    m_odd = morse(jac(a)); m_full = morse(np.diag(muf-LAM) - 3*Bf.T@((WQ*uf**2)[:, None]*Bf))
    d = {n: R.orbit_distance(u_g, ref)[0] for n, ref in refs.items()}
    near = min(d, key=d.get)
    rows.append(dict(seed=int(row.seed), pinn_label=row.label, pinn_residual=row.rel_strong_residual,
                     newton_converged=ok, pinn_to_galerkin=shift, L2=np.linalg.norm(a),
                     galerkin_strong_residual=strong, morse_odd=m_odd[0], morse_full=m_full[0],
                     zero_full=m_full[1], nearest_ref=near, dist_nearest_ref=d[near]))
out = pd.DataFrame(rows)
pd.set_option('display.width', 250)
print(out.to_string(float_format='%.3g') if len(out) else 'no runs to polish')
out.to_csv(f'rd2_newton_{TAG}_polished.csv', index=False)
