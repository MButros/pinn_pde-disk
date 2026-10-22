"""Confirm the two solutions found by the level-2 minimax PINN (rd2_newton.py minimax1) that match
no known reference, by Galerkin Newton on increasing bases of X_odd started from the PINN field.

  new-A   best PINN run: minimax1 seed 17 (||u|| ~ 6.70, Morse index 3 in X_odd)
  new-B   best PINN run: minimax1 seed 18 (||u|| ~ 5.52, Morse index 2 in X_odd)

For each basis (n_r, m_max) the previous coefficients are reused (matched by mode label), and the
script reports ||u||, the relative strong residual at independent points, the Morse index within
X_odd, and the relative L2 distance to the PINN field and to the previous basis. Converged
coefficients at the largest basis are written to reference_new.csv; the fields are plotted in
new_solutions.png together with the known X_odd references for comparison.

Usage:  python confirm_new_solutions.py                       (new-A, new-B as above)
        python confirm_new_solutions.py <name>=<tag>:<seed> ... [lam=<lambda>] [out=<prefix>]
        e.g.  python confirm_new_solutions.py C=minimax1_lam-10:1 lam=-10 out=candidates_lam-10
        (custom targets write <prefix>_convergence.csv, <prefix>_reference.csv, <prefix>.png)
"""
import sys, time
import numpy as np, pandas as pd
from numpy.polynomial.legendre import leggauss
from scipy.special import jn_zeros
from scipy.linalg import solve
ARGS = sys.argv[1:]; sys.argv = sys.argv[:1]  # rd2_unanchored parses sys.argv at import
import rd2_unanchored as R

LAM = float(next((a[4:] for a in ARGS if a.startswith('lam=')), 0.))
OUT = next((a[4:] for a in ARGS if a.startswith('out=')), None)
BASES = [(14, 21), (18, 27), (22, 33)]
CUSTOM = [a for a in ARGS if '=' in a and ':' in a]
# name -> (fields file, seed)
TARGETS = ({a.split('=')[0]: (f"rd2_newton_{a.split('=')[1].split(':')[0]}_fields.npz", int(a.split(':')[1]))
            for a in CUSTOM} if CUSTOM else
           {'new-A': ('rd2_newton_minimax1_lam0_fields.npz', 17), 'new-B': ('rd2_newton_minimax1_lam0_fields.npz', 18)})

rng = np.random.default_rng(0); r_test = np.sqrt(rng.random(4000)); t_test = 2*np.pi*rng.random(4000)

def setup(n_rad, m_max):
    labels = [(m, k, 'cos') for m in range(1, m_max+1, 2) for k in range(1, n_rad+1)]
    qr, qt = 8*n_rad+48, 12*m_max+64                      # quadrature grows with the basis
    z, w = leggauss(qr); r = (z+1)/2; wr = w/2; t = 2*np.pi*np.arange(qt)/qt
    RQ, TQ = np.meshgrid(r, t, indexing='ij')
    WQ = (wr[:, None]*r[:, None]*np.full((1, qt), 2*np.pi/qt)).ravel()
    B = np.column_stack([R.fb_eval([l], [1.], RQ.ravel(), TQ.ravel()) for l in labels])
    mu = np.array([jn_zeros(m, k)[-1]**2 for m, k, _ in labels])
    return labels, B, WQ, mu

def newton(a, B, WQ, mu):
    res = lambda a: (mu-LAM)*a - B.T@(WQ*(B@a)**3)
    jac = lambda a: np.diag(mu-LAM) - 3*B.T@((WQ*(B@a)**2)[:, None]*B)
    for _ in range(60):
        g = res(a); err = np.linalg.norm(g)
        if err < 1e-10: break
        d = solve(jac(a), g, assume_a='sym'); s = 1.
        while s > 1e-8 and np.linalg.norm(res(a-s*d)) >= err: s /= 2
        if s <= 1e-8: break
        a = a-s*d
    hv = np.linalg.eigvalsh(jac(a))
    return a, np.linalg.norm(res(a)) < 1e-8, int((hv < -1e-6*np.abs(hv).max()).sum())

if __name__ == '__main__':
    wpol = R.WPOL
    rows, final = [], {}
    for name, (fields, seed) in TARGETS.items():
        F = np.load(fields); u_pinn = F['u_pol'][list(F['seeds']).index(seed)]
        prev = None
        for n_rad, m_max in BASES:
            t0 = time.perf_counter()
            labels, B, WQ, mu = setup(n_rad, m_max)
            Bp = np.column_stack([R.fb_eval([l], [1.], R.RR.ravel(), R.TT.ravel()) for l in labels])
            if prev is None: a0 = Bp.T@(wpol.ravel()*u_pinn.ravel())      # project the PINN field
            else: a0 = np.array([prev.get(l, 0.) for l in labels])
            a, ok, morse = newton(a0, B, WQ, mu)
            u = (Bp@a).reshape(u_pinn.shape)
            Bt = np.column_stack([R.fb_eval([l], [1.], r_test, t_test) for l in labels])
            ut = Bt@a; lap = -Bt@(mu*a)
            strong = np.sqrt(np.mean((lap+LAM*ut+ut**3)**2))/np.sqrt(np.mean(lap**2))
            d_pinn = np.sqrt(np.sum(wpol*(u-u_pinn)**2)/np.sum(wpol*u**2))
            if prev is not None:
                Bq = np.column_stack([R.fb_eval([l], [1.], R.RR.ravel(), R.TT.ravel()) for l in prev])
                u_prev = (Bq@np.array(list(prev.values()))).reshape(u.shape)
                d_prev = np.sqrt(np.sum(wpol*(u-u_prev)**2)/np.sum(wpol*u**2))
            else: d_prev = np.nan
            rows.append(dict(solution=name, n_r=n_rad, m_max=m_max, modes=len(labels), converged=ok,
                             L2=np.linalg.norm(a), u_max=np.abs(u).max(), strong_relative=strong,
                             morse_odd=morse, dist_to_pinn=d_pinn, change_from_previous_basis=d_prev,
                             seconds=time.perf_counter()-t0))
            prev = dict(zip(labels, a))
        final[name] = (prev, u)
    out = pd.DataFrame(rows)
    pd.set_option('display.width', 250)
    print(out.to_string(index=False, float_format='%.4g'))
    prefix = OUT or 'new_solutions'
    out.to_csv(f'{prefix}_convergence.csv', index=False)
    if OUT:
        pd.DataFrame([dict(branch=n, lam=LAM, m=m, k=k, kind=kind, coef=c)
                      for n, (coefs, _) in final.items() for (m, k, kind), c in coefs.items()]
                     ).to_csv(f'{OUT}_reference.csv', index=False)
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
        X, Y = R.RR*np.cos(R.TT), R.RR*np.sin(R.TT)
        fig, axs = plt.subplots(1, len(final), figsize=(3.2*len(final), 3.2), squeeze=False)
        for ax, (n, (_, u)) in zip(axs[0], final.items()):
            v = np.abs(u).max()
            ax.tricontourf(X.ravel(), Y.ravel(), u.ravel(), levels=40, cmap='coolwarm', vmin=-v, vmax=v)
            ax.tricontour(X.ravel(), Y.ravel(), u.ravel(), levels=[0], colors='k', linewidths=0.6)
            ax.set_aspect('equal'); ax.axis('off'); ax.set_title(f'{n}', fontsize=9)
        plt.tight_layout(); plt.savefig(f'{OUT}.png', dpi=130)
        print(f'saved {OUT}_convergence.csv, {OUT}_reference.csv, {OUT}.png'); sys.exit()
    pd.DataFrame([dict(branch=n, lam=LAM, m=m, k=k, kind=kind, coef=c)
                  for n, (coefs, _) in final.items() for (m, k, kind), c in coefs.items()]
                 ).to_csv('reference_new.csv', index=False)

    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    ref = pd.concat([pd.read_csv('reference_coefficients.csv'), pd.read_csv('reference_higher.csv')])
    ref = ref[np.isclose(ref.lam, LAM)]
    panels = [('u_sc', ref[ref.branch == 'angular']), ('odd-m3', ref[ref.branch == 'odd-m3']),
              ('odd-k2', ref[ref.branch == 'odd-k2'])]
    X, Y = R.RR*np.cos(R.TT), R.RR*np.sin(R.TT)
    fig, axs = plt.subplots(1, 5, figsize=(15, 3.2))
    fields = [(n, R.fb_eval(list(zip(g.m, g.k, g.kind)), g.coef.values, R.RR, R.TT)) for n, g in panels]
    fields += [(n, u) for n, (_, u) in final.items()]
    for ax, (n, u) in zip(axs, fields):
        v = np.abs(u).max()
        ax.tricontourf(X.ravel(), Y.ravel(), u.ravel(), levels=40, cmap='coolwarm', vmin=-v, vmax=v)
        ax.tricontour(X.ravel(), Y.ravel(), u.ravel(), levels=[0], colors='k', linewidths=0.6)
        ax.set_aspect('equal'); ax.axis('off')
        ax.set_title(f'{n}\n$\\|u\\|$={np.sqrt(np.sum(R.WPOL*u**2)):.3f}', fontsize=9)
    plt.tight_layout(); plt.savefig('new_solutions.png', dpi=130)
    print('saved new_solutions_convergence.csv, reference_new.csv, new_solutions.png')
