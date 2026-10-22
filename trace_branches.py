"""Bifurcation diagram in X_odd by pseudo-arclength continuation of the Galerkin system.

Branches are continued in both directions from their lambda = 0 solutions: the primary branches
u_sc (from mu_{1,1}), odd-m3 (mu_{3,1}), odd-k2 (mu_{1,2}), odd-m5 (mu_{5,1}), and the two solutions
new-A, new-B found by the minimax PINN (reference_new.csv). Unknowns x = (a, lambda) with
G(a, lambda) = (mu - lambda) a - B^T(W (B a)^3) on the X_odd basis (n_r, m_max) = (14, 21).
Predictor: tangent of [G_a, -a]; corrector: Newton on [G; tau.(x - x_pred)]; adaptive step.

Along each branch the Morse index within X_odd (negative eigenvalues of G_a) is tracked. A change
with a turn of lambda is a fold; a change without one is a branch point (symmetry-breaking or
secondary bifurcation within X_odd). A branch that shrinks to ||a|| -> 0 is primary, bifurcating
from the trivial solution at the nearest Dirichlet eigenvalue. For every branch point of new-A and
new-B, the nearest point (up to u -> -u) on the other traced branches at the same lambda is
reported, which identifies the branch they bifurcate from.

Outputs: branches_xodd.csv (all points), branch_events_xodd.csv, bifurcation_xodd.png.
Usage:  python trace_branches.py
"""
import os, sys
os.environ.setdefault('OMP_NUM_THREADS', '2')
import numpy as np, pandas as pd
from multiprocessing import Pool
from numpy.polynomial.legendre import leggauss
from scipy.special import jn_zeros
from scipy.linalg import solve, null_space
sys.argv = sys.argv[:1]                     # rd2_unanchored parses sys.argv at import
import rd2_unanchored as R

N_RAD, M_MAX = 14, 21
LAM_MIN, LAM_MAX, MAX_STEPS = -20., 110., 700
DS0, DS_MIN, DS_MAX = 0.05, 1e-5, 0.8
LABELS = [(m, k, 'cos') for m in range(1, M_MAX+1, 2) for k in range(1, N_RAD+1)]
MU = np.array([jn_zeros(m, k)[-1]**2 for m, k, _ in LABELS])
QR, QT = 160, 320
_z, _w = leggauss(QR); _r = (_z+1)/2; _wr = _w/2; _t = 2*np.pi*np.arange(QT)/QT
_RQ, _TQ = np.meshgrid(_r, _t, indexing='ij')
WQ = (_wr[:, None]*_r[:, None]*np.full((1, QT), 2*np.pi/QT)).ravel()
B = None                                    # built lazily in each process

def basis():
    global B
    if B is None: B = np.column_stack([R.fb_eval([l], [1.], _RQ.ravel(), _TQ.ravel()) for l in LABELS])
    return B

def G(a, lam): u = basis()@a; return (MU-lam)*a - B.T@(WQ*u**3)
def Ga(a, lam): u = basis()@a; return np.diag(MU-lam) - 3*B.T@((WQ*u**2)[:, None]*B)

def newton(a, lam):
    for _ in range(50):
        g = G(a, lam); err = np.linalg.norm(g)
        if err < 1e-10: return a, True
        d = solve(Ga(a, lam), g, assume_a='sym'); s = 1.
        while s > 1e-8 and np.linalg.norm(G(a-s*d, lam)) >= err: s /= 2
        if s <= 1e-8: break
        a = a-s*d
    return a, np.linalg.norm(G(a, lam)) < 1e-8

def morse(a, lam):
    hv = np.linalg.eigvalsh(Ga(a, lam))
    return int((hv < 0).sum()), hv[np.argmin(np.abs(hv))]

def continue_branch(args):
    name, a0, direction = args
    a, ok = newton(a0, 0.)
    assert ok, f'{name}: start not converged'
    x = np.append(a, 0.)
    J = np.hstack([Ga(a, 0.), -a[:, None]])
    tau = null_space(J)[:, 0]; tau *= np.sign(tau[-1])*direction
    ds = DS0; pts = []
    m, emin = morse(a, 0.)
    pts.append(dict(branch=name, direction=direction, step=0, lam=0., L2=np.linalg.norm(a), morse=m,
                    eig_min=emin, dlam=tau[-1], coef=a.copy()))
    for step in range(1, MAX_STEPS+1):
        while True:
            xp = x+ds*tau; y = xp.copy(); ok = False
            for it in range(10):
                a_, l_ = y[:-1], y[-1]
                F = np.append(G(a_, l_), tau@(y-xp))
                if np.linalg.norm(F[:-1]) < 1e-9: ok = True; break
                Jx = np.vstack([np.hstack([Ga(a_, l_), -a_[:, None]]), tau[None, :]])
                y = y-np.linalg.solve(Jx, F)
            if ok and np.linalg.norm(y-xp) < 0.5*ds+1e-6: break
            ds /= 2
            if ds < DS_MIN: return pts, f'step size underflow at lambda={x[-1]:.4f}'
        a_, l_ = y[:-1], y[-1]
        Jx = np.vstack([np.hstack([Ga(a_, l_), -a_[:, None]]), tau[None, :]])
        t_new = np.linalg.solve(Jx, np.append(np.zeros(len(a_)), 1.)); t_new /= np.linalg.norm(t_new)
        if t_new@tau < 0: t_new = -t_new
        x, tau = y, t_new
        ds = min(DS_MAX, ds*(1.3 if it <= 3 else 1.0))
        m, emin = morse(a_, l_)
        pts.append(dict(branch=name, direction=direction, step=step, lam=l_, L2=np.linalg.norm(a_),
                        morse=m, eig_min=emin, dlam=tau[-1], coef=a_.copy()))
        if np.linalg.norm(a_) < 0.05:
            near = MU[np.argmin(np.abs(MU-l_))]
            return pts, f'reaches trivial branch near lambda={l_:.3f} (nearest eigenvalue {near:.3f})'
        if not LAM_MIN <= l_ <= LAM_MAX: return pts, f'leaves window at lambda={l_:.2f}'
    return pts, 'max steps'

def starts():
    ref = pd.concat([pd.read_csv(f) for f in
                     ('reference_coefficients.csv', 'reference_higher.csv', 'reference_new.csv')])
    ref = ref[np.isclose(ref.lam, 0.) & (ref.branch != 'radial')]
    out = {}
    for name, g in ref.groupby('branch'):
        c = dict(zip(zip(g.m, g.k, g.kind), g.coef))
        out[{'angular': 'u_sc'}.get(name, name)] = np.array([c.get(l, 0.) for l in LABELS])
    return out

if __name__ == '__main__':
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    tasks = [(n, a, d) for n, a in starts().items() for d in (+1, -1)]
    with Pool(min(6, len(tasks))) as pool:
        results = pool.map(continue_branch, tasks)
    rows, ends = [], []
    for (name, _, d), (pts, why) in zip(tasks, results):
        rows += pts; ends.append(f'{name:7s} dir {d:+d}: {len(pts):4d} points, {why}')
    print('\n'.join(ends))
    df = pd.DataFrame(rows)

    # Events: Morse index changes between consecutive points (fold if lambda turns).
    events = []
    for (name, d), g in df.groupby(['branch', 'direction']):
        g = g.sort_values('step')
        for (_, p0), (_, p1) in zip(g.iloc[:-1].iterrows(), g.iloc[1:].iterrows()):
            if p0.morse != p1.morse:
                events.append(dict(branch=name, direction=d, lam=(p0.lam+p1.lam)/2, L2=(p0.L2+p1.L2)/2,
                                   morse_before=p0.morse, morse_after=p1.morse,
                                   kind='fold' if np.sign(p0.dlam) != np.sign(p1.dlam) else 'branch point',
                                   coef=(p0.coef+p1.coef)/2))
    ev = pd.DataFrame(events)
    # For branch points on new-A / new-B: nearest point on another branch at (nearly) the same lambda.
    def nearest_other(e):
        best = (np.inf, None, None)
        for name, g in df[df.branch != e.branch].groupby('branch'):
            for _, p in g[np.abs(g.lam-e.lam) < 0.5].iterrows():
                dist = min(np.linalg.norm(p.coef-s*e.coef) for s in (1, -1))/np.linalg.norm(e.coef)
                if dist < best[0]: best = (dist, name, p.lam)
        return pd.Series(dict(nearest_branch=best[1], rel_distance=best[0], at_lambda=best[2]))
    if len(ev):
        ev = pd.concat([ev, ev.apply(nearest_other, axis=1)], axis=1)
    pd.set_option('display.width', 220)
    print(ev.drop(columns=['coef']).to_string(index=False, float_format='%.4g') if len(ev) else 'no events')
    df.drop(columns=['coef']).to_csv('branches_xodd.csv', index=False)
    if len(ev): ev.drop(columns=['coef']).to_csv('branch_events_xodd.csv', index=False)

    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 6))
    colors = dict(zip(sorted(df.branch.unique()), plt.cm.tab10.colors))
    for (name, d), g in df.groupby(['branch', 'direction']):
        g = g.sort_values('step')
        ax.plot(g.lam, g.L2, '-', color=colors[name], lw=1.6, label=name if d == 1 else None)
    for _, e in ev.iterrows() if len(ev) else []:
        ax.plot(e.lam, e.L2, 'o' if e.kind == 'branch point' else 's', color='k', ms=4, mfc='none')
    for mu_ in sorted(set(np.round(MU, 6))):
        if mu_ < LAM_MAX: ax.axvline(mu_, color='0.85', lw=0.6, zorder=0)
    ax.axvline(0, color='0.6', ls=':', lw=0.8)
    ax.set(xlabel=r'$\lambda$', ylabel=r'$\|u\|_{L^2}$', xlim=(LAM_MIN, LAM_MAX),
           title=r'Bifurcation diagram in $X_{\mathrm{odd}}$ (circles: branch points, squares: folds)')
    ax.legend(fontsize=8); ax.grid(alpha=0.2)
    plt.tight_layout(); plt.savefig('bifurcation_xodd.png', dpi=130)
    print('saved branches_xodd.csv, branch_events_xodd.csv, bifurcation_xodd.png')
