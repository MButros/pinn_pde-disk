"""RD2: PINN trained by a Newton-type (Levenberg–Marquardt) iteration, with deflation applied to
the Newton step (Farrell, Birkisson & Funke 2015) instead of to the loss.

Unknowns: the weights p of a fully symmetric network v(x, y) = (1 - r^2) x N_p(x^2, y^2) (odd in x,
even in y), Nehari-projected: u = t(v) v, t^2 = int(|grad v|^2 - lam v^2) / int v^4.
Residual: F(p)_i = sqrt(w_i) rho(x_i) on a symmetric polar quadrature (first quadrant, weights x4),
so ||F||^2 approximates int rho^2 and the same nodes give t and the deflation norms.

Iteration:  dp = -J^T (J J^T + mu I)^{-1} F                         (undeflated LM step)
            du = (du/dp) dp                                           (predicted change of u)
            tau = 1 / (1 - <grad log M(u), du>)                       (Farrell's deflation factor)
            p <- p + tau dp
with M(u) = prod_{l, s=+-1} (||u - s u_l||^-2 + SIGMA) over the deflated references u_l. The damping
mu is chosen as in plain LM: increased until the *undeflated* step dp reduces ||F||, decreased after
success. The deflated step tau dp is then always taken (|tau| <= TAU_MAX). Requiring the deflated
merit M ||F|| to decrease instead stalls every run at a spurious minimum of M ||F|| within a few
iterations (tested). With no deflation (M = 1, tau = 1) this is plain Levenberg–Marquardt.

Minimax mode (deflate = minimax1 | minimax2), after Li & Zhou (2001): with known solutions
L = {u_1, ..., u_k} (minimax1: u_sc; minimax2: u_sc and odd-m3, Galerkin references), the network
output v is orthonormalized against L (vh = v_perp / ||v_perp||_L2, as in Li–Zhou; without this the
iteration collapses onto u_1 by making v parallel to it) and mapped to the peak selection
    u = p(v) = sum_l a_l u_l + b vh,   (a, b) = argmax of E over span{L, vh} with b > 0,
found by a direction search over the half-space plus Newton on the Galerkin equations in the span.
Critical points of E(p(v)) are solutions whose Morse index within the class is about k + 1. The
derivative of (a, b) with respect to v follows from the implicit function theorem (one Newton step
from the converged, detached peak). Nehari (k = 0) is the special case u = t(v) v.

Symmetry class (CLASS):
  x    v = (1 - r^2) x N(x^2, y^2)              odd in x, even in y (X_odd)
  d3   v = (1 - r^2) P N(r^2, P^2), P = x^3 - 3 x y^2 = r^3 cos 3theta
                                                 harmonics cos(3(2j+1) theta) only (contains odd-m3)

Usage:  python rd2_newton.py [n_seeds] [lambda] [deflate] [class] [first_seed]
        environment: PINN_WIDTH, PINN_DEPTH, PINN_NQR, PINN_NQT override the network and node grid
        deflate: none | sc | minimax1 | minimax2 | minimax1-local | minimax2-local (default none);
        class: x | d3 (default x). '-local': the peak is followed continuously (Newton from the peak
        of the last accepted iterate; global direction search only at the start or if that fails).
        '-energy' (implies '-local'): before the LM phase, minimize J(v) = E(p(v)) over the weights
        with Adam (ENERGY_STEPS), the minimax functional of Li & Zhou whose local minima are
        critical points of E; by the envelope theorem the peak coefficients are held fixed in the
        gradient. The LM residual iteration then polishes the result.
        writes rd2_newton_<deflate>[_d3]_lam<lambda>.csv/.png
"""
import os, sys, time
import numpy as np, pandas as pd
from multiprocessing import Pool
from numpy.polynomial.legendre import leggauss
from scipy.special import jv, jn_zeros

N_SEEDS = int(sys.argv[1]) if len(sys.argv) > 1 else 24
LAM = float(sys.argv[2]) if len(sys.argv) > 2 else 0.
DEFLATE = sys.argv[3] if len(sys.argv) > 3 else 'none'
CLASS = sys.argv[4] if len(sys.argv) > 4 else 'x'
SEED0 = int(sys.argv[5]) if len(sys.argv) > 5 else 0    # first seed (for adding runs)
WIDTH, DEPTH = int(os.environ.get('PINN_WIDTH', 24)), int(os.environ.get('PINN_DEPTH', 3))
NQR, NQT = int(os.environ.get('PINN_NQR', 48)), int(os.environ.get('PINN_NQT', 32))   # quadrant quadrature: Gauss in r, midpoint in theta on (0, pi/2)
MAX_IT, SIGMA, TOL, TAU_MAX = 300, 1.0, 1e-4, 10.
HERE = os.path.dirname(os.path.abspath(__file__))
DEFLATE_BRANCHES = {'sc': ['sign-changing']}.get(DEFLATE, [])
MINIMAX_L = {'minimax1': ['sign-changing'], 'minimax2': ['sign-changing', 'odd-m3']}.get(
    DEFLATE.replace('-local', '').replace('-energy', ''), [])
LOCAL_PEAK = '-local' in DEFLATE or '-energy' in DEFLATE   # follow the peak continuously (Li-Zhou)
ENERGY_PHASE = '-energy' in DEFLATE      # first minimize J(v) = E(p(v)) (Li-Zhou), then LM on the residual
ENERGY_STEPS, ENERGY_LR = 1500, 3e-3

import rd2_unanchored as R            # evaluation grids and classification helpers

def load_refs(lam):
    frames = [pd.read_csv(os.path.join(HERE, 'reference_coefficients.csv'))]
    for extra in ('reference_higher.csv', 'reference_new.csv'):
        if os.path.exists(os.path.join(HERE, extra)):
            frames.append(pd.read_csv(os.path.join(HERE, extra)))
    df = pd.concat(frames); df = df[np.isclose(df.lam, lam)]
    rename = {'radial': 'radial', 'angular': 'sign-changing'}
    return {rename.get(b, b): (list(zip(g.m, g.k, g.kind)), g.coef.values) for b, g in df.groupby('branch')}

def quadrature():
    z, w = leggauss(NQR); r = (z+1)/2; wr = w/2
    t = (np.arange(NQT)+0.5)*(np.pi/2)/NQT
    Rq, Tq = np.meshgrid(r, t, indexing='ij')
    W = 4*(wr[:, None]*r[:, None]*np.full((1, NQT), (np.pi/2)/NQT))   # x4: whole disk by symmetry
    return Rq.ravel(), Tq.ravel(), W.ravel()

def run_seed(seed):
    import torch
    from torch.func import jacrev, jacfwd, vmap
    torch.set_num_threads(1); torch.manual_seed(seed)
    dt = torch.float64
    sizes = [2]+[WIDTH]*DEPTH+[1]
    shapes = [(sizes[i+1], sizes[i]) for i in range(len(sizes)-1)]
    n_par = sum(a*b+a for a, b in shapes)
    p = torch.cat([torch.empty(a*b+a, dtype=dt).uniform_(-1, 1)/np.sqrt(b) for a, b in shapes])

    def fields(p, X):
        # Batched forward propagation of value, first and second x/y derivatives through the MLP
        # N(z); z = (x^2, y^2) and v = q x N for CLASS 'x', z = (r^2, P^2) and v = q P N for 'd3',
        # with q = 1 - x^2 - y^2 and P = x^3 - 3 x y^2. Returns v, grad v, lap v.
        x, y = X[:, :1], X[:, 1:]
        if CLASS == 'x':
            h = torch.cat([x**2, y**2], 1)
            hx = torch.cat([2*x, 0*y], 1); hxx = torch.cat([2+0*x, 0*y], 1)
            hy = torch.cat([0*x, 2*y], 1); hyy = torch.cat([0*x, 2+0*y], 1)
        else:
            P = x**3-3*x*y**2; Px = 3*x**2-3*y**2; Pxx = 6*x; Py = -6*x*y; Pyy = -6*x
            h = torch.cat([x**2+y**2, P**2], 1)
            hx = torch.cat([2*x, 2*P*Px], 1); hxx = torch.cat([2+0*x, 2*Px**2+2*P*Pxx], 1)
            hy = torch.cat([2*y, 2*P*Py], 1); hyy = torch.cat([2+0*y, 2*Py**2+2*P*Pyy], 1)
        i = 0
        for k, (a, b) in enumerate(shapes):
            Wm = p[i:i+a*b].view(a, b); i += a*b; bv = p[i:i+a]; i += a
            h, hx, hxx, hy, hyy = h@Wm.T+bv, hx@Wm.T, hxx@Wm.T, hy@Wm.T, hyy@Wm.T
            if k < len(shapes)-1:
                s_ = torch.tanh(h); d1 = 1-s_**2; d2 = -2*s_*d1
                h, hx, hxx, hy, hyy = s_, d1*hx, d2*hx**2+d1*hxx, d1*hy, d2*hy**2+d1*hyy
        n, nx, nxx, ny, nyy = (c[:, 0] for c in (h, hx, hxx, hy, hyy))
        x, y = x[:, 0], y[:, 0]
        q = 1-x**2-y**2
        if CLASS == 'x':
            g0, gx, gxx, gy, gyy = x, 1+0*x, 0*x, 0*x, 0*x
        else:
            g0, gx, gxx, gy, gyy = x**3-3*x*y**2, 3*x**2-3*y**2, 6*x, -6*x*y, -6*x
        f = q*g0; fx = -2*x*g0+q*gx; fxx = -2*g0-4*x*gx+q*gxx
        fy = -2*y*g0+q*gy; fyy = -2*g0-4*y*gy+q*gyy
        v = f*n
        vx = fx*n+f*nx; vy = fy*n+f*ny
        lap = fxx*n+2*fx*nx+f*nxx + fyy*n+2*fy*ny+f*nyy
        return v, torch.stack([vx, vy], 1), lap

    def net_values(p, X): return fields(p, X)[0]

    rq, tq, wq = quadrature()
    X = torch.tensor(np.column_stack([rq*np.cos(tq), rq*np.sin(tq)]), dtype=dt)
    W = torch.tensor(wq, dtype=dt); sW = torch.sqrt(W)

    refs = load_refs(LAM)
    def ref_fields(names, rr, tt):     # u_l and lap u_l (exact: lap phi_j = -mu_j phi_j)
        U, Lp = [], []
        for b in names:
            lab, c = refs[b]; mu_ = np.array([jn_zeros(m, k)[-1]**2 for m, k, _ in lab])
            U.append(R.fb_eval(lab, c, rr, tt)); Lp.append(R.fb_eval(lab, -mu_*c, rr, tt))
        return (torch.tensor(np.stack(U, 1), dtype=dt).reshape(-1, len(names)),
                torch.tensor(np.stack(Lp, 1), dtype=dt).reshape(-1, len(names)))
    K = len(MINIMAX_L)
    if K:
        UL, LapL = ref_fields(MINIMAX_L, rq, tq)
        QLL = -(W[:, None]*UL).T@LapL - LAM*(W[:, None]*UL).T@UL
        gen_d = np.random.default_rng(0)
        if K == 1:
            ang = np.linspace(0, np.pi, 362)[1:-1]; DIRS = np.stack([np.cos(ang), np.sin(ang)])
        else:
            D = gen_d.normal(size=(K+1, 4000)); D[-1] = np.abs(D[-1]); DIRS = D/np.linalg.norm(D, axis=0)
        DIRS = torch.tensor(DIRS, dtype=dt)

    if K:
        GLL = UL.T@(W[:, None]*UL)
        SLL = -(W[:, None]*UL).T@LapL; SLL = (SLL+SLL.T)/2       # int grad u_l . grad u_m

    PEAK_STATE = {'c': None}           # peak coefficients at the last accepted iterate

    def peak_globals(v, g, lap):
        # Global scalars theta = (c_1..c_K, c_v, alpha_1..alpha_K, n): alpha and n orthonormalize v
        # against L; c is the peak of E on span{L, vh}. Differentiable in (v, g) through one Newton
        # step from the detached maximizer (implicit function theorem).
        alpha = torch.linalg.solve(GLL, UL.T@(W*v))
        vp = v-UL@alpha; n = torch.sqrt((W*vp**2).sum()); vh = vp/n
        grad2 = (W*(g**2).sum(1)).sum() + 2*alpha@((W*v)@LapL) + alpha@SLL@alpha   # int |grad v_perp|^2
        QLv = -(W*vh)@LapL - LAM*(W*vh)@UL
        Qvv = grad2/n**2 - LAM
        Q = torch.cat([torch.cat([QLL, QLv[:, None]], 1), torch.cat([QLv, Qvv[None]])[None, :]], 0)
        Phi = torch.cat([UL, vh[:, None]], 1)
        def GH(c, Phi, Q):
            w = Phi@c
            return Q@c - Phi.T@(W*w**3), Q - 3*Phi.T@((W*w**2)[:, None]*Phi)
        def refine(c, Pd, Qd):
            for _ in range(30):
                G, H = GH(c, Pd, Qd)
                if torch.linalg.norm(G) < 1e-12*(1+torch.linalg.norm(Qd@c)): break
                c = c - torch.linalg.solve(H, G)
            G, H = GH(c, Pd, Qd)
            ok = bool(torch.isfinite(c).all() and torch.linalg.norm(G) < 1e-8*(1+torch.linalg.norm(Qd@c))
                      and torch.linalg.eigvalsh(H).max() < 0 and c[-1] > 0)
            return c, ok
        with torch.no_grad():
            Pd, Qd = Phi.detach(), Q.detach(); ok = False
            if LOCAL_PEAK and PEAK_STATE['c'] is not None:
                c, ok = refine(PEAK_STATE['c'].clone(), Pd, Qd)
            if not ok:
                q = (DIRS*(Qd@DIRS)).sum(0); r4 = (W[:, None]*(Pd@DIRS)**4).sum(0)
                val = torch.where(q > 0, q**2/(4*r4), torch.full_like(q, -np.inf))
                j = int(torch.argmax(val)); c, _ = refine(DIRS[:, j]*torch.sqrt(q[j]/r4[j]), Pd, Qd)
        G, H = GH(c, Phi, Q)
        c = c - torch.linalg.solve(H, G)
        return torch.cat([c, alpha, n[None]])

    def peak_local(v, lap, th, U=None, Lp=None):
        U = UL if U is None else U; Lp = LapL if Lp is None else Lp
        c, alpha, n = th[:K+1], th[K+1:2*K+1], th[2*K+1]
        vh = (v-U@alpha)/n; laph = (lap-Lp@alpha)/n
        u = U@c[:K]+c[K]*vh; lapu = Lp@c[:K]+c[K]*laph
        return u, lapu

    def u_and_F(p):
        v, g, lap = fields(p, X)
        if K:
            u, lapu = peak_local(v, lap, peak_globals(v, g, lap))
            return u, sW*(lapu+LAM*u+u**3), lapu
        t = torch.sqrt(torch.relu((W*((g**2).sum(1)-LAM*v**2)).sum())/(W*v**4).sum())
        u = t*v
        return u, sW*(t*lap+LAM*u+u**3), t*lap

    U_def = [torch.tensor(R.fb_eval(*refs[b], rq, tq), dtype=dt) for b in DEFLATE_BRANCHES]
    def deflation(u):                 # M(u) and grad log M (as a nodal vector, w-weighted inner product)
        M = torch.tensor(1., dtype=dt); glog = torch.zeros_like(u)
        for ud in U_def:
            for s in (1., -1.):
                e = u-s*ud; d2 = (W*e**2).sum(); m = 1/d2+SIGMA
                M = M*m; glog = glog+(-2*e/d2**2)/m      # d/du of log(d^-2 + SIGMA), w-weighted
        return M, glog

    # Jacobians: per-point derivatives of (v, v_x, v_y, lap v) in one batched pass, plus the chain
    # rule through the global Nehari scale t (the only coupling between points).
    point_jac = vmap(jacrev(lambda p, x: torch.stack([c.reshape(-1)[0] for c in
                     (lambda f: (f[0], f[1][:, 0], f[1][:, 1], f[2]))(fields(p, x[None]))])), (None, 0))
    def jacobians(p):
        Jp = point_jac(p, X)                                   # N x 4 x P
        v, g, lap = fields(p, X)
        if K:
            v_, g_ = v.detach().requires_grad_(True), g.detach().requires_grad_(True)
            th_ = peak_globals(v_, g_, lap)
            dthdp = torch.stack([(lambda dv, dg: dv@Jp[:, 0]+dg[:, 0]@Jp[:, 1]+dg[:, 1]@Jp[:, 2])(
                *torch.autograd.grad(th_[j], (v_, g_), retain_graph=True)) for j in range(len(th_))])
            th = th_.detach(); cv, n = th[K], th[2*K+1]
            u, lapu = peak_local(v, lap, th)
            dF_dth = jacfwd(lambda t_: (lambda ul: sW*(ul[1]+LAM*ul[0]+ul[0]**3))(peak_local(v, lap, t_)))(th)
            du_dth = jacfwd(lambda t_: peak_local(v, lap, t_)[0])(th)
            JF = sW[:, None]*((cv/n)*Jp[:, 3]+((cv/n)*(LAM+3*u**2))[:, None]*Jp[:, 0]) + dF_dth@dthdp
            Ju = (cv/n)*Jp[:, 0] + du_dth@dthdp
            return JF, Ju
        v_, g_ = v.detach().requires_grad_(True), g.detach().requires_grad_(True)
        t = torch.sqrt(torch.relu((W*((g_**2).sum(1)-LAM*v_**2)).sum())/(W*v_**4).sum())
        dtv, dtg = torch.autograd.grad(t, (v_, g_)); t = t.detach()
        dt = dtv@Jp[:, 0]+dtg[:, 0]@Jp[:, 1]+dtg[:, 1]@Jp[:, 2]  # P
        JF = sW[:, None]*(t*Jp[:, 3]+(LAM*t+3*t**3*v[:, None]**2)*Jp[:, 0]
                          + (lap+LAM*v+3*t**2*v**3)[:, None]*dt[None, :])
        Ju = t*Jp[:, 0]+v[:, None]*dt[None, :]
        return JF, Ju
    def remember_peak(p):
        if K:
            with torch.no_grad():
                v_, g_, l_ = fields(p, X); PEAK_STATE['c'] = peak_globals(v_, g_, l_)[:K+1].clone()
    t0 = time.perf_counter(); mu = 1e-2; hist = []
    remember_peak(p)
    if K and ENERGY_PHASE:
        def J_of(p):                    # E at the peak; c fixed (dE/dc = 0 there)
            v_, g_, l_ = fields(p, X)
            alpha = torch.linalg.solve(GLL, UL.T@(W*v_))
            vp = v_-UL@alpha; n = torch.sqrt((W*vp**2).sum())
            grad2 = (W*(g_**2).sum(1)).sum() + 2*alpha@((W*v_)@LapL) + alpha@SLL@alpha
            with torch.no_grad():
                th = peak_globals(v_.detach(), g_.detach(), l_.detach())
            c = th[:K+1]; vh = vp/n
            QLv = -(W*vh)@LapL - LAM*(W*vh)@UL; Qvv = grad2/n**2 - LAM
            Q = torch.cat([torch.cat([QLL, QLv[:, None]], 1), torch.cat([QLv, Qvv[None]])[None, :]], 0)
            w = torch.cat([UL, vh[:, None]], 1)@c
            return 0.5*c@Q@c - 0.25*(W*w**4).sum(), c
        pe = p.clone().requires_grad_(True)
        opt = torch.optim.Adam([pe], lr=ENERGY_LR)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, ENERGY_STEPS)
        for _ in range(ENERGY_STEPS):
            opt.zero_grad(); J, c = J_of(pe); J.backward(); opt.step(); sched.step()
            PEAK_STATE['c'] = c.detach().clone()
        p = pe.detach(); remember_peak(p)
    u, F, lap = u_and_F(p); M, glog = deflation(u)
    merit = float(M*torch.linalg.norm(F))
    for it in range(MAX_IT):
        rel = float(torch.linalg.norm(F)/torch.linalg.norm(sW*lap))
        hist.append((it, rel, merit, mu))
        if rel < TOL or mu > 1e10: break
        J, Ju = jacobians(p)
        A = J@J.T
        while mu <= 1e10:
            dp = -J.T@torch.linalg.solve(A+mu*torch.eye(len(F), dtype=dt), F)
            u_n, F_n, lap_n = u_and_F(p+dp)
            if torch.isfinite(F_n).all() and torch.linalg.norm(F_n) < torch.linalg.norm(F): break
            mu *= 4
        if mu > 1e10: break
        tau = 1.
        if U_def:
            eta = float((W*glog*(Ju@dp)).sum())
            tau = float(np.clip(1/(1-eta) if abs(1-eta) > 1e-12 else TAU_MAX, -TAU_MAX, TAU_MAX))
            u_n, F_n, lap_n = u_and_F(p+tau*dp)
            if not torch.isfinite(F_n).all(): mu *= 4; continue
        p, u, F, lap = p+tau*dp, u_n, F_n, lap_n
        remember_peak(p)
        M, glog = deflation(u); merit = float(M*torch.linalg.norm(F))
        mu = max(mu/3, 1e-12)

    # Evaluate on the standard polar grid (full disk) and on independent random points.
    RR, TT = R.RR, R.TT
    Xp = torch.tensor(np.column_stack([(RR*np.cos(TT)).ravel(), (RR*np.sin(TT)).ravel()]), dtype=dt)
    gen = np.random.default_rng(10_000+seed)
    rr = np.sqrt(gen.random(4000)); th_t = 2*np.pi*gen.random(4000)
    gx = np.linspace(-1, 1, 201); Xg, Yg = np.meshgrid(gx, gx)
    with torch.no_grad():
        v, g, lapq = fields(p, X)
        if K:
            th = peak_globals(v, g, lapq); c_fin = th[:K+1].numpy()
            def u_at(Xpts, rr_, tt_, with_lap=False):
                vv, _, ll = fields(p, Xpts); Ur, Lr = ref_fields(MINIMAX_L, rr_, tt_)
                u_, l_ = peak_local(vv, ll, th, Ur, Lr)
                return (u_, l_) if with_lap else u_
        else:
            t = float(torch.sqrt(torch.relu((W*((g**2).sum(1)-LAM*v**2)).sum())/(W*v**4).sum()))
            def u_at(Xpts, rr_, tt_, with_lap=False):
                vv, _, ll = fields(p, Xpts)
                return (t*vv, t*ll) if with_lap else t*vv
        u_pol = u_at(Xp, RR.ravel(), TT.ravel()).numpy().reshape(RR.shape)
        Xt = torch.tensor(np.column_stack([rr*np.cos(th_t), rr*np.sin(th_t)]), dtype=dt)
        ut, lt = u_at(Xt, rr, th_t, with_lap=True)
        rel_test = float(torch.sqrt(((lt+LAM*ut+ut**3)**2).mean())/torch.sqrt((lt**2).mean()))
        Xc = np.column_stack([Xg.ravel(), Yg.ravel()]); rc = np.minimum(np.hypot(Xc[:, 0], Xc[:, 1]), 1.)
        u_cart = u_at(torch.tensor(Xc, dtype=dt), rc, np.arctan2(Xc[:, 1], Xc[:, 0])).numpy().reshape(Xg.shape)
    extra = {f'c{j}': float(c_fin[j]) for j in range(K+1)} if K else {}
    return dict(seed=seed, u_pol=u_pol, u_cart=u_cart, rel_strong_residual=rel_test, **extra,
                rel_train_residual=hist[-1][1], iterations=len(hist)-1, n_params=n_par,
                seconds=time.perf_counter()-t0)

if __name__ == '__main__':
    os.chdir(HERE)
    refs = {name: R.fb_eval(lab, c, R.RR, R.TT) for name, (lab, c) in load_refs(LAM).items()}
    t0 = time.perf_counter()
    with Pool(min(6, N_SEEDS)) as pool:
        runs = pool.map(run_seed, range(SEED0, SEED0+N_SEEDS))
    print(f'training: {time.perf_counter()-t0:.0f} s wall for {N_SEEDS} seeds')

    gx = np.linspace(-1, 1, 201); Xg, Yg = np.meshgrid(gx, gx); inside = Xg**2+Yg**2 < 0.98**2
    rows = []
    for run in runs:
        u = run['u_pol']; L2 = np.sqrt(np.sum(R.WPOL*u**2))
        row = {k: run[k] for k in ('seed', 'rel_strong_residual', 'rel_train_residual', 'iterations', 'seconds')}
        row.update({k: v for k, v in run.items() if k[:1] == 'c' and k[1:].isdigit()})
        row['L2'] = L2
        for name, ref in refs.items(): row[f'dist_{name}'], _ = R.orbit_distance(u, ref)
        name = min(refs, key=lambda n: row[f'dist_{n}'])
        row['nearest'] = name
        row['label'] = ('trivial' if L2 < 0.5 else 'unresolved' if run['rel_strong_residual'] > R.RES_TOL
                        else name if row[f'dist_{name}'] < R.MATCH_TOL else 'other')
        if L2 >= 0.5:
            row['nodal_domains'] = R.nodal_domains(run['u_cart'], inside)
            row['morse_index'], row['near_zero'] = R.morse_index(u, LAM, n_r=12, m_max=16)
        rows.append(row)
    df = pd.DataFrame(rows)
    arch = '' if (WIDTH, DEPTH, NQR, NQT) == (24, 3, 48, 32) else f'_w{WIDTH}d{DEPTH}n{NQR}x{NQT}'
    tag = f"{DEFLATE}{'' if CLASS == 'x' else '_'+CLASS}_lam{LAM:g}{'' if SEED0 == 0 else f'_s{SEED0}'}{arch}"
    df.to_csv(f'rd2_newton_{tag}.csv', index=False)
    np.savez_compressed(f'rd2_newton_{tag}_fields.npz', u_pol=np.stack([r['u_pol'] for r in runs]),
                        seeds=np.array([r['seed'] for r in runs]))   # for Galerkin polishing
    pd.set_option('display.width', 250)
    print(df.drop(columns=['seconds']).to_string(float_format='%.3g'))
    print('\nDiscovery distribution:'); print(df.label.value_counts().to_string())
    print(f'median seconds per seed: {df.seconds.median():.0f}, median iterations: {df.iterations.median():.0f}')

    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    n = len(runs); cols = 6; rws = int(np.ceil(n/cols))
    fig, axs = plt.subplots(rws, cols, figsize=(2.2*cols, 2.3*rws), squeeze=False)
    for ax, run, row in zip(axs.ravel(), runs, rows):
        uc = np.where(Xg**2+Yg**2 <= 1, run['u_cart'], np.nan); v = np.nanmax(np.abs(uc)) or 1
        ax.imshow(uc, extent=(-1, 1, -1, 1), origin='lower', cmap='coolwarm', vmin=-v, vmax=v)
        ax.set_title(f"s{row['seed']}: {row['label']}\nres {row['rel_strong_residual']:.1e}", fontsize=7)
        ax.axis('off')
    for ax in axs.ravel()[n:]: ax.axis('off')
    plt.tight_layout(); plt.savefig(f'rd2_newton_{tag}.png', dpi=130)
    print(f'saved rd2_newton_{tag}.csv and .png')
