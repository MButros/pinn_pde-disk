"""RD2, first experiment: unanchored PINN discovery at a fixed lambda.

No branch supervision. Two ways of excluding u = 0 are compared (FORM):

  floor   u = network output; L = mean(rho^2) + ALPHA * relu(C_MIN - ||u||_L2^2)^2.
          A one-sided norm floor, inactive at every known solution.
  nehari  u = t(v) v with v the network output and t(v)^2 = int(|grad v|^2 - lam v^2) / int v^4,
          the Nehari scaling (Monte Carlo integrals on the batch); L = mean(rho^2). For lam < mu_1 the
          numerator is positive, so u != 0 automatically, and every solution is a fixed point (t = 1).
  nehari-deflate
          nehari, with the loss deflated at the known radial solutions +-u_rad (Farrell et al. 2015):
          L = mean(rho^2) * prod_{s=+-1} (||u - s u_rad||^-2 + SIGMA)^2   (norms by Monte Carlo).
  nehari-odd
          nehari, with v(x, y) = N(x, y) - N(-x, y) odd in x. This excludes every radial solution;
          the least-energy solution in this class is sign-changing.
  nehari-sym
          nehari, with v(x, y) = x N(x^2, y^2): odd in x and even in y, the full symmetry of the
          sign-changing reference (X_odd); one network evaluation per point.

Each seed is trained with Adam, then polished with L-BFGS on a
fixed collocation set, and classified against the converged Galerkin reference
(reference_coefficients.csv, produced by Section 8.2 of the notebook):

  trivial     ||u||_L2 < 0.5
  unresolved  relative strong residual on independent points > RES_TOL
  radial / sign-changing
              relative L2 distance to the nearest reference, minimized over rotations and u -> -u,
              below MATCH_TOL
  other       resolved but matching neither reference (labelled by sign, nodal domains, Morse index)

Usage:  python rd2_unanchored.py [n_seeds] [lambda] [floor|nehari|nehari-deflate|nehari-odd|nehari-sym]
        (writes rd2_unanchored_<form>_lam<lambda>.csv/.png)
"""
import os, sys, time
import numpy as np, pandas as pd
from multiprocessing import Pool
from numpy.polynomial.legendre import leggauss
from scipy.special import jv, jn_zeros
from scipy import ndimage

N_SEEDS = int(sys.argv[1]) if len(sys.argv) > 1 else 24
LAM = float(sys.argv[2]) if len(sys.argv) > 2 else 0.
FORM = sys.argv[3] if len(sys.argv) > 3 else 'nehari'
ADAM_EPOCHS, LBFGS_ITERS = 2000, 300
BATCH, N_FIXED = 512, 2048
C_MIN, ALPHA = 1.0, 10.
SIGMA = 1.
RES_TOL, MATCH_TOL = 0.05, 0.10
REF_FILE = 'reference_coefficients.csv'
HERE = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------- reference (exact-norm Fourier–Bessel)
def fb_eval(labels, coefs, rr, tt):
    u = np.zeros_like(rr)
    for (m, k, kind), c in zip(labels, coefs):
        z0 = jn_zeros(m, k)[-1]
        nrm = np.sqrt((2*np.pi if m == 0 else np.pi)*jv(m+1, z0)**2/2)
        f = jv(m, z0*rr)/nrm
        if kind == 'cos': f = f*np.cos(m*tt)
        if kind == 'sin': f = f*np.sin(m*tt)
        u += c*f
    return u

# Polar evaluation grid (Gauss–Legendre in r, uniform in theta: rotations are index shifts)
NR, NT = 96, 256
_z, _w = leggauss(NR); RG = (_z+1)/2; WR = _w/2
TG = 2*np.pi*np.arange(NT)/NT
RR, TT = np.meshgrid(RG, TG, indexing='ij')
WPOL = WR[:, None]*RG[:, None]*np.full((1, NT), 2*np.pi/NT)

def load_references(lam):
    df = pd.read_csv(os.path.join(HERE, REF_FILE))
    df = df[np.isclose(df.lam, lam)]
    if df.empty: raise SystemExit(f'No reference at lambda={lam} in {REF_FILE}')
    refs = {}
    for branch, g in df.groupby('branch'):
        labels = list(zip(g.m, g.k, g.kind)); coefs = g.coef.values
        refs['radial' if branch == 'radial' else 'sign-changing'] = fb_eval(labels, coefs, RR, TT)
    return refs

def orbit_distance(u, ref):
    # min over rotations (index shifts) and sign of ||u - g ref|| / ||ref||; reflections are
    # covered because the sign-changing reference is even in theta and the radial one is invariant.
    nref = np.sqrt(np.sum(WPOL*ref**2)); best = np.inf; best_shift = 0
    U = np.fft.fft(u, axis=1); Rf = np.fft.fft(ref, axis=1)
    # cross-correlation over theta for every r, weighted by r-weights
    corr = np.real(np.fft.ifft(U*np.conj(Rf), axis=1))           # corr[i, s] = sum_t u(t+s) ref(t)
    cross = (WR*RG)[:, None]*corr*(2*np.pi/NT)
    cross = cross.sum(axis=0)                                     # <u, rot_s ref>
    nu2 = np.sum(WPOL*u**2)
    d2 = nu2 + nref**2 - 2*np.abs(cross)                          # |cross| covers u -> -u
    s = int(np.argmin(d2))
    return np.sqrt(max(d2[s], 0.))/nref, s

def nodal_domains(u_cart, inside):
    mx = np.max(np.abs(u_cart[inside]))
    pos = inside & (u_cart > 1e-3*mx); neg = inside & (u_cart < -1e-3*mx)
    count = 0
    for mask in (pos, neg):
        lab, n = ndimage.label(mask)
        sizes = ndimage.sum(mask, lab, range(1, n+1))
        count += int(np.sum(sizes > 0.002*inside.sum()))           # ignore specks near the boundary
    return count

def morse_index(u_pol, lam, n_r=10, m_max=12):
    # Truncated Morse index of the Galerkin projection of u (full basis, cosine and sine).
    labels = [(m, k, kind) for m in range(m_max+1) for k in range(1, n_r+1)
              for kind in (['radial'] if m == 0 else ['cos', 'sin'])]
    B = np.column_stack([fb_eval([l], [1.], RR, TT).ravel() for l in labels])
    w = WPOL.ravel(); a = B.T@(w*u_pol.ravel())
    mu = np.array([jn_zeros(m, k)[-1]**2 for m, k, _ in labels])
    up = B@a
    H = np.diag(mu-lam) - 3*B.T@((w*up**2)[:, None]*B)
    hv = np.linalg.eigvalsh(H); tol = 1e-3*np.max(np.abs(hv))
    return int(np.sum(hv < -tol)), int(np.sum(np.abs(hv) <= tol))

# ---------------------------------------------------------------- PINN
def run_seed(seed):
    import torch
    from torch import nn
    torch.set_num_threads(1)
    torch.manual_seed(seed); np.random.seed(seed)
    dt = torch.float64

    class PINN(nn.Module):
        def __init__(self, width=48, depth=3):
            super().__init__()
            layers = []; d = 2
            for _ in range(depth): layers += [nn.Linear(d, width), nn.Tanh()]; d = width
            layers.append(nn.Linear(d, 1)); self.net = nn.Sequential(*layers)
        def forward(self, x):
            if FORM == 'nehari-sym':
                return (1-(x**2).sum(dim=1, keepdim=True))*x[:, :1]*self.net(x**2)
            n = self.net(x)
            if FORM == 'nehari-odd':
                n = n - self.net(x*torch.tensor([-1., 1.], dtype=x.dtype))
            return (1-(x**2).sum(dim=1, keepdim=True))*n

    def sample(n):
        r = torch.sqrt(torch.rand(n, 1, dtype=dt)); t = 2*np.pi*torch.rand(n, 1, dtype=dt)
        return torch.cat([r*torch.cos(t), r*torch.sin(t)], 1)

    def derivs(model, x):
        x = x.detach().clone().requires_grad_(True)
        v = model(x)
        g = torch.autograd.grad(v, x, torch.ones_like(v), create_graph=True)[0]
        lap = sum(torch.autograd.grad(g[:, j:j+1], x, torch.ones_like(v), create_graph=True)[0][:, j:j+1]
                  for j in range(2))
        return v, g, lap

    def nehari_scale(v, g, w=None):
        # t^2 = int(|grad v|^2 - lam v^2) / int v^4 ; weights w (quadrature) or uniform (Monte Carlo)
        w = torch.ones_like(v) if w is None else w
        return torch.sqrt(torch.relu((w*((g**2).sum(1, keepdim=True) - LAM*v**2)).sum()) / (w*v**4).sum())

    def residual(model, x, t=None):
        v, g, lap = derivs(model, x)
        if FORM.startswith('nehari'):
            t = nehari_scale(v, g) if t is None else t
            v, lap = t*v, t*lap
        return lap+LAM*v+v**3, v, lap

    def loss_fn(model, x):
        rho, u, _ = residual(model, x)
        loss = (rho**2).mean()
        if FORM == 'floor':
            norm2 = np.pi*(u**2).mean()                           # Monte Carlo ||u||_L2^2 on the disk
            loss = loss + ALPHA*torch.relu(C_MIN-norm2)**2
        if FORM == 'nehari-deflate':
            ur = u_rad(x)
            for sgn in (1., -1.):
                d2 = np.pi*((u-sgn*ur)**2).mean()
                loss = loss*(1/d2 + SIGMA)**2
        return loss

    if FORM == 'nehari-deflate':
        ref = pd.read_csv(os.path.join(HERE, REF_FILE))
        ref = ref[np.isclose(ref.lam, LAM) & (ref.branch == 'radial')]
        zk = torch.tensor([jn_zeros(0, k)[-1] for k in ref.k], dtype=dt)
        ck = torch.tensor(ref.coef.values/np.sqrt(np.pi*jv(1, zk.numpy())**2), dtype=dt)
        def u_rad(x):
            r = torch.sqrt((x.detach()**2).sum(1, keepdim=True))
            return (torch.special.bessel_j0(r*zk)*ck).sum(1, keepdim=True)

    t0 = time.perf_counter()
    model = PINN().to(dt)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for ep in range(ADAM_EPOCHS):
        opt.zero_grad(); loss = loss_fn(model, sample(BATCH)); loss.backward(); opt.step()
    xf = sample(N_FIXED)
    lb = torch.optim.LBFGS(model.parameters(), max_iter=LBFGS_ITERS, history_size=50,
                           line_search_fn='strong_wolfe', tolerance_grad=1e-12, tolerance_change=1e-15)
    def closure():
        lb.zero_grad(); l = loss_fn(model, xf); l.backward(); return l
    lb.step(closure)
    final_loss = float(loss_fn(model, xf).detach())

    # Final Nehari scale from polar quadrature (not Monte Carlo), then evaluate u = t v.
    xp = torch.tensor(np.column_stack([(RR*np.cos(TT)).ravel(), (RR*np.sin(TT)).ravel()]), dtype=dt)
    t_final = None
    if FORM.startswith('nehari'):
        v, gv, _ = derivs(model, xp)
        t_final = nehari_scale(v, gv, torch.tensor(WPOL.reshape(-1, 1), dtype=dt)).detach()
    scale = 1. if t_final is None else float(t_final)
    # independent test points: strong residual relative to ||Delta u||
    g = torch.Generator().manual_seed(10_000+seed)
    r = torch.sqrt(torch.rand(4000, 1, dtype=dt, generator=g)); t = 2*np.pi*torch.rand(4000, 1, dtype=dt, generator=g)
    rho, _, lap = residual(model, torch.cat([r*torch.cos(t), r*torch.sin(t)], 1), t_final)
    rel_res = float((torch.sqrt((rho**2).mean())/torch.sqrt((lap**2).mean())).detach())
    with torch.no_grad():
        u_pol = scale*model(xp).numpy().reshape(NR, NT)
        gx = np.linspace(-1, 1, 201); X, Y = np.meshgrid(gx, gx)
        u_cart = scale*model(torch.tensor(np.column_stack([X.ravel(), Y.ravel()]), dtype=dt)).numpy().reshape(X.shape)
    return dict(seed=seed, u_pol=u_pol, u_cart=u_cart, rel_strong_residual=rel_res,
                final_loss=final_loss, seconds=time.perf_counter()-t0)

# ---------------------------------------------------------------- driver
if __name__ == '__main__':
    os.chdir(HERE)
    refs = load_references(LAM)
    t0 = time.perf_counter()
    with Pool(min(6, N_SEEDS)) as pool:
        runs = pool.map(run_seed, range(N_SEEDS))
    print(f'training: {time.perf_counter()-t0:.0f} s wall for {N_SEEDS} seeds')

    gx = np.linspace(-1, 1, 201); X, Y = np.meshgrid(gx, gx); inside = X**2+Y**2 < 0.98**2
    rows = []
    for run in runs:
        u = run['u_pol']; L2 = np.sqrt(np.sum(WPOL*u**2))
        row = dict(seed=run['seed'], L2=L2, rel_strong_residual=run['rel_strong_residual'],
                   final_loss=run['final_loss'], seconds=run['seconds'])
        for name, ref in refs.items():
            row[f'dist_{name}'], _ = orbit_distance(u, ref)
        if L2 < 0.5:
            label = 'trivial'
        elif run['rel_strong_residual'] > RES_TOL:
            label = 'unresolved'
        else:
            name = min(refs, key=lambda n: row[f'dist_{n}'])
            label = name if row[f'dist_{name}'] < MATCH_TOL else 'other'
        row['label'] = label
        if L2 >= 0.5:
            uc = run['u_cart']
            row['sign'] = 'one-signed' if (uc[inside].min() > -1e-3*np.abs(uc).max() or
                                            uc[inside].max() < 1e-3*np.abs(uc).max()) else 'sign-changing'
            row['nodal_domains'] = nodal_domains(uc, inside)
            row['morse_index'], row['near_zero'] = morse_index(u, LAM)
        rows.append(row)
    df = pd.DataFrame(rows)
    tag = f'{FORM}_lam{LAM:g}'
    df.to_csv(f'rd2_unanchored_{tag}.csv', index=False)
    pd.set_option('display.width', 200)
    print(df.drop(columns=['seconds']).to_string(float_format='%.3g'))
    print('\nDiscovery distribution:'); print(df.label.value_counts().to_string())
    print(f'median seconds per seed: {df.seconds.median():.0f}')

    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    n = len(runs); cols = 6; rws = int(np.ceil(n/cols))
    fig, axs = plt.subplots(rws, cols, figsize=(2.2*cols, 2.3*rws))
    for ax, run, row in zip(axs.ravel(), runs, rows):
        uc = np.where(X**2+Y**2 <= 1, run['u_cart'], np.nan); v = np.nanmax(np.abs(uc)) or 1
        ax.imshow(uc, extent=(-1, 1, -1, 1), origin='lower', cmap='coolwarm', vmin=-v, vmax=v)
        ax.set_title(f"s{row['seed']}: {row['label']}\nres {row['rel_strong_residual']:.1e}", fontsize=7)
        ax.axis('off')
    for ax in axs.ravel()[n:]: ax.axis('off')
    plt.tight_layout(); plt.savefig(f'rd2_unanchored_{tag}.png', dpi=130)
    print(f'saved rd2_unanchored_{tag}.csv and .png')
