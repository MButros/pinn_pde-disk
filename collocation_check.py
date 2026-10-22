"""Independent confirmation by Chebyshev–Fourier spectral collocation on the disk.

A discretization unrelated to the Fourier–Bessel Galerkin method used elsewhere: point values on a
polar grid (Trefethen, Spectral Methods in MATLAB, Program 29: Chebyshev in r on [-1, 1] folded at
r = 0, Fourier in theta), with Newton applied to the collocation equations
    Delta u + lambda u + u^3 = 0 at interior nodes,   u = 0 at r = 1.
Each solution (u_sc, the D3 solution odd-m3, new-A, new-B at lambda = 0) is interpolated from its
Galerkin reference onto the grid, Newton is run, and the grid is refined. Reported per grid: Newton
convergence, max nodal residual, ||u||_L2 (Clenshaw–Curtis/trapezoid quadrature), and the relative
max-norm difference to the Galerkin reference evaluated at the same nodes. Convergence under grid
refinement shows as this difference falling to the accuracy of the Galerkin reference.

Usage:  python collocation_check.py
"""
import sys
import numpy as np, pandas as pd
sys.argv = sys.argv[:1]                     # rd2_unanchored parses sys.argv at import
import rd2_unanchored as R

LAM = 0.
GRIDS = [(31, 40), (41, 56), (55, 72)]      # (N Chebyshev points on [-1, 1], N odd; M Fourier, M even)
SOLUTIONS = {'u_sc': ('reference_coefficients.csv', 'angular'), 'odd-m3': ('reference_higher.csv', 'odd-m3'),
             'new-A': ('reference_new.csv', 'new-A'), 'new-B': ('reference_new.csv', 'new-B')}

def cheb(N):
    x = np.cos(np.pi*np.arange(N+1)/N); c = np.r_[2, np.ones(N-1), 2]*(-1)**np.arange(N+1)
    X = np.tile(x, (N+1, 1)).T; dX = X-X.T
    D = np.outer(c, 1/c)/(dX+np.eye(N+1)); D -= np.diag(D.sum(1))
    return D, x

def fourier_d2(M):
    h = 2*np.pi/M; k = np.arange(1, M)
    col = np.r_[-np.pi**2/(3*h**2)-1/6, -0.5*(-1)**k/np.sin(h*k/2)**2]
    return np.array([[col[(i-j) % M] for j in range(M)] for i in range(M)])

def disk_laplacian(N, M):
    # Program 29: r in (0, 1] from Chebyshev points on [-1, 1]; u(-r, t) = u(r, t + pi).
    D, x = cheb(N); D2 = D@D; N2 = (N-1)//2
    r = x[1:N2+1]                                            # interior r > 0 (excludes r = 1)
    D1 = D2[1:N2+1, 1:N2+1]; D2b = D2[1:N2+1, N-1:N2:-1]
    E1 = D[1:N2+1, 1:N2+1]; E2 = D[1:N2+1, N-1:N2:-1]
    t = 2*np.pi*np.arange(M)/M; D2t = fourier_d2(M)
    Rinv = np.diag(1/r); Z = np.zeros((M//2, M//2)); I = np.eye(M//2)
    L = (np.kron(D1+Rinv@E1, np.eye(M)) + np.kron(D2b+Rinv@E2, np.block([[Z, I], [I, Z]]))
         + np.kron(Rinv**2, D2t))
    return L, r, t

def clenshaw_weights(N):
    # weights for int_{-1}^{1} f dx at Chebyshev points (Trefethen clencurt)
    th = np.pi*np.arange(N+1)/N; w = np.zeros(N+1); ii = np.arange(1, N); v = np.ones(N-1)
    if N % 2 == 0:
        w[0] = w[N] = 1/(N**2-1)
        for k in range(1, N//2): v -= 2*np.cos(2*k*th[ii])/(4*k**2-1)
        v -= np.cos(N*th[ii])/(N**2-1)
    else:
        w[0] = w[N] = 1/N**2
        for k in range(1, (N-1)//2+1): v -= 2*np.cos(2*k*th[ii])/(4*k**2-1)
    w[ii] = 2*v/N
    return w

def solve(L, u0):
    u = u0.copy()
    for it in range(40):
        F = L@u+LAM*u+u**3; err = np.abs(F).max()
        if err < 1e-9*(1+np.abs(u).max()): return u, True, err, it
        J = L+np.diag(LAM+3*u**2); d = np.linalg.solve(J, F); s = 1.
        while s > 1e-6 and np.abs(L@(u-s*d)+LAM*(u-s*d)+(u-s*d)**3).max() >= err: s /= 2
        u = u-s*d
    F = L@u+LAM*u+u**3
    return u, np.abs(F).max() < 1e-8, np.abs(F).max(), it

if __name__ == '__main__':
    rows = []
    for name, (f, br) in SOLUTIONS.items():
        g = pd.read_csv(f); g = g[(g.branch == br) & np.isclose(g.lam, LAM)]
        lab, coef = list(zip(g.m, g.k, g.kind)), g.coef.values
        for N, M in GRIDS:
            L, r, t = disk_laplacian(N, M)
            Rg, Tg = np.meshgrid(r, t, indexing='ij')
            u_ref = R.fb_eval(lab, coef, Rg.ravel(), Tg.ravel())
            u, ok, err, it = solve(L, u_ref)
            # L2 norm: Clenshaw–Curtis in r on [-1,1] restricted to r>0 nodes (weights * r), trapezoid in theta
            wcc = clenshaw_weights(N)[1:(N-1)//2+1]
            L2 = np.sqrt(np.sum((wcc*r)[:, None]*(2*np.pi/M)*u.reshape(len(r), M)**2))
            d_ref = np.abs(u-u_ref).max()/np.abs(u_ref).max()
            rows.append(dict(solution=name, N=N, M=M, unknowns=len(u), newton_converged=ok, iterations=it,
                             max_residual=err, L2=L2, max_diff_to_galerkin=d_ref))
    out = pd.DataFrame(rows)
    pd.set_option('display.width', 220)
    print(out.to_string(index=False, float_format='%.3g'))
    out.to_csv('collocation_check.csv', index=False)
