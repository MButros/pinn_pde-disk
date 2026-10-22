"""Consistency test for rd2_newton.py: analytic derivatives and Jacobians versus autograd.

For each mode/class combination, builds the solver state of run_seed (seed 0, random weights) and
checks (1) the batched analytic gradient and Laplacian of the network against nested autograd, and
(2) the assembled Jacobians dF/dp and du/dp (per-point Jacobians plus the chain rule through the
global Nehari scale or the minimax peak selection) against torch.autograd.functional.jacobian.
Expected relative errors are at round-off level (about 1e-13). Run after changing rd2_newton.py.

Usage:  python check_jacobians.py
"""
import os, sys, time
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = open(os.path.join(HERE, 'rd2_newton.py')).read()
CASES = [('none', 'x'), ('none', 'd3'), ('minimax1', 'x'), ('minimax2', 'x'), ('minimax2-local', 'x')]

def solver_state(mode, cls):
    # Execute the module header and the body of run_seed up to the iteration loop, which defines
    # p, X, sW, fields, u_and_F and jacobians for this configuration.
    sys.argv = ['rd2_newton.py', '1', '0', mode, cls]
    head = SRC[:SRC.index('def run_seed')]
    body = SRC[SRC.index('def run_seed(seed):')+len('def run_seed(seed):\n'):
               SRC.index('    t0 = time.perf_counter(); mu = 1e-2')]
    g = {'__file__': os.path.join(HERE, 'rd2_newton.py'), '__name__': 'check'}
    exec(head, g); g['seed'] = 0
    exec('\n'.join(l[4:] for l in body.splitlines()), g)
    return g

if __name__ == '__main__':
    sys.path.insert(0, HERE); os.chdir(HERE)
    torch.set_num_threads(1)
    for mode, cls in CASES:
        g = solver_state(mode, cls); p = g['p']
        Xr = g['X'][::97].clone().requires_grad_(True)
        v, gr, lap = g['fields'](p, Xr)
        gv = torch.autograd.grad(v.sum(), Xr, create_graph=True)[0]
        l2 = sum(torch.autograd.grad(gv[:, j].sum(), Xr, retain_graph=True)[0][:, j] for j in range(2))
        t0 = time.perf_counter(); JF, Ju = g['jacobians'](p); tj = time.perf_counter()-t0
        Jr = torch.autograd.functional.jacobian(lambda q: g['u_and_F'](q)[1], p)
        Jur = torch.autograd.functional.jacobian(lambda q: g['u_and_F'](q)[0], p)
        print(f'{mode:9s} {cls:3s}  grad {float((gv-gr).abs().max()):.1e}  lap {float((l2-lap).abs().max()):.1e}  '
              f'dF/dp {float((Jr-JF).abs().max()/Jr.abs().max()):.1e}  du/dp {float((Jur-Ju).abs().max()/Jur.abs().max()):.1e}  '
              f'(analytic Jacobian {tj:.2f} s)')
