# pinn_pde_disk

Code and data for the paper

> M. Butros, *Finding Multiple Solutions of a Semilinear Elliptic Problem with Physics-Informed
> Neural Networks: Nehari and Minimax Projections, Symmetry, and Validation* (2026).

The paper asks whether physics-informed neural networks (PINNs) can find **several** solutions of
the semilinear Dirichlet problem on the unit disk $D$:

$$
\Delta u + \lambda u + u^3 = 0 \quad \text{in } D, \qquad u = 0 \quad \text{on } \partial D .
$$

The problem has many nontrivial solutions for each $\lambda$, and $u \equiv 0$ is an exact zero of
every residual loss. This repository has the Fourier–Bessel Galerkin reference, the PINN
formulations (norm floor, Nehari projection, symmetric networks, deflation, Levenberg–Marquardt
training, and a Li–Zhou minimax projection), and the scripts that confirm independently the two new
solutions (**A** and **B**) that the minimax PINN finds.

## Main results

- **Converged reference.** A Fourier–Bessel Galerkin reference with Morse indices at
  $\lambda = 0, -10$. The 15-mode basis of Butros (2000) overestimates the norm of the
  sign-changing solution by 11%.
- **What each formulation does.** The norm floor fails because the residual has a barrier between
  $u \equiv 0$ and every solution. The Nehari projection finds least-energy solutions, and symmetric
  networks select among them. Deflation fails both in the loss and in weight space.
  Levenberg–Marquardt training reaches residuals of $10^{-4}$.
- **Two new solutions.** From random initializations, the minimax PINN finds two solutions that
  were not in the reference set: A ($\lVert u\rVert = 6.697$) and B ($\lVert u\rVert = 5.518$).
  Both are confirmed by Galerkin refinement up to basis $(22,33)$ and by Chebyshev–Fourier
  collocation.
- **Where they come from.** A and B lie on one branch born in a saddle-node fold at
  $\lambda^* \approx 18.54$. Within the symmetry subspace $X_{\text{odd}}$, this branch is not
  connected to the trivial solution. In the full space it has symmetry-breaking bifurcations at
  $\lambda \approx -1.80$ and $\lambda \approx 12.20$ (converged values; the $(14,21)$ basis
  gives $-1.69$, see `python full_space_spectrum.py n_rad=26 m_max=37`).

## Requirements

Python 3.11 (tested), with

```bash
pip install -r requirements.txt
```

Everything runs on a CPU. The PINN scripts run one seed per process through
`multiprocessing.Pool`, with one thread each. The paper's timings are from an Apple M2 Pro.

## Repository contents

| File | Purpose | Paper |
| --- | --- | --- |
| `Nonlinear_Elliptic_BVP_PINN_Replication.ipynb` | Galerkin reference, convergence and λ studies; summary of every experiment. **§8.2 writes `reference_coefficients.csv`**, which every script reads. | §2, Tables 1–2 |
| `rd2_unanchored.py` | First-order (Adam + L-BFGS) PINN: norm floor, Nehari, deflation, odd and symmetric networks. Also holds the shared evaluation and classification helpers. | Table 3 |
| `rd2_newton.py` | Levenberg–Marquardt PINN: Nehari, deflation in weight space, minimax levels 2 and 3 | Tables 4–6 |
| `check_jacobians.py` | Checks the analytic Jacobians in `rd2_newton.py` against autograd (expected about 1e-13) | §3.5 |
| `higher_references.py` | Higher references in $X_{\text{odd}}$ (D₃ solution, radial-node dipole, μ₅,₁ solution) | §2.3 |
| `morse_odd.py` | Morse indices of the references within $X_{\text{odd}}$ | §2.3 |
| `galerkin_polish.py` | Galerkin Newton started from each PINN field | §4.3 |
| `confirm_new_solutions.py` | Confirms A and B on bases (14,21), (18,27) and (22,33) | §4.3 |
| `collocation_check.py` | Independent check by Chebyshev–Fourier collocation (Trefethen, Program 29) | §4.3 |
| `trace_branches.py` | Pseudo-arclength continuation in $X_{\text{odd}}$, folds and branch points | §4.4 |
| `fold_check.py` | Locates the A–B fold on the (18,27) basis | §4.4 |
| `full_space_spectrum.py` | Full-space Hessian spectrum by parity block and symmetry-breaking bifurcations | §4.4 |
| `plot_solutions.py` | Figure 2 (gallery of solutions at λ = 0) | Fig. 2 |
| `plot_bifurcation.py` | Figure 3 (bifurcation diagram in $X_{\text{odd}}$) | Fig. 3 |

### Data files

| File | Written by | Read by |
| --- | --- | --- |
| `reference_coefficients.csv` | notebook §8.2 | all scripts |
| `reference_higher.csv` | `higher_references.py` | `rd2_newton.py`, polish and confirmation, plots |
| `reference_new.csv` | `confirm_new_solutions.py` | `collocation_check.py`, continuation, plots |
| `rd2_newton_<tag>.csv`, `rd2_newton_<tag>_fields.npz` | `rd2_newton.py` | `galerkin_polish.py`, `confirm_new_solutions.py` |
| `branches_xodd.csv`, `branch_events_xodd.csv` | `trace_branches.py` | `plot_bifurcation.py` |
| `full_space_spectrum.csv`, `full_space_events.csv` | `full_space_spectrum.py` | `plot_bifurcation.py` |

All scripts read and write in the current directory, so run them from the repository root.

The repository already contains the outputs of every run in the paper: the per-seed CSVs
(`rd2_unanchored_*.csv`, `rd2_newton_*.csv`, `*_polished.csv`), the convergence and λ studies,
and the figures (`new_solutions.pdf`, `bifurcation_xodd.pdf`). The notebook's summary sections
(§§9–15) read these files, so it runs without repeating the PINN experiments. Of the large
`*_fields.npz` files, only `rd2_newton_minimax1_lam0_fields.npz` is included, because
`confirm_new_solutions.py` reads it. The others are regenerated by `rd2_newton.py`.

## Reproducing the paper

The steps depend on each other in this order. Times are rough wall-clock figures.

**1. Reference solutions.** Run the notebook through §8.2 to produce `reference_coefficients.csv`.
Then:

```bash
python higher_references.py          # -> reference_higher.csv
python morse_odd.py                  # Morse indices within X_odd: 1, 2, 3, 4
```

**2. First-order PINNs (Table 3).** Usage:
`python rd2_unanchored.py [n_seeds] [lambda] [form]`.

```bash
python rd2_unanchored.py 6  0 floor
python rd2_unanchored.py 24 0 nehari
python rd2_unanchored.py 24 0 nehari-deflate
python rd2_unanchored.py 24 0 nehari-odd
python rd2_unanchored.py 24 0 nehari-sym
python rd2_unanchored.py 24 -10 nehari       # also nehari-sym at lambda = -10
```

**3. Levenberg–Marquardt PINNs and deflation (Table 4).** Usage:
`python rd2_newton.py [n_seeds] [lambda] [deflate] [class] [first_seed]`.

```bash
python check_jacobians.py                    # run after any change to rd2_newton.py
python rd2_newton.py 24 0   none x
python rd2_newton.py 24 0   none d3
python rd2_newton.py 24 -10 none x
python rd2_newton.py 24 0   sc   x           # deflation of +-u_sc in weight space
```

**4. Minimax PINN and the new solutions (Table 5, Figure 2).**

```bash
python rd2_newton.py 48 0   minimax1 x       # level 2: D3, radial-node dipole, A, B
python galerkin_polish.py minimax1_lam0 all
python confirm_new_solutions.py              # A = seed 17, B = seed 18 -> reference_new.csv
python collocation_check.py
python rd2_newton.py 24 -10 minimax1 x
python galerkin_polish.py minimax1_lam-10 all lam=-10
python rd2_newton.py 24 0   minimax2 x         # level 3, global peak (stalls)
python rd2_newton.py 24 0   minimax2-energy x  # level 3, Li–Zhou energy phase, then LM
python galerkin_polish.py minimax2-energy_lam0 all
python plot_solutions.py                     # -> new_solutions.pdf
```

**5. Origin of A and B (Figure 3).**

```bash
python trace_branches.py                     # -> branches_xodd.csv, branch_events_xodd.csv
python fold_check.py                         # fold at lambda* ~ 18.537 on (18,27)
python full_space_spectrum.py                # -> full_space_events.csv
python plot_bifurcation.py                   # -> bifurcation_xodd.pdf
```

**6. Sensitivity to network size and node count (Table 6).** The network and the node grid are set
through environment variables. The defaults are a 3×24 network on 48×32 quadrant nodes (1536
nodes).

```bash
PINN_WIDTH=16 python rd2_newton.py 12 0 none x
PINN_DEPTH=2  python rd2_newton.py 12 0 none x
PINN_DEPTH=4  PINN_NQR=64 PINN_NQT=40 python rd2_newton.py 12 0 none x
PINN_WIDTH=32 PINN_NQR=64 PINN_NQT=40 python rd2_newton.py 12 0 none x
PINN_WIDTH=32 PINN_NQR=64 PINN_NQT=40 python rd2_newton.py 12 0 minimax1 x
```

Each `rd2_*` run writes a CSV of per-seed results (residual, nearest reference, distance, Morse
index) and a PNG of the fields. Output files are tagged by form, class, λ and, when they differ
from the defaults, by the network size.

## Reading the results

A run counts as **resolved** if its relative strong residual at 4000 independent points is below
5%. It is **matched** if it also lies within 10% (relative $L^2$, minimized over rotations and
$u \mapsto -u$) of a reference. A solution not in the reference set is accepted only after Galerkin
Newton, started from the PINN field, converges near it on a sequence of growing bases. Section 5 of
the paper explains why a small PINN residual alone does not certify a solution.

## Related work

The same methods are being ported to the Koch snowflake and the Sierpinski gasket, where Neuberger,
Sieben and Swift (SIAM J. Appl. Dyn. Syst. 5 (2006) 476–507) studied symmetry and branch following
for this equation. Those results will be reported separately.

## Citation

```bibtex
@unpublished{Butros2026PINN,
  author = {Michael Butros},
  title  = {Finding Multiple Solutions of a Semilinear Elliptic Problem with Physics-Informed
            Neural Networks: Nehari and Minimax Projections, Symmetry, and Validation},
  year   = {2026},
  note   = {Preprint}
}
```

## License

Released under the [MIT License](LICENSE). If you use this code or data, please cite the paper
(see [Citation](#citation)).

## Contact

Michael Butros, H. Milton Stewart School of Industrial and Systems Engineering, Georgia Institute
of Technology — <mbutros7@gatech.edu>
