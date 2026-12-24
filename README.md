# trusswork

[![Go Version](https://img.shields.io/badge/Go-1.24%2B-00ADD8?logo=go&logoColor=white)](https://go.dev/)
[![Dependencies](https://img.shields.io/badge/dependencies-zero%20(stdlib%20only)-34d399)](#architecture)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Structural Finite Element Analysis (FEA) and SIMP topology optimization in pure standard-library Go**: 2D/3D trusses, Euler–Bernoulli frames, isoparametric Q4 plane-stress/plane-strain elasticity, linear buckling eigenanalysis, and SIMP topology optimization — verified against analytical beam theory and continuum patch tests.

Zero third-party dependencies. Single-binary CLI, clean Go packages, crisp SVG exporters, and a self-contained interactive HTML5/SVG viewer (`web/index.html`).

---

## Visual Output (Generated Directly by `trusswork`)

| SIMP Topology Optimization — MBB Beam | 2D Portal Frame — Bending Moment Diagram |
| :---: | :---: |
| ![SIMP MBB Beam](docs/assets/topopt_mbb.svg) | ![Portal Frame BMD](docs/assets/portal_bmd.svg) |

| 2D Q4 Continuum — von Mises Stress Heatmap | 2D Pratt Bridge Truss — Axial Tension / Compression |
| :---: | :---: |
| ![Q4 von Mises Stress](docs/assets/continuum_vonmises.svg) | ![Pratt Bridge Truss](docs/assets/pratt_truss.svg) |

---

## Capabilities & Architecture

```
trusswork/
├── cmd/trusswork/        # CLI: solve, buckle, continuum, topopt, demo
├── internal/
│   ├── linalg/           # CSR sparse matrices, RCM ordering, Skyline Cholesky, PCG (Jacobi & IC(0)), Lanczos & inverse-iteration eigensolvers
│   ├── frame/            # 2D/3D trusses & Euler-Bernoulli frames, consistent UDL loads, internal force recovery, geometric stiffness Kg
│   ├── continuum/        # 4-node isoparametric Q4 elements, 2x2 Gauss quadrature, plane stress/strain, von Mises & nodal stress averaging
│   ├── topopt/           # SIMP topology optimization, Sigmund sensitivity filter, Optimality Criteria (OC) bisection, MBB/Cantilever/Bridge presets
│   └── render/           # Engineering SVG exporters and self-contained interactive HTML viewer generator
└── web/
    └── index.html        # Zero-dependency interactive FEA & SIMP viewer populated with real solver outputs
```

### 1. Sparse Linear Algebra & Generalized Eigensolvers (`internal/linalg`)
- **CSR Sparse Matrix Assembly**: COO-style accumulator (`Builder`) with duplicate summation, sorted column indices, SpMV, exact Dirichlet submatrix partitioning ($K_{ff}, K_{fc}$), and **Reverse Cuthill–McKee (RCM)** bandwidth/profile reduction.
- **Direct Skyline Cholesky ($L L^T$)**: Row-oriented profile Cholesky factorization with automatic RCM permutation selection (`FactorizeSkylineRCM`), delivering exact direct solves in milliseconds for frames, Q4 meshes, and SIMP iterations.
- **Preconditioned Conjugate Gradient (PCG)**: Supports unpreconditioned CG, Jacobi diagonal preconditioning, and zero-fill **Incomplete Cholesky IC(0)** (`PrecondIC0`).
- **Buckling Generalized Eigensolver**: Solves $K \phi = \lambda (-K_g) \phi$ using both:
  - **Symmetric Lanczos** on the Cholesky-transformed operator $L^{-1}(-K_g)L^{-T}$ with full DGKS double reorthogonalization and exact Jacobi tridiagonal eigensolve (`LanczosBuckling`).
  - **Inverse Power Iteration** with $K$-orthogonal deflation (`InverseIterationBuckling`).

### 2. 2D/3D Truss & Euler–Bernoulli Frame Elements (`internal/frame`)
- Supports `Truss2D` (2 DOFs/node), `Truss3D` (3 DOFs/node), `Frame2D` (3 DOFs/node), and `Frame3D` (6 DOFs/node including torsion and biaxial bending).
- Orthogonal local-to-global transformation matrices $K_{\text{glob}} = T^T K_{\text{loc}} T$.
- Consistent Hermite nodal load vectors for uniform distributed loads (local or global).
- Exact internal force recovery ($N, V, M, T$) and analytical diagram sampling along each member.
- Consistent Euler–Bernoulli geometric stiffness matrix $K_g(N)$ and truss string stiffness for linear buckling eigenanalysis.

### 3. 2D Continuum Q4 Elasticity (`internal/continuum`)
- 4-node isoparametric bilinear quadrilateral (Q4) elements integrated with exact $2 \times 2$ Gauss–Legendre quadrature.
- Both **Plane Stress** ($\sigma_{zz} = 0$) and **Plane Strain** ($\sigma_{zz} = \nu(\sigma_{xx} + \sigma_{yy})$) constitutive matrices.
- Direct Skyline Cholesky or iterative IC(0)-PCG solve.
- Gauss-point and element-centroid stress/strain recovery, von Mises equivalent stress, and area-weighted nodal stress averaging.

### 4. SIMP Topology Optimization (`internal/topopt`)
- Solid Isotropic Material with Penalization:
  $$E_e(\rho_e) = E_{\min} + \rho_e^p (E_0 - E_{\min})$$
- Analytical compliance objective $c(\rho) = U^T K(\rho) U$ and element sensitivities $\frac{\partial c}{\partial \rho_e} = -p \rho_e^{p-1} (E_0 - E_{\min}) u_e^T K_0 u_e$.
- Mesh-independent conic sensitivity filter (Sigmund) eliminating checkerboard instabilities.
- Optimality Criteria (OC) update with bisection on the volume-constraint Lagrange multiplier $\lambda$.
- Precomputed static CSR sparsity pattern for fast zero-allocation stiffness reassembly every iteration.
- Built-in presets: **MBB Beam** (half-symmetry), **Cantilever**, and **Tied-Arch Bridge**.

---

## Analytical Verification & Test Suite

Every numerical module is verified in `go test -race ./...`:

| Benchmark | Analytical Reference | Verified Accuracy |
| :--- | :--- | :--- |
| Cantilever beam tip deflection & rotation | $\delta = \dfrac{PL^3}{3EI}$, $\theta = \dfrac{PL^2}{2EI}$ | Exact to $< 10^{-12}$ relative error |
| Simply supported beam (uniform load $w$) | $\delta = \dfrac{5wL^4}{384EI}$, $M_{\max} = \dfrac{wL^2}{8}$ | Exact to $< 10^{-12}$ relative error |
| Fixed–fixed beam (UDL + central point load) | $\delta = \dfrac{wL^4}{384EI} + \dfrac{PL^3}{192EI}$ | Exact to $< 10^{-12}$ relative error |
| 3D Euler–Bernoulli cantilever (biaxial + torsion) | Exact axial, torsion, $I_z$ & $I_y$ bending | Exact to $< 10^{-11}$ relative error |
| Euler pinned–pinned column buckling | $P_{cr,1} = \dfrac{\pi^2 EI}{L^2}$, $P_{cr,2} = \dfrac{4\pi^2 EI}{L^2}$ | Mode 1 $< 0.1\%$, Mode 2 $< 1\%$ (8 elems) |
| Maxwell–Betti reciprocity theorem (asymmetric frame) | $\mathbf{f}_1^T \mathbf{u}_2 = \mathbf{f}_2^T \mathbf{u}_1$ | $< 10^{-11}$ relative error |
| Irons Q4 patch test (distorted mesh, plane stress & strain) | Constant strain/stress & linear displacement | Machine precision ($< 10^{-13}$) |
| Q4 cantilever Cholesky vs IC(0)-PCG | Agreement + Euler–Bernoulli convergence | $< 10^{-10}$ solver agreement |
| SIMP compliance & volume constraint | Monotonic reduction & $\frac{1}{N_e}\sum \rho_e = V_{\text{frac}}$ | Volume error $< 10^{-3}$ every iteration |

---

## Quick Start

### Build & Test

```bash
go vet ./...
go test -race ./...
go build -o bin/trusswork ./cmd/trusswork
```

### CLI Examples

```bash
# Linear static analysis of a 2D portal frame with Bending Moment Diagram SVG
./bin/trusswork solve --preset portal --moment --svg out/portal.svg

# Linear buckling eigenanalysis of an Euler column (first 3 modes)
./bin/trusswork buckle --preset euler-column --elements 12 --modes 3 --svg out/euler.svg

# 2D Q4 plane-stress cantilever solved via IC(0)-preconditioned CG
./bin/trusswork continuum --preset cantilever --nx 30 --ny 8 --solver pcg --svg out/q4.svg

# SIMP topology optimization of a 60x20 MBB beam
./bin/trusswork topopt --preset mbb --nx 60 --ny 20 --volfrac 0.45 --iters 50 --svg out/mbb.svg

# Regenerate the self-contained interactive viewer (web/index.html)
./bin/trusswork demo --out web/index.html
```

### Interactive Viewer

Open [web/index.html](web/index.html) directly in any browser (no server or internet required) to explore:
- **Truss & Frame** deformed shapes with interactive deformation scaling, BMD/SFD overlays, and element force inspection
- **Buckling Eigenmodes** with mode selection and live modal oscillation animation
- **Q4 Continuum** von Mises heatmaps with Viridis/Inferno/Turbo colormaps and per-element stress inspection
- **SIMP TopOpt** evolution scrubber with Play/Pause animation and compliance convergence curve

---

## License

MIT License — Copyright (c) 2026 VideoGameOutlaw. See [LICENSE](LICENSE).
