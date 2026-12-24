package linalg

import (
	"fmt"
	"math"
)

// Preconditioner selects the preconditioning strategy for PCG.
type Preconditioner int

const (
	PrecondNone Preconditioner = iota
	PrecondJacobi
	PrecondIC0
)

// PCGOptions configures the Preconditioned Conjugate Gradient solver.
type PCGOptions struct {
	Precond Preconditioner
	Tol     float64 // Relative residual tolerance ||r|| / ||b|| (default 1e-10)
	MaxIter int     // Maximum iterations (default max(2*N, 1000))
}

// PCGResult reports the outcome of a PCG solve.
type PCGResult struct {
	X           []float64
	Iterations  int
	RelResidual float64
	Converged   bool
}

// ic0Factor stores the lower-triangular Incomplete Cholesky IC(0) factor
// sharing the lower-triangle sparsity pattern of A.
type ic0Factor struct {
	n      int
	rowPtr []int
	colIdx []int
	values []float64
	diag   []float64
}

func buildIC0(a *CSR) (*ic0Factor, error) {
	n := a.Rows
	// Extract lower triangle pattern (col <= row).
	rowPtr := make([]int, n+1)
	colIdx := make([]int, 0, len(a.Values)/2+n)
	origVals := make([]float64, 0, len(a.Values)/2+n)

	for r := 0; r < n; r++ {
		for k := a.RowPtr[r]; k < a.RowPtr[r+1]; k++ {
			c := a.ColIdx[k]
			if c <= r {
				colIdx = append(colIdx, c)
				origVals = append(origVals, a.Values[k])
			}
		}
		rowPtr[r+1] = len(colIdx)
	}

	// Attempt IC(0) with increasing diagonal shift if zero-fill drops break positivity.
	shifts := []float64{0, 1e-6, 1e-4, 1e-2, 1e-1, 1.0}
	vals := make([]float64, len(origVals))
	diag := make([]float64, n)

	for _, shift := range shifts {
		copy(vals, origVals)
		ok := true

		for i := 0; i < n; i++ {
			startI, endI := rowPtr[i], rowPtr[i+1]
			var diagVal float64
			for p := startI; p < endI; p++ {
				j := colIdx[p]
				if j == i {
					diagVal = vals[p] * (1.0 + shift)
					break
				}
			}

			// Compute off-diagonals L[i, j] for j < i in row i.
			for p := startI; p < endI; p++ {
				j := colIdx[p]
				if j >= i {
					break
				}
				// Dot product over common columns k < j in rows i and j.
				var dot float64
				pi := startI
				pj := rowPtr[j]
				endJ := rowPtr[j+1]
				for pi < p && pj < endJ {
					ci := colIdx[pi]
					cj := colIdx[pj]
					if cj >= j {
						break
					}
					if ci == cj {
						dot += vals[pi] * vals[pj]
						pi++
						pj++
					} else if ci < cj {
						pi++
					} else {
						pj++
					}
				}
				vals[p] = (vals[p] - dot) / diag[j]
			}

			// Compute diagonal L[i, i].
			var sumSq float64
			for p := startI; p < endI; p++ {
				if colIdx[p] < i {
					sumSq += vals[p] * vals[p]
				}
			}
			pivot := diagVal - sumSq
			if pivot <= 1e-15 {
				ok = false
				break
			}
			lii := math.Sqrt(pivot)
			diag[i] = lii
			for p := startI; p < endI; p++ {
				if colIdx[p] == i {
					vals[p] = lii
					break
				}
			}
		}

		if ok {
			return &ic0Factor{
				n:      n,
				rowPtr: rowPtr,
				colIdx: colIdx,
				values: vals,
				diag:   diag,
			}, nil
		}
	}

	return nil, fmt.Errorf("ic0: failed to construct positive-definite incomplete factor")
}

func (f *ic0Factor) apply(r, z []float64) {
	n := f.n
	// Forward solve L * y = r
	for i := 0; i < n; i++ {
		sum := r[i]
		start, end := f.rowPtr[i], f.rowPtr[i+1]
		for p := start; p < end; p++ {
			c := f.colIdx[p]
			if c < i {
				sum -= f.values[p] * z[c]
			}
		}
		z[i] = sum / f.diag[i]
	}
	// Backward solve L^T * x = y (row-oriented scatter)
	for i := n - 1; i >= 0; i-- {
		xi := z[i] / f.diag[i]
		z[i] = xi
		if xi == 0 {
			continue
		}
		start, end := f.rowPtr[i], f.rowPtr[i+1]
		for p := start; p < end; p++ {
			c := f.colIdx[p]
			if c < i {
				z[c] -= f.values[p] * xi
			}
		}
	}
}

// SolvePCG solves A * x = b for a symmetric positive-definite CSR matrix A
// using Preconditioned Conjugate Gradient.
func SolvePCG(a *CSR, b []float64, opts PCGOptions) (PCGResult, error) {
	if a.Rows != a.Cols || a.Rows != len(b) {
		return PCGResult{}, fmt.Errorf("pcg: dimension mismatch A=%dx%d, b=%d", a.Rows, a.Cols, len(b))
	}
	n := a.Rows
	if opts.Tol <= 0 {
		opts.Tol = 1e-10
	}
	if opts.MaxIter <= 0 {
		opts.MaxIter = 2 * n
		if opts.MaxIter < 1000 {
			opts.MaxIter = 1000
		}
	}

	x := make([]float64, n)
	bNorm := Norm2(b)
	if bNorm == 0 {
		return PCGResult{X: x, Iterations: 0, RelResidual: 0, Converged: true}, nil
	}

	var invDiag []float64
	var ic0 *ic0Factor
	precond := opts.Precond

	switch precond {
	case PrecondJacobi:
		diag := a.Diagonal()
		invDiag = make([]float64, n)
		for i, d := range diag {
			if d > 0 {
				invDiag[i] = 1.0 / d
			} else {
				invDiag[i] = 1.0
			}
		}
	case PrecondIC0:
		var err error
		ic0, err = buildIC0(a)
		if err != nil {
			// Fall back to Jacobi if IC(0) fails on a heavily indefinite/shifted matrix.
			precond = PrecondJacobi
			diag := a.Diagonal()
			invDiag = make([]float64, n)
			for i, d := range diag {
				if d > 0 {
					invDiag[i] = 1.0 / d
				} else {
					invDiag[i] = 1.0
				}
			}
		}
	}

	applyPrecond := func(r, z []float64) {
		switch precond {
		case PrecondNone:
			copy(z, r)
		case PrecondJacobi:
			for i := 0; i < n; i++ {
				z[i] = invDiag[i] * r[i]
			}
		case PrecondIC0:
			ic0.apply(r, z)
		}
	}

	r := make([]float64, n)
	copy(r, b)
	z := make([]float64, n)
	applyPrecond(r, z)

	p := make([]float64, n)
	copy(p, z)
	ap := make([]float64, n)

	rzOld := Dot(r, z)
	relRes := Norm2(r) / bNorm

	for iter := 1; iter <= opts.MaxIter; iter++ {
		a.MulVec(p, ap)
		pAp := Dot(p, ap)
		if pAp <= 0 {
			return PCGResult{X: x, Iterations: iter, RelResidual: relRes, Converged: false},
				fmt.Errorf("pcg: non-positive curvature p^T A p = %g at iter %d", pAp, iter)
		}
		alpha := rzOld / pAp
		for i := 0; i < n; i++ {
			x[i] += alpha * p[i]
			r[i] -= alpha * ap[i]
		}
		relRes = Norm2(r) / bNorm
		if relRes <= opts.Tol {
			return PCGResult{X: x, Iterations: iter, RelResidual: relRes, Converged: true}, nil
		}

		applyPrecond(r, z)
		rzNew := Dot(r, z)
		beta := rzNew / rzOld
		for i := 0; i < n; i++ {
			p[i] = z[i] + beta*p[i]
		}
		rzOld = rzNew
	}

	return PCGResult{X: x, Iterations: opts.MaxIter, RelResidual: relRes, Converged: false}, nil
}
