package linalg

import (
	"fmt"
	"math"
)

// SkylineFactor stores the lower-triangular Cholesky factor L (A = L * L^T)
// of a symmetric positive-definite sparse matrix in row-oriented skyline (profile) format,
// optionally with a symmetric permutation P (P * A * P^T = L * L^T).
type SkylineFactor struct {
	N        int
	perm     []int     // perm[newIdx] = oldIdx; nil if identity
	firstCol []int     // firstCol[i] = first non-zero column index in row i (<= i)
	rowOff   []int     // rowOff[i] = start index of row i in data; length N+1
	data     []float64 // lower triangle values stored row-by-row from firstCol[i] to i
}

// FactorizeSkyline computes the exact Cholesky factorization A = L * L^T
// of a symmetric positive-definite CSR matrix using skyline storage in its current ordering.
func FactorizeSkyline(a *CSR) (*SkylineFactor, error) {
	return factorizeSkylineWithPerm(a, nil)
}

// FactorizeSkylineRCM automatically selects Reverse Cuthill-McKee ordering if it reduces
// the skyline profile, and computes the exact Cholesky factorization P*A*P^T = L*L^T.
func FactorizeSkylineRCM(a *CSR) (*SkylineFactor, error) {
	if a.Rows <= 8 {
		return factorizeSkylineWithPerm(a, nil)
	}
	origProfile := a.ProfileSize()
	perm := RCMOrder(a)
	pa := a.PermuteSymmetric(perm)
	if pa.ProfileSize() < origProfile {
		return factorizeSkylineWithPerm(pa, perm)
	}
	return factorizeSkylineWithPerm(a, nil)
}

func factorizeSkylineWithPerm(a *CSR, perm []int) (*SkylineFactor, error) {
	if a.Rows != a.Cols {
		return nil, fmt.Errorf("cholesky: matrix must be square (%dx%d)", a.Rows, a.Cols)
	}
	n := a.Rows
	firstCol := make([]int, n)
	rowOff := make([]int, n+1)

	for i := 0; i < n; i++ {
		first := i
		for k := a.RowPtr[i]; k < a.RowPtr[i+1]; k++ {
			c := a.ColIdx[k]
			if c < first {
				first = c
			}
		}
		firstCol[i] = first
		rowOff[i+1] = rowOff[i] + (i - first + 1)
	}

	data := make([]float64, rowOff[n])
	// Populate lower triangle of A into skyline array.
	for i := 0; i < n; i++ {
		fc := firstCol[i]
		off := rowOff[i]
		for k := a.RowPtr[i]; k < a.RowPtr[i+1]; k++ {
			c := a.ColIdx[k]
			if c <= i {
				data[off+(c-fc)] = a.Values[k]
			}
		}
	}

	// Row-oriented Cholesky (Banachiewicz / Cholesky-Crout on skyline):
	// For i = 0..n-1:
	//   For j = firstCol[i]..i-1:
	//     L[i,j] = (A[i,j] - sum_{k=max(firstCol[i], firstCol[j])}^{j-1} L[i,k]*L[j,k]) / L[j,j]
	//   L[i,i] = sqrt(A[i,i] - sum_{k=firstCol[i]}^{i-1} L[i,k]^2)
	for i := 0; i < n; i++ {
		fci := firstCol[i]
		offI := rowOff[i]
		rowI := data[offI : rowOff[i+1]]

		var diagSum float64
		for j := fci; j < i; j++ {
			fcj := firstCol[j]
			offJ := rowOff[j]
			rowJ := data[offJ : rowOff[j+1]]

			kStart := fci
			if fcj > kStart {
				kStart = fcj
			}
			var dot float64
			// Tight inner loop with slice offsets.
			iIdx := kStart - fci
			jIdx := kStart - fcj
			count := j - kStart
			for m := 0; m < count; m++ {
				dot += rowI[iIdx+m] * rowJ[jIdx+m]
			}
			diagJ := rowJ[j-fcj]
			lij := (rowI[j-fci] - dot) / diagJ
			rowI[j-fci] = lij
			diagSum += lij * lij
		}

		pivot := rowI[i-fci] - diagSum
		if pivot <= 0 || math.IsNaN(pivot) || math.IsInf(pivot, 0) {
			return nil, fmt.Errorf("cholesky: matrix is not positive definite at pivot %d (value=%g)", i, pivot)
		}
		rowI[i-fci] = math.Sqrt(pivot)
	}

	return &SkylineFactor{
		N:        n,
		perm:     perm,
		firstCol: firstCol,
		rowOff:   rowOff,
		data:     data,
	}, nil
}

// Solve solves A * x = b using the precomputed Cholesky factor and returns x.
func (f *SkylineFactor) Solve(b []float64) []float64 {
	n := f.N
	y := make([]float64, n)
	if f.perm != nil {
		for i := 0; i < n; i++ {
			y[i] = b[f.perm[i]]
		}
	} else {
		copy(y, b)
	}

	f.solveLInPlace(y)
	f.solveLTInPlace(y)

	if f.perm != nil {
		x := make([]float64, n)
		for i := 0; i < n; i++ {
			x[f.perm[i]] = y[i]
		}
		return x
	}
	return y
}

// SolveL solves L * y = P * b (in permuted space if RCM was used) and returns y.
// This is used by the Lanczos generalized eigensolver for the symmetric operator L^{-1} B L^{-T}.
func (f *SkylineFactor) SolveL(b []float64) []float64 {
	n := f.N
	y := make([]float64, n)
	if f.perm != nil {
		for i := 0; i < n; i++ {
			y[i] = b[f.perm[i]]
		}
	} else {
		copy(y, b)
	}
	f.solveLInPlace(y)
	return y
}

// SolveLT solves L^T * z = y and maps back via P^T so that x = P^T * L^{-T} * y.
// Together with SolveL: x = SolveLT(SolveL(b)) solves A * x = b,
// and A = (P^T L) (L^T P), so SolveL applies (P^T L)^{-1} and SolveLT applies (L^T P)^{-1}.
func (f *SkylineFactor) SolveLT(y []float64) []float64 {
	n := f.N
	z := make([]float64, n)
	copy(z, y)
	f.solveLTInPlace(z)
	if f.perm != nil {
		x := make([]float64, n)
		for i := 0; i < n; i++ {
			x[f.perm[i]] = z[i]
		}
		return x
	}
	return z
}

func (f *SkylineFactor) solveLInPlace(y []float64) {
	n := f.N
	for i := 0; i < n; i++ {
		fc := f.firstCol[i]
		row := f.data[f.rowOff[i]:f.rowOff[i+1]]
		sum := y[i]
		count := i - fc
		for m := 0; m < count; m++ {
			sum -= row[m] * y[fc+m]
		}
		y[i] = sum / row[count]
	}
}

func (f *SkylineFactor) solveLTInPlace(x []float64) {
	n := f.N
	// Backward substitution with row-oriented L:
	// Process i from n-1 down to 0, scattering x[i] into earlier entries x[fc..i-1].
	for i := n - 1; i >= 0; i-- {
		fc := f.firstCol[i]
		row := f.data[f.rowOff[i]:f.rowOff[i+1]]
		count := i - fc
		xi := x[i] / row[count]
		x[i] = xi
		if xi != 0 {
			for m := 0; m < count; m++ {
				x[fc+m] -= row[m] * xi
			}
		}
	}
}

// StorageSize returns the number of float64 entries stored in the skyline factor.
func (f *SkylineFactor) StorageSize() int {
	return len(f.data)
}

// SolveDenseCholesky solves A * x = b for a small dense row-major SPD matrix A (n x n).
func SolveDenseCholesky(a []float64, b []float64, n int) ([]float64, error) {
	l := make([]float64, n*n)
	for i := 0; i < n; i++ {
		for j := 0; j <= i; j++ {
			sum := a[i*n+j]
			for k := 0; k < j; k++ {
				sum -= l[i*n+k] * l[j*n+k]
			}
			if i == j {
				if sum <= 0 {
					return nil, fmt.Errorf("dense cholesky: non-positive pivot %g at %d", sum, i)
				}
				l[i*n+j] = math.Sqrt(sum)
			} else {
				l[i*n+j] = sum / l[j*n+j]
			}
		}
	}
	y := make([]float64, n)
	for i := 0; i < n; i++ {
		sum := b[i]
		for k := 0; k < i; k++ {
			sum -= l[i*n+k] * y[k]
		}
		y[i] = sum / l[i*n+i]
	}
	x := make([]float64, n)
	for i := n - 1; i >= 0; i-- {
		sum := y[i]
		for k := i + 1; k < n; k++ {
			sum -= l[k*n+i] * x[k]
		}
		x[i] = sum / l[i*n+i]
	}
	return x, nil
}
