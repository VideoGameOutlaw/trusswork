package linalg

import (
	"fmt"
	"math"
	"sort"
)

// EigenMode holds a single buckling load factor and corresponding normalized mode shape.
type EigenMode struct {
	Lambda float64   // Buckling load factor (smallest positive eigenvalues of K * phi = lambda * B * phi)
	Vector []float64 // Mode shape normalized so max_i |phi_i| = 1
}

// LanczosBuckling computes the smallest positive generalized eigenvalues lambda > 0
// of K * phi = lambda * B * phi, where K is symmetric positive definite and B is symmetric
// (typically B = -K_g, the compressive geometric stiffness matrix).
//
// It transforms the problem via Skyline Cholesky K = L * L^T into the symmetric standard
// eigenproblem (L^{-1} B L^{-T}) y = mu * y with mu = 1 / lambda and phi = L^{-T} y,
// then runs the symmetric Lanczos method with full DGKS reorthogonalization to capture
// the largest positive eigenvalues mu accurately.
func LanczosBuckling(kMat, bMat *CSR, numModes int) ([]EigenMode, error) {
	if kMat.Rows != kMat.Cols || bMat.Rows != kMat.Rows || bMat.Cols != kMat.Cols {
		return nil, fmt.Errorf("lanczos: dimension mismatch K=%dx%d B=%dx%d", kMat.Rows, kMat.Cols, bMat.Rows, bMat.Cols)
	}
	n := kMat.Rows
	if n == 0 || numModes <= 0 {
		return nil, fmt.Errorf("lanczos: invalid size n=%d numModes=%d", n, numModes)
	}
	if numModes > n {
		numModes = n
	}

	chol, err := FactorizeSkylineRCM(kMat)
	if err != nil {
		return nil, fmt.Errorf("lanczos: %w", err)
	}

	// Choose Krylov subspace dimension m.
	m := 4*numModes + 16
	if m < 30 {
		m = 30
	}
	if m > n {
		m = n
	}

	// Deterministic starting vector rich in all frequencies.
	q := make([][]float64, 0, m+1)
	v0 := make([]float64, n)
	for i := 0; i < n; i++ {
		v0[i] = math.Sin(float64(i+1)*1.61803398875) + 0.5*math.Cos(float64(i+1)*0.7320508)
	}
	n0 := Norm2(v0)
	for i := range v0 {
		v0[i] /= n0
	}
	q = append(q, v0)

	alpha := make([]float64, 0, m)
	beta := make([]float64, 0, m)
	buf := make([]float64, n)

	// Operator applyOp(y) = L^{-1} * B * L^{-T} * y.
	applyOp := func(y []float64) []float64 {
		z := chol.SolveLT(y)
		bMat.MulVec(z, buf)
		return chol.SolveL(buf)
	}

	for j := 0; j < m; j++ {
		w := applyOp(q[j])
		aj := Dot(q[j], w)
		alpha = append(alpha, aj)

		for i := 0; i < n; i++ {
			w[i] -= aj * q[j][i]
		}
		if j > 0 {
			bjPrev := beta[j-1]
			for i := 0; i < n; i++ {
				w[i] -= bjPrev * q[j-1][i]
			}
		}

		// Full double Modified Gram-Schmidt (DGKS) reorthogonalization.
		for pass := 0; pass < 2; pass++ {
			for k := 0; k <= j; k++ {
				h := Dot(q[k], w)
				for i := 0; i < n; i++ {
					w[i] -= h * q[k][i]
				}
			}
		}

		bj := Norm2(w)
		if bj < 1e-13 {
			// Invariant subspace found; stop early if we have enough vectors or restart with an orthogonal vector.
			if j+1 >= numModes {
				break
			}
			// Generate a deterministic vector orthogonal to q[0..j].
			found := false
			for seed := 0; seed < n; seed++ {
				for i := range w {
					w[i] = 0
				}
				w[(seed*7+j)%n] = 1.0
				for pass := 0; pass < 2; pass++ {
					for k := 0; k <= j; k++ {
						h := Dot(q[k], w)
						for i := 0; i < n; i++ {
							w[i] -= h * q[k][i]
						}
					}
				}
				bj = Norm2(w)
				if bj > 1e-10 {
					found = true
					break
				}
			}
			if !found {
				break
			}
			// Orthogonal restart enters tridiagonal matrix with zero off-diagonal coupling.
			beta = append(beta, 0)
			for i := range w {
				w[i] /= bj
			}
			q = append(q, w)
			continue
		}

		if j+1 < m {
			beta = append(beta, bj)
			for i := range w {
				w[i] /= bj
			}
			q = append(q, w)
		}
	}

	kDim := len(alpha)
	// Build dense kDim x kDim symmetric tridiagonal matrix T and solve via Jacobi eigensolver.
	tMat := make([]float64, kDim*kDim)
	for i := 0; i < kDim; i++ {
		tMat[i*kDim+i] = alpha[i]
		if i+1 < kDim && i < len(beta) {
			tMat[i*kDim+(i+1)] = beta[i]
			tMat[(i+1)*kDim+i] = beta[i]
		}
	}

	eigVals, eigVecs := symmetricJacobi(tMat, kDim)

	// Collect positive eigenvalues mu > 0 sorted in descending order (smallest positive lambda = 1/mu).
	type candidate struct {
		mu  float64
		col int
	}
	var cands []candidate
	for c, mu := range eigVals {
		if mu > 1e-12 {
			cands = append(cands, candidate{mu: mu, col: c})
		}
	}
	sort.Slice(cands, func(i, j int) bool {
		return cands[i].mu > cands[j].mu
	})

	if len(cands) == 0 {
		return nil, fmt.Errorf("lanczos: no positive buckling modes found (structure may be in pure tension)")
	}
	if len(cands) > numModes {
		cands = cands[:numModes]
	}

	modes := make([]EigenMode, 0, len(cands))
	for _, cand := range cands {
		// Reconstruct y = Q * s_col, then phi = L^{-T} * y.
		y := make([]float64, n)
		for j := 0; j < kDim; j++ {
			sj := eigVecs[j*kDim+cand.col]
			qj := q[j]
			for i := 0; i < n; i++ {
				y[i] += sj * qj[i]
			}
		}
		phi := chol.SolveLT(y)
		normalizeMaxAbs(phi)
		modes = append(modes, EigenMode{
			Lambda: 1.0 / cand.mu,
			Vector: phi,
		})
	}
	return modes, nil
}

// InverseIterationBuckling computes the smallest-magnitude generalized eigenmodes
// of K * phi = lambda * B * phi using inverse power iteration with K-orthogonal deflation.
// When all non-zero eigenvalues of B are positive (pure compression), it converges directly
// to the critical buckling modes.
func InverseIterationBuckling(kMat, bMat *CSR, numModes int, maxIter int, tol float64) ([]EigenMode, error) {
	if kMat.Rows != kMat.Cols || bMat.Rows != kMat.Rows || bMat.Cols != kMat.Cols {
		return nil, fmt.Errorf("inverse-iter: dimension mismatch")
	}
	n := kMat.Rows
	if numModes <= 0 || n == 0 {
		return nil, fmt.Errorf("inverse-iter: invalid parameters")
	}
	if maxIter <= 0 {
		maxIter = 500
	}
	if tol <= 0 {
		tol = 1e-10
	}

	chol, err := FactorizeSkylineRCM(kMat)
	if err != nil {
		return nil, fmt.Errorf("inverse-iter: %w", err)
	}

	// Store previously converged modes normalized in the K-inner product: phi_i^T K phi_i = 1.
	var prevPhi [][]float64
	var prevKPhi [][]float64
	modes := make([]EigenMode, 0, numModes)

	kPhi := make([]float64, n)
	bPhi := make([]float64, n)

	for modeIdx := 0; modeIdx < numModes; modeIdx++ {
		phi := make([]float64, n)
		for i := 0; i < n; i++ {
			phi[i] = math.Sin(float64(i+1)*1.37+float64(modeIdx)*2.13) + 0.3*math.Cos(float64(i+1)*0.57)
		}

		// K-orthogonalize against previous modes.
		kOrthogonalize(phi, prevPhi, prevKPhi)
		kMat.MulVec(phi, kPhi)
		kn := math.Sqrt(Dot(phi, kPhi))
		if kn == 0 {
			break
		}
		for i := range phi {
			phi[i] /= kn
		}

		prevLambda := math.Inf(1)
		var lambda float64
		for iter := 0; iter < maxIter; iter++ {
			bMat.MulVec(phi, bPhi)
			next := chol.Solve(bPhi)
			kOrthogonalize(next, prevPhi, prevKPhi)

			kMat.MulVec(next, kPhi)
			kn2 := Dot(next, kPhi)
			if kn2 <= 1e-30 {
				return nil, fmt.Errorf("inverse-iter: deflated subspace exhausted at mode %d", modeIdx+1)
			}
			kn = math.Sqrt(kn2)
			for i := range next {
				next[i] /= kn
			}
			phi = next

			kMat.MulVec(phi, kPhi)
			bMat.MulVec(phi, bPhi)
			denom := Dot(phi, bPhi)
			if math.Abs(denom) < 1e-30 {
				return nil, fmt.Errorf("inverse-iter: zero geometric stiffness Rayleigh denominator")
			}
			lambda = Dot(phi, kPhi) / denom

			if iter > 2 && math.Abs(lambda-prevLambda) <= tol*math.Abs(lambda) {
				break
			}
			prevLambda = lambda
		}

		// Record K-normalized mode for deflation.
		phiCopy := make([]float64, n)
		copy(phiCopy, phi)
		kMat.MulVec(phiCopy, kPhi)
		kPhiCopy := make([]float64, n)
		copy(kPhiCopy, kPhi)
		prevPhi = append(prevPhi, phiCopy)
		prevKPhi = append(prevKPhi, kPhiCopy)

		outPhi := make([]float64, n)
		copy(outPhi, phi)
		normalizeMaxAbs(outPhi)
		modes = append(modes, EigenMode{
			Lambda: lambda,
			Vector: outPhi,
		})
	}

	return modes, nil
}

func kOrthogonalize(v []float64, prevPhi, prevKPhi [][]float64) {
	for pass := 0; pass < 2; pass++ {
		for m := range prevPhi {
			proj := Dot(v, prevKPhi[m])
			pm := prevPhi[m]
			for i := range v {
				v[i] -= proj * pm[i]
			}
		}
	}
}

func normalizeMaxAbs(v []float64) {
	maxVal := 0.0
	maxIdx := 0
	for i, val := range v {
		if a := math.Abs(val); a > maxVal {
			maxVal = a
			maxIdx = i
		}
	}
	if maxVal == 0 {
		return
	}
	scale := maxVal
	if v[maxIdx] < 0 {
		scale = -maxVal
	}
	for i := range v {
		v[i] /= scale
	}
}

// symmetricJacobi computes all eigenvalues and eigenvectors of a small n x n symmetric dense matrix.
// Returns (eigenvalues, eigenvectors column-major stored row-major as V[row*n + col]).
func symmetricJacobi(aIn []float64, n int) ([]float64, []float64) {
	a := make([]float64, n*n)
	copy(a, aIn)
	v := make([]float64, n*n)
	for i := 0; i < n; i++ {
		v[i*n+i] = 1.0
	}

	maxSweeps := 100
	for sweep := 0; sweep < maxSweeps; sweep++ {
		offNorm := 0.0
		for p := 0; p < n; p++ {
			for q := p + 1; q < n; q++ {
				val := a[p*n+q]
				offNorm += val * val
			}
		}
		if offNorm < 1e-28 {
			break
		}

		for p := 0; p < n; p++ {
			for q := p + 1; q < n; q++ {
				apq := a[p*n+q]
				if math.Abs(apq) < 1e-16 {
					continue
				}
				app := a[p*n+p]
				aqq := a[q*n+q]
				tau := (aqq - app) / (2.0 * apq)
				var t float64
				if tau >= 0 {
					t = 1.0 / (tau + math.Sqrt(1.0+tau*tau))
				} else {
					t = -1.0 / (-tau + math.Sqrt(1.0+tau*tau))
				}
				c := 1.0 / math.Sqrt(1.0+t*t)
				s := t * c

				a[p*n+p] = app - t*apq
				a[q*n+q] = aqq + t*apq
				a[p*n+q] = 0
				a[q*n+p] = 0

				for r := 0; r < n; r++ {
					if r == p || r == q {
						continue
					}
					arp := a[r*n+p]
					arq := a[r*n+q]
					nrp := c*arp - s*arq
					nrq := s*arp + c*arq
					a[r*n+p] = nrp
					a[p*n+r] = nrp
					a[r*n+q] = nrq
					a[q*n+r] = nrq
				}
				for r := 0; r < n; r++ {
					vrp := v[r*n+p]
					vrq := v[r*n+q]
					v[r*n+p] = c*vrp - s*vrq
					v[r*n+q] = s*vrp + c*vrq
				}
			}
		}
	}

	evals := make([]float64, n)
	for i := 0; i < n; i++ {
		evals[i] = a[i*n+i]
	}
	return evals, v
}
