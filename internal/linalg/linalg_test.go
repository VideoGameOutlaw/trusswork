package linalg

import (
	"math"
	"testing"
)

func build1DPoisson(n int) *CSR {
	b := NewBuilder(n, n)
	for i := 0; i < n; i++ {
		b.Add(i, i, 2.0)
		if i > 0 {
			b.Add(i, i-1, -1.0)
		}
		if i+1 < n {
			b.Add(i, i+1, -1.0)
		}
	}
	return b.Build()
}

func build2DPoisson(nx, ny int) *CSR {
	n := nx * ny
	b := NewBuilder(n, n)
	for iy := 0; iy < ny; iy++ {
		for ix := 0; ix < nx; ix++ {
			id := iy*nx + ix
			b.Add(id, id, 4.0)
			if ix > 0 {
				b.Add(id, id-1, -1.0)
			}
			if ix+1 < nx {
				b.Add(id, id+1, -1.0)
			}
			if iy > 0 {
				b.Add(id, id-nx, -1.0)
			}
			if iy+1 < ny {
				b.Add(id, id+nx, -1.0)
			}
		}
	}
	return b.Build()
}

func TestCSRBuilderAndSpMV(t *testing.T) {
	b := NewBuilder(3, 3)
	b.Add(0, 0, 2.0)
	b.Add(0, 0, 3.0) // duplicate sum -> 5
	b.Add(0, 2, 1.0)
	b.Add(1, 1, 4.0)
	b.Add(2, 0, 1.0)
	b.Add(2, 2, 6.0)
	m := b.Build()

	if err := m.CheckSymmetric(1e-12); err != nil {
		t.Fatalf("expected symmetric matrix: %v", err)
	}
	if got := m.At(0, 0); got != 5.0 {
		t.Fatalf("At(0,0) = %g, want 5", got)
	}
	x := []float64{1, 2, 3}
	y := make([]float64, 3)
	m.MulVec(x, y)
	want := []float64{8, 8, 19}
	if diff := MaxAbsDiff(y, want); diff > 1e-12 {
		t.Fatalf("MulVec diff = %g, got %v want %v", diff, y, want)
	}
}

func TestSkylineCholeskyAndRCM(t *testing.T) {
	a := build2DPoisson(12, 10)
	n := a.Rows
	xExact := make([]float64, n)
	for i := range xExact {
		xExact[i] = math.Sin(float64(i+1) * 0.37)
	}
	rhs := make([]float64, n)
	a.MulVec(xExact, rhs)

	chol1, err := FactorizeSkyline(a)
	if err != nil {
		t.Fatalf("FactorizeSkyline: %v", err)
	}
	x1 := chol1.Solve(rhs)
	if diff := MaxAbsDiff(x1, xExact); diff > 1e-11 {
		t.Fatalf("Skyline solve error %g", diff)
	}

	chol2, err := FactorizeSkylineRCM(a)
	if err != nil {
		t.Fatalf("FactorizeSkylineRCM: %v", err)
	}
	x2 := chol2.Solve(rhs)
	if diff := MaxAbsDiff(x2, xExact); diff > 1e-11 {
		t.Fatalf("SkylineRCM solve error %g", diff)
	}

	// Verify SolveLT(SolveL(rhs)) matches Solve(rhs).
	x3 := chol2.SolveLT(chol2.SolveL(rhs))
	if diff := MaxAbsDiff(x3, xExact); diff > 1e-11 {
		t.Fatalf("SolveLT(SolveL) error %g", diff)
	}
}

func TestPCGPreconditioners(t *testing.T) {
	a := build2DPoisson(15, 15)
	n := a.Rows
	xExact := make([]float64, n)
	for i := range xExact {
		xExact[i] = float64(i%7) - 3.0
	}
	rhs := make([]float64, n)
	a.MulVec(xExact, rhs)

	resNone, err := SolvePCG(a, rhs, PCGOptions{Precond: PrecondNone, Tol: 1e-11})
	if err != nil || !resNone.Converged {
		t.Fatalf("PCG none failed: err=%v res=%+v", err, resNone)
	}
	resJac, err := SolvePCG(a, rhs, PCGOptions{Precond: PrecondJacobi, Tol: 1e-11})
	if err != nil || !resJac.Converged {
		t.Fatalf("PCG jacobi failed: err=%v res=%+v", err, resJac)
	}
	resIC0, err := SolvePCG(a, rhs, PCGOptions{Precond: PrecondIC0, Tol: 1e-11})
	if err != nil || !resIC0.Converged {
		t.Fatalf("PCG IC0 failed: err=%v res=%+v", err, resIC0)
	}

	if diff := MaxAbsDiff(resIC0.X, xExact); diff > 1e-9 {
		t.Fatalf("PCG IC0 accuracy error %g", diff)
	}
	if resIC0.Iterations >= resJac.Iterations {
		t.Fatalf("expected IC0 (%d iters) to converge faster than Jacobi (%d iters)", resIC0.Iterations, resJac.Iterations)
	}
}

func TestGeneralizedEigenSolvers(t *testing.T) {
	// 1D discrete Laplacian K * phi = lambda * I * phi has exact eigenvalues:
	// lambda_k = 4 * sin^2(k * pi / (2 * (n + 1))), k = 1..n.
	n := 25
	kMat := build1DPoisson(n)
	bBuild := NewBuilder(n, n)
	for i := 0; i < n; i++ {
		bBuild.Add(i, i, 1.0)
	}
	bMat := bBuild.Build()

	lanczosModes, err := LanczosBuckling(kMat, bMat, 3)
	if err != nil {
		t.Fatalf("LanczosBuckling: %v", err)
	}
	invModes, err := InverseIterationBuckling(kMat, bMat, 3, 500, 1e-11)
	if err != nil {
		t.Fatalf("InverseIterationBuckling: %v", err)
	}

	for mode := 0; mode < 3; mode++ {
		s := math.Sin(float64(mode+1) * math.Pi / (2.0 * float64(n+1)))
		exact := 4.0 * s * s
		if math.Abs(lanczosModes[mode].Lambda-exact)/exact > 1e-9 {
			t.Errorf("Lanczos mode %d: got %.12f, want %.12f", mode+1, lanczosModes[mode].Lambda, exact)
		}
		if math.Abs(invModes[mode].Lambda-exact)/exact > 1e-8 {
			t.Errorf("InverseIter mode %d: got %.12f, want %.12f", mode+1, invModes[mode].Lambda, exact)
		}
	}
}
