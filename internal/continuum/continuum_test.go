package continuum

import (
	"math"
	"testing"

	"github.com/VideoGameOutlaw/trusswork/internal/linalg"
)

// TestQ4PatchTestDistortedMesh runs the classic Irons constant-strain patch test
// on an intentionally distorted (non-rectangular) mesh of Q4 elements for both
// plane-stress and plane-strain formulations.
//
// Imposing a linear displacement field u(x,y) = a0 + a1*x + a2*y, v(x,y) = b0 + b1*x + b2*y
// on all boundary nodes must reproduce the exact displacement at every interior node
// and the exact constant strain/stress field at every Gauss point to machine precision.
func TestQ4PatchTestDistortedMesh(t *testing.T) {
	for _, form := range []Formulation{PlaneStress, PlaneStrain} {
		t.Run(form.String(), func(t *testing.T) {
			mat := Material{E: 210e9, Nu: 0.3, Thickness: 0.02, Formulation: form}
			m := RectMesh("Distorted Patch", 4.0, 3.0, 3, 3, mat)

			// Distort all interior nodes so every Q4 element is an irregular quadrilateral!
			offsets := map[[2]int][2]float64{
				{1, 1}: {+0.27, -0.19},
				{2, 1}: {-0.21, +0.23},
				{1, 2}: {-0.18, +0.21},
				{2, 2}: {+0.25, -0.17},
			}
			for ij, off := range offsets {
				nid := m.NodeID(ij[0], ij[1])
				m.Nodes[nid].X += off[0]
				m.Nodes[nid].Y += off[1]
			}

			// Linear displacement field with combined biaxial tension + shear + rigid-body motion.
			a0, a1, a2 := 0.001, 2.5e-4, -1.2e-4
			b0, b1, b2 := -0.002, 3.1e-4, 1.7e-4
			uExact := func(x, y float64) (float64, float64) {
				return a0 + a1*x + a2*y, b0 + b1*x + b2*y
			}

			// Constrain all boundary nodes to the exact linear field; leave interior nodes free.
			for ix := 0; ix <= 3; ix++ {
				for iy := 0; iy <= 3; iy++ {
					if ix == 0 || ix == 3 || iy == 0 || iy == 3 {
						nid := m.NodeID(ix, iy)
						ux, uy := uExact(m.Nodes[nid].X, m.Nodes[nid].Y)
						m.Fixed = append(m.Fixed,
							FixedDOF{Node: nid, DOF: 0, Value: ux},
							FixedDOF{Node: nid, DOF: 1, Value: uy},
						)
					}
				}
			}

			res, err := Solve(m, SolveOptions{Solver: SolverCholesky})
			if err != nil {
				t.Fatalf("Solve failed: %v", err)
			}

			// Check every interior node displacement to machine precision.
			for ix := 1; ix < 3; ix++ {
				for iy := 1; iy < 3; iy++ {
					nid := m.NodeID(ix, iy)
					wantUx, wantUy := uExact(m.Nodes[nid].X, m.Nodes[nid].Y)
					gotUx := res.Displacements[2*nid]
					gotUy := res.Displacements[2*nid+1]
					if math.Abs(gotUx-wantUx) > 1e-13 || math.Abs(gotUy-wantUy) > 1e-13 {
						t.Fatalf("interior node (%d,%d): got (%.15e, %.15e), want (%.15e, %.15e)",
							ix, iy, gotUx, gotUy, wantUx, wantUy)
					}
				}
			}

			// Check exact constant strain and stress at every Gauss point in every distorted quad.
			D, _ := ConstitutiveMatrix(mat)
			exxWant := a1
			eyyWant := b2
			gxyWant := a2 + b1
			sxxWant := D[0][0]*exxWant + D[0][1]*eyyWant
			syyWant := D[1][0]*exxWant + D[1][1]*eyyWant
			txyWant := D[2][2] * gxyWant

			for qi, gps := range res.GaussStress {
				for gIdx, st := range gps {
					if math.Abs(st.Exx-exxWant) > 1e-13 || math.Abs(st.Eyy-eyyWant) > 1e-13 || math.Abs(st.Gxy-gxyWant) > 1e-13 {
						t.Fatalf("quad %d gp %d strain mismatch: got (%e,%e,%e) want (%e,%e,%e)",
							qi, gIdx, st.Exx, st.Eyy, st.Gxy, exxWant, eyyWant, gxyWant)
					}
					if math.Abs(st.Sxx-sxxWant)/math.Abs(sxxWant) > 1e-12 ||
						math.Abs(st.Syy-syyWant)/math.Abs(syyWant) > 1e-12 ||
						math.Abs(st.Txy-txyWant)/math.Abs(txyWant) > 1e-12 {
						t.Fatalf("quad %d gp %d stress mismatch: got (%e,%e,%e) want (%e,%e,%e)",
							qi, gIdx, st.Sxx, st.Syy, st.Txy, sxxWant, syyWant, txyWant)
					}
				}
			}
		})
	}
}

func TestQ4CantileverMatchesBeamTheoryAndPCG(t *testing.T) {
	// Slender cantilever (L/H = 10) in plane stress: Q4 converges closely to Euler-Bernoulli + Timoshenko.
	L, H, tThick := 10.0, 1.0, 0.1
	P := 10_000.0
	mat := Material{E: 200e9, Nu: 0.3, Thickness: tThick, Formulation: PlaneStress}
	m := CantileverMesh(L, H, P, 40, 8, mat)

	resChol, err := Solve(m, SolveOptions{Solver: SolverCholesky})
	if err != nil {
		t.Fatalf("Solve Cholesky: %v", err)
	}
	resPCG, err := Solve(m, SolveOptions{Solver: SolverPCG, Precond: linalg.PrecondIC0, Tol: 1e-11})
	if err != nil {
		t.Fatalf("Solve PCG: %v", err)
	}

	if diff := linalg.MaxAbsDiff(resChol.Displacements, resPCG.Displacements); diff > 1e-10 {
		t.Fatalf("Cholesky vs PCG max diff = %g", diff)
	}

	tipNode := m.NodeID(40, 4) // mid-height at tip
	uyTip := resChol.Displacements[2*tipNode+1]
	I := tThick * H * H * H / 12.0
	eulerTip := -P * L * L * L / (3.0 * mat.E * I)
	// Refined 40x8 Q4 mesh should be within 3% of Euler-Bernoulli (minor shear locking & Timoshenko shear deflection).
	relDiff := math.Abs(uyTip-eulerTip) / math.Abs(eulerTip)
	if relDiff > 0.03 {
		t.Fatalf("Q4 cantilever tip deflection got %.6e, Euler-Bernoulli %.6e (relDiff %.2f%%)", uyTip, eulerTip, relDiff*100)
	}
	if resChol.MaxVonMises <= 0 {
		t.Fatalf("expected positive von Mises stress")
	}
}
