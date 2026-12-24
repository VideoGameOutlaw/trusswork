package frame

import (
	"math"
	"testing"

	"github.com/VideoGameOutlaw/trusswork/internal/linalg"
)

func TestCantileverExactAnalytical(t *testing.T) {
	L := 4.0
	P := 12_000.0
	mat := SteelMaterial()
	sec := Section{A: 0.01, Iz: 8.333e-5}

	m := CantileverBeam(L, P, mat, sec, 4)
	res, err := SolveStatic(m)
	if err != nil {
		t.Fatalf("SolveStatic: %v", err)
	}

	_, uy, _, _, _, rz := res.NodeDisp(4)
	exactUy := -P * L * L * L / (3.0 * mat.E * sec.Iz)
	exactRz := -P * L * L / (2.0 * mat.E * sec.Iz)

	if math.Abs(uy-exactUy)/math.Abs(exactUy) > 1e-12 {
		t.Fatalf("tip deflection got %.12e, want %.12e", uy, exactUy)
	}
	if math.Abs(rz-exactRz)/math.Abs(exactRz) > 1e-12 {
		t.Fatalf("tip rotation got %.12e, want %.12e", rz, exactRz)
	}

	// Verify base reaction force (+P) and moment (+P*L) and internal root moment (-P*L).
	if math.Abs(res.Reactions[1]-P) > 1e-7 {
		t.Fatalf("vertical reaction got %g, want %g", res.Reactions[1], P)
	}
	if math.Abs(res.Reactions[2]-P*L) > 1e-7 {
		t.Fatalf("base moment reaction got %g, want %g", res.Reactions[2], P*L)
	}
	if math.Abs(res.Forces[0].M1-(-P*L)) > 1e-7 {
		t.Fatalf("root internal moment got %g, want %g", res.Forces[0].M1, -P*L)
	}
}

func TestSimplySupportedUDLExactAnalytical(t *testing.T) {
	L := 6.0
	w := 8_000.0 // N/m downward
	mat := SteelMaterial()
	sec := Section{A: 0.012, Iz: 1.2e-4}

	m := SimplySupportedUDL(L, w, mat, sec, 8)
	res, err := SolveStatic(m)
	if err != nil {
		t.Fatalf("SolveStatic: %v", err)
	}

	_, uyMid, _, _, _, rzMid := res.NodeDisp(4)
	exactUy := -5.0 * w * math.Pow(L, 4) / (384.0 * mat.E * sec.Iz)
	if math.Abs(uyMid-exactUy)/math.Abs(exactUy) > 1e-12 {
		t.Fatalf("midspan deflection got %.12e, want %.12e", uyMid, exactUy)
	}
	if math.Abs(rzMid) > 1e-13 {
		t.Fatalf("midspan rotation should be 0, got %g", rzMid)
	}

	// End rotations: theta_0 = -w*L^3 / (24*E*I)
	_, _, _, _, _, rz0 := res.NodeDisp(0)
	exactRz0 := -w * math.Pow(L, 3) / (24.0 * mat.E * sec.Iz)
	if math.Abs(rz0-exactRz0)/math.Abs(exactRz0) > 1e-12 {
		t.Fatalf("end rotation got %.12e, want %.12e", rz0, exactRz0)
	}

	// Midspan bending moment M_max = +w*L^2 / 8 (sagging).
	mMid := res.Forces[3].M2
	exactM := w * L * L / 8.0
	if math.Abs(mMid-exactM)/exactM > 1e-11 {
		t.Fatalf("midspan moment got %g, want %g", mMid, exactM)
	}
}

func TestFixedFixedBeamExactAnalytical(t *testing.T) {
	L := 5.0
	w := 10_000.0
	P := 15_000.0
	mat := SteelMaterial()
	sec := Section{A: 0.01, Iz: 1.5e-4}

	m := FixedFixedBeam(L, w, P, mat, sec, 6)
	res, err := SolveStatic(m)
	if err != nil {
		t.Fatalf("SolveStatic: %v", err)
	}

	_, uyMid, _, _, _, _ := res.NodeDisp(3)
	exactUy := -(w*math.Pow(L, 4)/(384.0*mat.E*sec.Iz) + P*math.Pow(L, 3)/(192.0*mat.E*sec.Iz))
	if math.Abs(uyMid-exactUy)/math.Abs(exactUy) > 1e-12 {
		t.Fatalf("fixed-fixed midspan deflection got %.12e, want %.12e", uyMid, exactUy)
	}

	// Fixed-end reaction moment: M_end = w*L^2/12 + P*L/8.
	exactMEnd := w*L*L/12.0 + P*L/8.0
	if math.Abs(res.Reactions[2]-exactMEnd)/exactMEnd > 1e-11 {
		t.Fatalf("fixed-end reaction moment got %g, want %g", res.Reactions[2], exactMEnd)
	}
}

func TestEulerCriticalBucklingLoad(t *testing.T) {
	L := 4.0
	P := 1.0 // Unit reference load so lambda_1 == P_cr
	mat := SteelMaterial()
	sec := Section{A: 0.01, Iz: 5.0e-5}

	m := EulerColumn(L, P, mat, sec, 8)
	bres, err := SolveBuckling(m, 3)
	if err != nil {
		t.Fatalf("SolveBuckling: %v", err)
	}
	if len(bres.Modes) < 2 {
		t.Fatalf("expected at least 2 buckling modes, got %d", len(bres.Modes))
	}

	// Mode 1: P_cr,1 = pi^2 * E * I / L^2
	// Mode 2: P_cr,2 = 4 * pi^2 * E * I / L^2
	pCr1Exact := math.Pi * math.Pi * mat.E * sec.Iz / (L * L)
	pCr2Exact := 4.0 * pCr1Exact

	err1 := math.Abs(bres.Modes[0].Factor-pCr1Exact) / pCr1Exact
	err2 := math.Abs(bres.Modes[1].Factor-pCr2Exact) / pCr2Exact

	if err1 > 0.001 {
		t.Fatalf("Mode 1 P_cr got %.4f, want %.4f (rel err %.4f%%)", bres.Modes[0].Factor, pCr1Exact, err1*100)
	}
	if err2 > 0.01 {
		t.Fatalf("Mode 2 P_cr got %.4f, want %.4f (rel err %.4f%%)", bres.Modes[1].Factor, pCr2Exact, err2*100)
	}
}

func TestMaxwellBettiReciprocity(t *testing.T) {
	// Asymmetric 2D portal frame with two completely independent load cases f1 and f2.
	// Maxwell-Betti reciprocity theorem: f1^T u2 == f2^T u1 to machine precision (< 1e-11 relative).
	mat := SteelMaterial()
	colSec := Section{A: 0.015, Iz: 2.0e-4}
	beamSec := Section{A: 0.012, Iz: 1.4e-4}

	buildFrame := func(loads []PointLoad) *Model {
		m := NewModel("Reciprocity Frame", Frame2D)
		m.AddNode(0, 0, 0)     // 0
		m.AddNode(0, 3.5, 0)   // 1
		m.AddNode(2.5, 4.2, 0) // 2 (sloped asymmetric roof!)
		m.AddNode(6.0, 3.0, 0) // 3
		m.AddNode(6.0, 0, 0)   // 4

		m.AddElement(0, 1, mat, colSec)
		m.AddElement(1, 2, mat, beamSec)
		m.AddElement(2, 3, mat, beamSec)
		m.AddElement(3, 4, mat, colSec)
		m.AddElement(1, 3, mat, Section{A: 0.005, Iz: 3.0e-5}) // tie beam

		m.AddSupport(Support{Node: 0, UX: true, UY: true, RZ: true})
		m.AddSupport(Support{Node: 4, UX: true, UY: true}) // pinned right base
		for _, pl := range loads {
			m.AddPointLoad(pl)
		}
		return m
	}

	loads1 := []PointLoad{
		{Node: 1, FX: 25_000, FY: -10_000, MZ: 4_000},
		{Node: 2, FY: -30_000},
	}
	loads2 := []PointLoad{
		{Node: 2, FX: -12_000, MZ: -7_500},
		{Node: 3, FX: 18_000, FY: -22_000, MZ: 3_000},
	}

	res1, err := SolveStatic(buildFrame(loads1))
	if err != nil {
		t.Fatalf("load case 1: %v", err)
	}
	res2, err := SolveStatic(buildFrame(loads2))
	if err != nil {
		t.Fatalf("load case 2: %v", err)
	}

	vecOf := func(loads []PointLoad, nNodes int) []float64 {
		f := make([]float64, nNodes*3)
		for _, pl := range loads {
			f[pl.Node*3] += pl.FX
			f[pl.Node*3+1] += pl.FY
			f[pl.Node*3+2] += pl.MZ
		}
		return f
	}
	f1 := vecOf(loads1, 5)
	f2 := vecOf(loads2, 5)

	w12 := linalg.Dot(f1, res2.Displacements)
	w21 := linalg.Dot(f2, res1.Displacements)
	relErr := math.Abs(w12-w21) / math.Max(math.Abs(w12), math.Abs(w21))
	if relErr >= 1e-11 {
		t.Fatalf("Maxwell-Betti reciprocity violated: f1^T u2 = %.15e, f2^T u1 = %.15e (relErr = %.3e)", w12, w21, relErr)
	}
}

func TestTruss2DAnd3DEquilibrium(t *testing.T) {
	mat := SteelMaterial()
	sec := Section{A: 0.004}

	// 2D Pratt bridge truss equilibrium check.
	truss := PrattBridgeTruss(6, 18.0, 3.0, 20_000.0, mat, sec)
	res, err := SolveStatic(truss)
	if err != nil {
		t.Fatalf("Pratt truss solve: %v", err)
	}
	// Total applied load = 5 interior joints * 20,000 = 100,000 N downward.
	// By symmetry, each support carries 50,000 N upward.
	ryLeft := res.Reactions[0*2+1]
	ryRight := res.Reactions[6*2+1]
	if math.Abs(ryLeft-50_000.0) > 1e-6 || math.Abs(ryRight-50_000.0) > 1e-6 {
		t.Fatalf("Pratt truss reactions got (%g, %g), want (50000, 50000)", ryLeft, ryRight)
	}

	// 3D Space truss equilibrium check.
	space := SpaceTruss3D(4.0, 5.0, mat, sec)
	res3D, err := SolveStatic(space)
	if err != nil {
		t.Fatalf("3D space truss solve: %v", err)
	}
	var sumRx, sumRy, sumRz float64
	for i := 0; i < 4; i++ {
		sumRx += res3D.Reactions[i*3]
		sumRy += res3D.Reactions[i*3+1]
		sumRz += res3D.Reactions[i*3+2]
	}
	if math.Abs(sumRx+10e3) > 1e-6 || math.Abs(sumRy+5e3) > 1e-6 || math.Abs(sumRz-40e3) > 1e-6 {
		t.Fatalf("3D truss equilibrium failed: sumR=(%g, %g, %g)", sumRx, sumRy, sumRz)
	}
}

func TestFrame3DCantileverBothAxes(t *testing.T) {
	// Verify 3D Euler-Bernoulli cantilever bending in both local xy (Iz) and local xz (Iy)
	// plus axial and torsional response.
	L := 3.0
	mat := Material{E: 200e9, G: 80e9}
	sec := Section{A: 0.01, Iz: 6e-5, Iy: 2e-5, J: 4e-5}

	m := NewModel("3D Cantilever", Frame3D)
	m.AddNode(0, 0, 0)
	m.AddNode(L/2, 0, 0)
	m.AddNode(L, 0, 0)
	m.AddElement(0, 1, mat, sec)
	m.AddElement(1, 2, mat, sec)
	m.AddSupport(Support{Node: 0, UX: true, UY: true, UZ: true, RX: true, RY: true, RZ: true})
	m.AddPointLoad(PointLoad{Node: 2, FX: 50_000, FY: -10_000, FZ: 8_000, MX: 2_000})

	res, err := SolveStatic(m)
	if err != nil {
		t.Fatalf("Frame3D solve: %v", err)
	}
	ux, uy, uz, rx, ry, rz := res.NodeDisp(2)

	exactUx := 50_000.0 * L / (mat.E * sec.A)
	exactUy := -10_000.0 * L * L * L / (3.0 * mat.E * sec.Iz)
	exactUz := 8_000.0 * L * L * L / (3.0 * mat.E * sec.Iy)
	exactRx := 2_000.0 * L / (mat.G * sec.J)
	exactRz := -10_000.0 * L * L / (2.0 * mat.E * sec.Iz)
	// dw/dx = -ry => positive FZ produces positive dw/dx => negative ry!
	exactRy := -8_000.0 * L * L / (2.0 * mat.E * sec.Iy)

	checks := []struct {
		name      string
		got, want float64
	}{
		{"ux", ux, exactUx},
		{"uy", uy, exactUy},
		{"uz", uz, exactUz},
		{"rx", rx, exactRx},
		{"ry", ry, exactRy},
		{"rz", rz, exactRz},
	}
	for _, c := range checks {
		if math.Abs(c.got-c.want)/math.Abs(c.want) > 1e-11 {
			t.Errorf("3D cantilever %s: got %.12e, want %.12e", c.name, c.got, c.want)
		}
	}
}
