package continuum

import (
	"fmt"
	"math"
)

// Formulation selects 2D plane-stress or plane-strain elasticity.
type Formulation int

const (
	PlaneStress Formulation = iota
	PlaneStrain
)

func (f Formulation) String() string {
	switch f {
	case PlaneStress:
		return "PlaneStress"
	case PlaneStrain:
		return "PlaneStrain"
	default:
		return fmt.Sprintf("Formulation(%d)", int(f))
	}
}

// Material defines isotropic 2D linear-elastic continuum properties.
type Material struct {
	E           float64 // Young's modulus
	Nu          float64 // Poisson's ratio (-1 < Nu < 0.5)
	Thickness   float64 // Out-of-plane thickness (defaults to 1.0 if <= 0)
	Formulation Formulation
}

// StressState holds stress, strain, and von Mises equivalent stress at a point.
type StressState struct {
	Sxx, Syy, Szz, Txy float64
	Exx, Eyy, Gxy      float64
	VonMises           float64
}

// ConstitutiveMatrix computes the 3x3 elasticity matrix D linking [exx, eyy, gxy]^T to [sxx, syy, txy]^T.
func ConstitutiveMatrix(mat Material) ([3][3]float64, error) {
	var D [3][3]float64
	if mat.E <= 0 || mat.Nu <= -1.0 || mat.Nu >= 0.5 {
		return D, fmt.Errorf("continuum: invalid elastic constants E=%g, nu=%g", mat.E, mat.Nu)
	}
	nu := mat.Nu
	if mat.Formulation == PlaneStress {
		c := mat.E / (1.0 - nu*nu)
		D[0][0] = c
		D[0][1] = c * nu
		D[1][0] = c * nu
		D[1][1] = c
		D[2][2] = c * (1.0 - nu) / 2.0
	} else {
		c := mat.E / ((1.0 + nu) * (1.0 - 2.0*nu))
		D[0][0] = c * (1.0 - nu)
		D[0][1] = c * nu
		D[1][0] = c * nu
		D[1][1] = c * (1.0 - nu)
		D[2][2] = c * (1.0 - 2.0*nu) / 2.0
	}
	return D, nil
}

// VonMises computes the equivalent von Mises stress from 2D stress components and formulation.
func VonMises(sxx, syy, txy float64, nu float64, form Formulation) (vm, szz float64) {
	if form == PlaneStrain {
		szz = nu * (sxx + syy)
		d1 := sxx - syy
		d2 := syy - szz
		d3 := szz - sxx
		vm = math.Sqrt(0.5*(d1*d1+d2*d2+d3*d3) + 3.0*txy*txy)
		return vm, szz
	}
	// Plane stress: szz = 0.
	vm = math.Sqrt(sxx*sxx - sxx*syy + syy*syy + 3.0*txy*txy)
	return vm, 0
}

// Natural node coordinates of the Q4 reference square [-1, 1]^2 (CCW).
var q4NatCoords = [4][2]float64{
	{-1, -1},
	{+1, -1},
	{+1, +1},
	{-1, +1},
}

// 2x2 Gauss quadrature abscissae (all weights are 1.0).
var gauss2x2 = [4][2]float64{
	{-1.0 / math.Sqrt(3.0), -1.0 / math.Sqrt(3.0)},
	{+1.0 / math.Sqrt(3.0), -1.0 / math.Sqrt(3.0)},
	{+1.0 / math.Sqrt(3.0), +1.0 / math.Sqrt(3.0)},
	{-1.0 / math.Sqrt(3.0), +1.0 / math.Sqrt(3.0)},
}

// q4BMatrix evaluates the 3x8 strain-displacement matrix B and Jacobian determinant detJ
// at natural coordinates (xi, eta).
func q4BMatrix(coords [4][2]float64, xi, eta float64) (B [3][8]float64, detJ float64, err error) {
	var dNdXi, dNdEta [4]float64
	for a := 0; a < 4; a++ {
		xa := q4NatCoords[a][0]
		ea := q4NatCoords[a][1]
		dNdXi[a] = 0.25 * xa * (1.0 + ea*eta)
		dNdEta[a] = 0.25 * ea * (1.0 + xa*xi)
	}

	// Jacobian J = [dx/dxi  dy/dxi; dx/deta dy/deta]
	var j00, j01, j10, j11 float64
	for a := 0; a < 4; a++ {
		j00 += dNdXi[a] * coords[a][0]
		j01 += dNdXi[a] * coords[a][1]
		j10 += dNdEta[a] * coords[a][0]
		j11 += dNdEta[a] * coords[a][1]
	}

	detJ = j00*j11 - j01*j10
	if detJ <= 1e-15 {
		return B, detJ, fmt.Errorf("continuum: non-positive Jacobian determinant %g (inverted or degenerate Q4 element)", detJ)
	}
	invDet := 1.0 / detJ
	inv00 := j11 * invDet
	inv01 := -j01 * invDet
	inv10 := -j10 * invDet
	inv11 := j00 * invDet

	for a := 0; a < 4; a++ {
		dNdx := inv00*dNdXi[a] + inv01*dNdEta[a]
		dNdy := inv10*dNdXi[a] + inv11*dNdEta[a]
		B[0][2*a] = dNdx
		B[1][2*a+1] = dNdy
		B[2][2*a] = dNdy
		B[2][2*a+1] = dNdx
	}
	return B, detJ, nil
}

// Q4Stiffness computes the 8x8 element stiffness matrix (row-major) for an isoparametric
// 4-node bilinear quadrilateral element using exact 2x2 Gauss quadrature.
func Q4Stiffness(coords [4][2]float64, mat Material) ([64]float64, error) {
	var ke [64]float64
	D, err := ConstitutiveMatrix(mat)
	if err != nil {
		return ke, err
	}
	t := mat.Thickness
	if t <= 0 {
		t = 1.0
	}

	for _, gp := range gauss2x2 {
		B, detJ, err := q4BMatrix(coords, gp[0], gp[1])
		if err != nil {
			return ke, err
		}
		// DB = D * B (3 x 8)
		var DB [3][8]float64
		for i := 0; i < 3; i++ {
			for j := 0; j < 8; j++ {
				DB[i][j] = D[i][0]*B[0][j] + D[i][1]*B[1][j] + D[i][2]*B[2][j]
			}
		}
		w := t * detJ // Gauss weight = 1.0
		// ke += w * B^T * DB
		for i := 0; i < 8; i++ {
			for j := 0; j < 8; j++ {
				ke[i*8+j] += w * (B[0][i]*DB[0][j] + B[1][i]*DB[1][j] + B[2][i]*DB[2][j])
			}
		}
	}
	return ke, nil
}

// Q4Area computes the area of a Q4 element via 2x2 Gauss integration of det(J).
func Q4Area(coords [4][2]float64) (float64, error) {
	var area float64
	for _, gp := range gauss2x2 {
		_, detJ, err := q4BMatrix(coords, gp[0], gp[1])
		if err != nil {
			return 0, err
		}
		area += detJ
	}
	return area, nil
}

// Q4StressAt recovers the stress and strain state at natural coordinates (xi, eta).
func Q4StressAt(coords [4][2]float64, mat Material, uElem [8]float64, xi, eta float64) (StressState, error) {
	D, err := ConstitutiveMatrix(mat)
	if err != nil {
		return StressState{}, err
	}
	B, _, err := q4BMatrix(coords, xi, eta)
	if err != nil {
		return StressState{}, err
	}
	var eps [3]float64
	for i := 0; i < 3; i++ {
		var s float64
		for j := 0; j < 8; j++ {
			s += B[i][j] * uElem[j]
		}
		eps[i] = s
	}
	var sig [3]float64
	for i := 0; i < 3; i++ {
		sig[i] = D[i][0]*eps[0] + D[i][1]*eps[1] + D[i][2]*eps[2]
	}
	vm, szz := VonMises(sig[0], sig[1], sig[2], mat.Nu, mat.Formulation)
	return StressState{
		Sxx:      sig[0],
		Syy:      sig[1],
		Szz:      szz,
		Txy:      sig[2],
		Exx:      eps[0],
		Eyy:      eps[1],
		Gxy:      eps[2],
		VonMises: vm,
	}, nil
}
