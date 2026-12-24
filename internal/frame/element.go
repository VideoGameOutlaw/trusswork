package frame

import (
	"fmt"
	"math"
)

// elemGeom holds element length and local-to-global orthonormal triad (ex, ey, ez).
type elemGeom struct {
	L  float64
	ex [3]float64
	ey [3]float64
	ez [3]float64
}

func computeElemGeom(kind ModelKind, ni, nj Node, roll float64) (elemGeom, error) {
	dx := nj.X - ni.X
	dy := nj.Y - ni.Y
	dz := nj.Z - ni.Z
	if kind == Truss2D || kind == Frame2D {
		dz = 0
	}
	L := math.Sqrt(dx*dx + dy*dy + dz*dz)
	if L < 1e-12 {
		return elemGeom{}, fmt.Errorf("zero-length element between (%g,%g,%g) and (%g,%g,%g)", ni.X, ni.Y, ni.Z, nj.X, nj.Y, nj.Z)
	}
	ex := [3]float64{dx / L, dy / L, dz / L}

	if kind == Truss2D || kind == Frame2D {
		// In 2D XY plane: ex = (c, s, 0), ey = (-s, c, 0), ez = (0, 0, 1).
		ey := [3]float64{-ex[1], ex[0], 0}
		ez := [3]float64{0, 0, 1}
		return elemGeom{L: L, ex: ex, ey: ey, ez: ez}, nil
	}

	// 3D triad: pick reference vector vRef not parallel to ex.
	// Standard convention: global Z is up if beam isn't nearly vertical along Z; otherwise global Y.
	vRef := [3]float64{0, 0, 1}
	if math.Abs(ex[2]) > 0.999 {
		vRef = [3]float64{0, 1, 0}
	}
	// ez0 = ex x vRef (wait: let's define ey0 in the plane of ex and vRef, so ez0 = ex x vRef normalized, or ey = vRef x ex).
	// Specifically: if ex = (1,0,0) and vRef = (0,0,1), we want ey = (0,1,0) and ez = (0,0,1)?
	// Wait: if we want local y to point toward global +Y for a horizontal X-beam (so 2D XY frames embed naturally into 3D):
	// Let vRef = (0, 0, 1) -> ey0 = vRef x ex = (0, 1, 0), ez0 = ex x ey0 = (0, 0, 1)!
	// Check: for ex = (1, 0, 0), vRef = (0, 0, 1):
	//   ey0 = vRef x ex = (0*0 - 1*0, 1*1 - 0*0, 0*0 - 0*1) = (0, 1, 0)
	//   ez0 = ex x ey0 = (0, 0, 1)
	// Right-handed: ex x ey = ez. Matches 2D XY plane identically!
	ey := cross3(vRef, ex)
	eyNorm := norm3(ey)
	ey = [3]float64{ey[0] / eyNorm, ey[1] / eyNorm, ey[2] / eyNorm}
	ez := cross3(ex, ey)

	if roll != 0 {
		cr, sr := math.Cos(roll), math.Sin(roll)
		eyRot := [3]float64{
			cr*ey[0] + sr*ez[0],
			cr*ey[1] + sr*ez[1],
			cr*ey[2] + sr*ez[2],
		}
		ezRot := [3]float64{
			-sr*ey[0] + cr*ez[0],
			-sr*ey[1] + cr*ez[1],
			-sr*ey[2] + cr*ez[2],
		}
		ey, ez = eyRot, ezRot
	}
	return elemGeom{L: L, ex: ex, ey: ey, ez: ez}, nil
}

func cross3(a, b [3]float64) [3]float64 {
	return [3]float64{
		a[1]*b[2] - a[2]*b[1],
		a[2]*b[0] - a[0]*b[2],
		a[0]*b[1] - a[1]*b[0],
	}
}

func norm3(a [3]float64) float64 {
	return math.Sqrt(a[0]*a[0] + a[1]*a[1] + a[2]*a[2])
}

func dot3(a, b [3]float64) float64 {
	return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]
}

// elementDOFs returns the global DOF indices for element e.
func elementDOFs(kind ModelKind, e Element) []int {
	dpn := kind.DOFsPerNode()
	dofs := make([]int, 2*dpn)
	for k := 0; k < dpn; k++ {
		dofs[k] = e.I*dpn + k
		dofs[dpn+k] = e.J*dpn + k
	}
	return dofs
}

// localStiffness returns the n x n local stiffness matrix (row-major) for element e.
func localStiffness(kind ModelKind, e Element, L float64) []float64 {
	EA := e.Mat.E * e.Sec.A
	switch kind {
	case Truss2D:
		// u_loc = [u1, v1, u2, v2]
		k := make([]float64, 16)
		ka := EA / L
		k[0*4+0] = ka
		k[0*4+2] = -ka
		k[2*4+0] = -ka
		k[2*4+2] = ka
		return k

	case Truss3D:
		// u_loc = [u1, v1, w1, u2, v2, w2]
		k := make([]float64, 36)
		ka := EA / L
		k[0*6+0] = ka
		k[0*6+3] = -ka
		k[3*6+0] = -ka
		k[3*6+3] = ka
		return k

	case Frame2D:
		// u_loc = [u1, v1, rz1, u2, v2, rz2]
		k := make([]float64, 36)
		ka := EA / L
		EI := e.Mat.E * e.Sec.Iz
		L2 := L * L
		L3 := L2 * L

		setSym := func(r, c int, v float64) {
			k[r*6+c] = v
			k[c*6+r] = v
		}
		setSym(0, 0, ka)
		setSym(0, 3, -ka)
		setSym(3, 3, ka)

		setSym(1, 1, 12*EI/L3)
		setSym(1, 2, 6*EI/L2)
		setSym(1, 4, -12*EI/L3)
		setSym(1, 5, 6*EI/L2)
		setSym(2, 2, 4*EI/L)
		setSym(2, 4, -6*EI/L2)
		setSym(2, 5, 2*EI/L)
		setSym(4, 4, 12*EI/L3)
		setSym(4, 5, -6*EI/L2)
		setSym(5, 5, 4*EI/L)
		return k

	case Frame3D:
		// u_loc = [u1, v1, w1, rx1, ry1, rz1, u2, v2, w2, rx2, ry2, rz2]
		k := make([]float64, 144)
		ka := EA / L
		kt := e.Mat.ShearModulus() * e.Sec.J / L
		EIz := e.Mat.E * e.Sec.Iz
		EIy := e.Mat.E * e.Sec.Iy
		L2 := L * L
		L3 := L2 * L

		setSym := func(r, c int, v float64) {
			k[r*12+c] = v
			k[c*12+r] = v
		}
		// Axial (0, 6)
		setSym(0, 0, ka)
		setSym(0, 6, -ka)
		setSym(6, 6, ka)

		// Torsion (3, 9)
		setSym(3, 3, kt)
		setSym(3, 9, -kt)
		setSym(9, 9, kt)

		// Bending in local xy plane: v (1, 7) and rz (5, 11), dv/dx = +rz
		setSym(1, 1, 12*EIz/L3)
		setSym(1, 5, 6*EIz/L2)
		setSym(1, 7, -12*EIz/L3)
		setSym(1, 11, 6*EIz/L2)
		setSym(5, 5, 4*EIz/L)
		setSym(5, 7, -6*EIz/L2)
		setSym(5, 11, 2*EIz/L)
		setSym(7, 7, 12*EIz/L3)
		setSym(7, 11, -6*EIz/L2)
		setSym(11, 11, 4*EIz/L)

		// Bending in local xz plane: w (2, 8) and ry (4, 10), dw/dx = -ry
		setSym(2, 2, 12*EIy/L3)
		setSym(2, 4, -6*EIy/L2)
		setSym(2, 8, -12*EIy/L3)
		setSym(2, 10, -6*EIy/L2)
		setSym(4, 4, 4*EIy/L)
		setSym(4, 8, 6*EIy/L2)
		setSym(4, 10, 2*EIy/L)
		setSym(8, 8, 12*EIy/L3)
		setSym(8, 10, 6*EIy/L2)
		setSym(10, 10, 4*EIy/L)
		return k
	}
	return nil
}

// localGeomStiffness returns the consistent geometric stiffness matrix K_g,loc
// for axial force N (positive in tension, negative in compression).
// Under compression (N < 0), K_g is negative semi-definite so buckling satisfies (K + lambda*K_g)*phi = 0.
func localGeomStiffness(kind ModelKind, N, L float64) []float64 {
	switch kind {
	case Truss2D:
		// String stiffness on transverse DOFs (v1=1, v2=3).
		kg := make([]float64, 16)
		c := N / L
		kg[1*4+1] = c
		kg[1*4+3] = -c
		kg[3*4+1] = -c
		kg[3*4+3] = c
		return kg

	case Truss3D:
		// String stiffness on transverse DOFs (v1=1, v2=4) and (w1=2, w2=5).
		kg := make([]float64, 36)
		c := N / L
		kg[1*6+1] = c
		kg[1*6+4] = -c
		kg[4*6+1] = -c
		kg[4*6+4] = c
		kg[2*6+2] = c
		kg[2*6+5] = -c
		kg[5*6+2] = -c
		kg[5*6+5] = c
		return kg

	case Frame2D:
		// Consistent Euler-Bernoulli geometric stiffness matrix.
		kg := make([]float64, 36)
		c := N / (30.0 * L)
		L2 := L * L
		setSym := func(r, col int, v float64) {
			kg[r*6+col] = v
			kg[col*6+r] = v
		}
		setSym(1, 1, 36.0*c)
		setSym(1, 2, 3.0*L*c)
		setSym(1, 4, -36.0*c)
		setSym(1, 5, 3.0*L*c)
		setSym(2, 2, 4.0*L2*c)
		setSym(2, 4, -3.0*L*c)
		setSym(2, 5, -L2*c)
		setSym(4, 4, 36.0*c)
		setSym(4, 5, -3.0*L*c)
		setSym(5, 5, 4.0*L2*c)
		return kg

	case Frame3D:
		kg := make([]float64, 144)
		c := N / (30.0 * L)
		L2 := L * L
		setSym := func(r, col int, v float64) {
			kg[r*12+col] = v
			kg[col*12+r] = v
		}
		// Local xy plane: v (1,7), rz (5,11)
		setSym(1, 1, 36.0*c)
		setSym(1, 5, 3.0*L*c)
		setSym(1, 7, -36.0*c)
		setSym(1, 11, 3.0*L*c)
		setSym(5, 5, 4.0*L2*c)
		setSym(5, 7, -3.0*L*c)
		setSym(5, 11, -L2*c)
		setSym(7, 7, 36.0*c)
		setSym(7, 11, -3.0*L*c)
		setSym(11, 11, 4.0*L2*c)

		// Local xz plane: w (2,8), ry (4,10) with dw/dx = -ry
		setSym(2, 2, 36.0*c)
		setSym(2, 4, -3.0*L*c)
		setSym(2, 8, -36.0*c)
		setSym(2, 10, -3.0*L*c)
		setSym(4, 4, 4.0*L2*c)
		setSym(4, 8, 3.0*L*c)
		setSym(4, 10, -L2*c)
		setSym(8, 8, 36.0*c)
		setSym(8, 10, 3.0*L*c)
		setSym(10, 10, 4.0*L2*c)
		return kg
	}
	return nil
}

// transformMatrix returns the orthogonal transformation matrix T (n x n)
// such that u_loc = T * u_glob and K_glob = T^T * K_loc * T.
func transformMatrix(kind ModelKind, g elemGeom) []float64 {
	switch kind {
	case Truss2D:
		c, s := g.ex[0], g.ex[1]
		return []float64{
			c, s, 0, 0,
			-s, c, 0, 0,
			0, 0, c, s,
			0, 0, -s, c,
		}

	case Truss3D:
		t := make([]float64, 36)
		r := [3][3]float64{g.ex, g.ey, g.ez}
		for blk := 0; blk < 2; blk++ {
			off := blk * 3
			for i := 0; i < 3; i++ {
				for j := 0; j < 3; j++ {
					t[(off+i)*6+(off+j)] = r[i][j]
				}
			}
		}
		return t

	case Frame2D:
		c, s := g.ex[0], g.ex[1]
		return []float64{
			c, s, 0, 0, 0, 0,
			-s, c, 0, 0, 0, 0,
			0, 0, 1, 0, 0, 0,
			0, 0, 0, c, s, 0,
			0, 0, 0, -s, c, 0,
			0, 0, 0, 0, 0, 1,
		}

	case Frame3D:
		t := make([]float64, 144)
		r := [3][3]float64{g.ex, g.ey, g.ez}
		for blk := 0; blk < 4; blk++ {
			off := blk * 3
			for i := 0; i < 3; i++ {
				for j := 0; j < 3; j++ {
					t[(off+i)*12+(off+j)] = r[i][j]
				}
			}
		}
		return t
	}
	return nil
}

// transformToGlobal computes K_glob = T^T * K_loc * T for n x n row-major matrices.
func transformToGlobal(kLoc, T []float64, n int) []float64 {
	tmp := make([]float64, n*n)
	// tmp = K_loc * T
	for i := 0; i < n; i++ {
		for j := 0; j < n; j++ {
			var sum float64
			for k := 0; k < n; k++ {
				sum += kLoc[i*n+k] * T[k*n+j]
			}
			tmp[i*n+j] = sum
		}
	}
	// out = T^T * tmp
	out := make([]float64, n*n)
	for i := 0; i < n; i++ {
		for j := 0; j < n; j++ {
			var sum float64
			for k := 0; k < n; k++ {
				sum += T[k*n+i] * tmp[k*n+j]
			}
			out[i*n+j] = sum
		}
	}
	return out
}

// localConsistentUDL computes the equivalent consistent nodal load vector in local coordinates
// for uniform local load intensities (qx, qy, qz) per unit length along an element of length L.
func localConsistentUDL(kind ModelKind, qx, qy, qz, L float64) []float64 {
	switch kind {
	case Truss2D:
		return []float64{qx * L / 2, qy * L / 2, qx * L / 2, qy * L / 2}
	case Truss3D:
		return []float64{qx * L / 2, qy * L / 2, qz * L / 2, qx * L / 2, qy * L / 2, qz * L / 2}
	case Frame2D:
		// Consistent Hermite beam nodal loads for uniform transverse load qy (local +y):
		// f = [qx*L/2, qy*L/2, +qy*L^2/12, qx*L/2, qy*L/2, -qy*L^2/12]
		return []float64{
			qx * L / 2,
			qy * L / 2,
			qy * L * L / 12.0,
			qx * L / 2,
			qy * L / 2,
			-qy * L * L / 12.0,
		}
	case Frame3D:
		// In xz plane dw/dx = -ry, so positive qz produces negative ry moment at node I and positive at node J.
		return []float64{
			qx * L / 2,
			qy * L / 2,
			qz * L / 2,
			0,
			-qz * L * L / 12.0,
			qy * L * L / 12.0,
			qx * L / 2,
			qy * L / 2,
			qz * L / 2,
			0,
			qz * L * L / 12.0,
			-qy * L * L / 12.0,
		}
	}
	return nil
}

func matVecDense(a []float64, x []float64, n int) []float64 {
	y := make([]float64, n)
	for i := 0; i < n; i++ {
		var sum float64
		off := i * n
		for j := 0; j < n; j++ {
			sum += a[off+j] * x[j]
		}
		y[i] = sum
	}
	return y
}

func matTVecDense(a []float64, x []float64, n int) []float64 {
	y := make([]float64, n)
	for i := 0; i < n; i++ {
		xi := x[i]
		if xi == 0 {
			continue
		}
		off := i * n
		for j := 0; j < n; j++ {
			y[j] += a[off+j] * xi
		}
	}
	return y
}
