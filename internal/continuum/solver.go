package continuum

import (
	"fmt"
	"math"

	"github.com/VideoGameOutlaw/trusswork/internal/linalg"
)

// SolverKind chooses between direct Skyline Cholesky and iterative PCG.
type SolverKind int

const (
	SolverCholesky SolverKind = iota
	SolverPCG
)

// SolveOptions configures the Q4 continuum linear solver.
type SolveOptions struct {
	Solver  SolverKind
	Precond linalg.Preconditioner // Used when Solver == SolverPCG (default PrecondIC0)
	Tol     float64               // PCG relative tolerance (default 1e-10)
}

// Result stores the complete 2D Q4 elasticity solution including Gauss-point and averaged nodal stresses.
type Result struct {
	Mesh           *Mesh
	Displacements  []float64      // Global [ux0, uy0, ux1, uy1, ...]
	ElemStress     []StressState  // Element centroid stress states
	GaussStress    [][4]StressState // 2x2 Gauss-point stresses per element
	NodalStress    []StressState  // Area-weighted averaged nodal stress tensor
	NodalVonMises  []float64      // Averaged nodal von Mises stress
	MaxVonMises    float64
	MaxDisp        float64
	Compliance     float64 // f^T u
	SolverIters    int     // Non-zero when solved with PCG
}

// Solve assembles and solves the 2D Q4 linear elasticity problem and recovers stresses.
func Solve(m *Mesh, opts SolveOptions) (*Result, error) {
	if len(m.Nodes) == 0 || len(m.Quads) == 0 {
		return nil, fmt.Errorf("continuum: mesh %q has no nodes or elements", m.Name)
	}
	nNodes := len(m.Nodes)
	nDOF := 2 * nNodes

	kBuilder := linalg.NewBuilder(nDOF, nDOF)
	for qi, q := range m.Quads {
		var coords [4][2]float64
		var dofs [8]int
		for a := 0; a < 4; a++ {
			nid := q.Nodes[a]
			if nid < 0 || nid >= nNodes {
				return nil, fmt.Errorf("continuum: quad %d references invalid node %d", qi, nid)
			}
			coords[a][0] = m.Nodes[nid].X
			coords[a][1] = m.Nodes[nid].Y
			dofs[2*a] = 2 * nid
			dofs[2*a+1] = 2*nid + 1
		}
		ke, err := Q4Stiffness(coords, m.Mat)
		if err != nil {
			return nil, fmt.Errorf("continuum: quad %d: %w", qi, err)
		}
		kBuilder.AddSymmetric(dofs[:], ke[:])
	}

	kGlobal := kBuilder.Build()

	fGlobal := make([]float64, nDOF)
	for _, ld := range m.Loads {
		if ld.Node < 0 || ld.Node >= nNodes {
			return nil, fmt.Errorf("continuum: load references invalid node %d", ld.Node)
		}
		fGlobal[2*ld.Node] += ld.FX
		fGlobal[2*ld.Node+1] += ld.FY
	}

	fixed := make([]bool, nDOF)
	prescribed := make([]float64, nDOF)
	for _, bc := range m.Fixed {
		if bc.Node < 0 || bc.Node >= nNodes || (bc.DOF != 0 && bc.DOF != 1) {
			return nil, fmt.Errorf("continuum: invalid BC node=%d dof=%d", bc.Node, bc.DOF)
		}
		dof := 2*bc.Node + bc.DOF
		fixed[dof] = true
		prescribed[dof] = bc.Value
	}

	freeDOFs := make([]int, 0, nDOF)
	fixedDOFs := make([]int, 0)
	for i := 0; i < nDOF; i++ {
		if fixed[i] {
			fixedDOFs = append(fixedDOFs, i)
		} else {
			freeDOFs = append(freeDOFs, i)
		}
	}

	uGlobal := make([]float64, nDOF)
	for _, dof := range fixedDOFs {
		uGlobal[dof] = prescribed[dof]
	}

	iters := 0
	if len(freeDOFs) > 0 {
		kFF := kGlobal.ExtractSubmatrix(freeDOFs)
		rhs := make([]float64, len(freeDOFs))
		for i, dof := range freeDOFs {
			rhs[i] = fGlobal[dof]
		}

		hasNonZeroBC := false
		for _, dof := range fixedDOFs {
			if prescribed[dof] != 0 {
				hasNonZeroBC = true
				break
			}
		}
		if hasNonZeroBC {
			kFC := kGlobal.ExtractBlock(freeDOFs, fixedDOFs)
			uC := make([]float64, len(fixedDOFs))
			for i, dof := range fixedDOFs {
				uC[i] = prescribed[dof]
			}
			corr := make([]float64, len(freeDOFs))
			kFC.MulVec(uC, corr)
			for i := range rhs {
				rhs[i] -= corr[i]
			}
		}

		var uFree []float64
		if opts.Solver == SolverPCG {
			pc := opts.Precond
			if pc == linalg.PrecondNone {
				pc = linalg.PrecondIC0
			}
			tol := opts.Tol
			if tol <= 0 {
				tol = 1e-10
			}
			pcgRes, err := linalg.SolvePCG(kFF, rhs, linalg.PCGOptions{Precond: pc, Tol: tol})
			if err != nil {
				return nil, fmt.Errorf("continuum pcg: %w", err)
			}
			if !pcgRes.Converged {
				return nil, fmt.Errorf("continuum pcg did not converge (relRes=%g after %d iters)", pcgRes.RelResidual, pcgRes.Iterations)
			}
			uFree = pcgRes.X
			iters = pcgRes.Iterations
		} else {
			chol, err := linalg.FactorizeSkylineRCM(kFF)
			if err != nil {
				return nil, fmt.Errorf("continuum cholesky: %w", err)
			}
			uFree = chol.Solve(rhs)
		}

		for i, dof := range freeDOFs {
			uGlobal[dof] = uFree[i]
		}
	}

	// Stress recovery at Gauss points, element centroids, and area-weighted nodal averaging.
	nElem := len(m.Quads)
	elemStress := make([]StressState, nElem)
	gaussStress := make([][4]StressState, nElem)
	nodalAccum := make([]StressState, nNodes)
	nodalWeight := make([]float64, nNodes)

	var maxVM float64
	for qi, q := range m.Quads {
		var coords [4][2]float64
		var uElem [8]float64
		for a := 0; a < 4; a++ {
			nid := q.Nodes[a]
			coords[a][0] = m.Nodes[nid].X
			coords[a][1] = m.Nodes[nid].Y
			uElem[2*a] = uGlobal[2*nid]
			uElem[2*a+1] = uGlobal[2*nid+1]
		}
		area, err := Q4Area(coords)
		if err != nil {
			return nil, err
		}
		for gIdx, gp := range gauss2x2 {
			st, err := Q4StressAt(coords, m.Mat, uElem, gp[0], gp[1])
			if err != nil {
				return nil, err
			}
			gaussStress[qi][gIdx] = st
			if st.VonMises > maxVM {
				maxVM = st.VonMises
			}
		}
		cent, err := Q4StressAt(coords, m.Mat, uElem, 0, 0)
		if err != nil {
			return nil, err
		}
		elemStress[qi] = cent
		if cent.VonMises > maxVM {
			maxVM = cent.VonMises
		}

		// Accumulate area-weighted centroid stress to each element node.
		for a := 0; a < 4; a++ {
			nid := q.Nodes[a]
			nodalWeight[nid] += area
			nodalAccum[nid].Sxx += area * cent.Sxx
			nodalAccum[nid].Syy += area * cent.Syy
			nodalAccum[nid].Szz += area * cent.Szz
			nodalAccum[nid].Txy += area * cent.Txy
			nodalAccum[nid].Exx += area * cent.Exx
			nodalAccum[nid].Eyy += area * cent.Eyy
			nodalAccum[nid].Gxy += area * cent.Gxy
		}
	}

	nodalStress := make([]StressState, nNodes)
	nodalVM := make([]float64, nNodes)
	for i := 0; i < nNodes; i++ {
		if nodalWeight[i] > 0 {
			invW := 1.0 / nodalWeight[i]
			s := nodalAccum[i]
			s.Sxx *= invW
			s.Syy *= invW
			s.Szz *= invW
			s.Txy *= invW
			s.Exx *= invW
			s.Eyy *= invW
			s.Gxy *= invW
			vm, szz := VonMises(s.Sxx, s.Syy, s.Txy, m.Mat.Nu, m.Mat.Formulation)
			s.Szz = szz
			s.VonMises = vm
			nodalStress[i] = s
			nodalVM[i] = vm
			if vm > maxVM {
				maxVM = vm
			}
		}
	}

	var maxDisp float64
	for i := 0; i < nNodes; i++ {
		ux, uy := uGlobal[2*i], uGlobal[2*i+1]
		d := ux*ux + uy*uy
		if d > maxDisp {
			maxDisp = d
		}
	}
	if maxDisp > 0 {
		maxDisp = math.Sqrt(maxDisp)
	}

	return &Result{
		Mesh:          m,
		Displacements: uGlobal,
		ElemStress:    elemStress,
		GaussStress:   gaussStress,
		NodalStress:   nodalStress,
		NodalVonMises: nodalVM,
		MaxVonMises:   maxVM,
		MaxDisp:       maxDisp,
		Compliance:    linalg.Dot(fGlobal, uGlobal),
		SolverIters:   iters,
	}, nil
}
