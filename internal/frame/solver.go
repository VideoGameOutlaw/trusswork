package frame

import (
	"fmt"

	"github.com/VideoGameOutlaw/trusswork/internal/linalg"
)

// SolveStatic performs a linear static finite element analysis of the structural model.
func SolveStatic(m *Model) (*StaticResult, error) {
	if len(m.Nodes) == 0 || len(m.Elements) == 0 {
		return nil, fmt.Errorf("frame: model %q has no nodes or elements", m.Name)
	}
	dpn := m.Kind.DOFsPerNode()
	nDOF := len(m.Nodes) * dpn

	// Precompute element geometries, local stiffnesses, and local distributed loads.
	nElem := len(m.Elements)
	geoms := make([]elemGeom, nElem)
	localQ := make([][3]float64, nElem)

	for ei, e := range m.Elements {
		if e.I < 0 || e.I >= len(m.Nodes) || e.J < 0 || e.J >= len(m.Nodes) {
			return nil, fmt.Errorf("frame: element %d references out-of-range node (%d, %d)", ei, e.I, e.J)
		}
		g, err := computeElemGeom(m.Kind, m.Nodes[e.I], m.Nodes[e.J], e.Roll)
		if err != nil {
			return nil, fmt.Errorf("frame: element %d: %w", ei, err)
		}
		geoms[ei] = g
	}

	for _, dl := range m.DistributedLoads {
		if dl.Element < 0 || dl.Element >= nElem {
			return nil, fmt.Errorf("frame: distributed load references invalid element %d", dl.Element)
		}
		if dl.Global {
			g := geoms[dl.Element]
			qGlob := [3]float64{dl.QX, dl.QY, dl.QZ}
			localQ[dl.Element][0] += dot3(qGlob, g.ex)
			localQ[dl.Element][1] += dot3(qGlob, g.ey)
			localQ[dl.Element][2] += dot3(qGlob, g.ez)
		} else {
			localQ[dl.Element][0] += dl.QX
			localQ[dl.Element][1] += dl.QY
			localQ[dl.Element][2] += dl.QZ
		}
	}

	// Assemble global stiffness matrix K and equivalent nodal load vector F.
	kBuilder := linalg.NewBuilder(nDOF, nDOF)
	fGlobal := make([]float64, nDOF)

	for ei, e := range m.Elements {
		g := geoms[ei]
		nLoc := 2 * dpn
		kLoc := localStiffness(m.Kind, e, g.L)
		T := transformMatrix(m.Kind, g)
		kGlob := transformToGlobal(kLoc, T, nLoc)
		dofs := elementDOFs(m.Kind, e)
		kBuilder.AddSymmetric(dofs, kGlob)

		q := localQ[ei]
		if q[0] != 0 || q[1] != 0 || q[2] != 0 {
			fLoc := localConsistentUDL(m.Kind, q[0], q[1], q[2], g.L)
			fElemGlob := matTVecDense(T, fLoc, nLoc)
			for k, dof := range dofs {
				fGlobal[dof] += fElemGlob[k]
			}
		}
	}

	for _, pl := range m.PointLoads {
		if pl.Node < 0 || pl.Node >= len(m.Nodes) {
			return nil, fmt.Errorf("frame: point load references invalid node %d", pl.Node)
		}
		base := pl.Node * dpn
		switch m.Kind {
		case Truss2D:
			fGlobal[base] += pl.FX
			fGlobal[base+1] += pl.FY
		case Truss3D:
			fGlobal[base] += pl.FX
			fGlobal[base+1] += pl.FY
			fGlobal[base+2] += pl.FZ
		case Frame2D:
			fGlobal[base] += pl.FX
			fGlobal[base+1] += pl.FY
			fGlobal[base+2] += pl.MZ
		case Frame3D:
			fGlobal[base] += pl.FX
			fGlobal[base+1] += pl.FY
			fGlobal[base+2] += pl.FZ
			fGlobal[base+3] += pl.MX
			fGlobal[base+4] += pl.MY
			fGlobal[base+5] += pl.MZ
		}
	}

	kGlobal := kBuilder.Build()

	// Partition DOFs into constrained (Dirichlet) and free DOFs.
	fixed := make([]bool, nDOF)
	prescribed := make([]float64, nDOF)
	for _, s := range m.Supports {
		if s.Node < 0 || s.Node >= len(m.Nodes) {
			return nil, fmt.Errorf("frame: support references invalid node %d", s.Node)
		}
		base := s.Node * dpn
		setBC := func(offset int, isFixed bool, val float64) {
			if isFixed {
				fixed[base+offset] = true
				prescribed[base+offset] = val
			}
		}
		switch m.Kind {
		case Truss2D:
			setBC(0, s.UX, s.DX)
			setBC(1, s.UY, s.DY)
		case Truss3D:
			setBC(0, s.UX, s.DX)
			setBC(1, s.UY, s.DY)
			setBC(2, s.UZ, s.DZ)
		case Frame2D:
			setBC(0, s.UX, s.DX)
			setBC(1, s.UY, s.DY)
			setBC(2, s.RZ, s.DRZ)
		case Frame3D:
			setBC(0, s.UX, s.DX)
			setBC(1, s.UY, s.DY)
			setBC(2, s.UZ, s.DZ)
			setBC(3, s.RX, s.DRX)
			setBC(4, s.RY, s.DRY)
			setBC(5, s.RZ, s.DRZ)
		}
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
	if len(freeDOFs) == 0 {
		return nil, fmt.Errorf("frame: all DOFs are constrained")
	}

	// Build condensed system K_ff * u_f = f_f - K_fc * u_c.
	kFF := kGlobal.ExtractSubmatrix(freeDOFs)
	rhs := make([]float64, len(freeDOFs))
	for i, dof := range freeDOFs {
		rhs[i] = fGlobal[dof]
	}

	hasNonZeroPrescribed := false
	for _, dof := range fixedDOFs {
		if prescribed[dof] != 0 {
			hasNonZeroPrescribed = true
			break
		}
	}
	if hasNonZeroPrescribed {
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

	chol, err := linalg.FactorizeSkylineRCM(kFF)
	if err != nil {
		return nil, fmt.Errorf("frame: singular or unstable structure: %w", err)
	}
	uFree := chol.Solve(rhs)

	uGlobal := make([]float64, nDOF)
	for i, dof := range freeDOFs {
		uGlobal[dof] = uFree[i]
	}
	for _, dof := range fixedDOFs {
		uGlobal[dof] = prescribed[dof]
	}

	// Recover reactions R = K * u - F_global.
	ku := make([]float64, nDOF)
	kGlobal.MulVec(uGlobal, ku)
	reactions := make([]float64, nDOF)
	for i := 0; i < nDOF; i++ {
		if fixed[i] {
			reactions[i] = ku[i] - fGlobal[i]
		}
	}
	strainEnergy := 0.5 * linalg.Dot(uGlobal, ku)

	// Recover local internal forces per element.
	forces := make([]ElementForces, nElem)
	for ei, e := range m.Elements {
		g := geoms[ei]
		nLoc := 2 * dpn
		dofs := elementDOFs(m.Kind, e)
		uElemGlob := make([]float64, nLoc)
		for k, dof := range dofs {
			uElemGlob[k] = uGlobal[dof]
		}
		T := transformMatrix(m.Kind, g)
		uLoc := matVecDense(T, uElemGlob, nLoc)
		kLoc := localStiffness(m.Kind, e, g.L)
		fInt := matVecDense(kLoc, uLoc, nLoc)

		q := localQ[ei]
		if q[0] != 0 || q[1] != 0 || q[2] != 0 {
			fEq := localConsistentUDL(m.Kind, q[0], q[1], q[2], g.L)
			for k := range fInt {
				fInt[k] -= fEq[k]
			}
		}

		ef := ElementForces{
			Element: ei,
			Length:  g.L,
			QX:      q[0],
			QY:      q[1],
		}
		switch m.Kind {
		case Truss2D:
			ef.N1 = -fInt[0]
			ef.N2 = fInt[2]
		case Truss3D:
			ef.N1 = -fInt[0]
			ef.N2 = fInt[3]
		case Frame2D:
			ef.N1 = -fInt[0]
			ef.V1 = fInt[1]
			ef.M1 = -fInt[2]
			ef.N2 = fInt[3]
			ef.V2 = -fInt[4]
			ef.M2 = fInt[5]
		case Frame3D:
			ef.N1 = -fInt[0]
			ef.V1 = fInt[1]
			ef.Vz1 = fInt[2]
			ef.T1 = -fInt[3]
			ef.My1 = -fInt[4]
			ef.M1 = -fInt[5]
			ef.N2 = fInt[6]
			ef.V2 = -fInt[7]
			ef.Vz2 = -fInt[8]
			ef.T2 = fInt[9]
			ef.My2 = fInt[10]
			ef.M2 = fInt[11]
		}
		if e.Sec.A > 0 {
			ef.AxialStress = 0.5 * (ef.N1 + ef.N2) / e.Sec.A
		}
		forces[ei] = ef
	}

	return &StaticResult{
		Model:         m,
		Displacements: uGlobal,
		Reactions:     reactions,
		Forces:        forces,
		TotalDOFs:     nDOF,
		FreeDOFs:      len(freeDOFs),
		StrainEnergy:  strainEnergy,
	}, nil
}

// SolveBuckling performs linear elastic buckling eigenanalysis:
//  1. Solves the linear static problem to obtain reference axial forces N_e.
//  2. Assembles elastic stiffness K and geometric stiffness K_g(N_e).
//  3. Solves the generalized eigenproblem K_ff * phi = lambda * (-K_g,ff) * phi
//     via the Lanczos generalized eigensolver for the smallest positive critical load factors.
func SolveBuckling(m *Model, numModes int) (*BucklingResult, error) {
	if numModes <= 0 {
		numModes = 1
	}
	stat, err := SolveStatic(m)
	if err != nil {
		return nil, fmt.Errorf("buckling static pre-solve: %w", err)
	}

	dpn := m.Kind.DOFsPerNode()
	nDOF := len(m.Nodes) * dpn
	nLoc := 2 * dpn

	kBuilder := linalg.NewBuilder(nDOF, nDOF)
	bBuilder := linalg.NewBuilder(nDOF, nDOF) // B = -K_g (compressive geometric stiffness)

	for ei, e := range m.Elements {
		g, err := computeElemGeom(m.Kind, m.Nodes[e.I], m.Nodes[e.J], e.Roll)
		if err != nil {
			return nil, err
		}
		dofs := elementDOFs(m.Kind, e)
		T := transformMatrix(m.Kind, g)

		kLoc := localStiffness(m.Kind, e, g.L)
		kGlob := transformToGlobal(kLoc, T, nLoc)
		kBuilder.AddSymmetric(dofs, kGlob)

		nAvg := 0.5 * (stat.Forces[ei].N1 + stat.Forces[ei].N2)
		if nAvg != 0 {
			// B = -K_g(N) = K_g(-N)
			bLoc := localGeomStiffness(m.Kind, -nAvg, g.L)
			bGlob := transformToGlobal(bLoc, T, nLoc)
			bBuilder.AddSymmetric(dofs, bGlob)
		}
	}

	kGlobal := kBuilder.Build()
	bGlobal := bBuilder.Build()

	fixed := make([]bool, nDOF)
	for _, s := range m.Supports {
		base := s.Node * dpn
		switch m.Kind {
		case Truss2D:
			if s.UX {
				fixed[base] = true
			}
			if s.UY {
				fixed[base+1] = true
			}
		case Truss3D:
			if s.UX {
				fixed[base] = true
			}
			if s.UY {
				fixed[base+1] = true
			}
			if s.UZ {
				fixed[base+2] = true
			}
		case Frame2D:
			if s.UX {
				fixed[base] = true
			}
			if s.UY {
				fixed[base+1] = true
			}
			if s.RZ {
				fixed[base+2] = true
			}
		case Frame3D:
			if s.UX {
				fixed[base] = true
			}
			if s.UY {
				fixed[base+1] = true
			}
			if s.UZ {
				fixed[base+2] = true
			}
			if s.RX {
				fixed[base+3] = true
			}
			if s.RY {
				fixed[base+4] = true
			}
			if s.RZ {
				fixed[base+5] = true
			}
		}
	}

	freeDOFs := make([]int, 0, nDOF)
	for i := 0; i < nDOF; i++ {
		if !fixed[i] {
			freeDOFs = append(freeDOFs, i)
		}
	}

	kFF := kGlobal.ExtractSubmatrix(freeDOFs)
	bFF := bGlobal.ExtractSubmatrix(freeDOFs)

	rawModes, err := linalg.LanczosBuckling(kFF, bFF, numModes)
	if err != nil {
		return nil, fmt.Errorf("buckling eigensolve: %w", err)
	}

	modes := make([]BucklingMode, len(rawModes))
	for i, rm := range rawModes {
		full := make([]float64, nDOF)
		for k, dof := range freeDOFs {
			full[dof] = rm.Vector[k]
		}
		modes[i] = BucklingMode{
			Factor: rm.Lambda,
			Shape:  full,
		}
	}

	return &BucklingResult{
		Static: stat,
		Modes:  modes,
	}, nil
}
