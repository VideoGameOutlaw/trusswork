package topopt

import "github.com/VideoGameOutlaw/trusswork/internal/continuum"

// MBBBeam returns the classic half-symmetry Messerschmitt-Bölkow-Blohm (MBB) beam benchmark:
//   - Left vertical edge (ix = 0): symmetry roller ux = 0
//   - Bottom-right corner (ix = nelx, iy = 0): vertical roller uy = 0
//   - Top-left corner (ix = 0, iy = nely): downward point load FY = -1.0
func MBBBeam(nelx, nely int, volFrac float64) Config {
	var fixed []continuum.FixedDOF
	for iy := 0; iy <= nely; iy++ {
		fixed = append(fixed, continuum.FixedDOF{Node: NodeID(nely, 0, iy), DOF: 0})
	}
	fixed = append(fixed, continuum.FixedDOF{Node: NodeID(nely, nelx, 0), DOF: 1})

	loads := []continuum.NodalLoad{
		{Node: NodeID(nely, 0, nely), FY: -1.0},
	}

	return Config{
		Name:      "MBB Beam (Half-Symmetry)",
		NelX:      nelx,
		NelY:      nely,
		VolFrac:   volFrac,
		Penal:     3.0,
		RMin:      2.0,
		E0:        1.0,
		EMin:      1e-9,
		Nu:        0.3,
		MaxIter:   60,
		TolChange: 0.01,
		MoveLimit: 0.2,
		Fixed:     fixed,
		Loads:     loads,
	}
}

// Cantilever returns a classic tip-loaded cantilever beam topology optimization benchmark:
//   - Left vertical edge (ix = 0): fully clamped (ux = 0, uy = 0)
//   - Mid-height right edge (ix = nelx, iy = nely/2): downward point load FY = -1.0
func Cantilever(nelx, nely int, volFrac float64) Config {
	var fixed []continuum.FixedDOF
	for iy := 0; iy <= nely; iy++ {
		nid := NodeID(nely, 0, iy)
		fixed = append(fixed,
			continuum.FixedDOF{Node: nid, DOF: 0},
			continuum.FixedDOF{Node: nid, DOF: 1},
		)
	}
	loads := []continuum.NodalLoad{
		{Node: NodeID(nely, nelx, nely/2), FY: -1.0},
	}

	return Config{
		Name:      "Cantilever Beam",
		NelX:      nelx,
		NelY:      nely,
		VolFrac:   volFrac,
		Penal:     3.0,
		RMin:      1.8,
		E0:        1.0,
		EMin:      1e-9,
		Nu:        0.3,
		MaxIter:   60,
		TolChange: 0.01,
		MoveLimit: 0.2,
		Fixed:     fixed,
		Loads:     loads,
	}
}

// Bridge returns a simply-supported arch-bridge topology optimization benchmark:
//   - Bottom-left corner (0, 0): pinned (ux = 0, uy = 0)
//   - Bottom-right corner (nelx, 0): pinned (ux = 0, uy = 0) for arch thrust reaction
//   - Uniform downward deck traffic load distributed across the bottom chord (iy = 0)
func Bridge(nelx, nely int, volFrac float64) Config {
	fixed := []continuum.FixedDOF{
		{Node: NodeID(nely, 0, 0), DOF: 0},
		{Node: NodeID(nely, 0, 0), DOF: 1},
		{Node: NodeID(nely, nelx, 0), DOF: 0},
		{Node: NodeID(nely, nelx, 0), DOF: 1},
	}

	var loads []continuum.NodalLoad
	for ix := 1; ix < nelx; ix++ {
		loads = append(loads, continuum.NodalLoad{
			Node: NodeID(nely, ix, 0),
			FY:   -1.0 / float64(nelx-1),
		})
	}

	return Config{
		Name:      "Tied-Arch Bridge",
		NelX:      nelx,
		NelY:      nely,
		VolFrac:   volFrac,
		Penal:     3.0,
		RMin:      1.8,
		E0:        1.0,
		EMin:      1e-9,
		Nu:        0.3,
		MaxIter:   60,
		TolChange: 0.01,
		MoveLimit: 0.2,
		Fixed:     fixed,
		Loads:     loads,
	}
}
