package topopt

import (
	"fmt"
	"math"

	"github.com/VideoGameOutlaw/trusswork/internal/continuum"
	"github.com/VideoGameOutlaw/trusswork/internal/linalg"
)

// Config defines a 2D SIMP (Solid Isotropic Material with Penalization) topology optimization problem.
// Elements are indexed column-by-column: elemID(ex, ey) = ex*NelY + ey, with ey=0 at the bottom.
// Nodes are indexed column-by-column: nodeID(ix, iy) = ix*(NelY+1) + iy.
type Config struct {
	Name          string
	NelX          int
	NelY          int
	VolFrac       float64 // Target volume fraction in (0, 1)
	Penal         float64 // SIMP penalization exponent p (default 3.0)
	RMin          float64 // Sensitivity filter radius in element widths (default 1.5)
	E0            float64 // Solid material Young's modulus (default 1.0)
	EMin          float64 // Void regularization modulus (default 1e-9)
	Nu            float64 // Poisson's ratio (default 0.3)
	MaxIter       int     // Maximum OC iterations (default 60)
	TolChange     float64 // Stopping criterion on max_e |rho_new - rho_old| (default 0.01)
	MoveLimit     float64 // OC move limit per iteration (default 0.2)
	SnapshotEvery int     // Record density snapshot every N iterations (0 = none)
	Fixed         []continuum.FixedDOF
	Loads         []continuum.NodalLoad
}

// IterRecord logs optimization progress at one iteration.
type IterRecord struct {
	Iteration  int     `json:"iter"`
	Compliance float64 `json:"compliance"`
	VolumeFrac float64 `json:"volFrac"`
	MaxChange  float64 `json:"maxChange"`
}

// Snapshot stores a copy of the density field at a specific iteration.
type Snapshot struct {
	Iteration  int       `json:"iter"`
	Compliance float64   `json:"compliance"`
	Densities  []float64 `json:"densities"`
}

// Result contains the converged SIMP density field and optimization trajectory.
type Result struct {
	Config    Config
	Densities []float64 // Length NelX * NelY, indexed ex*NelY + ey
	History   []IterRecord
	Snapshots []Snapshot
	Converged bool
}

// DensityAt returns the optimized density of element (ex, ey).
func (r *Result) DensityAt(ex, ey int) float64 {
	return r.Densities[ex*r.Config.NelY+ey]
}

// NodeID returns the structured mesh node index for grid vertex (ix, iy) with iy=0 at bottom.
func NodeID(nely, ix, iy int) int {
	return ix*(nely+1) + iy
}

type filterNeighbor struct {
	elem   int
	weight float64
}

// Optimize executes the SIMP topology optimization loop using Optimality Criteria (OC)
// with Lagrange multiplier bisection and Sigmund's mesh-independent sensitivity filter.
func Optimize(cfg Config) (*Result, error) {
	if cfg.NelX < 2 || cfg.NelY < 2 {
		return nil, fmt.Errorf("topopt: grid must be at least 2x2 (got %dx%d)", cfg.NelX, cfg.NelY)
	}
	if cfg.VolFrac <= 0 || cfg.VolFrac >= 1 {
		return nil, fmt.Errorf("topopt: VolFrac must be in (0, 1), got %g", cfg.VolFrac)
	}
	if cfg.Penal <= 0 {
		cfg.Penal = 3.0
	}
	if cfg.RMin <= 0 {
		cfg.RMin = 1.5
	}
	if cfg.E0 <= 0 {
		cfg.E0 = 1.0
	}
	if cfg.EMin <= 0 {
		cfg.EMin = 1e-9
	}
	if cfg.Nu == 0 {
		cfg.Nu = 0.3
	}
	if cfg.MaxIter <= 0 {
		cfg.MaxIter = 60
	}
	if cfg.TolChange <= 0 {
		cfg.TolChange = 0.01
	}
	if cfg.MoveLimit <= 0 {
		cfg.MoveLimit = 0.2
	}

	nelx, nely := cfg.NelX, cfg.NelY
	nElem := nelx * nely
	nNodes := (nelx + 1) * (nely + 1)
	nDOF := 2 * nNodes

	// Compute reference unit-square Q4 stiffness matrix K0 for E = 1.0.
	unitCoords := [4][2]float64{{0, 0}, {1, 0}, {1, 1}, {0, 1}}
	unitMat := continuum.Material{E: 1.0, Nu: cfg.Nu, Thickness: 1.0, Formulation: continuum.PlaneStress}
	k0, err := continuum.Q4Stiffness(unitCoords, unitMat)
	if err != nil {
		return nil, fmt.Errorf("topopt: reference Q4 stiffness: %w", err)
	}

	// Build DOF partition map (global DOF -> free DOF index, or -1 if constrained).
	fixedMask := make([]bool, nDOF)
	for _, bc := range cfg.Fixed {
		if bc.Node < 0 || bc.Node >= nNodes || (bc.DOF != 0 && bc.DOF != 1) {
			return nil, fmt.Errorf("topopt: invalid BC node=%d dof=%d", bc.Node, bc.DOF)
		}
		fixedMask[2*bc.Node+bc.DOF] = true
	}

	dofToFree := make([]int, nDOF)
	freeCount := 0
	for i := 0; i < nDOF; i++ {
		if fixedMask[i] {
			dofToFree[i] = -1
		} else {
			dofToFree[i] = freeCount
			freeCount++
		}
	}
	if freeCount == 0 {
		return nil, fmt.Errorf("topopt: all DOFs are constrained")
	}

	// Assemble condensed load vector f_free.
	fFree := make([]float64, freeCount)
	for _, ld := range cfg.Loads {
		if ld.Node < 0 || ld.Node >= nNodes {
			return nil, fmt.Errorf("topopt: invalid load node %d", ld.Node)
		}
		if fi := dofToFree[2*ld.Node]; fi >= 0 {
			fFree[fi] += ld.FX
		}
		if fi := dofToFree[2*ld.Node+1]; fi >= 0 {
			fFree[fi] += ld.FY
		}
	}

	// Precompute each element's 8 free-DOF indices (or -1 if constrained).
	elemFreeDOFs := make([][8]int, nElem)
	for ex := 0; ex < nelx; ex++ {
		for ey := 0; ey < nely; ey++ {
			e := ex*nely + ey
			n0 := NodeID(nely, ex, ey)
			n1 := NodeID(nely, ex+1, ey)
			n2 := NodeID(nely, ex+1, ey+1)
			n3 := NodeID(nely, ex, ey+1)
			nodes := [4]int{n0, n1, n2, n3}
			for a := 0; a < 4; a++ {
				elemFreeDOFs[e][2*a] = dofToFree[2*nodes[a]]
				elemFreeDOFs[e][2*a+1] = dofToFree[2*nodes[a]+1]
			}
		}
	}

	// Precompute mesh-independent conic sensitivity filter weights H_ef = max(0, rmin - dist(e, f)).
	neighbors := make([][]filterNeighbor, nElem)
	weightSums := make([]float64, nElem)
	rCeil := int(math.Ceil(cfg.RMin))
	for ex := 0; ex < nelx; ex++ {
		for ey := 0; ey < nely; ey++ {
			e := ex*nely + ey
			var wSum float64
			xMin := maxInt(0, ex-rCeil)
			xMax := minInt(nelx-1, ex+rCeil)
			yMin := maxInt(0, ey-rCeil)
			yMax := minInt(nely-1, ey+rCeil)
			for fx := xMin; fx <= xMax; fx++ {
				for fy := yMin; fy <= yMax; fy++ {
					dist := math.Hypot(float64(ex-fx), float64(ey-fy))
					w := cfg.RMin - dist
					if w > 0 {
						f := fx*nely + fy
						neighbors[e] = append(neighbors[e], filterNeighbor{elem: f, weight: w})
						wSum += w
					}
				}
			}
			weightSums[e] = wSum
		}
	}

	// Initialize uniform feasible density field rho_e = VolFrac.
	rho := make([]float64, nElem)
	for i := range rho {
		rho[i] = cfg.VolFrac
	}
	dc := make([]float64, nElem)
	dcFilt := make([]float64, nElem)
	rhoNew := make([]float64, nElem)

	history := make([]IterRecord, 0, cfg.MaxIter)
	var snapshots []Snapshot
	converged := false

	// Precompute static CSR sparsity pattern of K_ff once so each iteration simply updates values.
	patternBuilder := linalg.NewBuilder(freeCount, freeCount)
	for e := 0; e < nElem; e++ {
		dofs := elemFreeDOFs[e]
		for i := 0; i < 8; i++ {
			ri := dofs[i]
			if ri < 0 {
				continue
			}
			for j := 0; j < 8; j++ {
				cj := dofs[j]
				if cj < 0 {
					continue
				}
				patternBuilder.Add(ri, cj, 1.0)
			}
		}
	}
	kFF := patternBuilder.Build()

	// Map each (element, i, j) -> index inside kFF.Values for zero-allocation fast assembly!
	elemValIdx := make([][64]int, nElem)
	for e := 0; e < nElem; e++ {
		dofs := elemFreeDOFs[e]
		for i := 0; i < 8; i++ {
			ri := dofs[i]
			for j := 0; j < 8; j++ {
				cj := dofs[j]
				if ri < 0 || cj < 0 {
					elemValIdx[e][i*8+j] = -1
					continue
				}
				// Binary search in row ri for column cj.
				lo, hi := kFF.RowPtr[ri], kFF.RowPtr[ri+1]-1
				found := -1
				for lo <= hi {
					mid := (lo + hi) / 2
					c := kFF.ColIdx[mid]
					if c == cj {
						found = mid
						break
					}
					if c < cj {
						lo = mid + 1
					} else {
						hi = mid - 1
					}
				}
				elemValIdx[e][i*8+j] = found
			}
		}
	}

	dE := cfg.E0 - cfg.EMin

	for iter := 1; iter <= cfg.MaxIter; iter++ {
		// 1. Assemble K_ff(rho) directly into precomputed CSR values.
		for k := range kFF.Values {
			kFF.Values[k] = 0
		}
		for e := 0; e < nElem; e++ {
			ee := cfg.EMin + math.Pow(rho[e], cfg.Penal)*dE
			idxMap := elemValIdx[e]
			for m := 0; m < 64; m++ {
				if idx := idxMap[m]; idx >= 0 {
					kFF.Values[idx] += ee * k0[m]
				}
			}
		}

		// 2. Solve K_ff * u_f = f_f via Skyline Cholesky (column-major ordering already minimizes bandwidth).
		chol, err := linalg.FactorizeSkyline(kFF)
		if err != nil {
			return nil, fmt.Errorf("topopt iter %d: %w", iter, err)
		}
		uFree := chol.Solve(fFree)

		// 3. Evaluate objective compliance c and analytical sensitivities dc/drho_e.
		var compliance float64
		for e := 0; e < nElem; e++ {
			dofs := elemFreeDOFs[e]
			var ue [8]float64
			for a := 0; a < 8; a++ {
				if dofs[a] >= 0 {
					ue[a] = uFree[dofs[a]]
				}
			}
			// ce = u_e^T * K0 * u_e
			var ce float64
			for i := 0; i < 8; i++ {
				ui := ue[i]
				if ui == 0 {
					continue
				}
				off := i * 8
				var rowSum float64
				for j := 0; j < 8; j++ {
					rowSum += k0[off+j] * ue[j]
				}
				ce += ui * rowSum
			}
			re := rho[e]
			ee := cfg.EMin + math.Pow(re, cfg.Penal)*dE
			compliance += ee * ce
			dc[e] = -cfg.Penal * math.Pow(re, cfg.Penal-1.0) * dE * ce
		}

		// 4. Mesh-independent sensitivity filter (Sigmund).
		for e := 0; e < nElem; e++ {
			var num float64
			for _, nb := range neighbors[e] {
				num += nb.weight * rho[nb.elem] * dc[nb.elem]
			}
			denom := math.Max(1e-3, rho[e]) * weightSums[e]
			dcFilt[e] = num / denom
		}

		// 5. Optimality Criteria (OC) update with bisection on Lagrange multiplier lambda.
		l1 := 0.0
		l2 := 1e9
		targetVol := cfg.VolFrac * float64(nElem)

		// Ensure upper bracket l2 gives volume <= targetVol.
		for {
			var vTest float64
			for e := 0; e < nElem; e++ {
				vTest += ocUpdateElem(rho[e], dcFilt[e], l2, cfg.MoveLimit)
			}
			if vTest <= targetVol || l2 > 1e20 {
				break
			}
			l2 *= 10.0
		}

		for (l2-l1)/(l1+l2+1e-30) > 1e-4 && (l2-l1) > 1e-14 {
			lmid := 0.5 * (l1 + l2)
			var volSum float64
			for e := 0; e < nElem; e++ {
				rn := ocUpdateElem(rho[e], dcFilt[e], lmid, cfg.MoveLimit)
				rhoNew[e] = rn
				volSum += rn
			}
			if volSum > targetVol {
				l1 = lmid
			} else {
				l2 = lmid
			}
		}

		var maxChange, volSum float64
		for e := 0; e < nElem; e++ {
			if diff := math.Abs(rhoNew[e] - rho[e]); diff > maxChange {
				maxChange = diff
			}
			rho[e] = rhoNew[e]
			volSum += rho[e]
		}
		volFracActual := volSum / float64(nElem)

		history = append(history, IterRecord{
			Iteration:  iter,
			Compliance: compliance,
			VolumeFrac: volFracActual,
			MaxChange:  maxChange,
		})

		if cfg.SnapshotEvery > 0 && (iter == 1 || iter%cfg.SnapshotEvery == 0) {
			cp := make([]float64, nElem)
			copy(cp, rho)
			snapshots = append(snapshots, Snapshot{
				Iteration:  iter,
				Compliance: compliance,
				Densities:  cp,
			})
		}

		if iter >= 5 && maxChange <= cfg.TolChange {
			converged = true
			break
		}
	}

	// Ensure final converged state is included in snapshots when enabled.
	if cfg.SnapshotEvery > 0 && len(history) > 0 {
		lastIter := history[len(history)-1].Iteration
		if len(snapshots) == 0 || snapshots[len(snapshots)-1].Iteration != lastIter {
			cp := make([]float64, nElem)
			copy(cp, rho)
			snapshots = append(snapshots, Snapshot{
				Iteration:  lastIter,
				Compliance: history[len(history)-1].Compliance,
				Densities:  cp,
			})
		}
	}

	return &Result{
		Config:    cfg,
		Densities: rho,
		History:   history,
		Snapshots: snapshots,
		Converged: converged,
	}, nil
}

func ocUpdateElem(re, dce, lambda, move float64) float64 {
	if lambda <= 0 {
		return math.Min(1.0, re+move)
	}
	ratio := -dce / lambda
	if ratio < 0 {
		ratio = 0
	}
	be := math.Sqrt(ratio) // Damping exponent eta = 0.5
	cand := re * be
	lo := math.Max(0.0, re-move)
	hi := math.Min(1.0, re+move)
	if cand < lo {
		return lo
	}
	if cand > hi {
		return hi
	}
	return cand
}

func minInt(a, b int) int {
	if a < b {
		return a
	}
	return b
}

func maxInt(a, b int) int {
	if a > b {
		return a
	}
	return b
}
