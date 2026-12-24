package continuum

// Node represents a 2D continuum mesh vertex.
type Node struct {
	X, Y float64
}

// Quad represents a 4-node Q4 element with node indices in counter-clockwise order.
type Quad struct {
	Nodes [4]int
}

// FixedDOF prescribes a Dirichlet displacement boundary condition on DOF (0=ux, 1=uy) of a node.
type FixedDOF struct {
	Node  int
	DOF   int     // 0 for ux, 1 for uy
	Value float64 // Prescribed displacement
}

// NodalLoad applies a concentrated force at a mesh node.
type NodalLoad struct {
	Node   int
	FX, FY float64
}

// Mesh holds a 2D Q4 finite element discretization, material, boundary conditions, and loads.
type Mesh struct {
	Name  string
	Nodes []Node
	Quads []Quad
	Mat   Material
	Fixed []FixedDOF
	Loads []NodalLoad
	NX    int // Optional grid metadata for structured rectangular meshes
	NY    int
}

// RectMesh generates a structured nx x ny Q4 mesh on [0, width] x [0, height].
// Nodes are numbered column-by-column: nodeID(ix, iy) = ix*(ny+1) + iy,
// which keeps matrix bandwidth minimal when ny <= nx.
func RectMesh(name string, width, height float64, nx, ny int, mat Material) *Mesh {
	m := &Mesh{
		Name:  name,
		Nodes: make([]Node, (nx+1)*(ny+1)),
		Quads: make([]Quad, 0, nx*ny),
		Mat:   mat,
		NX:    nx,
		NY:    ny,
	}
	dx := width / float64(nx)
	dy := height / float64(ny)

	for ix := 0; ix <= nx; ix++ {
		for iy := 0; iy <= ny; iy++ {
			id := ix*(ny+1) + iy
			m.Nodes[id] = Node{
				X: float64(ix) * dx,
				Y: float64(iy) * dy,
			}
		}
	}
	for ix := 0; ix < nx; ix++ {
		for iy := 0; iy < ny; iy++ {
			n0 := ix*(ny+1) + iy
			n1 := (ix+1)*(ny+1) + iy
			n2 := (ix+1)*(ny+1) + (iy + 1)
			n3 := ix*(ny+1) + (iy + 1)
			m.Quads = append(m.Quads, Quad{Nodes: [4]int{n0, n1, n2, n3}})
		}
	}
	return m
}

// NodeID returns the node index at structured grid coordinate (ix, iy).
func (m *Mesh) NodeID(ix, iy int) int {
	return ix*(m.NY+1) + iy
}

// CantileverMesh creates a 2D continuum cantilever beam clamped on the left edge (x=0)
// with a downward parabolic/uniform traction totaling P on the right edge (x=L).
func CantileverMesh(L, H, P float64, nx, ny int, mat Material) *Mesh {
	m := RectMesh("Q4 Cantilever Beam", L, H, nx, ny, mat)
	// Clamp left edge (ix = 0).
	for iy := 0; iy <= ny; iy++ {
		nid := m.NodeID(0, iy)
		m.Fixed = append(m.Fixed,
			FixedDOF{Node: nid, DOF: 0, Value: 0},
			FixedDOF{Node: nid, DOF: 1, Value: 0},
		)
	}
	// Distribute total downward load P uniformly across the right edge via consistent edge lumping.
	for iy := 0; iy <= ny; iy++ {
		w := 1.0 / float64(ny)
		if iy == 0 || iy == ny {
			w *= 0.5
		}
		m.Loads = append(m.Loads, NodalLoad{
			Node: m.NodeID(nx, iy),
			FY:   -P * w,
		})
	}
	return m
}

// BracketMesh creates a deep plate/corbel clamped on the left with a downward tip load at the top-right.
func DeepBeamMesh(L, H, P float64, nx, ny int, mat Material) *Mesh {
	m := RectMesh("Q4 Simply Supported Deep Beam", L, H, nx, ny, mat)
	// Pin bottom-left corner, roller at bottom-right corner.
	bl := m.NodeID(0, 0)
	br := m.NodeID(nx, 0)
	m.Fixed = append(m.Fixed,
		FixedDOF{Node: bl, DOF: 0, Value: 0},
		FixedDOF{Node: bl, DOF: 1, Value: 0},
		FixedDOF{Node: br, DOF: 1, Value: 0},
	)
	// Downward load at top midspan.
	topMid := m.NodeID(nx/2, ny)
	m.Loads = append(m.Loads, NodalLoad{Node: topMid, FY: -P})
	return m
}
