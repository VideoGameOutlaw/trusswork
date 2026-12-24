package frame

import "fmt"

// ModelKind specifies the kinematic formulation of the structural model.
type ModelKind int

const (
	Truss2D ModelKind = iota // 2 DOFs/node: ux, uy
	Truss3D                  // 3 DOFs/node: ux, uy, uz
	Frame2D                  // 3 DOFs/node: ux, uy, rz
	Frame3D                  // 6 DOFs/node: ux, uy, uz, rx, ry, rz
)

// DOFsPerNode returns the number of degrees of freedom per node for the model kind.
func (k ModelKind) DOFsPerNode() int {
	switch k {
	case Truss2D:
		return 2
	case Truss3D, Frame2D:
		return 3
	case Frame3D:
		return 6
	default:
		return 0
	}
}

func (k ModelKind) String() string {
	switch k {
	case Truss2D:
		return "Truss2D"
	case Truss3D:
		return "Truss3D"
	case Frame2D:
		return "Frame2D"
	case Frame3D:
		return "Frame3D"
	default:
		return fmt.Sprintf("ModelKind(%d)", int(k))
	}
}

// Material defines linear-elastic isotropic material properties.
type Material struct {
	E float64 // Young's modulus
	G float64 // Shear modulus (if 0 in 3D, defaults to E / (2*(1+0.3)))
}

// ShearModulus returns G, falling back to isotropic nu=0.3 when G <= 0.
func (m Material) ShearModulus() float64 {
	if m.G > 0 {
		return m.G
	}
	return m.E / (2.0 * 1.3)
}

// Section defines cross-sectional geometric properties.
type Section struct {
	A  float64 // Cross-sectional area
	Iz float64 // Second moment of area about local z (in-plane xy bending)
	Iy float64 // Second moment of area about local y (out-of-plane xz bending, 3D)
	J  float64 // Torsional constant (3D)
}

// Node represents a structural joint in global Cartesian coordinates.
type Node struct {
	X, Y, Z float64
}

// Element connects node I to node J with material and cross-section properties.
type Element struct {
	I, J int
	Mat  Material
	Sec  Section
	Roll float64 // Roll angle (radians) around local x-axis for 3D frames
}

// Support prescribes kinematic boundary conditions at a node.
type Support struct {
	Node               int
	UX, UY, UZ         bool
	RX, RY, RZ         bool
	DX, DY, DZ         float64 // Prescribed translational displacements
	DRX, DRY, DRZ      float64 // Prescribed rotational displacements
}

// PointLoad applies concentrated forces and moments at a node in global coordinates.
type PointLoad struct {
	Node       int
	FX, FY, FZ float64
	MX, MY, MZ float64
}

// DistributedLoad applies a uniform distributed force per unit length along an element.
// When Global is true, (QX, QY, QZ) are given in global coordinates and projected onto the
// element's local axes; otherwise they are already in the element's local (x, y, z) frame.
type DistributedLoad struct {
	Element    int
	QX, QY, QZ float64
	Global     bool
}

// Model describes a complete 2D/3D truss or frame structural finite element model.
type Model struct {
	Name             string
	Kind             ModelKind
	Nodes            []Node
	Elements         []Element
	Supports         []Support
	PointLoads       []PointLoad
	DistributedLoads []DistributedLoad
}

// NewModel initializes an empty structural model of the given kind.
func NewModel(name string, kind ModelKind) *Model {
	return &Model{
		Name: name,
		Kind: kind,
	}
}

// AddNode appends a node and returns its index.
func (m *Model) AddNode(x, y, z float64) int {
	idx := len(m.Nodes)
	m.Nodes = append(m.Nodes, Node{X: x, Y: y, Z: z})
	return idx
}

// AddElement appends an element connecting nodes i and j and returns its index.
func (m *Model) AddElement(i, j int, mat Material, sec Section) int {
	idx := len(m.Elements)
	m.Elements = append(m.Elements, Element{I: i, J: j, Mat: mat, Sec: sec})
	return idx
}

// AddSupport records a boundary condition at a node.
func (m *Model) AddSupport(s Support) {
	m.Supports = append(m.Supports, s)
}

// AddPointLoad records a global nodal load.
func (m *Model) AddPointLoad(p PointLoad) {
	m.PointLoads = append(m.PointLoads, p)
}

// AddDistributedLoad records a uniform distributed load on an element.
func (m *Model) AddDistributedLoad(d DistributedLoad) {
	m.DistributedLoads = append(m.DistributedLoads, d)
}

// ElementForces stores recovered internal forces at both ends of an element in local coordinates.
// Sign conventions:
//   - Axial N1, N2: positive in tension, negative in compression.
//   - Shear V1, V2 (in local y): V(0) = f_loc[1], V(L) = -f_loc[4].
//   - Moment M1, M2 (about local z): sagging positive (M(0) = -f_loc[2], M(L) = f_loc[5]).
type ElementForces struct {
	Element int
	Length  float64
	N1, N2  float64 // Axial force at node I and node J (+ tension)
	V1, V2  float64 // Shear force in local y at node I and node J
	M1, M2  float64 // Bending moment about local z at node I and node J
	Vz1, Vz2 float64 // Shear force in local z (3D frames)
	My1, My2 float64 // Bending moment about local y (3D frames)
	T1, T2  float64 // Torque about local x (3D frames)
	QX, QY  float64 // Equivalent local uniform loads acting on this element
	AxialStress float64 // Average axial stress N / A
}

// DiagramPoint is a sampled internal force value at local position s in [0, L].
type DiagramPoint struct {
	S float64 // Distance from node I along element
	N float64 // Axial force
	V float64 // Shear force (local y)
	M float64 // Bending moment (local z)
}

// SampleDiagram evaluates exact internal N(s), V(s), M(s) at nSamples >= 2 points along the element.
func (ef ElementForces) SampleDiagram(nSamples int) []DiagramPoint {
	if nSamples < 2 {
		nSamples = 2
	}
	pts := make([]DiagramPoint, nSamples)
	for k := 0; k < nSamples; k++ {
		frac := float64(k) / float64(nSamples-1)
		s := frac * ef.Length
		// Equilibrium of a cut from 0 to s under uniform local loads (QX, QY):
		// N(s) = N1 - QX * s
		// V(s) = V1 + QY * s
		// M(s) = M1 + V1 * s + 0.5 * QY * s^2
		pts[k] = DiagramPoint{
			S: s,
			N: ef.N1 - ef.QX*s,
			V: ef.V1 + ef.QY*s,
			M: ef.M1 + ef.V1*s + 0.5*ef.QY*s*s,
		}
	}
	return pts
}

// StaticResult contains the complete linear static finite element solution.
type StaticResult struct {
	Model         *Model
	Displacements []float64       // Global displacement vector (size NumNodes * DOFsPerNode)
	Reactions     []float64       // Global reaction vector (non-zero at constrained DOFs)
	Forces        []ElementForces // Internal forces per element
	TotalDOFs     int
	FreeDOFs      int
	StrainEnergy  float64 // 0.5 * u^T K u
}

// NodeDisp returns (ux, uy, uz, rx, ry, rz) for node idx (unused DOFs are 0).
func (r *StaticResult) NodeDisp(idx int) (ux, uy, uz, rx, ry, rz float64) {
	dpn := r.Model.Kind.DOFsPerNode()
	base := idx * dpn
	switch r.Model.Kind {
	case Truss2D:
		return r.Displacements[base], r.Displacements[base+1], 0, 0, 0, 0
	case Truss3D:
		return r.Displacements[base], r.Displacements[base+1], r.Displacements[base+2], 0, 0, 0
	case Frame2D:
		return r.Displacements[base], r.Displacements[base+1], 0, 0, 0, r.Displacements[base+2]
	case Frame3D:
		return r.Displacements[base], r.Displacements[base+1], r.Displacements[base+2],
			r.Displacements[base+3], r.Displacements[base+4], r.Displacements[base+5]
	}
	return 0, 0, 0, 0, 0, 0
}

// BucklingMode represents one linear elastic buckling mode.
type BucklingMode struct {
	Factor float64   // Critical load multiplier lambda_cr
	Shape  []float64 // Full global mode shape vector (normalized max |phi| = 1)
}

// BucklingResult holds the static pre-buckling state and computed eigenmodes.
type BucklingResult struct {
	Static *StaticResult
	Modes  []BucklingMode
}
