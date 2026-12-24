package frame

// SteelMaterial returns structural steel properties (SI: N/m^2, E = 210 GPa, G = 80.77 GPa).
func SteelMaterial() Material {
	return Material{E: 210e9, G: 80.77e9}
}

// CantileverBeam creates a horizontal Euler-Bernoulli cantilever beam of length L
// discretized into nElem elements, fixed at x=0 with downward point load P at x=L.
// Analytical tip deflection: delta = P * L^3 / (3 * E * I).
func CantileverBeam(L, P float64, mat Material, sec Section, nElem int) *Model {
	if nElem < 1 {
		nElem = 1
	}
	m := NewModel("Cantilever Beam", Frame2D)
	for i := 0; i <= nElem; i++ {
		x := L * float64(i) / float64(nElem)
		m.AddNode(x, 0, 0)
	}
	for i := 0; i < nElem; i++ {
		m.AddElement(i, i+1, mat, sec)
	}
	m.AddSupport(Support{Node: 0, UX: true, UY: true, RZ: true})
	m.AddPointLoad(PointLoad{Node: nElem, FY: -P})
	return m
}

// SimplySupportedUDL creates a simply supported beam of length L under downward uniform
// distributed load w (N/m), discretized into nElem elements (even nElem gives a midpoint node).
// Analytical midspan deflection: delta = 5 * w * L^4 / (384 * E * I).
func SimplySupportedUDL(L, w float64, mat Material, sec Section, nElem int) *Model {
	if nElem < 2 {
		nElem = 2
	}
	m := NewModel("Simply Supported Beam (UDL)", Frame2D)
	for i := 0; i <= nElem; i++ {
		x := L * float64(i) / float64(nElem)
		m.AddNode(x, 0, 0)
	}
	for i := 0; i < nElem; i++ {
		ei := m.AddElement(i, i+1, mat, sec)
		m.AddDistributedLoad(DistributedLoad{Element: ei, QY: -w, Global: true})
	}
	m.AddSupport(Support{Node: 0, UX: true, UY: true})
	m.AddSupport(Support{Node: nElem, UY: true})
	return m
}

// FixedFixedBeam creates a fixed-fixed beam of length L under either a uniform load w
// and/or a central point load P (requires even nElem).
// Analytical midspan deflection: delta = w*L^4/(384*E*I) + P*L^3/(192*E*I).
func FixedFixedBeam(L, w, P float64, mat Material, sec Section, nElem int) *Model {
	if nElem < 2 {
		nElem = 2
	}
	if nElem%2 != 0 {
		nElem++
	}
	m := NewModel("Fixed-Fixed Beam", Frame2D)
	for i := 0; i <= nElem; i++ {
		x := L * float64(i) / float64(nElem)
		m.AddNode(x, 0, 0)
	}
	for i := 0; i < nElem; i++ {
		ei := m.AddElement(i, i+1, mat, sec)
		if w != 0 {
			m.AddDistributedLoad(DistributedLoad{Element: ei, QY: -w, Global: true})
		}
	}
	m.AddSupport(Support{Node: 0, UX: true, UY: true, RZ: true})
	m.AddSupport(Support{Node: nElem, UX: true, UY: true, RZ: true})
	if P != 0 {
		m.AddPointLoad(PointLoad{Node: nElem / 2, FY: -P})
	}
	return m
}

// EulerColumn creates a pinned-pinned vertical column of height L with unit compressive load P
// at the top (node nElem). Analytical critical buckling load: P_cr = pi^2 * E * I / L^2.
func EulerColumn(L, P float64, mat Material, sec Section, nElem int) *Model {
	if nElem < 4 {
		nElem = 4
	}
	m := NewModel("Euler Pinned-Pinned Column", Frame2D)
	for i := 0; i <= nElem; i++ {
		y := L * float64(i) / float64(nElem)
		m.AddNode(0, y, 0)
	}
	for i := 0; i < nElem; i++ {
		m.AddElement(i, i+1, mat, sec)
	}
	// Bottom pinned (ux=0, uy=0), top roller guiding axial motion (ux=0).
	m.AddSupport(Support{Node: 0, UX: true, UY: true})
	m.AddSupport(Support{Node: nElem, UX: true})
	m.AddPointLoad(PointLoad{Node: nElem, FY: -P})
	return m
}

// PrattBridgeTruss creates a classic 2D Pratt truss bridge with nPanels (even) bays,
// total span L, height H, and downward point loads P at every interior bottom-chord joint.
func PrattBridgeTruss(nPanels int, span, height, loadPerJoint float64, mat Material, sec Section) *Model {
	if nPanels < 4 {
		nPanels = 4
	}
	if nPanels%2 != 0 {
		nPanels++
	}
	m := NewModel("Pratt Bridge Truss", Truss2D)
	dx := span / float64(nPanels)

	// Bottom chord: 0 .. nPanels
	for i := 0; i <= nPanels; i++ {
		m.AddNode(float64(i)*dx, 0, 0)
	}
	// Top chord: (nPanels+1) .. (2*nPanels - 1) corresponding to bottom nodes 1 .. nPanels-1
	topOf := func(i int) int { return (nPanels + 1) + (i - 1) }
	for i := 1; i < nPanels; i++ {
		m.AddNode(float64(i)*dx, height, 0)
	}

	// Bottom chord members
	for i := 0; i < nPanels; i++ {
		m.AddElement(i, i+1, mat, sec)
	}
	// Top chord members
	for i := 1; i < nPanels-1; i++ {
		m.AddElement(topOf(i), topOf(i+1), mat, sec)
	}
	// End inclined posts
	m.AddElement(0, topOf(1), mat, sec)
	m.AddElement(nPanels, topOf(nPanels-1), mat, sec)
	// Verticals
	for i := 1; i < nPanels; i++ {
		m.AddElement(i, topOf(i), mat, sec)
	}
	// Diagonals sloping down toward center (Pratt pattern: diagonals in tension under gravity)
	mid := nPanels / 2
	for i := 1; i < mid; i++ {
		m.AddElement(topOf(i), i+1, mat, sec)
	}
	for i := mid; i < nPanels-1; i++ {
		m.AddElement(i, topOf(i+1), mat, sec)
	}

	m.AddSupport(Support{Node: 0, UX: true, UY: true})
	m.AddSupport(Support{Node: nPanels, UY: true})
	for i := 1; i < nPanels; i++ {
		m.AddPointLoad(PointLoad{Node: i, FY: -loadPerJoint})
	}
	return m
}

// PortalFrame2D creates a 2D two-story or single-bay moment-resisting portal frame
// with vertical gravity load on the girder and lateral wind load at the eave.
func PortalFrame2D(span, height, lateralLoad, udl float64, mat Material, colSec, beamSec Section) *Model {
	m := NewModel("2D Portal Frame", Frame2D)
	// 0: base left, 1: eave left, 2: mid-girder, 3: eave right, 4: base right
	m.AddNode(0, 0, 0)
	m.AddNode(0, height, 0)
	m.AddNode(span/2, height, 0)
	m.AddNode(span, height, 0)
	m.AddNode(span, 0, 0)

	m.AddElement(0, 1, mat, colSec)
	e1 := m.AddElement(1, 2, mat, beamSec)
	e2 := m.AddElement(2, 3, mat, beamSec)
	m.AddElement(3, 4, mat, colSec)

	m.AddSupport(Support{Node: 0, UX: true, UY: true, RZ: true})
	m.AddSupport(Support{Node: 4, UX: true, UY: true, RZ: true})

	if lateralLoad != 0 {
		m.AddPointLoad(PointLoad{Node: 1, FX: lateralLoad})
	}
	if udl != 0 {
		m.AddDistributedLoad(DistributedLoad{Element: e1, QY: -udl, Global: true})
		m.AddDistributedLoad(DistributedLoad{Element: e2, QY: -udl, Global: true})
	}
	return m
}

// SpaceTruss3D creates a 3D tetrahedral space tower (4-node base + apex)
// loaded asymmetrically in 3D space.
func SpaceTruss3D(baseSize, height float64, mat Material, sec Section) *Model {
	m := NewModel("3D Space Truss", Truss3D)
	h := baseSize / 2.0
	// Base square in XY plane at z=0
	m.AddNode(-h, -h, 0) // 0
	m.AddNode(h, -h, 0)  // 1
	m.AddNode(h, h, 0)   // 2
	m.AddNode(-h, h, 0)  // 3
	// Apex at z=height
	m.AddNode(0, 0, height) // 4

	for i := 0; i < 4; i++ {
		m.AddElement(i, 4, mat, sec)
		m.AddSupport(Support{Node: i, UX: true, UY: true, UZ: true})
	}
	m.AddPointLoad(PointLoad{Node: 4, FX: 10e3, FY: 5e3, FZ: -40e3})
	return m
}
