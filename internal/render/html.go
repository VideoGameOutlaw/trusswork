package render

import (
	_ "embed"
	"encoding/json"
	"fmt"
	"math"
	"strings"

	"github.com/VideoGameOutlaw/trusswork/internal/continuum"
	"github.com/VideoGameOutlaw/trusswork/internal/frame"
	"github.com/VideoGameOutlaw/trusswork/internal/topopt"
)

//go:embed viewer.tmpl.html
var interactiveHTMLTemplate string

// ViewerData aggregates pre-solved FEA datasets embedded into the interactive web/index.html viewer.
type ViewerData struct {
	Frames    []FrameViewDataset     `json:"frames"`
	Buckling  []BucklingViewDataset  `json:"buckling"`
	Continuum []ContinuumViewDataset `json:"continuum"`
	TopOpt    []TopOptViewDataset    `json:"topopt"`
}

type FrameViewDataset struct {
	ID           string             `json:"id"`
	Name         string             `json:"name"`
	Kind         string             `json:"kind"`
	Nodes        [][2]float64       `json:"nodes"`
	Disps        [][2]float64       `json:"disps"`
	Supports     []SupportView      `json:"supports"`
	Elements     []FrameElementView `json:"elements"`
	StrainEnergy float64            `json:"strainEnergy"`
	MaxDisp      float64            `json:"maxDisp"`
}

type SupportView struct {
	Node int  `json:"node"`
	UX   bool `json:"ux"`
	UY   bool `json:"uy"`
	RZ   bool `json:"rz"`
}

type FrameElementView struct {
	I           int       `json:"i"`
	J           int       `json:"j"`
	Axial       float64   `json:"axial"`
	AxialStress float64   `json:"axialStress"`
	MomentPts   []float64 `json:"momentPts"`
	ShearPts    []float64 `json:"shearPts"`
}

type BucklingViewDataset struct {
	ID         string             `json:"id"`
	Name       string             `json:"name"`
	Nodes      [][2]float64       `json:"nodes"`
	Elements   [][2]int           `json:"elements"`
	ExactFirst float64            `json:"exactFirst"`
	Modes      []BucklingModeView `json:"modes"`
}

type BucklingModeView struct {
	Factor float64      `json:"factor"`
	Disps  [][2]float64 `json:"disps"`
}

type ContinuumViewDataset struct {
	ID          string       `json:"id"`
	Name        string       `json:"name"`
	Formulation string       `json:"formulation"`
	Nodes       [][2]float64 `json:"nodes"`
	Disps       [][2]float64 `json:"disps"`
	Quads       [][4]int     `json:"quads"`
	ElemVM      []float64    `json:"elemVM"`
	ElemSxx     []float64    `json:"elemSxx"`
	ElemSyy     []float64    `json:"elemSyy"`
	ElemTxy     []float64    `json:"elemTxy"`
	MaxVM       float64      `json:"maxVM"`
	MaxDisp     float64      `json:"maxDisp"`
	Compliance  float64      `json:"compliance"`
}

type TopOptViewDataset struct {
	ID         string              `json:"id"`
	Name       string              `json:"name"`
	NelX       int                 `json:"nelx"`
	NelY       int                 `json:"nely"`
	VolFrac    float64             `json:"volFrac"`
	MirrorLeft bool                `json:"mirrorLeft"`
	History    []topopt.IterRecord `json:"history"`
	Snapshots  []TopOptSnapCompact `json:"snapshots"`
}

type TopOptSnapCompact struct {
	Iter       int     `json:"iter"`
	Compliance float64 `json:"compliance"`
	Densities  []int   `json:"densities"` // Quantized [0..255]
}

// PackFrameResult converts a frame StaticResult into a JSON-ready viewer dataset.
func PackFrameResult(id string, res *frame.StaticResult) FrameViewDataset {
	m := res.Model
	nodes := make([][2]float64, len(m.Nodes))
	disps := make([][2]float64, len(m.Nodes))
	maxDisp := 0.0
	for i, nd := range m.Nodes {
		nodes[i] = [2]float64{round6(nd.X), round6(nd.Y)}
		ux, uy, _, _, _, _ := res.NodeDisp(i)
		disps[i] = [2]float64{ux, uy}
		if d := math.Hypot(ux, uy); d > maxDisp {
			maxDisp = d
		}
	}
	supports := make([]SupportView, len(m.Supports))
	for i, s := range m.Supports {
		supports[i] = SupportView{Node: s.Node, UX: s.UX, UY: s.UY, RZ: s.RZ}
	}
	elems := make([]FrameElementView, len(m.Elements))
	for ei, e := range m.Elements {
		ef := res.Forces[ei]
		samples := ef.SampleDiagram(9)
		mPts := make([]float64, len(samples))
		sPts := make([]float64, len(samples))
		for k, pt := range samples {
			mPts[k] = round4(pt.M)
			sPts[k] = round4(pt.V)
		}
		elems[ei] = FrameElementView{
			I:           e.I,
			J:           e.J,
			Axial:       round4(0.5 * (ef.N1 + ef.N2)),
			AxialStress: round4(ef.AxialStress),
			MomentPts:   mPts,
			ShearPts:    sPts,
		}
	}
	return FrameViewDataset{
		ID:           id,
		Name:         m.Name,
		Kind:         m.Kind.String(),
		Nodes:        nodes,
		Disps:        disps,
		Supports:     supports,
		Elements:     elems,
		StrainEnergy: res.StrainEnergy,
		MaxDisp:      maxDisp,
	}
}

// PackBucklingResult converts a BucklingResult into a viewer dataset.
func PackBucklingResult(id string, res *frame.BucklingResult, exactFirst float64) BucklingViewDataset {
	m := res.Static.Model
	nodes := make([][2]float64, len(m.Nodes))
	for i, nd := range m.Nodes {
		nodes[i] = [2]float64{round6(nd.X), round6(nd.Y)}
	}
	elems := make([][2]int, len(m.Elements))
	for i, e := range m.Elements {
		elems[i] = [2]int{e.I, e.J}
	}
	dpn := m.Kind.DOFsPerNode()
	modes := make([]BucklingModeView, len(res.Modes))
	for mi, mode := range res.Modes {
		d := make([][2]float64, len(m.Nodes))
		for ni := range m.Nodes {
			d[ni] = [2]float64{round6(mode.Shape[ni*dpn]), round6(mode.Shape[ni*dpn+1])}
		}
		modes[mi] = BucklingModeView{Factor: mode.Factor, Disps: d}
	}
	return BucklingViewDataset{
		ID:         id,
		Name:       m.Name,
		Nodes:      nodes,
		Elements:   elems,
		ExactFirst: exactFirst,
		Modes:      modes,
	}
}

// PackContinuumResult converts a Q4 continuum Result into a viewer dataset.
func PackContinuumResult(id string, res *continuum.Result) ContinuumViewDataset {
	m := res.Mesh
	nodes := make([][2]float64, len(m.Nodes))
	disps := make([][2]float64, len(m.Nodes))
	for i, nd := range m.Nodes {
		nodes[i] = [2]float64{round6(nd.X), round6(nd.Y)}
		disps[i] = [2]float64{res.Displacements[2*i], res.Displacements[2*i+1]}
	}
	quads := make([][4]int, len(m.Quads))
	vm := make([]float64, len(m.Quads))
	sxx := make([]float64, len(m.Quads))
	syy := make([]float64, len(m.Quads))
	txy := make([]float64, len(m.Quads))
	for i, q := range m.Quads {
		quads[i] = q.Nodes
		vm[i] = round4(res.ElemStress[i].VonMises)
		sxx[i] = round4(res.ElemStress[i].Sxx)
		syy[i] = round4(res.ElemStress[i].Syy)
		txy[i] = round4(res.ElemStress[i].Txy)
	}
	return ContinuumViewDataset{
		ID:          id,
		Name:        m.Name,
		Formulation: m.Mat.Formulation.String(),
		Nodes:       nodes,
		Disps:       disps,
		Quads:       quads,
		ElemVM:      vm,
		ElemSxx:     sxx,
		ElemSyy:     syy,
		ElemTxy:     txy,
		MaxVM:       res.MaxVonMises,
		MaxDisp:     res.MaxDisp,
		Compliance:  res.Compliance,
	}
}

// PackTopOptResult converts a SIMP Result into a compact viewer dataset.
func PackTopOptResult(id string, res *topopt.Result, mirrorLeft bool) TopOptViewDataset {
	snaps := make([]TopOptSnapCompact, 0, len(res.Snapshots)+1)
	encode := func(dens []float64) []int {
		out := make([]int, len(dens))
		for i, v := range dens {
			q := int(math.Round(v * 255.0))
			if q < 0 {
				q = 0
			}
			if q > 255 {
				q = 255
			}
			out[i] = q
		}
		return out
	}
	for _, sp := range res.Snapshots {
		snaps = append(snaps, TopOptSnapCompact{
			Iter:       sp.Iteration,
			Compliance: round4(sp.Compliance),
			Densities:  encode(sp.Densities),
		})
	}
	if len(snaps) == 0 && len(res.History) > 0 {
		last := res.History[len(res.History)-1]
		snaps = append(snaps, TopOptSnapCompact{
			Iter:       last.Iteration,
			Compliance: round4(last.Compliance),
			Densities:  encode(res.Densities),
		})
	}
	return TopOptViewDataset{
		ID:         id,
		Name:       res.Config.Name,
		NelX:       res.Config.NelX,
		NelY:       res.Config.NelY,
		VolFrac:    res.Config.VolFrac,
		MirrorLeft: mirrorLeft,
		History:    res.History,
		Snapshots:  snaps,
	}
}

func round4(v float64) float64 {
	return math.Round(v*1e4) / 1e4
}

func round6(v float64) float64 {
	return math.Round(v*1e6) / 1e6
}

// GenerateInteractiveHTML builds a self-contained single-file interactive HTML5/SVG FEA viewer
// with zero external CDN dependencies and real embedded solver data.
func GenerateInteractiveHTML(data ViewerData) (string, error) {
	rawJSON, err := json.Marshal(data)
	if err != nil {
		return "", fmt.Errorf("render html: marshal data: %w", err)
	}
	safeJSON := strings.ReplaceAll(string(rawJSON), "</", `<\/`)
	return strings.Replace(interactiveHTMLTemplate, "__TRUSSWORK_DATA__", safeJSON, 1), nil
}
