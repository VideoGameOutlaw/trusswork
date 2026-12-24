package render

import (
	"strings"
	"testing"

	"github.com/VideoGameOutlaw/trusswork/internal/continuum"
	"github.com/VideoGameOutlaw/trusswork/internal/frame"
	"github.com/VideoGameOutlaw/trusswork/internal/topopt"
)

func TestSVGAndHTMLExporters(t *testing.T) {
	mat := frame.SteelMaterial()
	sec := frame.Section{A: 0.01, Iz: 1e-4}

	// Frame SVG
	m := frame.SimplySupportedUDL(6.0, 10_000.0, mat, sec, 6)
	fRes, err := frame.SolveStatic(m)
	if err != nil {
		t.Fatalf("frame solve: %v", err)
	}
	fSVG := FrameSVG(fRes, FrameSVGOptions{ShowMoment: true, ShowShear: true})
	if !strings.HasPrefix(fSVG, "<svg ") || !strings.Contains(fSVG, "</svg>") {
		t.Fatalf("invalid FrameSVG output")
	}

	// Buckling SVG
	col := frame.EulerColumn(4.0, 1.0, mat, sec, 6)
	bRes, err := frame.SolveBuckling(col, 2)
	if err != nil {
		t.Fatalf("buckling solve: %v", err)
	}
	bSVG := BucklingSVG(bRes, 0, FrameSVGOptions{})
	if !strings.Contains(bSVG, "Buckling Mode 1") {
		t.Fatalf("invalid BucklingSVG output")
	}

	// Continuum SVG
	cMesh := continuum.CantileverMesh(4.0, 1.0, 10_000.0, 8, 4, continuum.Material{
		E: 200e9, Nu: 0.3, Thickness: 0.1, Formulation: continuum.PlaneStress,
	})
	cRes, err := continuum.Solve(cMesh, continuum.SolveOptions{})
	if err != nil {
		t.Fatalf("continuum solve: %v", err)
	}
	cSVG := ContinuumSVG(cRes, ContinuumSVGOptions{ShowMesh: true})
	if !strings.Contains(cSVG, "von Mises Stress") {
		t.Fatalf("invalid ContinuumSVG output")
	}

	// TopOpt SVG
	cfg := topopt.MBBBeam(16, 6, 0.5)
	cfg.MaxIter = 8
	cfg.SnapshotEvery = 4
	tRes, err := topopt.Optimize(cfg)
	if err != nil {
		t.Fatalf("topopt: %v", err)
	}
	tSVG := TopOptSVG(tRes, TopOptSVGOptions{MirrorLeft: true})
	if !strings.Contains(tSVG, "SIMP Topology Optimization") {
		t.Fatalf("invalid TopOptSVG output")
	}

	// Interactive HTML viewer
	html, err := GenerateInteractiveHTML(ViewerData{
		Frames:    []FrameViewDataset{PackFrameResult("beam", fRes)},
		Buckling:  []BucklingViewDataset{PackBucklingResult("col", bRes, 0)},
		Continuum: []ContinuumViewDataset{PackContinuumResult("cant", cRes)},
		TopOpt:    []TopOptViewDataset{PackTopOptResult("mbb", tRes, true)},
	})
	if err != nil {
		t.Fatalf("GenerateInteractiveHTML: %v", err)
	}
	if !strings.Contains(html, "<!DOCTYPE html>") || strings.Contains(html, "__TRUSSWORK_DATA__") {
		t.Fatalf("interactive HTML generation failed placeholder substitution")
	}
}
