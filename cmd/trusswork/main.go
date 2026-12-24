package main

import (
	"flag"
	"fmt"
	"math"
	"os"
	"path/filepath"

	"github.com/VideoGameOutlaw/trusswork/internal/continuum"
	"github.com/VideoGameOutlaw/trusswork/internal/frame"
	"github.com/VideoGameOutlaw/trusswork/internal/linalg"
	"github.com/VideoGameOutlaw/trusswork/internal/render"
	"github.com/VideoGameOutlaw/trusswork/internal/topopt"
)

func main() {
	if err := run(os.Args[1:]); err != nil {
		fmt.Fprintf(os.Stderr, "error: %v\n", err)
		os.Exit(1)
	}
}

func run(args []string) error {
	if len(args) == 0 {
		printUsage()
		return nil
	}
	switch args[0] {
	case "solve":
		return runSolve(args[1:])
	case "buckle":
		return runBuckle(args[1:])
	case "continuum":
		return runContinuum(args[1:])
	case "topopt":
		return runTopOpt(args[1:])
	case "demo":
		return runDemo(args[1:])
	case "-h", "--help", "help":
		printUsage()
		return nil
	default:
		printUsage()
		return fmt.Errorf("unknown subcommand %q", args[0])
	}
}

func printUsage() {
	fmt.Print(`trusswork — Structural FEA & SIMP Topology Optimization Engine (Pure Go)

Usage:
  trusswork <command> [flags]

Commands:
  solve       Linear static analysis of 2D/3D trusses and Euler-Bernoulli frames
  buckle      Linear buckling eigenanalysis (K*phi = lambda*(-Kg)*phi via Lanczos)
  continuum   2D Q4 plane-stress / plane-strain elasticity and von Mises recovery
  topopt      SIMP topology optimization with OC bisection & sensitivity filter
  demo        Run full benchmark suite and generate interactive web/index.html (+ optional SVGs)

Run 'trusswork <command> -h' for command-specific flags.
`)
}

func runSolve(args []string) error {
	fs := flag.NewFlagSet("solve", flag.ContinueOnError)
	preset := fs.String("preset", "cantilever", "Model preset: cantilever, simply-supported, fixed-fixed, pratt-truss, portal, space-truss")
	nElem := fs.Int("elements", 8, "Number of beam elements / truss panels")
	svgOut := fs.String("svg", "", "Optional output path for SVG diagram")
	showMoment := fs.Bool("moment", true, "Overlay bending moment diagram on frame SVG")
	showShear := fs.Bool("shear", false, "Overlay shear force diagram on frame SVG")
	if err := fs.Parse(args); err != nil {
		return err
	}

	mat := frame.SteelMaterial()
	sec := frame.Section{A: 0.01, Iz: 8.333e-5, Iy: 4.0e-5, J: 5.0e-5}

	var m *frame.Model
	var analyticalNote string

	switch *preset {
	case "cantilever":
		L, P := 4.0, 12_000.0
		m = frame.CantileverBeam(L, P, mat, sec, *nElem)
		exact := -P * L * L * L / (3.0 * mat.E * sec.Iz)
		analyticalNote = fmt.Sprintf("Analytical tip uy = %.6e m (PL^3/3EI)", exact)
	case "simply-supported":
		L, w := 6.0, 8_000.0
		n := *nElem
		if n%2 != 0 {
			n++
		}
		m = frame.SimplySupportedUDL(L, w, mat, sec, n)
		exact := -5.0 * w * math.Pow(L, 4) / (384.0 * mat.E * sec.Iz)
		analyticalNote = fmt.Sprintf("Analytical midspan uy = %.6e m (5wL^4/384EI)", exact)
	case "fixed-fixed":
		L, w, P := 5.0, 10_000.0, 15_000.0
		m = frame.FixedFixedBeam(L, w, P, mat, sec, *nElem)
		exact := -(w*math.Pow(L, 4)/(384.0*mat.E*sec.Iz) + P*math.Pow(L, 3)/(192.0*mat.E*sec.Iz))
		analyticalNote = fmt.Sprintf("Analytical midspan uy = %.6e m", exact)
	case "pratt-truss":
		m = frame.PrattBridgeTruss(*nElem, 18.0, 3.0, 25_000.0, mat, frame.Section{A: 0.004})
	case "portal":
		m = frame.PortalFrame2D(8.0, 4.5, 35_000.0, 12_000.0, mat,
			frame.Section{A: 0.015, Iz: 2.2e-4}, frame.Section{A: 0.012, Iz: 1.6e-4})
	case "space-truss":
		m = frame.SpaceTruss3D(4.0, 5.0, mat, frame.Section{A: 0.004})
	default:
		return fmt.Errorf("unknown solve preset %q", *preset)
	}

	res, err := frame.SolveStatic(m)
	if err != nil {
		return err
	}

	maxU := 0.0
	for i := range m.Nodes {
		ux, uy, uz, _, _, _ := res.NodeDisp(i)
		d := math.Sqrt(ux*ux + uy*uy + uz*uz)
		if d > maxU {
			maxU = d
		}
	}
	fmt.Printf("Model: %s (%s)\n", m.Name, m.Kind)
	fmt.Printf("  Nodes: %d | Elements: %d | Free DOFs: %d/%d\n", len(m.Nodes), len(m.Elements), res.FreeDOFs, res.TotalDOFs)
	fmt.Printf("  Max displacement |u|: %.6e m\n", maxU)
	fmt.Printf("  Strain energy U:      %.6e J\n", res.StrainEnergy)
	if analyticalNote != "" {
		fmt.Printf("  Reference:            %s\n", analyticalNote)
	}

	if *svgOut != "" {
		svg := render.FrameSVG(res, render.FrameSVGOptions{
			ShowMoment: *showMoment && (m.Kind == frame.Frame2D),
			ShowShear:  *showShear && (m.Kind == frame.Frame2D),
		})
		if err := writeOutputFile(*svgOut, svg); err != nil {
			return err
		}
		fmt.Printf("  Saved SVG:            %s\n", *svgOut)
	}
	return nil
}

func runBuckle(args []string) error {
	fs := flag.NewFlagSet("buckle", flag.ContinueOnError)
	preset := fs.String("preset", "euler-column", "Buckling preset: euler-column, portal")
	nElem := fs.Int("elements", 8, "Number of beam elements")
	modes := fs.Int("modes", 3, "Number of buckling modes to extract")
	svgOut := fs.String("svg", "", "Optional output path for Mode 1 SVG")
	if err := fs.Parse(args); err != nil {
		return err
	}

	mat := frame.SteelMaterial()
	sec := frame.Section{A: 0.01, Iz: 5.0e-5}
	var m *frame.Model
	var exactPcr float64

	switch *preset {
	case "euler-column":
		L := 4.0
		m = frame.EulerColumn(L, 1.0, mat, sec, *nElem)
		exactPcr = math.Pi * math.Pi * mat.E * sec.Iz / (L * L)
	case "portal":
		m = frame.PortalFrame2D(8.0, 4.5, 0, 20_000.0, mat,
			frame.Section{A: 0.014, Iz: 1.8e-4}, frame.Section{A: 0.012, Iz: 1.5e-4})
	default:
		return fmt.Errorf("unknown buckle preset %q", *preset)
	}

	res, err := frame.SolveBuckling(m, *modes)
	if err != nil {
		return err
	}

	fmt.Printf("Buckling Eigenanalysis: %s\n", m.Name)
	for i, mode := range res.Modes {
		fmt.Printf("  Mode %d: lambda_cr = %.6f", i+1, mode.Factor)
		if i == 0 && exactPcr > 0 {
			relErr := math.Abs(mode.Factor-exactPcr) / exactPcr * 100
			fmt.Printf("  (Euler pi^2*EI/L^2 = %.6f, error = %.4f%%)", exactPcr, relErr)
		}
		fmt.Println()
	}

	if *svgOut != "" {
		svg := render.BucklingSVG(res, 0, render.FrameSVGOptions{})
		if err := writeOutputFile(*svgOut, svg); err != nil {
			return err
		}
		fmt.Printf("  Saved SVG: %s\n", *svgOut)
	}
	return nil
}

func runContinuum(args []string) error {
	fs := flag.NewFlagSet("continuum", flag.ContinueOnError)
	preset := fs.String("preset", "cantilever", "Continuum preset: cantilever, deep-beam")
	nx := fs.Int("nx", 24, "Elements in X")
	ny := fs.Int("ny", 8, "Elements in Y")
	formStr := fs.String("form", "plane-stress", "Elasticity formulation: plane-stress, plane-strain")
	solverStr := fs.String("solver", "cholesky", "Linear solver: cholesky, pcg")
	svgOut := fs.String("svg", "", "Optional output path for von Mises SVG")
	if err := fs.Parse(args); err != nil {
		return err
	}

	form := continuum.PlaneStress
	if *formStr == "plane-strain" {
		form = continuum.PlaneStrain
	}
	mat := continuum.Material{E: 200e9, Nu: 0.3, Thickness: 0.1, Formulation: form}

	var m *continuum.Mesh
	switch *preset {
	case "cantilever":
		m = continuum.CantileverMesh(6.0, 1.2, 50_000.0, *nx, *ny, mat)
	case "deep-beam":
		m = continuum.DeepBeamMesh(6.0, 2.0, 120_000.0, *nx, *ny, mat)
	default:
		return fmt.Errorf("unknown continuum preset %q", *preset)
	}

	opts := continuum.SolveOptions{Solver: continuum.SolverCholesky}
	if *solverStr == "pcg" {
		opts.Solver = continuum.SolverPCG
		opts.Precond = linalg.PrecondIC0
		opts.Tol = 1e-10
	}

	res, err := continuum.Solve(m, opts)
	if err != nil {
		return err
	}

	fmt.Printf("2D Q4 Continuum: %s (%s)\n", m.Name, form)
	fmt.Printf("  Mesh: %d quads, %d nodes (%d DOFs)\n", len(m.Quads), len(m.Nodes), 2*len(m.Nodes))
	fmt.Printf("  Max |u|:         %.6e m\n", res.MaxDisp)
	fmt.Printf("  Peak von Mises:  %.6e Pa\n", res.MaxVonMises)
	fmt.Printf("  Compliance:      %.6e J\n", res.Compliance)
	if res.SolverIters > 0 {
		fmt.Printf("  PCG IC(0) iters: %d\n", res.SolverIters)
	}

	if *svgOut != "" {
		svg := render.ContinuumSVG(res, render.ContinuumSVGOptions{ShowMesh: true})
		if err := writeOutputFile(*svgOut, svg); err != nil {
			return err
		}
		fmt.Printf("  Saved SVG:       %s\n", *svgOut)
	}
	return nil
}

func runTopOpt(args []string) error {
	fs := flag.NewFlagSet("topopt", flag.ContinueOnError)
	preset := fs.String("preset", "mbb", "SIMP preset: mbb, cantilever, bridge")
	nx := fs.Int("nx", 48, "Elements in X")
	ny := fs.Int("ny", 16, "Elements in Y")
	volFrac := fs.Float64("volfrac", 0.45, "Target volume fraction in (0, 1)")
	penal := fs.Float64("penal", 3.0, "SIMP penalization exponent p")
	rmin := fs.Float64("rmin", 2.0, "Sensitivity filter radius")
	iters := fs.Int("iters", 45, "Maximum OC iterations")
	svgOut := fs.String("svg", "", "Optional output path for topology SVG")
	if err := fs.Parse(args); err != nil {
		return err
	}

	var cfg topopt.Config
	mirror := false
	switch *preset {
	case "mbb":
		cfg = topopt.MBBBeam(*nx, *ny, *volFrac)
		mirror = true
	case "cantilever":
		cfg = topopt.Cantilever(*nx, *ny, *volFrac)
	case "bridge":
		cfg = topopt.Bridge(*nx, *ny, *volFrac)
	default:
		return fmt.Errorf("unknown topopt preset %q", *preset)
	}
	cfg.Penal = *penal
	cfg.RMin = *rmin
	cfg.MaxIter = *iters

	res, err := topopt.Optimize(cfg)
	if err != nil {
		return err
	}

	first := res.History[0]
	last := res.History[len(res.History)-1]
	fmt.Printf("SIMP Topology Optimization: %s (%dx%d)\n", cfg.Name, cfg.NelX, cfg.NelY)
	fmt.Printf("  Iterations:       %d (converged=%v)\n", len(res.History), res.Converged)
	fmt.Printf("  Compliance:       %.4f -> %.4f (%.1f%% reduction)\n",
		first.Compliance, last.Compliance, (1.0-last.Compliance/first.Compliance)*100.0)
	fmt.Printf("  Volume Fraction:  %.4f (target %.4f)\n", last.VolumeFrac, cfg.VolFrac)

	if *svgOut != "" {
		svg := render.TopOptSVG(res, render.TopOptSVGOptions{MirrorLeft: mirror})
		if err := writeOutputFile(*svgOut, svg); err != nil {
			return err
		}
		fmt.Printf("  Saved SVG:        %s\n", *svgOut)
	}
	return nil
}

func runDemo(args []string) error {
	fs := flag.NewFlagSet("demo", flag.ContinueOnError)
	htmlOut := fs.String("out", "web/index.html", "Output path for self-contained interactive HTML viewer")
	svgDir := fs.String("svg-dir", "", "Optional directory to also export crisp preview SVGs")
	if err := fs.Parse(args); err != nil {
		return err
	}

	mat := frame.SteelMaterial()
	// 1. Frame & Truss static benchmarks
	pratt, err := frame.SolveStatic(frame.PrattBridgeTruss(8, 24.0, 3.5, 30_000.0, mat, frame.Section{A: 0.005}))
	if err != nil {
		return err
	}
	portal, err := frame.SolveStatic(frame.PortalFrame2D(8.0, 4.5, 40_000.0, 14_000.0, mat,
		frame.Section{A: 0.016, Iz: 2.4e-4}, frame.Section{A: 0.012, Iz: 1.6e-4}))
	if err != nil {
		return err
	}
	beamUDL, err := frame.SolveStatic(frame.SimplySupportedUDL(6.0, 12_000.0, mat, frame.Section{A: 0.012, Iz: 1.2e-4}, 10))
	if err != nil {
		return err
	}

	// 2. Buckling benchmarks
	colSec := frame.Section{A: 0.01, Iz: 5.0e-5}
	colL := 4.0
	eulerBuck, err := frame.SolveBuckling(frame.EulerColumn(colL, 1.0, mat, colSec, 12), 3)
	if err != nil {
		return err
	}
	eulerExact := math.Pi * math.Pi * mat.E * colSec.Iz / (colL * colL)

	portalBuck, err := frame.SolveBuckling(frame.PortalFrame2D(8.0, 4.5, 0, 20_000.0, mat,
		frame.Section{A: 0.014, Iz: 1.8e-4}, frame.Section{A: 0.012, Iz: 1.5e-4}), 3)
	if err != nil {
		return err
	}

	// 3. Q4 Continuum benchmarks
	cMat := continuum.Material{E: 200e9, Nu: 0.3, Thickness: 0.1, Formulation: continuum.PlaneStress}
	contCant, err := continuum.Solve(continuum.CantileverMesh(6.0, 1.2, 60_000.0, 30, 8, cMat), continuum.SolveOptions{})
	if err != nil {
		return err
	}
	contDeep, err := continuum.Solve(continuum.DeepBeamMesh(6.0, 2.0, 150_000.0, 30, 10, cMat), continuum.SolveOptions{})
	if err != nil {
		return err
	}

	// 4. SIMP Topology Optimization benchmarks
	mbbCfg := topopt.MBBBeam(48, 16, 0.45)
	mbbCfg.MaxIter = 40
	mbbCfg.SnapshotEvery = 2
	mbbRes, err := topopt.Optimize(mbbCfg)
	if err != nil {
		return err
	}

	cantCfg := topopt.Cantilever(40, 20, 0.40)
	cantCfg.MaxIter = 40
	cantCfg.SnapshotEvery = 2
	cantRes, err := topopt.Optimize(cantCfg)
	if err != nil {
		return err
	}

	bridgeCfg := topopt.Bridge(48, 18, 0.35)
	bridgeCfg.MaxIter = 40
	bridgeCfg.SnapshotEvery = 2
	bridgeRes, err := topopt.Optimize(bridgeCfg)
	if err != nil {
		return err
	}

	data := render.ViewerData{
		Frames: []render.FrameViewDataset{
			render.PackFrameResult("pratt", pratt),
			render.PackFrameResult("portal", portal),
			render.PackFrameResult("udl", beamUDL),
		},
		Buckling: []render.BucklingViewDataset{
			render.PackBucklingResult("euler", eulerBuck, eulerExact),
			render.PackBucklingResult("portal-buck", portalBuck, 0),
		},
		Continuum: []render.ContinuumViewDataset{
			render.PackContinuumResult("cantilever", contCant),
			render.PackContinuumResult("deep-beam", contDeep),
		},
		TopOpt: []render.TopOptViewDataset{
			render.PackTopOptResult("mbb", mbbRes, true),
			render.PackTopOptResult("cantilever", cantRes, false),
			render.PackTopOptResult("bridge", bridgeRes, false),
		},
	}

	html, err := render.GenerateInteractiveHTML(data)
	if err != nil {
		return err
	}
	if err := writeOutputFile(*htmlOut, html); err != nil {
		return err
	}
	fmt.Printf("Generated interactive FEA viewer: %s (%d KB)\n", *htmlOut, len(html)/1024)

	if *svgDir != "" {
		exports := map[string]string{
			"pratt_truss.svg":        render.FrameSVG(pratt, render.FrameSVGOptions{}),
			"portal_bmd.svg":         render.FrameSVG(portal, render.FrameSVGOptions{ShowMoment: true}),
			"euler_buckling.svg":     render.BucklingSVG(eulerBuck, 0, render.FrameSVGOptions{}),
			"continuum_vonmises.svg": render.ContinuumSVG(contCant, render.ContinuumSVGOptions{ShowMesh: true}),
			"topopt_mbb.svg":         render.TopOptSVG(mbbRes, render.TopOptSVGOptions{MirrorLeft: true}),
			"topopt_bridge.svg":      render.TopOptSVG(bridgeRes, render.TopOptSVGOptions{}),
		}
		for name, content := range exports {
			p := filepath.Join(*svgDir, name)
			if err := writeOutputFile(p, content); err != nil {
				return err
			}
			fmt.Printf("Exported SVG: %s\n", p)
		}
	}
	return nil
}

func writeOutputFile(path, content string) error {
	if dir := filepath.Dir(path); dir != "" && dir != "." {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			return err
		}
	}
	return os.WriteFile(path, []byte(content), 0o644)
}
