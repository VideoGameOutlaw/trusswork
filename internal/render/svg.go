package render

import (
	"fmt"
	"math"
	"strings"

	"github.com/VideoGameOutlaw/trusswork/internal/continuum"
	"github.com/VideoGameOutlaw/trusswork/internal/frame"
	"github.com/VideoGameOutlaw/trusswork/internal/topopt"
)

// FrameSVGOptions configures SVG rendering for 2D truss and frame solutions.
type FrameSVGOptions struct {
	Width       float64 // SVG canvas width in px (default 900)
	Height      float64 // SVG canvas height in px (default 520)
	DeformScale float64 // Displacement multiplier (0 = auto-scale to ~10% of model span)
	ShowMoment  bool    // Overlay shaded bending moment diagram
	ShowShear   bool    // Overlay shaded shear force diagram
	Title       string
}

// ContinuumSVGOptions configures SVG rendering for 2D Q4 von Mises stress heatmaps.
type ContinuumSVGOptions struct {
	Width       float64 // Default 900
	Height      float64 // Default 460
	DeformScale float64 // 0 = auto-scale
	ShowMesh    bool
	Title       string
}

// TopOptSVGOptions configures SVG rendering for SIMP topology optimization results.
type TopOptSVGOptions struct {
	Width      float64 // Default 900
	Height     float64 // Default 420
	MirrorLeft bool    // Mirror across x=0 (useful for half-symmetry MBB beam)
	Title      string
}

// FrameSVG exports a crisp engineering SVG showing undeformed ghost geometry,
// deformed shape colored by axial tension/compression, support glyphs, and optional BMD/SFD.
func FrameSVG(res *frame.StaticResult, opts FrameSVGOptions) string {
	w, h := opts.Width, opts.Height
	if w <= 0 {
		w = 900
	}
	if h <= 0 {
		h = 520
	}
	m := res.Model
	title := opts.Title
	if title == "" {
		title = fmt.Sprintf("%s — Static Analysis (%s)", m.Name, m.Kind)
	}

	// Compute bounding box (projecting 3D to XY if needed).
	minX, maxX, minY, maxY := frameBounds(m)
	spanX := math.Max(maxX-minX, 1e-6)
	spanY := math.Max(maxY-minY, 1e-6)
	span := math.Max(spanX, spanY)

	maxDisp := 0.0
	for i := range m.Nodes {
		ux, uy, _, _, _, _ := res.NodeDisp(i)
		if d := math.Hypot(ux, uy); d > maxDisp {
			maxDisp = d
		}
	}
	scaleDisp := opts.DeformScale
	if scaleDisp <= 0 {
		if maxDisp > 1e-15 {
			scaleDisp = 0.08 * span / maxDisp
		} else {
			scaleDisp = 1.0
		}
	}

	// Expand bounds slightly for deformed shape and padding.
	padX, padY := 85.0, 95.0
	plotW := w - 2*padX
	plotH := h - padY - 75.0
	dataW := math.Max(maxX-minX, span*0.25)
	dataH := math.Max(maxY-minY, span*0.25)
	scale := math.Min(plotW/dataW, plotH/dataH)

	cxData := 0.5 * (minX + maxX)
	cyData := 0.5 * (minY + maxY)
	cxSvg := 0.5 * w
	cySvg := 65.0 + 0.5*plotH

	toSVG := func(x, y float64) (float64, float64) {
		return cxSvg + (x-cxData)*scale, cySvg - (y-cyData)*scale
	}

	// Find peak axial force and peak moment/shear for normalization.
	maxAxial, maxMoment, maxShear := 0.0, 0.0, 0.0
	for _, ef := range res.Forces {
		a := math.Max(math.Abs(ef.N1), math.Abs(ef.N2))
		if a > maxAxial {
			maxAxial = a
		}
		for _, pt := range ef.SampleDiagram(9) {
			if math.Abs(pt.M) > maxMoment {
				maxMoment = math.Abs(pt.M)
			}
			if math.Abs(pt.V) > maxShear {
				maxShear = math.Abs(pt.V)
			}
		}
	}

	var sb strings.Builder
	writeSVGHeader(&sb, w, h, title)

	// Subtle grid background.
	sb.WriteString(`<g stroke="#1e293b" stroke-width="1" opacity="0.6">`)
	for gx := 60.0; gx < w-40; gx += 40 {
		fmt.Fprintf(&sb, `<line x1="%.1f" y1="54" x2="%.1f" y2="%.1f"/>`, gx, gx, h-48)
	}
	for gy := 60.0; gy < h-48; gy += 40 {
		fmt.Fprintf(&sb, `<line x1="40" y1="%.1f" x2="%.1f" y2="%.1f"/>`, gy, w-40, gy)
	}
	sb.WriteString("</g>\n")

	// Undeformed ghost structure.
	sb.WriteString(`<g stroke="#475569" stroke-width="1.5" stroke-dasharray="5,4" fill="none">`)
	for _, e := range m.Elements {
		ni, nj := m.Nodes[e.I], m.Nodes[e.J]
		x1, y1 := toSVG(ni.X, ni.Y)
		x2, y2 := toSVG(nj.X, nj.Y)
		fmt.Fprintf(&sb, `<line x1="%.2f" y1="%.2f" x2="%.2f" y2="%.2f"/>`, x1, y1, x2, y2)
	}
	sb.WriteString("</g>\n")

	// Optional Bending Moment Diagram (BMD) or Shear Force Diagram (SFD).
	if (opts.ShowMoment && maxMoment > 1e-12) || (opts.ShowShear && maxShear > 1e-12) {
		diagAmp := 0.14 * math.Min(plotW, plotH)
		for ei, e := range m.Elements {
			ef := res.Forces[ei]
			ni, nj := m.Nodes[e.I], m.Nodes[e.J]
			dx, dy := nj.X-ni.X, nj.Y-ni.Y
			L := math.Hypot(dx, dy)
			if L < 1e-12 {
				continue
			}
			// Local +y normal in data space: (-dy/L, dx/L); in SVG space y is flipped.
			nx, ny := -dy/L, dx/L
			pts := ef.SampleDiagram(17)

			drawDiag := func(isMoment bool, maxVal float64, fill, stroke string) {
				var poly strings.Builder
				x0, y0 := toSVG(ni.X, ni.Y)
				fmt.Fprintf(&poly, "%.2f,%.2f ", x0, y0)
				for _, pt := range pts {
					frac := pt.S / L
					bx := ni.X + frac*dx
					by := ni.Y + frac*dy
					val := pt.V
					if isMoment {
						val = pt.M
					}
					offPx := (val / maxVal) * diagAmp
					sx, sy := toSVG(bx, by)
					// Offset along SVG normal corresponding to local +y: (nx, -ny)
					fmt.Fprintf(&poly, "%.2f,%.2f ", sx+nx*offPx, sy-ny*offPx)
				}
				xe, ye := toSVG(nj.X, nj.Y)
				fmt.Fprintf(&poly, "%.2f,%.2f", xe, ye)
				fmt.Fprintf(&sb, `<polygon points="%s" fill="%s" fill-opacity="0.25" stroke="%s" stroke-width="1.5"/>`+"\n",
					poly.String(), fill, stroke)
			}

			if opts.ShowMoment && maxMoment > 1e-12 {
				drawDiag(true, maxMoment, "#f59e0b", "#fbbf24")
			}
			if opts.ShowShear && maxShear > 1e-12 {
				drawDiag(false, maxShear, "#a855f7", "#c084fc")
			}
		}
	}

	// Deformed elements colored by axial force (cyan = tension, crimson = compression).
	sb.WriteString(`<g stroke-linecap="round">`)
	for ei, e := range m.Elements {
		ni, nj := m.Nodes[e.I], m.Nodes[e.J]
		uxi, uyi, _, _, _, _ := res.NodeDisp(e.I)
		uxj, uyj, _, _, _, _ := res.NodeDisp(e.J)
		x1, y1 := toSVG(ni.X+scaleDisp*uxi, ni.Y+scaleDisp*uyi)
		x2, y2 := toSVG(nj.X+scaleDisp*uxj, nj.Y+scaleDisp*uyj)

		ef := res.Forces[ei]
		nAvg := 0.5 * (ef.N1 + ef.N2)
		col := "#38bdf8"
		if maxAxial > 1e-9 {
			col = axialColor(nAvg / maxAxial)
		}
		fmt.Fprintf(&sb, `<line x1="%.2f" y1="%.2f" x2="%.2f" y2="%.2f" stroke="%s" stroke-width="3.2"/>`,
			x1, y1, x2, y2, col)
	}
	sb.WriteString("</g>\n")

	// Support symbols.
	for _, s := range m.Supports {
		nd := m.Nodes[s.Node]
		sx, sy := toSVG(nd.X, nd.Y)
		if s.UX && s.UY && s.RZ {
			fmt.Fprintf(&sb, `<rect x="%.1f" y="%.1f" width="12" height="22" fill="#334155" stroke="#94a3b8" stroke-width="1.5"/>`,
				sx-12, sy-11)
		} else if s.UX && s.UY {
			fmt.Fprintf(&sb, `<polygon points="%.1f,%.1f %.1f,%.1f %.1f,%.1f" fill="none" stroke="#94a3b8" stroke-width="1.8"/>`,
				sx, sy, sx-9, sy+15, sx+9, sy+15)
		} else if s.UY || s.UX {
			fmt.Fprintf(&sb, `<circle cx="%.1f" cy="%.1f" r="6" fill="none" stroke="#94a3b8" stroke-width="1.8"/>`,
				sx, sy+8)
		}
	}

	// Nodes.
	sb.WriteString(`<g fill="#0f172a" stroke="#e2e8f0" stroke-width="1.6">`)
	for i, nd := range m.Nodes {
		ux, uy, _, _, _, _ := res.NodeDisp(i)
		sx, sy := toSVG(nd.X+scaleDisp*ux, nd.Y+scaleDisp*uy)
		fmt.Fprintf(&sb, `<circle cx="%.2f" cy="%.2f" r="3.6"/>`, sx, sy)
	}
	sb.WriteString("</g>\n")

	// Footer telemetry bar.
	footer := fmt.Sprintf("Max |u| = %.4g m  |  Strain Energy = %.4g J  |  Deform x%.2g  |  Peak |N| = %.4g N  |  Peak |M| = %.4g N·m",
		maxDisp, res.StrainEnergy, scaleDisp, maxAxial, maxMoment)
	writeSVGFooter(&sb, w, h, footer)
	sb.WriteString("</svg>\n")
	return sb.String()
}

// BucklingSVG exports an SVG visualizing the requested linear buckling eigenmode.
func BucklingSVG(res *frame.BucklingResult, modeIdx int, opts FrameSVGOptions) string {
	w, h := opts.Width, opts.Height
	if w <= 0 {
		w = 900
	}
	if h <= 0 {
		h = 520
	}
	if modeIdx < 0 || modeIdx >= len(res.Modes) {
		modeIdx = 0
	}
	mode := res.Modes[modeIdx]
	m := res.Static.Model
	title := opts.Title
	if title == "" {
		title = fmt.Sprintf("%s — Buckling Mode %d (λ = %.4g)", m.Name, modeIdx+1, mode.Factor)
	}

	minX, maxX, minY, maxY := frameBounds(m)
	span := math.Max(math.Max(maxX-minX, maxY-minY), 1e-6)
	amp := 0.14 * span
	if opts.DeformScale > 0 {
		amp = opts.DeformScale
	}

	padX, padY := 85.0, 95.0
	plotW := w - 2*padX
	plotH := h - padY - 75.0
	dataW := math.Max(maxX-minX+2*amp, span*0.4)
	dataH := math.Max(maxY-minY+2*amp, span*0.4)
	scale := math.Min(plotW/dataW, plotH/dataH)
	cxData, cyData := 0.5*(minX+maxX), 0.5*(minY+maxY)
	cxSvg, cySvg := 0.5*w, 65.0+0.5*plotH
	toSVG := func(x, y float64) (float64, float64) {
		return cxSvg + (x-cxData)*scale, cySvg - (y-cyData)*scale
	}

	dpn := m.Kind.DOFsPerNode()
	var sb strings.Builder
	writeSVGHeader(&sb, w, h, title)

	// Undeformed reference.
	sb.WriteString(`<g stroke="#475569" stroke-width="1.8" stroke-dasharray="6,4">`)
	for _, e := range m.Elements {
		x1, y1 := toSVG(m.Nodes[e.I].X, m.Nodes[e.I].Y)
		x2, y2 := toSVG(m.Nodes[e.J].X, m.Nodes[e.J].Y)
		fmt.Fprintf(&sb, `<line x1="%.2f" y1="%.2f" x2="%.2f" y2="%.2f"/>`, x1, y1, x2, y2)
	}
	sb.WriteString("</g>\n")

	// Buckled mode shape.
	sb.WriteString(`<g stroke="#f43f5e" stroke-width="3.5" stroke-linecap="round">`)
	for _, e := range m.Elements {
		ni, nj := m.Nodes[e.I], m.Nodes[e.J]
		uxi, uyi := mode.Shape[e.I*dpn], mode.Shape[e.I*dpn+1]
		uxj, uyj := mode.Shape[e.J*dpn], mode.Shape[e.J*dpn+1]
		x1, y1 := toSVG(ni.X+amp*uxi, ni.Y+amp*uyi)
		x2, y2 := toSVG(nj.X+amp*uxj, nj.Y+amp*uyj)
		fmt.Fprintf(&sb, `<line x1="%.2f" y1="%.2f" x2="%.2f" y2="%.2f"/>`, x1, y1, x2, y2)
	}
	sb.WriteString("</g>\n")

	footer := fmt.Sprintf("Critical Load Factor λ_%d = %.6g  |  Elements = %d  |  DOFs = %d",
		modeIdx+1, mode.Factor, len(m.Elements), res.Static.TotalDOFs)
	writeSVGFooter(&sb, w, h, footer)
	sb.WriteString("</svg>\n")
	return sb.String()
}

// ContinuumSVG exports a 2D Q4 deformed mesh colored by element von Mises stress.
func ContinuumSVG(res *continuum.Result, opts ContinuumSVGOptions) string {
	w, h := opts.Width, opts.Height
	if w <= 0 {
		w = 900
	}
	if h <= 0 {
		h = 460
	}
	m := res.Mesh
	title := opts.Title
	if title == "" {
		title = fmt.Sprintf("%s — von Mises Stress (%s)", m.Name, m.Mat.Formulation)
	}

	minX, maxX := math.Inf(1), math.Inf(-1)
	minY, maxY := math.Inf(1), math.Inf(-1)
	for _, nd := range m.Nodes {
		if nd.X < minX {
			minX = nd.X
		}
		if nd.X > maxX {
			maxX = nd.X
		}
		if nd.Y < minY {
			minY = nd.Y
		}
		if nd.Y > maxY {
			maxY = nd.Y
		}
	}
	span := math.Max(maxX-minX, maxY-minY)
	scaleDisp := opts.DeformScale
	if scaleDisp <= 0 {
		if res.MaxDisp > 1e-15 {
			scaleDisp = 0.06 * span / res.MaxDisp
		} else {
			scaleDisp = 1.0
		}
	}

	padL, padR, padT, padB := 60.0, 125.0, 65.0, 65.0
	plotW := w - padL - padR
	plotH := h - padT - padB
	scale := math.Min(plotW/math.Max(maxX-minX, 1e-6), plotH/math.Max(maxY-minY, 1e-6))
	cxData, cyData := 0.5*(minX+maxX), 0.5*(minY+maxY)
	cxSvg, cySvg := padL+0.5*plotW, padT+0.5*plotH

	toSVG := func(x, y float64) (float64, float64) {
		return cxSvg + (x-cxData)*scale, cySvg - (y-cyData)*scale
	}

	maxVM := res.MaxVonMises
	if maxVM <= 0 {
		maxVM = 1.0
	}

	var sb strings.Builder
	writeSVGHeader(&sb, w, h, title)

	strokeAttr := `stroke="none"`
	if opts.ShowMesh {
		strokeAttr = `stroke="#0f172a" stroke-width="0.6" stroke-opacity="0.55"`
	}
	fmt.Fprintf(&sb, "<g %s>\n", strokeAttr)
	for qi, q := range m.Quads {
		t := res.ElemStress[qi].VonMises / maxVM
		col := viridisColor(t)
		var pts strings.Builder
		for a := 0; a < 4; a++ {
			nid := q.Nodes[a]
			x := m.Nodes[nid].X + scaleDisp*res.Displacements[2*nid]
			y := m.Nodes[nid].Y + scaleDisp*res.Displacements[2*nid+1]
			sx, sy := toSVG(x, y)
			fmt.Fprintf(&pts, "%.2f,%.2f ", sx, sy)
		}
		fmt.Fprintf(&sb, `<polygon points="%s" fill="%s"/>`+"\n", strings.TrimSpace(pts.String()), col)
	}
	sb.WriteString("</g>\n")

	// Vertical Viridis colorbar on right side.
	cbX, cbY, cbW, cbH := w-95.0, padT+10.0, 18.0, plotH-20.0
	steps := 24
	for i := 0; i < steps; i++ {
		t := 1.0 - float64(i)/float64(steps-1)
		y0 := cbY + float64(i)*cbH/float64(steps)
		fmt.Fprintf(&sb, `<rect x="%.1f" y="%.2f" width="%.1f" height="%.2f" fill="%s"/>`,
			cbX, y0, cbW, cbH/float64(steps)+0.6, viridisColor(t))
	}
	fmt.Fprintf(&sb, `<rect x="%.1f" y="%.1f" width="%.1f" height="%.1f" fill="none" stroke="#64748b" stroke-width="1"/>`, cbX, cbY, cbW, cbH)
	fmt.Fprintf(&sb, `<text x="%.1f" y="%.1f" fill="#cbd5e1" font-size="11" font-family="monospace">%.3g</text>`, cbX+cbW+6, cbY+10, maxVM)
	fmt.Fprintf(&sb, `<text x="%.1f" y="%.1f" fill="#cbd5e1" font-size="11" font-family="monospace">%.3g</text>`, cbX+cbW+6, cbY+cbH/2+4, 0.5*maxVM)
	fmt.Fprintf(&sb, `<text x="%.1f" y="%.1f" fill="#cbd5e1" font-size="11" font-family="monospace">0</text>`, cbX+cbW+6, cbY+cbH)
	fmt.Fprintf(&sb, `<text x="%.1f" y="%.1f" fill="#94a3b8" font-size="10" font-family="sans-serif">σ_vM (Pa)</text>`, cbX-4, cbY-8)

	footer := fmt.Sprintf("Peak σ_vM = %.4g Pa  |  Max |u| = %.4g m  |  Quads = %d  |  Compliance = %.4g J",
		res.MaxVonMises, res.MaxDisp, len(m.Quads), res.Compliance)
	writeSVGFooter(&sb, w, h, footer)
	sb.WriteString("</svg>\n")
	return sb.String()
}

// TopOptSVG exports a crisp SIMP topology optimization density field as SVG.
func TopOptSVG(res *topopt.Result, opts TopOptSVGOptions) string {
	w, h := opts.Width, opts.Height
	if w <= 0 {
		w = 900
	}
	if h <= 0 {
		h = 420
	}
	cfg := res.Config
	title := opts.Title
	if title == "" {
		title = fmt.Sprintf("SIMP Topology Optimization — %s (%dx%d, V=%.0f%%)", cfg.Name, cfg.NelX, cfg.NelY, cfg.VolFrac*100)
	}

	cols := cfg.NelX
	if opts.MirrorLeft {
		cols = 2 * cfg.NelX
	}
	rows := cfg.NelY

	padX, padT, padB := 55.0, 62.0, 60.0
	cell := math.Min((w-2*padX)/float64(cols), (h-padT-padB)/float64(rows))
	gridW := cell * float64(cols)
	gridH := cell * float64(rows)
	ox := 0.5 * (w - gridW)
	oy := padT + 0.5*((h-padT-padB)-gridH)

	var sb strings.Builder
	writeSVGHeader(&sb, w, h, title)

	// Domain backing rectangle.
	fmt.Fprintf(&sb, `<rect x="%.2f" y="%.2f" width="%.2f" height="%.2f" fill="#111827" stroke="#334155" stroke-width="1.5"/>`+"\n",
		ox, oy, gridW, gridH)

	drawCell := func(gx, gy int, rho float64) {
		if rho < 0.04 {
			return
		}
		x := ox + float64(gx)*cell
		// ey = 0 is bottom in FEA, so flip Y for SVG top-down coordinates.
		y := oy + float64(rows-1-gy)*cell
		col := topOptColor(rho)
		fmt.Fprintf(&sb, `<rect x="%.2f" y="%.2f" width="%.2f" height="%.2f" fill="%s"/>`,
			x, y, cell+0.25, cell+0.25, col)
	}

	sb.WriteString("<g>\n")
	for ex := 0; ex < cfg.NelX; ex++ {
		for ey := 0; ey < cfg.NelY; ey++ {
			rho := res.DensityAt(ex, ey)
			if opts.MirrorLeft {
				drawCell(cfg.NelX+ex, ey, rho)
				drawCell(cfg.NelX-1-ex, ey, rho)
			} else {
				drawCell(ex, ey, rho)
			}
		}
	}
	sb.WriteString("\n</g>\n")

	var lastComp, lastVol float64
	iters := len(res.History)
	if iters > 0 {
		lastComp = res.History[iters-1].Compliance
		lastVol = res.History[iters-1].VolumeFrac
	}
	footer := fmt.Sprintf("Iterations = %d  |  Final Compliance = %.4f  |  Volume Fraction = %.3f  |  Penal p = %.1f, r_min = %.1f",
		iters, lastComp, lastVol, cfg.Penal, cfg.RMin)
	writeSVGFooter(&sb, w, h, footer)
	sb.WriteString("</svg>\n")
	return sb.String()
}

func frameBounds(m *frame.Model) (minX, maxX, minY, maxY float64) {
	minX, maxX = math.Inf(1), math.Inf(-1)
	minY, maxY = math.Inf(1), math.Inf(-1)
	for _, nd := range m.Nodes {
		if nd.X < minX {
			minX = nd.X
		}
		if nd.X > maxX {
			maxX = nd.X
		}
		if nd.Y < minY {
			minY = nd.Y
		}
		if nd.Y > maxY {
			maxY = nd.Y
		}
	}
	return minX, maxX, minY, maxY
}

func writeSVGHeader(sb *strings.Builder, w, h float64, title string) {
	fmt.Fprintf(sb, `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 %.0f %.0f" width="%.0f" height="%.0f">`+"\n", w, h, w, h)
	fmt.Fprintf(sb, `<rect width="100%%" height="100%%" fill="#0b1120"/>`+"\n")
	fmt.Fprintf(sb, `<rect x="0" y="0" width="%.0f" height="44" fill="#0f172a"/>`+"\n", w)
	fmt.Fprintf(sb, `<line x1="0" y1="44" x2="%.0f" y2="44" stroke="#1e293b" stroke-width="1"/>`+"\n", w)
	fmt.Fprintf(sb, `<text x="20" y="28" fill="#f8fafc" font-size="15" font-weight="600" font-family="ui-sans-serif, system-ui, sans-serif">%s</text>`+"\n", escapeXML(title))
	fmt.Fprintf(sb, `<text x="%.0f" y="27" text-anchor="end" fill="#38bdf8" font-size="11" font-family="ui-monospace, monospace">trusswork FEA</text>`+"\n", w-20)
}

func writeSVGFooter(sb *strings.Builder, w, h float64, text string) {
	fmt.Fprintf(sb, `<rect x="0" y="%.0f" width="%.0f" height="36" fill="#0f172a"/>`+"\n", h-36, w)
	fmt.Fprintf(sb, `<line x1="0" y1="%.0f" x2="%.0f" y2="%.0f" stroke="#1e293b" stroke-width="1"/>`+"\n", h-36, w, h-36)
	fmt.Fprintf(sb, `<text x="20" y="%.0f" fill="#94a3b8" font-size="11.5" font-family="ui-monospace, monospace">%s</text>`+"\n", h-14, escapeXML(text))
}

func escapeXML(s string) string {
	r := strings.NewReplacer("&", "&amp;", "<", "&lt;", ">", "&gt;", `"`, "&quot;")
	return r.Replace(s)
}

// axialColor maps normalized axial force in [-1, 1] from crimson (compression) through slate to cyan (tension).
func axialColor(t float64) string {
	if t < -1 {
		t = -1
	}
	if t > 1 {
		t = 1
	}
	if t >= 0 {
		// Neutral slate #94a3b8 -> bright cyan #22d3ee
		r := int(148 + t*(34-148))
		g := int(163 + t*(211-163))
		b := int(184 + t*(238-184))
		return fmt.Sprintf("#%02x%02x%02x", r, g, b)
	}
	u := -t
	// Neutral slate #94a3b8 -> vivid rose/crimson #f43f5e
	r := int(148 + u*(244-148))
	g := int(163 + u*(63-163))
	b := int(184 + u*(94-184))
	return fmt.Sprintf("#%02x%02x%02x", r, g, b)
}

// viridisColor maps t in [0, 1] along a smooth 5-stop Viridis colormap.
func viridisColor(t float64) string {
	if t < 0 {
		t = 0
	}
	if t > 1 {
		t = 1
	}
	stops := [5][3]float64{
		{68, 1, 84},    // 0.00
		{59, 82, 139},  // 0.25
		{33, 145, 140}, // 0.50
		{94, 201, 98},  // 0.75
		{253, 231, 37}, // 1.00
	}
	pos := t * 4.0
	idx := int(pos)
	if idx >= 4 {
		idx = 3
	}
	frac := pos - float64(idx)
	r := int(stops[idx][0] + frac*(stops[idx+1][0]-stops[idx][0]))
	g := int(stops[idx][1] + frac*(stops[idx+1][1]-stops[idx][1]))
	b := int(stops[idx][2] + frac*(stops[idx+1][2]-stops[idx][2]))
	return fmt.Sprintf("#%02x%02x%02x", r, g, b)
}

// topOptColor maps material density rho in [0, 1] to crisp cyan-white solid on dark blueprint background.
func topOptColor(rho float64) string {
	if rho < 0 {
		rho = 0
	}
	if rho > 1 {
		rho = 1
	}
	// Smooth curve emphasizing crisp solid ribs: #111827 -> #38bdf8 -> #f8fafc
	if rho < 0.5 {
		u := rho * 2.0
		r := int(17 + u*(56-17))
		g := int(24 + u*(189-24))
		b := int(39 + u*(248-39))
		return fmt.Sprintf("#%02x%02x%02x", r, g, b)
	}
	u := (rho - 0.5) * 2.0
	r := int(56 + u*(241-56))
	g := int(189 + u*(245-189))
	b := int(248 + u*(249-248))
	return fmt.Sprintf("#%02x%02x%02x", r, g, b)
}
