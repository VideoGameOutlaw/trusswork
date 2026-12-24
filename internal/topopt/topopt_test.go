package topopt

import (
	"math"
	"testing"
)

func TestSIMPMBBComplianceMonotonicityAndVolumeConstraint(t *testing.T) {
	cfg := MBBBeam(30, 10, 0.5)
	cfg.MaxIter = 30
	cfg.SnapshotEvery = 5

	res, err := Optimize(cfg)
	if err != nil {
		t.Fatalf("Optimize(MBB): %v", err)
	}
	if len(res.History) < 5 {
		t.Fatalf("expected at least 5 iterations, got %d", len(res.History))
	}

	// Verify compliance decreases significantly overall and is monotonically non-increasing
	// (allowing tiny numerical oscillation < 0.5% only from heuristic sensitivity filtering).
	cFirst := res.History[0].Compliance
	cLast := res.History[len(res.History)-1].Compliance
	if cLast >= cFirst*0.4 {
		t.Fatalf("expected substantial compliance reduction: initial=%.4f, final=%.4f", cFirst, cLast)
	}
	for i := 1; i < len(res.History); i++ {
		prev := res.History[i-1].Compliance
		cur := res.History[i].Compliance
		if cur > prev*1.005 {
			t.Fatalf("compliance increased unexpectedly at iter %d: %.6f -> %.6f", i+1, prev, cur)
		}
	}

	// Verify volume-fraction constraint is satisfied to tight tolerance at every iteration.
	for _, rec := range res.History {
		if math.Abs(rec.VolumeFrac-cfg.VolFrac) > 1e-3 {
			t.Fatalf("iter %d volume fraction %.6f deviates from target %.6f", rec.Iteration, rec.VolumeFrac, cfg.VolFrac)
		}
	}

	// Verify all densities stay within [0, 1] and exhibit binary 0/1 contrast.
	var solidCount, voidCount int
	for _, rho := range res.Densities {
		if rho < -1e-12 || rho > 1.0+1e-12 {
			t.Fatalf("density out of [0,1]: %g", rho)
		}
		if rho > 0.8 {
			solidCount++
		}
		if rho < 0.2 {
			voidCount++
		}
	}
	if solidCount == 0 || voidCount == 0 {
		t.Fatalf("expected solid/void differentiation, got solid=%d void=%d", solidCount, voidCount)
	}
	if len(res.Snapshots) == 0 {
		t.Fatalf("expected snapshots to be recorded")
	}
}

func TestSIMPCantileverAndBridgePresets(t *testing.T) {
	for _, cfg := range []Config{
		Cantilever(24, 12, 0.4),
		Bridge(28, 12, 0.35),
	} {
		cfg.MaxIter = 20
		res, err := Optimize(cfg)
		if err != nil {
			t.Fatalf("Optimize(%s): %v", cfg.Name, err)
		}
		first := res.History[0].Compliance
		last := res.History[len(res.History)-1].Compliance
		if last >= first*0.5 {
			t.Fatalf("%s did not reduce compliance enough: %.4f -> %.4f", cfg.Name, first, last)
		}
		finalVol := res.History[len(res.History)-1].VolumeFrac
		if math.Abs(finalVol-cfg.VolFrac) > 1e-3 {
			t.Fatalf("%s volume mismatch: got %.6f want %.6f", cfg.Name, finalVol, cfg.VolFrac)
		}
	}
}
