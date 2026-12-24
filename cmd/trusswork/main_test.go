package main

import (
	"os"
	"path/filepath"
	"testing"
)

func TestCLISubcommands(t *testing.T) {
	tmp := t.TempDir()

	cases := [][]string{
		{"solve", "--preset", "cantilever", "--svg", filepath.Join(tmp, "cant.svg")},
		{"solve", "--preset", "pratt-truss", "--elements", "6"},
		{"solve", "--preset", "space-truss"},
		{"buckle", "--preset", "euler-column", "--elements", "6", "--modes", "2", "--svg", filepath.Join(tmp, "buck.svg")},
		{"continuum", "--preset", "cantilever", "--nx", "10", "--ny", "4", "--solver", "pcg", "--svg", filepath.Join(tmp, "cont.svg")},
		{"topopt", "--preset", "mbb", "--nx", "18", "--ny", "6", "--iters", "8", "--svg", filepath.Join(tmp, "top.svg")},
	}

	for _, args := range cases {
		if err := run(args); err != nil {
			t.Fatalf("run(%v) failed: %v", args, err)
		}
	}

	for _, name := range []string{"cant.svg", "buck.svg", "cont.svg", "top.svg"} {
		info, err := os.Stat(filepath.Join(tmp, name))
		if err != nil || info.Size() == 0 {
			t.Fatalf("expected non-empty SVG %s: err=%v", name, err)
		}
	}
}
