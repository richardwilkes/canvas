// Copyright (c) 2026-2027 by Richard A. Wilkes. All rights reserved.
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, version 2.0. If a copy of the MPL was not distributed with
// this file, You can obtain one at http://mozilla.org/MPL/2.0/.
//
// This Source Code Form is "Incompatible With Secondary Licenses", as
// defined by the Mozilla Public License, version 2.0.

package geom

import (
	"math"
	"slices"
	"testing"
)

func TestQuadRootsReal(t *testing.T) {
	var roots [2]float64
	// (x-2)(x-3) = x^2 -5x + 6
	n := QuadRootsReal(1, -5, 6, &roots)
	if n != 2 {
		t.Fatalf("expected 2 roots, got %d", n)
	}
	got := [2]float64{math.Min(roots[0], roots[1]), math.Max(roots[0], roots[1])}
	if math.Abs(got[0]-2) > 1e-12 || math.Abs(got[1]-3) > 1e-12 {
		t.Errorf("roots = %v", got)
	}
	// double root
	n = QuadRootsReal(1, -2, 1, &roots)
	if n != 1 || math.Abs(roots[0]-1) > 1e-12 {
		t.Errorf("double root: n=%d roots=%v", n, roots)
	}
	// linear
	n = QuadRootsReal(0, 2, -4, &roots)
	if n != 1 || roots[0] != 2 {
		t.Errorf("linear: n=%d roots=%v", n, roots)
	}
	// no real roots
	if n = QuadRootsReal(1, 0, 1, &roots); n != 0 {
		t.Errorf("x^2+1: n=%d", n)
	}
}

func TestCubicRootsRealAndValidT(t *testing.T) {
	var roots [3]float64
	// (x-1)(x-2)(x-3) = x^3 - 6x^2 + 11x - 6
	n := CubicRootsReal(1, -6, 11, -6, &roots)
	if n != 3 {
		t.Fatalf("expected 3 roots, got %d (%v)", n, roots)
	}
	found := [3]bool{}
	for i := 0; i < n; i++ {
		for w := 1; w <= 3; w++ {
			if math.Abs(roots[i]-float64(w)) < 1e-9 {
				found[w-1] = true
			}
		}
	}
	if !found[0] || !found[1] || !found[2] {
		t.Errorf("missing roots: %v", roots)
	}

	// Valid-T pinning: (x-0.5)(x^2+1) has one real root at 0.5.
	n = CubicRootsValidT(1, -0.5, 1, -0.5, &roots)
	if n != 1 || math.Abs(roots[0]-0.5) > 1e-9 {
		t.Errorf("validT: n=%d roots=%v", n, roots)
	}
	// Roots outside [0,1] are dropped.
	n = CubicRootsValidT(1, -6, 11, -6, &roots)
	if n != 1 || roots[0] != 1 { // root at 1 kept (pinned), 2 and 3 dropped
		t.Errorf("validT drop: n=%d roots=%v", n, roots)
	}
}

// TestCubicRootsRealKnownRootBranches covers the two branches that deflate a known root (0 or 1) away and solve the
// remaining quadratic. Each returned entry must be written, even though the loop that spots the known root can return
// before it has looked at every entry.
func TestCubicRootsRealKnownRootBranches(t *testing.T) {
	const sentinel = -12345.0
	for _, tc := range []struct {
		name       string
		want       []float64
		a, b, c, d float64
	}{
		// 6(t-1)^2(t-0.5): the deflated quadratic's roots are 1 and 0.5, with the known root 1 landing first, so the
		// scan stops before reaching 0.5.
		{name: "known 1 first", a: 6, b: -15, c: 12, d: -3, want: []float64{0.5, 1}},
		// (t-1)^2(t-2): the deflated quadratic yields 2 first, then the known root 1.
		{name: "known 1 second", a: 1, b: -4, c: 5, d: -2, want: []float64{1, 2}},
		// t(t-1)(t-1.5): d is 0, and neither deflated root is the known root, so 0 is appended.
		{name: "known 0 appended", a: 1, b: -2.5, c: 1.5, d: 0, want: []float64{0, 1, 1.5}},
		// t^2(t-2): the deflated quadratic yields 2 and the known root 0.
		{name: "known 0 in quadratic", a: 1, b: -2, c: 0, d: 0, want: []float64{0, 2}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			roots := [3]float64{sentinel, sentinel, sentinel}
			n := CubicRootsReal(tc.a, tc.b, tc.c, tc.d, &roots)
			if n != len(tc.want) {
				t.Fatalf("root count = %d (%v), want %d", n, roots[:n], len(tc.want))
			}
			got := append([]float64(nil), roots[:n]...)
			slices.Sort(got)
			for i, w := range tc.want {
				if got[i] == sentinel {
					t.Fatalf("root %d was never written: %v", i, roots[:n])
				}
				if math.Abs(got[i]-w) > 1e-12 {
					t.Errorf("roots = %v, want %v", got, tc.want)
					break
				}
			}
		})
	}
}

// TestCubicBezierInterceptDeflatedRoot is the caller-level consequence of a deflated root that never made it into the
// solution array: the curve crosses y=0 at t=0.5 and t=1, and reporting a stale t yields a bogus x.
func TestCubicBezierInterceptDeflatedRoot(t *testing.T) {
	// The Y polynomial is 6t^3 - 15t^2 + 12t - 3 = 6(t-1)^2(t-0.5); X is -2t^3 + 3t^2, so x(0.5) = 0.5 and x(1) = 1.
	p0 := Point{X: 0, Y: -3}
	p1 := Point{X: 0, Y: 1}
	p2 := Point{X: 1, Y: 0}
	p3 := Point{X: 1, Y: 0}
	var scratch [3]float32
	got := BezierCubicIntersectHorizontal(p0, p1, p2, p3, 0, scratch[:0])
	slices.Sort(got)
	want := []float32{0.5, 1}
	if len(got) != len(want) {
		t.Fatalf("intercepts = %v, want %v", got, want)
	}
	for i := range want {
		if ScalarAbs(got[i]-want[i]) > 1e-5 {
			t.Fatalf("intercepts = %v, want %v", got, want)
		}
	}
}

func TestCubicBinarySearchRootsValidT(t *testing.T) {
	var roots [3]float64
	// f(t) = t^3 - 0.5^3 has a root at 0.5.
	n := CubicBinarySearchRootsValidT(1, 0, 0, -0.125, &roots)
	if n < 1 {
		t.Fatal("no roots found")
	}
	ok := false
	for i := 0; i < n; i++ {
		if math.Abs(roots[i]-0.5) < 1e-4 {
			ok = true
		}
	}
	if !ok {
		t.Errorf("roots = %v, want one near 0.5", roots[:n])
	}
}

func TestChopMonoCubicAt(t *testing.T) {
	for _, c := range []struct {
		name string
		chop func(src, dst []Point, at float32) bool
		axis func(Point) float32
		src  []Point
		at   float32
	}{
		{
			name: "y",
			chop: ChopMonoCubicAtY,
			axis: func(p Point) float32 { return p.Y },
			src:  []Point{{X: 0, Y: 0}, {X: 10, Y: 5}, {X: 20, Y: 10}, {X: 30, Y: 15}},
			at:   7.5,
		},
		{
			name: "x",
			chop: ChopMonoCubicAtX,
			axis: func(p Point) float32 { return p.X },
			src:  []Point{{X: 0, Y: 0}, {X: 5, Y: 10}, {X: 10, Y: 20}, {X: 15, Y: 30}},
			at:   3,
		},
	} {
		var dst [7]Point
		if !c.chop(c.src, dst[:], c.at) {
			t.Errorf("%s: chop failed", c.name)
			continue
		}
		if dst[0] != c.src[0] || dst[6] != c.src[3] {
			t.Errorf("%s: endpoints not preserved", c.name)
		}
		if got := c.axis(dst[3]); ScalarAbs(got-c.at) > 1e-4 {
			t.Errorf("%s: chop point = %v, want %v", c.name, got, c.at)
		}
		// Both halves must remain monotonic along the chop axis.
		for i := 1; i < 4; i++ {
			if c.axis(dst[i]) < c.axis(dst[i-1]) || c.axis(dst[i+3]) < c.axis(dst[i+2]) {
				t.Errorf("%s: non-monotonic result: %v", c.name, dst)
			}
		}
	}
}

func TestChopQuadAtXExtrema(t *testing.T) {
	// X goes 0 → 10 → 0: one X extremum.
	src := []Point{{X: 0, Y: 0}, {X: 10, Y: 5}, {X: 0, Y: 10}}
	var dst [5]Point
	if n := ChopQuadAtXExtrema(src, dst[:]); n != 1 {
		t.Fatalf("n = %d, want 1", n)
	}
	// The shared point's neighbors must have exactly its X (flattened).
	if dst[1].X != dst[2].X || dst[3].X != dst[2].X {
		t.Errorf("extrema not flattened: %v", dst)
	}
	// Monotonic X in each half.
	if dst[1].X < dst[0].X || dst[2].X < dst[1].X {
		t.Errorf("first half not monotonic: %v", dst[:3])
	}
	if dst[3].X > dst[2].X || dst[4].X > dst[3].X {
		t.Errorf("second half not monotonic: %v", dst[2:])
	}
}

func TestChopCubicAtXExtrema(t *testing.T) {
	// X: 0 → 20 → -10 → 10 has two X extrema.
	src := []Point{{X: 0, Y: 0}, {X: 20, Y: 3}, {X: -10, Y: 6}, {X: 10, Y: 9}}
	var dst [10]Point
	n := ChopCubicAtXExtrema(src, dst[:])
	if n != 2 {
		t.Fatalf("n = %d, want 2", n)
	}
	if dst[2].X != dst[3].X || dst[4].X != dst[3].X || dst[5].X != dst[6].X || dst[7].X != dst[6].X {
		t.Errorf("extrema not flattened: %v", dst)
	}
}
