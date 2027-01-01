// Copyright (c) 2026-2027 by Richard A. Wilkes. All rights reserved.
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, version 2.0. If a copy of the MPL was not distributed with
// this file, You can obtain one at http://mozilla.org/MPL/2.0/.
//
// This Source Code Form is "Incompatible With Secondary Licenses", as
// defined by the Mozilla Public License, version 2.0.

// Tests for the banded shaded path-fill lane. Unlike the rect lanes, path banding is *not* byte-exact against the
// serial fill (band-clipped scan conversion re-derives edges per band), so the locks here are: the parallel machinery
// is deterministic and equals the same bands filled sequentially; the public path stays within a characterized
// divergence envelope of the serial fill; and unison's dominant shaded shape (the rrect) happens to reproduce the
// serial fill exactly. The banded plain-color lane is locked the same way, and the split of its path among the bands by
// what each part holds.

package canvas

import (
	"bytes"
	"testing"

	"github.com/richardwilkes/canvas/colorcore"
	"github.com/richardwilkes/canvas/geom"
	"github.com/richardwilkes/canvas/path"
	"github.com/richardwilkes/canvas/raster"
)

// bandTestPaths builds the shapes the banded path lane is characterized against: unison's rounded rect, an off-integer
// oval, and a self-intersecting mixed-curve torture path.
func bandTestPaths(w, h float32) map[string]*path.Path {
	shapes := map[string]*path.Path{}

	rr := path.New()
	rr.AddRRect(geom.MakeRRect(geom.RectLTRB(8.4, 8.4, w-8.4, h-8.4), 24, 24), geom.DirectionCW)
	shapes["rrect"] = rr

	ov := path.New()
	ov.AddOval(geom.RectLTRB(10.3, 5.7, w-10.8, h-5.1), geom.DirectionCW)
	shapes["oval"] = ov

	star := path.New()
	xs := []float32{0.10, 0.85, 0.30, 0.95, 0.20, 0.70, 0.05, 0.60, 0.45}
	ys := []float32{0.15, 0.20, 0.90, 0.55, 0.35, 0.95, 0.50, 0.10, 0.75}
	for c := 0; c < 3; c++ {
		base := c * 3
		star.MoveTo(xs[base%9]*w, ys[base%9]*h)
		for s := 1; s <= 8; s++ {
			i := (base + s) % 9
			j := (base + s*2) % 9
			switch s % 3 {
			case 0:
				star.LineTo(xs[i]*w, ys[j]*h)
			case 1:
				star.QuadTo(xs[j]*w, ys[i]*h, xs[i]*w, ys[j]*h)
			default:
				k := (base + s*3) % 9
				star.CubicTo(xs[j]*w, ys[i]*h, xs[k]*w, ys[k]*h, xs[i]*w, ys[j]*h)
			}
		}
		star.Close()
	}
	shapes["star"] = star
	return shapes
}

// bandTestBlobs builds a path with enough verbs for the banded plain-color lane: a grid of small overlapping shapes
// made of every kind of segment, every other one left open.
func bandTestBlobs(w, h float32) *path.Path {
	const perSide = 24
	p := path.New()
	cw, ch := w/perSide, h/perSide
	for row := range perSide {
		for col := range perSide {
			x := (float32(col)+0.13)*cw + float32((row*7+col*3)%5)*0.21
			y := (float32(row)+0.17)*ch + float32((row*5+col*11)%7)*0.19
			p.MoveTo(x, y)
			p.LineTo(x+0.8*cw, y+0.1*ch)
			p.QuadTo(x+1.1*cw, y+0.5*ch, x+0.7*cw, y+0.8*ch)
			p.ConicTo(x+0.4*cw, y+1.2*ch, x+0.1*cw, y+0.7*ch, 0.6)
			p.CubicTo(x-0.3*cw, y+0.5*ch, x+0.4*cw, y+0.4*ch, x+0.05*cw, y+0.2*ch)
			if (row+col)%2 == 0 {
				p.Close()
			}
		}
	}
	return p
}

// renderPathSerial fills p through the exact production serial lane (one blitter over the raster clip).
func renderPathSerial(p *path.Path, paint *Paint, w, h int32, aa bool) *raster.Pixmap {
	ident := geom.IdentityMatrix()
	pm := raster.NewPixmap(w, h)
	var rc raster.Clip
	rc.SetRect(geom.IRectWH(w, h))
	blitter := chooseBlitter(pm, paint, &ident)
	if aa {
		raster.AntiFillPathRasterClip(p, &rc, blitter)
	} else {
		raster.FillPathRasterClip(p, &rc, blitter)
	}
	recycleBlitter(blitter)
	return pm
}

// warmShaderState performs the serial chooseBlitter fillPathShadedParallel's contract requires of its caller
// (drawDevPath does this inherently): it compiles one pipeline for the paint, resolving the shader tree's
// lazily-memoized matrix masks before any concurrent bands read them.
func warmShaderState(paint *Paint, w, h int32) {
	ident := geom.IdentityMatrix()
	probe := chooseBlitter(raster.NewPixmap(w, h), paint, &ident)
	recycleBlitter(probe)
}

// renderPathBanded fills p through fillPathShadedParallel over the same clip/band split drawDevPath uses.
func renderPathBanded(t *testing.T, p *path.Path, paint *Paint, w, h int32, aa bool) *raster.Pixmap {
	t.Helper()
	warmShaderState(paint, w, h)
	ident := geom.IdentityMatrix()
	clip := geom.IRectWH(w, h)
	ir := p.Bounds().RoundOut()
	top := max(ir.Top, clip.Top)
	bottom := min(ir.Bottom, clip.Bottom)
	bounds := raster.IRectFillBandBounds(top, bottom, 0)
	if bounds == nil {
		t.Fatalf("expected the %dx%d path to band", w, h)
	}
	pm := raster.NewPixmap(w, h)
	fillPathShadedParallel(pm, p, paint, &ident, aa, clip, bounds)
	return pm
}

// TestFillPathShadedParallelDeterministic locks that the concurrent banded shaded fill produces exactly the bytes of
// the same bands filled sequentially through per-band blitters — the concurrency itself introduces no nondeterminism
// (run under -race for the data-race check).
func TestFillPathShadedParallelDeterministic(t *testing.T) {
	const w, h = 256, 256
	ident := geom.IdentityMatrix()
	clip := geom.IRectWH(w, h)
	for name, p := range bandTestPaths(w, h) {
		for _, aa := range []bool{true, false} {
			for _, mk := range []func(bool) *Paint{parallelGradientPaint, parallelImagePaint} {
				paint := mk(aa)
				warmShaderState(paint, w, h)
				ir := p.Bounds().RoundOut()
				top := max(ir.Top, clip.Top)
				bottom := min(ir.Bottom, clip.Bottom)
				bounds := raster.IRectFillBandBounds(top, bottom, 0)
				if bounds == nil {
					t.Fatalf("%s: expected bands", name)
				}
				want := raster.NewPixmap(w, h)
				for i := 0; i+1 < len(bounds); i++ {
					fillPathShadedBand(want, p, paint, &ident, aa,
						geom.IRectLTRB(clip.Left, bounds[i], clip.Right, bounds[i+1]))
				}
				got := raster.NewPixmap(w, h)
				fillPathShadedParallel(got, p, paint, &ident, aa, clip, bounds)
				if !bytes.Equal(want.RGBA8888Bytes(), got.RGBA8888Bytes()) {
					t.Fatalf("%s aa=%v: concurrent path banding nondeterministic", name, aa)
				}
			}
		}
	}
}

// TestFillPathShadedParallelDivergenceEnvelope characterizes the banded-vs-serial divergence this lane accepts (and
// that the oracle budgets rest on): the diff fraction stays under 5% even on the self-intersecting curve torture path
// (measured 4.4% there — every differing pixel is a partial-coverage edge pixel whose band-clipped curve subdivision
// landed differently; simple shapes measure 0-0.4%), and unison's rrect must reproduce the serial fill byte-exactly.
func TestFillPathShadedParallelDivergenceEnvelope(t *testing.T) {
	const w, h = 256, 256
	for name, p := range bandTestPaths(w, h) {
		for _, aa := range []bool{true, false} {
			paint := parallelGradientPaint(aa)
			serial := renderPathSerial(p, paint, w, h, aa)
			banded := renderPathBanded(t, p, paint, w, h, aa)
			diff := 0
			for i := range serial.Pix {
				if serial.Pix[i] != banded.Pix[i] {
					diff++
				}
			}
			frac := float64(diff) / float64(w*h)
			if name == "rrect" && diff != 0 {
				t.Errorf("rrect aa=%v: expected byte-exact banding, got %d differing pixels", aa, diff)
			}
			if frac > 0.05 {
				t.Errorf("%s aa=%v: banded fill diverges from serial on %.2f%% of pixels (cap 5%%)",
					name, aa, frac*100)
			}
		}
	}
}

// TestDrawPathShadedBandedWiringAndDeterminism drives the public DrawPath and locks (1) the banded lane is actually
// taken for a tall shaded path under a rect clip — the public bytes equal the banded reference, which differs from the
// serial fill for this path — and (2) repeated public draws are identical (determinism through the full dispatch).
func TestDrawPathShadedBandedWiringAndDeterminism(t *testing.T) {
	const w, h = 256, 256
	shapes := bandTestPaths(w, h)
	star := shapes["star"]
	paint := parallelGradientPaint(true)

	banded := renderPathBanded(t, star, paint, w, h, true)
	serial := renderPathSerial(star, paint, w, h, true)
	if bytes.Equal(banded.RGBA8888Bytes(), serial.RGBA8888Bytes()) {
		t.Fatal("banded and serial star renders are identical; the wiring check below would be vacuous")
	}

	first := raster.NewPixmap(w, h)
	NewForPixmap(first).DrawPath(star, paint)
	if !bytes.Equal(first.RGBA8888Bytes(), banded.RGBA8888Bytes()) {
		t.Fatal("public DrawPath did not take the banded shaded path lane")
	}
	for i := 0; i < 4; i++ {
		again := raster.NewPixmap(w, h)
		NewForPixmap(again).DrawPath(star, paint)
		if !bytes.Equal(first.RGBA8888Bytes(), again.RGBA8888Bytes()) {
			t.Fatalf("public DrawPath banded lane nondeterministic on run %d", i)
		}
	}

	// A solid paint must stay on the serial lane for a path of so few verbs.
	solid := NewPaint()
	solid.Color = 0x80336699
	solid.AntiAlias = true
	pmSolid := raster.NewPixmap(w, h)
	NewForPixmap(pmSolid).DrawPath(star, solid)
	pmSolidRef := renderPathSerial(star, solid, w, h, true)
	if !bytes.Equal(pmSolid.RGBA8888Bytes(), pmSolidRef.RGBA8888Bytes()) {
		t.Fatal("solid path fill no longer matches the serial lane")
	}
}

// TestSplitPathBandsKeepsInside locks what the banded plain-color lane rests on: a point of a band is inside the band's
// part of a path exactly when it is inside the path, under either fill rule. The bands stop short of the paths at the
// top and the bottom, and are not all of one height.
func TestSplitPathBandsKeepsInside(t *testing.T) {
	const w, h = 256, 256
	shapes := bandTestPaths(w, h)
	shapes["blobs"] = bandTestBlobs(w, h)
	bounds := raster.IRectFillBandBounds(37, 237, 0)
	if len(bounds) < 4 || bounds[1]-bounds[0] == bounds[3]-bounds[2] {
		t.Fatalf("expected bands of more than one height, got %v", bounds)
	}
	for name, p := range shapes {
		for _, fill := range []path.FillType{path.FillWinding, path.FillEvenOdd} {
			p.SetFillType(fill)
			parts := make([]*path.Path, len(bounds)-1)
			for i := range parts {
				parts[i] = path.New()
			}
			splitPathBands(p, bounds, parts)
			for i, part := range parts {
				for y := float32(bounds[i]) + 0.31; y < float32(bounds[i+1]); y += 2.9 {
					for x := float32(0.43); x < w; x += 3.7 {
						if part.Contains(x, y) != p.Contains(x, y) {
							t.Fatalf("%s fill=%d: band %d disagrees with the path at (%g, %g)", name, fill, i, x, y)
						}
					}
				}
			}
		}
	}
}

// TestDrawPathSolidBandedWiring drives the public DrawPath and locks that a path of many verbs in a plain color takes
// the banded lane: the public bytes equal those of the bands' parts filled one after another through one blitter, so
// the concurrency adds nothing (run under -race for the data-race check), and those differ from the serial fill.
func TestDrawPathSolidBandedWiring(t *testing.T) {
	const w, h = 256, 256
	p := bandTestBlobs(w, h)
	if p.CountVerbs() < solidPathBandMinVerbs {
		t.Fatalf("expected at least %d verbs, got %d", solidPathBandMinVerbs, p.CountVerbs())
	}
	ident := geom.IdentityMatrix()
	clip := geom.IRectWH(w, h)
	ir := p.Bounds().RoundOut()
	bounds := raster.IRectFillBandBounds(max(ir.Top, clip.Top), min(ir.Bottom, clip.Bottom), 0)
	if bounds == nil {
		t.Fatal("expected bands")
	}
	parts := make([]*path.Path, len(bounds)-1)
	for i := range parts {
		parts[i] = path.New()
	}
	splitPathBands(p, bounds, parts)
	for _, tc := range []struct {
		name  string
		color colorcore.Color
		mode  raster.BlendMode
		aa    bool
		blend bool // takes the BlendBlitter, not the SolidBlitter
	}{
		{name: "opaque", color: 0xFF336699, mode: raster.BlendSrcOver, aa: true},
		{name: "translucent", color: 0x80336699, mode: raster.BlendSrcOver, aa: true},
		{name: "aliased", color: 0x80336699, mode: raster.BlendSrcOver},
		{name: "blended", color: 0x80336699, mode: raster.BlendMultiply, aa: true, blend: true},
	} {
		paint := NewPaint()
		paint.Color = tc.color
		paint.BlendMode = tc.mode
		paint.AntiAlias = tc.aa

		banded := raster.NewPixmap(w, h)
		blitter := chooseBlitter(banded, paint, &ident)
		if _, blend := blitter.(*raster.BlendBlitter); blend != tc.blend {
			t.Fatalf("%s: unexpected blitter %T", tc.name, blitter)
		}
		for i, part := range parts {
			fillPathSolidBand(part, blitter, tc.aa, geom.IRectLTRB(clip.Left, bounds[i], clip.Right, bounds[i+1]))
		}
		recycleBlitter(blitter)
		if bytes.Equal(banded.RGBA8888Bytes(), renderPathSerial(p, paint, w, h, tc.aa).RGBA8888Bytes()) {
			t.Fatalf("%s: banded and serial renders are identical; the wiring check below would be vacuous", tc.name)
		}

		got := raster.NewPixmap(w, h)
		NewForPixmap(got).DrawPath(p, paint)
		if !bytes.Equal(got.RGBA8888Bytes(), banded.RGBA8888Bytes()) {
			t.Fatalf("%s: public DrawPath did not take the banded plain-color lane", tc.name)
		}
	}
}
