// Copyright (c) 2026 by Richard A. Wilkes. All rights reserved.
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, version 2.0. If a copy of the MPL was not distributed with
// this file, You can obtain one at http://mozilla.org/MPL/2.0/.
//
// This Source Code Form is "Incompatible With Secondary Licenses", as
// defined by the Mozilla Public License, version 2.0.

package font

import (
	"runtime"
	"slices"
	"testing"
	"weak"

	"github.com/richardwilkes/canvas/font/internal/tthint"
	"github.com/richardwilkes/canvas/geom"
	"github.com/richardwilkes/canvas/path"
)

// hintedTestGlyph returns the mask of 'H' from the test font at 16 pixels under the given hinting level and matrix.
func hintedTestGlyph(t *testing.T, cache *StrikeCache, level Hinting, matrix *geom.Matrix, skewX float32) *Glyph {
	t.Helper()
	f := loadMigratedTestFont(t, 16)
	f.SetHinting(level)
	f.SetSkewX(skewX)
	gid := f.Typeface().UnicharToGlyph('H')
	if gid == 0 {
		t.Fatal("test font does not map 'H'")
	}
	rec, effects := MakeRecAndEffects(f, nil, matrix, nil)
	spec := StrikeSpec{Typeface: f.Typeface(), Rec: rec, Effects: effects}
	g := cache.FindOrCreateStrike(&spec).PrepareImage(PackGlyphID(gid))
	if g == nil || g.IsEmpty() || g.Image == nil {
		t.Fatal("no glyph mask produced")
	}
	return g
}

// rowInk returns the summed coverage of each row of an A8 mask.
func rowInk(g *Glyph) []int {
	rows := make([]int, g.Height)
	rb := int(g.RowBytes())
	for y := range rows {
		for _, v := range g.Image[y*rb : y*rb+int(g.Width)] {
			rows[y] += int(v)
		}
	}
	return rows
}

// TestFullHinting checks that hinting puts the cap height of an 'H' on a row boundary without changing its advance, and
// that a rotated or slanted strike is left unhinted.
func TestFullHinting(t *testing.T) {
	cache := NewStrikeCache()
	identity := geom.IdentityMatrix()
	plain := hintedTestGlyph(t, cache, HintingNormal, &identity, 0)
	hinted := hintedTestGlyph(t, cache, HintingFull, &identity, 0)
	if plain.AdvanceX != hinted.AdvanceX {
		t.Errorf("hinting changed the advance from %v to %v", plain.AdvanceX, hinted.AdvanceX)
	}
	plainRows, hintedRows := rowInk(plain), rowInk(hinted)
	if len(hintedRows) < 4 || len(plainRows) < 4 {
		t.Fatalf("masks too small to compare: %d and %d rows", len(plainRows), len(hintedRows))
	}
	// Row 2 runs through the two stems in both masks.
	if top, stems := hintedRows[0], hintedRows[2]; top*10 < stems*9 {
		t.Errorf("hinted top row holds %d against %d in the stems: the cap height is not on a row boundary", top, stems)
	}
	if top, stems := plainRows[0], plainRows[2]; top*10 >= stems*9 {
		t.Errorf("unhinted top row holds %d against %d in the stems: the test glyph no longer shows the difference",
			top, stems)
	}

	same := func(a, b *Glyph) bool {
		return a.Width == b.Width && a.Height == b.Height && a.Left == b.Left && a.Top == b.Top &&
			slices.Equal(a.Image, b.Image)
	}
	rotated := geom.RotateDegMatrix(30)
	if !same(hintedTestGlyph(t, cache, HintingNormal, &rotated, 0), hintedTestGlyph(t, cache, HintingFull, &rotated, 0)) {
		t.Error("a rotated strike was hinted")
	}
	slantedPlain := hintedTestGlyph(t, cache, HintingNormal, &identity, -0.2)
	if !same(slantedPlain, hintedTestGlyph(t, cache, HintingFull, &identity, -0.2)) {
		t.Error("a slanted strike was hinted")
	}
}

// TestHintedContourReconstruction checks that every hinted glyph has a path and that it stays within the glyph's hinted
// control box, which a path built from another glyph's points, or from points in the wrong space, would not. The walk
// that turns the points into segments is checked by TestAppendQuadraticContour.
func TestHintedContourReconstruction(t *testing.T) {
	f := loadMigratedTestFont(t, 16)
	f.SetHinting(HintingFull)
	identity := geom.IdentityMatrix()
	rec, effects := MakeRecAndEffects(f, nil, &identity, nil)
	ctx := NewScalerContext(f.Typeface(), rec, effects)
	if ctx.hinter() == nil {
		t.Fatal("the test font was not prepared for hinting")
	}
	checked := 0
	for gid := range uint16(f.Typeface().nGlyphs) {
		bounds, ok := ctx.hintedBounds(gid)
		if !ok {
			continue
		}
		p := ctx.hintedPath(gid)
		if p == nil {
			t.Fatalf("glyph %d has hinted bounds but no hinted path", gid)
		}
		got := p.Bounds()
		const slack = 1.0 / 64
		if got.Left < bounds.Left-slack || got.Top < bounds.Top-slack || got.Right > bounds.Right+slack ||
			got.Bottom > bounds.Bottom+slack {
			t.Errorf("glyph %d: path bounds %v outside the outline's %v", gid, got, bounds)
		}
		checked++
	}
	if checked < 100 {
		t.Errorf("only %d glyphs were hinted", checked)
	}
}

// TestAppendQuadraticContour checks the walk from a TrueType contour to path segments, segment by segment, for each way
// a contour can begin: on the curve, off it with its last point on, and with no point on the curve at all.
func TestAppendQuadraticContour(t *testing.T) {
	pt := func(x, y int32) tthint.Point { return tthint.Point{X: x * 64, Y: -y * 64} }
	for _, c := range []struct {
		name    string
		points  []tthint.Point
		onCurve []bool
		want    []geom.Point // the move, then each segment's points
		verbs   int          // the move, the segments and the close
	}{
		{
			name:    "lines",
			points:  []tthint.Point{pt(0, 0), pt(4, 0), pt(4, 4)},
			onCurve: []bool{true, true, true},
			want:    []geom.Point{{X: 0, Y: 0}, {X: 4, Y: 0}, {X: 4, Y: 4}},
			verbs:   4,
		},
		{
			name:    "curves that close on the starting point",
			points:  []tthint.Point{pt(0, 0), pt(4, 0), pt(4, 4), pt(0, 4)},
			onCurve: []bool{true, false, true, false},
			want:    []geom.Point{{X: 0, Y: 0}, {X: 4, Y: 0}, {X: 4, Y: 4}, {X: 0, Y: 4}, {X: 0, Y: 0}},
			verbs:   4,
		},
		{
			name:    "an implied point between two control points",
			points:  []tthint.Point{pt(0, 0), pt(4, 0), pt(4, 4), pt(0, 4)},
			onCurve: []bool{true, false, false, true},
			want:    []geom.Point{{X: 0, Y: 0}, {X: 4, Y: 0}, {X: 4, Y: 2}, {X: 4, Y: 4}, {X: 0, Y: 4}},
			verbs:   4,
		},
		{
			name:    "starting off the curve, from the last point",
			points:  []tthint.Point{pt(4, 0), pt(4, 4), pt(0, 0)},
			onCurve: []bool{false, true, true},
			want:    []geom.Point{{X: 0, Y: 0}, {X: 4, Y: 0}, {X: 4, Y: 4}},
			verbs:   3,
		},
		{
			name:    "no point on the curve",
			points:  []tthint.Point{pt(0, 0), pt(4, 0), pt(4, 4), pt(0, 4)},
			onCurve: []bool{false, false, false, false},
			want: []geom.Point{
				{X: 0, Y: 2},
				{X: 0, Y: 0},
				{X: 2, Y: 0},
				{X: 4, Y: 0},
				{X: 4, Y: 2},
				{X: 4, Y: 4},
				{X: 2, Y: 4},
				{X: 0, Y: 4},
				{X: 0, Y: 2},
			},
			verbs: 6,
		},
	} {
		p := path.New()
		appendQuadraticContour(p, c.points, c.onCurve)
		got := make([]geom.Point, p.CountPoints())
		p.Points(got)
		if !slices.Equal(got, c.want) {
			t.Errorf("%s: points %v, want %v", c.name, got, c.want)
		}
		if p.CountVerbs() != c.verbs {
			t.Errorf("%s: %d verbs, want %d", c.name, p.CountVerbs(), c.verbs)
		}
	}
}

// TestHintedStrikeKeyFollowsWhatIsHinted checks that asking for hinting marks a strike only where it will be hinted:
// a rotated strike, or a size the font turns its instructions off at, draws the same masks either way and must not be
// kept twice.
func TestHintedStrikeKeyFollowsWhatIsHinted(t *testing.T) {
	identity := geom.IdentityMatrix()
	rotated := geom.RotateDegMatrix(30)
	for _, c := range []struct {
		matrix *geom.Matrix
		name   string
		size   float32
		hinted bool
	}{
		{name: "upright", matrix: &identity, size: 16, hinted: true},
		{name: "rotated", matrix: &rotated, size: 16},
		{name: "a size the font does not hint at", matrix: &identity, size: 7},
	} {
		f := loadMigratedTestFont(t, c.size)
		plain, _ := MakeRecAndEffects(f, nil, c.matrix, nil)
		f.SetHinting(HintingFull)
		full, _ := MakeRecAndEffects(f, nil, c.matrix, nil)
		if got := full.Flags&recFlagHinted != 0; got != c.hinted {
			t.Errorf("%s: hinted flag %v, want %v", c.name, got, c.hinted)
		}
		if !c.hinted && full != plain {
			t.Errorf("%s: asking for hinting changed the strike key of a strike it does not change", c.name)
		}
	}
}

// TestScalerContextHoldsItsSizeWeakly checks that a scaler context keeps using the prepared size it hints with while
// anything holds it, even once the typeface's cache has let it go, so that contexts drawing more sizes than the cache
// holds do not prepare theirs again glyph by glyph; that it does not itself keep the size alive, so that the byte
// budget of the prepared sizes bounds what the strike cache keeps; and that it still hints once the size is gone.
func TestScalerContextHoldsItsSizeWeakly(t *testing.T) {
	f := loadMigratedTestFont(t, 16)
	f.SetHinting(HintingFull)
	tf := f.Typeface()
	identity := geom.IdentityMatrix()
	rec, effects := MakeRecAndEffects(f, nil, &identity, nil)
	ctx := NewScalerContext(tf, rec, effects)
	forget := func() {
		tf.hinting.mu.Lock()
		tf.hinting.sizes.current, tf.hinting.sizes.previous, tf.hinting.sizes.weight = nil, nil, 0
		tf.hinting.mu.Unlock()
	}
	held := ctx.hinter()
	if held == nil {
		t.Fatal("the context does not hint")
	}
	forget()
	if again := ctx.hinter(); again != held {
		t.Errorf("prepared size %p while another holder keeps %p alive, want the same", again, held)
	}
	ref := weak.Make(held)
	held = nil //nolint:ineffassign,wastedassign // drops the last strong reference for the collector
	forget()
	runtime.GC()
	runtime.GC()
	if ref.Value() != nil {
		t.Error("the context keeps a prepared size alive that nothing else holds")
	}
	if ctx.hinter() == nil || ctx.hintedPath(tf.UnicharToGlyph('H')) == nil {
		t.Error("the context no longer hints")
	}
}

// TestSetHintingStyle checks that the hinting style can be set until a size is prepared for hinting and not after,
// and that it reaches the interpreter.
func TestSetHintingStyle(t *testing.T) {
	hintingStyleLock.Lock()
	saved, savedUsed := hintingStyle, hintingStyleUsed
	hintingStyleUsed = false
	hintingStyleLock.Unlock()
	t.Cleanup(func() {
		hintingStyleLock.Lock()
		hintingStyle, hintingStyleUsed = saved, savedUsed
		hintingStyleLock.Unlock()
	})
	if SetHintingStyle(HintingStyleClearType + 1) {
		t.Error("an unknown style was taken")
	}
	if !SetHintingStyle(HintingStyleClearType) || CurrentHintingStyle() != HintingStyleClearType {
		t.Fatal("the style was not taken before any text was hinted")
	}
	if got := clearTypeForHinting(); got != tthint.ClearTypeEnhanced {
		t.Errorf("interpreter mode %v, want enhanced", got)
	}
	if SetHintingStyle(HintingStyleClassic) || CurrentHintingStyle() != HintingStyleClearType {
		t.Error("the style changed after text was hinted")
	}
}
