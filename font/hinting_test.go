// Copyright (c) 2026-2027 by Richard A. Wilkes. All rights reserved.
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, version 2.0. If a copy of the MPL was not distributed with
// this file, You can obtain one at http://mozilla.org/MPL/2.0/.
//
// This Source Code Form is "Incompatible With Secondary Licenses", as
// defined by the Mozilla Public License, version 2.0.

package font

import (
	"bytes"
	"encoding/binary"
	"math"
	"runtime"
	"slices"
	"testing"
	"weak"

	"github.com/go-text/typesetting/font/opentype"

	"github.com/richardwilkes/canvas/colorcore"
	"github.com/richardwilkes/canvas/font/internal/tthint"
	"github.com/richardwilkes/canvas/geom"
	"github.com/richardwilkes/canvas/path"
	"github.com/richardwilkes/canvas/stroke"
)

// hintedTestGlyph returns the mask of 'H' from the test font at 16 pixels under the given hinting level and matrix,
// with linear metrics.
func hintedTestGlyph(t *testing.T, cache *StrikeCache, level Hinting, matrix *geom.Matrix, skewX float32) *Glyph {
	t.Helper()
	return hintedTestGlyphWithMetrics(t, cache, level, matrix, skewX, true)
}

// hintedTestGlyphWithMetrics is hintedTestGlyph with the choice of linear metrics.
func hintedTestGlyphWithMetrics(t *testing.T, cache *StrikeCache, level Hinting, matrix *geom.Matrix, skewX float32,
	linear bool,
) *Glyph {
	t.Helper()
	f := loadMigratedTestFont(t, 16)
	f.SetHinting(level)
	f.SetSkewX(skewX)
	f.SetLinearMetrics(linear)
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

// TestFullHinting checks that hinting puts the cap height of an 'H' on a row boundary, without changing its advance
// when metrics are linear, and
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
	for gid := range uint16(f.Typeface().load().nGlyphs) {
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

// TestStrikeKeepsNoHintedOutline checks that a strike holds no hinted outline once a call returns, whether the call drew
// its glyphs or only measured them: an outline kept for a glyph that is never drawn would stay as long as the strike,
// outside the strike cache's budget. Within a call, the outline hinted for a glyph's box is kept for its path.
func TestStrikeKeepsNoHintedOutline(t *testing.T) {
	f := loadMigratedTestFont(t, 16)
	f.SetHinting(HintingFull)
	identity := geom.IdentityMatrix()
	spec := MakeMaskSpec(f, nil, &identity, nil)
	s := NewStrikeCache().FindOrCreateStrike(&spec)
	ctx := s.scaler
	if ctx.hinter() == nil {
		t.Fatal("the test font was not prepared for hinting")
	}
	pending := func() (gid uint16, outline *tthint.Outline, ok bool) {
		ctx.pending.mu.Lock()
		defer ctx.pending.mu.Unlock()
		return ctx.pending.gid, ctx.pending.outline, ctx.pending.set
	}
	tf := f.Typeface()
	// Each call is given glyphs no other has hinted, so that it hints them itself rather than finding their boxes.
	for _, tc := range []struct {
		call func(gid uint16)
		name string
		ch   rune
	}{
		{func(gid uint16) { s.Metrics([]uint16{gid}, nil) }, "Metrics", 'a'},
		{func(gid uint16) { s.DigestFor(ActionDirectMask, PackGlyphID(gid)) }, "DigestFor, GPU mask", 'b'},
		{func(gid uint16) { s.DigestFor(ActionDirectMaskCPU, PackGlyphID(gid)) }, "DigestFor, CPU mask", 'c'},
		{func(gid uint16) { s.DigestFor(ActionPath, PackGlyphID(gid)) }, "DigestFor, path", 'd'},
		{func(gid uint16) { s.PrepareImage(PackGlyphID(gid)) }, "PrepareImage", 'e'},
		{func(gid uint16) { s.PreparePaths([]uint16{gid}, nil) }, "PreparePaths", 'f'},
	} {
		tc.call(tf.UnicharToGlyph(tc.ch))
		if gid, _, ok := pending(); ok {
			t.Errorf("%s left glyph %d's outline pending", tc.name, gid)
		}
	}

	gid := tf.UnicharToGlyph('g')
	ctx.hintedBox(gid)
	kept, outline, ok := pending()
	if !ok || kept != gid || outline == nil || len(outline.Points) == 0 {
		t.Fatalf("the outline hinted for glyph %d's box is not kept for its path", gid)
	}
	ctx.pending.mu.Lock()
	again := ctx.hintedOutline(gid)
	ctx.pending.mu.Unlock()
	if again != outline {
		t.Error("the glyph was hinted again for its path")
	}
	if ctx.hintedPath(gid) == nil {
		t.Fatal("no hinted path")
	}
	if _, _, ok = pending(); ok {
		t.Error("the outline is still pending once the path is built from it")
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

// TestHintedStrikeKeyFollowsWhatIsHinted checks that asking for hinting marks a strike only where it changes what is
// drawn: a rotated strike draws the same masks either way and must not be kept twice. A size the font turns its
// instructions off at is marked, since its glyphs then come unhinted from the interpreter with rounded advances.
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
		{name: "a size the font does not hint at", matrix: &identity, size: 7, hinted: true},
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

// TestMeasuredBoundsCoverHintedInk checks that the bounds a caller measures hold what is drawn: with HintingFull the
// mask comes from the hinted outline, whose edges hinting has moved off the design extents, and a stroke is drawn
// around that outline too.
func TestMeasuredBoundsCoverHintedInk(t *testing.T) {
	t.Run("fill", func(t *testing.T) { testMeasuredBoundsCoverHintedInk(t, nil, nil) })
	t.Run("stroke", func(t *testing.T) {
		testMeasuredBoundsCoverHintedInk(t,
			&ScalerPaint{Style: stroke.PaintStyleStroke, Width: 1, MiterLimit: 4, Color: colorcore.Black},
			&stroke.PaintSpec{Style: stroke.PaintStyleStroke, Width: 1, MiterLimit: 4})
	})
}

func testMeasuredBoundsCoverHintedInk(t *testing.T, paint *ScalerPaint, spec *stroke.PaintSpec) {
	cache := NewStrikeCache()
	identity := geom.IdentityMatrix()
	for _, size := range []float32{9, 11, 12.5, 16} {
		f := loadMigratedTestFont(t, size)
		f.SetHinting(HintingFull)
		rec, effects := MakeRecAndEffects(f, paint, &identity, nil)
		if rec.Flags&recFlagHinted == 0 {
			t.Fatalf("size %v: the test font is not hinted", size)
		}
		strike := cache.FindOrCreateStrike(&StrikeSpec{Typeface: f.Typeface(), Rec: rec, Effects: effects})
		unhinted := loadMigratedTestFont(t, size)
		checked, moved := 0, 0
		for gid := range uint16(f.Typeface().load().nGlyphs) {
			g := strike.PrepareImage(PackGlyphID(gid))
			if g == nil || g.IsEmpty() {
				continue
			}
			var measured, design [1]geom.Rect
			GlyphBoundsWithPaint(f, []uint16{gid}, spec, measured[:])
			GlyphBoundsWithPaint(unhinted, []uint16{gid}, spec, design[:])
			ink := geom.RectLTRB(float32(g.Left), float32(g.Top), float32(g.Left+g.Width), float32(g.Top+g.Height))
			if b := measured[0]; ink.Left < b.Left || ink.Top < b.Top || ink.Right > b.Right || ink.Bottom > b.Bottom {
				t.Errorf("size %v, glyph %d: mask %v outside the measured bounds %v", size, gid, ink, b)
			}
			if measured[0] != design[0] {
				moved++
			}
			checked++
		}
		if checked < 100 || moved == 0 {
			t.Errorf("size %v: %d glyphs checked, %d with bounds hinting moved", size, checked, moved)
		}
	}
}

// TestHintedAdvances checks the advances of hinted glyphs without linear metrics, the default: each is a whole number
// of pixels, the one the hinter reports for the size the glyphs were fitted to, and measuring reports what is drawn.
// With linear metrics, or without hinting, the advance is the design one at the requested size.
func TestHintedAdvances(t *testing.T) {
	cache := NewStrikeCache()
	identity := geom.IdentityMatrix()
	// The test font asks for whole sizes, so at 12.5 its glyphs are fitted for 13.
	const size, fitted = 12.5, 13
	f := loadMigratedTestFont(t, size)
	tf := f.Typeface()
	gids := []uint16{tf.UnicharToGlyph('H'), tf.UnicharToGlyph('i'), tf.UnicharToGlyph('m'), tf.UnicharToGlyph(' ')}
	design := func(gid uint16, ppem float32) float32 {
		return tf.load().faceHAdvance(opentype.GID(gid)) / float32(tf.load().upem) * ppem
	}
	drawn := func(gid uint16) float32 {
		rec, effects := MakeRecAndEffects(f, nil, &identity, nil)
		strike := cache.FindOrCreateStrike(&StrikeSpec{Typeface: tf, Rec: rec, Effects: effects})
		return strike.Metrics([]uint16{gid}, nil)[0].AdvanceX
	}
	measured := func(gid uint16) float32 {
		var width [1]float32
		f.GlyphWidths([]uint16{gid}, width[:])
		// Text is laid out for drawing with the advance it is measured with.
		var positions [2]geom.Point
		DrawTextPositions(f, []uint16{gid, gid}, geom.Point{}, positions[:])
		if positions[1].X != width[0] {
			t.Errorf("glyph %d: positioned for drawing with an advance of %v, measured as %v", gid, positions[1].X, width[0])
		}
		return width[0]
	}
	for _, gid := range gids {
		f.SetHinting(HintingFull)
		f.SetLinearMetrics(false)
		want := float32(math.Round(float64(design(gid, fitted))))
		if got := drawn(gid); got != want {
			t.Errorf("glyph %d: hinted advance %v, want %v", gid, got, want)
		}
		if got := measured(gid); got != want {
			t.Errorf("glyph %d: measured hinted advance %v, want %v", gid, got, want)
		}
		linear := design(gid, size)
		f.SetLinearMetrics(true)
		if got := drawn(gid); got != linear {
			t.Errorf("glyph %d: advance with linear metrics %v, want %v", gid, got, linear)
		}
		if got := measured(gid); got != linear {
			t.Errorf("glyph %d: measured advance with linear metrics %v, want %v", gid, got, linear)
		}
		f.SetHinting(HintingNormal)
		f.SetLinearMetrics(false)
		if got := drawn(gid); got != linear {
			t.Errorf("glyph %d: unhinted advance %v, want %v", gid, got, linear)
		}
	}
	// At a size the font turns hinting off at, the advances are still rounded, as FreeType rounds them, and measured as
	// they are drawn. Roboto's program does so through 8 pixels, here at 7, the size it asks to be rounded to.
	off := loadMigratedTestFont(t, 7.4)
	off.SetHinting(HintingFull)
	offRec, offEffects := MakeRecAndEffects(off, nil, &identity, nil)
	offStrike := cache.FindOrCreateStrike(&StrikeSpec{Typeface: tf, Rec: offRec, Effects: offEffects})
	for _, gid := range gids {
		want := float32(math.Round(float64(design(gid, 7))))
		var width [1]float32
		off.GlyphWidths([]uint16{gid}, width[:])
		if got := offStrike.Metrics([]uint16{gid}, nil)[0].AdvanceX; got != want || width[0] != want {
			t.Errorf("glyph %d where hinting is off: drawn %v, measured %v, want %v", gid, got, width[0], want)
		}
	}
	// Text too large for the glyph cache is drawn as unhinted paths, and is laid out as it is measured: linear.
	big := loadMigratedTestFont(t, 300)
	big.SetHinting(HintingFull)
	var positions [2]geom.Point
	DrawTextPositions(big, gids[:2], geom.Point{}, positions[:])
	if want := big.MeasureText([]byte("H"), TextEncodingUTF8, nil, nil); positions[1].X != want {
		t.Errorf("at 300px 'H' is laid out %v wide and measured %v", positions[1].X, want)
	}
}

// TestHintedAdvanceRoundingToNothing checks that a hinted advance under half a pixel is used, as nothing, as FreeType
// reports it, rather than giving way to the linear one.
func TestHintedAdvanceRoundingToNothing(t *testing.T) {
	if advance, ok := (hintedBox{advance: 27, loaded: true}).hintedAdvance(); !ok || advance != 0 {
		t.Errorf("an advance of 27/64 pixel gave %v (%v), want 0", advance, ok)
	}
	if _, ok := (hintedBox{}).hintedAdvance(); ok {
		t.Error("a glyph the font describes wrongly has a hinted advance")
	}
}

// TestHintedInkWithoutLCDSize checks that subpixel text whose font cannot be prepared for LCD at its size is still
// bounded by its glyphs hinted for grayscale, as drawing hints them where LCD is refused.
func TestHintedInkWithoutLCDSize(t *testing.T) {
	const size = 16
	f := loadMigratedTestFont(t, size)
	f.SetHinting(HintingFull)
	f.SetEdging(EdgingSubpixelAntiAlias)
	tf := f.Typeface()
	if tf.load().hintFont() == nil {
		t.Fatal("the test font is not hinted")
	}
	// What a control value program that fails for LCD alone leaves.
	tf.load().hinting.mu.Lock()
	tf.load().hinting.sizes.put(hintKey{ppemBits: math.Float32bits(size), target: tthint.TargetLCD}, nil, maxHintInstances)
	tf.load().hinting.mu.Unlock()
	gid := tf.UnicharToGlyph('H')
	want := classicSize(tf, size, tthint.TargetNormal).measuredBox(gid).rect().Offset(3, 4)
	if ink := HintedInkBounds(f, []uint16{gid}, []geom.Point{{X: 3, Y: 4}}); ink != want || ink.IsEmpty() {
		t.Errorf("ink %v, want the glyph's box hinted for grayscale, %v", ink, want)
	}
}

// TestWrappedFontsAreHinted checks that a TrueType font loaded from a WOFF, or from a face of a dfont, is hinted as the
// sfnt it wraps is, with the same bounds and advances.
func TestWrappedFontsAreHinted(t *testing.T) {
	roboto := readTestFont(t, "Roboto-Regular.ttf")
	measure := func(data []byte, index int, hinting Hinting) (hinted bool, bounds []geom.Rect, widths []float32) {
		t.Helper()
		tf, err := NewTypefaceFromData(data, index)
		if err != nil {
			t.Fatal(err)
		}
		f := NewFont(tf, 13, 1, 0)
		f.SetHinting(hinting)
		glyphs := make([]uint16, 0, len("Hamburg"))
		for _, r := range "Hamburg" {
			glyphs = append(glyphs, tf.UnicharToGlyph(r))
		}
		bounds = make([]geom.Rect, len(glyphs))
		widths = make([]float32, len(glyphs))
		f.GlyphBounds(glyphs, bounds)
		f.GlyphWidths(glyphs, widths)
		return HintsOutlines(f), bounds, widths
	}
	hinted, wantBounds, wantWidths := measure(roboto, 0, HintingFull)
	_, unhintedBounds, unhintedWidths := measure(roboto, 0, HintingNormal)
	if !hinted || (slices.Equal(wantBounds, unhintedBounds) && slices.Equal(wantWidths, unhintedWidths)) {
		t.Fatal("hinting does not change the test glyphs, so nothing is tested")
	}
	for _, tc := range []struct {
		name  string
		data  []byte
		index int
	}{
		{"WOFF", woffWrap(t, roboto), 0},
		{"dfont", dfontWrap(t, readTestFont(t, "DejaVuSans.subset.ttf"), roboto), 1},
	} {
		wrappedHinted, bounds, widths := measure(tc.data, tc.index, HintingFull)
		if !wrappedHinted || !slices.Equal(bounds, wantBounds) || !slices.Equal(widths, wantWidths) {
			t.Errorf("%s: hinted %v, bounds %v, widths %v; want hinted, %v, %v", tc.name, wrappedHinted, bounds, widths,
				wantBounds, wantWidths)
		}
	}
}

// TestUnitsPerEmOutOfRangeIsNotHinted checks that a font whose head table gives units per em outside 16 to 16384 is
// not hinted: the typeface takes 1000 in their place for everything else it reports, and the hinter would scale by the
// table's value.
func TestUnitsPerEmOutOfRangeIsNotHinted(t *testing.T) {
	roboto := readTestFont(t, "Roboto-Regular.ttf")
	for _, unitsPerEm := range []uint16{8, 15, 16, 2048, 16384, 16385, 20000} {
		head := bytes.Clone(rawSfntTable(t, roboto, "head"))
		binary.BigEndian.PutUint16(head[18:], unitsPerEm)
		tf, err := NewTypefaceFromData(sfntWithTables(t, roboto, map[string][]byte{"head": head}), 0)
		if err != nil {
			t.Fatal(err)
		}
		if hinted, want := tf.load().hintFont() != nil, unitsPerEm >= 16 && unitsPerEm <= 16384; hinted != want {
			t.Errorf("units per em %d: hinted %v, want %v", unitsPerEm, hinted, want)
		}
	}
}

// targetTestTypeface returns testdata's hinted.ttf, whose 'A' is hinted to control value 0 and whose 'B' is so only for
// grayscale, with prep as its control value program.
func targetTestTypeface(t *testing.T, prep []byte) *Typeface {
	t.Helper()
	data := readTestFont(t, "hinted.ttf")
	if prep != nil {
		data = sfntWithTables(t, data, map[string][]byte{"prep": prep})
	}
	tf, err := NewTypefaceFromData(data, 0)
	if err != nil {
		t.Fatal(err)
	}
	if tf.load().hintFont() == nil {
		t.Fatal("the test font is not hinted")
	}
	return tf
}

// targetTestFont returns a subpixel font of tf at size, hinted.
func targetTestFont(tf *Typeface, size float32) *Font {
	f := NewFont(tf, size, 1, 0)
	f.SetHinting(HintingFull)
	f.SetEdging(EdgingSubpixelAntiAlias)
	return f
}

// classicSize returns tf prepared for hinting at size for target in HintingStyleClassic, a new Font's style.
func classicSize(tf *Typeface, size float32, target tthint.Target) *hintedSize {
	return tf.load().hintedSize(size, target, tthint.ClearTypeClassic)
}

// preparedFor reports whether the typeface's cache holds a size prepared for target.
func preparedFor(tf *Typeface, size float32, target tthint.Target) bool {
	key := hintKey{ppemBits: math.Float32bits(size), target: target}
	tf.load().hinting.mu.Lock()
	defer tf.load().hinting.mu.Unlock()
	_, current := tf.load().hinting.sizes.current[key]
	_, previous := tf.load().hinting.sizes.previous[key]
	return current || previous
}

// containsRect reports whether outer holds inner.
func containsRect(outer, inner geom.Rect) bool {
	return inner.Left >= outer.Left && inner.Top >= outer.Top && inner.Right <= outer.Right && inner.Bottom <= outer.Bottom
}

// TestHintedInkForOtherTargets checks that the ink of subpixel text covers its glyphs hinted for vertical LCD and for
// grayscale, where they ask about the target, and that sizes for those targets are prepared only for glyphs that ask,
// once per glyph.
func TestHintedInkForOtherTargets(t *testing.T) {
	const size = 20
	at := []geom.Point{{X: 3, Y: 4}}
	t.Run("vertical", func(t *testing.T) {
		// PUSHW 256; GETINFO; IF; PUSHW 0 1500; WCVTF; EIF: control value 0 moves from 900 units up to 1500 for
		// vertical LCD alone.
		tf := targetTestTypeface(t, []byte{0xB8, 0x01, 0x00, 0x88, 0x58, 0xB9, 0, 0, 0x05, 0xDC, 0x70, 0x59})
		f := targetTestFont(tf, size)
		gid := tf.UnicharToGlyph('A')
		lcd := classicSize(tf, size, tthint.TargetLCD).measuredBox(gid).rect().Offset(3, 4)
		vertical := classicSize(tf, size, tthint.TargetVerticalLCD).measuredBox(gid).rect().Offset(3, 4)
		if vertical.Top >= lcd.Top {
			t.Fatalf("hinted for vertical LCD %v, for LCD %v: nothing is tested", vertical, lcd)
		}
		if ink := HintedInkBounds(f, []uint16{gid}, at); !containsRect(ink, vertical) || !containsRect(ink, lcd) {
			t.Errorf("ink %v, want it to hold %v for LCD and %v for vertical LCD", ink, lcd, vertical)
		}
	})
	t.Run("grayscale fails", func(t *testing.T) {
		// PUSHW 4096; GETINFO; IF; PUSHB 7; CALL; EIF; PUSHB 0 100; WCVTF: setup fails for grayscale, calling a function
		// nobody defined, and control value 0 moves down to 100 units, below the top of 'A', for the other targets.
		tf := targetTestTypeface(t, []byte{0xB8, 0x10, 0x00, 0x88, 0x58, 0xB0, 7, 0x2B, 0x59, 0xB1, 0, 100, 0x70})
		f := targetTestFont(tf, size)
		gid := tf.UnicharToGlyph('A')
		if classicSize(tf, size, tthint.TargetNormal) != nil || classicSize(tf, size, tthint.TargetLCD) == nil {
			t.Fatal("the font does not fail for grayscale alone")
		}
		st, _ := makeCanonicalized(f, nil)
		unhinted := st.designBounds(gid).Offset(3, 4)
		if ink := HintedInkBounds(f, []uint16{gid}, at); !containsRect(ink, unhinted) {
			t.Errorf("ink %v, want it to hold the unhinted glyph %v, as drawn for grayscale", ink, unhinted)
		}
	})
	t.Run("only where asked", func(t *testing.T) {
		tf := targetTestTypeface(t, nil)
		f := targetTestFont(tf, size)
		a, b := tf.UnicharToGlyph('A'), tf.UnicharToGlyph('B')
		HintedInkBounds(f, []uint16{a}, at)
		if preparedFor(tf, size, tthint.TargetNormal) || preparedFor(tf, size, tthint.TargetVerticalLCD) {
			t.Error("another target was prepared for a glyph that asks about none")
		}
		ink := HintedInkBounds(f, []uint16{b}, at)
		if !preparedFor(tf, size, tthint.TargetNormal) || preparedFor(tf, size, tthint.TargetVerticalLCD) {
			t.Error("a glyph that asks about grayscale did not prepare grayscale alone")
		}
		if gray := classicSize(tf, size, tthint.TargetNormal).measuredBox(b).rect().Offset(3, 4); !containsRect(ink, gray) {
			t.Errorf("ink %v, want it to hold %v for grayscale", ink, gray)
		}
		tf.load().hinting.mu.Lock()
		delete(tf.load().hinting.sizes.current, hintKey{ppemBits: math.Float32bits(size), target: tthint.TargetNormal})
		delete(tf.load().hinting.sizes.previous, hintKey{ppemBits: math.Float32bits(size), target: tthint.TargetNormal})
		tf.load().hinting.mu.Unlock()
		if again := HintedInkBounds(f, []uint16{b}, at); again != ink || preparedFor(tf, size, tthint.TargetNormal) {
			t.Errorf("measuring again gave %v (want %v) and prepared grayscale again: %v", again, ink,
				preparedFor(tf, size, tthint.TargetNormal))
		}
	})
}

// TestGlyphBoundsHoldGrayscale checks that the measured bounds of a glyph of subpixel text, filled or stroked, hold it
// hinted for grayscale too, where it asks about the target, as drawing hints it wherever LCD is refused, and that they
// leave vertical LCD unprepared.
func TestGlyphBoundsHoldGrayscale(t *testing.T) {
	const size = 20
	t.Run("grayscale", func(t *testing.T) {
		tf := targetTestTypeface(t, nil)
		f := targetTestFont(tf, size)
		gid := tf.UnicharToGlyph('B')
		lcd := classicSize(tf, size, tthint.TargetLCD).measuredBox(gid).rect()
		gray := classicSize(tf, size, tthint.TargetNormal).measuredBox(gid).rect()
		if containsRect(lcd, gray) {
			t.Fatalf("hinted for grayscale %v, for LCD %v: nothing is tested", gray, lcd)
		}
		paint := &stroke.PaintSpec{Style: stroke.PaintStyleStroke, Width: 1, MiterLimit: 4}
		// The same glyph stroked as grayscale text measures it, hinted for grayscale alone.
		grayscale := targetTestFont(tf, size)
		grayscale.SetEdging(EdgingAntiAlias)
		text := []byte{byte(gid), byte(gid >> 8)}
		var stroked geom.Rect
		grayscale.MeasureText(text, TextEncodingGlyphID, &stroked, paint)
		var bounds, withPaint [1]geom.Rect
		f.GlyphBounds([]uint16{gid}, bounds[:])
		GlyphBoundsWithPaint(f, []uint16{gid}, paint, withPaint[:])
		var measured, measuredStroked geom.Rect
		f.MeasureText(text, TextEncodingGlyphID, &measured, nil)
		f.MeasureText(text, TextEncodingGlyphID, &measuredStroked, paint)
		for name, r := range map[string]geom.Rect{"GlyphBounds": bounds[0], "MeasureText": measured} {
			if !containsRect(r, gray) || !containsRect(r, lcd) {
				t.Errorf("%s gave %v, want it to hold %v for LCD and %v for grayscale", name, r, lcd, gray)
			}
		}
		for name, r := range map[string]geom.Rect{"GlyphBoundsWithPaint": withPaint[0], "stroked MeasureText": measuredStroked} {
			if !containsRect(r, stroked) {
				t.Errorf("%s gave %v, want it to hold %v, stroked as hinted for grayscale", name, r, stroked)
			}
		}
	})
	t.Run("vertical phantom point", func(t *testing.T) {
		// 'A' shifts point 1 by the x of point 5, the top vertical phantom point, which FreeType places half the
		// advance across for grayscale and at zero for LCD (PUSHB 1 5; GC[0]; SHPIX), and the prep leaves backward
		// compatibility so the shift is kept (PUSHB 4 3; INSTCTRL). Neither asks GETINFO anything.
		data := readTestFont(t, "hinted.ttf")
		move := []byte{0x00, 0xB1, 2, 0, 0x3E}
		if !bytes.Contains(data, move) {
			t.Fatal("the program of 'A' is not in hinted.ttf")
		}
		data = bytes.Replace(data, move, []byte{0xB1, 1, 5, 0x46, 0x38}, 1)
		data = sfntWithTables(t, data, map[string][]byte{"prep": {0xB1, 4, 3, 0x8E}})
		tf, err := NewTypefaceFromData(data, 0)
		if err != nil {
			t.Fatal(err)
		}
		f := targetTestFont(tf, size)
		gid := tf.UnicharToGlyph('A')
		lcd := classicSize(tf, size, tthint.TargetLCD).measuredBox(gid).rect()
		gray := classicSize(tf, size, tthint.TargetNormal).measuredBox(gid).rect()
		if containsRect(lcd, gray) {
			t.Fatalf("hinted for grayscale %v, for LCD %v: nothing is tested", gray, lcd)
		}
		var bounds [1]geom.Rect
		f.GlyphBounds([]uint16{gid}, bounds[:])
		var measured geom.Rect
		f.MeasureText([]byte{byte(gid), byte(gid >> 8)}, TextEncodingGlyphID, &measured, nil)
		ink := HintedInkBounds(f, []uint16{gid}, []geom.Point{{}})
		for name, r := range map[string]geom.Rect{"GlyphBounds": bounds[0], "MeasureText": measured, "HintedInkBounds": ink} {
			if !containsRect(r, gray) || !containsRect(r, lcd) {
				t.Errorf("%s gave %v, want it to hold %v for LCD and %v for grayscale", name, r, lcd, gray)
			}
		}
	})
	t.Run("not vertical", func(t *testing.T) {
		// The vertical subtest of TestHintedInkForOtherTargets: control value 0 moves for vertical LCD alone.
		tf := targetTestTypeface(t, []byte{0xB8, 0x01, 0x00, 0x88, 0x58, 0xB9, 0, 0, 0x05, 0xDC, 0x70, 0x59})
		f := targetTestFont(tf, size)
		var bounds [1]geom.Rect
		f.GlyphBounds([]uint16{tf.UnicharToGlyph('A')}, bounds[:])
		if preparedFor(tf, size, tthint.TargetVerticalLCD) {
			t.Error("measuring a glyph prepared vertical LCD")
		}
	})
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
		tf.load().hinting.mu.Lock()
		tf.load().hinting.sizes.current, tf.load().hinting.sizes.previous, tf.load().hinting.sizes.weight = nil, nil, 0
		tf.load().hinting.mu.Unlock()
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

// TestFontHintingStyle checks that a font's hinting style reaches the interpreter, for drawing and measuring alike,
// and enters the strike key only where the font is hinted. Roboto, its gasp table made to turn grid fitting off
// through 12 ppem, is hinted at 10 pixels under HintingStyleClassic alone.
func TestFontHintingStyle(t *testing.T) {
	data := sfntWithTables(t, readTestFont(t, "Roboto-Regular.ttf"),
		map[string][]byte{"gasp": {0, 1, 0, 2, 0, 12, 0, 2, 0xFF, 0xFF, 0, 15}})
	tf, err := NewTypefaceFromData(data, 0)
	if err != nil {
		t.Fatal(err)
	}
	identity := geom.IdentityMatrix()
	f := NewFont(tf, 10, 1, 0)
	unhinted, _ := MakeRecAndEffects(f, nil, &identity, nil)
	f.SetHintingStyle(HintingStyleClearType)
	if rec, _ := MakeRecAndEffects(f, nil, &identity, nil); rec != unhinted {
		t.Error("the style changed the strike key of text that is not hinted")
	}
	f.SetHinting(HintingFull)
	var recs [2]ScalerRec
	for i, c := range []struct {
		style  HintingStyle
		hinted bool
	}{{HintingStyleClassic, true}, {HintingStyleClearType, false}} {
		f.SetHintingStyle(c.style)
		rec, effects := MakeRecAndEffects(f, nil, &identity, nil)
		recs[i] = rec
		drawing := NewScalerContext(tf, rec, effects).hinter()
		if drawing == nil {
			t.Fatalf("style %d: not hinted", c.style)
		}
		if got := drawing.instance.IsHinted(); got != c.hinted {
			t.Errorf("style %d: glyphs grid fit %v, want %v", c.style, got, c.hinted)
		}
		if st, _ := makeCanonicalized(f, nil); st.hintedSize() != drawing {
			t.Errorf("style %d: measuring hints with another prepared size than drawing", c.style)
		}
	}
	if recs[0] == recs[1] {
		t.Error("the two styles share a strike key")
	}
}

// TestMeasuringHintsForTheTargetDrawingUses checks that measuring hints subpixel text for the target drawing on an LCD
// device does: LCD while the text is small enough for it, grayscale above the size drawing refuses LCD at.
func TestMeasuringHintsForTheTargetDrawingUses(t *testing.T) {
	identity := geom.IdentityMatrix()
	for _, size := range []float32{16, maxSizeForLCDText, maxSizeForLCDText + 16} {
		f := loadMigratedTestFont(t, size)
		f.SetHinting(HintingFull)
		f.SetEdging(EdgingSubpixelAntiAlias)
		rec, effects := MakeRecAndEffects(f, nil, &identity, &DeviceProps{PixelGeometry: PixelGeometryRGBH})
		drawing := NewScalerContext(f.Typeface(), rec, effects).hinter()
		st, _ := makeCanonicalized(f, nil)
		if measuring := st.hintedSize(); drawing == nil || measuring != drawing {
			t.Errorf("size %v: measuring hints with target %v, not the one drawing uses", size, st.hintTarget)
		}
	}
}

// TestHintedAdvancesFollowTheGlyphsLane checks that a typeface with color or bitmap glyphs still gives the glyphs drawn
// through the outline lane their hinted advances, when drawing and when measuring: the lane is decided per glyph.
func TestHintedAdvancesFollowTheGlyphsLane(t *testing.T) {
	identity := geom.IdentityMatrix()
	f := loadMigratedTestFont(t, 12.5)
	f.SetHinting(HintingFull)
	tf := f.Typeface()
	// The test font has neither color nor bitmap glyphs, so every glyph stays on the outline lane.
	tf.load().hasCOLR, tf.load().hasBitmaps = true, true
	gid := tf.UnicharToGlyph('m')
	// Fitted for 13 pixels, as the font asks for whole sizes.
	want := float32(math.Round(float64(tf.load().faceHAdvance(opentype.GID(gid)) / float32(tf.load().upem) * 13)))
	rec, effects := MakeRecAndEffects(f, nil, &identity, nil)
	strike := NewStrikeCache().FindOrCreateStrike(&StrikeSpec{Typeface: tf, Rec: rec, Effects: effects})
	var width [1]float32
	f.GlyphWidths([]uint16{gid}, width[:])
	if drawn := strike.Metrics([]uint16{gid}, nil)[0].AdvanceX; drawn != want || width[0] != want {
		t.Errorf("'m': drawn %v, measured %v, want the hinted %v", drawn, width[0], want)
	}
	// Learning the lane takes drawing's metrics, so it is learned once per glyph and size.
	st, _ := makeCanonicalized(f, nil)
	key := glyphKey{size: st.hintedSize().key, gid: gid}
	if outline, ok := tf.load().hinting.shard(key).outlineLane.get(key, perShardLimit); !ok || !outline {
		t.Errorf("'m': lane remembered %v (%v), want the outline lane remembered", outline, ok)
	}
}

// TestStyledMeasuringPreparesOneTarget checks that measuring styled subpixel text prepares the size for the target
// measuring hints with alone.
func TestStyledMeasuringPreparesOneTarget(t *testing.T) {
	const size = 12.25
	f := loadMigratedTestFont(t, size)
	f.SetEdging(EdgingSubpixelAntiAlias)
	f.SetHinting(HintingFull)
	spec := &stroke.PaintSpec{Style: stroke.PaintStyleStroke, Width: 1, MiterLimit: 4}
	var bounds [1]geom.Rect
	GlyphBoundsWithPaint(f, []uint16{f.Typeface().UnicharToGlyph('m')}, spec, bounds[:])
	h := &f.Typeface().load().hinting
	h.mu.Lock()
	defer h.mu.Unlock()
	for target, want := range map[tthint.Target]bool{tthint.TargetLCD: true, tthint.TargetNormal: false} {
		if _, ok := h.sizes.get(hintKey{ppemBits: math.Float32bits(size), target: target}, maxHintInstances); ok != want {
			t.Errorf("target %v prepared: %v, want %v", target, ok, want)
		}
	}
}

// TestStyledSubpixelBoundsCoverTheFilterFringe checks that styled subpixel text is measured as drawing bounds it:
// drawn from its path through the LCD filter, which spills coverage a pixel past the path, so a stroked glyph's mask
// must lie within the bounds measured for it, hinted or not.
func TestStyledSubpixelBoundsCoverTheFilterFringe(t *testing.T) {
	identity := geom.IdentityMatrix()
	paint := &ScalerPaint{Style: stroke.PaintStyleStroke, Width: 1.3, MiterLimit: 4, Color: colorcore.Black}
	spec := &stroke.PaintSpec{Style: stroke.PaintStyleStroke, Width: 1.3, MiterLimit: 4}
	for _, hinting := range []Hinting{HintingNormal, HintingFull} {
		for _, size := range []float32{12, 20} {
			f := loadMigratedTestFont(t, size)
			f.SetEdging(EdgingSubpixelAntiAlias)
			f.SetHinting(hinting)
			rec, effects := MakeRecAndEffects(f, paint, &identity, nil)
			strike := NewStrikeCache().FindOrCreateStrike(&StrikeSpec{Typeface: f.Typeface(), Rec: rec, Effects: effects})
			checked := 0
			for gid := range uint16(f.Typeface().load().nGlyphs) {
				g := strike.PrepareImage(PackGlyphID(gid))
				if g == nil || g.IsEmpty() {
					continue
				}
				var measured [1]geom.Rect
				GlyphBoundsWithPaint(f, []uint16{gid}, spec, measured[:])
				ink := geom.RectLTRB(float32(g.Left), float32(g.Top), float32(g.Left+g.Width), float32(g.Top+g.Height))
				if b := measured[0]; ink.Left < b.Left || ink.Top < b.Top || ink.Right > b.Right || ink.Bottom > b.Bottom {
					t.Errorf("hinting %v, size %v, glyph %d: mask %v outside the measured bounds %v", hinting, size, gid,
						ink, b)
				}
				checked++
			}
			if checked < 100 {
				t.Errorf("hinting %v, size %v: only %d glyphs drawn", hinting, size, checked)
			}
		}
	}
}
