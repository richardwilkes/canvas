// Copyright (c) 2026 by Richard A. Wilkes. All rights reserved.
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, version 2.0. If a copy of the MPL was not distributed with
// this file, You can obtain one at http://mozilla.org/MPL/2.0/.
//
// This Source Code Form is "Incompatible With Secondary Licenses", as
// defined by the Mozilla Public License, version 2.0.

// The measuring slice for the no-device strike: per-glyph advances and bounds and the font-wide metrics, computed from
// the sfnt tables (via go-text/typesetting) instead of a platform scaler. The rules that govern the observable
// quantization:
//
//   - makeCanonicalized decides whether the strike measures at the requested size or at the canonical path size
//     (canonicalTextSizeForPaths = 64) with a strike→source scale, dropping the paint in the canonical case.
//   - Advances are linear: the design-space advance mapped through the text matrix. The exception is HintingFull
//     without linear metrics, where a hinted glyph's advance is the hinter's, rounded to a whole pixel (hintedBox), the
//     same advance its strike draws with.
//   - Fill bounds come from the glyph extents (the outline control box) mapped through the text matrix and rounded out
//     (saturateBounds) — except for the color and bitmap-strike lanes, whose extent the control box does not describe:
//     those come from the drawing strike itself (laneGlyph), the same source SkFont::measureText routes through. So do
//     the unhinted outline glyphs of such a typeface, which are then measured as drawn even where that is not the
//     outline's control box: a glyph that the bitmap strike for the size lacks takes the extents, which answer from
//     the largest strike where that has the glyph (ScalerContext.generateMetrics).
//     With HintingFull they come from the hinted outline's control box instead (hintedBounds), since that is what is
//     drawn and hinting moves edges off the design extents. Subpixel text joins the ink it has where it is drawn for
//     grayscale, where LCD is refused (hintedBounds).
//   - Styled bounds (stroke and/or path effect) come from the styled outline path's bounds: for the no-device strike
//     the post 2x2 is identity, so the style applies directly in text-matrix space.
//   - Glyphs whose bounds are empty in either dimension are zeroed.
//
// Font-wide metrics follow FreeType's sfnt table recipe for scalable outline fonts (see fontMetrics).

package font

import (
	"math"
	"slices"

	"github.com/go-text/typesetting/font/opentype"

	tsfont "github.com/go-text/typesetting/font"

	"github.com/richardwilkes/canvas/font/internal/tthint"
	"github.com/richardwilkes/canvas/geom"
	"github.com/richardwilkes/canvas/path"
	"github.com/richardwilkes/canvas/stroke"
)

// canonicalTextSizeForPaths is the fixed strike size used when text is measured/drawn as paths.
const canonicalTextSizeForPaths = 64

// strike is the measuring state after canonicalization: a typeface at a text matrix, with the optional stroke style
// baked in.
type strike struct {
	pathEffect    stroke.PathEffect
	typeface      *Typeface   // nil for a strike made for nothing but its fontMetrics
	t             *faceData   // typeface's parsed font
	lanes         *Strike     // the color/bitmap-lane bounds source, looked up on first use by laneGlyph
	hinter        *hintedSize // the prepared size, once looked up (hintedSize)
	size          float32
	scaleX        float32
	skewX         float32
	frameWidth    float32 // >= 0 when stroking; -1 for fill
	miterLimit    float32
	cap           stroke.Cap
	join          stroke.Join
	hintTarget    tthint.Target    // the rendering the font's edging asks hinting for, when hinted
	clearType     tthint.ClearType // the behaviors of the font's hinting style, when hinted
	hinterKnown   bool
	strokeAndFill bool
	lcdFiltered   bool // styled glyphs are drawn through the LCD filter, which spills a pixel past the path
	hinted        bool // HintingFull was asked for, so fill bounds follow the hinted outline where there is one
	linearMetrics bool // advances stay linear even where the glyph is hinted
}

// makeCanonicalized returns the strike to measure with and the strike→source scale to apply to the results.
func makeCanonicalized(f *Font, paint *stroke.PaintSpec) (st strike, strikeToSourceScale float32) {
	st = strike{typeface: f.typeface, t: f.typeface.load(), size: f.size, scaleX: f.scaleX, skewX: f.skewX, frameWidth: -1}
	strikeToSourceScale = 1
	if shouldDrawAsPath(paint, f) {
		// Measure at the canonical size and scale back; the paint is reset.
		strikeToSourceScale = f.size / canonicalTextSizeForPaths
		st.size = canonicalTextSizeForPaths
		return st, strikeToSourceScale
	}
	if paint != nil && paint.Style != stroke.PaintStyleFill && paint.Width >= 0 {
		st.frameWidth = paint.Width
		st.miterLimit = paint.MiterLimit
		st.join = paint.Join
		st.cap = paint.Cap
		st.strokeAndFill = paint.Style == stroke.PaintStyleStrokeAndFill
	}
	if paint != nil {
		st.pathEffect = paint.PathEffect
	}
	if st.frameWidth >= 0 || st.pathEffect != nil {
		// Subpixel text is drawn through the LCD filter, styled glyphs from their path (generateMetricsFromPath), as an
		// LCD mask or, where LCD is refused, an A8 one (MakeRecAndEffects, recFlagGenA8FromLCD), so whatever the device.
		// On a vertically striped display the filter spills vertically instead, which measuring cannot know.
		st.lcdFiltered = f.edging == EdgingSubpixelAntiAlias
	}
	st.setHinting(f)
	return st, strikeToSourceScale
}

// setHinting records what the font asks of hinting, for a strike at the font's own size. The target is the one drawing
// picks at that size on an LCD device: subpixel edging hints for LCD unless the text is too big for it, a gate drawing
// applies whatever the device (MakeRecAndEffects) and which is asked here through the same function. What measuring
// cannot know is the device, so subpixel text is measured as hinted for LCD with horizontal stripes, joined by the ink
// of the glyphs that are hinted elsewhere where LCD is refused for them (no device, unknown pixel geometry,
// device-independent fonts); a glyph's ink on a vertically striped display joins run bounds alone (hintedBounds).
func (st *strike) setHinting(f *Font) {
	if f.hinting != HintingFull {
		return
	}
	st.hinted = true
	st.linearMetrics = f.flags&flagLinearMetrics != 0
	st.clearType = f.hintingStyle.clearType()
	st.hintTarget = tthint.TargetNormal
	if f.edging == EdgingSubpixelAntiAlias && !tooBigForLCD(&ScalerRec{TextSize: st.size}, false) {
		st.hintTarget = tthint.TargetLCD
	}
}

// shouldDrawAsPath reports whether the font/paint combination should be measured/drawn as a path rather than through
// the glyph cache, assuming the identity view matrix.
func shouldDrawAsPath(paint *stroke.PaintSpec, f *Font) bool {
	// Hairline glyphs are fast enough, so we don't need to cache them.
	if paint != nil && paint.Style == stroke.PaintStyleStroke && paint.Width == 0 {
		return true
	}
	// We have a self-imposed maximum, just to limit memory usage.
	const maxSizeSquared = 256 * 256
	// Text matrix: [size*scaleX, size*skewX; 0, size].
	scaleX := f.size * f.scaleX
	skewX := f.size * f.skewX
	return scaleX*scaleX > maxSizeSquared || skewX*skewX+f.size*f.size > maxSizeSquared
}

// nearlyZero is the tolerance used to treat a small scalar as effectively zero (1/4096).
const nearlyZero = 1.0 / 4096

// degenerate is the singular-matrix gate: when either scale of the rotation-free text matrix is nearly zero (or
// non-finite), glyph advances and bounds collapse to zero while the strike scale falls back to 1 (so font metrics come
// out at size 1).
func (st *strike) degenerate() bool {
	sx := float64(st.size) * float64(st.scaleX)
	sy := float64(st.size)
	kx := float64(st.size) * float64(st.skewX)
	finite := !math.IsNaN(sx) && !math.IsInf(sx, 0) && !math.IsNaN(sy) && !math.IsInf(sy, 0) &&
		!math.IsNaN(kx) && !math.IsInf(kx, 0)
	return !finite || math.Abs(sx) <= nearlyZero || math.Abs(sy) <= nearlyZero
}

// mapDesign maps a design-space point (font units, y up) through the text matrix into device space (y down).
func (st *strike) mapDesign(x, y float32) geom.Point {
	upem := float32(st.t.upem)
	px := x / upem
	py := -y / upem
	return geom.Pt(st.size*st.scaleX*px+st.size*st.skewX*py, st.size*py)
}

// glyphAdvance returns the x-advance of gid in strike space: the design advance through the text matrix, or under
// HintingFull without linear metrics the hinter's whole-pixel advance for a glyph drawn through the outline lane.
func (st *strike) glyphAdvance(gid uint16) float32 {
	t := st.t
	if t.face == nil || t.upem <= 0 || int(gid) >= t.nGlyphs || st.degenerate() {
		return 0
	}
	if !st.linearMetrics {
		if size := st.hintedSize(); size != nil && st.drawnAsOutline(size, gid) {
			if hinted, use := size.measuredBox(gid).hintedAdvance(); use {
				return hinted
			}
		}
	}
	adv := t.faceHAdvance(opentype.GID(gid))
	return adv / float32(t.upem) * st.size * st.scaleX
}

// laneGlyph returns gid's glyph from the cached drawing strike (looked up on first use) over this strike's own
// configuration: the same text matrix, no post 2x2 — the no-device strike has none — and no style, since the lanes it
// is consulted for take their bounds from their own tables rather than from a path. Its single matrix is therefore
// exactly the matrix mapDesign applies. Going through the strike cache, as Skia measures through its strikes, keeps a
// glyph's lane and bounds across measurements instead of running the scaler again for every glyph of every one.
func (st *strike) laneGlyph(gid uint16) *Glyph {
	if st.lanes == nil {
		spec := StrikeSpec{Typeface: st.typeface, Rec: st.laneRec()}
		st.lanes = spec.FindOrCreateStrike()
	}
	var one [1]*Glyph
	return st.lanes.Metrics([]uint16{gid}, one[:0])[0]
}

// laneRec is the scaler rec of the strike laneGlyph consults.
func (st *strike) laneRec() ScalerRec {
	return ScalerRec{
		TypefaceID: st.typeface.UniqueID(),
		TextSize:   st.size,
		PreScaleX:  st.scaleX,
		PreSkewX:   st.skewX,
		Post2x2:    [4]float32{1, 0, 0, 1},
		FrameWidth: -1,
	}
}

// glyphBounds returns the integer-aligned glyph bounds in strike space (the strike's glyph rect): rounded out, zeroed
// when either dimension is empty.
func (st *strike) glyphBounds(gid uint16) geom.Rect {
	t := st.t
	if t.face == nil || t.upem <= 0 || int(gid) >= t.nGlyphs || st.degenerate() {
		return geom.Rect{}
	}
	// The color and bitmap-strike lanes draw well outside the base outline's control box — a COLRv0 layer union, a
	// COLRv1 clip box or paint-graph traversal, a bitmap strike's quad — so they measure through the drawing scaler
	// instead, or a caller sizing a surface from MeasureText would clip the emoji it asked about. The check comes
	// before the styled lane because makeGlyph orders it that way too: those lanes set neverRequestPath, so the stroke
	// and path effect never reach the glyph they draw either.
	//
	// A Glyph's rect is clamped to int16 edges, as Skia's SkGlyph is, which measuring never did; where the clamp may
	// have cut the rect, the bounds are measured again without it.
	var lane *Glyph
	if t.hasCOLR || t.hasBitmaps {
		if lane = st.laneGlyph(gid); lane.scalerBits != scalerBitsNone {
			if mayBeClamped(lane) {
				mx := NewScalerContext(st.typeface, st.laneRec(), ScalerEffects{}).generateMetrics(PackGlyphID(gid))
				return saturateBounds(mx.bounds)
			}
			return glyphRect(lane)
		}
	}
	if st.frameWidth >= 0 || st.pathEffect != nil {
		return st.styledGlyphBounds(gid)
	}
	r, hinted, grayscale := st.hintedBounds(gid)
	if !hinted {
		if lane != nil && !mayBeClamped(lane) {
			// The drawing strike measured the unhinted glyph through the same matrix, and keeps it. For a typeface with
			// bitmap strikes that is not always designBounds' box: a glyph the strike for the size lacks takes the
			// extents, which answer from the largest strike where that has the glyph, as drawing does.
			r = glyphRect(lane)
		} else {
			r = st.designBounds(gid)
		}
	}
	r.Join(grayscale)
	return saturateBounds(r)
}

// glyphRect returns g's bounds, empty if they are empty in either dimension.
func glyphRect(g *Glyph) geom.Rect {
	if g.IsEmpty() {
		return geom.Rect{}
	}
	return g.Rect()
}

// mayBeClamped reports whether g's rect reaches the int16 range its edges are clamped to (saturateGlyphBounds), so
// that the bounds it was made from may have reached past it.
func mayBeClamped(g *Glyph) bool {
	return g.Left <= math.MinInt16 || g.Top <= math.MinInt16 ||
		g.Left+g.Width >= math.MaxInt16 || g.Top+g.Height >= math.MaxInt16
}

// designBounds returns the control box of gid's unhinted outline through the text matrix, in strike space: empty if it
// has none. For a typeface with bitmap strikes the box comes from the outline itself, since the extents lookup answers
// from the largest strike first, whichever lane draws the glyph (outlineControlBox).
func (st *strike) designBounds(gid uint16) geom.Rect {
	var ext tsfont.GlyphExtents
	var ok bool
	if st.t.hasBitmaps {
		ext, ok = outlineControlBox(st.t, gid)
	} else {
		ext, ok = st.t.faceGlyphExtents(opentype.GID(gid))
	}
	if !ok || (ext.Width == 0 && ext.Height == 0) {
		return geom.Rect{}
	}
	// Map the extents quad through the text matrix and take the bounding box. Extents follow the HarfBuzz convention
	// (y-up): YBearing is the top, Width is positive, Height is negative, so the bottom edge is YBearing+Height and the
	// right edge XBearing+Width.
	p0 := st.mapDesign(ext.XBearing, ext.YBearing)
	p1 := st.mapDesign(ext.XBearing+ext.Width, ext.YBearing)
	p2 := st.mapDesign(ext.XBearing, ext.YBearing+ext.Height)
	p3 := st.mapDesign(ext.XBearing+ext.Width, ext.YBearing+ext.Height)
	return geom.RectLTRB(
		min(p0.X, p1.X, p2.X, p3.X),
		min(p0.Y, p1.Y, p2.Y, p3.Y),
		max(p0.X, p1.X, p2.X, p3.X),
		max(p0.Y, p1.Y, p2.Y, p3.Y),
	)
}

// drawnAsOutline reports whether gid is drawn through the outline lane, the only one that is hinted, rather than a
// color or bitmap-strike one, at the size the strike hints at. Drawing decides (generateMetrics), and it is asked only
// for a typeface that has glyphs of those kinds at all, and once per glyph and size.
func (st *strike) drawnAsOutline(size *hintedSize, gid uint16) bool {
	if !st.t.hasCOLR && !st.t.hasBitmaps {
		return true
	}
	return size.drawnAsOutline(gid, func() bool {
		return st.laneGlyph(gid).scalerBits == scalerBitsNone
	})
}

// otherTargets are the targets subpixel text measured for LCD may be drawn for instead, with the question about the
// target that tells each from LCD (tthint.TargetQueries): grayscale wherever LCD is refused (a layer, a surface without
// LCD geometry), and vertical LCD on a vertically striped display. A set of them is a mask of their indexes.
var otherTargets = [...]struct {
	target tthint.Target
	query  tthint.TargetQueries
}{
	{tthint.TargetNormal, tthint.QueriedGrayscaleClearType},
	{tthint.TargetVerticalLCD, tthint.QueriedVerticalLCD},
}

// Sets of otherTargets.
const (
	grayscaleTarget uint8 = 1 << 0
	allOtherTargets uint8 = 1<<len(otherTargets) - 1
)

// otherSizes are the sizes prepared for the other targets at a strike's size, each looked up on first need, once.
type otherSizes struct {
	sizes [len(otherTargets)]*hintedSize
	known [len(otherTargets)]bool
}

// get returns the size prepared for otherTargets[j], or nil if the font cannot be hinted for it at the strike's size.
func (o *otherSizes) get(st *strike, j int) *hintedSize {
	if !o.known[j] {
		o.sizes[j], o.known[j] = st.t.hintedSize(st.size, otherTargets[j].target, st.clearType), true
	}
	return o.sizes[j]
}

// hintedInk returns the union of the ink of the glyphs drawn hinted, each offset by its position, in strike space:
// empty if the strike is not one drawing would hint. That is their measured control boxes and, for text measured for
// LCD, wherever else drawing for another target (otherTargets) puts them.
//
// This has a cost Skia does not pay, as its bounds leave that ink out. The first bounds of subpixel text at a size
// prepare up to two more sizes for a font whose setup asks (146 of the 316 hinted faces shipped with Windows ask the
// vertical LCD question, among them Arial, Tahoma, Calibri and Segoe UI, and most of those the grayscale one too) and
// hint each glyph again for each, two to three times the work of measuring for LCD alone, though the extra ink rarely
// differs. Measuring glyphs (hintedBounds) asks for grayscale alone, for about 1.5 times the work. A glyph's ink for
// each target is kept with its LCD box, so later measurements take the one lookup measuring for LCD alone takes.
func (st *strike) hintedInk(glyphs []uint16, positions []geom.Point) geom.Rect {
	if !st.hintable() {
		return geom.Rect{}
	}
	glyphs = glyphs[:min(len(glyphs), len(positions))]
	size := st.hintedSize()
	var others otherSizes
	var ink geom.Rect
	for i, gid := range glyphs {
		if r := st.glyphInk(size, gid, allOtherTargets, &others); !r.IsEmpty() {
			ink.Join(r.Offset(positions[i].X, positions[i].Y))
		}
	}
	return ink
}

// glyphInk returns the ink of gid drawn hinted at size, the strike's own prepared size (nil if the font cannot be
// hinted there), in strike space: its measured control box and, for text measured for LCD, wherever drawing for the
// other targets in mask puts it. A font that cannot be hinted for LCD at the size is measured unhinted, as it is then
// drawn for LCD, and the ink for the other targets joins wherever it can be hinted for them, since there is no setup to
// tell whether it asked.
func (st *strike) glyphInk(size *hintedSize, gid uint16, mask uint8, others *otherSizes) (ink geom.Rect) {
	if size != nil {
		if !st.drawnAsOutline(size, gid) {
			return geom.Rect{}
		}
		var box hintedBox
		if st.hintTarget == tthint.TargetLCD {
			box, ink = st.lcdInk(size, gid, mask, others)
		} else {
			box = size.measuredBox(gid)
		}
		if box.hinted {
			ink.Join(box.rect())
		}
		return ink
	}
	if st.hintTarget != tthint.TargetLCD {
		return geom.Rect{}
	}
	for j := range otherTargets {
		if mask&(1<<j) == 0 {
			continue
		}
		if s := others.get(st, j); s != nil && st.drawnAsOutline(s, gid) {
			if box := s.measuredBox(gid); box.hinted {
				ink.Join(box.rect())
			}
		}
	}
	return ink
}

// lcdInk returns gid's control box at size, which is prepared for LCD, and the ink the glyph has where it is drawn for
// those of the other targets in mask whose question its programs or the size's setup asked.
//
// Instructions see the target only through two questions (tthint.TargetQueries), where reading a vertical phantom
// point, which FreeType places by target, counts as asking the grayscale one, so a glyph comes out the same for every
// smooth target unless one was asked; the setup of many shipped fonts asks. For a glyph that asked, the ink for the
// target that answers differently is the glyph hinted for it, or unhinted where the font cannot be hinted for that
// target at the size. The ink for each target is kept with the box, so it is computed once, and the other targets'
// sizes are looked up only then.
func (st *strike) lcdInk(size *hintedSize, gid uint16, mask uint8, others *otherSizes) (hintedBox, geom.Rect) {
	setup := size.instance.Queries()
	return size.inkBoxes(gid, mask, func(box hintedBox, j int) geom.Rect {
		if (setup|box.queries)&otherTargets[j].query == 0 {
			return geom.Rect{}
		}
		s := others.get(st, j)
		if s == nil {
			return st.designBounds(gid)
		}
		if b := s.hintBox(gid); b.hinted {
			return b.rect()
		}
		return geom.Rect{}
	})
}

// hintedBounds returns the control box of gid's hinted outline in strike space, ok false if the glyph is drawn
// unhinted, and, for text measured for LCD, the ink the glyph has where it is drawn for grayscale instead, which can be
// elsewhere; the caller joins it. Drawing hints under the same conditions (hinterFor) and takes its mask bounds from the
// same box, so a caller sizing a layer or a dirty rect from GlyphBounds or MeasureText covers the ink.
//
// This is exact when text is drawn at the size it was measured at, on a surface with horizontal LCD stripes or where
// LCD is refused, which is every surface but a vertically striped display's. Under a scaling device matrix the glyphs
// are hinted for the device size, which a measurement made without a device cannot know; the box is then the hinted
// one for the font's own size, as the unhinted bounds are the design ones. Nor does a measurement know whether the
// stripes are vertical, and the ink for vertical LCD is left out, as joining it would cost the first measurement of the
// many fonts whose setup asks that question a third size, and each glyph a third hinting (hintedInk); run bounds join
// it.
func (st *strike) hintedBounds(gid uint16) (bounds geom.Rect, ok bool, grayscale geom.Rect) {
	size := st.hintedSize()
	if size == nil {
		if st.hintable() && st.hintTarget == tthint.TargetLCD {
			var others otherSizes
			grayscale = st.glyphInk(nil, gid, grayscaleTarget, &others)
		}
		return geom.Rect{}, false, grayscale
	}
	var box hintedBox
	if st.hintTarget == tthint.TargetLCD {
		var others otherSizes
		box, grayscale = st.lcdInk(size, gid, grayscaleTarget, &others)
	} else {
		box = size.measuredBox(gid)
	}
	if !box.hinted {
		return geom.Rect{}, false, grayscale
	}
	return box.rect(), true, grayscale
}

// hintedSize returns the prepared size drawing would hint this strike's glyphs with, or nil if it would not hint them.
// It is looked up once per strike, which lives for one measurement.
func (st *strike) hintedSize() *hintedSize {
	if !st.hinterKnown {
		if st.hintable() {
			st.hinter = st.t.hintedSize(st.size, st.hintTarget, st.clearType)
		}
		st.hinterKnown = true
	}
	return st.hinter
}

// hintable reports whether drawing would hint this strike's glyphs if the typeface could be hinted at its size.
func (st *strike) hintable() bool { return st.hinted && st.scaleX == 1 && st.skewX == 0 }

// styledGlyphBounds computes bounds from the outline in text-matrix space, with any path effect and stroke applied,
// rounded out, and outset as drawing outsets the mask (pathMaskBounds). The outline is the hinted one where drawing
// styles the hinted one. For text measured for LCD the outline hinted for grayscale joins, styled, where it differs,
// as filled bounds join its box (hintedBounds).
func (st *strike) styledGlyphBounds(gid uint16) geom.Rect {
	size := st.hintedSize()
	var hinted *tthint.Outline // the outline hinted for the strike's target, nil if the glyph is drawn unhinted
	var devPath *path.Path
	if size != nil {
		outline, _ := hintOutlinePool.Get().(*tthint.Outline)
		defer hintOutlinePool.Put(outline)
		if size.measuredOutline(gid, outline) {
			hinted, devPath = outline, hintedOutlinePath(outline)
		}
	}
	if devPath == nil {
		devPath = st.glyphPath(gid)
	}
	if devPath == nil {
		return geom.Rect{}
	}
	bounds := st.styledPathBounds(devPath)
	if grayscale := st.grayscalePath(size, hinted, gid); grayscale != nil {
		bounds.Join(st.styledPathBounds(grayscale))
	}
	return saturateBounds(pathMaskBounds(bounds, st.lcdFiltered, false, false))
}

// grayscalePath returns the path drawing styles for gid where LCD is refused, for text measured for LCD, where it is
// not the one measured: nil if the glyph cannot be hinted differently for grayscale, since neither its programs nor
// the size's setup asked, if it is hinted to the same points, or if it is not hinted for grayscale. size is the
// strike's own prepared size, nil if the font cannot be hinted for LCD there, and lcd the glyph hinted at it, nil if it
// is drawn unhinted.
//
// The setup of many shipped fonts asks, though nearly all their glyphs come out the same (all of Arial's at 12 and
// 16px, two thirds at 20px), so whether they do is kept with the glyph's LCD box: a glyph that asks is hinted a second
// time on its first styled measurement, and on later ones only if it differs.
func (st *strike) grayscalePath(size *hintedSize, lcd *tthint.Outline, gid uint16) *path.Path {
	if !st.hintable() || st.hintTarget != tthint.TargetLCD {
		return nil
	}
	if size != nil && (size.instance.Queries()|size.measuredBox(gid).queries)&tthint.QueriedGrayscaleClearType == 0 {
		return nil
	}
	grayscale := st.t.hintedSize(st.size, tthint.TargetNormal, st.clearType)
	if grayscale == nil {
		if lcd == nil {
			return nil // unhinted for both
		}
		return st.glyphPath(gid)
	}
	outline, _ := hintOutlinePool.Get().(*tthint.Outline)
	defer hintOutlinePool.Put(outline)
	ok, hinted := false, false
	hint := func() bool { // hints the glyph for grayscale at most once
		if !hinted {
			ok, hinted = grayscale.measuredOutline(gid, outline), true
		}
		return ok
	}
	if lcd != nil && size.sameForGrayscale(gid, func() bool { return hint() && slices.Equal(lcd.Points, outline.Points) }) {
		return nil
	}
	if !hint() {
		return nil
	}
	return hintedOutlinePath(outline)
}

// styledPathBounds returns the bounds of devPath with the strike's path effect and stroke applied.
func (st *strike) styledPathBounds(devPath *path.Path) geom.Rect {
	rec := stroke.NewStrokeRec(stroke.InitStyleFill)
	if st.frameWidth >= 0 {
		rec.SetStrokeStyle(st.frameWidth, st.strokeAndFill)
		// Glyphs are always closed contours, so cap type is ignored.
		rec.SetStrokeParams(st.cap, st.join, st.miterLimit)
	}
	if st.pathEffect != nil {
		dst := path.New()
		identity := geom.IdentityMatrix()
		if st.pathEffect.FilterPath(dst, devPath, &rec, nil, &identity) {
			devPath = dst
		}
	}
	if rec.NeedToApply() {
		dst := path.New()
		if rec.ApplyToPath(dst, devPath) {
			devPath = dst
		}
	}
	return devPath.Bounds()
}

// glyphPath returns the glyph outline as a path in strike (text-matrix) space.
func (st *strike) glyphPath(gid uint16) *path.Path {
	return glyphOutlinePath(st.t, gid, st.mapDesign)
}

// glyphOutlinePath converts gid's raw 'glyf'/'CFF ' outline segments to a path through the given design-space point
// mapping. Contours are explicitly closed, as FT_Outline_Decompose's consumers do. Returns nil when the glyph has no
// outline data.
//
// The raw accessor is deliberate: go-text's GlyphData prefers a glyph's COLR/bitmap/SVG entry over its outline, and
// every caller here wants the outline. A COLRv0 layer (or COLRv1 PaintGlyph) outline is frequently a glyph that itself
// carries a color entry — often the base glyph's own gid — which GlyphData would answer with instead, silently dropping
// the layer. And the lanes that set neverRequestPath cover only COLR and PNG strikes: an SVG glyph, a B&W strike, or an
// sbix 'jpg '/'tif ' graphic reaches the outline lane, where GlyphData would resolve no outline and render blank
// (go-text returns the spec-required fallback outline in GlyphSVG.Outline/GlyphBitmap.Outline, so only the preference
// order loses it).
func glyphOutlinePath(t *faceData, gid uint16, mapPt func(x, y float32) geom.Point) *path.Path {
	outline, ok := t.faceGlyphOutline(opentype.GID(gid))
	if !ok {
		return nil
	}
	return outlineToPath(outline, mapPt)
}

// outlineToPath is glyphOutlinePath's segment walk over an already-fetched outline.
func outlineToPath(outline tsfont.GlyphOutline, mapPt func(x, y float32) geom.Point) *path.Path {
	p := path.New()
	open := false
	for _, seg := range outline.Segments {
		switch seg.Op {
		case opentype.SegmentOpMoveTo:
			if open {
				p.Close()
			}
			p.MoveToPt(mapPt(seg.Args[0].X, seg.Args[0].Y))
			open = true
		case opentype.SegmentOpLineTo:
			p.LineToPt(mapPt(seg.Args[0].X, seg.Args[0].Y))
		case opentype.SegmentOpQuadTo:
			p.QuadToPt(mapPt(seg.Args[0].X, seg.Args[0].Y), mapPt(seg.Args[1].X, seg.Args[1].Y))
		case opentype.SegmentOpCubeTo:
			p.CubicToPt(mapPt(seg.Args[0].X, seg.Args[0].Y), mapPt(seg.Args[1].X, seg.Args[1].Y),
				mapPt(seg.Args[2].X, seg.Args[2].Y))
		}
	}
	if open {
		p.Close()
	}
	return p
}

// saturateBounds rounds r out to integer bounds, zeroing it if either dimension is empty. No re-check is needed after
// rounding: IsEmpty's negated comparisons also catch NaN edges, and floor/ceil only widen a rect that survives it.
func saturateBounds(r geom.Rect) geom.Rect {
	if r.IsEmpty() {
		return geom.Rect{}
	}
	return r.RoundOutRect()
}

// fontMetrics computes the strike's font metrics for scalable outline fonts: FreeType's table recipe
// (faceData.verticalMetrics) for ascent/descent/leading, the head bbox for top/bottom/xMin/xMax, post for underline,
// OS/2 for x-height/cap-height/average width/strikeout, synthesizing reasonable values for anything missing.
func (st *strike) fontMetrics() Metrics {
	var m Metrics
	t := st.t
	if t == nil || t.face == nil || t.upem <= 0 || t.hhea == nil {
		// Top/Bottom/XMin/XMax stay zero here, which is not a bounding box the font reported. Flag that rather than
		// letting a consumer reserve no room for the empty typeface's (or an hhea-less font's) glyphs.
		m.Flags |= MetricsFlagBoundsInvalid
		return m
	}
	upem := float32(t.upem)
	scaleY := st.size
	if st.degenerate() {
		// The scale falls back to 1 when the text matrix is singular; the metrics then come out at size 1 (observable
		// at size 0).
		scaleY = 1
	}

	// Use the OS/2 table as a source of reasonable defaults.
	xHeight := float32(0)
	avgCharWidth := float32(0)
	capHeight := float32(0)
	strikeoutThickness := float32(0)
	strikeoutPosition := float32(0)
	if os2 := t.usableOS2(); os2 != nil {
		xHeight = float32(t.sxHght) / upem * scaleY
		avgCharWidth = float32(os2.XAvgCharWidth) / upem
		strikeoutThickness = float32(os2.YStrikeoutSize) / upem
		strikeoutPosition = -float32(os2.YStrikeoutPosition) / upem
		m.Flags |= MetricsFlagStrikeoutThicknessIsValid | MetricsFlagStrikeoutPositionIsValid
		capHeight = float32(t.sCapHgt) / upem * scaleY
	}

	// Ascent/descent/leading follow FreeType's whole table recipe (verticalMetrics), including the fallbacks for an
	// hhea that reports nothing: y-down here, so the y-up font-unit values are negated.
	rawAscent, rawDescent, rawLineGap := t.verticalMetrics()
	ascent := -float32(rawAscent) / upem
	descent := -float32(rawDescent) / upem
	leading := float32(rawLineGap) / upem
	xmin := float32(t.head.XMin) / upem
	xmax := float32(t.head.XMax) / upem
	ymin := -float32(t.head.YMin) / upem
	ymax := -float32(t.head.YMax) / upem
	var underlineThickness, underlinePosition float32
	if t.post != nil {
		underlineThickness = float32(t.post.UnderlineThickness) / upem
		// Per the OpenType spec the post table's underlinePosition is the distance from the baseline to the *top* of
		// the underline stroke, y-up, which is what Metrics.UnderlinePosition documents once flipped to y-down, so the
		// device-space value is its negation with no half-thickness adjustment. (FreeType's derived underline_position
		// is the stroke *center*, so it is not used here; CoreText's CTFontGetUnderlinePosition reports the post value
		// directly, as this does.)
		underlinePosition = -float32(t.post.UnderlinePosition) / upem
		// The flags belong to the values read here: with no post table (absent, or a failed parse) both fields stay
		// zero, and a consumer honoring Metrics.Flags must not be told a zero-thickness underline sitting on the
		// baseline is what the font asked for.
		m.Flags |= MetricsFlagUnderlineThicknessIsValid | MetricsFlagUnderlinePositionIsValid
	}

	// We may be able to synthesize x-height and cap-height from the outline.
	if xHeight == 0 {
		if top, ok := st.letterTop('x', scaleY); ok {
			xHeight = top
		}
	}
	if capHeight == 0 {
		if top, ok := st.letterTop('H', scaleY); ok {
			capHeight = top
		}
	}
	// Synthesize elements that were not provided by the OS/2 table or format-specific metrics.
	if xHeight == 0 {
		xHeight = -ascent * scaleY
	}
	if avgCharWidth == 0 {
		avgCharWidth = xmax - xmin
	}
	if capHeight == 0 {
		capHeight = -ascent * scaleY
	}
	if leading < 0 {
		leading = 0
	}

	m.Top = ymax * scaleY
	m.Ascent = ascent * scaleY
	m.Descent = descent * scaleY
	m.Bottom = ymin * scaleY
	m.Leading = leading * scaleY
	m.AvgCharWidth = avgCharWidth * scaleY
	m.XMin = xmin * scaleY
	m.XMax = xmax * scaleY
	m.MaxCharWidth = m.XMax - m.XMin
	m.XHeight = xHeight
	m.CapHeight = capHeight
	m.UnderlineThickness = underlineThickness * scaleY
	m.UnderlinePosition = underlinePosition * scaleY
	m.StrikeoutThickness = strikeoutThickness * scaleY
	m.StrikeoutPosition = strikeoutPosition * scaleY
	return m
}

// letterTop returns the device-space top (height above the baseline) of the outline of the glyph for ch at the strike
// scale, false if the glyph is missing. Used to synthesize x-height/cap-height when the OS/2 table doesn't provide
// them.
func (st *strike) letterTop(ch rune, scaleY float32) (float32, bool) {
	gid, ok := st.t.faceNominalGlyph(ch)
	if !ok || gid == 0 {
		return 0, false
	}
	ext, ok := st.t.faceGlyphExtents(gid)
	if !ok {
		return 0, false
	}
	return ext.YBearing / float32(st.t.upem) * scaleY, true
}
