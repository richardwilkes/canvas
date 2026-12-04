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
	"bytes"
	"encoding/binary"
	"math"
	"sync"
	"weak"

	"github.com/go-text/typesetting/font/opentype"

	"github.com/richardwilkes/canvas/font/internal/tthint"
	"github.com/richardwilkes/canvas/geom"
	"github.com/richardwilkes/canvas/path"
)

// Hinting: with HintingFull, the TrueType instructions a typeface carries are run by the tthint package, a port of
// Skrifa's interpreter: glyphs are fitted to the pixel grid vertically, and horizontally too where the font asks for
// it (see the tthint package). It applies only to a strike that is an
// upright uniform scale, and a TrueType typeface with instructions that is not a variable font and whose units per em
// are in range (16 to 16384), loaded from an sfnt, a collection, a WOFF or a dfont. Anywhere else the unhinted outline
// is drawn. A font can turn hinting off at a size itself, through its control value program or, under
// HintingStyleClearType, its gasp table: its glyphs then come from the interpreter unhinted, at the size Skrifa draws
// them at, and with advances rounded as for hinted ones, as FreeType rounds them for any glyph hinting was asked for.
//
// Advances follow Skia's FreeType and Fontations backends. With linear metrics (Font.SetLinearMetrics) a hinted glyph
// keeps its design advance at the requested size, so layout is exactly what it is unhinted. Without them, which is the
// default, its advance is the one the hinter reports, rounded to a whole pixel (hintedAdvance). The two differ most
// for a font that asks for whole sizes, as nearly all hinted fonts do: at 12.5 pixels its glyphs are fitted for 13, and
// only the hinted advance is spaced for 13 too.

// HintingStyle selects the ClearType behaviors HintingFull runs a font's instructions with, to match a platform's
// native text.
type HintingStyle uint8

// HintingStyle values.
const (
	// HintingStyleClassic grid fits every glyph at every size, as FreeType does: native text on Linux. It is FreeType
	// 2.13's interpreter (see the tthint package for the rules it takes from later versions, and how those differ).
	HintingStyleClassic HintingStyle = iota
	// HintingStyleClearType follows the font's gasp table, which can turn grid fitting off at a size, and keeps the
	// horizontal positions of fonts written for ClearType fractional, as DirectWrite does: native text on Windows.
	HintingStyleClearType
)

// The style is process-wide rather than a property of a Font or a surface. It changes outlines, and with them bounds
// and advances, and the functions that measure (MeasureText, GlyphBounds, GlyphWidths, DrawTextPositions) are given no
// DeviceProps or surface.Props to read it from: a per-surface setting would hint drawn text one way and measured text
// another. Like the mask gamma (SetMaskGamma), it describes the platform being imitated, which a process sets once.
var (
	hintingStyleLock sync.Mutex
	hintingStyle     HintingStyle
	hintingStyleUsed bool
)

// SetHintingStyle sets the hinting style. It must be called before any text is hinted, and reports whether the style
// was taken: it is refused once a size has been prepared for hinting, since glyphs hinted in another style may already
// be cached, and for a value that is not a HintingStyle.
func SetHintingStyle(style HintingStyle) bool {
	if style > HintingStyleClearType {
		return false
	}
	hintingStyleLock.Lock()
	defer hintingStyleLock.Unlock()
	if hintingStyleUsed {
		return false
	}
	hintingStyle = style
	return true
}

// CurrentHintingStyle returns the hinting style glyphs are or will be hinted with.
func CurrentHintingStyle() HintingStyle {
	hintingStyleLock.Lock()
	defer hintingStyleLock.Unlock()
	return hintingStyle
}

// clearTypeForHinting returns the interpreter's ClearType behaviors for the hinting style, which from then on can no
// longer be changed.
func clearTypeForHinting() tthint.ClearType {
	hintingStyleLock.Lock()
	defer hintingStyleLock.Unlock()
	hintingStyleUsed = true
	if hintingStyle == HintingStyleClearType {
		return tthint.ClearTypeEnhanced
	}
	return tthint.ClearTypeClassic
}

// maxHintInstances bounds a generation of the per-typeface cache of prepared sizes, so that animating a font size
// cannot grow it without limit. A working set of sizes just over the bound must not be forgotten whole, since each miss
// runs the font's setup programs again. What subpixel text keeps using a size depends on the surface: on a horizontally
// striped display measuring and drawing share the LCD target, one entry a size, so the bound is 256 sizes; where LCD is
// refused (a layer, a surface without LCD geometry) or the stripes are vertical, drawing uses a second target, so it is
// 128. Measuring text of a font whose setup asks about the target, as many shipped fonts' does, prepares grayscale too
// the first time (strike.hintedBounds), and bounding runs of it vertical LCD as well (strike.hintedInk), up to three a
// size, but keeps what it needs from them with the LCD boxes, so those entries age out unless drawing uses them.
const maxHintInstances = 256

// maxHintInstanceBytes bounds what a generation of the prepared sizes holds, which the font's maxp and cvt tables
// decide (tthint.Instance.Bytes): a few kilobytes a size for a shipped font, so that the count is the bound, and
// megabytes for one that declares the most it can or carries a huge cvt table, which a handful of sizes then fill, or
// a single one exceed. Nothing else in a typeface's hinting state grows with the sizes used.
const maxHintInstanceBytes = 8 << 20

type hintKey struct {
	ppemBits uint32
	target   tthint.Target
}

// maxHintedBoxes bounds a generation of the control boxes remembered for a typeface, over all its sizes and targets,
// and of the lanes: text whose distinct glyphs, counted once for each size and target they are drawn at, are more than
// that (CJK at a few sizes, say) goes round on every layout. Measuring subpixel text counts once a size, its ink for
// the other targets kept with its LCD box; drawing it for another target, where LCD is refused or on a vertically
// striped display, counts again for that target. An entry is a few tens of bytes, so a typeface's boxes stay within a
// few megabytes.
const maxHintedBoxes = 16384

// glyphShards is how many locks a typeface's per-glyph caches are split over, so that goroutines measuring text
// concurrently rarely wait on one another. Each holds its share of maxHintedBoxes.
const glyphShards = 16

// glyphKey is a glyph at a prepared size.
type glyphKey struct {
	size hintKey
	gid  uint16
}

// typefaceHinting is a Typeface's hinting state: the font's tables, read on first use, the sizes prepared so far, and
// the control boxes of the glyphs hinted so far. The boxes are kept here, not with a strike, because the LCD lane has a
// strike per text color and measuring has none: all of them want the same boxes. Keeping them for the typeface rather
// than for each size bounds them however many sizes are used.
type typefaceHinting struct {
	font   *tthint.Font
	sizes  generations[hintKey, *hintedSize]
	glyphs [glyphShards]glyphShard
	once   sync.Once
	mu     sync.Mutex
}

// glyphShard is a share of a typeface's per-glyph caches, under its own lock.
type glyphShard struct {
	boxes generations[glyphKey, hintedGlyph]
	// outlineLane remembers, for a typeface with color or bitmap glyphs, whether a glyph is drawn through the outline
	// lane at a size, which takes drawing's metrics to learn (strike.drawnAsOutline).
	outlineLane generations[glyphKey, bool]
	mu          sync.Mutex
}

// perShardLimit is what a generation of a share of the per-glyph caches holds.
const perShardLimit = maxHintedBoxes / glyphShards

// shard returns the share of the per-glyph caches key belongs to.
func (t *typefaceHinting) shard(key glyphKey) *glyphShard {
	h := (uint32(key.gid) | uint32(key.size.target)<<16) * 0x9E3779B1
	h ^= key.size.ppemBits * 0x85EBCA6B
	h ^= h >> 15
	h *= 0x2C1B3C6D
	h ^= h >> 12
	return &t.glyphs[h%glyphShards]
}

// hintedSize is a typeface prepared for hinting at one size.
type hintedSize struct {
	instance *tthint.Instance
	owner    *typefaceHinting
	key      hintKey
}

// hintedBox is what is kept of a hinted glyph: the control box of its outline and its advance, in 26.6 pixels, y up.
// loaded is false for a glyph the font describes wrongly, which has neither. hinted is false for that glyph and for
// one with no outline, which has an advance and no box.
type hintedBox struct {
	xMin, yMin, xMax, yMax int32
	advance                int32
	loaded                 bool
	hinted                 bool
	// queries are what the glyph's programs asked about the target (tthint.Outline.Queries).
	queries tthint.TargetQueries
}

// boxOf returns the box and advance of an outline, which is nil for a glyph the font describes wrongly.
func boxOf(outline *tthint.Outline) hintedBox {
	if outline == nil {
		return hintedBox{}
	}
	if len(outline.Points) == 0 {
		return hintedBox{advance: outline.Advance, loaded: true, queries: outline.Queries}
	}
	first := outline.Points[0]
	box := hintedBox{
		xMin: first.X, yMin: first.Y, xMax: first.X, yMax: first.Y,
		advance: outline.Advance, loaded: true, hinted: true, queries: outline.Queries,
	}
	for _, p := range outline.Points[1:] {
		box.xMin = min(box.xMin, p.X)
		box.xMax = max(box.xMax, p.X)
		box.yMin = min(box.yMin, p.Y)
		box.yMax = max(box.yMax, p.Y)
	}
	return box
}

// hintedAdvance returns the advance to use in place of the linear one, in pixels, and whether there is one: the
// hinter's, rounded to a whole pixel as FreeType rounds a hinted advance and as Skia rounds Skrifa's. One that rounds
// to nothing is used too, as FreeType reports it. Skia's Fontations backend keeps the linear advance then, to work
// around Skrifa reporting none for a glyph without contours, which this hinter does not do.
func (b hintedBox) hintedAdvance() (advance float32, ok bool) {
	if !b.loaded {
		return 0, false
	}
	return float32((b.advance + 32) >> 6), true
}

// hintedGlyph is what is kept of a glyph at a prepared size: its box and, for a size prepared for LCD, once asked for,
// the ink it has where it is drawn for each other target at the same size (otherTargets, strike.lcdInk), in pixels
// with y down. otherKnown is the set of targets whose ink is known. sameForGrayscale, once known, is whether the glyph
// is hinted to the same points for grayscale (strike.grayscalePath).
type hintedGlyph struct {
	box                   hintedBox
	other                 [len(otherTargets)]geom.Rect
	otherKnown            uint8
	sameForGrayscale      bool
	sameForGrayscaleKnown bool
}

// rect converts the box to pixels with y down.
func (b hintedBox) rect() geom.Rect {
	return geom.RectLTRB(float32(b.xMin)/64, -float32(b.yMax)/64, float32(b.xMax)/64, -float32(b.yMin)/64)
}

// cachedGlyph returns gid's value at the size from the cache pick chooses in its shard, computing it the first time it
// is asked for. compute runs outside the lock, so two callers may both compute a value nobody has yet; they get the same
// answer.
func cachedGlyph[V any](h *hintedSize, pick func(*glyphShard) *generations[glyphKey, V], gid uint16,
	compute func() V,
) V {
	key := glyphKey{size: h.key, gid: gid}
	shard := h.owner.shard(key)
	shard.mu.Lock()
	v, ok := pick(shard).get(key, perShardLimit)
	shard.mu.Unlock()
	if ok {
		return v
	}
	v = compute()
	shard.mu.Lock()
	pick(shard).put(key, v, perShardLimit)
	shard.mu.Unlock()
	return v
}

func pickBoxes(shard *glyphShard) *generations[glyphKey, hintedGlyph] { return &shard.boxes }

func pickOutlineLane(shard *glyphShard) *generations[glyphKey, bool] { return &shard.outlineLane }

// box returns gid's control box and advance, computing it the first time it is asked for.
func (h *hintedSize) box(gid uint16, compute func() hintedBox) hintedBox {
	return cachedGlyph(h, pickBoxes, gid, func() hintedGlyph { return hintedGlyph{box: compute()} }).box
}

// drawnAsOutline returns whether gid is drawn through the outline lane at this size, computing it the first time it is
// asked for.
func (h *hintedSize) drawnAsOutline(gid uint16, compute func() bool) bool {
	return cachedGlyph(h, pickOutlineLane, gid, compute)
}

// measuredBox returns gid's control box and advance for a caller with no scaler context of its own to hint with.
func (h *hintedSize) measuredBox(gid uint16) hintedBox {
	return h.box(gid, func() hintedBox { return h.hintBox(gid) })
}

// hintBox hints gid and returns its control box and advance, uncached.
func (h *hintedSize) hintBox(gid uint16) hintedBox {
	outline, _ := hintOutlinePool.Get().(*tthint.Outline)
	defer hintOutlinePool.Put(outline)
	if !h.instance.Outline(gid, outline) {
		return hintedBox{}
	}
	return boxOf(outline)
}

// inkBoxes returns gid's control box at this size and the union of the ink other computes from that box for each of
// the other targets in mask (otherTargets), which is kept with the box so that a glyph's ink for each target is
// computed once.
func (h *hintedSize) inkBoxes(gid uint16, mask uint8, other func(box hintedBox, target int) geom.Rect) (
	box hintedBox, otherInk geom.Rect,
) {
	g := cachedGlyph(h, pickBoxes, gid, func() hintedGlyph { return hintedGlyph{box: h.hintBox(gid)} })
	if missing := mask &^ g.otherKnown; missing != 0 {
		for j := range g.other {
			if missing&(1<<j) != 0 {
				g.other[j] = other(g.box, j)
			}
		}
		g.otherKnown |= missing
		h.putGlyph(gid, g)
	}
	for j, r := range g.other {
		if mask&(1<<j) != 0 {
			otherInk.Join(r)
		}
	}
	return g.box, otherInk
}

// sameForGrayscale reports whether gid is hinted to the same points for grayscale as at this size, which is prepared
// for LCD, computing it the first time it is asked for.
func (h *hintedSize) sameForGrayscale(gid uint16, compute func() bool) bool {
	g := cachedGlyph(h, pickBoxes, gid, func() hintedGlyph { return hintedGlyph{box: h.hintBox(gid)} })
	if !g.sameForGrayscaleKnown {
		g.sameForGrayscale, g.sameForGrayscaleKnown = compute(), true
		h.putGlyph(gid, g)
	}
	return g.sameForGrayscale
}

// putGlyph keeps what is known of gid at this size.
func (h *hintedSize) putGlyph(gid uint16, g hintedGlyph) {
	key := glyphKey{size: h.key, gid: gid}
	shard := h.owner.shard(key)
	shard.mu.Lock()
	shard.boxes.put(key, g, perShardLimit)
	shard.mu.Unlock()
}

// measuredOutline hints gid into outline for a caller with no scaler context of its own, false for a glyph the font
// describes wrongly.
//
// Unlike the control box (measuredBox), the outline is not kept: each measurement of stroked or path-effect text hints
// the glyph again. Keeping it would cost an outline per glyph and size for every typeface measured that way, for text
// that is rarely measured repeatedly; styled measurement is not a path this package optimizes, and the unhinted lane
// rebuilds its outline on every measurement as well.
func (h *hintedSize) measuredOutline(gid uint16, outline *tthint.Outline) bool {
	return h.instance.Outline(gid, outline)
}

// hintFont returns what the typeface offers for hinting, or nil if it cannot be hinted.
func (t *Typeface) hintFont() *tthint.Font {
	t.hinting.once.Do(func() {
		if !t.hasGlyf || t.hasFvar {
			return
		}
		table := sfntTables(t.data, t.collectionIndex)
		if table == nil {
			table = wrappedSfntTables(t.data, t.collectionIndex)
		}
		if table == nil {
			return
		}
		f, err := tthint.NewFont(table)
		// The hinter scales by the units per em the head table gives. The typeface takes 1000 in place of a value
		// outside 16 to 16384, and everything else it reports is scaled by that, so such a font is left unhinted;
		// FreeType refuses it outright.
		if err != nil || f.UnitsPerEm() != t.upem || !f.HasInstructions() || f.HasVariations() {
			return
		}
		t.hinting.font = f
		t.hinting.sizes.weigh = func(size *hintedSize) int {
			if size == nil {
				return 0
			}
			return size.instance.Bytes()
		}
		t.hinting.sizes.budget = maxHintInstanceBytes
	})
	return t.hinting.font
}

// hintedSize returns the typeface prepared for hinting at a size, or nil if it cannot be hinted there. Either answer is
// cached, since preparing a size runs the font's setup programs and the LCD lane has a strike per text color.
//
// The programs run outside the lock, so that preparing a new size on one goroutine does not hold up lookups of the
// sizes already prepared on the others. Two goroutines may then prepare the same new size; the first to finish is kept.
func (t *Typeface) hintedSize(ppem float32, target tthint.Target) *hintedSize {
	return t.preparedSize(hintKey{ppemBits: math.Float32bits(ppem), target: target})
}

// preparedSize is hintedSize for a size's key.
func (t *Typeface) preparedSize(key hintKey) *hintedSize {
	f := t.hintFont()
	if f == nil {
		return nil
	}
	t.hinting.mu.Lock()
	size, ok := t.hinting.sizes.get(key, maxHintInstances)
	t.hinting.mu.Unlock()
	if ok {
		return size
	}
	if in, err := f.NewInstance(math.Float32frombits(key.ppemBits), key.target, clearTypeForHinting()); err == nil {
		size = &hintedSize{instance: in, owner: &t.hinting, key: key}
	}
	t.hinting.mu.Lock()
	defer t.hinting.mu.Unlock()
	if existing, found := t.hinting.sizes.get(key, maxHintInstances); found {
		return existing
	}
	t.hinting.sizes.put(key, size, maxHintInstances)
	return size
}

// sfntTables returns a lookup of the tables of face index in sfnt data, as views into data, or nil if data is not a
// plain sfnt (a WOFF, say, whose tables are compressed).
func sfntTables(data []byte, index int) func(tag string) []byte {
	if len(data) < 12 {
		return nil
	}
	offset := 0
	if string(data[:4]) == "ttcf" {
		count := int(binary.BigEndian.Uint32(data[8:]))
		if index < 0 || index >= count || len(data) < 12+4*(index+1) {
			return nil
		}
		offset = int(binary.BigEndian.Uint32(data[12+4*index:]))
		if offset < 0 || offset+12 > len(data) {
			return nil
		}
	}
	switch binary.BigEndian.Uint32(data[offset:]) {
	case 0x00010000, 0x74727565: // TrueType outlines: version 1.0, or Apple's 'true'
	default:
		return nil
	}
	count := int(binary.BigEndian.Uint16(data[offset+4:]))
	directory := data[offset+12:]
	if len(directory) < 16*count {
		return nil
	}
	tables := make(map[string][]byte, count)
	for i := range count {
		record := directory[16*i:]
		start := uint64(binary.BigEndian.Uint32(record[8:]))
		length := uint64(binary.BigEndian.Uint32(record[12:]))
		if start+length > uint64(len(data)) {
			continue
		}
		tables[string(record[:4])] = data[start : start+length : start+length]
	}
	return func(tag string) []byte { return tables[tag] }
}

// wrappedSfntTables returns a lookup of the tables of face index in data that is a TrueType font in a wrapper go-text
// unwraps, a WOFF or a dfont, or nil if it is not one. The tables are read, and a WOFF's decompressed, as they are
// asked for, so each is a copy the caller keeps; the lookup is for one goroutine.
func wrappedSfntTables(data []byte, index int) func(tag string) []byte {
	if len(data) < 4 {
		return nil
	}
	switch binary.BigEndian.Uint32(data) {
	case 0x774F4646, 0x00000100: // 'wOFF', and a dfont's resource data offset, which go-text recognizes it by
	default:
		return nil
	}
	loaders, err := opentype.NewLoaders(bytes.NewReader(data))
	if err != nil || index < 0 || index >= len(loaders) {
		return nil
	}
	ld := loaders[index]
	if ld.Type != opentype.TrueType && ld.Type != opentype.AppleTrueType {
		return nil
	}
	tables := make(map[string][]byte)
	return func(tag string) []byte {
		table, ok := tables[tag]
		if !ok {
			var readErr error
			if table, readErr = ld.RawTable(opentype.MustNewTag(tag)); readErr != nil {
				table = nil
			}
			tables[tag] = table
		}
		return table
	}
}

// HintsOutlines reports whether f's outline glyphs are drawn hinted wherever drawing hints at all (an upright uniform
// scale): under HintingFull, for a TrueType typeface whose instructions are run. Hinting can move ink past the
// typeface's bounds (GetFontBounds), so a caller that bounds text by those must bound such a font's glyphs by their own
// measured bounds too.
func HintsOutlines(f *Font) bool { return f.hinting == HintingFull && f.typeface.hintFont() != nil }

// HintedInkBounds returns the union of the bounds of the ink of those of f's glyphs that are drawn hinted, filled, at
// the font's size, each offset by its position: empty if there are none. That is their measured bounds and, for
// subpixel text, wherever drawing it for grayscale (where LCD is refused) or for vertical LCD puts them. It is what a
// caller that bounds text by GetFontBounds joins to them (see HintsOutlines), at the cost of a cached lookup per glyph
// once the glyphs have been measured.
func HintedInkBounds(f *Font, glyphs []uint16, positions []geom.Point) geom.Rect {
	if !HintsOutlines(f) {
		return geom.Rect{}
	}
	st, _ := makeCanonicalized(f, nil)
	return st.hintedInk(glyphs, positions)
}

// hinterFor returns the prepared size a context hints with, or nil if it draws unhinted outlines.
func hinterFor(typeface *Typeface, rec *ScalerRec, single *geom.Matrix) *hintedSize {
	if rec.Flags&recFlagHinted == 0 {
		return nil
	}
	return hintedSizeFor(typeface, rec, single)
}

// hintedSizeFor returns the prepared size a rec with the given single matrix would hint with if it asked for hinting,
// or nil if it cannot be hinted: the strike is not an upright uniform scale, or the typeface is not hinted at the size.
func hintedSizeFor(typeface *Typeface, rec *ScalerRec, single *geom.Matrix) *hintedSize {
	sx, sy := single.Get(geom.MScaleX), single.Get(geom.MScaleY)
	if single.Get(geom.MSkewX) != 0 || single.Get(geom.MSkewY) != 0 || sx != sy || !(sy > 0) || single.HasPerspective() {
		return nil
	}
	// Aliased text is hinted for grayscale too, keeping backward compatibility. Monochrome hinting (tthint.TargetMono),
	// which Skia's FreeType and Fontations backends use for black-and-white masks and which fits stems horizontally as
	// well, is not offered.
	target := tthint.TargetNormal
	if rec.Format == MaskLCD16 {
		target = tthint.TargetLCD
		if rec.Flags&recFlagLCDVertical != 0 {
			target = tthint.TargetVerticalLCD
		}
	}
	return typeface.hintedSize(sy, target)
}

var hintOutlinePool = sync.Pool{New: func() any { return new(tthint.Outline) }}

// pendingOutline is the outline a context last hinted for a glyph's box, kept until the glyph's path is built from it
// or the strike call that hinted it returns (releaseHintedOutline). A strike asks for a glyph's box and, when it
// draws the glyph as a mask or a path, for its path in the same call, and keeping the outline between the two is what
// lets the glyph's program run once. Nothing is kept from one call to the next: a glyph that is measured and never
// drawn, or whose image is made in a later call, as the GPU's atlas makes it at flush, would hold its outline for as
// long as the strike lives, outside the strike cache's byte budget. Such a glyph is hinted again for its path, as
// Skia's FreeType backend loads a glyph again for its image.
type pendingOutline struct {
	outline *tthint.Outline // nil for a glyph the font describes wrongly
	gid     uint16
	set     bool
	mu      sync.Mutex
}

// hinter returns the prepared size the context hints with, or nil if it draws unhinted outlines. The context holds it
// weakly: the strike cache bounds strikes by count and by the bytes of their glyphs, and a strike that held its
// prepared size would keep it alive past the byte budget of the prepared sizes. Once the typeface's cache has let it go
// and it has been collected, it is looked up again, prepared anew if it has to be. Until then the context keeps using
// it, so that contexts drawing different sizes on several goroutines do not each prepare theirs again glyph by glyph
// when the cache cannot hold all of them.
func (c *ScalerContext) hinter() *hintedSize {
	if !c.hints {
		return nil
	}
	if ref := c.hinterRef.Load(); ref != nil {
		if size := ref.Value(); size != nil {
			return size
		}
	}
	size := c.typeface.preparedSize(c.hintKey)
	if size != nil {
		ref := weak.Make(size)
		c.hinterRef.Store(&ref)
	}
	return size
}

// hintedOutline returns gid's hinted outline, which has no points if the glyph has no outline, or nil if the font
// describes the glyph wrongly, and keeps it pending in place of any other. The caller holds c.pending.mu, and until it
// lets go the outline is its to read.
func (c *ScalerContext) hintedOutline(gid uint16) *tthint.Outline {
	pending := &c.pending
	if pending.set && pending.gid == gid {
		return pending.outline
	}
	outline, _ := hintOutlinePool.Get().(*tthint.Outline)
	if h := c.hinter(); h == nil || !h.instance.Outline(gid, outline) {
		hintOutlinePool.Put(outline)
		outline = nil
	}
	c.dropPendingOutline()
	pending.outline, pending.gid, pending.set = outline, gid, true
	return outline
}

// dropPendingOutline gives up the pending outline, if there is one. The caller holds c.pending.mu.
func (c *ScalerContext) dropPendingOutline() {
	pending := &c.pending
	if pending.outline != nil {
		hintOutlinePool.Put(pending.outline)
	}
	pending.outline, pending.gid, pending.set = nil, 0, false
}

// releaseHintedOutline gives up the pending outline, if there is one: the strike call that hinted it is returning.
func (c *ScalerContext) releaseHintedOutline() {
	if !c.hints {
		return
	}
	c.pending.mu.Lock()
	c.dropPendingOutline()
	c.pending.mu.Unlock()
}

// hintedBox returns gid's control box and advance, the zero value if the context does not hint.
func (c *ScalerContext) hintedBox(gid uint16) hintedBox {
	hinter := c.hinter()
	if hinter == nil {
		return hintedBox{}
	}
	c.pending.mu.Lock()
	defer c.pending.mu.Unlock()
	return hinter.box(gid, func() hintedBox { return boxOf(c.hintedOutline(gid)) })
}

// hintedPoint converts a hinted point, in 26.6 pixels with y up, to device space.
func hintedPoint(p tthint.Point) geom.Point {
	return geom.Pt(float32(p.X)/64, -float32(p.Y)/64)
}

// hintedPath builds the device-space path of gid's hinted outline, or returns nil if the glyph is not hinted.
func (c *ScalerContext) hintedPath(gid uint16) *path.Path {
	if !c.hints {
		return nil
	}
	c.pending.mu.Lock()
	defer c.pending.mu.Unlock()
	defer c.dropPendingOutline()
	return hintedOutlinePath(c.hintedOutline(gid))
}

// hintedOutlinePath builds the path of a hinted outline, or returns nil if there is none or it has no points.
func hintedOutlinePath(outline *tthint.Outline) *path.Path {
	if outline == nil || len(outline.Points) == 0 {
		return nil
	}
	p := path.New()
	start := 0
	for _, end := range outline.ContourEnds {
		stop := int(end) + 1
		if stop > len(outline.Points) {
			break
		}
		if stop-start >= 2 {
			appendQuadraticContour(p, outline.Points[start:stop], outline.OnCurve[start:stop])
		}
		start = stop
	}
	return p
}

// appendQuadraticContour adds one closed TrueType contour to p. Consecutive off-curve points imply an on-curve point
// midway between them; a contour that begins off the curve starts from its last point, or from the implied point
// between the two when that is off the curve too.
func appendQuadraticContour(p *path.Path, points []tthint.Point, onCurve []bool) {
	n := len(points)
	mid := func(a, b geom.Point) geom.Point { return geom.Pt((a.X+b.X)/2, (a.Y+b.Y)/2) }
	var start geom.Point
	first := 0
	switch {
	case onCurve[0]:
		start = hintedPoint(points[0])
		first = 1
	case onCurve[n-1]:
		n--
		start = hintedPoint(points[n])
	default:
		start = mid(hintedPoint(points[0]), hintedPoint(points[n-1]))
	}
	p.MoveToPt(start)
	var control geom.Point
	haveControl := false
	for i := first; i < n; i++ {
		pt := hintedPoint(points[i])
		switch {
		case !onCurve[i]:
			if haveControl {
				p.QuadToPt(control, mid(control, pt))
			}
			control = pt
			haveControl = true
		case haveControl:
			p.QuadToPt(control, pt)
			haveControl = false
		default:
			p.LineToPt(pt)
		}
	}
	if haveControl {
		p.QuadToPt(control, start)
	}
	p.Close()
}

// hintedBounds returns the control box of gid's hinted outline in device space, ok false if the glyph is not hinted.
// Hinting moves edges by up to a pixel, so the design extents would clip the mask.
func (c *ScalerContext) hintedBounds(gid uint16) (bounds geom.Rect, ok bool) {
	box := c.hintedBox(gid)
	if !box.hinted {
		return geom.Rect{}, false
	}
	return box.rect(), true
}
