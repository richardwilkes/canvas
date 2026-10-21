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
	"encoding/binary"
	"math"
	"sync"
	"weak"

	"github.com/richardwilkes/canvas/font/internal/tthint"
	"github.com/richardwilkes/canvas/geom"
	"github.com/richardwilkes/canvas/path"
)

// Hinting: with HintingFull, the TrueType instructions a typeface carries are run by the tthint package, a port of
// Skrifa's interpreter: glyphs are fitted to the pixel grid vertically, and horizontally too where the font asks for
// it (see the tthint package), and advances and layout are unchanged. It applies only to a strike that is an upright
// uniform scale, a TrueType typeface with instructions that is not a variable font, and a size the font's own
// programs agree to run at. Anywhere else the unhinted outline is drawn.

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
// runs the font's setup programs again.
const maxHintInstances = 128

// maxHintInstanceBytes bounds what a generation of the prepared sizes holds, which the font's maxp and cvt tables
// decide (tthint.Instance.Bytes): a few kilobytes a size for a shipped font, so that the count is the bound, and
// megabytes for one that declares the most it can or carries a huge cvt table, which a handful of sizes then fill, or
// a single one exceed. Nothing else in a typeface's hinting state grows with the sizes used.
const maxHintInstanceBytes = 8 << 20

type hintKey struct {
	ppemBits uint32
	target   tthint.Target
}

// maxHintedBoxes bounds a generation of the control boxes remembered for a typeface, over all its sizes and targets:
// text whose distinct glyphs, counted once for each size and target they are drawn at, are more than that (CJK at a
// few sizes, say) goes round on every layout. An entry is a few tens of bytes, so a typeface's boxes stay within a few
// megabytes.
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
// strike per text color: all of them want the same boxes. Keeping them for the typeface rather than for each size
// bounds them however many sizes are used.
type typefaceHinting struct {
	font   *tthint.Font
	sizes  generations[hintKey, *hintedSize]
	glyphs [glyphShards]glyphShard
	once   sync.Once
	mu     sync.Mutex
}

// glyphShard is a share of a typeface's per-glyph caches, under its own lock.
type glyphShard struct {
	boxes generations[glyphKey, hintedBox]
	mu    sync.Mutex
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

// hintedBox is the control box of a hinted outline in 26.6 pixels, y up. hinted is false for a glyph that is not
// hinted: one with no outline, or one the font describes wrongly.
type hintedBox struct {
	xMin, yMin, xMax, yMax int32
	hinted                 bool
}

// boxOf returns the control box of an outline, which may be nil or empty for a glyph that is not hinted.
func boxOf(outline *tthint.Outline) hintedBox {
	if outline == nil || len(outline.Points) == 0 {
		return hintedBox{}
	}
	first := outline.Points[0]
	box := hintedBox{xMin: first.X, yMin: first.Y, xMax: first.X, yMax: first.Y, hinted: true}
	for _, p := range outline.Points[1:] {
		box.xMin = min(box.xMin, p.X)
		box.xMax = max(box.xMax, p.X)
		box.yMin = min(box.yMin, p.Y)
		box.yMax = max(box.yMax, p.Y)
	}
	return box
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

func pickBoxes(shard *glyphShard) *generations[glyphKey, hintedBox] { return &shard.boxes }

// box returns gid's control box, computing it the first time it is asked for.
func (h *hintedSize) box(gid uint16, compute func() hintedBox) hintedBox {
	return cachedGlyph(h, pickBoxes, gid, compute)
}

// hintFont returns what the typeface offers for hinting, or nil if it cannot be hinted.
func (t *Typeface) hintFont() *tthint.Font {
	t.hinting.once.Do(func() {
		if !t.hasGlyf || t.hasFvar {
			return
		}
		table := sfntTables(t.data, t.collectionIndex)
		if table == nil {
			return
		}
		f, err := tthint.NewFont(table)
		if err != nil || !f.HasInstructions() || f.HasVariations() {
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

// maxPendingOutlines bounds the outlines a context keeps for glyphs whose paths have not been asked for.
const maxPendingOutlines = 256

// pendingOutlines are the outlines a context has hinted for glyphs it has not drawn yet. A glyph is asked for its
// bounds and later for its path, usually with the bounds of the rest of its run in between, and keeping the outline
// until then is what lets its program run once. nil stands for a glyph that is not hinted.
type pendingOutlines struct {
	outlines map[uint16]*tthint.Outline
	mu       sync.Mutex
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

// hintedOutline returns gid's hinted outline, or nil if the glyph is not hinted: the glyph has no outline, or the font
// describes it wrongly. The caller holds c.outlines.mu, and until it lets go the outline is its to read.
func (c *ScalerContext) hintedOutline(gid uint16) *tthint.Outline {
	pending := &c.outlines
	if outline, ok := pending.outlines[gid]; ok {
		return outline
	}
	outline, _ := hintOutlinePool.Get().(*tthint.Outline)
	if h := c.hinter(); h == nil || !h.instance.Outline(gid, outline) || len(outline.Points) == 0 {
		hintOutlinePool.Put(outline)
		outline = nil
	}
	if len(pending.outlines) >= maxPendingOutlines {
		// Glyphs that were measured and never drawn.
		for _, old := range pending.outlines {
			if old != nil {
				hintOutlinePool.Put(old)
			}
		}
		clear(pending.outlines)
	}
	if pending.outlines == nil {
		pending.outlines = make(map[uint16]*tthint.Outline)
	}
	pending.outlines[gid] = outline
	return outline
}

// releaseHintedOutline gives up gid's outline once its path has been built from it. The caller holds c.outlines.mu.
func (c *ScalerContext) releaseHintedOutline(gid uint16) {
	if outline, ok := c.outlines.outlines[gid]; ok {
		delete(c.outlines.outlines, gid)
		if outline != nil {
			hintOutlinePool.Put(outline)
		}
	}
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
	c.outlines.mu.Lock()
	defer c.outlines.mu.Unlock()
	defer c.releaseHintedOutline(gid)
	outline := c.hintedOutline(gid)
	if outline == nil {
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
	hinter := c.hinter()
	if hinter == nil {
		return geom.Rect{}, false
	}
	c.outlines.mu.Lock()
	box := hinter.box(gid, func() hintedBox { return boxOf(c.hintedOutline(gid)) })
	c.outlines.mu.Unlock()
	if !box.hinted {
		return geom.Rect{}, false
	}
	return box.rect(), true
}
