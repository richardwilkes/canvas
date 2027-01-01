// Copyright (c) 2026-2027 by Richard A. Wilkes. All rights reserved.
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, version 2.0. If a copy of the MPL was not distributed with
// this file, You can obtain one at http://mozilla.org/MPL/2.0/.
//
// This Source Code Form is "Incompatible With Secondary Licenses", as
// defined by the Mozilla Public License, version 2.0.

// Typeface's surface (family name, font style, units-per-em, fixed pitch, text→glyph conversion), built over
// go-text/typesetting's font parser: the sfnt tables are read directly rather than through a platform text-rendering
// host. The deltas that follow from that: rendering is unhinted with linear metrics except for HintingFull
// (hinting.go; forceAutoHinting is recorded but never honored, there being no auto-hinter); embedded bitmap strikes are
// always used when present (the embeddedBitmaps request is recorded but never consulted: the scaler decodes an
// sbix/CBDT/EBDT PNG strike into an ARGB32 mask whenever the typeface carries one); font metrics follow the FreeType
// table recipe (hhea, or OS/2 typo metrics when fsSelection UseTypoMetrics is set, for ascent/descent/leading; the head
// bbox for top/bottom; post for underline; OS/2 for x-height, cap-height, avgCharWidth, and strikeout; 'x'/'H'
// control-box synthesis for missing heights), where a platform host such as CoreText sources several of those
// differently; glyph bounds are the outline control box (or the styled-path bounds when a stroke or path effect
// applies) mapped through the text matrix and rounded out; text→glyph conversion keeps per-char cmap semantics for
// every input; and the empty typeface has no glyphs, upem 0, fixed pitch, and normal style.

package font

import (
	"bytes"
	"encoding/binary"
	"errors"
	"fmt"
	"sync"
	"sync/atomic"

	tsfont "github.com/go-text/typesetting/font"
	"github.com/go-text/typesetting/font/opentype"
	"github.com/go-text/typesetting/font/opentype/tables"

	"github.com/richardwilkes/canvas/colorcore"
	"github.com/richardwilkes/canvas/geom"
)

// Typeface is an immutable font face. The zero value is not useful; use NewTypefaceFromData or EmptyTypeface. A nil
// *Typeface passed to NewFont is replaced by the empty typeface, which has no glyphs.
//
// A typeface is light until its glyphs are wanted. What identifies it (family name, style, fixed pitch) is read from a
// few small tables when it is made, and the font itself is parsed the first time something needs more than that, and
// kept from then on. That is how Skia's FreeType typeface works (SkTypeface_FreeType::getFaceRec), and it matters more
// here: go-text parses every table a font has, the layout ones included, which for a whole system's fonts comes to
// gigabytes. So a font picker can make a typeface for every installed face and ask each whether it is monospaced.
//
// The font is loaded once. If that fails, the typeface has no glyphs, as the empty one has none (LoadError).
type Typeface struct {
	// load returns the parsed font, parsing it on the first call. It is safe for concurrent use, and never returns nil:
	// a font that cannot be loaded answers as one with no glyphs, as the empty typeface does.
	load     func() *faceData
	loadErr  atomic.Pointer[error] // why load failed; nil if it has not
	info     FaceInfo
	uniqueID uint32
}

// newTypeface returns a typeface described by info whose font, face index within what read returns, is read and parsed
// when it is first needed. An error from either leaves the typeface without glyphs (LoadError).
func newTypeface(info FaceInfo, read func() ([]byte, error), index int) *Typeface {
	t := &Typeface{info: info, uniqueID: nextTypefaceID()}
	t.load = sync.OnceValue(func() *faceData {
		data, err := read()
		var face *faceData
		if err == nil {
			face, err = parseFace(data, index)
		}
		if err != nil {
			t.loadErr.Store(&err)
			return &faceData{}
		}
		return face
	})
	return t
}

// LoadError returns why the typeface has no glyphs, when that is because its font could not be loaded once they were
// needed: its file could not be read by then, or the font is damaged in a way that did not show when the typeface was
// made. It is nil for a font that has loaded, and for one that nothing has needed yet, which it does not load.
func (t *Typeface) LoadError() error {
	if err := t.loadErr.Load(); err != nil {
		return *err
	}
	return nil
}

// faceData is the parsed font behind a Typeface (Typeface.load), the counterpart of Skia's SkTypeface_FreeType::FaceRec.
// The zero value is a font with no glyphs.
type faceData struct {
	os2             *tables.Os2
	face            *tsfont.Face // nil only for a font with no glyphs: the empty typeface, or one that failed to load
	bitmapFace      *tsfont.Face // the bitmap-strike lane's own Face; created on first use, guarded by faceMu
	post            *tables.Post
	hhea            *tables.Hhea
	colr0BadGlyphs  map[tables.GlyphID]struct{} // base glyphs whose COLRv0 layer range is out of bounds (nil normally)
	postScriptName  string                      // name ID 6 (FT_Get_Postscript_Name)
	data            []byte                      // the raw font-file bytes (what FontData returns)
	palette         []colorcore.Color
	hinting         typefaceHinting
	head            tables.Head
	nGlyphs         int
	collectionIndex int // the TTC face index within data
	upem            int
	boundsVal       geom.Rect
	boundsOnce      sync.Once
	faceMu          sync.Mutex
	sCapHgt         int16  // OS/2 v2+ sCapHeight, 0 if absent
	sxHght          int16  // OS/2 v2+ sxHeight, 0 if absent
	fsType          uint16 // OS/2 fsType (embedding permissions)
	usWinAscent     uint16 // OS/2 usWinAscent, 0 if absent
	usWinDescent    uint16 // OS/2 usWinDescent, 0 if absent
	italicAngle     int16  // floor of the post table's 16.16 italicAngle
	pcltCapHeight   int16  // PCLT capHeight, only meaningful when hasPCLT
	pcltSerifStyle  uint8  // PCLT serifStyle, only meaningful when hasPCLT
	hasCOLR         bool
	hasBitmaps      bool
	hasGlyf         bool // a 'glyf' table is present (TrueType outlines)
	hasCFF          bool // a 'CFF ' table is present (PostScript/CFF outlines)
	hasFvar         bool // an 'fvar' table with at least one axis is present (a variable font)
	hasPCLT         bool // a 'PCLT' table long enough to hold capHeight and serifStyle is present
}

// Byte offsets within the OS/2 table of the fields typesetting leaves unexported, plus the length of a complete
// version 0 table (which ends with usWinDescent).
const (
	os2FsTypeOffset      = 8
	os2WinAscentOffset   = 74
	os2WinDescentOffset  = 76
	os2Version0Length    = 78
	os2NoTableVersion    = 0xFFFF // FreeType's "this face has no usable OS/2 table" sentinel version
	os2UseTypoMetricsBit = 1 << 7 // fsSelection USE_TYPO_METRICS
)

// usableOS2 returns the parsed OS/2 table, or nil when the face has none worth reading. FreeType stores version 0xFFFF
// for a face whose OS/2 table it could not use (sfobjs.c), and both it and Skia then read nothing out of it — every
// field past the version is whatever bytes happened to be there. Every OS/2 reader in this package goes through here so
// that one answer holds everywhere: the style derivation (computeStyle), the vertical metrics, the strike's
// x-height/cap-height/average-width/strikeout defaults, and the PDF cap height all agree about whether the face has an
// OS/2 table at all.
func (t *faceData) usableOS2() *tables.Os2 {
	if t.os2 == nil || t.os2.Version == os2NoTableVersion {
		return nil
	}
	return t.os2
}

// verticalMetrics returns the face's ascent, descent (negative, below the baseline) and line gap in font units,
// following FreeType's sfnt_load_face recipe (sfobjs.c) — the source of face->ascender/descender, which is what
// SkTypeface_FreeType reports and therefore what the strike's font metrics and the PDF FontDescriptor's /Ascent and
// /Descent must both be derived from, or the emitted descriptor contradicts the glyphs actually drawn:
//
//   - a real OS/2 table (version is not the 0xFFFF sentinel) with fsSelection bit 7 (USE_TYPO_METRICS) set names the
//     typographic values as the ones to lay out with, so they win outright;
//   - otherwise hhea's;
//   - except that hhea reporting zero for both ascender and descender — a legal, real-world table state, and also what
//     a face with no hhea at all reports here — falls back to the OS/2 typographic values, then to
//     usWinAscent/-usWinDescent. Without it a font in that state lays every line out on the same baseline.
func (t *faceData) verticalMetrics() (ascent, descent, lineGap int16) {
	os2 := t.usableOS2()
	if os2 != nil && os2.FsSelection&os2UseTypoMetricsBit != 0 {
		return os2.STypoAscender, os2.STypoDescender, os2.STypoLineGap
	}
	if t.hhea != nil {
		ascent, descent, lineGap = t.hhea.Ascender, t.hhea.Descender, t.hhea.LineGap
	}
	if ascent != 0 || descent != 0 || os2 == nil {
		return ascent, descent, lineGap
	}
	if os2.STypoAscender != 0 || os2.STypoDescender != 0 {
		return os2.STypoAscender, os2.STypoDescender, os2.STypoLineGap
	}
	return int16(t.usWinAscent), -int16(t.usWinDescent), 0
}

// emptyFace is the font of the empty typeface. It is shared so that what a faceData works out once, such as its bounds,
// is worked out once for all its uses.
var emptyFace = &faceData{}

// emptyTypeface is the singleton empty typeface: no glyphs, empty family name, normal style, fixed pitch.
var emptyTypeface = &Typeface{
	load:     func() *faceData { return emptyFace },
	info:     FaceInfo{Style: NormalStyle(), FixedPitch: true},
	uniqueID: nextTypefaceID(),
}

// EmptyTypeface returns the singleton typeface with no glyphs.
func EmptyTypeface() *Typeface { return emptyTypeface }

// typefaceIDCounter backs UniqueID.
var typefaceIDCounter atomic.Uint32

// nextTypefaceID returns a fresh nonzero typeface ID.
func nextTypefaceID() uint32 {
	for {
		if id := typefaceIDCounter.Add(1); id != 0 {
			return id
		}
	}
}

// UniqueID returns a process-unique nonzero ID identifying this typeface instance (strike keys and caches hang off it).
func (t *Typeface) UniqueID() uint32 { return t.uniqueID }

// faceHAdvance returns the design-space horizontal advance for gid under the face lock.
func (t *faceData) faceHAdvance(gid opentype.GID) float32 {
	t.faceMu.Lock()
	defer t.faceMu.Unlock()
	return t.face.HorizontalAdvance(gid)
}

// faceGlyphExtents returns the glyph extents (control box) for gid under the face lock.
func (t *faceData) faceGlyphExtents(gid opentype.GID) (tsfont.GlyphExtents, bool) {
	t.faceMu.Lock()
	defer t.faceMu.Unlock()
	return t.face.GlyphExtents(gid)
}

// faceGlyphOutline returns gid's raw 'glyf'/'CFF ' outline under the face lock, bypassing GlyphData's bitmap/SVG/COLR
// preference. It is the only outline accessor: see glyphOutlinePath for why the preference order is never wanted here.
func (t *faceData) faceGlyphOutline(gid opentype.GID) (tsfont.GlyphOutline, bool) {
	t.faceMu.Lock()
	defer t.faceMu.Unlock()
	return t.face.GlyphDataOutline(gid)
}

// faceNominalGlyph maps ch through the face's cmap under the face lock (the Face-level lookup caches).
func (t *faceData) faceNominalGlyph(ch rune) (opentype.GID, bool) {
	t.faceMu.Lock()
	defer t.faceMu.Unlock()
	return t.face.NominalGlyph(ch)
}

// GlyphMaskNeedsCurrentColor reports whether the typeface has a COLR table: COLRv0 layers may paint with the current
// paint color (palette index 0xFFFF), so the foreground color must enter the scaler rec.
func (t *Typeface) GlyphMaskNeedsCurrentColor() bool { return t.load().hasCOLR }

// faceColorPaint returns the COLR paint for gid: a COLRv0 layer list (tables.PaintColrLayersResolved) or the root of a
// COLRv1 paint graph. typesetting's Search prefers a v1 BaseGlyphList record over a v0 baseGlyph record when both
// exist, as the spec directs ("give preference to the version 1 color glyph").
//
// A record that names no artwork answers false, so the glyph stays on the outline lane: the caller commits a claimed
// glyph to an ARGB32 mask with neverRequestPath set, and an empty one would measure as an empty rect and draw nothing
// even though the font carries an outline. typesetting reports two such records as present color glyphs: a v0 record
// declaring NumLayers == 0 (an empty layer slice with ok=true, where FT_Get_Color_Glyph_Layer returns 0 on the first
// call and Skia falls through to the base outline) and a v1 BaseGlyphList record whose paint Offset32 is null (which
// parseBaseGlyphPaintRecord leaves nil while still accepting the record, and which FreeType rejects outright).
func (t *faceData) faceColorPaint(gid opentype.GID) (tables.PaintTable, bool) {
	// hasCOLR is set whenever the COLR table bytes are present, but typesetting leaves face.COLR nil when ParseCOLR
	// fails on a malformed-but-present table; guard the deref so a crafted font returns "no color glyph" instead of
	// nil-panicking (matching colrTable's nil-checking contract).
	if !t.hasCOLR || t.face.COLR == nil {
		return nil, false
	}
	// Search's v0 lane slices layerRecords by the base-glyph record's own FirstLayerIndex/NumLayers with no bounds
	// check and in wrapping uint16 arithmetic, so a crafted record panics inside the dependency. Glyphs the load-time
	// scan flagged answer "no color glyph" instead, as the nil guard above does for a table that failed to parse. That
	// also drops a v1 record for the same glyph, which no well-formed font pairs with an out-of-range v0 record.
	if _, bad := t.colr0BadGlyphs[tables.GlyphID(gid)]; bad {
		return nil, false
	}
	t.faceMu.Lock()
	defer t.faceMu.Unlock()
	paint, ok := t.face.COLR.Search(tables.GlyphID(gid))
	if !ok || paint == nil {
		return nil, false
	}
	if layers, isV0 := paint.(tables.PaintColrLayersResolved); isV0 && len(layers) == 0 {
		return nil, false
	}
	return paint, true
}

// colr0OutOfRangeGlyphs scans a raw COLR table's version 0 base-glyph records and returns the base glyph IDs whose
// layer range escapes the layerRecords array, or nil when every record is in range (the normal case, so well-formed
// fonts pay no lookup cost at all).
//
// The scan reads the same 14-byte version 0 header the parser reads — COLR 0 and COLR 1 share it — so the counts it
// validates against are exactly the parsed slice lengths: a null array offset leaves the parser's slice nil, and any
// array that did not fit inside the table failed the parse outright (leaving face.COLR nil, which faceColorPaint
// already guards). raw is the table as ld.RawTable returned it, the same bytes typesetting parsed.
func colr0OutOfRangeGlyphs(raw []byte) map[tables.GlyphID]struct{} {
	if len(raw) < 14 {
		return nil
	}
	numBaseGlyphRecords := int(binary.BigEndian.Uint16(raw[2:]))
	baseGlyphRecordsOffset := uint64(binary.BigEndian.Uint32(raw[4:]))
	layerRecordsOffset := binary.BigEndian.Uint32(raw[8:])
	numLayerRecords := uint32(binary.BigEndian.Uint16(raw[12:]))
	if baseGlyphRecordsOffset == 0 || baseGlyphRecordsOffset > uint64(len(raw)) {
		return nil
	}
	if layerRecordsOffset == 0 { // a null offset leaves the array empty regardless of the declared count
		numLayerRecords = 0
	}
	var bad map[tables.GlyphID]struct{}
	for i := range numBaseGlyphRecords {
		rec := int(baseGlyphRecordsOffset) + i*6
		if rec+6 > len(raw) {
			break
		}
		first := uint32(binary.BigEndian.Uint16(raw[rec+2:]))
		if first+uint32(binary.BigEndian.Uint16(raw[rec+4:])) <= numLayerRecords {
			continue
		}
		if bad == nil {
			bad = make(map[tables.GlyphID]struct{})
		}
		bad[binary.BigEndian.Uint16(raw[rec:])] = struct{}{}
	}
	return bad
}

// faceColorV0Layers returns the COLRv0 layer records for gid, or ok=false when the glyph has no v0 layers
// (COLRv1-preferred glyphs answer false here and render through the v1 walker instead).
func (t *faceData) faceColorV0Layers(gid opentype.GID) ([]tables.Layer, bool) {
	paint, ok := t.faceColorPaint(gid)
	if !ok {
		return nil, false
	}
	layers, ok := paint.(tables.PaintColrLayersResolved)
	if !ok {
		return nil, false
	}
	return layers, true
}

// colrTable returns the parsed COLR table, or nil. The table is parsed eagerly at font load and immutable afterwards,
// so reads (LayerList/ClipList lookups in the COLRv1 walker) are safe without faceMu.
func (t *faceData) colrTable() *tables.COLR1 {
	if !t.hasCOLR || t.face == nil {
		return nil
	}
	return t.face.COLR
}

// PaletteColor returns the CPAL palette-0 color for index, or the foreground color for the special index 0xFFFF (the
// layer paints with the current text color). ok=false for out-of-range indices (a malformed font; the layer is
// skipped).
func (t *Typeface) PaletteColor(index uint16, foreground colorcore.Color) (colorcore.Color, bool) {
	return t.load().paletteColor(index, foreground)
}

// paletteColor is PaletteColor.
func (t *faceData) paletteColor(index uint16, foreground colorcore.Color) (colorcore.Color, bool) {
	if index == 0xFFFF {
		return foreground, true
	}
	if int(index) >= len(t.palette) {
		return 0, false
	}
	return t.palette[index], true
}

// bitmapLaneFace returns the Face the bitmap-strike lane resolves glyphs through, held at ppem and created on first
// use. It must be called with faceMu held.
//
// The lane is the only reader that wants a nonzero ppem: go-text's GlyphExtents prefers ppem-scaled bitmap-strike
// extents, so t.face must rest at ppem 0 or the design-unit readers (GlyphDesignBounds, glyphBounds, letterTop) return
// stale, cross-strike, ppem-scaled bounds. Borrowing t.face for the lane meant setting the ppem and restoring it around
// every glyph, and SetPpem invalidates the Face's whole per-glyph extents cache, so each glyph paid two full cache
// clears and then looked up into an empty cache. A second Face over the same Font (read-only, and shared rather than
// re-parsed) keeps the two ppem regimes apart: it rests at the strike's ppem, so a run of glyphs at one size clears the
// cache once and hits it thereafter, and t.face never leaves ppem 0. The cost is one extra extents cache, allocated
// only once a glyph is drawn from a bitmap strike.
func (t *faceData) bitmapLaneFace(ppem uint16) *tsfont.Face {
	if t.bitmapFace == nil {
		t.bitmapFace = tsfont.NewFace(t.face.Font)
	}
	if x, y := t.bitmapFace.Ppem(); x != ppem || y != ppem {
		t.bitmapFace.SetPpem(ppem, ppem)
	}
	return t.bitmapFace
}

// faceBitmapGlyph returns the bitmap strike glyph (sbix/CBDT/EBDT) and its font-unit extents for gid at the requested
// ppem (typesetting's chooseStrike picks the smallest strike >= ppem, else the largest — the same selection as the
// FreeType host's chooseBitmapStrike). ok=false when the face has no bitmap for the glyph.
func (t *faceData) faceBitmapGlyph(gid opentype.GID, ppem uint16) (tsfont.GlyphBitmap, tsfont.GlyphExtents, bool) {
	if !t.hasBitmaps {
		return tsfont.GlyphBitmap{}, tsfont.GlyphExtents{}, false
	}
	t.faceMu.Lock()
	defer t.faceMu.Unlock()
	face := t.bitmapLaneFace(ppem)
	bm, ok := face.GlyphDataBitmap(gid)
	if !ok {
		return tsfont.GlyphBitmap{}, tsfont.GlyphExtents{}, false
	}
	ext, ok := face.GlyphExtents(gid)
	if !ok {
		return tsfont.GlyphBitmap{}, tsfont.GlyphExtents{}, false
	}
	return bm, ext, true
}

// Bounds returns the font-wide bounds at 1pt, computed from the font metrics at a big size (2048) and scaled back down,
// empty when the face reports no bounds.
func (t *Typeface) Bounds() geom.Rect { return t.load().bounds() }

// bounds is Bounds.
func (t *faceData) bounds() geom.Rect {
	t.boundsOnce.Do(func() {
		if t.face == nil || t.upem <= 0 || t.hhea == nil {
			return
		}
		const textSize = 2048
		const invTextSize = 1.0 / textSize
		st := strike{t: t, size: textSize, scaleX: 1, frameWidth: -1}
		m := st.fontMetrics()
		t.boundsVal = geom.RectLTRB(
			m.XMin*invTextSize, m.Top*invTextSize, m.XMax*invTextSize, m.Bottom*invTextSize,
		)
	})
	return t.boundsVal
}

// NewTypefaceFromData makes a typeface from an sfnt font (TTF/OTF/TTC) in data, selecting face index within a
// collection. It returns an error for data that does not parse or an out-of-range index.
//
// The font is checked here and parsed when its glyphs are first needed (see Typeface), out of data, which the typeface
// keeps and which must not be modified afterwards. The check does not read every table, so a font with the right kind
// of damage passes it, only to turn out to have no glyphs. LoadError tells.
func NewTypefaceFromData(data []byte, index int) (*Typeface, error) {
	info, err := inspectFace(bytes.NewReader(data), index)
	if err != nil {
		return nil, err
	}
	return newTypeface(info, func() ([]byte, error) { return data, nil }, index), nil
}

// errParserPanic is the error for a font go-text's parser panicked over. The parser slices by offsets it has not checked
// in several tables ('loca' into 'glyf', the layout tables, 'CBLC'), so a damaged font can panic it. A font is parsed
// wherever its glyphs are first needed, which is no place for a font file to bring an application down from, so whatever
// runs the parser for a typeface recovers and returns this instead.
var errParserPanic = errors.New("font: parse: the parser panicked")

// parseFace parses face index of data. It returns an error where inspectFace would have, and for a table the parser
// panics over, which inspectFace may not have read.
func parseFace(data []byte, index int) (t *faceData, err error) {
	defer func() {
		if r := recover(); r != nil {
			t, err = nil, fmt.Errorf("%w: %v", errParserPanic, r)
		}
	}()
	ld, err := faceLoader(bytes.NewReader(data), index)
	if err != nil {
		return nil, err
	}
	f, err := tsfont.NewFont(ld)
	if err != nil {
		return nil, fmt.Errorf("font: parse: %w", err)
	}
	t = &faceData{face: tsfont.NewFace(f), data: data, collectionIndex: index}

	// Font-outline format: classified by which outline table is present ('glyf' → TrueType, 'CFF ' → CFF). Only glyf
	// faces embed as CIDFontType2; everything else falls back to drawing glyphs as paths in the PDF backend.
	if raw, err2 := ld.RawTable(opentype.MustNewTag("glyf")); err2 == nil && len(raw) > 0 {
		t.hasGlyf = true
	}
	if raw, err2 := ld.RawTable(opentype.MustNewTag("CFF ")); err2 == nil && len(raw) > 0 {
		t.hasCFF = true
	}
	// A variable font is one with an 'fvar' table defining at least one axis (FreeType's FT_HAS_MULTIPLE_MASTERS for an
	// sfnt). The PDF backend draws these as filled paths, since embedding the font program would embed the default
	// instance's outlines under this face's (possibly instanced) metrics.
	if raw, err2 := ld.RawTable(opentype.MustNewTag("fvar")); err2 == nil {
		if fvar, _, err3 := tables.ParseFvar(raw); err3 == nil && len(fvar.Axis) > 0 {
			t.hasFvar = true
		}
	}
	// PCLT is the legacy HP table FreeType's advanced-metrics recipe prefers for cap height and reads the serif class
	// from. Only capHeight (offset 16) and serifStyle (offset 52) are wanted, so any table long enough to hold them is
	// usable; typesetting does not parse this table at all.
	if raw, err2 := ld.RawTable(opentype.MustNewTag("PCLT")); err2 == nil && len(raw) >= pcltSerifStyleOffset+1 {
		t.hasPCLT = true
		t.pcltCapHeight = int16(binary.BigEndian.Uint16(raw[pcltCapHeightOffset:]))
		t.pcltSerifStyle = raw[pcltSerifStyleOffset]
	}

	raw, err := ld.RawTable(opentype.MustNewTag("head"))
	if err != nil {
		return nil, errors.New("font: missing head table")
	}
	if t.head, _, err = tables.ParseHead(raw); err != nil {
		return nil, fmt.Errorf("font: head: %w", err)
	}
	t.upem = int(t.head.Upem())

	if raw, err = ld.RawTable(opentype.MustNewTag("maxp")); err == nil {
		if maxp, _, err2 := tables.ParseMaxp(raw); err2 == nil {
			t.nGlyphs = int(maxp.NumGlyphs)
		}
	}
	if raw, err = ld.RawTable(opentype.MustNewTag("hhea")); err == nil {
		if hhea, _, err2 := tables.ParseHhea(raw); err2 == nil {
			t.hhea = &hhea
		}
	}
	if raw, err = ld.RawTable(opentype.MustNewTag("post")); err == nil {
		if post, _, err2 := tables.ParsePost(raw); err2 == nil {
			t.post = &post
			// post.italicAngle is unexported; read it from the raw table (offset 4, a signed 16.16 Fixed) and floor it
			// to an int.
			if len(raw) >= 8 {
				t.italicAngle = int16(int32(binary.BigEndian.Uint32(raw[4:])) >> 16)
			}
		}
	}
	if raw, err = ld.RawTable(opentype.MustNewTag("OS/2")); err == nil {
		// os2.fSType is unexported; fsType lives at byte offset 8 (after version, xAvgCharWidth, usWeightClass,
		// usWidthClass), read directly for the PDF CanEmbed check.
		if len(raw) >= os2FsTypeOffset+2 {
			t.fsType = binary.BigEndian.Uint16(raw[os2FsTypeOffset:])
		}
		// os2.usWinAscent/usWinDescent are unexported too, and they are the last of verticalMetrics' fallbacks for a
		// font whose hhea reports nothing. They close the version 0 table, so any table long enough to be a complete
		// one carries them.
		if len(raw) >= os2Version0Length {
			t.usWinAscent = binary.BigEndian.Uint16(raw[os2WinAscentOffset:])
			t.usWinDescent = binary.BigEndian.Uint16(raw[os2WinDescentOffset:])
		}
		if os2, _, err2 := tables.ParseOs2(raw); err2 == nil {
			t.os2 = &os2
			// OS/2 v2+ appends (after usWinDescent): ulCodePageRange1/2 (8 bytes), sxHeight, sCapHeight, usDefaultChar,
			// usBreakChar, usMaxContext. typesetting keeps those in HigherVersionData. The 0xFFFF sentinel is not a
			// version 65535 table (see usableOS2), so its trailing bytes are not those fields.
			if t.usableOS2() != nil && os2.Version >= 2 && len(os2.HigherVersionData) >= 12 {
				t.sxHght = int16(binary.BigEndian.Uint16(os2.HigherVersionData[8:]))
				t.sCapHgt = int16(binary.BigEndian.Uint16(os2.HigherVersionData[10:]))
			}
		}
	}
	// Color-glyph tables: COLR presence is a nonempty-table check (typesetting only keeps the parsed table when it is
	// valid — same outcome for well-formed fonts) plus a scan of the v0 base-glyph records, whose layer ranges the
	// parser does not validate and the lookup slices unchecked; the CPAL palette-0 colors convert BGRA color records to
	// Colors; bitmap strikes come from BitmapSizes (sbix needs hhea, per typesetting's own gate).
	if raw, err = ld.RawTable(opentype.MustNewTag("COLR")); err == nil && len(raw) > 0 {
		t.hasCOLR = true
		t.colr0BadGlyphs = colr0OutOfRangeGlyphs(raw)
	}
	if cpal := t.face.CPAL; len(cpal) > 0 {
		t.palette = make([]colorcore.Color, len(cpal[0]))
		for i, rec := range cpal[0] {
			t.palette[i] = colorcore.ARGB(rec.Alpha, rec.Red, rec.Green, rec.Blue)
		}
	}
	t.hasBitmaps = len(t.face.BitmapSizes()) > 0

	if raw, err = ld.RawTable(opentype.MustNewTag("name")); err == nil {
		if name, _, err2 := tables.ParseName(raw); err2 == nil {
			t.postScriptName = name.Name(6) // the font's PostScript name
		}
	}
	return t, nil
}

// computeStyle derives the Style from OS/2 (weight/width/slant), falling back to head.macStyle. The 0xFFFF sentinel
// version means the face has no usable OS/2 table (see faceData.usableOS2), so it takes the macStyle lane.
//
// fsSelection bit 9 (OBLIQUE) is honored at every version, as both FreeType (sfobjs.c, which maps it to its italic
// style flag) and Skia (SkFontHost_FreeType.cpp, which maps it to kOblique_Slant) do. The bit was only *defined* in
// version 4, but a face declaring an earlier version with it set is still saying it is oblique, and reading it as
// upright ranks an oblique face as an upright candidate in the font manager and drops StyleItalic from the PDF
// FontDescriptor.
func computeStyle(os2 *tables.Os2, head tables.Head) Style {
	weight := WeightNormal
	width := WidthNormal
	slant := SlantUpright
	if os2 != nil && os2.Version != os2NoTableVersion {
		if os2.USWeightClass != 0 {
			weight = int(os2.USWeightClass)
		}
		if os2.USWidthClass != 0 {
			width = int(os2.USWidthClass)
		}
		if os2.FsSelection&0x01 != 0 { // ITALIC
			slant = SlantItalic
		}
		if os2.FsSelection&0x200 != 0 { // OBLIQUE
			slant = SlantOblique
		}
	} else {
		if head.MacStyle&0x01 != 0 { // bold
			weight = WeightBold
		}
		if head.MacStyle&0x02 != 0 { // italic
			slant = SlantItalic
		}
	}
	return NewStyle(weight, width, slant)
}

// FamilyName returns the typeface's family name.
func (t *Typeface) FamilyName() string { return t.info.Family }

// Style returns the typeface's font style.
func (t *Typeface) Style() Style { return t.info.Style }

// UnitsPerEm returns the typeface's units-per-em (0 for the empty typeface).
func (t *Typeface) UnitsPerEm() int { return t.load().upem }

// IsFixedPitch reports whether the typeface is a fixed-pitch (monospace) font.
func (t *Typeface) IsFixedPitch() bool { return t.info.FixedPitch }

// CountGlyphs returns the number of glyphs in the typeface.
func (t *Typeface) CountGlyphs() int { return t.load().nGlyphs }

// UnicharToGlyph maps a single Unicode code point to a glyph ID, 0 when unmapped. Typeface's contract is thread-safety,
// so the lookup goes through the read-only Font cmap (safe for concurrent use), not the Face-level lookup, which
// memoizes into an unsynchronized per-Face cache (go-text documents Faces as NOT safe for concurrent use).
func (t *Typeface) UnicharToGlyph(unichar int32) uint16 { return t.load().unicharToGlyph(unichar) }

// unicharToGlyph is UnicharToGlyph.
func (t *faceData) unicharToGlyph(unichar int32) uint16 {
	if t.face == nil || unichar < 0 || unichar > 0x10FFFF {
		return 0
	}
	gid, ok := t.face.Font.NominalGlyph(unichar)
	if !ok || gid > 0xFFFF {
		return 0
	}
	return uint16(gid)
}

// UnicharsToGlyphs maps each Unicode code point in unichars to a glyph ID.
func (t *Typeface) UnicharsToGlyphs(unichars []int32, glyphs []uint16) {
	face := t.load()
	n := min(len(unichars), len(glyphs))
	for i := range n {
		glyphs[i] = face.unicharToGlyph(unichars[i])
	}
}

// TextToGlyphs decodes text (raw bytes in the given encoding, UTF-16/32 native little-endian) and maps each character
// to a glyph ID. It returns the number of glyphs the text represents; glyphs are written only when the slice is large
// enough. Invalid UTF-8/UTF-16 input returns -1.
func (t *Typeface) TextToGlyphs(text []byte, encoding TextEncoding, glyphs []uint16) int {
	if len(text) == 0 {
		return 0
	}
	count := CountTextElements(text, encoding)
	if count < 0 || count > len(glyphs) {
		return count
	}
	if encoding == TextEncodingGlyphID {
		for i := range count {
			glyphs[i] = uint16(text[2*i]) | uint16(text[2*i+1])<<8
		}
		return count
	}
	face := t.load()
	i := 0
	for g := range count {
		var uni int32
		switch encoding {
		case TextEncodingUTF8:
			uni, i = nextUTF8(text, i)
		case TextEncodingUTF16:
			uni, i = nextUTF16(text, i)
		default: // TextEncodingUTF32
			uni = int32(binary.LittleEndian.Uint32(text[i:]))
			i += 4
		}
		glyphs[g] = face.unicharToGlyph(uni)
	}
	return count
}

// TextEncoding identifies the byte encoding of a text buffer passed to TextToGlyphs and friends.
type TextEncoding int32

// TextEncoding values.
const (
	TextEncodingUTF8 TextEncoding = iota
	TextEncodingUTF16
	TextEncodingUTF32
	TextEncodingGlyphID
)

// CountTextElements returns the number of text elements (unichars or glyph IDs) in text under encoding. For
// UTF-8/UTF-16 it returns -1 on structurally invalid input (see the utf.go file comment: overlong forms, encoded
// surrogates, and code points above U+10FFFF are not rejected); UTF-32 and glyph IDs are counted by size alone.
func CountTextElements(text []byte, encoding TextEncoding) int {
	switch encoding {
	case TextEncodingUTF8:
		return countUTF8(text)
	case TextEncodingUTF16:
		return countUTF16(text)
	case TextEncodingUTF32:
		return len(text) >> 2
	case TextEncodingGlyphID:
		return len(text) >> 1
	}
	return 0
}
