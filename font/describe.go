// Copyright (c) 2026-2027 by Richard A. Wilkes. All rights reserved.
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, version 2.0. If a copy of the MPL was not distributed with
// this file, You can obtain one at http://mozilla.org/MPL/2.0/.
//
// This Source Code Form is "Incompatible With Secondary Licenses", as
// defined by the Mozilla Public License, version 2.0.

// Lightweight per-face description for the font manager and for the typeface itself: reads a face's family/style names,
// font style and fixed pitch directly from the OS/2, head, name, and post tables, without parsing the font. The
// family-name precedence follows go-text/typesetting's font.Describe (the WWS-aware rule fontscan uses to build its
// index families), so a display name always normalizes back to the fontscan footprint's family key; the style-name
// precedence is the same rule over the subfamily IDs (22 → 17 → 2). A typeface is made from the same description
// (inspectFace) and answers for its name, style and pitch from it, so a style set's listed styles always equal the
// styles of the typefaces it creates.
//
// FaceCoversRune* is the same idea for one cmap question — does this face really map this character? — so the font
// manager's character fallback can reject a candidate without parsing (and caching) the whole font.

package font

import (
	"bytes"
	"encoding/binary"
	"errors"
	"fmt"
	"os"

	tsfont "github.com/go-text/typesetting/font"
	"github.com/go-text/typesetting/font/opentype"
	"github.com/go-text/typesetting/font/opentype/tables"
)

// FaceInfo is the lightweight description of one face in a font file: the display family name, the style (subfamily)
// name, the resolved Style, and whether the face is fixed-pitch.
type FaceInfo struct {
	Family     string
	StyleName  string
	Style      Style
	FixedPitch bool
}

// DescribeFaceFile reads the description of face index within the font file at path without a full font parse (only the
// OS/2, head, name, and post tables are touched).
func DescribeFaceFile(path string, index int) (FaceInfo, error) {
	f, err := os.Open(path)
	if err != nil {
		return FaceInfo{}, err
	}
	defer f.Close() //nolint:errcheck // read-only file; close errors are irrelevant
	return describeFace(f, index)
}

// DescribeFaceData is DescribeFaceFile over in-memory font data.
func DescribeFaceData(data []byte, index int) (FaceInfo, error) {
	return describeFace(bytes.NewReader(data), index)
}

// faceLoader returns the loader of face index of src.
func faceLoader(src opentype.Resource, index int) (*opentype.Loader, error) {
	lds, err := opentype.NewLoaders(src)
	if err != nil {
		return nil, fmt.Errorf("font: parse: %w", err)
	}
	if index < 0 || index >= len(lds) {
		return nil, fmt.Errorf("font: collection index %d out of range (%d faces)", index, len(lds))
	}
	return lds[index], nil
}

func describeFace(src opentype.Resource, index int) (FaceInfo, error) {
	ld, err := faceLoader(src, index)
	if err != nil {
		return FaceInfo{}, err
	}
	return describeLoader(ld)
}

// describeLoader reads the description of ld's face.
func describeLoader(ld *opentype.Loader) (FaceInfo, error) {
	var head tables.Head
	raw, err := ld.RawTable(opentype.MustNewTag("head"))
	if err != nil {
		return FaceInfo{}, errors.New("font: missing head table")
	}
	if head, _, err = tables.ParseHead(raw); err != nil {
		return FaceInfo{}, fmt.Errorf("font: head: %w", err)
	}
	var os2 *tables.Os2
	if raw, err = ld.RawTable(opentype.MustNewTag("OS/2")); err == nil {
		if parsed, _, err2 := tables.ParseOs2(raw); err2 == nil {
			os2 = &parsed
		}
	}
	var info FaceInfo
	info.Style = computeStyle(os2, head)
	if raw, err = ld.RawTable(opentype.MustNewTag("post")); err == nil {
		info.FixedPitch = postIsFixedPitch(raw)
	}
	if raw, err = ld.RawTable(opentype.MustNewTag("name")); err == nil {
		if name, _, err2 := tables.ParseName(raw); err2 == nil {
			info.Family, info.StyleName = familyAndStyleNames(name, os2)
		}
	}
	return info, nil
}

// The post table's header, which every version of the table starts with: version (4 bytes), italicAngle (4),
// underlinePosition (2), underlineThickness (2), isFixedPitch (4), and the four memory usage fields (16).
const (
	postFixedPitchOffset = 12
	postHeaderLength     = 32
)

// postIsFixedPitch reads the isFixedPitch flag out of a raw post table, false for one too short to hold a header.
//
// tables.ParsePost is not used: version 2.0 of the table carries a glyph name for every glyph in the font, and parsing
// one allocates that whole string list, which a font manager describing its entire inventory would pay for on every
// face.
func postIsFixedPitch(raw []byte) bool {
	return len(raw) >= postHeaderLength && binary.BigEndian.Uint32(raw[postFixedPitchOffset:]) != 0
}

// inspectFace describes face index of src and checks that it will parse (checkParses), which is all a typeface needs
// to be made.
func inspectFace(src opentype.Resource, index int) (info FaceInfo, err error) {
	defer func() {
		if r := recover(); r != nil {
			info, err = FaceInfo{}, fmt.Errorf("%w: %v", errParserPanic, r)
		}
	}()
	ld, err := faceLoader(src, index)
	if err != nil {
		return FaceInfo{}, err
	}
	if info, err = describeLoader(ld); err != nil {
		return FaceInfo{}, err
	}
	if err = checkParses(ld); err != nil {
		return FaceInfo{}, fmt.Errorf("font: parse: %w", err)
	}
	return info, nil
}

// checkParses returns the error parseFace would return for ld's face, beyond those describeLoader reports. It reads
// only the tables tsfont.NewFont requires and leaves the rest, which are optional to NewFont and cannot make it fail,
// though one damaged in the wrong place can make it panic (errParserPanic).
//
// A typeface is made without being parsed, and this is what lets its maker still refuse a font that would not parse: a
// style match then moves on to the next best face instead of answering with one that turns out blank.
func checkParses(ld *opentype.Loader) error {
	if _, err := loaderCmap(ld); err != nil {
		return err
	}
	// NewFont prefers a bitmap-only font's 'bhed' to the 'head' that describeLoader read.
	if _, _, err := tsfont.LoadHeadTable(ld, nil); err != nil {
		return err
	}
	raw, err := ld.RawTable(opentype.MustNewTag("maxp"))
	if err != nil {
		return err
	}
	if _, _, err = tables.ParseMaxp(raw); err != nil {
		return err
	}
	return checkPalettes(ld)
}

// checkPalettes returns an error for a color font without a usable CPAL table. NewFont looks at CPAL only once COLR has
// parsed, so a font whose COLR does not parse needs none. That is asked last, as COLR can be large and CPAL is not.
func checkPalettes(ld *opentype.Loader) error {
	colrTag := opentype.MustNewTag("COLR")
	if !ld.HasTable(colrTag) {
		return nil
	}
	err := checkCPAL(ld)
	if err == nil {
		return nil
	}
	raw, colrErr := ld.RawTable(colrTag)
	if colrErr != nil {
		return nil // NewFont takes an unreadable COLR table for a missing one
	}
	if _, colrErr = tables.ParseCOLR(raw); colrErr != nil {
		return nil // and a malformed one too
	}
	return err
}

// checkCPAL returns an error unless ld's face has a CPAL table NewFont accepts: one with at least one palette, and every
// palette within the color records.
func checkCPAL(ld *opentype.Loader) error {
	raw, err := ld.RawTable(opentype.MustNewTag("CPAL"))
	if err != nil {
		return err
	}
	cpal, _, err := tables.ParseCPAL(raw)
	if err != nil {
		return err
	}
	if len(cpal.ColorRecordIndices) == 0 {
		return errors.New("empty CPAL table")
	}
	for _, start := range cpal.ColorRecordIndices {
		if int(start)+int(cpal.NumPaletteEntries) > len(cpal.ColorRecordsArray) {
			return errors.New("invalid CPAL table")
		}
	}
	return nil
}

// fsSelectionWWS is OS/2 fsSelection bit 8: the typographic family and subfamily names already delimit a WWS (weight,
// width, slope) family, so the explicit WWS names add nothing.
const fsSelectionWWS = 0x100

// familyAndStyleNames resolves a face's display family and style (subfamily) names from its name table, applying the
// WWS-aware precedence rules of typesetting's font.Describe (the same rule FreeType uses for face->family_name, which
// is what SkTypeface::getFamilyName reports): when OS/2 fsSelection bit 8 is set the typographic names already delimit
// the family, so the order is 16 → 1 and 17 → 2; otherwise the explicit WWS names win, giving 21 → 16 → 1 and
// 22 → 17 → 2. A typeface's FamilyName comes from its FaceInfo, so it always equals the family the font manager lists it
// under and keys MatchFamily by. tables.Name.Name applies the standard record-selection rules (favor Windows English,
// then Mac English/Roman, then Unicode).
func familyAndStyleNames(name tables.Name, os2 *tables.Os2) (family, styleName string) {
	if os2 != nil && os2.FsSelection&fsSelectionWWS != 0 {
		return firstName(name, 16, 1), firstName(name, 17, 2)
	}
	return firstName(name, 21, 16, 1), firstName(name, 22, 17, 2)
}

// FaceCoversRuneFile reports whether face index of the font file at path maps r through its own cmap to a real
// (nonzero) glyph. For a font that loads (see Typeface.LoadError) it answers exactly what
// NewTypefaceFromFile(path, index).UnicharToGlyph(r) != 0 answers, but touches only the 'cmap' and OS/2 tables and
// retains nothing: the font manager's character fallback verifies candidates with it, so rejecting a candidate costs a
// table read rather than a full font parse whose result is then cached for the life of the process. Anything that makes
// the answer unknowable — an unopenable or unparsable file, an out-of-range collection index, a missing or unusable
// cmap — reports false, matching the treatment of a face whose typeface fails to load.
func FaceCoversRuneFile(path string, index int, r rune) bool {
	f, err := os.Open(path)
	if err != nil {
		return false
	}
	defer f.Close() //nolint:errcheck // read-only file; close errors are irrelevant
	return faceCoversRune(f, index, r)
}

// FaceCoversRuneData is FaceCoversRuneFile over in-memory font data.
func FaceCoversRuneData(data []byte, index int, r rune) bool {
	return faceCoversRune(bytes.NewReader(data), index, r)
}

// maxCmapEntries bounds the walk over a face's cmap. A well-formed subtable maps each code point at most once, so the
// 0x110000 code points Unicode defines are all one can yield and no real font is truncated here. A malformed one is:
// typesetting's format-12/13 iterator walks a group one code point at a time and takes the group's length from
// EndCharCode-StartCharCode in unsigned arithmetic, so a single group declaring End == 0xFFFFFFFF — or an End just
// below its Start, which wraps to the same count — asks for 4.29e9 iterations and ~17 GB of appended runes, killing the
// process. typesetting's parse does not reject such a group the way FreeType's cmap validation does, so the walk is the
// only place left to bound it. Stopping early under-claims coverage, which is what a face with no usable cmap already
// reports (nil), and the font manager verifies every candidate through the face's own cmap before answering with it.
const maxCmapEntries = 0x110000

// FaceRunesData reports every rune face index of data maps to a real (nonzero) glyph through its own cmap, in the
// cmap's iteration order. It is FaceCoversRuneData asked about every character at once, reading the same two tables and
// retaining nothing else: a font manager built over in-memory data uses it for the rune coverage a system scan would
// take from its index, and gets an exact set where the scanned footprints over-claim (they count cmap entries that map
// to glyph 0). Anything that makes the answer unknowable — unparsable data, an out-of-range collection index, a missing
// or unusable cmap — yields nil, matching FaceCoversRuneData's treatment, and a cmap entry FaceCoversRuneData would
// reject — glyph 0, a glyph ID past the sfnt ceiling, or a code point outside Unicode (isCodePoint) — is not coverage
// here either. At most maxCmapEntries cmap entries are walked, which no well-formed cmap reaches. There is deliberately
// no file-backed twin: the file lane's coverage comes from the scan index.
func FaceRunesData(data []byte, index int) []rune {
	runes, _ := faceRunesData(data, index)
	return runes
}

// faceRunesData is FaceRunesData plus the number of cmap entries the walk examined. The bound is on entries examined
// rather than on runes returned, and the two differ whenever a filter drops an entry, so only the count reported here
// pins the bound: a malformed group's code points climb past U+10FFFF, where isCodePoint rejects every one of them, and
// an unbounded walk over such a group would return exactly the same runes as a bounded one after 4.29e9 iterations.
func faceRunesData(data []byte, index int) (runes []rune, walked int) {
	cmap, ok := faceCmap(bytes.NewReader(data), index)
	if !ok {
		return nil, 0
	}
	iter := cmap.Iter()
	for range maxCmapEntries {
		if !iter.Next() {
			break
		}
		walked++
		if r, gid := iter.Char(); gid != 0 && gid <= 0xFFFF && isCodePoint(r) {
			runes = append(runes, r)
		}
	}
	return runes, walked
}

// faceCoversRune resolves r the way Typeface.UnicharToGlyph does, through the same cmap (see faceCmap): a glyph ID no
// sfnt glyph store can hold counts as unmapped.
func faceCoversRune(src opentype.Resource, index int, r rune) bool {
	if !isCodePoint(r) {
		return false
	}
	cmap, ok := faceCmap(src, index)
	if !ok {
		return false
	}
	gid, found := cmap.Lookup(r)
	return found && gid != 0 && gid <= 0xFFFF
}

// isCodePoint reports whether r is a Unicode code point. Both coverage lanes gate on it, and must gate on it alike: a
// cmap subtable's code points are just 32-bit values (a format-12/13 group can declare any range at all), while
// everything downstream assumes a real code point — fontscan.RuneSet.Add, which fontmgr fills from FaceRunesData, pages
// on uint16(r>>8) and would fold 0x1000041 onto page 0 bit 0x41, making the index claim coverage of U+0041.
func isCodePoint(r rune) bool { return r >= 0 && r <= 0x10FFFF }

// faceCmap returns the cmap face index of src resolves characters through (loaderCmap). ok is false when the face has
// no usable cmap.
func faceCmap(src opentype.Resource, index int) (cmap tsfont.Cmap, ok bool) {
	ld, err := faceLoader(src, index)
	if err != nil {
		return nil, false
	}
	cmap, err = loaderCmap(ld)
	return cmap, err == nil
}

// loaderCmap returns the cmap ld's face resolves characters through, chosen the way typesetting's NewFont chooses it:
// the OS/2 font page selects the encoding and the chosen subtable is sanitized through ProcessCmap.
func loaderCmap(ld *opentype.Loader) (tsfont.Cmap, error) {
	// NewFont reads OS/2 for the font page with every error ignored; ParseOs2 fills nothing when it fails, so treating a
	// failed parse as a missing table (both leaving the zero table's FPNone) selects the same encoding it does.
	var fontPage tables.FontPage
	if raw, err := ld.RawTable(opentype.MustNewTag("OS/2")); err == nil {
		if os2, _, err2 := tables.ParseOs2(raw); err2 == nil {
			fontPage = os2.FontPage()
		}
	}
	raw, err := ld.RawTable(opentype.MustNewTag("cmap"))
	if err != nil {
		return nil, err
	}
	parsed, _, err := tables.ParseCmap(raw)
	if err != nil {
		return nil, err
	}
	best, _, err := tsfont.ProcessCmap(parsed, fontPage)
	if err != nil {
		return nil, err
	}
	return best, nil
}

func firstName(name tables.Name, ids ...tables.NameID) string {
	for _, id := range ids {
		if s := name.Name(id); s != "" {
			return s
		}
	}
	return ""
}

// NewTypefaceFromFile is NewTypefaceFromData for the font file at path, which it loads into memory.
func NewTypefaceFromFile(path string, index int) (*Typeface, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	return NewTypefaceFromData(data, index)
}

// NewTypefaceFromInstalledFile is NewTypefaceFromFile for a font file that stays in place, as an installed font's does:
// it reads only what identifies the font and what tells whether it will parse, and the typeface opens path again for the
// whole of it when its glyphs are first needed. That is how Skia's typefaces for installed fonts work too
// (SkTypeface_File), and what lets a font manager make one for every font of a system. If path does not lead to the file
// by then, the typeface has no glyphs (LoadError); a relative one is taken from the working directory of that moment.
func NewTypefaceFromInstalledFile(path string, index int) (*Typeface, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close() //nolint:errcheck // read-only file; close errors are irrelevant
	info, err := inspectFace(f, index)
	if err != nil {
		return nil, err
	}
	return newTypeface(info, func() ([]byte, error) { return os.ReadFile(path) }, index), nil
}
