// Copyright (c) 2026-2027 by Richard A. Wilkes. All rights reserved.
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, version 2.0. If a copy of the MPL was not distributed with
// this file, You can obtain one at http://mozilla.org/MPL/2.0/.
//
// This Source Code Form is "Incompatible With Secondary Licenses", as
// defined by the Mozilla Public License, version 2.0.

// Manager/StyleSet behavior tests over the checked-in test fonts (font/testdata), so the corpus is hermetic: no system
// fonts are touched. Coverage facts about the corpus (from the fonts' cmaps):
//
//	Roboto-Regular.ttf    family "Roboto"      (400,5,upright) "Regular"  covers NUL, CR, ASCII (215 runes)
//	DejaVuSans.subset.ttf family "Corpus Sans" (400,5,upright) "Book"     covers 'H' 'a' 'x'
//	test.ttc[0]           family "Test"        (400,5,upright) "Regular"  covers '!' '"' '0'-'4' 'A'
//	test.ttc[1]           family "Test"        (700,5,upright) "Bold"     covers '!'
//
// The sans face is really DejaVu Sans, renamed in memory because that name is a platform default family (see
// corpusSansFamily); no corpus family is a default on any GOOS, which is what TestCorpusHoldsNoPlatformDefaultFamily
// guards.
//
// Roboto's NUL/CR entries map real glyphs. The other three faces additionally carry a cmap4 sentinel segment mapping
// U+FFFF to glyph 0 (.notdef): go-text's scanner counts it into the footprint rune set, but it maps no real glyph — the
// character-fallback verification cases below rely on that.
//
// No test scans the system fonts by default: those that do are gated on CANVAS_FONTMGR_SYSTEM through
// requireSystemFonts, in this file and in capimigrated_test.go, and Default and DefaultWithError are otherwise
// exercised against a stubbed scan (stubSystemDefault).

package fontmgr

import (
	"bytes"
	"encoding/binary"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"sync"
	"testing"

	tsfont "github.com/go-text/typesetting/font"
	"github.com/go-text/typesetting/font/opentype"
	"github.com/go-text/typesetting/fontscan"
	"github.com/go-text/typesetting/language"
	"github.com/richardwilkes/canvas/font"
)

// newTestFaceRec builds a file-backed faceRec for one face of a testdata font, deriving the grouping key and rune
// coverage from the file exactly as the fontscan footprints would.
func newTestFaceRec(t *testing.T, file string, index int, langs ...string) *faceRec {
	t.Helper()
	path := "../font/testdata/" + file
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	f := newTestDataFaceRec(t, data, index, langs...)
	f.data, f.path = nil, path
	return f
}

// newTestDataFaceRec is newTestFaceRec over in-memory font bytes: the same derivation, against the data lane of every
// lazy read rather than the file lane.
func newTestDataFaceRec(t *testing.T, data []byte, index int, langs ...string) *faceRec {
	t.Helper()
	info, err := font.DescribeFaceData(data, index)
	if err != nil {
		t.Fatalf("face %d: describe: %v", index, err)
	}
	lds, err := opentype.NewLoaders(bytes.NewReader(data))
	if err != nil {
		t.Fatal(err)
	}
	ft, err := tsfont.NewFont(lds[index])
	if err != nil {
		t.Fatal(err)
	}
	var runes fontscan.RuneSet
	iter := ft.Cmap.Iter()
	for iter.Next() {
		r, _ := iter.Char()
		runes.Add(r)
	}
	var langSet fontscan.LangSet
	for _, lang := range langs {
		id, ok := language.NewLangID(language.NewLanguage(lang))
		if !ok {
			t.Fatalf("unknown test language %q", lang)
		}
		langSet.Add(id)
	}
	return &faceRec{
		key:    tsfont.NormalizeFamily(info.Family),
		data:   data,
		index:  index,
		runes:  runes,
		langs:  langSet,
		approx: info.Style,
	}
}

// corpusSansFamily is the family the corpus's sans face carries. The face is really DejaVu Sans, the first entry of
// defaultFamilies() on every non-darwin, non-windows GOOS; under its own name it would land in the default-family tier
// there, leaving the first-visible-family fallback and the family-sorted tie-break unexercised on those legs. Renaming
// it to a name no platform defaults to puts the same branches under test on every GOOS. The replacement is the same
// length as the original (the rename overwrites the name strings in place) and still normalizes below "roboto", so the
// corpus's family order is unchanged.
const corpusSansFamily = "Corpus Sans"

// newSansFaceRec builds the corpus's sans face: DejaVuSans.subset.ttf renamed to corpusSansFamily. The rename lives in
// memory — the checked-in font is untouched — so the face is data-backed, which also keeps the data lane of the lazy
// reads under test alongside the file lane the rest of the corpus uses.
func newSansFaceRec(t *testing.T, langs ...string) *faceRec {
	t.Helper()
	data, err := os.ReadFile("../font/testdata/DejaVuSans.subset.ttf")
	if err != nil {
		t.Fatal(err)
	}
	f := newTestDataFaceRec(t, renameSfntFamily(t, data, "DejaVu Sans", corpusSansFamily), 0, langs...)
	if want := tsfont.NormalizeFamily(corpusSansFamily); f.key != want {
		t.Fatalf("the renamed sans face keys as %q, want %q", f.key, want)
	}
	return f
}

// sfntTable returns tag's table bytes within a single-font sfnt file, as a slice aliasing data.
func sfntTable(t *testing.T, data []byte, tag string) []byte {
	t.Helper()
	for i := range int(binary.BigEndian.Uint16(data[4:])) {
		rec := 12 + i*16
		if string(data[rec:rec+4]) != tag {
			continue
		}
		off := int(binary.BigEndian.Uint32(data[rec+8:]))
		return data[off : off+int(binary.BigEndian.Uint32(data[rec+12:]))]
	}
	t.Fatalf("%s table not found", tag)
	return nil
}

// sfntWithShortTable returns a copy of a single-font sfnt in which tag's table ends four bytes early.
func sfntWithShortTable(t *testing.T, data []byte, tag string) []byte {
	t.Helper()
	out := slices.Clone(data)
	for i := range int(binary.BigEndian.Uint16(out[4:])) {
		if rec := out[12+i*16:]; string(rec[:4]) == tag {
			binary.BigEndian.PutUint32(rec[12:], binary.BigEndian.Uint32(rec[12:])-4)
			return out
		}
	}
	t.Fatalf("%s table not found", tag)
	return nil
}

// sfntWithoutTable returns a copy of a single-font sfnt with tag's table directory record removed: the records after it
// shift down by one 16-byte entry and numTables drops by one. Table data stays where it was, so no offset has to be
// rewritten and the dropped table's bytes simply become unreferenced.
func sfntWithoutTable(t *testing.T, data []byte, tag string) []byte {
	t.Helper()
	out := bytes.Clone(data)
	count := int(binary.BigEndian.Uint16(out[4:]))
	for i := range count {
		rec := 12 + i*16
		if string(out[rec:rec+4]) != tag {
			continue
		}
		copy(out[rec:], out[rec+16:12+count*16])
		binary.BigEndian.PutUint16(out[4:], uint16(count-1))
		return out
	}
	t.Fatalf("%s table not found", tag)
	return nil
}

// renameSfntFamily returns a copy of a single-font sfnt in which each family-name record (name IDs 21, 16 and 1, which
// font.DescribeFaceData's family precedence reads) that currently reads from is rewritten to to. Both names must be
// ASCII and the same length, so every name string keeps its byte length in the UTF-16BE and single-byte encodings alike
// and no offset in the table moves; records sharing a rewritten string (the full name and unique ID commonly alias the
// family name) are rewritten with it.
func renameSfntFamily(t *testing.T, data []byte, from, to string) []byte {
	t.Helper()
	if len(from) != len(to) {
		t.Fatalf("%q and %q differ in length; the rewrite must not move a name-table offset", from, to)
	}
	out := bytes.Clone(data)
	tab := sfntTable(t, out, "name")
	strOff := int(binary.BigEndian.Uint16(tab[4:]))
	renamed := 0
	for i := range int(binary.BigEndian.Uint16(tab[2:])) {
		rec := 6 + i*12
		switch binary.BigEndian.Uint16(tab[rec+6:]) { // nameID
		case 1, 16, 21:
		default:
			continue
		}
		// Platform 1 (Macintosh) encodes one byte per character; the Unicode and Windows platforms use UTF-16BE.
		wide := binary.BigEndian.Uint16(tab[rec:]) != 1
		off := strOff + int(binary.BigEndian.Uint16(tab[rec+10:]))
		s := tab[off : off+int(binary.BigEndian.Uint16(tab[rec+8:]))]
		if !bytes.Equal(s, encodeSfntName(from, wide)) {
			continue
		}
		copy(s, encodeSfntName(to, wide))
		renamed++
	}
	if renamed == 0 {
		t.Fatalf("no family-name record reads %q", from)
	}
	return out
}

// corpusSymbolFamily is the family the corpus's symbol-encoded face carries. Like corpusSansFamily it is a rename of
// DejaVu Sans, so it is the same length as "DejaVu Sans" (renameSfntFamily rewrites the name strings in place) and
// still normalizes below "roboto", and it is a default family on no platform.
const corpusSymbolFamily = "Corpus Syms"

// newSymbolFaceRec builds the corpus's symbol-encoded face: DejaVuSans.subset.ttf renamed to corpusSymbolFamily with
// its cmap moved into the U+F000 page (see symbolizeSfntCmap), so 'H', 'a' and 'x' resolve only through the remap every
// resolver applies to a symbol cmap — and the face's recorded rune coverage, built by iterating the raw subtable, holds
// none of them.
func newSymbolFaceRec(t *testing.T, langs ...string) *faceRec {
	t.Helper()
	data := renameSfntFamily(t, readTestFontData(t, "DejaVuSans.subset.ttf"), "DejaVu Sans", corpusSymbolFamily)
	f := newTestDataFaceRec(t, symbolizeSfntCmap(t, data), 0, langs...)
	if want := tsfont.NormalizeFamily(corpusSymbolFamily); f.key != want {
		t.Fatalf("the symbol face keys as %q, want %q", f.key, want)
	}
	return f
}

// symbolizeSfntCmap returns a copy of a single-font sfnt whose cmap is a Microsoft *symbol* cmap: the (3,1) Unicode BMP
// encoding record becomes (3,0), and every character its format-4 subtable maps moves up into the U+F000 page, each
// segment's idDelta compensating so the glyph IDs are unchanged. That is the shape a symbol font really ships
// (Wingdings, Webdings, Symbol): nothing below U+F000 is in the cmap, and U+0000–U+00FF resolves through the U+F0xx
// remap instead. Every edit is in place, so no table offset moves and no checksum has to be recomputed.
func symbolizeSfntCmap(t *testing.T, data []byte) []byte {
	t.Helper()
	out := bytes.Clone(data)
	tab := sfntTable(t, out, "cmap")
	patched := 0
	for i := range int(binary.BigEndian.Uint16(tab[2:])) {
		rec := 4 + i*8
		if binary.BigEndian.Uint16(tab[rec:]) != 3 || binary.BigEndian.Uint16(tab[rec+2:]) != 1 {
			continue
		}
		binary.BigEndian.PutUint16(tab[rec+2:], 0) // Unicode BMP (3,1) becomes symbol (3,0)
		sub := tab[binary.BigEndian.Uint32(tab[rec+4:]):]
		if format := binary.BigEndian.Uint16(sub); format != 4 {
			t.Fatalf("cmap record %d is format %d, want 4", i, format)
		}
		// Format 4 lays out endCode[segCount], a reserved pad, then startCode, idDelta and idRangeOffset. idRangeOffset
		// is relative to its own slot and indexes by (c - startCode), so shifting a segment leaves it alone.
		segX2 := int(binary.BigEndian.Uint16(sub[6:]))
		endCode, startCode, idDelta := 14, 16+segX2, 16+2*segX2
		for s := 0; s < segX2; s += 2 {
			end := binary.BigEndian.Uint16(sub[endCode+s:])
			if end == 0xFFFF { // the required terminating segment stays where it is
				continue
			}
			if end >= symbolPUAPage {
				t.Fatalf("a cmap segment ending at U+%04X does not fit below the U+F000 page", end)
			}
			binary.BigEndian.PutUint16(sub[endCode+s:], end+symbolPUAPage)
			binary.BigEndian.PutUint16(sub[startCode+s:], binary.BigEndian.Uint16(sub[startCode+s:])+symbolPUAPage)
			binary.BigEndian.PutUint16(sub[idDelta+s:], binary.BigEndian.Uint16(sub[idDelta+s:])-symbolPUAPage)
		}
		patched++
	}
	if patched == 0 {
		t.Fatal("no (3,1) cmap record to symbolize")
	}
	return out
}

// encodeSfntName encodes an ASCII name-table string, either as UTF-16BE or as one byte per character.
func encodeSfntName(s string, wide bool) []byte {
	if !wide {
		return []byte(s)
	}
	out := make([]byte, 0, len(s)*2)
	for _, r := range s {
		out = binary.BigEndian.AppendUint16(out, uint16(r))
	}
	return out
}

// readTestFontData returns the raw bytes of a font in the shared corpus, for the in-memory (data-backed) faces.
func readTestFontData(t *testing.T, file string) []byte {
	t.Helper()
	data, err := os.ReadFile("../font/testdata/" + file)
	if err != nil {
		t.Fatal(err)
	}
	return data
}

// newTestManager builds the standard four-face corpus manager: Roboto tagged "en", Corpus Sans tagged "fr".
func newTestManager(t *testing.T) *Manager {
	t.Helper()
	return newManager([]*faceRec{
		newTestFaceRec(t, "Roboto-Regular.ttf", 0, "en"),
		newSansFaceRec(t, "fr"),
		newTestFaceRec(t, "test.ttc", 0),
		newTestFaceRec(t, "test.ttc", 1),
	})
}

func TestCorpusHoldsNoPlatformDefaultFamily(t *testing.T) {
	// No corpus family may be one of this platform's default families, or the default-family branches of
	// lookupOrDefault and matchCoveringTiered would answer the empty-family and character-fallback cases instead of the
	// first-visible-family fallback and the family-sorted tie-break those cases are written for (see corpusSansFamily).
	m := newTestManager(t)
	for _, name := range defaultFamilies() {
		if fam := m.byKey[tsfont.NormalizeFamily(name)]; fam != nil {
			t.Errorf("the corpus holds %q, one of this platform's default families %v", name, defaultFamilies())
		}
	}
}

// familyOf names a matched typeface's family for a failure message, where "nil" is one of the answers.
func familyOf(tf *font.Typeface) string {
	if tf == nil {
		return "nil"
	}
	return tf.FamilyName()
}

func styleTriple(s font.Style) (weight, width, slant int) {
	return s.Weight(), s.Width(), int(s.Slant())
}

func TestManagerEnumeration(t *testing.T) {
	m := newTestManager(t)
	if got := m.CountFamilies(); got != 3 {
		t.Fatalf("CountFamilies = %d, want 3", got)
	}
	// Families sort by normalized key: corpussans < roboto < test.
	want := []string{corpusSansFamily, "Roboto", "Test"}
	for i, name := range want {
		if got := m.FamilyName(i); got != name {
			t.Errorf("FamilyName(%d) = %q, want %q", i, got, name)
		}
	}
	for _, idx := range []int{-1, 3} {
		if got := m.FamilyName(idx); got != "" {
			t.Errorf("FamilyName(%d) = %q, want \"\"", idx, got)
		}
	}
	// Every enumerated name round-trips through MatchFamily (the iteration invariant unison relies on: FamilyName(i) →
	// MatchFamily(name) finds the same family).
	for i := range m.CountFamilies() {
		if got := m.MatchFamily(m.FamilyName(i)).Count(); got < 1 {
			t.Errorf("MatchFamily(FamilyName(%d)) count = %d, want >= 1", i, got)
		}
	}
}

func TestManagerMatchFamily(t *testing.T) {
	m := newTestManager(t)
	if got := m.MatchFamily("Test").Count(); got != 2 {
		t.Errorf("MatchFamily(Test) count = %d, want 2", got)
	}
	// Normalized lookup: case- and space-insensitive.
	for _, name := range []string{"test", "TEST", "Te st"} {
		if got := m.MatchFamily(name).Count(); got != 2 {
			t.Errorf("MatchFamily(%q) count = %d, want 2", name, got)
		}
	}
	// Unknown families produce an empty, non-nil set (MatchFamily never returns nil).
	set := m.MatchFamily("Non Existing Family Name")
	if set == nil {
		t.Fatal("MatchFamily(unknown) = nil")
	}
	if got := set.Count(); got != 0 {
		t.Errorf("MatchFamily(unknown) count = %d, want 0", got)
	}
	if tf := set.MatchStyle(font.NormalStyle()); tf != nil {
		t.Errorf("empty set MatchStyle != nil")
	}
	// An empty name requests the platform default family, as MatchFamilyStyle does with it (see
	// TestManagerMatchFamilyEmptyNameResolvesTheDefault); only a manager with no families at all answers it empty.
	if got := m.MatchFamily("").Count(); got == 0 {
		t.Error(`MatchFamily("") resolved no default family`)
	}
	if set = newManager(nil).MatchFamily(""); set == nil || set.Count() != 0 {
		t.Errorf(`empty manager MatchFamily("") = %v, want an empty, non-nil set`, set)
	}
}

func TestManagerMatchFamilyEmptyNameResolvesTheDefault(t *testing.T) {
	// MatchFamily and MatchFamilyStyle document the same contract for an empty (a host's null) family name — the
	// default system family — so both must answer out of the same family. Keying a corpus face to the platform's own
	// first default name puts lookupOrDefault's default-family branch, rather than its first-visible-family fallback,
	// under the test on every GOOS.
	defaults := defaultFamilies()
	dflt := newTestFaceRec(t, "test.ttc", 1) // the bold face, so the answering face is identifiable by style name
	dflt.key = tsfont.NormalizeFamily(defaults[0])
	m := newManager([]*faceRec{newTestFaceRec(t, "Roboto-Regular.ttf", 0), dflt})
	set := m.MatchFamily("")
	if got := set.Count(); got != 1 {
		t.Fatalf(`MatchFamily("") count = %d, want 1 (the default family's one face)`, got)
	}
	if _, name := set.Style(0); name != "Bold" {
		t.Errorf(`MatchFamily("") holds the %q face, want the default family's Bold face`, name)
	}
	viaSet := set.MatchStyle(font.NormalStyle())
	viaStyle := m.MatchFamilyStyle("", font.NormalStyle())
	if viaSet == nil || viaSet != viaStyle {
		t.Errorf(`MatchFamily("").MatchStyle() = %s, MatchFamilyStyle("") = %s: the two disagree`,
			familyOf(viaSet), familyOf(viaStyle))
	}
	// They keep agreeing in the four-face corpus, which holds no default family on any platform, so the other branch —
	// the first-visible-family fallback — is what answers there.
	m = newTestManager(t)
	viaSet, viaStyle = m.MatchFamily("").MatchStyle(font.NormalStyle()), m.MatchFamilyStyle("", font.NormalStyle())
	if viaSet == nil || viaSet != viaStyle {
		t.Errorf(`corpus MatchFamily("").MatchStyle() = %s, MatchFamilyStyle("") = %s`,
			familyOf(viaSet), familyOf(viaStyle))
	}
}

func TestManagerCharacterFallbackScoresDefaultsInOrder(t *testing.T) {
	// defaultFamilies is a search order, not one pool: the first default family present answers whenever it covers the
	// character, even when a later default family holds the better style match. Keying corpus faces to the platform's
	// own default names — over a corpus that holds none of them under its own names — makes the tiers testable on every
	// GOOS.
	defaults := defaultFamilies()
	first := newTestFaceRec(t, "Roboto-Regular.ttf", 0) // regular weight: a near miss for a bold request
	first.key = tsfont.NormalizeFamily(defaults[0])
	second := newTestFaceRec(t, "test.ttc", 1) // the exact bold match, covering '!'
	second.key = tsfont.NormalizeFamily(defaults[1])
	m := newManager([]*faceRec{newSansFaceRec(t), second, first})
	if tf := m.MatchFamilyStyleCharacter("", font.BoldStyle(), nil, '!'); tf == nil || tf.FamilyName() != "Roboto" {
		t.Errorf("bold '!' = %s, want Roboto, the first default family's regular face (the second default is an exact "+
			"style match, but it is second)", familyOf(tf))
	}
	// The non-default families still rank below every default: Corpus Sans covers 'x' and ties Roboto on style, but the
	// default-family tier answers first.
	if tf := m.MatchFamilyStyleCharacter("", font.NormalStyle(), nil, 'x'); tf == nil || tf.FamilyName() != "Roboto" {
		t.Errorf("normal 'x' = %s, want the default family's Roboto over the non-default Corpus Sans", familyOf(tf))
	}
	// A default family that does not cover the character drops out and the next default in the order answers — still
	// ahead of the non-default families that cover it too.
	first = newTestFaceRec(t, "test.ttc", 1) // covers '!' and nothing else
	first.key = tsfont.NormalizeFamily(defaults[0])
	second = newTestFaceRec(t, "Roboto-Regular.ttf", 0)
	second.key = tsfont.NormalizeFamily(defaults[1])
	m = newManager([]*faceRec{newSansFaceRec(t), second, first})
	if tf := m.MatchFamilyStyleCharacter("", font.NormalStyle(), nil, 'x'); tf == nil || tf.FamilyName() != "Roboto" {
		t.Errorf("normal 'x' = %s, want the second default family's Roboto (the first does not cover it)", familyOf(tf))
	}
}

func TestNewFromData(t *testing.T) {
	// The in-memory manager: every lazy read — display metadata, the coverage probe, the typeface load — has to answer
	// out of the blob the face came with, since none of these faces has a file behind it.
	m := NewFromData(readTestFontData(t, "Roboto-Regular.ttf"), readTestFontData(t, "test.ttc"),
		[]byte("not a font"), nil)
	// Unparsable blobs are skipped, and the collection contributes both of its faces to one family.
	if got := m.CountFamilies(); got != 2 {
		t.Fatalf("CountFamilies = %d, want 2 (Roboto and Test)", got)
	}
	for i, want := range []string{"Roboto", "Test"} {
		if got := m.FamilyName(i); got != want {
			t.Errorf("FamilyName(%d) = %q, want %q", i, got, want)
		}
	}
	for _, f := range m.all {
		if f.path != "" {
			t.Fatalf("data-backed face %q carries the path %q", f.key, f.path)
		}
		if len(f.data) == 0 {
			t.Fatalf("data-backed face %q carries no data", f.key)
		}
	}
	set := m.MatchFamily("Test")
	if got := set.Count(); got != 2 {
		t.Fatalf("MatchFamily(Test) count = %d, want 2", got)
	}
	for i, want := range []struct {
		name   string
		weight int
	}{{name: "Regular", weight: 400}, {name: "Bold", weight: 700}} {
		style, name := set.Style(i)
		if name != want.name || style.Weight() != want.weight {
			t.Errorf("Style(%d) = %q weight %d, want %q weight %d", i, name, style.Weight(), want.name, want.weight)
		}
	}
	tf := m.MatchFamilyStyle("Test", font.BoldStyle())
	if tf == nil || tf.FamilyName() != "Test" || tf.Style().Weight() != 700 {
		t.Errorf("MatchFamilyStyle(Test, bold) = %s, want the bold Test face parsed out of the blob", familyOf(tf))
	}
	// Character fallback runs over the coverage NewFromData read from each cmap: only Roboto has 'x' here.
	if tf = m.MatchFamilyStyleCharacter("Test", font.NormalStyle(), nil, 'x'); tf == nil ||
		tf.FamilyName() != "Roboto" {
		t.Errorf("fallback for 'x' = %s, want Roboto", familyOf(tf))
	}
	// That coverage is exact where a scan footprint over-claims: the test.ttc faces' cmap4 sentinel segment maps U+FFFF
	// to glyph 0, so no face here even claims the rune.
	for _, f := range m.all {
		if f.runes.Contains(0xFFFF) {
			t.Errorf("face %q claims the U+FFFF .notdef sentinel", f.key)
		}
	}
	if tf = m.MatchFamilyStyleCharacter("", font.NormalStyle(), nil, 0xFFFF); tf != nil {
		t.Errorf("fallback for the U+FFFF sentinel = %s, want nil", familyOf(tf))
	}
	// Nothing usable supplied: an empty manager, never nil.
	if got := NewFromData([]byte("not a font")).CountFamilies(); got != 0 {
		t.Errorf("garbage-only CountFamilies = %d, want 0", got)
	}
	if got := NewFromData().CountFamilies(); got != 0 {
		t.Errorf("no-blob CountFamilies = %d, want 0", got)
	}
}

// TestNewFromDataCoverageUnderClaimsRemappedCmaps pins that NewFromData's per-face cmap read removes the scan
// footprints' over-claim (see TestNewFromData) but not the under-claim: it iterates the raw subtable, so a
// symbol-encoded face records the U+F000 page and nothing below it, while every resolver answers U+0020–U+00FF out of
// that page. faceRec.claims is what keeps the candidate filter wide enough.
func TestNewFromDataCoverageUnderClaimsRemappedCmaps(t *testing.T) {
	data := symbolizeSfntCmap(t, renameSfntFamily(t, readTestFontData(t, "DejaVuSans.subset.ttf"),
		"DejaVu Sans", corpusSymbolFamily))
	runes := font.FaceRunesData(data, 0)
	if len(runes) == 0 {
		t.Fatal("the symbolized face records no coverage at all")
	}
	probe := []rune{'H', 'a', 'x'} // the three characters DejaVuSans.subset.ttf carries
	for _, r := range probe {
		if slices.Contains(runes, r) {
			t.Errorf("the recorded coverage holds U+%04X; the cmap was not moved into the U+F000 page", r)
		}
		if !slices.Contains(runes, symbolPUAPage+r) {
			t.Errorf("the recorded coverage lacks U+%04X, which is where the symbolized cmap keys it",
				symbolPUAPage+r)
		}
	}
	m := NewFromData(data)
	tf := m.MatchFamilyStyle(corpusSymbolFamily, font.NormalStyle())
	if tf == nil {
		t.Fatalf("MatchFamilyStyle(%s) found no face", corpusSymbolFamily)
	}
	for _, r := range probe {
		// The premise: the face really does resolve the character the set omits.
		if tf.UnicharToGlyph(r) == 0 {
			t.Fatalf("the face does not resolve U+%04X after all; the case is vacuous", r)
		}
		if got := m.MatchFamilyStyleCharacter("", font.NormalStyle(), nil, r); got == nil ||
			got.FamilyName() != corpusSymbolFamily {
			t.Errorf("fallback for U+%04X = %s, want the symbol face, whose recorded set omits it",
				r, familyOf(got))
		}
	}
}

// TestNewFromDataSkipsFacesItCannotName covers NewFromData's per-face skip, which the whole-blob garbage cases cannot
// reach: a blob opentype.NewLoaders accepts can still hold a face whose lightweight description fails, or one that
// carries no family name. Both must be dropped rather than grouped: a face admitted with an empty key becomes an
// unnamed family that MatchFamily("") could resolve to as the platform default, with nothing but the empty key for a
// name.
func TestNewFromDataSkipsFacesItCannotName(t *testing.T) {
	roboto := readTestFontData(t, "Roboto-Regular.ttf")
	for _, c := range []struct {
		name string
		data []byte
	}{
		// The description itself fails: go-text's parse needs head for the units per em.
		{name: "no head table", data: sfntWithoutTable(t, roboto, "head")},
		// The description succeeds and names nothing: every family-name record lives in the name table.
		{name: "no name table", data: sfntWithoutTable(t, roboto, "name")},
	} {
		t.Run(c.name, func(t *testing.T) {
			// The premise: the blob really does parse as a font collection, so the face reaches the per-face skip
			// rather than the per-blob one.
			if _, err := opentype.NewLoaders(bytes.NewReader(c.data)); err != nil {
				t.Fatalf("the blob no longer loads at all (%v); the per-face skip is not under test", err)
			}
			m := NewFromData(c.data)
			if got := len(m.all); got != 0 {
				t.Errorf("the manager holds %d faces, want 0", got)
			}
			if fam := m.byKey[""]; fam != nil {
				t.Errorf("an unnamed family group was created, holding %d faces", len(fam.faces))
			}
			if got := m.CountFamilies(); got != 0 {
				t.Errorf("CountFamilies = %d, want 0", got)
			}
			if set := m.MatchFamily(""); set == nil || set.Count() != 0 {
				t.Errorf(`MatchFamily("") = %v, want an empty, non-nil set`, set)
			}

			// Alongside a usable blob, the skip must cost only the unusable face: the good one still groups, and the
			// empty name must not have become a family the default lookup can reach.
			m = NewFromData(c.data, roboto)
			if got := m.CountFamilies(); got != 1 {
				t.Fatalf("CountFamilies = %d, want 1 (Roboto alone)", got)
			}
			if got := m.FamilyName(0); got != "Roboto" {
				t.Errorf("FamilyName(0) = %q, want Roboto", got)
			}
			if m.byKey[""] != nil {
				t.Error("an unnamed family group was created beside the usable one")
			}
			if tf := m.MatchFamilyStyle("", font.NormalStyle()); tf == nil || tf.FamilyName() != "Roboto" {
				t.Errorf(`MatchFamilyStyle("") = %s, want Roboto`, familyOf(tf))
			}
		})
	}
}

// TestFaceRecCoversMemoSurvivesInterleavedRunes covers the memo behind covers (see coverMemoSize for why a single-entry
// memo is not enough).
//
// A data-backed face makes the memo directly observable: swapping the face's bytes for garbage after the probes leaves
// a memoized verdict as the only way any answer can still come back true.
func TestFaceRecCoversMemoSurvivesInterleavedRunes(t *testing.T) {
	roboto := readTestFontData(t, "Roboto-Regular.ttf")
	covered := []rune{'a', 'b', 'c', 'd', 'e', 'f', 'g', 'h'}
	uncovered := []rune{0x4E00, 0x4E01, 0x4E02, 0x4E03} // Roboto carries ASCII, no CJK

	f := newTestDataFaceRec(t, roboto, 0)
	// Interleaved, the arrangement a single-entry memo cannot survive: each uncovered probe would evict the covered
	// verdict before it.
	for i, r := range covered {
		if !f.covers(r) {
			t.Fatalf("Roboto does not cover U+%04X; the corpus assumption is wrong", r)
		}
		if i < len(uncovered) {
			if f.covers(uncovered[i]) {
				t.Fatalf("Roboto covers U+%04X; the corpus assumption is wrong", uncovered[i])
			}
		}
	}
	f.data = []byte("not a font")
	for _, r := range covered {
		if !f.covers(r) {
			t.Errorf("U+%04X was re-probed rather than remembered: %d distinct runes must fit the memo",
				r, len(covered)+len(uncovered))
		}
	}
	// Non-vacuity: the bytes really are unreadable now, so the answers above came from the memo and not from a probe.
	if f.covers('z') {
		t.Fatal("a never-probed rune still resolved; the face's bytes were not actually invalidated")
	}

	// The memo is bounded and evicts oldest-first (see coverMemoSize).
	g := newTestDataFaceRec(t, roboto, 0)
	all := make([]rune, 0, coverMemoSize+1)
	for r := 'a'; len(all) < coverMemoSize+1; r++ {
		all = append(all, r)
		if !g.covers(r) {
			t.Fatalf("Roboto does not cover U+%04X; pick a different run", r)
		}
	}
	if g.coverLen != coverMemoSize {
		t.Errorf("after %d distinct probes the memo holds %d entries, want the %d cap",
			len(all), g.coverLen, coverMemoSize)
	}
	g.data = []byte("not a font")
	// Newest first: reading an evicted rune would re-probe and write its (false) verdict back into the ring.
	for _, r := range all[1:] {
		if !g.covers(r) {
			t.Errorf("U+%04X fell out of the memo, but it is one of the newest %d runes probed", r, coverMemoSize)
		}
	}
	if g.covers(all[0]) {
		t.Errorf("U+%04X survived %d newer probes; the memo is not bounded at %d",
			all[0], coverMemoSize, coverMemoSize)
	}
}

func TestManagerStyleSet(t *testing.T) {
	m := newTestManager(t)
	set := m.MatchFamily("Test")
	wantStyles := []struct {
		name                string
		weight, width, slnt int
	}{
		{name: "Regular", weight: 400, width: 5, slnt: 0},
		{name: "Bold", weight: 700, width: 5, slnt: 0},
	}
	for i, want := range wantStyles {
		style, name := set.Style(i)
		w, wd, sl := styleTriple(style)
		if w != want.weight || wd != want.width || sl != want.slnt || name != want.name {
			t.Errorf("Style(%d) = (%d,%d,%d) %q, want (%d,%d,%d) %q", i, w, wd, sl, name,
				want.weight, want.width, want.slnt, want.name)
		}
		tf := set.CreateTypeface(i)
		if tf == nil {
			t.Fatalf("CreateTypeface(%d) = nil", i)
		}
		// The listed style always equals the created typeface's style (both derive from the same OS/2 read).
		if tf.Style() != style {
			t.Errorf("CreateTypeface(%d).Style() = %v, want %v", i, tf.Style(), style)
		}
		if got := tf.FamilyName(); got != "Test" {
			t.Errorf("CreateTypeface(%d).FamilyName() = %q, want Test", i, got)
		}
	}
	for _, idx := range []int{-1, 2} {
		if tf := set.CreateTypeface(idx); tf != nil {
			t.Errorf("CreateTypeface(%d) != nil", idx)
		}
		// Style documents its own out-of-range contract: the normal style and no name. The empty name is what
		// distinguishes it from the in-range faces, both of which have one.
		if style, name := set.Style(idx); style != font.NormalStyle() || name != "" {
			t.Errorf("Style(%d) = %v %q, want the normal style and no name", idx, style, name)
		}
	}
	// And on the empty set, where every index is out of range.
	if style, name := (&StyleSet{}).Style(0); style != font.NormalStyle() || name != "" {
		t.Errorf("empty set Style(0) = %v %q, want the normal style and no name", style, name)
	}
	// MatchStyle: exact weights match; thin prefers the lighter face (CSS3 weight rules).
	for _, c := range []struct {
		pattern    font.Style
		wantWeight int
	}{
		{pattern: font.NormalStyle(), wantWeight: 400},
		{pattern: font.BoldStyle(), wantWeight: 700},
		{pattern: font.NewStyle(font.WeightThin, font.WidthNormal, font.SlantUpright), wantWeight: 400},
		{pattern: font.NewStyle(font.WeightBlack, font.WidthNormal, font.SlantUpright), wantWeight: 700},
		{pattern: font.BoldItalicStyle(), wantWeight: 700}, // no italics in the set: weight decides
	} {
		tf := set.MatchStyle(c.pattern)
		if tf == nil {
			t.Fatalf("MatchStyle(%v) = nil", c.pattern)
		}
		if got := tf.Style().Weight(); got != c.wantWeight {
			t.Errorf("MatchStyle weight = %d, want %d", got, c.wantWeight)
		}
	}
}

func TestManagerMatchFamilyStyle(t *testing.T) {
	m := newTestManager(t)
	if tf := m.MatchFamilyStyle("Test", font.BoldStyle()); tf == nil || tf.Style().Weight() != 700 {
		t.Errorf("MatchFamilyStyle(Test, bold) = %v", tf)
	}
	if tf := m.MatchFamilyStyle("Roboto", font.BoldStyle()); tf == nil || tf.Style().Weight() != 400 {
		t.Errorf("MatchFamilyStyle(Roboto, bold) should return the only face")
	}
	// Unknown families are nil (the CoreText host's failed CTFontDescriptorCreateMatchingFontDescriptor, the fontconfig
	// host's FontFamilyNameMatches rejection).
	if tf := m.MatchFamilyStyle("Non Existing Family Name", font.NormalStyle()); tf != nil {
		t.Errorf("MatchFamilyStyle(unknown) != nil")
	}
	if tf := m.MatchFamilyStyle("ῢ ΰ ῤ ῦ ῧ Ῠ Ῡ Ὺ Ύ Ῥ ῲ ῳ ῴ ῶ ῷ Ὸ Ό Ὼ Ώ ῼ", font.NormalStyle()); tf != nil {
		t.Errorf("MatchFamilyStyle(case-folding torture name) != nil")
	}
	// The empty name requests the platform default family; no corpus family is one of the defaults on any GOOS
	// (TestCorpusHoldsNoPlatformDefaultFamily), so lookupOrDefault's first-visible-family fallback answers with Corpus
	// Sans everywhere.
	tf := m.MatchFamilyStyle("", font.NormalStyle())
	if tf == nil || tf.FamilyName() != corpusSansFamily {
		t.Errorf("MatchFamilyStyle(\"\") = %s, want the first family", familyOf(tf))
	}
	// An empty manager returns nil for everything.
	empty := newManager(nil)
	if tf = empty.MatchFamilyStyle("", font.NormalStyle()); tf != nil {
		t.Errorf("empty manager MatchFamilyStyle != nil")
	}
	if got := empty.CountFamilies(); got != 0 {
		t.Errorf("empty manager CountFamilies = %d", got)
	}
}

func TestManagerMatchFamilyStyleCharacter(t *testing.T) {
	m := newTestManager(t)
	match := func(family string, style font.Style, bcp47 []string, ch int32) *font.Typeface {
		t.Helper()
		return m.MatchFamilyStyleCharacter(family, style, bcp47, ch)
	}
	// The named family wins when it covers the character; style picks the face within it.
	if tf := match("Test", font.NormalStyle(), nil, '!'); tf == nil || tf.Style().Weight() != 400 {
		t.Errorf("(Test, normal, '!') = %v, want the regular face", tf)
	}
	if tf := match("Test", font.BoldStyle(), nil, '!'); tf == nil || tf.Style().Weight() != 700 {
		t.Errorf("(Test, bold, '!') = %v, want the bold face", tf)
	}
	// 'A' is only in the regular face: the bold request still lands on the covering face.
	if tf := match("Test", font.BoldStyle(), nil, 'A'); tf == nil || tf.Style().Weight() != 400 {
		t.Errorf("(Test, bold, 'A') = %v, want the regular face", tf)
	}
	// The family does not cover 'x': fall back to the global scan. Roboto and Corpus Sans tie on style, and the
	// family-sorted candidate order makes Corpus Sans (first) win.
	if tf := match("Test", font.NormalStyle(), nil, 'x'); tf == nil || tf.FamilyName() != corpusSansFamily {
		t.Errorf("(Test, normal, 'x') = %s, want Corpus Sans", familyOf(tf))
	}
	// No family: same global scan.
	if tf := match("", font.NormalStyle(), nil, 'x'); tf == nil || tf.FamilyName() != corpusSansFamily {
		t.Errorf("(\"\", normal, 'x') = %s, want Corpus Sans", familyOf(tf))
	}
	// BCP-47: the most significant tag is last; 'x' is covered by both tagged fonts.
	if tf := match("", font.NormalStyle(), []string{"fr", "en"}, 'x'); tf == nil || tf.FamilyName() != "Roboto" {
		t.Errorf("bcp47 [fr en] = %v, want Roboto (en most significant)", tf)
	}
	if tf := match("", font.NormalStyle(), []string{"en", "fr"}, 'x'); tf == nil || tf.FamilyName() != corpusSansFamily {
		t.Errorf("bcp47 [en fr] = %s, want Corpus Sans (fr most significant)", familyOf(tf))
	}
	// Unmatched tags fall through to the next most significant, then to the unrestricted scan.
	if tf := match("", font.NormalStyle(), []string{"en", "ja"}, 'x'); tf == nil || tf.FamilyName() != "Roboto" {
		t.Errorf("bcp47 [en ja] = %v, want Roboto (ja unmatched, en next)", tf)
	}
	if tf := match("", font.NormalStyle(), []string{"ja"}, 'x'); tf == nil || tf.FamilyName() != corpusSansFamily {
		t.Errorf("bcp47 [ja] = %s, want Corpus Sans (unrestricted scan)", familyOf(tf))
	}
	// A derived language tag maps to its primary ("fr-CA" → "fr").
	if tf := match("", font.NormalStyle(), []string{"fr-CA"}, 'x'); tf == nil || tf.FamilyName() != corpusSansFamily {
		t.Errorf("bcp47 [fr-CA] = %s, want Corpus Sans", familyOf(tf))
	}
	// Roboto maps NUL to a real glyph, so even character 0 resolves (the coverage sets decide, no special-casing of
	// control characters).
	if tf := match("", font.NormalStyle(), nil, 0); tf == nil || tf.FamilyName() != "Roboto" {
		t.Errorf("(\"\", normal, NUL) = %v, want Roboto", tf)
	}
	// No font covers U+4E2D: nil per the documented contract (the CoreText host would return the family font instead).
	if tf := match("", font.NormalStyle(), nil, 0x4E2D); tf != nil {
		t.Errorf("uncovered character = %v, want nil", tf)
	}
	// Footprint-only coverage is not coverage: the sans face and both Test faces carry the cmap4 sentinel segment
	// mapping U+FFFF to glyph 0, which the footprint rune sets count but no host does (see matchCovering). The verified
	// answer is nil, in the global scan and within a named family alike.
	if tf := match("", font.NormalStyle(), nil, 0xFFFF); tf != nil {
		t.Errorf("footprint-only coverage (U+FFFF sentinel) = %v, want nil", tf)
	}
	if tf := match("Test", font.NormalStyle(), nil, 0xFFFF); tf != nil {
		t.Errorf("footprint-only coverage in named family = %v, want nil", tf)
	}
	// A face whose footprint claims a rune its cmap does not really map (the fontconfig-leg CI machines'
	// DejaVuSans-ExtraLight maps NUL to glyph 0) is skipped in rank order and the genuinely covering face answers, even
	// though the liar ranks first (family-sorted tie-break, as in the 'x' cases above).
	liar := newSansFaceRec(t)
	liar.runes.Add(0)
	m2 := newManager([]*faceRec{liar, newTestFaceRec(t, "Roboto-Regular.ttf", 0)})
	if tf := m2.MatchFamilyStyleCharacter("", font.NormalStyle(), nil, 0); tf == nil || tf.FamilyName() != "Roboto" {
		t.Errorf("lying footprint for NUL = %v, want the genuinely covering Roboto", tf)
	}
	// Invalid code points are nil regardless of coverage.
	for _, ch := range []int32{0xD800, 0xDFFF, 0x110000, 0x1FFFFF, -1} {
		if tf := match("Test", font.NormalStyle(), nil, ch); tf != nil {
			t.Errorf("invalid character %#x = %v, want nil", ch, tf)
		}
	}
}

// langSetOf builds the fontscan language set for the given BCP-47 tags.
func langSetOf(t *testing.T, langs ...string) fontscan.LangSet {
	t.Helper()
	var set fontscan.LangSet
	for _, lang := range langs {
		id, ok := language.NewLangID(language.NewLanguage(lang))
		if !ok {
			t.Fatalf("unknown test language %q", lang)
		}
		set.Add(id)
	}
	return set
}

func TestManagerMatchCharacterBCP47Fallthrough(t *testing.T) {
	// A BCP-47 tag whose candidates all fail the cmap verification (or fail to load) must not fail closed: the search
	// continues with the next less-significant tag and then the unrestricted scan, exactly as the named-family pass
	// does. The contract promises nil only when no known font covers the character.
	roboto := func() *faceRec { return newTestFaceRec(t, "Roboto-Regular.ttf", 0, "en") }
	// A liar: the footprint claims NUL (as the fontconfig-leg CI machines' DejaVuSans-ExtraLight does) but its cmap
	// maps NUL to glyph 0. Roboto maps NUL to a real glyph.
	newLiar := func(langs ...string) *faceRec {
		f := newSansFaceRec(t, langs...)
		f.runes.Add(0)
		return f
	}
	m := newManager([]*faceRec{newLiar("fr"), roboto()})
	if tf := m.MatchFamilyStyleCharacter("", font.NormalStyle(), []string{"en", "fr"}, 0); tf == nil ||
		tf.FamilyName() != "Roboto" {
		t.Errorf("bcp47 [en fr] with a lying fr candidate = %v, want Roboto (fall through to en)", tf)
	}
	// The genuinely covering face carries no language tag at all: the unrestricted scan must still find it.
	m = newManager([]*faceRec{newLiar("fr"), newTestFaceRec(t, "Roboto-Regular.ttf", 0)})
	if tf := m.MatchFamilyStyleCharacter("", font.NormalStyle(), []string{"fr"}, 0); tf == nil ||
		tf.FamilyName() != "Roboto" {
		t.Errorf("bcp47 [fr] with a lying fr candidate = %v, want Roboto (unrestricted scan)", tf)
	}
	// Same for a candidate that cannot be loaded: the footprint claims 'x' but the file has vanished.
	ghost := &faceRec{
		key:    "ghost",
		path:   "../font/testdata/does-not-exist.ttf",
		runes:  newSansFaceRec(t).runes,
		langs:  langSetOf(t, "fr"),
		approx: font.NormalStyle(),
	}
	m = newManager([]*faceRec{ghost, roboto()})
	if tf := m.MatchFamilyStyleCharacter("", font.NormalStyle(), []string{"en", "fr"}, 'x'); tf == nil ||
		tf.FamilyName() != "Roboto" {
		t.Errorf("bcp47 [en fr] with an unloadable fr candidate = %v, want Roboto (fall through to en)", tf)
	}
	// Falling through never invents coverage: when nothing genuinely covers the character the answer is still nil.
	m = newManager([]*faceRec{newLiar("fr"), newTestFaceRec(t, "test.ttc", 0, "en")})
	if tf := m.MatchFamilyStyleCharacter("", font.NormalStyle(), []string{"en", "fr"}, 0); tf != nil {
		t.Errorf("bcp47 [en fr] with no genuine coverage = %v, want nil", tf)
	}
	// A tag with a genuinely covering candidate still wins over the less significant ones (no over-eager fall-through).
	m = newManager([]*faceRec{newSansFaceRec(t, "fr"), roboto()})
	if tf := m.MatchFamilyStyleCharacter("", font.NormalStyle(), []string{"en", "fr"}, 'x'); tf == nil ||
		tf.FamilyName() != corpusSansFamily {
		t.Errorf("bcp47 [en fr] = %s, want Corpus Sans (fr most significant and covering)", familyOf(tf))
	}
}

// TestManagerMatchCharacterUnparseableBCP47Tags covers the guard in front of the tag pass. The tags the other cases
// pass ("ja") are valid language IDs that match no font's language set, so they restrict the candidate set to nothing
// and fall through further down; only a tag language.NewLangID cannot resolve is skipped before any candidate set is
// built. Callers hand these in (a hint list assembled from a locale string, an attribute read out of a document), so
// the guard must neither panic nor return nil instead of continuing to the next tag.
func TestManagerMatchCharacterUnparseableBCP47Tags(t *testing.T) {
	// The premise, since which strings NewLangID rejects is its business: these fail to parse, while the empty and
	// punctuation-only tags below do not (they resolve to language ID 0, so they restrict the candidate set rather than
	// being skipped). Both shapes have to fall through.
	unparseable := []string{"zz", "x-y-z"}
	for _, tag := range unparseable {
		if _, ok := language.NewLangID(language.NewLanguage(tag)); ok {
			t.Fatalf("%q parses as a language after all; the unparseable-tag guard is not under test", tag)
		}
	}
	for _, tag := range []string{"", "@@@"} {
		if _, ok := language.NewLangID(language.NewLanguage(tag)); !ok {
			t.Logf("%q no longer parses; it now takes the unparseable-tag guard too", tag)
		}
	}
	m := newManager([]*faceRec{newSansFaceRec(t, "fr"), newTestFaceRec(t, "Roboto-Regular.ttf", 0, "en")})
	// Nothing but unusable tags: the unrestricted scan answers, where Corpus Sans and Roboto tie on style and the
	// family-sorted order puts Corpus Sans first.
	for _, tags := range [][]string{{"zz"}, {"x-y-z"}, {""}, {"@@@"}, {"zz", "x-y-z"}, {"", "zz"}} {
		if tf := m.MatchFamilyStyleCharacter("", font.NormalStyle(), tags, 'x'); tf == nil ||
			tf.FamilyName() != corpusSansFamily {
			t.Errorf("bcp47 %v for 'x' = %s, want Corpus Sans (the unrestricted scan)", tags, familyOf(tf))
		}
	}
	// A usable tag beside them still decides, whichever side of it they sit on: skipping a tag must not consume the
	// pass, and must not shift which of the remaining tags is the most significant.
	for _, c := range []struct {
		want string
		tags []string
	}{
		{tags: []string{"zz", "en"}, want: "Roboto"},
		{tags: []string{"en", "zz"}, want: "Roboto"},
		{tags: []string{"fr", "zz", "en"}, want: "Roboto"},
		{tags: []string{"en", "zz", "fr"}, want: corpusSansFamily},
	} {
		if tf := m.MatchFamilyStyleCharacter("", font.NormalStyle(), c.tags, 'x'); tf == nil ||
			tf.FamilyName() != c.want {
			t.Errorf("bcp47 %v for 'x' = %s, want %s", c.tags, familyOf(tf), c.want)
		}
	}
	// And they never invent coverage: a character no font maps is still nil.
	if tf := m.MatchFamilyStyleCharacter("", font.NormalStyle(), unparseable, 0x4E2D); tf != nil {
		t.Errorf("bcp47 %v for an uncovered character = %s, want nil", unparseable, familyOf(tf))
	}
}

func TestManagerCharacterFallbackSymbolCmapRemap(t *testing.T) {
	// A symbol-encoded face keys its characters in the U+F000 private-use page, and every resolver also answers
	// U+0000–U+00FF from that page (see symbolPUAPage). Neither rune set the manager can carry sees the remap, so the
	// candidate filters have to widen for it (faceRec.claims); otherwise the set vetoes every ASCII/Latin-1 character
	// of every symbol font before covers is asked.
	syms := newSymbolFaceRec(t)
	// The premise, so none of the cases below can go vacuous: the recorded coverage holds the U+F0xx page and nothing
	// below it, while the face really does map 'a'.
	if syms.runes.Contains('a') {
		t.Fatal("the symbol face's recorded coverage holds 'a'; the remap lane is not under test")
	}
	if !syms.runes.Contains(symbolPUAPage + 'a') {
		t.Fatal("the symbol face's recorded coverage does not hold U+F061; the cmap was not moved into the U+F000 page")
	}
	if !syms.covers('a') {
		t.Fatal("the symbol face's cmap does not map 'a' through the U+F000 remap")
	}
	// The named-family pass: the family really covers 'a', so it answers rather than falling through to the scan.
	m := newManager([]*faceRec{newSymbolFaceRec(t), newTestFaceRec(t, "Roboto-Regular.ttf", 0)})
	if tf := m.MatchFamilyStyleCharacter(corpusSymbolFamily, font.NormalStyle(), nil, 'a'); tf == nil ||
		tf.FamilyName() != corpusSymbolFamily {
		t.Errorf("(%s, normal, 'a') = %s, want the symbol face, which maps 'a' through U+F061",
			corpusSymbolFamily, familyOf(tf))
	}
	// The unrestricted cross-family scan: the symbol face is the only one covering 'a' at all.
	m = newManager([]*faceRec{newSymbolFaceRec(t), newTestFaceRec(t, "test.ttc", 1)})
	if tf := m.MatchFamilyStyleCharacter("", font.NormalStyle(), nil, 'a'); tf == nil ||
		tf.FamilyName() != corpusSymbolFamily {
		t.Errorf("(\"\", normal, 'a') = %s, want the symbol face", familyOf(tf))
	}
	// The character it genuinely maps nothing for stays uncovered: widening the filter to the U+F000 page must not
	// invent coverage of the whole Latin-1 range.
	if tf := m.MatchFamilyStyleCharacter("", font.NormalStyle(), nil, 'b'); tf != nil {
		t.Errorf("(\"\", normal, 'b') = %s, want nil (U+F062 is in no cmap here)", familyOf(tf))
	}
	// The BCP-47 pass restricts the candidate set with the same filter, so a tagged symbol face must survive it.
	m = newManager([]*faceRec{newSymbolFaceRec(t, "fr"), newTestFaceRec(t, "Roboto-Regular.ttf", 0, "en")})
	if tf := m.MatchFamilyStyleCharacter("", font.NormalStyle(), []string{"fr"}, 'a'); tf == nil ||
		tf.FamilyName() != corpusSymbolFamily {
		t.Errorf("bcp47 [fr] for 'a' = %s, want the symbol face (the fr candidate set must not be empty)",
			familyOf(tf))
	}
	// The widened filter is still only a filter: a face claiming the U+F000-page code point without a symbol cmap
	// behind it is rejected by covers in rank order, exactly as a lying footprint is. The claimer is the bold face and
	// the request is bold, so it is scored first and its rejection is what lets Roboto answer.
	liar := newTestFaceRec(t, "test.ttc", 1)
	liar.runes.Add(symbolPUAPage + 'a')
	m = newManager([]*faceRec{liar, newTestFaceRec(t, "Roboto-Regular.ttf", 0)})
	if tf := m.MatchFamilyStyleCharacter("", font.BoldStyle(), nil, 'a'); tf == nil || tf.FamilyName() != "Roboto" {
		t.Errorf("bold 'a' with a U+F061-claiming non-symbol face = %s, want Roboto", familyOf(tf))
	}
}

// TestStyleSetPitchIsAskedWithoutParsing asks every face of a family whether it is monospaced, as a font picker does of
// a whole system's, and checks that no font was parsed for it: a parsed font stays for the life of the manager, so a
// picker that had each parsed would keep every font on the machine in memory. The files are removed before anything asks
// for a glyph, so a typeface that has glyphs then had parsed its font already.
func TestStyleSetPitchIsAskedWithoutParsing(t *testing.T) {
	proportional := readTestFontData(t, "Roboto-Regular.ttf")
	fixed := slices.Clone(proportional)
	binary.BigEndian.PutUint32(sfntTable(t, fixed, "post")[12:], 1) // isFixedPitch
	dir := t.TempDir()
	files := [][]byte{proportional, fixed}
	recs := make([]*faceRec, 0, len(files))
	for i, data := range files {
		rec := newTestDataFaceRec(t, data, 0)
		rec.data, rec.path = nil, filepath.Join(dir, fmt.Sprintf("face%d.ttf", i))
		if err := os.WriteFile(rec.path, data, 0o600); err != nil {
			t.Fatal(err)
		}
		recs = append(recs, rec)
	}
	set := newManager(recs).MatchFamily("Roboto")
	if set.Count() != len(recs) {
		t.Fatalf("the family has %d faces, want %d", set.Count(), len(recs))
	}
	for i, want := range []bool{false, true} {
		if got := set.CreateTypeface(i).IsFixedPitch(); got != want {
			t.Errorf("face %d: IsFixedPitch = %v, want %v", i, got, want)
		}
	}
	for i, rec := range recs {
		if err := os.Remove(rec.path); err != nil {
			t.Fatal(err)
		}
		if n := set.CreateTypeface(i).CountGlyphs(); n != 0 {
			t.Errorf("face %d was parsed to answer for its pitch: it has %d glyphs with its file gone", i, n)
		}
	}
}

// TestStyleSetPassesOverAFaceThatStoppedLoading checks that a match does not stay with a typeface that was made while its
// font could be read, as a font picker has every one made, and could not load it when its glyphs were needed. The next
// best face answers instead.
func TestStyleSetPassesOverAFaceThatStoppedLoading(t *testing.T) {
	gone := newTestFaceRec(t, "Roboto-Regular.ttf", 0)
	gone.path = filepath.Join(t.TempDir(), "gone.ttf")
	if err := os.WriteFile(gone.path, readTestFontData(t, "Roboto-Regular.ttf"), 0o600); err != nil {
		t.Fatal(err)
	}
	next := newTestFaceRec(t, "Roboto-Regular.ttf", 0) // ranks behind gone only by coming second
	m := newManager([]*faceRec{gone, next})
	set := m.MatchFamily("Roboto")
	first, second := set.CreateTypeface(0), set.CreateTypeface(1)
	if first == nil || second == nil || set.MatchStyle(font.NormalStyle()) != first {
		t.Fatal("the match is not the first face to begin with")
	}
	// Asked while the file is there, covers keeps its answer, so the match for 'x' below gets past it to the face's
	// typeface, which is what has to turn the face down. Otherwise covers would, for not finding the file.
	if !gone.covers('x') {
		t.Fatal("the first face does not cover 'x' to begin with")
	}
	if err := os.Remove(gone.path); err != nil {
		t.Fatal(err)
	}
	if n := first.CountGlyphs(); n != 0 {
		t.Fatalf("the first face has %d glyphs with its file gone", n)
	}
	if tf := set.MatchStyle(font.NormalStyle()); tf != second {
		t.Errorf("the match is %s, want the second face", familyOf(tf))
	}
	if tf := m.MatchFamilyStyleCharacter("Roboto", font.NormalStyle(), nil, 'x'); tf != second {
		t.Errorf("the match for 'x' is %s, want the second face", familyOf(tf))
	}
	if set.CreateTypeface(0) != nil {
		t.Error("CreateTypeface still returns the face")
	}
}

// madeTypefaces counts the manager's faces whose typeface has been made. Character fallback asks a typeface it makes for
// a glyph, so each of these is cached with its parsed font, the whole file's bytes included, for the life of the
// manager. Safe to read directly: the caller is the only goroutine touching the manager.
func madeTypefaces(m *Manager) int {
	n := 0
	for _, f := range m.all {
		if f.tf != nil {
			n++
		}
	}
	return n
}

func TestManagerCharacterFallbackLoadsOnlyTheAnswer(t *testing.T) {
	// Character-fallback candidates are verified from their cmap alone (faceRec.covers). Asking their typefaces instead
	// retained one fully parsed font — file bytes included — per rejected candidate for the life of the manager, and the
	// footprint rune sets over-claim exactly the characters that reject the most candidates (U+0000/U+FFFF .notdef
	// sentinels), so a single call could retain most of a system inventory.
	m := newTestManager(t)
	// U+FFFF: the sans face and both test.ttc faces claim it in their footprints via the cmap4 sentinel segment and
	// none of them maps it. The answer is nil, and no candidate may be loaded to establish that.
	if tf := m.MatchFamilyStyleCharacter("", font.NormalStyle(), nil, 0xFFFF); tf != nil {
		t.Fatalf("footprint-only coverage (U+FFFF) = %v, want nil", tf)
	}
	if n := madeTypefaces(m); n != 0 {
		t.Errorf("%d typefaces cached rejecting 3 lying footprints, want 0", n)
	}
	// The same walk with a real answer at the end of it: the higher-ranked liar (family-sorted, so it is scored first)
	// must be rejected without a load, and only the answering face ends up cached.
	liar := newSansFaceRec(t)
	liar.runes.Add(0)
	roboto := newTestFaceRec(t, "Roboto-Regular.ttf", 0)
	m2 := newManager([]*faceRec{liar, roboto})
	if tf := m2.MatchFamilyStyleCharacter("", font.NormalStyle(), nil, 0); tf == nil || tf.FamilyName() != "Roboto" {
		t.Fatalf("NUL = %v, want the genuinely covering Roboto", tf)
	}
	if liar.tf != nil {
		t.Error("the rejected candidate's typeface was loaded and cached")
	}
	if roboto.tf == nil {
		t.Error("the answering candidate's typeface was not cached")
	}
	if n := madeTypefaces(m2); n != 1 {
		t.Errorf("%d typefaces cached, want 1 (the answer only)", n)
	}
	// The named-family pass verifies the same way: "Test" claims U+FFFF in both its faces and maps it in neither.
	m3 := newTestManager(t)
	if tf := m3.MatchFamilyStyleCharacter("Test", font.NormalStyle(), nil, 0xFFFF); tf != nil {
		t.Fatalf("footprint-only coverage in a named family = %v, want nil", tf)
	}
	if n := madeTypefaces(m3); n != 0 {
		t.Errorf("%d typefaces cached rejecting a named family's lying footprints, want 0", n)
	}
}

// TestManagerCharacterFallbackVerifiesTheLoadedFace covers matchCovering's re-check of the typeface itself. The cmap
// probe reads only the cmap and OS/2 tables while a typeface needs more, so a face can pass the probe and still not load.
// Without the re-check such a face would set the match to nil or to a typeface with no glyphs, and stop the walk, even
// though lower-ranked faces genuinely cover the character.
//
// The unloadable candidates the vanished-file cases use are rejected one step earlier, at covers, which cannot find the
// file, so they do not reach this branch. TestStyleSetPassesOverAFaceThatStoppedLoading does, by having covers answer
// while the file is still there.
func TestManagerCharacterFallbackVerifiesTheLoadedFace(t *testing.T) {
	// The cmap is untouched in both, so the probe answers exactly as it does for the unmodified font. go-text's parse
	// needs head for the units per em, which is checked when the typeface is made. Glyphs that run past the end of
	// glyf are found only by parsing the font, so there the typeface is made and then has no glyphs.
	roboto := readTestFontData(t, "Roboto-Regular.ttf")
	t.Run("refused", func(t *testing.T) {
		testFallbackPastBrokenFace(t, sfntWithoutTable(t, roboto, "head"), false)
	})
	t.Run("without glyphs", func(t *testing.T) {
		testFallbackPastBrokenFace(t, sfntWithShortTable(t, roboto, "glyf"), true)
	})
}

// testFallbackPastBrokenFace runs the character fallback's passes over a copy of Roboto that does not load, and whose
// typeface can or cannot be made.
func testFallbackPastBrokenFace(t *testing.T, data []byte, made bool) {
	t.Helper()
	newBroken := func(key string) *faceRec {
		var runes fontscan.RuneSet
		for _, r := range font.FaceRunesData(data, 0) {
			runes.Add(r)
		}
		return &faceRec{key: key, data: data, runes: runes, approx: font.NormalStyle()}
	}
	// The premise, so none of the cases below can go vacuous: the face claims 'x', its cmap really maps it, and it
	// still cannot be loaded.
	const brokenKey = "corpusbroken" // sorts before "roboto", so the broken face is the first candidate of every tie
	broken := newBroken(brokenKey)
	if !broken.claims('x') || !broken.covers('x') {
		t.Fatal("the broken face's cmap no longer answers for 'x'; the case cannot reach the re-check")
	}
	if tf := broken.typeface(); (tf != nil) != made || (tf != nil && tf.UnicharToGlyph('x') != 0) {
		t.Fatalf("the broken face's typeface is %s, or it loads; the case cannot reach the re-check", familyOf(tf))
	}

	// The broken face is a copy of Roboto with its names intact, so an answer is told apart by the rec that made it,
	// not by its family name.
	which := func(tf *font.Typeface, loadable *faceRec) string {
		switch {
		case tf == nil:
			return "nil"
		case tf == loadable.typeface():
			return "the loadable face"
		default:
			return "the broken face"
		}
	}

	// The cross-family scan: the broken face is scored first and its rejection is what lets Roboto answer.
	roboto := newTestFaceRec(t, "Roboto-Regular.ttf", 0, "en")
	m := newManager([]*faceRec{newBroken(brokenKey), roboto})
	if tf := m.MatchFamilyStyleCharacter("", font.NormalStyle(), nil, 'x'); tf == nil || tf != roboto.typeface() {
		t.Errorf("cross-family fallback for 'x' = %s, want the loadable face: a candidate that passes the probe but "+
			"fails to load must not stop the walk", which(tf, roboto))
	}
	// The BCP-47 pass restricts the candidate set and then walks the same function, so it falls through the same way.
	brokenTagged := newBroken(brokenKey)
	brokenTagged.langs = langSetOf(t, "en")
	robotoTagged := newTestFaceRec(t, "Roboto-Regular.ttf", 0, "en")
	m = newManager([]*faceRec{brokenTagged, robotoTagged})
	if tf := m.MatchFamilyStyleCharacter("", font.NormalStyle(), []string{"en"}, 'x'); tf == nil ||
		tf != robotoTagged.typeface() {
		t.Errorf("bcp47 [en] for 'x' = %s, want the loadable face", which(tf, robotoTagged))
	}
	// And the named-family pass, which walks matchCovering over one family's faces with the table-read style rather
	// than the footprint one. The loadable face is the only thing that can answer, so a nil here is the whole failure.
	loadable := newTestFaceRec(t, "Roboto-Regular.ttf", 0)
	m = newManager([]*faceRec{newBroken(loadable.key), loadable})
	tf := m.MatchFamilyStyleCharacter("Roboto", font.NormalStyle(), nil, 'x')
	if tf == nil || tf != loadable.typeface() {
		t.Errorf("named-family fallback for 'x' = %s, want the family's loadable face", which(tf, loadable))
	}
	// Falling through never invents coverage: with the unloadable face the only candidate, the answer is still nil.
	m = newManager([]*faceRec{newBroken(brokenKey)})
	if tf = m.MatchFamilyStyleCharacter("", font.NormalStyle(), nil, 'x'); tf != nil {
		t.Errorf("fallback with only an unloadable candidate = %s, want nil", familyOf(tf))
	}
}

func TestFaceRecCovers(t *testing.T) {
	// covers answers from the cmap without loading the typeface, and its memo must not let one rune's verdict answer
	// for another.
	f := newTestFaceRec(t, "Roboto-Regular.ttf", 0)
	for i := range 2 {
		if !f.covers('A') {
			t.Errorf("pass %d: Roboto does not cover 'A'", i)
		}
		if f.covers(0x4E2D) {
			t.Errorf("pass %d: Roboto covers U+4E2D", i)
		}
		if !f.covers('A') {
			t.Errorf("pass %d: Roboto does not cover 'A' on re-probe", i)
		}
	}
	if f.tf != nil {
		t.Error("covers loaded the typeface")
	}
	// The in-memory branch (a faceRec with data rather than a path) answers identically.
	data, err := os.ReadFile("../font/testdata/Roboto-Regular.ttf")
	if err != nil {
		t.Fatal(err)
	}
	inMem := &faceRec{key: "roboto", data: data}
	if !inMem.covers('A') || inMem.covers(0x4E2D) {
		t.Error("in-memory face disagrees with the file-backed one")
	}
	// An unloadable face covers nothing rather than reporting the footprint's claim.
	ghost := &faceRec{key: "ghost", path: "../font/testdata/does-not-exist.ttf"}
	if ghost.covers('A') {
		t.Error("a vanished file reported coverage")
	}
}

func TestManagerUnloadableFace(t *testing.T) {
	// A face whose file has vanished since the scan: metadata falls back to the footprint aspect, typeface creation
	// fails, and style matching skips it in rank order rather than failing.
	ghost := &faceRec{
		key:    "test",
		path:   "../font/testdata/does-not-exist.ttf",
		approx: font.BoldStyle(),
	}
	realFace := newTestFaceRec(t, "test.ttc", 0)
	m := newManager([]*faceRec{ghost, realFace})
	set := m.MatchFamily("Test")
	if got := set.Count(); got != 2 {
		t.Fatalf("count = %d, want 2", got)
	}
	if style, name := set.Style(0); style != font.BoldStyle() || name != "" {
		t.Errorf("ghost Style() = %v %q, want approx bold and no name", style, name)
	}
	if tf := set.CreateTypeface(0); tf != nil {
		t.Errorf("ghost CreateTypeface != nil")
	}
	// The bold pattern scores the ghost first, but the loadable regular face must answer.
	tf := set.MatchStyle(font.BoldStyle())
	if tf == nil || tf.Style().Weight() != 400 {
		t.Errorf("MatchStyle(bold) = %v, want the loadable regular face", tf)
	}
	// A family made only of unloadable faces can never produce a typeface and has no display name of its own, so it
	// stays out of the enumeration rather than offering a picker an entry labeled with the internal normalized key.
	ghostOnly := newManager([]*faceRec{{key: "ghost", path: "nope.ttf"}})
	if got := ghostOnly.CountFamilies(); got != 0 {
		t.Errorf("CountFamilies = %d, want 0 (the family can name no face)", got)
	}
	if got := ghostOnly.FamilyName(0); got != "" {
		t.Errorf("ghost family name = %q, want %q", got, "")
	}
	// It stays matchable by name, where the normalized key is all Name() has left to answer with.
	if got := ghostOnly.MatchFamily("ghost").Count(); got != 1 {
		t.Errorf("MatchFamily(\"ghost\").Count() = %d, want 1", got)
	}
	if got := ghostOnly.families[0].Name(); got != "ghost" {
		t.Errorf("Family.Name() = %q, want the key fallback", got)
	}
	// And it is still the last-resort default family, since there is no enumerable one to prefer.
	if got := ghostOnly.lookupOrDefault(""); got != ghostOnly.families[0] {
		t.Errorf("lookupOrDefault(\"\") = %v, want the only family", got)
	}
	// A ghost family that sorts ahead of a loadable one must not take its place as family 0. Stock macOS ships one
	// (Supplemental/NISC18030.ttf, which carries no head table).
	const ghostKey = "gb18030bitmap" // sorts before "roboto"
	ghostFirst := newManager([]*faceRec{
		{key: ghostKey, path: "../font/testdata/does-not-exist.ttf"},
		newTestFaceRec(t, "Roboto-Regular.ttf", 0),
	})
	if got := ghostFirst.CountFamilies(); got != 1 {
		t.Fatalf("CountFamilies = %d, want 1 (the ghost family names no face)", got)
	}
	info, err := font.DescribeFaceFile("../font/testdata/Roboto-Regular.ttf", 0)
	if err != nil {
		t.Fatal(err)
	}
	name := ghostFirst.FamilyName(0)
	if name != info.Family {
		t.Errorf("FamilyName(0) = %q, want the loadable family's display name %q", name, info.Family)
	}
	if ghostFirst.MatchFamilyStyle(name, font.NormalStyle()) == nil {
		t.Errorf("family 0 (%q) is enumerated but produces no typeface", name)
	}
}

func TestManagerConcurrentAccess(t *testing.T) {
	// Manager is documented thread-safe; the lazy per-face loads must be too (exercised under -race). Every answer is
	// checked so the test can fail without -race: a concurrent walk must produce exactly what a single-threaded one
	// does, and each lazy load must happen once, yielding the same typeface pointer for every goroutine.
	m := newTestManager(t)
	wantFamilies := []string{corpusSansFamily, "Roboto", "Test"}
	var mu sync.Mutex
	firstSeen := make(map[string]*font.Typeface)
	// once records what a lookup resolved to and reports the disagreement if another goroutine resolved it elsewhere.
	once := func(key string, tf *font.Typeface) {
		mu.Lock()
		defer mu.Unlock()
		prev, seen := firstSeen[key]
		if !seen {
			firstSeen[key] = tf
			return
		}
		if prev != tf {
			t.Errorf("%s resolved two different typefaces concurrently (%s and %s); the lazy load must happen once",
				key, familyOf(prev), familyOf(tf))
		}
	}
	var wg sync.WaitGroup
	for range 8 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			if got := m.CountFamilies(); got != len(wantFamilies) {
				t.Errorf("CountFamilies = %d, want %d", got, len(wantFamilies))
				return
			}
			for i, wantName := range wantFamilies {
				name := m.FamilyName(i)
				if name != wantName {
					t.Errorf("FamilyName(%d) = %q, want %q", i, name, wantName)
					continue
				}
				set := m.MatchFamily(name)
				if set.Count() == 0 {
					t.Errorf("MatchFamily(%q) is empty", name)
					continue
				}
				for j := range set.Count() {
					style, styleName := set.Style(j)
					if styleName == "" {
						t.Errorf("%q face %d has no style name", name, j)
					}
					tf := set.CreateTypeface(j)
					if tf == nil {
						t.Errorf("CreateTypeface(%d) of %q = nil", j, name)
						continue
					}
					// The listed style always equals the created typeface's, both being the same OS/2 read.
					if tf.Style() != style {
						t.Errorf("%q face %d: typeface style %v, listed %v", name, j, tf.Style(), style)
					}
					once(fmt.Sprintf("%s[%d]", name, j), tf)
				}
				bold := m.MatchFamilyStyle(name, font.BoldStyle())
				if bold == nil || bold.FamilyName() != name {
					t.Errorf("MatchFamilyStyle(%q, bold) = %s", name, familyOf(bold))
					continue
				}
				once("bold:"+name, bold)
			}
			// Character fallback over the same faces: 'x' restricted to the en-tagged font is Roboto.
			ch := m.MatchFamilyStyleCharacter("", font.NormalStyle(), []string{"en"}, 'x')
			if ch == nil || ch.FamilyName() != "Roboto" {
				t.Errorf("fallback for 'x' with bcp47 [en] = %s, want Roboto", familyOf(ch))
				return
			}
			once("fallback:x", ch)
		}()
	}
	wg.Wait()
	// Non-vacuity: the goroutines really did resolve the whole corpus, so the agreement above is over something.
	if got, want := len(firstSeen), 4+len(wantFamilies)+1; got != want {
		t.Errorf("%d distinct lookups recorded, want %d (4 faces + %d family styles + the fallback)",
			got, want, len(wantFamilies))
	}
}

func TestManagerHiddenFamilies(t *testing.T) {
	// A hidden (dot-prefixed) family: excluded from enumeration, still matchable by name, and reachable through
	// character fallback only when no visible font covers.
	hidden := newTestFaceRec(t, "Roboto-Regular.ttf", 0)
	hidden.key = ".hiddensans" // keys are always in normalized (lowercase, space-free) form
	visible := newSansFaceRec(t)
	m := newManager([]*faceRec{hidden, visible})
	if got := m.CountFamilies(); got != 1 {
		t.Fatalf("CountFamilies = %d, want 1 (hidden excluded)", got)
	}
	if got := m.FamilyName(0); got != corpusSansFamily {
		t.Errorf("FamilyName(0) = %q, want %q", got, corpusSansFamily)
	}
	if got := m.MatchFamily(".Hidden Sans").Count(); got != 1 {
		t.Errorf("MatchFamily(.Hidden Sans) count = %d, want 1 (hidden families stay matchable)", got)
	}
	// 'x' is covered by both; the visible font wins. NUL is covered only by the hidden Roboto, which then answers as
	// the last tier.
	if tf := m.MatchFamilyStyleCharacter("", font.NormalStyle(), nil, 'x'); tf == nil ||
		tf.FamilyName() != corpusSansFamily {
		t.Errorf("fallback for 'x' = %s, want the visible Corpus Sans", familyOf(tf))
	}
	if tf := m.MatchFamilyStyleCharacter("", font.NormalStyle(), nil, 0); tf == nil || tf.FamilyName() != "Roboto" {
		t.Errorf("fallback for NUL = %v, want the hidden face", tf)
	}
	// An empty family name lands on lookupOrDefault's first-*visible*-family fallback, no corpus family being one of
	// this platform's defaults. The hidden family sorts before the visible one (a dot leads every letter), so this is
	// the arrangement that tells that fallback apart from the all-families one behind it — over a corpus whose only
	// family is visible, either answers the same face.
	for _, c := range []struct {
		got  *font.Typeface
		name string
	}{
		{got: m.MatchFamilyStyle("", font.NormalStyle()), name: `MatchFamilyStyle("")`},
		{got: m.MatchFamily("").MatchStyle(font.NormalStyle()), name: `MatchFamily("").MatchStyle()`},
	} {
		if c.got == nil || c.got.FamilyName() != corpusSansFamily {
			t.Errorf("%s = %s, want the first visible family, not the hidden one sorting ahead of it", c.name,
				familyOf(c.got))
		}
	}

	// A manager whose every family is hidden has no visible one for that fallback to pick, so the last resort behind
	// it — the first family of all — is what answers. macOS's dot-prefixed UI fonts are real families a caller can
	// still reach, so "something" has to beat nothing here; deleting the branch would make MatchFamilyStyle("") return
	// nil on such a manager instead.
	firstHidden := newTestFaceRec(t, "Roboto-Regular.ttf", 0)
	firstHidden.key = ".ahiddensans"
	lastHidden := newSansFaceRec(t)
	lastHidden.key = ".zhiddensans"
	allHidden := newManager([]*faceRec{lastHidden, firstHidden})
	if got := allHidden.CountFamilies(); got != 0 {
		t.Fatalf("CountFamilies = %d, want 0 (every family is hidden, so none is enumerable)", got)
	}
	for _, c := range []struct {
		got  *font.Typeface
		name string
	}{
		{got: allHidden.MatchFamilyStyle("", font.NormalStyle()), name: `MatchFamilyStyle("")`},
		{got: allHidden.MatchFamily("").MatchStyle(font.NormalStyle()), name: `MatchFamily("").MatchStyle()`},
	} {
		if c.got == nil || c.got.FamilyName() != "Roboto" {
			t.Errorf("all-hidden %s = %s, want the first family of all (the .a-prefixed Roboto)", c.name,
				familyOf(c.got))
		}
	}
	// Character fallback reaches them too, hidden being the last tier rather than an excluded one.
	if tf := allHidden.MatchFamilyStyleCharacter("", font.NormalStyle(), nil, 'x'); tf == nil {
		t.Error("an all-hidden manager covered nothing; hidden families stay reachable through character fallback")
	}
}

func TestStyleFromAspect(t *testing.T) {
	cases := []struct {
		aspect              tsfont.Aspect
		weight, width, slnt int
	}{
		{aspect: tsfont.Aspect{}, weight: 400, width: 5, slnt: 0}, // zero values default to normal
		{aspect: tsfont.Aspect{Style: tsfont.StyleItalic, Weight: tsfont.WeightBold, Stretch: tsfont.StretchNormal}, weight: 700, width: 5, slnt: 1},
		{aspect: tsfont.Aspect{Weight: tsfont.WeightThin, Stretch: tsfont.StretchUltraCondensed}, weight: 100, width: 1, slnt: 0},
		{aspect: tsfont.Aspect{Weight: tsfont.WeightBlack, Stretch: tsfont.StretchUltraExpanded}, weight: 900, width: 9, slnt: 0},
		{aspect: tsfont.Aspect{Stretch: 0.8}, weight: 400, width: 3, slnt: 0},  // nearest class: condensed (0.75 vs 0.875)
		{aspect: tsfont.Aspect{Stretch: 1.05}, weight: 400, width: 5, slnt: 0}, // nearest class: normal
	}
	for _, c := range cases {
		got := styleFromAspect(c.aspect)
		w, wd, sl := styleTriple(got)
		if w != c.weight || wd != c.width || sl != c.slnt {
			t.Errorf("styleFromAspect(%+v) = (%d,%d,%d), want (%d,%d,%d)", c.aspect, w, wd, sl,
				c.weight, c.width, c.slnt)
		}
	}
}

// requireSystemFonts skips unless the system-font tests have been opted into. Default's first call runs
// fontscan.SystemFonts, which walks every system font directory and serializes a font_index_v*.cache file into the
// user's cache directory, so a test that reaches it is neither hermetic nor free of side effects. Tests that only need
// Default's behavior stub the scan instead (stubSystemDefault).
func requireSystemFonts(t *testing.T) {
	t.Helper()
	if os.Getenv("CANVAS_FONTMGR_SYSTEM") == "" {
		t.Skip("set CANVAS_FONTMGR_SYSTEM=1 to scan system fonts")
	}
}

// TestDefaultManagerSystem exercises the system scan end to end.
func TestDefaultManagerSystem(t *testing.T) {
	requireSystemFonts(t)
	m := Default()
	n := m.CountFamilies()
	if n == 0 {
		t.Fatal("no system font families")
	}
	t.Logf("system families: %d", n)
	for i := range n {
		name := m.FamilyName(i)
		if name == "" {
			t.Errorf("FamilyName(%d) empty", i)
			continue
		}
		if got := m.MatchFamily(name).Count(); got < 1 {
			t.Errorf("MatchFamily(%q) count = %d", name, got)
		}
	}
	if tf := m.MatchFamilyStyleCharacter("", font.NormalStyle(), nil, 'A'); tf == nil {
		t.Error("no system font covers 'A'")
	}
}

// TestDefaultManagerMemoized pins DefaultWithError against Default on the real scan: one attempt, one memoized answer,
// and the same manager from both entry points.
func TestDefaultManagerMemoized(t *testing.T) {
	requireSystemFonts(t)
	m, err := DefaultWithError()
	if err != nil {
		t.Fatalf("system font scan: %v", err)
	}
	if m == nil {
		t.Fatal("a successful scan returned a nil manager")
	}
	if m.CountFamilies() == 0 {
		t.Fatal("the scan reported success but produced no families")
	}
	m2, err2 := DefaultWithError()
	if m2 != m || err2 != nil {
		t.Errorf("second call = %p/%v, want the memoized %p/nil", m2, err2, m)
	}
	if got := Default(); got != m {
		t.Errorf("Default = %p, want the manager DefaultWithError returned (%p)", got, m)
	}
}

// TestSystemFontScanFailureSurfaced pins the error surface behind Default. A scan that fails must yield an empty — but
// never nil — manager whose cause is reachable, rather than an empty manager indistinguishable from a machine with no
// fonts; the diagnostics fontscan reports only through its logger (it hands back one bare "scanning system fonts"
// wrapper) have to come with it.
func TestSystemFontScanFailureSurfaced(t *testing.T) {
	boom := errors.New("searching font directories")
	gotDir := "not called"
	m, err := scanSystemFonts(func(logger fontscan.Logger, dir string) ([]fontscan.Footprint, error) {
		gotDir = dir
		logger.Printf("using system font dirs %q", []string{"/no/such/font/dir"})
		return nil, boom
	}, "/cache/dir")
	if m == nil {
		t.Fatal("a failed scan returned a nil manager")
	}
	if got := m.CountFamilies(); got != 0 {
		t.Errorf("failed scan families = %d, want 0", got)
	}
	if !errors.Is(err, boom) {
		t.Fatalf("err = %v, want it to wrap the scan's own error", err)
	}
	if !strings.Contains(err.Error(), "/no/such/font/dir") {
		t.Errorf("err = %v, want fontscan's log lines folded in", err)
	}
	if gotDir != "/cache/dir" {
		t.Errorf("scan cache dir = %q, want the resolved one passed through", gotDir)
	}
}

// TestSystemFontScanEmptyResultIsAnError covers the successes that are not usable: fontscan returns an empty index and
// a nil error once its one-shot initialization has failed for anyone else in the process, and a footprint carrying no
// family name can never be matched. Neither may be reported as a working manager.
func TestSystemFontScanEmptyResultIsAnError(t *testing.T) {
	for _, c := range []struct {
		name string
		fps  []fontscan.Footprint
	}{
		{name: "no footprints"},
		{
			name: "no family names",
			fps: []fontscan.Footprint{
				{Location: fontscan.Location{File: "../font/testdata/Roboto-Regular.ttf"}},
			},
		},
	} {
		t.Run(c.name, func(t *testing.T) {
			m, err := scanSystemFonts(func(fontscan.Logger, string) ([]fontscan.Footprint, error) {
				return c.fps, nil
			}, "")
			if err == nil {
				t.Fatal("a scan with no usable face reported success")
			}
			if m == nil {
				t.Fatal("nil manager")
			}
			if got := m.CountFamilies(); got != 0 {
				t.Errorf("families = %d, want 0", got)
			}
		})
	}
}

// TestSystemFontScanBuildsFaces pins the footprint-to-face threading the scan performs: the file, the collection index
// and the aspect all have to reach the face they describe, and a footprint with no family name is dropped rather than
// grouped under an empty key.
func TestSystemFontScanBuildsFaces(t *testing.T) {
	const robotoPath = "../font/testdata/Roboto-Regular.ttf"
	fps := []fontscan.Footprint{
		{Location: fontscan.Location{File: robotoPath}}, // no family name: skipped
		{
			Family:   "roboto",
			Location: fontscan.Location{File: robotoPath},
			Aspect:   tsfont.Aspect{Weight: 700, Style: tsfont.StyleItalic},
		},
		{Family: "test", Location: fontscan.Location{File: "../font/testdata/test.ttc", Index: 1}},
	}
	m, err := scanSystemFonts(func(fontscan.Logger, string) ([]fontscan.Footprint, error) { return fps, nil }, "")
	if err != nil {
		t.Fatalf("scan: %v", err)
	}
	if got := m.CountFamilies(); got != 2 {
		t.Fatalf("families = %d, want 2 (the family-less footprint is dropped)", got)
	}
	rec := m.byKey["roboto"].faces[0]
	if rec.path != robotoPath || rec.index != 0 || rec.data != nil {
		t.Errorf("face = %q index %d (%d bytes of data), want the footprint's file", rec.path, rec.index, len(rec.data))
	}
	// The aspect is the face's no-I/O approximate style, and has to come through styleFromAspect.
	if want := font.NewStyle(700, font.WidthNormal, font.SlantItalic); rec.approx != want {
		t.Errorf("approx style = %v, want %v", rec.approx, want)
	}
	// The collection index has to reach the face too: test.ttc's face 1 is the bold one, face 0 the regular.
	if _, name := m.MatchFamily("Test").Style(0); name != "Bold" {
		t.Errorf("test.ttc face style name = %q, want the index-1 face's Bold", name)
	}
	if tf := m.MatchFamilyStyle("Roboto", font.NormalStyle()); tf == nil {
		t.Error("the scanned Roboto face did not load")
	}
}

// TestFontCacheDirFallback covers the cache-directory fallback (see systemFontCacheDir for why fontscan is not left to
// choose for itself).
func TestFontCacheDirFallback(t *testing.T) {
	tempRoot := t.TempDir()
	temp := func() string { return tempRoot }
	noHome := func() (string, error) { return "", errors.New("neither $XDG_CACHE_HOME nor $HOME are defined") }

	// A usable user cache dir is passed through unchanged, so the ordinary case keeps reading and writing exactly the
	// file fontscan would have chosen on its own.
	usable := t.TempDir()
	if got := chooseFontCacheDir(func() (string, error) { return usable, nil }, temp); got != usable {
		t.Errorf("cache dir = %q, want the user cache dir %q unchanged", got, usable)
	}

	// No user cache dir at all falls back to a writable subdirectory of the temporary directory.
	got := chooseFontCacheDir(noHome, temp)
	if filepath.Dir(got) != tempRoot {
		t.Fatalf("cache dir = %q, want a subdirectory of %q", got, tempRoot)
	}
	if !cacheDirWritable(got) {
		t.Errorf("fallback cache dir %q is not writable", got)
	}

	// A user cache dir that exists but cannot be written to falls back the same way. Skipped where the permission
	// cannot be denied: Windows ignores the mode bits, and root ignores the permission.
	if os.Getuid() > 0 && runtime.GOOS != "windows" {
		readOnly := filepath.Join(t.TempDir(), "read-only")
		if err := os.Mkdir(readOnly, 0o500); err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() {
			if err := os.Remove(readOnly); err != nil { // it must still be empty: nothing could be written into it
				t.Errorf("removing %s: %v", readOnly, err)
			}
		})
		got = chooseFontCacheDir(func() (string, error) { return readOnly, nil }, temp)
		if filepath.Dir(got) != tempRoot {
			t.Errorf("cache dir = %q, want the read-only %q rejected for a temp subdirectory", got, readOnly)
		}
	}

	// Nothing writable anywhere leaves fontscan its own choice (and its own error). A path under a regular file is
	// unwritable on every platform.
	blocked := filepath.Join(usable, "regular-file")
	if err := os.WriteFile(blocked, []byte("not a directory"), 0o600); err != nil {
		t.Fatal(err)
	}
	if got = chooseFontCacheDir(func() (string, error) { return filepath.Join(blocked, "cache"), nil },
		func() string { return blocked }); got != "" {
		t.Errorf("cache dir = %q, want \"\" when no candidate is writable", got)
	}
}

// stubSystemDefault points Default and DefaultWithError at a scan of the caller's making for the duration of the test,
// restoring the real one afterwards. No test in this package runs in parallel, so the swap is not observable by another
// one.
func stubSystemDefault(t *testing.T, fps []fontscan.Footprint, err error) *int {
	t.Helper()
	calls := 0
	prev := systemDefault
	systemDefault = &memoizedScan{
		scan: func(fontscan.Logger, string) ([]fontscan.Footprint, error) {
			calls++
			return fps, err
		},
		cacheDir: func() string { return "" },
	}
	t.Cleanup(func() { systemDefault = prev })
	return &calls
}

// TestDefaultMemoizesTheOneScan pins what both entry points promise about the process's single system scan: it is
// attempted once however many callers ask, every caller gets that same manager, and Default is DefaultWithError minus
// the error rather than a second, independently built answer. fontscan's own package-level sync.Once makes a retry
// hand back an empty index and a nil error, so a lost memo would turn a diagnosable failure into a silent one.
func TestDefaultMemoizesTheOneScan(t *testing.T) {
	t.Run("successful scan", func(t *testing.T) {
		calls := stubSystemDefault(t, []fontscan.Footprint{
			{Family: "roboto", Location: fontscan.Location{File: "../font/testdata/Roboto-Regular.ttf"}},
		}, nil)
		m, err := DefaultWithError()
		if err != nil {
			t.Fatalf("scan: %v", err)
		}
		if m == nil || m.CountFamilies() != 1 {
			t.Fatalf("manager = %v, want the one scanned family", m)
		}
		m2, err2 := DefaultWithError()
		if m2 != m || err2 != nil {
			t.Errorf("second call = %p/%v, want the memoized %p/nil", m2, err2, m)
		}
		if got := Default(); got != m {
			t.Errorf("Default = %p, want the manager DefaultWithError returned (%p)", got, m)
		}
		if *calls != 1 {
			t.Errorf("%d scans, want exactly 1", *calls)
		}
	})

	t.Run("failed scan", func(t *testing.T) {
		// A failure is memoized just as firmly, and Default still answers with an empty — never nil — manager.
		boom := errors.New("searching font directories")
		calls := stubSystemDefault(t, nil, boom)
		m := Default()
		if m == nil {
			t.Fatal("a failed scan returned a nil manager from Default")
		}
		if got := m.CountFamilies(); got != 0 {
			t.Errorf("failed scan families = %d, want 0", got)
		}
		m2, err := DefaultWithError()
		if m2 != m {
			t.Errorf("DefaultWithError manager = %p, want Default's %p", m2, m)
		}
		if !errors.Is(err, boom) {
			t.Errorf("err = %v, want it to wrap the scan's own error", err)
		}
		if *calls != 1 {
			t.Errorf("%d scans, want exactly 1 (a failure is never retried)", *calls)
		}
	})
}

// TestScanLoggerKeepsTheLastLines pins the bound on the captured scan log: fontscan logs a line per unreadable font
// file, and the lines naming the failure are the last ones.
func TestScanLoggerKeepsTheLastLines(t *testing.T) {
	var logger scanLogger
	if got := logger.tail(); got != "" {
		t.Errorf("empty logger tail = %q, want \"\"", got)
	}
	want := make([]string, 0, scanLogLines)
	for i := range 2 * scanLogLines {
		logger.Printf("  line %d\n", i) // fontscan's lines arrive with the log package's trailing newline
		if i >= scanLogLines {
			want = append(want, fmt.Sprintf("line %d", i))
		}
	}
	if got := logger.tail(); got != strings.Join(want, "; ") {
		t.Errorf("tail = %q, want %q", got, strings.Join(want, "; "))
	}
}
