// Copyright (c) 2026-2027 by Richard A. Wilkes. All rights reserved.
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, version 2.0. If a copy of the MPL was not distributed with
// this file, You can obtain one at http://mozilla.org/MPL/2.0/.
//
// This Source Code Form is "Incompatible With Secondary Licenses", as
// defined by the Mozilla Public License, version 2.0.

// When a typeface parses its font: not while it is only asked what it is, and once when its glyphs are first needed. And
// what stands in for a font that cannot be loaded then.

package font

import (
	"bytes"
	"encoding/binary"
	"errors"
	"io/fs"
	"os"
	"path/filepath"
	"slices"
	"sync"
	"testing"

	"github.com/richardwilkes/canvas/geom"
	"github.com/richardwilkes/canvas/stroke"
)

// tempFont writes data to a font file of its own and returns the file's path.
func tempFont(t *testing.T, data []byte) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), "font.ttf")
	if err := os.WriteFile(path, data, 0o600); err != nil {
		t.Fatal(err)
	}
	return path
}

// TestTypefaceParsesItsFontOnce replaces a typeface's file to tell when it is read: not when the typeface is made or
// asked for its name, style or pitch, but when it is first asked about its glyphs, and never again after that.
func TestTypefaceParsesItsFontOnce(t *testing.T) {
	glyphs := func(data []byte) int {
		tf, err := NewTypefaceFromData(data, 0)
		if err != nil {
			t.Fatal(err)
		}
		return tf.CountGlyphs()
	}
	first, second := readTestFont(t, "Roboto-Regular.ttf"), readTestFont(t, "DejaVuSans.subset.ttf")
	if glyphs(first) == glyphs(second) {
		t.Fatal("the two fonts have the same number of glyphs, which is what tells them apart here")
	}
	want, err := DescribeFaceData(first, 0)
	if err != nil {
		t.Fatal(err)
	}
	path := tempFont(t, first)
	tf, err := NewTypefaceFromInstalledFile(path, 0)
	if err != nil {
		t.Fatal(err)
	}
	check := func(when string) {
		if tf.FamilyName() != want.Family || tf.Style() != want.Style || tf.IsFixedPitch() != want.FixedPitch {
			t.Errorf("%s the typeface is %q %v fixed-pitch %v, want %+v",
				when, tf.FamilyName(), tf.Style(), tf.IsFixedPitch(), want)
		}
	}
	check("before its font is parsed")
	if err = os.WriteFile(path, second, 0o600); err != nil {
		t.Fatal(err)
	}
	if got := tf.CountGlyphs(); got != glyphs(second) {
		t.Errorf("CountGlyphs = %d, want %d: the font was parsed before its glyphs were needed", got, glyphs(second))
	}
	check("after its font is parsed")
	if err = os.Remove(path); err != nil {
		t.Fatal(err)
	}
	if got := tf.CountGlyphs(); got != glyphs(second) {
		t.Errorf("CountGlyphs = %d with the file gone, want %d: the font was parsed again", got, glyphs(second))
	}
}

// TestTypefaceFromFileNeedsItNoLonger checks that a typeface made by NewTypefaceFromFile has taken all it needs from the
// file, which the caller may then delete.
func TestTypefaceFromFileNeedsItNoLonger(t *testing.T) {
	path := tempFont(t, readTestFont(t, "Roboto-Regular.ttf"))
	tf, err := NewTypefaceFromFile(path, 0)
	if err != nil {
		t.Fatal(err)
	}
	if err = os.Remove(path); err != nil {
		t.Fatal(err)
	}
	if tf.CountGlyphs() == 0 {
		t.Errorf("the typeface has no glyphs: %v", tf.LoadError())
	}
}

// TestTypefaceWithoutItsFile checks that a typeface whose file has gone before its font was parsed still knows what it
// is, says what is wrong, and otherwise answers as the empty typeface does, down to the images of its glyphs.
func TestTypefaceWithoutItsFile(t *testing.T) {
	data := readTestFont(t, "Roboto-Regular.ttf")
	want, err := DescribeFaceData(data, 0)
	if err != nil {
		t.Fatal(err)
	}
	path := tempFont(t, data)
	tf, err := NewTypefaceFromInstalledFile(path, 0)
	if err != nil {
		t.Fatal(err)
	}
	if err = os.Remove(path); err != nil {
		t.Fatal(err)
	}
	if err = tf.LoadError(); err != nil {
		t.Errorf("LoadError = %v before anything has needed the font", err)
	}
	if tf.CountGlyphs() != 0 || tf.UnitsPerEm() != 0 {
		t.Errorf("%d glyphs at %d units per em, want none", tf.CountGlyphs(), tf.UnitsPerEm())
	}
	if err = tf.LoadError(); !errors.Is(err, fs.ErrNotExist) {
		t.Errorf("LoadError = %v, want that the file does not exist", err)
	}
	if tf.FamilyName() != want.Family || tf.Style() != want.Style {
		t.Errorf("the typeface is %q %v, want %+v", tf.FamilyName(), tf.Style(), want)
	}
	if gid := tf.UnicharToGlyph('A'); gid != 0 {
		t.Errorf("'A' maps to glyph %d", gid)
	}
	if m := tf.GetAdvancedMetrics(); m != nil {
		t.Errorf("GetAdvancedMetrics = %+v, want nil", m)
	}
	if b := tf.Bounds(); b != (geom.Rect{}) {
		t.Errorf("Bounds = %v", b)
	}
	if b, adv := tf.GlyphDesignBounds(1), tf.DesignAdvance(1); b != (geom.Rect{}) || adv != 0 {
		t.Errorf("glyph 1 measures %v, advance %v", b, adv)
	}
	if m := tf.GlyphToUnicodeMap(); len(m) != 0 {
		t.Errorf("GlyphToUnicodeMap has %d entries", len(m))
	}
	if program, err2 := tf.FontProgram(); len(program) != 0 || !errors.Is(err2, fs.ErrNotExist) {
		t.Errorf("FontProgram = %d bytes, %v, want that the file does not exist", len(program), err2)
	}
	if _, ok := tf.PaletteColor(0, 0); ok {
		t.Error("palette entry 0 has a color")
	}
	for _, hinting := range []Hinting{HintingNone, HintingFull} {
		f := NewFont(tf, 20, 1, 0)
		f.SetHinting(hinting)
		f.SetEdging(EdgingSubpixelAntiAlias)
		var m Metrics
		f.Metrics(&m)
		if m != (Metrics{Flags: MetricsFlagBoundsInvalid}) {
			t.Errorf("%v: Metrics = %+v", hinting, m)
		}
		for _, paint := range []*stroke.PaintSpec{nil, {Style: stroke.PaintStyleStroke, Width: 2}} {
			var bounds geom.Rect
			if w := f.MeasureText([]byte("A\U0001F600"), TextEncodingUTF8, &bounds, paint); w != 0 || !bounds.IsEmpty() {
				t.Errorf("%v: the text measures %v, %v wide", hinting, bounds, w)
			}
		}
		spec := MakeWithNoDeviceSpec(f, nil)
		strike := spec.FindOrCreateStrike()
		for _, gid := range []uint16{0, 1} {
			if g := strike.PrepareImage(PackGlyphID(gid)); !g.IsEmpty() || g.AdvanceX != 0 || maskInk(g) != 0 {
				t.Errorf("%v: glyph %d is drawn at %v, advance %v", hinting, gid, g.Rect(), g.AdvanceX)
			}
		}
	}
}

// TestTypefaceParsesOnceConcurrently checks that goroutines that need a typeface's font at the same time get the same
// one. Run with -race, it also checks that they get it whole.
func TestTypefaceParsesOnceConcurrently(t *testing.T) {
	tf, err := NewTypefaceFromInstalledFile("testdata/Roboto-Regular.ttf", 0)
	if err != nil {
		t.Fatal(err)
	}
	faces := make([]*faceData, 8)
	var wg sync.WaitGroup
	for i := range faces {
		wg.Go(func() {
			if tf.UnicharToGlyph('A') == 0 {
				t.Error("'A' has no glyph")
			}
			faces[i] = tf.load()
		})
	}
	wg.Wait()
	for _, face := range faces {
		if face != faces[0] {
			t.Fatal("the font was parsed more than once")
		}
	}
}

// TestTypefaceIsRefusedWhenItsFontWouldNotParse holds inspectFace, which decides whether a typeface can be made, to
// parseFace, which is what will happen when its glyphs are needed. One that let a font through that then fails to parse
// would have the font manager answer a match with a blank typeface instead of the next best one; one that refused a
// font that parses would lose the font. What parseFace takes is go-text's to decide, so this is also what notices a
// new version of it deciding differently.
//
// The exception is a font go-text panics over in a table the check does not read, or over a field of one it does read
// that only steers such a table, as head's indexToLocFormat steers loca. The typeface can then be made, and has no
// glyphs, and LoadError says why.
func TestTypefaceIsRefusedWhenItsFontWouldNotParse(t *testing.T) {
	refused := make(map[string]int) // by the table damaged
	accepted := make(map[string]int)
	panicked := make(map[string]int)
	compare := func(tag, damage string, data []byte, index int) {
		_, parseErr := parseFace(data, index)
		tf, err := NewTypefaceFromData(data, index)
		if (tf == nil) != (err != nil) {
			t.Errorf("%q %s: typeface %v with error %v", tag, damage, tf, err)
		}
		if err == nil && errors.Is(parseErr, errParserPanic) {
			if tf.CountGlyphs() != 0 || tf.UnicharToGlyph('A') != 0 || !errors.Is(tf.LoadError(), errParserPanic) {
				t.Errorf("%q %s: %d glyphs, LoadError = %v, though the font does not parse", tag, damage,
					tf.CountGlyphs(), tf.LoadError())
			}
			panicked[tag]++
			return
		}
		if (err != nil) != (parseErr != nil) {
			t.Errorf("%q %s: making the typeface gives %v, parsing the font gives %v", tag, damage, err, parseErr)
		}
		if err != nil {
			refused[tag]++
		} else {
			accepted[tag]++
		}
	}
	for _, file := range []string{
		"Roboto-Regular.ttf", "DejaVuSans.subset.ttf", "hinted.ttf", "cbdt.ttf", "colr.ttf", "sbix.ttf",
		"test_glyphs-glyf_colr_1.ttf",
	} {
		data := readTestFont(t, file)
		compare("", file, data, 0)
		compare("", file+" as a WOFF", woffWrap(t, data), 0)
		compare("", file+" past its only face", data, 1)
		for i := range int(binary.BigEndian.Uint16(data[4:])) {
			tag := string(data[12+16*i:][:4])
			compare(tag, "missing from "+file, sfntWithoutTables(t, data, tag), 0)
			raw := rawSfntTable(t, data, tag)
			for _, length := range []int{0, 1, 4, 6, 12, 16, 31, 32, 54, 78, len(raw) / 2, len(raw) - 1} {
				if length >= 0 && length < len(raw) {
					compare(tag, "cut short in "+file, sfntWithTables(t, data, map[string][]byte{tag: raw[:length]}), 0)
				}
			}
			if tag == "COLR" {
				// With no CPAL either, the one case where the check has to parse COLR: NewFont needs no palettes
				// for a COLR table it cannot parse, so the font is still to be accepted.
				compare(tag, "cut short without CPAL in "+file,
					sfntWithTables(t, data, map[string][]byte{tag: raw[:10], "CPAL": nil}), 0)
			}
			// The tables the check reads, and OS/2 as it picks the cmap: every word of their headers, overwritten.
			if !slices.Contains([]string{"head", "maxp", "cmap", "OS/2", "COLR", "CPAL"}, tag) {
				continue
			}
			for at := 0; at+2 <= min(len(raw), 96); at += 2 {
				for _, word := range []uint16{0, 1, 0x7FFF, 0xFFFF} {
					damaged := slices.Clone(raw)
					binary.BigEndian.PutUint16(damaged[at:], word)
					compare(tag, "overwritten in "+file, sfntWithTables(t, data, map[string][]byte{tag: damaged}), 0)
				}
			}
		}
	}
	// A bitmap-only font's 'bhed', which go-text reads in place of 'head'.
	roboto := readTestFont(t, "Roboto-Regular.ttf")
	head := rawSfntTable(t, roboto, "head")
	compare("bhed", "a copy of head", sfntWithTables(t, roboto, map[string][]byte{"bhed": head}), 0)
	compare("bhed", "cut short", sfntWithTables(t, roboto, map[string][]byte{"bhed": head[:10]}), 0)
	ttc := readTestFont(t, "test.ttc")
	for index := -1; index <= 2; index++ {
		compare("ttcf", "test.ttc", ttc, index)
	}
	compare("", "nothing", nil, 0)
	compare("", "not a font", []byte("this is not a font file"), 0)

	// Each table the check is about was damaged in ways that matter and in ways that do not, so neither answer above
	// went untested.
	for _, tag := range []string{"head", "maxp", "cmap", "CPAL", "bhed", "ttcf"} {
		if refused[tag] == 0 || accepted[tag] == 0 {
			t.Errorf("%q: %d fonts refused and %d accepted, want some of each", tag, refused[tag], accepted[tag])
		}
	}
	if panicked["glyf"] == 0 {
		t.Error("no damage to 'glyf' panicked the parser, so nothing checked what the typeface is then")
	}
	// Not head or maxp: their indexToLocFormat and numGlyphs steer the parse of loca and glyf, which the check leaves
	// alone, so a long-loca font whose head says short loca gets past it and panics the parser.
	for _, tag := range []string{"cmap", "CPAL"} {
		if panicked[tag] != 0 {
			t.Errorf("%d fonts with a damaged %q got past the check, which reads that table", panicked[tag], tag)
		}
	}
	t.Logf("refused %v, accepted %v, panicked over %v", refused, accepted, panicked)
}

// TestStrikeCacheLoadsTheFontOutsideItsLock checks that the first use of a typeface through a strike cache, as a
// StrikeSpec built by hand makes it, reads and parses the font without the cache's lock held: every other strike lookup
// waits on that lock.
func TestStrikeCacheLoadsTheFontOutsideItsLock(t *testing.T) {
	data := readTestFont(t, "Roboto-Regular.ttf")
	info, err := inspectFace(bytes.NewReader(data), 0)
	if err != nil {
		t.Fatal(err)
	}
	cache := NewStrikeCache()
	read := false
	tf := newTypeface(info, func() ([]byte, error) {
		read = true
		if !cache.mu.TryLock() {
			t.Error("the font was read with the strike cache locked")
		} else {
			cache.mu.Unlock()
		}
		return data, nil
	}, 0)
	spec := StrikeSpec{Typeface: tf, Rec: ScalerRec{
		TypefaceID: tf.UniqueID(), TextSize: 12, PreScaleX: 1, Post2x2: [4]float32{1, 0, 0, 1}, FrameWidth: -1,
		Format: MaskA8,
	}}
	if cache.FindOrCreateStrike(&spec) == nil || !read {
		t.Fatal("the strike was made without reading the font")
	}
}
