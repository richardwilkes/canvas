// Copyright (c) 2026-2027 by Richard A. Wilkes. All rights reserved.
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, version 2.0. If a copy of the MPL was not distributed with
// this file, You can obtain one at http://mozilla.org/MPL/2.0/.
//
// This Source Code Form is "Incompatible With Secondary Licenses", as
// defined by the Mozilla Public License, version 2.0.

package tthint

import "testing"

// TestRasterPolicy checks the policy read from gasp: Roboto's version 1 table asks for neither grid fitting nor
// symmetric smoothing through 8 ppem and for both above, DejaVu's version 0 table is ignored for DirectWrite's
// fallback, and a table short for the ranges it declares is ignored too.
func TestRasterPolicy(t *testing.T) {
	roboto := testFont(t, "Roboto-Regular.ttf")
	for _, tc := range []struct {
		ppem int
		want rasterPolicy
	}{
		{8, rasterPolicy{}},
		{9, rasterPolicy{symmetricSmoothing: true, gridFit: true}},
		{0x10000, rasterPolicy{symmetricSmoothing: true, gridFit: true}},
	} {
		if got := roboto.rasterPolicy(tc.ppem); got != tc.want {
			t.Errorf("Roboto at %d ppem: %+v, want %+v", tc.ppem, got, tc.want)
		}
	}
	dejaVu := testFont(t, "DejaVuSans.subset.ttf")
	for _, tc := range []struct {
		ppem      int
		symmetric bool
	}{{8, false}, {20, false}, {21, true}} {
		if got := dejaVu.rasterPolicy(tc.ppem); got != (rasterPolicy{symmetricSmoothing: tc.symmetric, gridFit: true}) {
			t.Errorf("DejaVu at %d ppem: %+v, want the fallback", tc.ppem, got)
		}
	}
	roboto.gasp = roboto.gasp[:len(roboto.gasp)-1]
	if got := roboto.rasterPolicy(8); got != fallbackRasterPolicy(true, 8) {
		t.Errorf("short table: %+v, want the fallback", got)
	}
	if got := fallbackRasterPolicy(false, 8); got != (rasterPolicy{symmetricSmoothing: true}) {
		t.Errorf("font without glyph instructions: %+v", got)
	}
}

// TestFontTurnsHintingOff checks the sizes a font turns hinting off at, where glyphs load unhinted: Roboto's control
// value program does so through 8 ppem, at the size the interpreter would have run at, rounded for a font that asks
// for whole sizes; and under ClearTypeEnhanced its gasp table, here made to cover sizes through 12, at the requested
// size. ClearTypeClassic hints wherever the program lets it.
func TestFontTurnsHintingOff(t *testing.T) {
	font := testFont(t, "Roboto-Regular.ttf")
	font.gasp = []byte{0, 1, 0, 2, 0, 12, 0, 2, 0xFF, 0xFF, 0, 15}
	const gid = 36 // 'A'
	advance, _ := font.hMetrics(gid)
	for _, tc := range []struct {
		ppem   float32
		mode   ClearType
		hinted bool
		scaled float32 // the size the advance is scaled to when unhinted
	}{
		{7.4, ClearTypeClassic, false, 7},
		{7.4, ClearTypeEnhanced, false, 7},
		{10.4, ClearTypeClassic, true, 0},
		{10.4, ClearTypeEnhanced, false, 10.4},
		{13, ClearTypeEnhanced, true, 0},
	} {
		in, err := font.NewInstance(tc.ppem, TargetLCD, tc.mode)
		if err != nil {
			t.Fatalf("%v ppem, mode %d: %v", tc.ppem, tc.mode, err)
		}
		if in.IsHinted() != tc.hinted {
			t.Errorf("%v ppem, mode %d: hinted %v, want %v", tc.ppem, tc.mode, in.IsHinted(), tc.hinted)
			continue
		}
		var o Outline
		if !in.Outline(gid, &o) || len(o.Points) == 0 {
			t.Fatalf("%v ppem, mode %d: 'A' did not load", tc.ppem, tc.mode)
		}
		if want := mulFixed(advance, divFixed(int32(tc.scaled*64), int32(font.unitsPerEm))); !tc.hinted &&
			o.Advance != want {
			t.Errorf("%v ppem, mode %d: unhinted advance %d, want %d", tc.ppem, tc.mode, o.Advance, want)
		}
	}
}

// TestNativeClearTypeLeavesHorizontalDistancesUnrounded checks that a glyph program that has opted out of backward
// compatibility keeps fractional horizontal values under ClearTypeEnhanced, and that ClearTypeClassic, backward
// compatibility and hint-reliant fonts all still round.
func TestNativeClearTypeLeavesHorizontalDistancesUnrounded(t *testing.T) {
	enhanced := clearTypeState{mode: ClearTypeEnhanced}
	for _, tc := range []struct {
		name      string
		clearType clearTypeState
		optOut    bool
		want      int32
	}{
		{"enhanced", enhanced, true, 50},
		{"classic", clearTypeState{}, true, 64},
		{"backward compatible", enhanced, false, 64},
		{"hint reliant", clearTypeState{mode: ClearTypeEnhanced, hintReliant: true}, true, 64},
	} {
		e := testEngine(make([]Point, 1), nil, []byte{opRTG, opPUSHB0, 50, opROUND0})
		e.clearType = tc.clearType
		if tc.optOut {
			// INSTCTRL selector 3, as the control value program of a font written for ClearType sets it.
			e.gs.instructControl = 4
		}
		if err := e.runProgram(programGlyph); err != nil {
			t.Fatal(err)
		}
		if e.sp != 1 || e.stack[0] != tc.want {
			t.Errorf("%s: ROUND left %d, want %d", tc.name, e.stack[0], tc.want)
		}
	}
}

// TestGETINFOSymmetricSmoothing checks that under ClearTypeEnhanced the symmetric smoothing bit follows the gasp
// table, and that ClearTypeClassic always reports it, as FreeType does.
func TestGETINFOSymmetricSmoothing(t *testing.T) {
	for _, tc := range []struct {
		clearType clearTypeState
		want      int32
	}{
		{clearTypeState{policy: defaultRasterPolicy}, 1 << 18},
		{clearTypeState{mode: ClearTypeEnhanced, policy: rasterPolicy{gridFit: true}}, 0},
		{clearTypeState{mode: ClearTypeEnhanced, policy: defaultRasterPolicy}, 1 << 18},
	} {
		e := testEngine(make([]Point, 1), nil, []byte{opPUSHW0, 0x08, 0x00, opGETINFO})
		e.clearType = tc.clearType
		if err := e.runProgram(programGlyph); err != nil {
			t.Fatal(err)
		}
		if e.stack[0] != tc.want {
			t.Errorf("%+v: GETINFO %#x, want %#x", tc.clearType, e.stack[0], tc.want)
		}
	}
}
