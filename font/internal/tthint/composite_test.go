// Copyright (c) 2026 by Richard A. Wilkes. All rights reserved.
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, version 2.0. If a copy of the MPL was not distributed with
// this file, You can obtain one at http://mozilla.org/MPL/2.0/.
//
// This Source Code Form is "Incompatible With Secondary Licenses", as
// defined by the Mozilla Public License, version 2.0.

package tthint

import (
	"encoding/binary"
	"testing"
)

// triangleFont returns a 1000 unit font whose glyphs are triangles with the given programs, followed by a composite of
// the first two, at 10 ppem: 100 units are a pixel.
func triangleFont(t *testing.T, programs ...[]byte) *Instance {
	t.Helper()
	// INSTCTRL selector 3, so that SHPIX moves untouched points.
	return triangleFontWithPrep(t, []byte{opPUSHB0 + 1, 4, 3, opINSTCTRL}, programs...)
}

// triangleFontWithPrep is triangleFont with the given control value program.
func triangleFontWithPrep(t *testing.T, prep []byte, programs ...[]byte) *Instance {
	t.Helper()
	composite := []byte{
		0xFF, 0xFF, 0, 0, 0, 0, 0, 0, 0, 0,
		0, compArgsAreXYValues | compMoreComponents, 0, 0, 0, 0,
		0, compArgsAreXYValues, 0, 1, 0, 0,
	}
	var glyphs [][]byte
	for _, program := range programs {
		glyphs = append(glyphs, testTriangle(program))
	}
	return glyphFont(t, prep, nil, append(glyphs, composite)...)
}

// glyphFont returns a 1000 unit font of the given glyph records, which may be empty, at 10 ppem: 100 units are a pixel.
// advances, if any, are the glyphs' advance widths, with no side bearings.
func glyphFont(t *testing.T, prep []byte, advances []uint16, glyphs ...[]byte) *Instance {
	t.Helper()
	var glyf []byte
	loca := make([]byte, 4)
	for _, g := range glyphs {
		glyf = append(glyf, g...)
		glyf = append(glyf, make([]byte, -len(glyf)&3)...)
		loca = binary.BigEndian.AppendUint32(loca, uint32(len(glyf)))
	}
	head := make([]byte, 54)
	binary.BigEndian.PutUint16(head[18:], 1000)
	binary.BigEndian.PutUint16(head[50:], 1)
	maxp := make([]byte, 32)
	binary.BigEndian.PutUint16(maxp[4:], uint16(len(glyphs)))
	binary.BigEndian.PutUint16(maxp[16:], 1)  // twilight points
	binary.BigEndian.PutUint16(maxp[18:], 1)  // storage
	binary.BigEndian.PutUint16(maxp[24:], 16) // stack
	tables := map[string][]byte{"head": head, "maxp": maxp, "glyf": glyf, "loca": loca, "prep": prep}
	tables["cvt "] = []byte{0, 0}
	if len(advances) != 0 {
		hhea := make([]byte, 36)
		binary.BigEndian.PutUint16(hhea[34:], uint16(len(advances)))
		var hmtx []byte
		for _, advance := range advances {
			hmtx = binary.BigEndian.AppendUint16(hmtx, advance)
			hmtx = append(hmtx, 0, 0)
		}
		tables["hhea"], tables["hmtx"] = hhea, hmtx
	}
	font, err := NewFont(lookup(tables))
	if err != nil {
		t.Fatal(err)
	}
	in, err := font.NewInstance(10, TargetLCD, ClearTypeClassic)
	if err != nil {
		t.Fatal(err)
	}
	return in
}

// TestTargetQueries checks that the questions about the target a size's setup asks are reported by the instance, and
// those a glyph's programs ask by its outline, a composite's including its components', each glyph load afresh.
func TestTargetQueries(t *testing.T) {
	asks := func(selector byte) []byte { return []byte{opPUSHW0, selector, 0, opGETINFO, opPOP} }
	in := triangleFontWithPrep(t, asks(0x01), asks(0x10), []byte{opPUSHB0, 0, opPOP})
	if got := in.Queries(); got != QueriedVerticalLCD {
		t.Errorf("setup queries %b, want vertical LCD", got)
	}
	var o Outline
	for _, tc := range []struct {
		gid  uint16
		want TargetQueries
	}{{0, QueriedGrayscaleClearType}, {1, 0}, {2, QueriedGrayscaleClearType}, {1, 0}} {
		if !in.Outline(tc.gid, &o) {
			t.Fatalf("glyph %d did not load", tc.gid)
		}
		if o.Queries != tc.want {
			t.Errorf("glyph %d queries %b, want %b", tc.gid, o.Queries, tc.want)
		}
	}
}

// TestComponentsShareProgramState checks that what one component's program writes to the control values, the storage
// and the twilight zone is seen by the next component's, as FreeType does for the whole of a glyph load, and that the
// next glyph starts from the control value program's state again.
func TestComponentsShareProgramState(t *testing.T) {
	for _, tc := range []struct {
		name           string
		writer, reader []byte
	}{
		{
			// Glyph 0 writes one pixel to control value 0; glyph 1 moves its point 1 up by it.
			name:   "control values",
			writer: []byte{opPUSHB0 + 1, 0, 64, opWCVTP},
			reader: []byte{opSVTCA0, opPUSHB0 + 1, 1, 0, opRCVT, opSHPIX},
		},
		{
			name:   "storage",
			writer: []byte{opPUSHB0 + 1, 0, 64, opWS},
			reader: []byte{opSVTCA0, opPUSHB0 + 1, 1, 0, opRS, opSHPIX},
		},
		{
			// Glyph 0 sets twilight point 0 a pixel up; glyph 1 reads it back and moves its point 1 by it.
			name:   "twilight zone",
			writer: []byte{opSVTCA0, opPUSHB0, 0, opSZP2, opPUSHB0 + 1, 0, 64, opSCFS},
			reader: []byte{opSVTCA0, opPUSHB0 + 2, 1, 0, 0, opSZP2, opGC0, opPUSHB0, 1, opSZP2, opSHPIX},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			in := triangleFont(t, tc.writer, tc.reader)
			var o Outline
			if !in.Outline(2, &o) || len(o.Points) != 6 {
				t.Fatal("the composite did not load")
			}
			if o.Points[4].Y != 64 {
				t.Errorf("second component's point at %v, want it moved up a pixel by the first's write", o.Points[4])
			}
			if !in.Outline(1, &o) || o.Points[1].Y != 0 {
				t.Errorf("glyph 1 alone has its point at %v, want the composite's write gone", o.Points[1])
			}
		})
	}
}

// TestComponentsShareBackwardCompatibility checks that a component's program turning backward compatibility off
// leaves it off for the next component's, as FreeType sets the mode once per glyph load, and that the next glyph
// starts in the font's mode again.
func TestComponentsShareBackwardCompatibility(t *testing.T) {
	// Glyph 0 turns backward compatibility off; glyph 1 moves its point 1, at x 100 units, right a pixel.
	in := triangleFontWithPrep(t, nil, []byte{opPUSHB0 + 1, 4, 3, opINSTCTRL},
		[]byte{opSVTCA0 + 1, opPUSHB0 + 1, 1, 64, opSHPIX})
	var o Outline
	if !in.Outline(2, &o) || len(o.Points) != 6 {
		t.Fatal("the composite did not load")
	}
	if o.Points[4].X != 128 {
		t.Errorf("second component's point at %v, want it moved right a pixel", o.Points[4])
	}
	if !in.Outline(1, &o) || o.Points[1].X != 64 {
		t.Errorf("glyph 1 alone has its point at %v, want it left in backward compatibility mode", o.Points[1])
	}
}

// TestUninstructedComponentAfterWaiver checks that a component with no instructions, loaded after another's program
// turned backward compatibility off, has its phantom points rounded as outside the mode, as in FreeType, which here
// gives the composite the rounded advance of the component whose metrics it uses.
func TestUninstructedComponentAfterWaiver(t *testing.T) {
	// Glyph 1 is 150 units wide, a pixel and a half; the composite takes its metrics.
	composite := []byte{
		0xFF, 0xFF, 0, 0, 0, 0, 0, 0, 0, 0,
		0, compArgsAreXYValues | compMoreComponents, 0, 0, 0, 0,
		compUseMyMetrics >> 8, compArgsAreXYValues, 0, 1, 0, 0,
	}
	in := glyphFont(t, nil, []uint16{100, 150, 0},
		testTriangle([]byte{opPUSHB0 + 1, 4, 3, opINSTCTRL}), testTriangle(nil), composite)
	var o Outline
	if !in.Outline(2, &o) || o.Advance != 128 {
		t.Errorf("composite advance %d, want 128, the component's rounded", o.Advance)
	}
	if !in.Outline(1, &o) || o.Advance != 96 {
		t.Errorf("glyph 1 alone has advance %d, want 96, unrounded in backward compatibility mode", o.Advance)
	}
}

// TestCompositeWithoutPointsRunsNoProgram checks that a composite of a glyph with no outline does not run its own
// program, as in FreeType, and keeps its advance unrounded.
func TestCompositeWithoutPointsRunsNoProgram(t *testing.T) {
	// The composite is 650 units wide, six pixels and a half, and its program would move its advance two pixels right.
	program := []byte{opPUSHB0 + 1, 4, 3, opINSTCTRL, opSVTCA0 + 1, opPUSHB0 + 1, 1, 128, opSHPIX}
	composite := []byte{0xFF, 0xFF, 0, 0, 0, 0, 0, 0, 0, 0}
	composite = append(composite, compHaveInstructions>>8, compArgsAreXYValues, 0, 0, 0, 0)
	composite = binary.BigEndian.AppendUint16(composite, uint16(len(program)))
	composite = append(composite, program...)
	in := glyphFont(t, nil, []uint16{650, 650}, nil, composite)
	var o Outline
	if !in.Outline(1, &o) || o.Advance != 416 {
		t.Errorf("composite advance %d, want 416, as scaled", o.Advance)
	}
}

// TestIPWithoutSecondReference checks that IP with rp2 out of range still moves its points, to their original distance
// from rp1, as FreeType does, rather than being skipped. That distance is the one in font units, unscaled, as in
// FreeType (Ins_IP).
func TestIPWithoutSecondReference(t *testing.T) {
	// Point 2 is 100 units up, a pixel; moved up another, IP puts it 100/64 of a pixel above point 0.
	in := triangleFont(t, []byte{
		opSVTCA0, opPUSHB0 + 1, 2, 64, opSHPIX,
		opPUSHB0, 0, opSRP1, opPUSHB0, 99, opSRP2, opPUSHB0, 2, opIP,
	})
	var o Outline
	if !in.Outline(0, &o) || o.Points[2].Y != 100 {
		t.Errorf("point 2 at %v, want (0, 100)", o.Points[2])
	}
}
