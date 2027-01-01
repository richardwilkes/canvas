// Copyright (c) 2026-2027 by Richard A. Wilkes. All rights reserved.
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, version 2.0. If a copy of the MPL was not distributed with
// this file, You can obtain one at http://mozilla.org/MPL/2.0/.
//
// This Source Code Form is "Incompatible With Secondary Licenses", as
// defined by the Mozilla Public License, version 2.0.

// Page-canvas level checks driven through the public document surface.

package pdf

import (
	"bytes"
	"testing"

	"github.com/richardwilkes/canvas/canvas"
	"github.com/richardwilkes/canvas/geom"
	"github.com/richardwilkes/canvas/raster"
	"github.com/richardwilkes/canvas/stream"
)

// TestDocumentDrawPaintAndClear drives a full-page paint fill through the page canvas: a full-page Clear (an opaque src
// draw that the fast-path reduces to src-over) plus an explicit DrawPaint, then verifies that both it and an empty page
// serialize structurally and that the drawn page carries more content than the empty one.
func TestDocumentDrawPaintAndClear(t *testing.T) {
	var out stream.MemoryWStream
	doc := NewDocument(&out, &Metadata{Title: "DrawPaint"})
	c := doc.BeginPageCanvas(120, 90)
	if c == nil {
		t.Fatal("BeginPageCanvas returned nil")
	}
	// Clear: opaque color, kSrc — checkFastPathIsSrcOver's solid lane folds it to kSrcOver.
	c.Clear(0xFF204080)
	p := canvas.NewPaint()
	p.Color = 0x80FF8040
	c.DrawPaint(p)
	// A src-blend translucent paint is NOT reducible to src-over and keeps its mode.
	p2 := canvas.NewPaint()
	p2.Color = 0x40104080
	p2.BlendMode = raster.BlendSrc
	c.DrawRect(geom.RectLTRB(10, 10, 60, 40), p2)
	doc.EndPage()
	doc.Close()

	data := out.Bytes()
	validatePDF(t, data)

	var emptyOut stream.MemoryWStream
	empty := NewDocument(&emptyOut, &Metadata{Title: "DrawPaint"})
	empty.BeginPageCanvas(120, 90)
	empty.EndPage()
	empty.Close()
	validatePDF(t, emptyOut.Bytes())
	if len(data) <= len(emptyOut.Bytes()) {
		t.Error("draw-paint page is not larger than an empty page")
	}
	if !bytes.Contains(data, []byte("/Type /Catalog")) {
		t.Error("output missing the document catalog")
	}
}
