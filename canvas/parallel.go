// Copyright (c) 2026-2027 by Richard A. Wilkes. All rights reserved.
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, version 2.0. If a copy of the MPL was not distributed with
// this file, You can obtain one at http://mozilla.org/MPL/2.0/.
//
// This Source Code Form is "Incompatible With Secondary Licenses", as
// defined by the Mozilla Public License, version 2.0.

// Row-band parallelism for large shaded fills. A gradient/image span evaluates per pixel, so a big shaded fill is the
// CPU throughput bottleneck; splitting it into horizontal row bands filled concurrently closes the gap. Each band
// builds its own blitter because shader blitters carry per-span scratch and cannot be shared across goroutines. Rect
// and full-device fills band byte-identically to the serial fill (a row's coverage is independent of the other rows);
// path fills do not (edge accumulation restarts at each band top; see fillPathShadedParallel).
//
// A plain color costs little per pixel, so its fill is banded only for a path with a great many segments, where the
// edges are the bottleneck (see fillPathSolidParallel).

package canvas

import (
	"sync"

	"github.com/richardwilkes/canvas/geom"
	"github.com/richardwilkes/canvas/path"
	"github.com/richardwilkes/canvas/raster"
)

// isBandableShaderBlitter reports whether a blitter is one of the per-span-scratch shader blitters whose per-pixel
// throughput dominates a large fill: a gradient/noise ShaderBlitter or the image LegacyShaderBlitter. The
// constant-collapse (BlendBlitter) and solid lanes are cheap and not worth the goroutine/blitter-rebuild overhead of
// banding.
func isBandableShaderBlitter(b raster.Blitter) bool {
	switch b.(type) {
	case *raster.ShaderBlitter, *raster.LegacyShaderBlitter:
		return true
	default:
		return false
	}
}

// fillRectShadedParallel fills devRect through per-band shader blitters concurrently. bounds are the band boundaries
// from raster.RectFillBandBounds (n+1 values; interior cuts integer-aligned, fractional top/bottom preserved). Each
// band builds its own blitter and fills its sub-rect; the union is byte-identical to the serial fill. The first band
// runs on the calling goroutine (one fewer worker, and it keeps the caller busy); the rest run in goroutines joined
// before returning, so every band's blitter is fully consumed by the time the draw completes.
//
// It takes the destination pixmap and raster clip directly rather than a *draw receiver: the goroutines necessarily
// capture (and so heap-escape) their inputs, and escape analysis is flow-insensitive, so a *draw receiver here would
// mark the whole draw struct as escaping in every caller — even the common non-shaded rect fill that never reaches this
// branch. Passing the already-heap pixmap/clip pointers keeps the draw value itself on the caller's stack.
func fillRectShadedParallel(dst *raster.Pixmap, rc *raster.Clip, devRect geom.Rect, paint *Paint, matrix *geom.Matrix, aa bool, bounds []float32) {
	var wg sync.WaitGroup
	for i := 1; i+1 < len(bounds); i++ {
		band := geom.RectLTRB(devRect.Left, bounds[i], devRect.Right, bounds[i+1])
		wg.Add(1)
		// A top-level worker (not a capturing closure): go f(args…) copies its value/pointer arguments onto the new
		// goroutine's stack without heap-allocating a closure per band.
		go fillRectShadedBandWorker(&wg, dst, rc, band, paint, matrix, aa)
	}
	fillRectShadedBand(dst, rc, geom.RectLTRB(devRect.Left, bounds[0], devRect.Right, bounds[1]), paint, matrix, aa)
	wg.Wait()
}

func fillRectShadedBandWorker(wg *sync.WaitGroup, dst *raster.Pixmap, rc *raster.Clip, band geom.Rect, paint *Paint, matrix *geom.Matrix, aa bool) {
	defer wg.Done()
	fillRectShadedBand(dst, rc, band, paint, matrix, aa)
}

// fillRectShadedBand builds an independent blitter for a single band and fills it, then recycles the blitter. It is
// safe to run concurrently with sibling bands: chooseBlitter/recycleBlitter use goroutine-safe pools, the blitter
// samples read-only paint/matrix/source-image state, and it writes only its band's (disjoint from the other bands')
// device rows. This is exactly the work the serial rect-fill lane does, restricted to the band's rows.
func fillRectShadedBand(dst *raster.Pixmap, rc *raster.Clip, band geom.Rect, paint *Paint, matrix *geom.Matrix, aa bool) {
	blitter := chooseBlitter(dst, paint, matrix)
	if aa {
		raster.AntiFillRect(band, rc, blitter)
	} else {
		raster.FillRectRasterClip(band, rc, blitter)
	}
	recycleBlitter(blitter)
}

// fillIRectShadedParallel fills the integer device rect devRect through per-band shader blitters concurrently — the
// drawPaint (full-device shaded fill) counterpart of fillRectShadedParallel. bounds are the integer band boundaries
// from raster.IRectFillBandBounds. Unlike the rect-fill lane this fills an integer rect via FillIRectRasterClip (no
// AA-rect edge coverage), which is per-row independent for any clip, so the union of the bands is byte-identical to the
// serial fill regardless of the clip shape. It takes dst/rc rather than a *draw receiver for the same escape-analysis
// reason fillRectShadedParallel does.
func fillIRectShadedParallel(dst *raster.Pixmap, rc *raster.Clip, devRect geom.IRect, paint *Paint, matrix *geom.Matrix, bounds []int32) {
	var wg sync.WaitGroup
	for i := 1; i+1 < len(bounds); i++ {
		band := geom.IRectLTRB(devRect.Left, bounds[i], devRect.Right, bounds[i+1])
		wg.Add(1)
		go fillIRectShadedBandWorker(&wg, dst, rc, band, paint, matrix)
	}
	fillIRectShadedBand(dst, rc, geom.IRectLTRB(devRect.Left, bounds[0], devRect.Right, bounds[1]), paint, matrix)
	wg.Wait()
}

func fillIRectShadedBandWorker(wg *sync.WaitGroup, dst *raster.Pixmap, rc *raster.Clip, band geom.IRect, paint *Paint, matrix *geom.Matrix) {
	defer wg.Done()
	fillIRectShadedBand(dst, rc, band, paint, matrix)
}

// fillIRectShadedBand is fillRectShadedBand for an integer-rect band, concurrency-safe with sibling bands for the same
// reasons.
func fillIRectShadedBand(dst *raster.Pixmap, rc *raster.Clip, band geom.IRect, paint *Paint, matrix *geom.Matrix) {
	blitter := chooseBlitter(dst, paint, matrix)
	raster.FillIRectRasterClip(band, rc, blitter)
	recycleBlitter(blitter)
}

// fillPathShadedParallel fills devPath through per-band shader blitters concurrently — the drawDevPath counterpart of
// fillRectShadedParallel for large shaded path fills. bounds are the integer band boundaries from
// raster.IRectFillBandBounds over the clip∩path-bounds rows; each band is the full clip width restricted to its rows.
// Unlike the rect lanes this banding is *not* byte-exact against the serial fill: the scan converters accumulate edge X
// positions incrementally from the top of the (band-clipped) edge list, so a boundary pixel's rounding or an AA seam
// step can differ (see raster.FillPathParallel's contract). Output is fully deterministic for a given clip/band split.
// The callers gate this lane to a simple-rect raster clip and a non-inverse fill, so each band is exactly
// AntiFillPath/FillPath over the band rect — the region form the serial rect-clip lane lowers to. devPath is shared
// read-only across the bands (the scan converters copy it into per-band edge lists) and outlives them (the wait below).
// It takes no *draw receiver for the same escape-analysis reason the rect lanes do.
func fillPathShadedParallel(dst *raster.Pixmap, devPath *path.Path, paint *Paint, matrix *geom.Matrix, aa bool, clip geom.IRect, bounds []int32) {
	// Resolve the lazily-cached state the concurrent bands would otherwise race to compute: the path's bounds and
	// convexity (both memoized on the shared Path; the scan converters query them per band) and the CTM's type mask
	// (memoized on the shared Matrix; chooseBlitter's shader compile reads it). After this, the bands touch that state
	// read-only. The paint's shader tree carries the same kind of lazily-memoized matrix masks internally (ptsToUnit,
	// local matrices); those are warmed by the caller's own serial chooseBlitter — drawDevPath always compiles one
	// blitter for this paint/matrix before taking this lane, exactly as the rect band lanes' callers do — so this
	// function requires that a chooseBlitter for the same paint/matrix happened-before on the calling goroutine.
	devPath.Bounds()
	devPath.GetConvexity()
	matrix.Type()
	var wg sync.WaitGroup
	for i := 1; i+1 < len(bounds); i++ {
		band := geom.IRectLTRB(clip.Left, bounds[i], clip.Right, bounds[i+1])
		wg.Add(1)
		go fillPathShadedBandWorker(&wg, dst, devPath, paint, matrix, aa, band)
	}
	fillPathShadedBand(dst, devPath, paint, matrix, aa, geom.IRectLTRB(clip.Left, bounds[0], clip.Right, bounds[1]))
	wg.Wait()
}

func fillPathShadedBandWorker(wg *sync.WaitGroup, dst *raster.Pixmap, devPath *path.Path, paint *Paint, matrix *geom.Matrix, aa bool, band geom.IRect) {
	defer wg.Done()
	fillPathShadedBand(dst, devPath, paint, matrix, aa, band)
}

// fillPathShadedBand builds an independent blitter for a single band and fills the path restricted to it, then recycles
// the blitter. Concurrency-safe with sibling bands: goroutine-safe blitter/edge pools, read-only
// path/paint/matrix/source sampling, and disjoint device rows.
func fillPathShadedBand(dst *raster.Pixmap, devPath *path.Path, paint *Paint, matrix *geom.Matrix, aa bool, band geom.IRect) {
	blitter := chooseBlitter(dst, paint, matrix)
	if aa {
		raster.AntiFillPath(devPath, band, blitter)
	} else {
		raster.FillPath(devPath, band, blitter)
	}
	recycleBlitter(blitter)
}

// solidPathBandMinVerbs is the fewest verbs a device-space path may have for its fill in a plain color to be banded.
// Only the edges of a path with a great many segments, such as the stroke of a long line, make such a fill slow.
// Shapes with fewer keep the serial fill, and with it the exact bytes.
const solidPathBandMinVerbs = 2048

// isDeviceBlitter reports whether a blitter is one of chooseBlitter's plain-color lanes. Their only state is the
// destination pixels, so bands that fill disjoint rows may share one.
func isDeviceBlitter(b raster.Blitter) bool {
	switch b.(type) {
	case *raster.SolidBlitter, *raster.BlendBlitter:
		return true
	default:
		return false
	}
}

// fillPathSolidParallel fills devPath through blitter in concurrent row bands: the drawDevPath lane for a plain color
// and a path of at least solidPathBandMinVerbs verbs. bounds are the band boundaries from raster.IRectFillBandBounds
// over the clip∩path-bounds rows, and the callers gate the lane as they do fillPathShadedParallel's, so each band is
// AntiFillPath/FillPath over the band rect. Like that lane, this one is deterministic but not byte-exact against the
// serial fill. The bands share blitter (see isDeviceBlitter). Each fills a path of its own from splitPathBands rather
// than devPath, since clipping every segment of so long a path against every band would cost more than the fill.
func fillPathSolidParallel(devPath *path.Path, blitter raster.Blitter, aa bool, clip geom.IRect, bounds []int32) {
	parts := make([]*path.Path, len(bounds)-1)
	for i := range parts {
		parts[i] = path.Borrow()
	}
	splitPathBands(devPath, bounds, parts)
	var wg sync.WaitGroup
	for i := 1; i < len(parts); i++ {
		band := geom.IRectLTRB(clip.Left, bounds[i], clip.Right, bounds[i+1])
		wg.Add(1)
		go fillPathSolidBandWorker(&wg, parts[i], blitter, aa, band)
	}
	fillPathSolidBand(parts[0], blitter, aa, geom.IRectLTRB(clip.Left, bounds[0], clip.Right, bounds[1]))
	wg.Wait()
	for _, part := range parts {
		path.Recycle(part)
	}
}

func fillPathSolidBandWorker(wg *sync.WaitGroup, part *path.Path, blitter raster.Blitter, aa bool, band geom.IRect) {
	defer wg.Done()
	fillPathSolidBand(part, blitter, aa, band)
}

// fillPathSolidBand fills one band's part of a path, restricted to the band.
func fillPathSolidBand(part *path.Path, blitter raster.Blitter, aa bool, band geom.IRect) {
	if aa {
		raster.AntiFillPath(part, band, blitter)
	} else {
		raster.FillPath(part, band, blitter)
	}
}

// splitPathBands appends to each of parts, which must be empty, the segments of p that come within a row of its band,
// the rows [bounds[i], bounds[i+1]) for parts[i], so that a fill of the part restricted to the band covers what a fill
// of p does there. p must be finite and its fill type not inverse.
//
// The segments of a contour that a band takes go into one contour of its part, in order, with a line across each gap.
// A curve stays within the hull of its points, so the segments left out of a gap, which join end to end, all lie a row
// or more above the band or all a row or more below it. The line across the gap therefore does too, and adds nothing
// to the band's rows. The edge that closes a contour is a segment like any other.
func splitPathBands(p *path.Path, bounds []int32, parts []*path.Path) {
	n := len(parts)
	for _, part := range parts {
		part.SetFillType(p.FillType())
	}
	// open is the contour of p that each part's last contour holds segments of, and last where that contour ends.
	open := make([]int, n)
	last := make([]geom.Point, n)
	top := float32(bounds[0])
	perRow := float32(n) / float32(bounds[n]-bounds[0])
	contour := 0
	add := func(verb path.Verb, pts *[4]geom.Point, count int, weight float32) {
		yMin, yMax := pts[0].Y, pts[0].Y
		for _, pt := range pts[1:count] {
			yMin = min(yMin, pt.Y)
			yMax = max(yMax, pt.Y)
		}
		// The first band whose rows, with one more below them, reach down past yMin: a guess from bands of equal
		// height, put right by the loops.
		first := 0
		if guess := (yMin - 1 - top) * perRow; guess >= float32(n) {
			first = n - 1
		} else if guess > 0 {
			first = int(guess)
		}
		for first > 0 && yMin < float32(bounds[first]+1) {
			first--
		}
		for first < n && yMin >= float32(bounds[first+1]+1) {
			first++
		}
		for i := first; i < n && yMax > float32(bounds[i]-1); i++ {
			part := parts[i]
			if open[i] != contour {
				open[i] = contour
				part.MoveToPt(pts[0])
			} else if last[i] != pts[0] {
				part.LineToPt(pts[0])
			}
			switch verb {
			case path.VerbQuad:
				part.QuadToPt(pts[1], pts[2])
			case path.VerbConic:
				part.ConicToPt(pts[1], pts[2], weight)
			case path.VerbCubic:
				part.CubicToPt(pts[1], pts[2], pts[3])
			default:
				part.LineToPt(pts[1])
			}
			last[i] = pts[count-1]
		}
	}
	var start, at geom.Point
	closeContour := func() {
		if at != start {
			add(path.VerbLine, &[4]geom.Point{at, start}, 2, 1)
			at = start
		}
	}
	iter := path.NewRawIter(p)
	for {
		verb, pts, weight, ok := iter.Next()
		if !ok {
			break
		}
		switch verb {
		case path.VerbMove:
			closeContour()
			contour++
			start, at = pts[0], pts[0]
		case path.VerbLine:
			add(verb, &pts, 2, weight)
			at = pts[1]
		case path.VerbQuad, path.VerbConic:
			add(verb, &pts, 3, weight)
			at = pts[2]
		case path.VerbCubic:
			add(verb, &pts, 4, weight)
			at = pts[3]
		case path.VerbClose:
			closeContour()
		}
	}
	closeContour()
}
