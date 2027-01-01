// Copyright (c) 2026-2027 by Richard A. Wilkes. All rights reserved.
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, version 2.0. If a copy of the MPL was not distributed with
// this file, You can obtain one at http://mozilla.org/MPL/2.0/.
//
// This Source Code Form is "Incompatible With Secondary Licenses", as
// defined by the Mozilla Public License, version 2.0.

package tthint

const phantomPointCount = 4

// Outline is a hinted glyph outline.
type Outline struct {
	// Points are the outline's points in 26.6 pixels, y up, in the font's point order.
	Points []Point
	// OnCurve says, for each point, whether it is on the curve or a quadratic control point.
	OnCurve []bool
	// ContourEnds holds the index of the last point of each contour.
	ContourEnds []uint16
	// Advance is the glyph's advance width in 26.6 pixels at the size it was hinted for, which for a font that asks
	// for whole sizes is the rounded one: the distance between the two horizontal phantom points, as its programs
	// left them. When the glyph's programs start outside backward compatibility, the hdmx table's width for the size
	// takes its place where the table has one, as in Skrifa and FreeType (hdmxSize): the mode they start in decides,
	// as FreeType settles the width before any of them runs, not the one a program may switch to. At a size the font
	// turns hinting off at it is the unhinted advance, as in Skrifa and FreeType 2.15.0; FreeType 2.13.2 takes the hdmx
	// width there too, for a font that has turned backward compatibility off. It is set for a glyph with no outline too.
	Advance int32
	// Queries are the questions about the target the glyph's own programs asked. Hinted for another smooth target the
	// glyph comes out the same unless it, or the size's setup (Instance.Queries), asked a question that target answers
	// differently, so a caller that wants the glyph for several targets need only hint it again for those.
	Queries TargetQueries
}

// scaler loads one glyph: it scales its points, composes its components and runs the glyph programs. The points of
// everything loaded so far sit at the front of scaled and flags; while a glyph is being worked on, its own points are
// followed there by its four phantom points.
type scaler struct {
	in         *Instance
	s          *scratch
	components int
	points     int
	contours   int
	phantom    [phantomPointCount]Point
}

// Outline loads and hints a glyph, appending to the slices of dst, which may be the zero value or one being reused. It
// reports false for a glyph the font does not have or describes wrongly. A glyph with no outline is not an error and
// leaves dst empty.
func (in *Instance) Outline(gid uint16, dst *Outline) bool {
	s := in.getScratch()
	defer in.putScratch(s)
	sc := scaler{in: in, s: s}
	s.contours = s.contours[:0]
	s.work = 0
	s.cvtWritten, s.storageWritten, s.twilightCopied = false, false, false
	s.mode = loadModeUnset
	s.queries = 0
	if !sc.load(int(gid), 0) {
		return false
	}
	dst.Queries = s.queries
	dst.Advance = sc.phantom[1].X - sc.phantom[0].X
	if in.hinted && !in.backwardCompatibility() {
		if width, ok := in.font.hdmxWidth(in.hdmxSize, int(gid)); ok {
			dst.Advance = width * 64
		}
	}
	dst.Points = append(dst.Points[:0], s.scaled[:sc.points]...)
	// The outline is placed so that its origin, the first phantom point, is at zero.
	if shift := sc.phantom[0].X; shift != 0 {
		for i := range dst.Points {
			dst.Points[i].X -= shift
		}
	}
	dst.OnCurve = dst.OnCurve[:0]
	for _, flag := range s.flags[:sc.points] {
		dst.OnCurve = append(dst.OnCurve, flag&flagOnCurve != 0)
	}
	dst.ContourEnds = append(dst.ContourEnds[:0], s.contours[:sc.contours]...)
	return true
}

func (sc *scaler) scale(v int32) int32 { return mulFixed(v, sc.in.scale) }

func (sc *scaler) scalePoint(p Point) Point { return Point{X: sc.scale(p.X), Y: sc.scale(p.Y)} }

// reserve makes room in the accumulated buffers for n points.
func (sc *scaler) reserve(n int) {
	s := sc.s
	if n > len(s.scaled) {
		s.scaled = append(s.scaled, make([]Point, n-len(s.scaled))...)
		s.flags = append(s.flags, make([]uint8, n-len(s.flags))...)
	}
}

func grow(points []Point, n int) []Point {
	if n > cap(points) {
		return make([]Point, n)
	}
	return points[:n]
}

func (sc *scaler) load(gid, depth int) bool {
	if depth > maxRecursionDepth {
		return false
	}
	f := sc.in.font
	data, ok := f.glyphData(gid)
	if !ok {
		return false
	}
	var header glyphHeader
	var body []byte
	if len(data) != 0 {
		if header, body, ok = parseGlyphHeader(data); !ok {
			return false
		}
	}
	empty := len(data) == 0 || header.contours == 0
	if empty {
		// An empty glyph has no bounds either, whatever its header says, as in FreeType.
		header.xMin = 0
	}
	// The phantom points: the horizontal origin and advance, then the vertical ones, in font units for now.
	advance, lsb := f.hMetrics(gid)
	ascent, descent := int32(f.typoAscender), int32(f.typoDescender)
	sc.phantom[0] = Point{X: int32(header.xMin) - lsb}
	sc.phantom[1] = Point{X: sc.phantom[0].X + advance}
	sc.phantom[2] = Point{Y: ascent}
	sc.phantom[3] = Point{Y: ascent - (ascent - descent)}
	if sc.in.graphics.target.isGrayscaleClearType() {
		// FreeType centers the vertical ones on the advance for grayscale ClearType (tt_loader_set_pp), as from 2.14 for
		// the light target too. Skrifa leaves them at zero for every target.
		sc.phantom[2].X = advance / 2
		sc.phantom[3].X = advance / 2
	}
	switch {
	case empty:
		// A record that declares no contours is an empty glyph, as in FreeType, whatever else it holds. Skrifa reads
		// one as a simple glyph, and gives up one that stops at its header, along with every composite that uses it.
		for i := range sc.phantom {
			sc.phantom[i] = sc.scalePoint(sc.phantom[i])
		}
		return true
	case header.contours >= 0:
		return sc.loadSimple(body, header.contours)
	default:
		return sc.loadComposite(body, depth)
	}
}

func (sc *scaler) loadSimple(body []byte, contourCount int) bool {
	s := sc.s
	glyph := &s.simple
	if !parseSimpleGlyph(body, contourCount, glyph) {
		return false
	}
	pointCount := len(glyph.points)
	pointsStart := sc.points
	pointsEnd := pointsStart + pointCount + phantomPointCount
	// Contours may share an end point, so the points do not bound them.
	if pointsEnd > maxOutlinePoints || sc.contours+len(glyph.endPts) > maxOutlinePoints {
		return false
	}
	sc.reserve(pointsEnd)
	scaled := s.scaled[pointsStart:pointsEnd]
	flags := s.flags[pointsStart:pointsEnd]
	s.unscaled = grow(s.unscaled, pointCount+phantomPointCount)
	unscaled := s.unscaled
	copy(unscaled, glyph.points)
	for i, on := range glyph.onCurve {
		flags[i] = 0
		if on {
			flags[i] = flagOnCurve
		}
	}
	contoursStart := len(s.contours)
	s.contours = append(s.contours, glyph.endPts...)
	contours := s.contours[contoursStart:]
	sc.points += pointCount
	sc.contours += len(contours)
	for i, phantom := range sc.phantom {
		unscaled[pointCount+i] = phantom
		flags[pointCount+i] = 0
	}
	for i, p := range unscaled {
		scaled[i] = sc.scalePoint(p)
	}
	copy(sc.phantom[:], scaled[pointCount:])
	switch {
	case !sc.in.hinted:
		// Nothing is rounded either.
	case len(glyph.instructions) != 0:
		s.original = grow(s.original, len(scaled))
		copy(s.original, scaled)
		roundPhantom(scaled[pointCount:])
		if sc.in.hint(s, unscaled, s.original, scaled, flags, contours, glyph.instructions, false) {
			copy(sc.phantom[:], scaled[pointCount:])
		}
	case !sc.in.loadBackwardCompatibility(sc.s):
		roundPhantom(sc.phantom[:])
	}
	if pointsStart != 0 {
		for i := range contours {
			contours[i] += uint16(pointsStart)
		}
	}
	return true
}

// roundPhantom rounds the coordinates of the four phantom points that FreeType rounds once a glyph is to be hinted
// (TT_Hint_Glyph): the horizontal ones' x and the vertical ones' y. Skrifa rounds both coordinates of all four, which
// differs where the others are not zero: the vertical ones' x for grayscale ClearType, and whatever a program moved.
func roundPhantom(phantom []Point) {
	phantom[0].X = round26(phantom[0].X)
	phantom[1].X = round26(phantom[1].X)
	phantom[2].Y = round26(phantom[2].Y)
	phantom[3].Y = round26(phantom[3].Y)
}

// componentScale widens a 2.14 transform term to 16.16.
func componentScale(v int16) int32 { return int32(v) * 4 }

// hypot16 returns the length of a 16.16 vector, which is what a component's offset is scaled by when the font asks for
// that, as FreeType measures it (FT_Hypot, vectorLength). That is one unit off the exactly rounded length for some
// vectors, a unit of offset that rounding the offset to the grid can make a pixel. Skrifa uses an older approximation,
// the longer side plus three eighths of the shorter, which is 3% short for a component turned 45 degrees: half a pixel
// on an offset of 1000 units at 32 ppem.
func hypot16(a, b int32) int32 {
	return int32(vectorLength(int64(a), int64(b)))
}

func (sc *scaler) loadComposite(body []byte, depth int) bool {
	s := sc.s
	components, instructions, ok := parseCompositeGlyph(body)
	if !ok {
		return false
	}
	pointBase := sc.points
	contourBase := sc.contours
	for i := range sc.phantom {
		sc.phantom[i] = sc.scalePoint(sc.phantom[i])
	}
	for i := range components {
		c := &components[i]
		sc.components++
		if sc.components > maxComponents {
			return false
		}
		phantom := sc.phantom
		startPoint := sc.points
		if !sc.load(c.glyph, depth+1) {
			return false
		}
		endPoint := sc.points
		if c.flags&compUseMyMetrics == 0 {
			sc.phantom = phantom
		}
		xx, yx := componentScale(c.xx), componentScale(c.yx)
		xy, yy := componentScale(c.xy), componentScale(c.yy)
		haveTransform := c.flags&compHaveTransformMask != 0
		if haveTransform {
			for j := startPoint; j < endPoint; j++ {
				p := s.scaled[j]
				s.scaled[j] = Point{
					X: mulFixed(p.X, xx) + mulFixed(p.Y, xy),
					Y: mulFixed(p.X, yx) + mulFixed(p.Y, yy),
				}
			}
		}
		var offset Point
		if c.flags&compArgsAreXYValues != 0 {
			x, y := c.arg1, c.arg2
			if haveTransform && c.flags&(compScaledOffset|compUnscaledOffset) == compScaledOffset {
				x = mulFixed(x, hypot16(xx, xy))
				y = mulFixed(y, hypot16(yy, yx))
			}
			offset = sc.scalePoint(Point{X: x, Y: y})
			if c.flags&compRoundXYToGrid != 0 && sc.in.hinted {
				// The horizontal offset only lands on the pixel grid when the target is too coarse to place it more
				// precisely.
				if sc.in.roundCompositeXOffset() {
					offset.X = round26(offset.X)
				}
				offset.Y = round26(offset.Y)
			}
		} else if endPoint != startPoint {
			// The component is placed by making one of its points coincide with one of the composite's, which as in
			// Skrifa may be one of its own. Both are looked up among the points loaded so far: Skrifa bounds them by
			// its whole buffer, which lets an index that is out of range read whatever an earlier glyph left there. A
			// component with no points has nothing to place.
			base := pointBase + int(c.arg1)
			comp := startPoint + int(c.arg2)
			if base >= endPoint || comp >= endPoint {
				return false
			}
			offset = Point{X: s.scaled[base].X - s.scaled[comp].X, Y: s.scaled[base].Y - s.scaled[comp].Y}
		}
		if offset.X != 0 || offset.Y != 0 {
			for j := startPoint; j < endPoint; j++ {
				s.scaled[j].X += offset.X
				s.scaled[j].Y += offset.Y
			}
		}
	}
	// A composite whose components have no points runs no program of its own, and keeps its phantom points as they
	// are, as in FreeType. Skrifa runs it.
	if len(instructions) == 0 || !sc.in.hinted || sc.points == pointBase {
		return true
	}
	// The composite's own program sees all of its components' points as one glyph, already scaled, so the "unscaled"
	// points it measures against are the scaled ones.
	endPoint := sc.points + phantomPointCount
	if endPoint > maxOutlinePoints {
		return false
	}
	sc.reserve(endPoint)
	scaled := s.scaled[pointBase:endPoint]
	flags := s.flags[pointBase:endPoint]
	phantomStart := len(scaled) - phantomPointCount
	for i, phantom := range sc.phantom {
		scaled[phantomStart+i] = phantom
		flags[phantomStart+i] = 0
	}
	s.unscaled = grow(s.unscaled, len(scaled))
	copy(s.unscaled, scaled)
	s.original = grow(s.original, len(scaled))
	copy(s.original, scaled)
	roundPhantom(scaled[phantomStart:])
	for i := range flags {
		flags[i] &^= flagTouched
	}
	contours := s.contours[contourBase:sc.contours]
	if pointBase != 0 {
		for i := range contours {
			contours[i] -= uint16(pointBase)
		}
	}
	if sc.in.hint(s, s.unscaled, s.original, scaled, flags, contours, instructions, true) {
		copy(sc.phantom[:], scaled[phantomStart:])
	}
	if pointBase != 0 {
		for i := range contours {
			contours[i] += uint16(pointBase)
		}
	}
	return true
}
