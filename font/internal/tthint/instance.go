// Copyright (c) 2026-2027 by Richard A. Wilkes. All rights reserved.
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, version 2.0. If a copy of the MPL was not distributed with
// this file, You can obtain one at http://mozilla.org/MPL/2.0/.
//
// This Source Code Form is "Incompatible With Secondary Licenses", as
// defined by the Mozilla Public License, version 2.0.

package tthint

import (
	"errors"
	"math"
	"unsafe"
)

// Instance is a Font prepared for one size and rendering target: its font and control value programs have been run,
// and the definitions they made and the state the control value program left are what every glyph program starts
// from. It is immutable and safe for concurrent use.
type Instance struct {
	font             *Font
	functions        []definition
	instructions     []definition
	cvt              []int32
	storage          []int32
	twilightScaled   []Point
	twilightOriginal []Point
	twilightFlags    []uint8
	graphics         retainedState
	scale            int32
	clearType        clearTypeState
	// hdmxSize is the size whose hdmx record supplies advances, -1 for none.
	hdmxSize int
	// hinted is false at a size the font turns hinting off at, where glyphs are loaded unhinted.
	hinted bool
	// queries are the questions about the target the font and control value programs asked (Queries).
	queries TargetQueries
}

// scratch is the memory one glyph load needs, which the font decides, whatever the size: it is pooled per Font
// (Font.scratch), so that a size the caller has dropped holds none of it, and the pooled memory grows with the loads
// running at once rather than with the sizes prepared.
type scratch struct {
	simple           simpleGlyph
	stack            []int32
	cvt              []int32
	storage          []int32
	twilightScaled   []Point
	twilightOriginal []Point
	twilightFlags    []uint8
	unscaled         []Point
	original         []Point
	scaled           []Point
	flags            []uint8
	contours         []uint16
	engine           engine
	work             int // what the glyph being loaded has charged against the budget so far
	// cvtWritten and storageWritten report that a program of the glyph being loaded has written to cvt or storage,
	// which then hold the values every later program of the glyph starts from.
	cvtWritten     bool
	storageWritten bool
	// twilightCopied reports that the twilight zone of the glyph being loaded has been copied from the instance's.
	twilightCopied bool
	// mode is the backward compatibility mode the glyph's last program left, loadModeUnset before any has run.
	mode loadMode
	// queries are the questions about the target the glyph's programs have asked.
	queries TargetQueries
}

// NewInstance prepares the font for hinting at ppem pixels per em, which need not be a whole number unless the font
// insists, and with the given ClearType behaviors. It fails if the font's setup programs do, in which case the font is
// best drawn unhinted at this size.
//
// A font can also turn hinting off at a size, which fonts do for sizes their instructions were not written for:
// through its control value program, or under ClearTypeEnhanced through its gasp table. The instance then loads
// glyphs unhinted (IsHinted), as Skrifa draws them: at the size the interpreter would have run at when the program
// turned hinting off, since FreeType chooses its scale before it reads the program's flag, and at the requested size
// when the gasp table did, since FreeType reads that first.
func (f *Font) NewInstance(ppem float32, target Target, mode ClearType) (*Instance, error) {
	if !(ppem > 0) || ppem > 0x4000 {
		return nil, errors.New("invalid size")
	}
	size := int32(ppem * 64)
	if f.forceIntegerPPEM {
		size = round26(size)
	}
	if size <= 0 {
		// A size that rounds to nothing would scale every point to the origin.
		return nil, errors.New("invalid size")
	}
	if int64(size)<<16/int64(f.unitsPerEm) > math.MaxInt32 {
		// The 16.16 scale would wrap, and turn the outline inside out.
		return nil, errors.New("invalid size")
	}
	scale := divFixed(size, int32(f.unitsPerEm))
	// The integer ppem instructions see is rounded in fixed point, as FreeType does.
	roundedPPEM := (mulFixed(scale, int32(f.unitsPerEm)) + 32) >> 6
	in := &Instance{
		font:             f,
		scale:            scale,
		hdmxSize:         f.hdmxSize(int(roundedPPEM)),
		hinted:           true,
		functions:        make([]definition, f.maxFunctionDefs),
		instructions:     make([]definition, f.maxInstrDefs),
		cvt:              make([]int32, len(f.cvt)),
		storage:          make([]int32, f.maxStorage),
		twilightScaled:   make([]Point, f.maxTwilight),
		twilightOriginal: make([]Point, f.maxTwilight),
		twilightFlags:    make([]uint8, f.maxTwilight),
		clearType:        newClearTypeState(mode, f.hintReliant, f.rasterPolicy(int(roundedPPEM))),
	}
	// Control values are held in 26.6 already, hence the odd scale.
	cvtScale := scale >> 6
	scaleControlValues := func() {
		for i, v := range f.cvt {
			in.cvt[i] = mulFixed(int32(v)*64, cvtScale)
		}
	}
	scaleControlValues()
	e := engine{
		bytecode:     [3][]byte{f.fpgm, f.prep, nil},
		functions:    in.functions,
		instructions: in.instructions,
		cvt:          in.cvt,
		storage:      in.storage,
		stack:        make([]int32, f.maxStack),
		cvtLen:       len(f.cvt),
		defsWritable: true,
		hintReliant:  f.hintReliant,
		clearType:    in.clearType,
	}
	e.gs.retainedState = newRetainedState(scale, roundedPPEM, target)
	e.gs.zones[zoneTwilight] = zone{
		original: in.twilightOriginal,
		points:   in.twilightScaled,
		flags:    in.twilightFlags,
		contours: []uint16{uint16(len(in.twilightScaled))},
	}
	e.setLoopLimit()
	if err := e.runProgram(programFont); err != nil {
		return nil, err
	}
	// The control value program starts from what FreeType gives it, whatever the font program wrote outside its
	// definitions: the default graphics state, the control values as scaled from the font, the storage cleared and the
	// twilight points at the origin (tt_size_run_prep). The twilight points' flags are left, as FreeType leaves them.
	// That is 2.13 and 2.15; 2.14 keeps some of the font program's graphics state for a font with no control value
	// program. Skrifa runs it on from the state the font program left.
	e.gs.retainedState = newRetainedState(scale, roundedPPEM, target)
	scaleControlValues()
	clear(in.storage)
	clear(in.twilightScaled)
	clear(in.twilightOriginal)
	e.work = 0
	if err := e.runProgram(programControlValue); err != nil {
		return nil, err
	}
	in.graphics = e.gs.retainedState
	in.queries = e.queries
	switch {
	case in.graphics.instructControl&1 != 0:
		// Bit 0 of the instruction control flags disables the glyph programs entirely.
		in.hinted = false
	case in.clearType.isNativeEnhanced() && target.isSmooth() && !in.clearType.policy.gridFit:
		// A font that clears the ClearType grid fitting flag for the size asks not to be grid fit at all.
		in.hinted = false
		in.scale = divFixed(int32(ppem*64), int32(f.unitsPerEm))
	}
	return in, nil
}

// newScratch returns the memory for one glyph load of the font.
func (f *Font) newScratch() any {
	return &scratch{
		stack:            make([]int32, f.maxStack),
		cvt:              make([]int32, len(f.cvt)),
		storage:          make([]int32, f.maxStorage),
		twilightScaled:   make([]Point, f.maxTwilight),
		twilightOriginal: make([]Point, f.maxTwilight),
		twilightFlags:    make([]uint8, f.maxTwilight),
	}
}

// getScratch returns pooled memory for one glyph load.
func (in *Instance) getScratch() *scratch {
	s, _ := in.font.scratch.Get().(*scratch)
	return s
}

// putScratch gives s back to the pool, without the references its engine holds to the instance's tables (its scaled
// control values, storage, and function and instruction definitions), which would otherwise keep those, though not the
// instance itself, alive as long as the pool holds s.
func (in *Instance) putScratch(s *scratch) {
	s.engine = engine{}
	in.font.scratch.Put(s)
}

// Bytes returns about how much memory the instance holds: what the font's maxp table declares, up to a few megabytes,
// and its control values, as many as its cvt table has, which nothing bounds. The scratch memory of glyph loads,
// pooled for the font and given back to the collector, is not counted.
func (in *Instance) Bytes() int {
	return int(unsafe.Sizeof(*in)) + (len(in.functions)+len(in.instructions))*int(unsafe.Sizeof(definition{})) +
		4*(len(in.cvt)+len(in.storage)) + len(in.twilightScaled)*int(2*unsafe.Sizeof(Point{})+1)
}

// Queries returns the questions about the target the font and control value programs asked. What those leave behind
// is what every glyph program starts from, so for another smooth target that answers one of them differently any
// glyph may come out differently.
func (in *Instance) Queries() TargetQueries { return in.queries }

// IsHinted reports whether glyphs are hinted, false at a size the font turns hinting off at.
func (in *Instance) IsHinted() bool { return in.hinted }

// roundCompositeXOffset reports whether the horizontal offset of a component that asks to be rounded to the grid is
// rounded to a whole pixel. Under ClearTypeClassic it never is, as in FreeType 2.13. Under ClearTypeEnhanced it is
// only for monochrome rendering and hint-reliant fonts, as in FreeType 2.15.0: otherwise ClearType places components on
// a finer horizontal grid, which the interpreter approximates by not rounding at all.
func (in *Instance) roundCompositeXOffset() bool {
	return in.clearType.mode == ClearTypeEnhanced && (!in.graphics.target.isSmooth() || in.clearType.hintReliant)
}

// backwardCompatibility reports whether glyph programs start out in backward compatibility mode.
func (in *Instance) backwardCompatibility() bool {
	return in.graphics.glyphBackwardCompatibility(in.font.hintReliant)
}

// hint runs a glyph program over the given points, which end with the four phantom points. Errors end the program
// and are otherwise ignored, leaving the points as far as it got. It reports whether the phantom points the program
// left are to be kept, which they are when it ended, in an error or not, outside backward compatibility mode.
func (in *Instance) hint(s *scratch, unscaled, original, scaled []Point, flags []uint8, contours []uint16,
	bytecode []byte, isComposite bool,
) (keepPhantom bool) {
	// A glyph starts from the twilight zone the control value program left, which is copied before its first program
	// and charged like the instructions; nothing has been charged before it, and a zone is far smaller than the budget.
	// Its later programs carry on with the copy, as FreeType's do (see below).
	work := s.work
	if !s.twilightCopied {
		work += len(in.twilightScaled)
		copy(s.twilightScaled, in.twilightScaled)
		copy(s.twilightOriginal, in.twilightOriginal)
		copy(s.twilightFlags, in.twilightFlags)
		s.twilightCopied = true
	}
	e := &s.engine
	*e = engine{
		bytecode:       [3][]byte{in.font.fpgm, in.font.prep, bytecode},
		functions:      in.functions,
		instructions:   in.instructions,
		cvt:            in.cvt,
		cvtScratch:     s.cvt,
		storage:        in.storage,
		storageScratch: s.storage,
		stack:          s.stack,
		cvtLen:         len(in.font.cvt),
		hintReliant:    in.font.hintReliant,
		clearType:      in.clearType,
		work:           work,
		loadMode:       s.mode,
	}
	// What a program writes to the control values, the storage and the twilight zone is seen by the programs that run
	// after it for the same glyph, its other components' and the composite's own, as in FreeType, whose glyph load
	// keeps one copy of each from the first write to the end. So is the backward compatibility mode an INSTCTRL
	// leaves, which FreeType sets once per glyph load (loadMode). ttfautohint's composites depend on it: their first,
	// dummy component sets a control value that the later ones test. Skrifa starts every program from the control
	// value program's tables instead; this package follows FreeType here because it imitates Skia's FreeType backend,
	// which draws the text of the platforms it stands in for, and every FreeType version agrees on it within a glyph
	// load. Across glyph loads they do not: FreeType keeps the twilight zone, and through 2.14 a WCVTF that is a
	// load's first write to the control values, for the loads after, so a glyph comes out differently depending on
	// what was loaded before it. Here, as in FreeType 2.15.0 for the control values, each glyph starts afresh.
	if s.cvtWritten {
		e.cvt, e.cvtScratch = s.cvt, nil
	}
	if s.storageWritten {
		e.storage, e.storageScratch = s.storage, nil
	}
	e.gs.retainedState = in.graphics
	e.gs.isComposite = isComposite
	e.gs.zones[zoneTwilight] = zone{
		original: s.twilightOriginal,
		points:   s.twilightScaled,
		flags:    s.twilightFlags,
		contours: []uint16{uint16(len(s.twilightScaled))},
	}
	e.gs.zones[zoneGlyph] = zone{
		unscaled: unscaled,
		original: original,
		points:   scaled,
		flags:    flags,
		contours: contours,
		vPhantom: len(scaled) - 2,
	}
	e.setLoopLimit()
	// An error here is the font's, and the outline is used as far as its program got, phantom points included.
	e.runProgram(programGlyph) //nolint:errcheck // a failed glyph program keeps what it did; see above
	s.work = e.work
	s.cvtWritten = e.cvtScratch == nil
	s.storageWritten = e.storageScratch == nil
	s.queries |= e.queries
	if e.gs.zones[zoneGlyph].vPhantomRead && e.gs.target.isSmooth() {
		s.queries |= QueriedGrayscaleClearType
	}
	s.mode = loadModeNative
	if e.gs.backwardCompatibility {
		s.mode = loadModeCompatible
	}
	return !e.gs.backwardCompatibility
}

// loadBackwardCompatibility reports whether the glyph being loaded is in backward compatibility mode: the mode its
// last program left, which an INSTCTRL in a glyph program can change for the rest of the load, or the one its programs
// start in if none has run yet.
func (in *Instance) loadBackwardCompatibility(s *scratch) bool {
	if s.mode == loadModeUnset {
		return in.backwardCompatibility()
	}
	return s.mode == loadModeCompatible
}
