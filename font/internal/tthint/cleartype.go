// Copyright (c) 2026-2027 by Richard A. Wilkes. All rights reserved.
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, version 2.0. If a copy of the MPL was not distributed with
// this file, You can obtain one at http://mozilla.org/MPL/2.0/.
//
// This Source Code Form is "Incompatible With Secondary Licenses", as
// defined by the Mozilla Public License, version 2.0.

package tthint

import "encoding/binary"

// ClearType selects the set of ClearType behaviors the interpreter applies.
type ClearType uint8

// The possible ClearType values.
const (
	// ClearTypeClassic grid fits every glyph, sets the symmetric smoothing bit of GETINFO at every size, and rounds
	// horizontal moves to whole pixels. It is FreeType 2.13's behavior, but for a few rules of later versions (see the
	// package comment), and that of Skrifa's HintingInstance.
	ClearTypeClassic ClearType = iota
	// ClearTypeEnhanced lets a version 1 gasp table select symmetric smoothing per size, and grid fitting per size for
	// a smooth target and a font that is not hint-reliant, and leaves the horizontal moves of glyphs that opt out of
	// backward compatibility unrounded, as DirectWrite does. It is the default of Skrifa's newer scaler, and close to
	// FreeType 2.15.0 (see the package comment).
	ClearTypeEnhanced
)

// The gasp behavior flags the policy reads.
const (
	gaspSymmetricGridFit   = 0x0004
	gaspSymmetricSmoothing = 0x0008
)

// rasterPolicy is the smoothing and grid fitting a font asks for at a size. Windows reads the same two properties from
// the same table, so honoring them makes text match Windows.
type rasterPolicy struct {
	// symmetricSmoothing is false when the font expects anti-aliasing only along the horizontal axis. It also sets the
	// symmetric smoothing bit of GETINFO.
	symmetricSmoothing bool
	// gridFit is false when the font asks not to be hinted at all.
	gridFit bool
}

// defaultRasterPolicy is the policy of ClearTypeClassic, whatever the font says.
var defaultRasterPolicy = rasterPolicy{symmetricSmoothing: true, gridFit: true}

// fallbackRasterPolicy returns the policy DirectWrite applies when no version 1 gasp range covers the size: asymmetric
// smoothing through 20 ppem for a font that has glyph instructions, and symmetric smoothing for everything else.
func fallbackRasterPolicy(hasGlyphInstructions bool, ppem int) rasterPolicy {
	return rasterPolicy{
		symmetricSmoothing: !hasGlyphInstructions || ppem > 20,
		gridFit:            hasGlyphInstructions,
	}
}

// rasterPolicy resolves the font's policy at the integer ppem its instructions see. The first version 1 gasp range
// whose largest size is at least ppem decides; a table that is short for the ranges it declares is ignored whole.
func (f *Font) rasterPolicy(ppem int) rasterPolicy {
	ppem = max(0, min(ppem, 0xFFFF))
	policy := fallbackRasterPolicy(f.maxInstructions != 0, ppem)
	gasp := f.gasp
	if len(gasp) < 4 || binary.BigEndian.Uint16(gasp) < 1 {
		return policy
	}
	count := int(binary.BigEndian.Uint16(gasp[2:]))
	if len(gasp) < 4+4*count {
		return policy
	}
	for i := range count {
		gaspRange := gasp[4+4*i:]
		if ppem <= int(binary.BigEndian.Uint16(gaspRange)) {
			behavior := binary.BigEndian.Uint16(gaspRange[2:])
			policy.symmetricSmoothing = behavior&gaspSymmetricSmoothing != 0
			policy.gridFit = behavior&gaspSymmetricGridFit != 0
			break
		}
	}
	return policy
}

// clearTypeState is the ClearType configuration of one instance.
type clearTypeState struct {
	mode ClearType
	// hintReliant is the font's: its glyph programs run without backward compatibility, and the native ClearType
	// adjustments are skipped.
	hintReliant bool
	// policy is the one resolved for the instance's size, the default one under ClearTypeClassic.
	policy rasterPolicy
}

func newClearTypeState(mode ClearType, hintReliant bool, policy rasterPolicy) clearTypeState {
	if mode != ClearTypeEnhanced {
		return clearTypeState{mode: ClearTypeClassic, hintReliant: hintReliant, policy: defaultRasterPolicy}
	}
	return clearTypeState{mode: mode, hintReliant: hintReliant, policy: policy}
}

// isNativeEnhanced reports whether the native ClearType adjustments to the interpreter are active.
func (c clearTypeState) isNativeEnhanced() bool {
	return c.mode == ClearTypeEnhanced && !c.hintReliant
}

// symmetricSmoothing returns the symmetric smoothing bit GETINFO reports.
func (c clearTypeState) symmetricSmoothing() bool {
	return c.mode == ClearTypeClassic || c.policy.symmetricSmoothing
}
