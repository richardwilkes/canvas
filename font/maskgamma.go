// Copyright (c) 2026-2027 by Richard A. Wilkes. All rights reserved.
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, version 2.0. If a copy of the MPL was not distributed with
// this file, You can obtain one at http://mozilla.org/MPL/2.0/.
//
// This Source Code Form is "Incompatible With Secondary Licenses", as
// defined by the Mozilla Public License, version 2.0.

// Mask-gamma tables for the LCD16 lane: the per-channel gamma-correcting LUTs ("pre-blend") keyed by the paint's
// luminance color at three luminance bits per channel. A surface names the correction its LCD text gets
// (DeviceProps.TextGamma), as upstream's surface props carry a text gamma and contrast, and the scaler rec carries it
// in upstream's fixed-point steps. The tables for a correction are found when a scaler context is made, as upstream's
// are: the default's are built once and any other's are cached, but a linear correction's text needs none. The A8 lane
// never sees a pre-blend: it is ignored for every non-LCD rec.

package font

import (
	"math"
	"sync"

	"github.com/richardwilkes/canvas/colorcore"
)

// Mask-gamma table geometry: 3 luminance bits per channel, 8 tables of 256 entries each.
const (
	maskGammaLumBits   = 3
	maskGammaNumTables = 1 << maskGammaLumBits // 8
	maskGammaLumShift  = 8 - maskGammaLumBits  // 5
)

// The fixed-point steps a TextGamma stores its values in, upstream's: the gamma in 1/64ths, truncated, and the contrast
// in 1/255ths, rounded. The weight, which upstream does not have, is stored as the contrast is.
const (
	textGammaSteps    = 64
	textFractionSteps = 255
	// textGammaDefaultContrast is the default contrast, 0.5, in fraction steps (rounded up from 127.5).
	textGammaDefaultContrast = 128
	// textGammaMax is the largest gamma the steps hold, just short of upstream's exclusive bound of 4.
	textGammaMax = float32(255) / textGammaSteps
	// textGammaMin is the smallest gamma other than zero: see NewTextGamma.
	textGammaMin = 0.25
	// maxTextGammaTables bounds the cache of tables for corrections other than the default.
	maxTextGammaTables = 16
)

// scale255Lum3 scales a 3-bit value to [0, 255] by bit replication.
func scale255Lum3(base uint32) uint32 {
	base <<= maskGammaLumShift
	lum := base
	for i := uint32(maskGammaLumBits); i < 8; i += maskGammaLumBits {
		lum |= base >> i
	}
	return lum
}

// MaskGammaCanonicalColor returns the closest color representable with 3 luminance bits per channel (alpha forced
// opaque).
func MaskGammaCanonicalColor(c colorcore.Color) colorcore.Color {
	return colorcore.RGB(
		uint8(scale255Lum3(uint32(c.R())>>maskGammaLumShift)),
		uint8(scale255Lum3(uint32(c.G())>>maskGammaLumShift)),
		uint8(scale255Lum3(uint32(c.B())>>maskGammaLumShift)),
	)
}

// srgbToLuma converts an sRGB-encoded luminance value to linear luma.
func srgbToLuma(luminance float32) float32 {
	if luminance <= 0.04045 {
		return luminance / 12.92
	}
	return float32(math.Pow(float64((luminance+0.055)/1.055), 2.4))
}

// srgbFromLuma converts a linear luma value to sRGB encoding.
func srgbFromLuma(luma float32) float32 {
	if luma <= 0.0031308 {
		return luma * 12.92
	}
	return 1.055*float32(math.Pow(float64(luma), 1/2.4)) - 0.055
}

// applyContrast boosts srca's coverage by contrast, most at mid coverage; 0 and 1 are unchanged.
func applyContrast(srca, contrast float32) float32 {
	return srca + (1.0-srca)*contrast*srca
}

// roundToU8 rounds x to the nearest integer and truncates to a byte, for in-range inputs.
func roundToU8(x float32) uint8 {
	return uint8(int(math.Floor(float64(x) + 0.5)))
}

// buildCorrectingLUT builds a gamma-correcting LUT over the luminance curve for gamma (sRGB when zero, a power law
// otherwise) on both sides, since the paint color is always in the device color space. weight scales the correction,
// from 0 (raw linear coverage) to 1 (the full correction).
//
// Upstream guards the final divide by (src - dst) with a "src is close to dst" branch, a plain contrast ramp whenever
// |src - dst| < 1/256, because it serves any luminance-bit count. Here the geometry is fixed at 3 bits:
// maskGammaTables.build only passes scale255Lum3(i) for i in 0..7, so srcI is one of {0, 36, 73, 109, 146, 182, 219,
// 255} and |2*src - 1|, which is |src - dst|, never drops below 0.1451, ~37x the threshold. The branch is therefore
// omitted; TestMaskGammaStabilityBranchUnneeded pins the margin, so a change to the table geometry fails there rather
// than silently reaching an unguarded divide.
func buildCorrectingLUT(table *[256]uint8, srcI uint32, contrast, gamma, weight float32) {
	toLuma, fromLuma := srgbToLuma, srgbFromLuma
	if gamma != 0 {
		toLuma = func(v float32) float32 { return float32(math.Pow(float64(v), float64(gamma))) }
		fromLuma = func(v float32) float32 { return float32(math.Pow(float64(v), 1/float64(gamma))) }
	}
	src := float32(srcI) / 255.0
	linSrc := toLuma(src)
	// Guess at the dst. The perceptual inverse provides smaller visual discontinuities when slight changes to
	// desaturated colors cause a channel to map to a different correcting lut with neighboring srcI.
	dst := 1.0 - src
	linDst := toLuma(dst)

	// Contrast value tapers off to 0 as the src luminance becomes white.
	adjustedContrast := contrast * linDst

	for i := range 256 {
		rawSrca := float32(i) / 255.0
		srca := applyContrast(rawSrca, adjustedContrast)
		dsta := 1.0 - srca

		// Calculate the output we want.
		linOut := linSrc*srca + dsta*linDst
		out := fromLuma(linOut)

		// Undo what the blit blend will do.
		result := (out - dst) / (src - dst)

		// Skipping the lerp at weight 1 keeps the default tables bit-identical to upstream's.
		if weight != 1 {
			result = rawSrca + (result-rawSrca)*weight
		}
		table[i] = roundToU8(255.0 * result)
	}
}

// TextGamma is the correction LCD subpixel text is drawn with: the device gamma, text contrast and correction weight
// its correcting tables are built for, in upstream's fixed-point steps. A surface names one in its props
// (DeviceProps.TextGamma), so that text on displays set up differently can be corrected for each, and corrections that
// store the same steps are equal.
//
// The zero value is the default correction: the sRGB curve, a contrast of 0.5 and the full weight. The contrast is
// Skia's SK_GAMMA_CONTRAST, chosen there as a compromise: lower values leave small text washed out (though correctly
// so), while higher ones worsen LCD fringing and lose the smoothing of partial coverage.
type TextGamma struct {
	gamma uint8 // in gamma steps, zero for the sRGB curve
	// contrastDelta is the contrast in fraction steps less the default's, wrapping, so that the zero value has the
	// default contrast.
	contrastDelta uint8
	// weightShortfall is how many fraction steps the weight falls short of 1, so that the zero value has the full
	// weight.
	weightShortfall uint8
}

// NewTextGamma returns the correction for a device gamma, text contrast and weight, the values Skia takes from
// SkSurfaceProps and a platform from the user's text settings, stored as upstream's scaler rec stores them: the gamma
// truncated to 1/64ths, the contrast and the weight rounded to 1/255ths.
//
// A gamma of zero selects the sRGB curve; any other is a power-law exponent from 0.25 through 255/64. The contrast runs
// from 0 through 1. The weight is how much of the correction is applied, from 0 (raw linear coverage, which is what
// FreeType hands its clients) to 1 (the full correction). The full correction is what blending in sRGB-encoded space
// calls for, but it draws text visibly heavier than the platform text stacks do. A value outside its range is clamped
// into it, except that a negative or NaN gamma selects the sRGB curve, and a NaN contrast or weight is 0.
//
// No real display has a gamma below 1. The floor of 0.25 is this package's own and is not needed for the tables, which
// are sound at every step down to 1/64. Skia does not clamp the gamma in SkSurfaceProps, only asserting its range in
// debug builds, so its steps keep anything from 1/64 up and turn anything below into sRGB.
func NewTextGamma(gamma, contrast, weight float32) TextGamma {
	// NaN fails every comparison, which gives it the sRGB curve, no contrast and no weight.
	var g TextGamma
	if gamma > 0 {
		g.gamma = uint8(max(textGammaMin, min(gamma, textGammaMax)) * textGammaSteps)
	}
	if !(contrast > 0) {
		contrast = 0
	}
	if !(weight > 0) {
		weight = 0
	}
	g.contrastDelta = uint8(min(contrast, 1)*textFractionSteps+0.5) - textGammaDefaultContrast
	g.weightShortfall = textFractionSteps - uint8(min(weight, 1)*textFractionSteps+0.5)
	return g
}

// Gamma returns the device gamma, zero for the sRGB curve.
func (g TextGamma) Gamma() float32 { return float32(g.gamma) / textGammaSteps }

// Contrast returns the text contrast.
func (g TextGamma) Contrast() float32 { return float32(g.contrastSteps()) / textFractionSteps }

// Weight returns how much of the correction is applied.
func (g TextGamma) Weight() float32 {
	return float32(textFractionSteps-g.weightShortfall) / textFractionSteps
}

// contrastSteps returns the contrast in fraction steps.
func (g TextGamma) contrastSteps() uint8 { return g.contrastDelta + textGammaDefaultContrast }

// isLinear reports whether g leaves coverage as it is: a gamma of 1 with no contrast, or no weight. Upstream builds no
// tables for the former (its linear_gamma), as they would be the identity, and no pre-blend is built for either here;
// TestTextGammaLinearTablesAreIdentity pins that they would be. Their tables are built only if LUTData asks for them.
func (g TextGamma) isLinear() bool {
	return g.weightShortfall == textFractionSteps || (g.gamma == textGammaSteps && g.contrastSteps() == 0)
}

// maskGammaTables is one correction's tables: 8 tables of 256 entries, table i built for the luminance
// scale255Lum3(i). Once built they are immutable: scaler contexts on any goroutine read them through the row pointers
// getMaskPreBlend hands out, and the cache dropping them leaves those rows valid.
type maskGammaTables [maskGammaNumTables][256]uint8

func (t *maskGammaTables) build(g TextGamma) {
	for i := range uint32(maskGammaNumTables) {
		buildCorrectingLUT(&t[i], scale255Lum3(i), g.Contrast(), g.Gamma(), g.Weight())
	}
}

var (
	defaultMaskGammaTables     maskGammaTables
	defaultMaskGammaTablesOnce sync.Once
	// maskGammaTablesCache holds the tables of the other corrections in use, where upstream keeps only the last one,
	// so that windows on displays set up differently do not rebuild them in turn. It is emptied when full.
	maskGammaTablesLock  sync.Mutex
	maskGammaTablesCache = make(map[TextGamma]*maskGammaTables)
)

// tables returns g's tables, building them if need be.
func (g TextGamma) tables() *maskGammaTables {
	if g == (TextGamma{}) {
		defaultMaskGammaTablesOnce.Do(func() { defaultMaskGammaTables.build(g) })
		return &defaultMaskGammaTables
	}
	maskGammaTablesLock.Lock()
	defer maskGammaTablesLock.Unlock()
	t := maskGammaTablesCache[g]
	if t == nil {
		if len(maskGammaTablesCache) >= maxTextGammaTables {
			clear(maskGammaTablesCache)
		}
		t = new(maskGammaTables)
		t.build(g)
		maskGammaTablesCache[g] = t
	}
	return t
}

// maskPreBlend holds the r/g/b correcting tables for a rec's luminance color. The zero value (all nil) is the
// non-applicable pre-blend.
type maskPreBlend struct {
	r, g, b *[256]uint8
}

// isApplicable reports whether this pre-blend has been populated.
func (p *maskPreBlend) isApplicable() bool { return p.g != nil }

// getMaskPreBlend expands the rec's luminance color into a pre-blend over the correction's tables, or the
// non-applicable one for a linear correction. Non-LCD recs never call this.
func getMaskPreBlend(gamma TextGamma, lumBits colorcore.Color) maskPreBlend {
	if gamma.isLinear() {
		return maskPreBlend{}
	}
	tables := gamma.tables()
	return maskPreBlend{
		r: &tables[uint32(lumBits.R())>>maskGammaLumShift],
		g: &tables[uint32(lumBits.G())>>maskGammaLumShift],
		b: &tables[uint32(lumBits.B())>>maskGammaLumShift],
	}
}

// LUTData returns a copy of the correcting tables (see the file comment): 8 rows by 256 entries, row i built for
// luminance scale255Lum3(i). The distance-field adjust table (gpu/text) derives its per-luminance distance corrections
// from these rows.
//
// The block is returned by value because scaler contexts read the tables concurrently through the row pointers
// getMaskPreBlend hands out: a caller writing through a pointer would corrupt later glyphs and race with those reads.
func (g TextGamma) LUTData() [maskGammaNumTables][256]uint8 {
	return *g.tables()
}
