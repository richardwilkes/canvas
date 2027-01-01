// Copyright (c) 2026-2027 by Richard A. Wilkes. All rights reserved.
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, version 2.0. If a copy of the MPL was not distributed with
// this file, You can obtain one at http://mozilla.org/MPL/2.0/.
//
// This Source Code Form is "Incompatible With Secondary Licenses", as
// defined by the Mozilla Public License, version 2.0.

// LCD unit tests: the LCD16 rec gates, the mask-gamma LUT construction, the pack4xHToMask FIR filter pinned on
// synthetic coverage patterns, and the LCD16 glyph-image lane.

package font

import (
	"fmt"
	"math"
	"os"
	"slices"
	"testing"

	"github.com/richardwilkes/canvas/colorcore"
	"github.com/richardwilkes/canvas/geom"
	"github.com/richardwilkes/canvas/maskfilter"
	"github.com/richardwilkes/canvas/raster"
	"github.com/richardwilkes/canvas/stroke"
)

func lcdTestFont(t *testing.T, size float32) *Font {
	t.Helper()
	data, err := os.ReadFile("testdata/Roboto-Regular.ttf")
	if err != nil {
		t.Fatal(err)
	}
	tf, err := NewTypefaceFromData(data, 0)
	if err != nil {
		t.Fatal(err)
	}
	f := NewFont(tf, size, 1, 0)
	f.SetEdging(EdgingSubpixelAntiAlias)
	return f
}

// TestMakeRecAndEffectsLCDGates pins the mask-format selection and the MakeRecAndEffects LCD16 gates: pixel geometry,
// the device-independent-fonts flag, and the maximum size for LCD text.
func TestMakeRecAndEffectsLCDGates(t *testing.T) {
	f := lcdTestFont(t, 24)
	identity := geom.IdentityMatrix()
	rec := func(props *DeviceProps, deviceMatrix *geom.Matrix) ScalerRec {
		r, _ := MakeRecAndEffects(f, &ScalerPaint{LumColor: colorcore.RGB(10, 20, 30)}, deviceMatrix, props)
		return r
	}

	cases := []struct {
		props     *DeviceProps
		name      string
		lcdFlags  uint16
		format    MaskFormat
		a8FromLCD bool
	}{
		{name: "nil props", props: nil, format: MaskA8, lcdFlags: 0, a8FromLCD: true},
		{name: "unknown", props: &DeviceProps{}, format: MaskA8, lcdFlags: 0, a8FromLCD: true},
		{name: "RGB_H", props: &DeviceProps{PixelGeometry: PixelGeometryRGBH}, format: MaskLCD16, lcdFlags: 0, a8FromLCD: false},
		{name: "BGR_H", props: &DeviceProps{PixelGeometry: PixelGeometryBGRH}, format: MaskLCD16, lcdFlags: recFlagLCDBGROrder, a8FromLCD: false},
		{name: "RGB_V", props: &DeviceProps{PixelGeometry: PixelGeometryRGBV}, format: MaskLCD16, lcdFlags: recFlagLCDVertical, a8FromLCD: false},
		{
			name: "BGR_V", props: &DeviceProps{PixelGeometry: PixelGeometryBGRV}, format: MaskLCD16,
			lcdFlags: recFlagLCDVertical | recFlagLCDBGROrder, a8FromLCD: false,
		},
		{
			name: "DIF", props: &DeviceProps{PixelGeometry: PixelGeometryRGBH, UseDeviceIndependentFonts: true},
			format: MaskA8, lcdFlags: 0, a8FromLCD: true,
		},
	}
	for _, c := range cases {
		r := rec(c.props, &identity)
		if r.Format != c.format {
			t.Errorf("%s: format = %d, want %d", c.name, r.Format, c.format)
		}
		if got := r.Flags & (recFlagLCDVertical | recFlagLCDBGROrder); got != c.lcdFlags {
			t.Errorf("%s: lcd flags = %#x, want %#x", c.name, got, c.lcdFlags)
		}
		if got := r.Flags&recFlagGenA8FromLCD != 0; got != c.a8FromLCD {
			t.Errorf("%s: GenA8FromLCD = %v, want %v", c.name, got, c.a8FromLCD)
		}
		// LumBits only enters LCD16 recs, canonicalized to 3 bits per channel.
		if c.format == MaskLCD16 {
			want := MaskGammaCanonicalColor(colorcore.RGB(10, 20, 30))
			if r.LumBits != want {
				t.Errorf("%s: LumBits = %#x, want %#x", c.name, r.LumBits, want)
			}
		} else if r.LumBits != 0 {
			t.Errorf("%s: LumBits = %#x, want 0", c.name, r.LumBits)
		}
	}

	// tooBigForLCD: maxSizeForLCDText is 48. Text size 49 disables LCD; a device scale that pushes the area over the
	// cap does too (checkPost2x2).
	rgbh := &DeviceProps{PixelGeometry: PixelGeometryRGBH}
	big := lcdTestFont(t, 49)
	r, _ := MakeRecAndEffects(big, nil, &identity, rgbh)
	if r.Format != MaskA8 || r.Flags&recFlagGenA8FromLCD == 0 {
		t.Errorf("size 49: format = %d flags = %#x, want A8 + GenA8FromLCD", r.Format, r.Flags)
	}
	var scaled geom.Matrix
	scaled.SetScale(3, 3) // 24 * 3 = 72 > 48
	r = rec(rgbh, &scaled)
	if r.Format != MaskA8 || r.Flags&recFlagGenA8FromLCD == 0 {
		t.Errorf("scaled past cap: format = %d flags = %#x, want A8 + GenA8FromLCD", r.Format, r.Flags)
	}

	// EdgingAntiAlias is A8 with no LCD flags regardless of geometry.
	aa := lcdTestFont(t, 24)
	aa.SetEdging(EdgingAntiAlias)
	r, _ = MakeRecAndEffects(aa, nil, &identity, rgbh)
	if r.Format != MaskA8 || r.Flags&(recFlagGenA8FromLCD|recFlagLCDVertical|recFlagLCDBGROrder) != 0 {
		t.Errorf("kAntiAlias: format = %d flags = %#x, want plain A8", r.Format, r.Flags)
	}
	if r.LumBits != 0 {
		t.Errorf("kAntiAlias: LumBits = %#x, want 0", r.LumBits)
	}
}

// TestMaskGammaCanonicalColor pins MaskGammaCanonicalColor's 3-bit-per-channel quantization.
func TestMaskGammaCanonicalColor(t *testing.T) {
	// scale255Lum3(i) for i in 0..7: i<<5 | i<<2 | i>>1.
	scale := func(i uint32) uint8 { return uint8(i<<5 | i<<2 | i>>1) }
	wantTable := [8]uint8{0x00, 0x24, 0x49, 0x6D, 0x92, 0xB6, 0xDB, 0xFF}
	for i := uint32(0); i < 8; i++ {
		if scale(i) != wantTable[i] {
			t.Fatalf("scale255<3>(%d) = %#x, want %#x", i, scale(i), wantTable[i])
		}
		if got := scale255Lum3(i); got != uint32(wantTable[i]) {
			t.Errorf("scale255Lum3(%d) = %#x, want %#x", i, got, wantTable[i])
		}
	}
	// Channels quantize independently through the top 3 bits.
	if got := MaskGammaCanonicalColor(colorcore.RGB(0x10, 0x20, 0x30)); got != colorcore.RGB(0, 0x24, 0x24) {
		t.Errorf("CanonicalColor(10,20,30) = %#x", got)
	}
	if got := MaskGammaCanonicalColor(colorcore.RGB(0xFF, 0x80, 0x00)); got != colorcore.RGB(0xFF, 0x92, 0) {
		t.Errorf("CanonicalColor(FF,80,00) = %#x", got)
	}
}

// referenceLUT is an independent transcription of the correcting-LUT formula (float32, sRGB curve on both sides), used
// to pin buildCorrectingLUT's output. Like the code it mirrors, it carries no "src is close to dst" stability branch —
// see TestMaskGammaStabilityBranchUnneeded for why that case cannot arise at this table geometry.
func referenceLUT(srcI uint32, contrast float32) [256]uint8 {
	toLuma := func(l float64) float64 {
		if l <= 0.04045 {
			return l / 12.92
		}
		return math.Pow((l+0.055)/1.055, 2.4)
	}
	fromLuma := func(l float64) float64 {
		if l <= 0.0031308 {
			return l * 12.92
		}
		return 1.055*math.Pow(l, 1/2.4) - 0.055
	}
	var table [256]uint8
	src := float32(srcI) / 255
	linSrc := float32(toLuma(float64(src)))
	dst := 1 - src
	linDst := float32(toLuma(float64(dst)))
	adjusted := contrast * linDst
	for i := range 256 {
		raw := float32(i) / 255
		srca := raw + (1-raw)*adjusted*raw
		linOut := linSrc*srca + (1-srca)*linDst
		out := float32(fromLuma(float64(linOut)))
		result := (out - dst) / (src - dst)
		table[i] = uint8(math.Floor(float64(255*result) + 0.5))
	}
	return table
}

// TestMaskGammaLUT pins the default LUT construction against the reference transcription and the structural
// properties the blitters rely on.
func TestMaskGammaLUT(t *testing.T) {
	tables := TextGamma{}.tables()
	for i := uint32(0); i < maskGammaNumTables; i++ {
		want := referenceLUT(scale255Lum3(i), TextGamma{}.Contrast())
		for v := range 256 {
			if tables[i][v] != want[v] {
				t.Fatalf("table %d entry %d = %d, want %d", i, v, tables[i][v], want[v])
			}
		}
		// Endpoints: zero coverage stays zero, full coverage stays full.
		if tables[i][0] != 0 || tables[i][255] != 255 {
			t.Errorf("table %d endpoints = %d, %d", i, tables[i][0], tables[i][255])
		}
	}
	// Each table is monotone non-decreasing (a coverage remapping), and the black-src table (black text on the white
	// dst guess) lightens midtones: blending in the sRGB-encoded domain over-darkens black text, so the correcting LUT
	// reduces mid coverage even after the contrast boost.
	for i := range tables {
		for v := 1; v < 256; v++ {
			if tables[i][v] < tables[i][v-1] {
				t.Fatalf("table %d not monotone at %d", i, v)
			}
		}
	}
	black := &tables[0]
	if black[128] >= 128 {
		t.Errorf("black-src LUT at 128 = %d, want < 128", black[128])
	}
	// preBlend keys on the top 3 bits of each channel.
	pb := getMaskPreBlend(TextGamma{}, colorcore.RGB(0xFF, 0x00, 0x91))
	if pb.r != &tables[7] || pb.g != &tables[0] || pb.b != &tables[4] {
		t.Error("preblend selected wrong tables")
	}
}

// TestScalerContextPreBlendGate pins NewScalerContext's gate on building a pre-blend: an LCD16 rec with no mask filter
// and a correction that is not linear. getMaskPreBlend itself returns table rows for any color, so its result is
// applicable for every other correction and asserting that proves nothing. A context that wrongly skipped the
// pre-blend would blend LCD text in the sRGB-encoded domain; one that built it where the lane cannot use it (filtered
// text, or a non-LCD glyph plane) would apply the correction twice or to the wrong plane.
func TestScalerContextPreBlendGate(t *testing.T) {
	tf := lcdTestFont(t, 24).Typeface()
	blur := maskfilter.NewBlur(maskfilter.BlurNormal, 2, true)
	gamma := NewTextGamma(1.8, 0.25, 1)
	lcd := ScalerRec{Format: MaskLCD16, LumBits: colorcore.RGB(0xFF, 0x00, 0x91), TextGamma: gamma}
	for _, c := range []struct {
		effects ScalerEffects
		name    string
		rec     ScalerRec
		want    bool
	}{
		{name: "LCD16, no filter", rec: lcd, want: true},
		// A linear correction's tables would be the identity (TestTextGammaLinearTablesAreIdentity).
		{name: "LCD16, linear correction", rec: ScalerRec{
			Format: MaskLCD16, LumBits: lcd.LumBits, TextGamma: NewTextGamma(1, 0, 1),
		}},
		// The pre-blend is not applied to filtered text, so the context must not carry one even though the rec is still
		// LCD16.
		{name: "LCD16, mask filter", rec: lcd, effects: ScalerEffects{MaskFilter: blur}},
		// A non-LCD rec: LumBits is only meaningful for LCD16, and every other format's plane is linear coverage.
		{name: "A8", rec: ScalerRec{Format: MaskA8, LumBits: lcd.LumBits}},
		{name: "SDF", rec: ScalerRec{Format: MaskSDF, LumBits: lcd.LumBits}},
		{name: "ARGB32", rec: ScalerRec{Format: MaskARGB32, LumBits: lcd.LumBits}},
		{
			name: "A8 with a mask filter", rec: ScalerRec{Format: MaskA8, LumBits: lcd.LumBits},
			effects: ScalerEffects{MaskFilter: blur},
		},
	} {
		t.Run(c.name, func(t *testing.T) {
			if got := NewScalerContext(tf, c.rec, c.effects).preBlend.isApplicable(); got != c.want {
				t.Errorf("pre-blend applicable = %v, want %v", got, c.want)
			}
		})
	}
	// The applicable pre-blend is the rows of the rec's correction that its luminance color selects, not a stand-in
	// that merely answers true.
	pb := NewScalerContext(tf, lcd, ScalerEffects{}).preBlend
	if want := getMaskPreBlend(gamma, lcd.LumBits); pb != want {
		t.Errorf("pre-blend = %+v, want the rows getMaskPreBlend picks for the rec's correction and luminance color "+
			"(%+v)", pb, want)
	}
	if pb == getMaskPreBlend(TextGamma{}, lcd.LumBits) {
		t.Error("pre-blend came from the default tables rather than the rec's correction")
	}
}

// TestMaskGammaStabilityBranchUnneeded pins the margin that lets buildCorrectingLUT omit upstream's "src is close to
// dst" stability branch: over the eight luminance values this table geometry builds for, |src - dst| stays far above
// the 1/256 threshold, so the final divide by (src - dst) is always well conditioned. Widening maskGammaLumBits packs
// the luminance values closer together and eventually lands one inside the unstable window — this test is the tripwire
// for that, and the guard would have to come back.
func TestMaskGammaStabilityBranchUnneeded(t *testing.T) {
	const threshold = 1.0 / 256.0
	smallest := float32(math.Inf(1))
	for i := uint32(0); i < maskGammaNumTables; i++ {
		src := float32(scale255Lum3(i)) / 255
		// dst is the perceptual inverse buildCorrectingLUT guesses, so |src - dst| is |2*src - 1|.
		diff := float32(math.Abs(float64(src - (1 - src))))
		if diff < threshold {
			t.Errorf("luminance %d (src %v): |src-dst| = %v, inside the %v window the code no longer guards",
				scale255Lum3(i), src, diff, threshold)
		}
		smallest = min(smallest, diff)
	}
	// The 3-bit geometry's worst case is |2*(109/255) - 1| = 37/255.
	if want := float32(37) / 255; math.Abs(float64(smallest-want)) > 1e-6 {
		t.Errorf("smallest |src-dst| = %v, want %v", smallest, want)
	}
}

// TestLUTDataIsCopy pins that the exported accessor cannot be used to corrupt the shared tables that every live LCD
// strike's pre-blend reads from.
func TestLUTDataIsCopy(t *testing.T) {
	var gamma TextGamma
	tables := gamma.tables()
	data := gamma.LUTData()
	if data != *tables {
		t.Fatal("LUTData did not return the built tables")
	}
	const (
		row = 3
		col = 17
	)
	before := tables[row][col]
	data[row][col] ^= 0xFF
	if tables[row][col] != before {
		t.Fatalf("writing to the returned block changed the shared table: %d, want %d", tables[row][col], before)
	}
	// The pre-blend rows the scaler holds see the unmodified table, and a later call still reports it.
	pb := getMaskPreBlend(gamma, colorcore.RGB(scale8(row), scale8(row), scale8(row)))
	if pb.g[col] != before {
		t.Errorf("pre-blend row entry = %d, want %d", pb.g[col], before)
	}
	if again := gamma.LUTData(); again[row][col] != before {
		t.Errorf("second LUTData entry = %d, want %d", again[row][col], before)
	}
}

// scale8 expands a table index back to the 8-bit luminance channel that selects it.
func scale8(i int) uint8 { return uint8(scale255Lum3(uint32(i))) }

// TestA8LaneNeverPreBlends pins the reachability trim pack4xHToMask depends on: across the whole reachable rec space,
// an applicable pre-blend never accompanies an A8 glyph, so the A8 downsample lane is right to stay linear coverage.
func TestA8LaneNeverPreBlends(t *testing.T) {
	identity := geom.IdentityMatrix()
	propsCases := []*DeviceProps{
		nil,
		{},
		{PixelGeometry: PixelGeometryRGBH},
		{PixelGeometry: PixelGeometryBGRH},
		{PixelGeometry: PixelGeometryRGBV},
		{PixelGeometry: PixelGeometryBGRV},
		{PixelGeometry: PixelGeometryRGBH, UseDeviceIndependentFonts: true},
	}
	edgings := []Edging{EdgingAlias, EdgingAntiAlias, EdgingSubpixelAntiAlias}
	filters := []maskfilter.MaskFilter{nil, maskfilter.NewBlur(maskfilter.BlurNormal, 2, true)}
	sizes := []float32{24, 49} // 49 is past maxSizeForLCDText, forcing the A8-from-LCD lane

	preBlends := 0
	for _, edging := range edgings {
		for _, props := range propsCases {
			for _, filter := range filters {
				for _, size := range sizes {
					f := lcdTestFont(t, size)
					f.SetEdging(edging)
					gid := f.Typeface().UnicharToGlyph('H')
					paint := &ScalerPaint{LumColor: colorcore.RGB(0, 0, 0), MaskFilter: filter}
					rec, effects := MakeRecAndEffects(f, paint, &identity, props)
					c := NewScalerContext(f.Typeface(), rec, effects)
					if !c.preBlend.isApplicable() {
						continue
					}
					preBlends++
					desc := fmt.Sprintf("edging %d props %+v filter %v size %v", edging, props, filter != nil, size)
					if rec.Format != MaskLCD16 {
						t.Errorf("%s: pre-blend on a format-%d rec, want LCD16 only", desc, rec.Format)
					}
					if rec.Flags&recFlagGenA8FromLCD != 0 {
						t.Errorf("%s: pre-blend on a GenA8FromLCD rec", desc)
					}
					if g := c.makeGlyph(PackGlyphID(gid)); g.Format == MaskA8 {
						t.Errorf("%s: pre-blend context produced an A8 glyph", desc)
					}
				}
			}
		}
	}
	if preBlends == 0 {
		t.Fatal("no case built an applicable pre-blend; the assertions above never ran")
	}
}

// TestPack4xHToMaskImpulse pins the FIR filter on impulse and step patterns, hand-computed from pack4xHToMask's
// coefficient table.
func TestPack4xHToMaskImpulse(t *testing.T) {
	// One mask row of width 4 needs (4-2)*4 = 8 samples. Impulse at sample 0 with value 255.
	g := &Glyph{Width: 4, Height: 1, Format: MaskLCD16}
	g.Image16 = make([]uint16, 4)
	src := make([]uint8, 8)
	src[0] = 255
	var noBlend maskPreBlend
	pack4xHToMask(src, 8, 1, g, &lcdBoxCoefficients, &noBlend, false, false)

	// Output pixel p has sampleX = 4p-4 and covers samples [4p-8, 4p+4), with coefficient index sample - (sampleX - 4).
	// For sample 0 (value 255):
	//   p=0: sampleX=-4, coeffIndex = 0 - (-8) = 8 → coeffs {r,g,b} = {0x00, 0x00, 0x40}
	//   p=1: sampleX= 0, coeffIndex = 4            → {0x40, 0x40, 0x00}
	//   p=2: sampleX= 4, coeffIndex = 0            → {0x00, 0x00, 0x00}
	//   p=3: sampleX= 8, out of reach              → 0
	expect := func(rc, gc, bc uint32) uint16 {
		r := min(rc*255/0x100, 255)
		gg := min(gc*255/0x100, 255)
		b := min(bc*255/0x100, 255)
		return pack888ToRGB16(r, gg, b)
	}
	want := []uint16{expect(0x00, 0x00, 0x40), expect(0x40, 0x40, 0x00), 0, 0}
	for i, w := range want {
		if g.Image16[i] != w {
			t.Errorf("impulse pixel %d = %#04x, want %#04x", i, g.Image16[i], w)
		}
	}

	// The Gaussian, at the same coefficient indices, reaches one pixel further.
	gauss := &Glyph{Width: 4, Height: 1, Format: MaskLCD16}
	gauss.Image16 = make([]uint16, 4)
	pack4xHToMask(src, 8, 1, gauss, &lcdGaussianCoefficients, &noBlend, false, false)
	wantGauss := []uint16{expect(0x05, 0x16, 0x33), expect(0x40, 0x2b, 0x10), expect(0x03, 0x00, 0x00), 0}
	for i, w := range wantGauss {
		if gauss.Image16[i] != w {
			t.Errorf("Gaussian impulse pixel %d = %#04x, want %#04x", i, gauss.Image16[i], w)
		}
	}

	// Step response: all samples 255 → each 12-tap kernel sums to 0x100, so pixels whose kernels are fully inside the
	// samples come out at exactly 0xFFFF; the outset edge pixels see only part of each kernel. For width 7 the samples
	// span (7-2)*4 = 20 and the fully-covered pixels are 2..4.
	g2 := &Glyph{Width: 7, Height: 1, Format: MaskLCD16}
	g2.Image16 = make([]uint16, 7)
	full := make([]uint8, 20)
	for i := range full {
		full[i] = 255
	}
	pack4xHToMask(full, 20, 1, g2, &lcdBoxCoefficients, &noBlend, false, false)
	for i := 2; i <= 4; i++ {
		if g2.Image16[i] != 0xFFFF {
			t.Errorf("step interior pixel %d = %#04x, want 0xFFFF", i, g2.Image16[i])
		}
	}
	if g2.Image16[0] == 0 || g2.Image16[0] == 0xFFFF {
		t.Errorf("step edge pixel = %#04x, want partial coverage", g2.Image16[0])
	}

	// doBGR swaps red and blue.
	g3 := &Glyph{Width: 4, Height: 1, Format: MaskLCD16}
	g3.Image16 = make([]uint16, 4)
	pack4xHToMask(src, 8, 1, g3, &lcdBoxCoefficients, &noBlend, true, false)
	for i := range g.Image16 {
		r0 := g.Image16[i] >> 11 & 0x1F
		b0 := g.Image16[i] & 0x1F
		r1 := g3.Image16[i] >> 11 & 0x1F
		b1 := g3.Image16[i] & 0x1F
		if r0 != b1 || b0 != r1 || g.Image16[i]>>5&0x3F != g3.Image16[i]>>5&0x3F {
			t.Errorf("BGR pixel %d: rgb=%#04x bgr=%#04x not channel-swapped", i, g.Image16[i], g3.Image16[i])
		}
	}

	// toA8: the same filter averaged across channels.
	g4 := &Glyph{Width: 4, Height: 1, Format: MaskA8}
	g4.Image = make([]uint8, 4)
	pack4xHToMask(src, 8, 1, g4, &lcdBoxCoefficients, &noBlend, false, false)
	wantA8 := []uint8{
		(0 + 0 + min(0x40*255/0x100, 255)) / 3,
		(min(0x40*255/0x100, 255) + min(0x40*255/0x100, 255) + 0) / 3,
		0,
		0,
	}
	for i, w := range wantA8 {
		if g4.Image[i] != w {
			t.Errorf("toA8 pixel %d = %d, want %d", i, g4.Image[i], w)
		}
	}

	// The A8 lane is linear coverage: it ignores a pre-blend even when handed one (TestA8LaneNeverPreBlends pins that
	// no reachable rec can hand it one), while the LCD16 lane remaps every channel through the matching table.
	blend := getMaskPreBlend(TextGamma{}, colorcore.RGB(0, 0, 0))
	g6 := &Glyph{Width: 4, Height: 1, Format: MaskA8}
	g6.Image = make([]uint8, 4)
	pack4xHToMask(src, 8, 1, g6, &lcdBoxCoefficients, &blend, false, false)
	for i, w := range wantA8 {
		if g6.Image[i] != w {
			t.Errorf("toA8 with pre-blend pixel %d = %d, want the unblended %d", i, g6.Image[i], w)
		}
	}
	g7 := &Glyph{Width: 4, Height: 1, Format: MaskLCD16}
	g7.Image16 = make([]uint16, 4)
	pack4xHToMask(src, 8, 1, g7, &lcdBoxCoefficients, &blend, false, false)
	expectBlended := func(rc, gc, bc uint32) uint16 {
		return pack888ToRGB16(uint32(blend.r[min(rc*255/0x100, 255)]),
			uint32(blend.g[min(gc*255/0x100, 255)]), uint32(blend.b[min(bc*255/0x100, 255)]))
	}
	wantBlended := []uint16{
		expectBlended(0x00, 0x00, 0x40),
		expectBlended(0x40, 0x40, 0x00),
		expectBlended(0x00, 0x00, 0x00),
		expectBlended(0x00, 0x00, 0x00),
	}
	for i, w := range wantBlended {
		if g7.Image16[i] != w {
			t.Errorf("LCD16 with pre-blend pixel %d = %#04x, want %#04x", i, g7.Image16[i], w)
		}
	}

	// doVert transposes: a 1-column mask (height 4) fed the same samples lands down the column.
	g5 := &Glyph{Width: 1, Height: 4, Format: MaskLCD16}
	g5.Image16 = make([]uint16, 4)
	pack4xHToMask(src, 8, 1, g5, &lcdBoxCoefficients, &noBlend, false, true)
	for i := range want {
		if g5.Image16[i] != want[i] {
			t.Errorf("vertical pixel %d = %#04x, want %#04x", i, g5.Image16[i], want[i])
		}
	}
}

// TestLCDFilterFollowsTheLane draws an 'l' filled and as a zero-width stroke-and-fill, which is the same shape on the
// styled lane: the fill must get the box, reaching full coverage, and the styled one the wider, fainter Gaussian.
func TestLCDFilterFollowsTheLane(t *testing.T) {
	f := lcdTestFont(t, 13)
	identity := geom.IdentityMatrix()
	props := &DeviceProps{PixelGeometry: PixelGeometryRGBH}
	gid := PackGlyphID(f.Typeface().UnicharToGlyph('l'))
	stats := func(paint *ScalerPaint) (peak, lit int) {
		spec := MakeMaskSpec(f, paint, &identity, props)
		g, action := spec.FindOrCreateStrike().DigestFor(ActionDirectMaskCPU, gid)
		if action != GlyphActionAccept || g.Format != MaskLCD16 {
			t.Fatalf("no LCD mask: action %d", action)
		}
		row := g.Image16[int(g.Height/2)*int(g.Width):][:g.Width]
		for _, px := range row {
			peak = max(peak, int(px>>5&0x3F))
			for _, channel := range []uint16{px >> 11, px >> 5 & 0x3F, px & 0x1F} {
				if channel != 0 {
					lit++
				}
			}
		}
		return peak, lit
	}
	fillPeak, fillLit := stats(&ScalerPaint{})
	styledPeak, styledLit := stats(&ScalerPaint{Style: stroke.PaintStyleStrokeAndFill})
	if fillPeak != 0x3F {
		t.Errorf("filled stem peaks at %d of 63, want full coverage from the box", fillPeak)
	}
	if styledPeak >= fillPeak {
		t.Errorf("styled stem peaks at %d, filled at %d; want the Gaussian's lower peak", styledPeak, fillPeak)
	}
	if styledLit <= fillLit {
		t.Errorf("styled stem covers %d subpixels, filled %d; want the Gaussian's wider spread", styledLit, fillLit)
	}
}

// TestLCDGlyphImageLane exercises the full scaler LCD lane on a real glyph: format, the ±1 horizontal bounds outset,
// real subpixel fringes, and the pre-blend keying on the luminance color.
func TestLCDGlyphImageLane(t *testing.T) {
	f := lcdTestFont(t, 24)
	identity := geom.IdentityMatrix()
	rgbh := &DeviceProps{PixelGeometry: PixelGeometryRGBH}

	lcdSpec := MakeMaskSpec(f, &ScalerPaint{LumColor: colorcore.RGB(0, 0, 0)}, &identity, rgbh)
	lcdStrike := lcdSpec.FindOrCreateStrike()
	gid := f.Typeface().UnicharToGlyph('H')
	lcdGlyph, action := lcdStrike.DigestFor(ActionDirectMaskCPU, PackGlyphID(gid))
	if action != GlyphActionAccept {
		t.Fatalf("LCD glyph action = %d, want accept", action)
	}
	if lcdGlyph.Format != MaskLCD16 || lcdGlyph.Image16 == nil {
		t.Fatalf("LCD glyph format = %d image16 = %v", lcdGlyph.Format, lcdGlyph.Image16 != nil)
	}

	aaFont := lcdTestFont(t, 24)
	aaFont.SetEdging(EdgingAntiAlias)
	aaSpec := MakeMaskSpec(aaFont, nil, &identity, rgbh)
	aaStrike := aaSpec.FindOrCreateStrike()
	aaGlyph, _ := aaStrike.DigestFor(ActionDirectMaskCPU, PackGlyphID(gid))
	if aaGlyph.Format != MaskA8 {
		t.Fatalf("A8 glyph format = %d", aaGlyph.Format)
	}

	// updateGlyphBoundsIfLCD: one extra pixel on each side horizontally.
	if lcdGlyph.Left != aaGlyph.Left-1 || lcdGlyph.Width != aaGlyph.Width+2 {
		t.Errorf("LCD bounds left/width = %d/%d, A8 = %d/%d (want ±1 outset)",
			lcdGlyph.Left, lcdGlyph.Width, aaGlyph.Left, aaGlyph.Width)
	}
	if lcdGlyph.Top != aaGlyph.Top || lcdGlyph.Height != aaGlyph.Height {
		t.Errorf("LCD vertical bounds differ from A8")
	}

	// The mask must carry actual subpixel fringes (channel inequality at glyph edges).
	fringe := 0
	for _, w := range lcdGlyph.Image16 {
		r := w >> 11 & 0x1F
		g := w >> 6 & 0x1F // compare at 5 bits
		b := w & 0x1F
		if r != g || g != b {
			fringe++
		}
	}
	if fringe == 0 {
		t.Error("LCD16 mask has no channel fringing")
	}

	// The pre-blend keys the strike on the canonical luminance color: white text gets a different strike and different
	// mask bytes than black text.
	whiteSpec := MakeMaskSpec(f, &ScalerPaint{LumColor: colorcore.RGB(255, 255, 255)}, &identity, rgbh)
	whiteStrike := whiteSpec.FindOrCreateStrike()
	if whiteStrike == lcdStrike {
		t.Fatal("white and black LCD strikes should differ (LumBits in the key)")
	}
	whiteGlyph, whiteAction := whiteStrike.DigestFor(ActionDirectMaskCPU, PackGlyphID(gid))
	if whiteAction != GlyphActionAccept {
		t.Fatalf("white LCD glyph action = %d, want accept", whiteAction)
	}
	// The two strikes differ only in the luminance color the pre-blend keys on, so their masks must have identical
	// geometry. Check that first: a geometry difference would otherwise satisfy the inequality test below.
	if whiteGlyph.IRect() != lcdGlyph.IRect() || len(whiteGlyph.Image16) != len(lcdGlyph.Image16) {
		t.Fatalf("white mask %v (%d words) and black mask %v (%d words) differ in geometry; only the pre-blend "+
			"separates the two strikes", whiteGlyph.IRect(), len(whiteGlyph.Image16), lcdGlyph.IRect(),
			len(lcdGlyph.Image16))
	}
	if slices.Equal(whiteGlyph.Image16, lcdGlyph.Image16) {
		t.Error("white and black pre-blends produced identical LCD masks")
	}

	// A8 strikes stay color-independent (LumBits zero for non-LCD recs).
	aaSpec2 := MakeMaskSpec(aaFont, &ScalerPaint{LumColor: colorcore.RGB(255, 255, 255)}, &identity, rgbh)
	if aaSpec2.Rec != aaSpec.Rec {
		t.Error("A8 recs fragment on luminance color")
	}
}

// TestLCDVerticalGlyph checks the vertical-geometry transpose: the outset moves to the vertical axis.
func TestLCDVerticalGlyph(t *testing.T) {
	f := lcdTestFont(t, 24)
	identity := geom.IdentityMatrix()
	gid := f.Typeface().UnicharToGlyph('H')

	vSpec := MakeMaskSpec(f, nil, &identity, &DeviceProps{PixelGeometry: PixelGeometryRGBV})
	vStrike := vSpec.FindOrCreateStrike()
	vGlyph, action := vStrike.DigestFor(ActionDirectMaskCPU, PackGlyphID(gid))
	if action != GlyphActionAccept || vGlyph.Format != MaskLCD16 {
		t.Fatalf("vertical LCD glyph: action %d format %d", action, vGlyph.Format)
	}

	aaFont := lcdTestFont(t, 24)
	aaFont.SetEdging(EdgingAntiAlias)
	aaSpec := MakeMaskSpec(aaFont, nil, &identity, nil)
	aaGlyph, _ := aaSpec.FindOrCreateStrike().DigestFor(ActionDirectMaskCPU, PackGlyphID(gid))

	if vGlyph.Top != aaGlyph.Top-1 || vGlyph.Height != aaGlyph.Height+2 {
		t.Errorf("vertical LCD bounds top/height = %d/%d, A8 = %d/%d (want ±1 outset)",
			vGlyph.Top, vGlyph.Height, aaGlyph.Top, aaGlyph.Height)
	}
	if vGlyph.Left != aaGlyph.Left || vGlyph.Width != aaGlyph.Width {
		t.Errorf("vertical LCD horizontal bounds differ from A8")
	}
	fringe := 0
	for _, w := range vGlyph.Image16 {
		if w>>11&0x1F != w&0x1F {
			fringe++
		}
	}
	if fringe == 0 {
		t.Error("vertical LCD16 mask has no fringing")
	}
}

// probeDecliningMaskFilter models an out-of-tree mask filter (the interface is exported) that declines makeGlyph's
// bounds-only probe (a src with a nil Image), so the glyph keeps its unfiltered format and bounds, then succeeds on the
// real mask. Nothing in the contract forbids that, so getImage must not assume the two passes agree. With declineAll
// set it declines both passes, as a blur under its no-blur cutoff does; that is the baseline the divergent case must
// match.
type probeDecliningMaskFilter struct{ declineAll bool }

func (f probeDecliningMaskFilter) FilterMask(src *raster.Mask, _ *geom.Matrix) (*raster.Mask, geom.IPoint, bool) {
	if f.declineAll || src.Image == nil {
		return nil, geom.IPoint{}, false
	}
	dst := &raster.Mask{
		Bounds:   src.Bounds,
		RowBytes: src.Bounds.Width(),
		Image:    make([]uint8, int(src.Bounds.Width())*int(src.Bounds.Height())),
	}
	for i := range dst.Image {
		dst.Image[i] = 0x7F
	}
	return dst, geom.IPoint{}, true
}

func (probeDecliningMaskFilter) ComputeFastBounds(src geom.Rect) geom.Rect { return src }

// TestLCD16MaskFilterDecliningTheBoundsProbe pins the LCD16 lane of getImage against a mask filter whose bounds-only
// probe fails while the real mask succeeds. The filtered dst is A8, but the glyph is still LCD16 — the bounds pass
// never demoted it — so it has no Image plane to receive the filtered bytes, and copying into one panicked with a
// slice-bounds-out-of-range inside Strike.PrepareImage. The glyph must come out as the unfiltered LCD16 mask instead,
// which is what the filter-did-nothing path already produces.
func TestLCD16MaskFilterDecliningTheBoundsProbe(t *testing.T) {
	f := lcdTestFont(t, 20)
	identity := geom.IdentityMatrix()
	rgbh := &DeviceProps{PixelGeometry: PixelGeometryRGBH}
	gid := f.Typeface().UnicharToGlyph('A')
	if gid == 0 {
		t.Fatal("test font does not map 'A'")
	}
	lum := colorcore.RGB(0, 0, 0)

	filtered := MakeMaskSpec(f, &ScalerPaint{LumColor: lum, MaskFilter: probeDecliningMaskFilter{}}, &identity, rgbh)
	if filtered.Rec.Format != MaskLCD16 {
		t.Fatalf("rec format = %d, want MaskLCD16", filtered.Rec.Format)
	}
	cache := NewStrikeCache()
	g := cache.FindOrCreateStrike(&filtered).PrepareImage(PackGlyphID(gid))
	if g.Format != MaskLCD16 {
		t.Fatalf("glyph format = %d, want MaskLCD16: the declined probe left the glyph LCD16", g.Format)
	}
	if g.Image != nil {
		t.Error("an LCD16 glyph must have no A8 plane")
	}
	if g.Image16 == nil {
		t.Fatal("LCD16 glyph has no mask")
	}

	// The filter could not be applied, so the bytes must be exactly what a filter declining both passes produces: the
	// unfiltered LCD16 plane, at the unfiltered bounds. (A paint with no filter at all is not the baseline — a filtered
	// context applies no mask-gamma pre-blend, so its plane legitimately differs from that one.)
	declined := MakeMaskSpec(f, &ScalerPaint{LumColor: lum, MaskFilter: probeDecliningMaskFilter{declineAll: true}},
		&identity, rgbh)
	want := NewStrikeCache().FindOrCreateStrike(&declined).PrepareImage(PackGlyphID(gid))
	if g.IRect() != want.IRect() {
		t.Fatalf("filtered bounds %v, unfiltered %v", g.IRect(), want.IRect())
	}
	if !slices.Equal(g.Image16, want.Image16) {
		t.Error("the mask differs from the unfiltered one, which is the only mask this lane can produce")
	}
	if maskInk16(g) == 0 {
		t.Error("mask has no ink")
	}
}

// maskInk16 sums the green channels of an LCD16 mask.
func maskInk16(g *Glyph) int {
	ink := 0
	for _, w := range g.Image16 {
		ink += int(w >> 5 & 0x3F)
	}
	return ink
}

// TestCorrectingLUTParameters checks the table builder on the black-text table, where an entry is one minus the encoded
// light the coverage leaves: gamma 1 with no contrast is the identity, a power-law gamma follows the power law,
// contrast raises mid coverage only, weight 0 is the identity for any gamma, and gamma 0 is the default sRGB table.
func TestCorrectingLUTParameters(t *testing.T) {
	identity := func(table *[256]uint8) bool {
		for i, v := range table {
			if int(v) != i {
				return false
			}
		}
		return true
	}
	var table [256]uint8
	buildCorrectingLUT(&table, 0, 0, 1, 1)
	if !identity(&table) {
		t.Error("gamma 1, contrast 0 is not the identity")
	}
	buildCorrectingLUT(&table, 0, 0.5, 2.2, 0)
	if !identity(&table) {
		t.Error("weight 0 is not the identity")
	}

	for _, gamma := range []float32{1.4, 1.8, 2.2} {
		buildCorrectingLUT(&table, 0, 0, gamma, 1)
		for i, v := range table {
			want := 255 * (1 - math.Pow(1-float64(i)/255, 1/float64(gamma)))
			if math.Abs(float64(v)-want) > 0.51 {
				t.Fatalf("gamma %v: entry %d = %d, want %.2f", gamma, i, v, want)
			}
		}
	}

	var plain, boosted [256]uint8
	buildCorrectingLUT(&plain, 0, 0, 1.8, 1)
	buildCorrectingLUT(&boosted, 0, 0.5, 1.8, 1)
	if boosted[0] != 0 || boosted[255] != 255 {
		t.Errorf("contrast moved the ends: %d, %d", boosted[0], boosted[255])
	}
	for i := 16; i < 240; i++ {
		if boosted[i] <= plain[i] {
			t.Fatalf("contrast did not raise entry %d: %d against %d", i, boosted[i], plain[i])
		}
	}

	defaults := TextGamma{}.tables()
	for i := uint32(0); i < maskGammaNumTables; i++ {
		buildCorrectingLUT(&table, scale255Lum3(i), TextGamma{}.Contrast(), 0, 1)
		if table != defaults[i] {
			t.Fatalf("gamma 0 table %d is not the default sRGB table", i)
		}
	}
}

// TestNewTextGamma pins the steps NewTextGamma stores its parameters in, upstream's for the gamma and contrast, and
// the clamping: the zero value is the default, and a correction's tables are built from what it stores.
func TestNewTextGamma(t *testing.T) {
	var def TextGamma
	if def.Gamma() != 0 || def.Contrast() != float32(128)/255 || def.Weight() != 1 {
		t.Errorf("default = %v, %v, %v", def.Gamma(), def.Contrast(), def.Weight())
	}
	if NewTextGamma(0, 0.5, 1) != def {
		t.Error("the default's parameters did not give the zero value")
	}
	// The gamma is truncated to 1/64ths, as upstream's InternalGammaFromExternal does: 1.64 is 104.96 of them.
	if g := NewTextGamma(1.64, 0.4, 1); g.Gamma() != float32(104)/64 || g.Contrast() != float32(102)/255 {
		t.Errorf("1.64, 0.4 stored as %v, %v", g.Gamma(), g.Contrast())
	}
	a := NewTextGamma(1.8, 0.25, 0.5)
	var want [256]uint8
	buildCorrectingLUT(&want, scale255Lum3(2), a.Contrast(), a.Gamma(), a.Weight())
	if a.LUTData()[2] != want {
		t.Error("tables not built from the correction's own parameters")
	}

	nan := float32(math.NaN())
	for _, c := range []struct {
		name                    string
		gamma, contrast, weight float32
		wantG, wantC, wantW     float32
	}{
		{name: "below range", gamma: 0.1, contrast: -1, weight: -1, wantG: 0.25},
		{name: "above range", gamma: 9, contrast: 3, weight: 3, wantG: float32(255) / 64, wantC: 1, wantW: 1},
		{name: "NaN", gamma: nan, contrast: nan, weight: nan},
		{
			name: "negative gamma selects sRGB", gamma: -2, contrast: 0.5, weight: 1, wantC: float32(128) / 255,
			wantW: 1,
		},
	} {
		g := NewTextGamma(c.gamma, c.contrast, c.weight)
		if g.Gamma() != c.wantG || g.Contrast() != c.wantC || g.Weight() != c.wantW {
			t.Errorf("%s: parameters = %v, %v, %v, want %v, %v, %v", c.name, g.Gamma(), g.Contrast(), g.Weight(),
				c.wantG, c.wantC, c.wantW)
		}
	}
}

// TestTextGammaLinearTablesAreIdentity pins what lets a linear correction do without tables, as upstream's linear_gamma
// does: those it would have, for a gamma of 1 with no contrast or for no weight at all, are the identity. Its
// neighbors are not linear.
func TestTextGammaLinearTablesAreIdentity(t *testing.T) {
	var identity maskGammaTables
	for i := range identity {
		for v := range identity[i] {
			identity[i][v] = uint8(v)
		}
	}
	for _, g := range []TextGamma{
		NewTextGamma(1, 0, 1),
		NewTextGamma(2.2, 1, 0),
	} {
		if !g.isLinear() {
			t.Errorf("%+v is not linear", g)
		}
		var tables maskGammaTables
		tables.build(g)
		if tables != identity {
			t.Errorf("%+v: tables are not the identity", g)
		}
		if pb := getMaskPreBlend(g, colorcore.RGB(0x40, 0x80, 0xC0)); pb.isApplicable() {
			t.Errorf("%+v: got an applicable pre-blend", g)
		}
	}
	for _, g := range []TextGamma{
		{},
		NewTextGamma(1+1.0/64, 0, 1),
		NewTextGamma(1, 1.0/255, 1),
		NewTextGamma(1.8, 0, 1.0/255),
	} {
		if g.isLinear() {
			t.Errorf("%+v is linear", g)
		}
	}
}

// TestTextGammaTablesCache pins how the tables of corrections other than the default are kept: built once and handed
// out again, the cache emptied once it is full, and rows already handed out left intact by that.
func TestTextGammaTablesCache(t *testing.T) {
	if (TextGamma{}).tables() != &defaultMaskGammaTables {
		t.Error("the default's tables are not the ones built once")
	}
	first := NewTextGamma(1.7, 0.3, 1)
	tables := first.tables()
	if first.tables() != tables {
		t.Error("the tables for a correction were built again")
	}
	want := *tables
	pb := getMaskPreBlend(first, colorcore.RGB(0x40, 0x80, 0xC0))
	for i := range maxTextGammaTables {
		NewTextGamma(2+float32(i)/64, 0.3, 1).tables()
	}
	maskGammaTablesLock.Lock()
	size := len(maskGammaTablesCache)
	maskGammaTablesLock.Unlock()
	if size > maxTextGammaTables {
		t.Errorf("cache holds %d sets of tables, more than %d", size, maxTextGammaTables)
	}
	if *tables != want || *pb.g != want[4] {
		t.Error("emptying the cache changed tables already handed out")
	}
	if again := first.tables(); *again != want {
		t.Error("the tables built again differ")
	}
}

// TestTextGammaEntersLCDRecsOnly pins where a surface's correction reaches the strike key: every LCD16 rec carries the
// props', and no A8 rec does, so grayscale strikes are shared by surfaces that differ only in their correction.
func TestTextGammaEntersLCDRecsOnly(t *testing.T) {
	f := lcdTestFont(t, 24)
	identity := geom.IdentityMatrix()
	gamma := NewTextGamma(1.4, 0, 1)
	rec := func(props *DeviceProps) ScalerRec {
		r, _ := MakeRecAndEffects(f, nil, &identity, props)
		return r
	}
	if r := rec(&DeviceProps{PixelGeometry: PixelGeometryRGBH, TextGamma: gamma}); r.TextGamma != gamma {
		t.Errorf("LCD16 rec gamma = %+v, want the props' %+v", r.TextGamma, gamma)
	}
	if r := rec(&DeviceProps{TextGamma: gamma}); r.TextGamma != (TextGamma{}) {
		t.Error("an A8 rec carries the props' gamma")
	}
}
