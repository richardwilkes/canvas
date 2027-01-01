// Copyright (c) 2026-2027 by Richard A. Wilkes. All rights reserved.
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, version 2.0. If a copy of the MPL was not distributed with
// this file, You can obtain one at http://mozilla.org/MPL/2.0/.
//
// This Source Code Form is "Incompatible With Secondary Licenses", as
// defined by the Mozilla Public License, version 2.0.

package gl

import (
	"testing"

	"github.com/richardwilkes/canvas/imagecore"
)

// TestRasterImageIsConvertedOncePerContext pins that a raster image the upload has to convert to N32 premul is
// converted by the first draw only: a later draw finds the texture by the image's key, so it allocates no more than a
// later draw of an image that is uploaded as it is, which leaves it no buffer to convert into.
func TestRasterImageIsConvertedOncePerContext(t *testing.T) {
	if raceEnabled {
		t.Skip("the race detector instruments allocations, so AllocsPerRun over-reports")
	}
	laterDrawAllocs := func(t *testing.T, colorType imagecore.ColorType, alphaType imagecore.AlphaType) float64 {
		t.Helper()
		dc := newFakeDirectContext(t)
		info, ok := imagecore.MakeInfo(16, 16, colorType, alphaType)
		if !ok {
			t.Fatal("MakeInfo failed")
		}
		img := imagecore.FromPixels(imagecore.NewPixels(info))
		first, _ := drawableAsView(dc, img)
		if !first.IsValid() {
			t.Fatal("the first draw did not upload the image")
		}
		return testing.AllocsPerRun(20, func() {
			if view, _ := drawableAsView(dc, img); view.Proxy() != first.Proxy() {
				t.Fatal("a later draw did not reuse the first draw's texture")
			}
		})
	}
	want := laterDrawAllocs(t, imagecore.ColorTypeRGBA8888, imagecore.AlphaTypePremul)
	for _, c := range []struct {
		name      string
		colorType imagecore.ColorType
		alphaType imagecore.AlphaType
	}{
		{name: "unpremultiplied N32", colorType: imagecore.ColorTypeRGBA8888, alphaType: imagecore.AlphaTypeUnpremul},
		{name: "not N32", colorType: imagecore.ColorTypeBGRA8888, alphaType: imagecore.AlphaTypePremul},
	} {
		t.Run(c.name, func(t *testing.T) {
			if got := laterDrawAllocs(t, c.colorType, c.alphaType); got != want {
				t.Errorf("a later draw allocated %v times, want the %v of an image that is uploaded as it is", got,
					want)
			}
		})
	}
}
