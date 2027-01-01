// Copyright (c) 2026-2027 by Richard A. Wilkes. All rights reserved.
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, version 2.0. If a copy of the MPL was not distributed with
// this file, You can obtain one at http://mozilla.org/MPL/2.0/.
//
// This Source Code Form is "Incompatible With Secondary Licenses", as
// defined by the Mozilla Public License, version 2.0.

package text

import (
	"testing"

	"github.com/richardwilkes/canvas/font"
)

// TestDistanceFieldAdjustTablePerGamma verifies that the adjustments follow the correction they are asked for: the
// default's table is built once, another correction gets its own, built from its rows and kept for the next request.
func TestDistanceFieldAdjustTablePerGamma(t *testing.T) {
	def := GetDistanceFieldAdjustTable(font.TextGamma{})
	if def != &dfAdjustTable || def != GetDistanceFieldAdjustTable(font.NewTextGamma(0, 0.5, 1)) {
		t.Fatal("the default correction did not give the default's table")
	}
	gamma := font.NewTextGamma(2.2, 0, 1)
	other := GetDistanceFieldAdjustTable(gamma)
	if other == def || other.table == def.table {
		t.Fatal("another correction gave the default's adjustments")
	}
	if GetDistanceFieldAdjustTable(gamma) != other {
		t.Error("the table for a correction was not kept")
	}
	var want DistanceFieldAdjustTable
	want.build(gamma)
	if want.table != other.table {
		t.Errorf("adjustments = %v, want %v", other.table, want.table)
	}
	// Gamma 1 with no contrast at full weight is the identity remapping, whose 0.5 crossing every row shares.
	identity := GetDistanceFieldAdjustTable(font.NewTextGamma(1, 0, 1))
	for row := 1; row < len(identity.table); row++ {
		if identity.table[row] != identity.table[0] {
			t.Errorf("identity correction row %d = %v, want row 0's %v", row, identity.table[row], identity.table[0])
		}
	}
}
