// Copyright (c) 2026-2027 by Richard A. Wilkes. All rights reserved.
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, version 2.0. If a copy of the MPL was not distributed with
// this file, You can obtain one at http://mozilla.org/MPL/2.0/.
//
// This Source Code Form is "Incompatible With Secondary Licenses", as
// defined by the Mozilla Public License, version 2.0.

package font

import "testing"

// TestGenerationsKeepAWorkingSetOverTheLimit checks that going round a working set a little larger than the limit
// misses only the few entries over it, where clearing a full cache would miss every one, that a working set within the
// limit is never missed once cached, and that no more than twice the limit is held.
func TestGenerationsKeepAWorkingSetOverTheLimit(t *testing.T) {
	const limit = 100
	for _, tc := range []struct {
		working, maxMisses int
	}{{limit, 0}, {limit + limit/10, 2 * (limit / 10)}} {
		var g generations[int, int]
		for k := range tc.working {
			g.put(k, k, limit)
		}
		misses := 0
		for range 10 {
			for k := range tc.working {
				if v, ok := g.get(k, limit); !ok {
					misses++
					g.put(k, k, limit)
				} else if v != k {
					t.Fatalf("got %d for %d", v, k)
				}
			}
			if held := len(g.current) + len(g.previous); held > 2*limit {
				t.Fatalf("holds %d entries, more than twice the limit of %d", held, limit)
			}
		}
		if misses > 10*tc.maxMisses {
			t.Errorf("working set of %d: %d misses in 10 rounds, want at most %d a round", tc.working, misses,
				tc.maxMisses)
		}
	}
}

// TestGenerationsKeepToTheirBudget checks that a generation is full once its entries weigh its budget, however few
// they are, so that heavy entries are held to twice the budget, and that one heavier than the budget is still kept.
func TestGenerationsKeepToTheirBudget(t *testing.T) {
	const limit, budget = 100, 1000
	g := generations[int, int]{weigh: func(v int) int { return v }, budget: budget}
	for k := range 50 {
		g.put(k, 300, limit)
		weight := 0
		for _, gen := range []map[int]int{g.current, g.previous} {
			for _, v := range gen {
				weight += v
			}
		}
		if weight > 2*budget {
			t.Fatalf("after %d entries the cache weighs %d, more than twice the budget of %d", k+1, weight, budget)
		}
	}
	g.put(-1, 5000, limit)
	if v, ok := g.get(-1, limit); !ok || v != 5000 {
		t.Error("an entry heavier than the budget was not kept")
	}
}
