// Copyright (c) 2026-2027 by Richard A. Wilkes. All rights reserved.
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, version 2.0. If a copy of the MPL was not distributed with
// this file, You can obtain one at http://mozilla.org/MPL/2.0/.
//
// This Source Code Form is "Incompatible With Secondary Licenses", as
// defined by the Mozilla Public License, version 2.0.

package font

// generations is a bounded cache that, once full, starts a new generation rather than forgetting everything. The
// entries of the previous generation are still found, and move to the current one when they are, so a working set up
// to the limit stays cached however long it is used, and one somewhat over it mostly does, where clearing a full cache
// would forget the whole working set each time it went round. A generation is full at limit entries, or, with weigh
// set, once its entries weigh budget; an empty one takes an entry whatever it weighs. The two generations hold at most
// twice limit entries, and weigh at most twice budget unless one of them is a single entry that weighs more than budget
// on its own. It is not safe for concurrent use; its owner locks around it.
type generations[K comparable, V any] struct {
	current  map[K]V
	previous map[K]V
	// weigh, if set, returns what an entry weighs, and budget is what a generation may weigh.
	weigh  func(V) int
	budget int
	// weight is what the current generation weighs.
	weight int
}

// get returns the value for k, moving it to the current generation if it was found in the previous one.
func (g *generations[K, V]) get(k K, limit int) (V, bool) {
	if v, ok := g.current[k]; ok {
		return v, true
	}
	if v, ok := g.previous[k]; ok {
		delete(g.previous, k)
		g.put(k, v, limit)
		return v, true
	}
	var zero V
	return zero, false
}

// put stores v for k in the current generation, which becomes the previous one, and the previous one is forgotten,
// when it already holds limit entries or v would take it past its budget.
func (g *generations[K, V]) put(k K, v V, limit int) {
	w := 0
	if g.weigh != nil {
		w = g.weigh(v)
	}
	if len(g.current) >= limit || (g.weigh != nil && len(g.current) != 0 && g.weight+w > g.budget) {
		g.previous = g.current
		g.current = nil
		g.weight = 0
	}
	if g.current == nil {
		g.current = make(map[K]V)
	}
	if old, ok := g.current[k]; ok && g.weigh != nil {
		g.weight -= g.weigh(old)
	}
	g.current[k] = v
	g.weight += w
}
