// Copyright (c) 2026-2027 by Richard A. Wilkes. All rights reserved.
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, version 2.0. If a copy of the MPL was not distributed with
// this file, You can obtain one at http://mozilla.org/MPL/2.0/.
//
// This Source Code Form is "Incompatible With Secondary Licenses", as
// defined by the Mozilla Public License, version 2.0.

// Package tthint executes the TrueType instructions a font carries, grid-fitting its glyph outlines to a pixel size.
//
// It is a port of the TrueType interpreter and glyph scaler in Skrifa (https://github.com/googlefonts/fontations,
// skrifa/src/outline/glyf and skrifa/src/scaler, as of commit 7eec1e18), with both of its ClearType modes. Skrifa is
// Copyright (c) 2019 Fontations Developers and is used under the MIT license, reproduced in LICENSE-skrifa-MIT beside
// this file.
//
// Skrifa models FreeType's interpreter (version 40, the default), and on the fonts in testdata the tests hold this
// package to FreeType's own output, coordinate for coordinate. The two are not the same program, though, and where they
// differ this package follows Skrifa, so that it can keep following it. Most of the differences are in what happens to
// fonts and programs that are wrong, and in how much of FreeType's glyph loader is reproduced:
//
//   - An instruction that fails ends its program, and the outline is used as far as the program got. FreeType more
//     often skips the one instruction, or the one point, and carries on. Either way a shipped font with a slightly
//     broken program still renders.
//   - Popping an empty stack yields a zero for each missing operand alone, and the instructions that repeat under
//     SLOOP run their full count on those zeros.
//   - The font program runs at the size being prepared.
//   - Limits FreeType applies while running are absent: the cap on the twilight zone, and the loop budget tied to the
//     glyph count.
//   - The vertical phantom points take their heights from the OS/2 typographic metrics.
//   - ODD and EVEN test the integer bit alone, as FreeType itself now does (it masked the fraction in too, through
//     2.13.3).
//
// Instructions that move points horizontally are ignored ("backward compatibility" in the interpreter's terms), because
// subpixel rendering resolves horizontal detail better than rounding to whole pixels does, so hinting changes where
// rows of a glyph fall and leaves its widths and advances alone. The mode is left, and the instructions run in full,
// for a font that needs them to draw correct contours at all (IsHintReliant), for a font whose control value program
// turns the mode off (INSTCTRL selector 3, as fonts written for ClearType do), and for TargetMono.
//
// The ClearType mode is chosen per instance (NewInstance). ClearTypeClassic is FreeType's classic interpreter, which
// the tests compare against, and ClearTypeEnhanced the DirectWrite-style one, the default of Skrifa's newer scaler;
// which FreeType versions each matches is set out below. Under ClearTypeEnhanced a version 1 gasp table decides per
// size whether GETINFO reports symmetric smoothing and, for a smooth target and a font that is not hint-reliant,
// whether the font is grid fit at all: a hint-reliant font, or TargetMono, stays grid fit whatever the table says. A
// font that turns backward compatibility off, as fonts written for ClearType do, keeps its horizontal moves unrounded,
// approximating ClearType's sixteen positions per pixel (nativeClearTypeX).
//
// Skrifa, and so this package, mixes FreeType versions, which matters for which output the modes match. Measured
// against FreeType on 48 TrueType fonts of Windows at 9 to 20 ppem, grayscale and LCD, 1.45 million glyph loads in all:
//
//   - ClearTypeClassic is FreeType 2.13 (testdata's checksums come from 2.13.2) but for one rule from 2.15.0, the
//     exception in movePoint for moves measured along a horizontal projection vector. Every difference found, in 516
//     loads (480 of them in Comic Sans), was that rule. Combined with 2.13's arithmetic of moves, the rule also moves a
//     point when the freedom vector is nearly perpendicular to the projection vector, which no FreeType version does
//     (movePoint). It takes two more things from later versions that none of the 48 fonts exercise, as Skrifa does:
//     with bit 1 of the instruction control flags set, glyph programs start from the default state, as from 2.14.0,
//     where 2.13 starts them from the control value program's (glyphBackwardCompatibility); and FLIPPT, once IUP has
//     run in both directions in backward compatibility mode, takes its operands off the stack, as from 2.14.0, where
//     2.13 leaves them. Unlike Skrifa, it also places the vertical phantom points half the advance across for
//     TargetLight, as from 2.14.0, where 2.13 leaves them at zero for that target, taking it for LCD in a flag test
//     (load). Later versions also differ from 2.13 in ways Skrifa does not follow: from 2.13.3 control values are
//     scaled at full precision, where 2.13 drops the scale's low six bits, which moves stems and heights wherever the
//     scale has such bits, for fonts whose units per em are not a power of two and, at fractional sizes, for those that
//     do not ask for whole ones; 2.14 rounds the horizontal offset of a component that asks to be rounded whenever
//     backward compatibility is off, reworks the arithmetic of moves, has IP with rp1 out of range take its operands
//     off the stack, and gives the stack more slack than 2.13 (which this package adopts, NewFont).
//   - ClearTypeEnhanced is close to FreeType 2.15.0, which added native ClearType, and rounds component offsets as
//     2.15.0 does. It lets the gasp table turn grid fitting off for any smooth target where FreeType does so for
//     horizontal LCD alone; it lacks 2.15.0's arithmetic of moves, which leaves a point untouched when the freedom
//     vector is nearly perpendicular to the projection vector (2.14 began it, for fewer vectors); and it scales
//     control values and runs IP as 2.13 does. It differed from 2.15.0 in 49,007 loads.
//
// Skrifa's preserve_linear_metrics option is not ported. It forces backward compatibility on, so that hinting leaves
// glyphs as they are horizontally, unless the font is hint-reliant. Here linear metrics are only the caller's choice of
// advance, and the instructions run as the font asks whatever the caller lays text out with. Neither renderer this
// package imitates ties the two: FreeType decides backward compatibility from the font alone (its control value program
// and whether it is hint-reliant), and its linear advance changes only what it reports; DirectWrite has nothing that
// connects how text is measured to how instructions run. Skia does not set the option either: its Fontations backend
// passes no such flag to Skrifa and applies linear metrics to the advance alone. Forcing the mode would discard the
// horizontal moves of the fonts that turn it off, which rely on them, and draw shapes neither renderer draws, for what
// is only a layout setting.
//
// Some things here are not Skrifa's. These are things Skrifa does differently from every FreeType version for valid
// fonts, and they follow FreeType until Skrifa does, because what this package imitates is Skia's FreeType backend,
// which draws the text of the platforms it stands in for, rather than Skrifa itself:
//
//   - MSIRP into the twilight zone starts the point from the reference point's original position. Skrifa leaves the
//     point's original position where it was (opMSIRP).
//   - SDPVTL on two points that coincide in the original outline sets both vectors without the rotation. Skrifa still
//     rotates the projection vector (dispatch).
//   - AA takes its operand off the stack. Skrifa leaves it there (dispatch).
//   - A component's scaled offset is scaled along each axis by the length of the transform's row for that axis, (xx,
//     xy) for x and (yx, yy) for y, as FreeType measures it, by CORDIC, which is a unit off the exact length for some
//     (vectorLength). Skrifa uses an approximation that is short for a rotated component (hypot16).
//   - The control value program starts from the default graphics state, the control values as scaled from the font,
//     the storage cleared and the twilight points at the origin, whatever the font program wrote outside its
//     definitions, as FreeType 2.13 and 2.15 do; 2.14 keeps some of the graphics state the font program left for a
//     font with no control value program. Skrifa runs it on from the state the font program left (NewInstance).
//   - The vertical phantom points sit half the advance across for TargetNormal and TargetLight, as FreeType places
//     them for grayscale ClearType (TargetLight only from 2.14.0, see above), and only the coordinates FreeType rounds
//     are rounded before a program runs: the horizontal ones' x and the vertical ones' y. Skrifa puts them at zero
//     across for every target, and rounds both coordinates of all four (load, roundPhantom).
//   - A control value program that sets bit 1 of the instruction control flags as well as bit 2 leaves glyphs in
//     backward compatibility mode, and the loader treats them so (hdmx, phantom points): FreeType decides the mode
//     from the default state then. Skrifa's loader reads bit 2 as the program left it (glyphBackwardCompatibility).
//   - What a glyph program writes to the control values, the storage and the twilight zone, and the backward
//     compatibility mode it leaves, are seen by the programs that run after it for the same glyph, a composite's
//     other components and its own, as FreeType keeps one copy of each for a glyph load. ttfautohint's composites
//     depend on it. Skrifa starts every program from the control value program's state (Instance.hint).
//   - The hdmx record is the one for the rounded size, and none is used for a fixed-pitch font, in both modes.
//     Skrifa's HintingInstance takes the requested size when it is whole, and fixed-pitch fonts too (hdmxSize).
//   - A composite's own instructions are read when its last component says it has them. read-fonts reads them when
//     any component does (parseCompositeGlyph).
//   - A composite whose components have no points, a space built from another, runs no program of its own and keeps
//     its phantom points as they were scaled. Skrifa runs the program, with the phantom points rounded (loadComposite).
//
// Some are repairs FreeType makes to fonts in circulation, which cost nothing to make here: room for at least 64
// function definitions, and on the stack half as much again as the font declares, at least 128 (NewFont); any nonzero
// loca format read as long, a loca table that is out of order or overruns glyf mended, and a glyph record with no
// contours read as an empty glyph (NewFont, glyphData, load); and IP with rp2 out of range moving its points as if it
// had none to scale by, where Skrifa skips it (opIP).
//
// And some guard against fonts that are damaged or hostile. The budget of a run counts the work of its instructions and
// not only their number, along with the copies a glyph program needs, and the programs of a glyph's components share
// one (charge). A glyph has no more contours than it may have points (loadSimple). A component placed by matching
// points may only name points that have been loaded (loadComposite). And a size that rounds to zero, or whose scale
// does not fit, is refused (NewInstance).
//
// Variable fonts are not handled: a Font reports HasVariations and the caller is expected not to hint an instance
// away from the default.
package tthint
