# Builds hinted.ttf, a TrueType font whose glyphs are hinted past the font's bounding box: the program of 'A' moves
# the glyph's top point to control value 0, 900 units up, where the outline and the head table stop at 500, and that of
# 'B' does the same only when hinted for grayscale (GETINFO reports ClearType with grayscale rendering).
# Usage: python mkhinted.py (needs fontTools)
import array
import os
from fontTools.fontBuilder import FontBuilder
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.ttLib import newTable
from fontTools.ttLib.tables import ttProgram

def triangle(bytecode):
    pen = TTGlyphPen(None)
    pen.moveTo((100, 0))
    pen.lineTo((500, 0))
    pen.lineTo((100, 500))
    pen.closePath()
    glyph = pen.glyph()
    program = ttProgram.Program()
    program.fromBytecode(bytes(bytecode))
    glyph.program = program
    return glyph


# SVTCA[y]; PUSHB[1] 2 0; MIAP[0]: point 2 to control value 0 along y, unrounded.
move = [0x00, 0xB1, 2, 0, 0x3E]
glyphA = triangle(move)
# PUSHW[0] 4096; GETINFO; IF ... EIF: the move, when result bit 19 (grayscale ClearType) is set.
glyphB = triangle([0xB8, 0x10, 0x00, 0x88, 0x58] + move + [0x59])

fb = FontBuilder(1000, isTTF=True)
fb.setupGlyphOrder(['.notdef', 'A', 'B'])
fb.setupCharacterMap({0x41: 'A', 0x42: 'B'})
fb.setupGlyf({'.notdef': TTGlyphPen(None).glyph(), 'A': glyphA, 'B': glyphB})
fb.setupHorizontalMetrics({'.notdef': (600, 0), 'A': (600, 100), 'B': (600, 100)})
fb.setupHorizontalHeader(ascent=800, descent=-200)
fb.setupNameTable({'familyName': 'Hinted', 'styleName': 'Regular'})
fb.setupOS2(sTypoAscender=800, sTypoDescender=-200, usWinAscent=800, usWinDescent=200)
fb.setupPost()
fb.setupMaxp()
maxp = fb.font['maxp']
maxp.maxZones, maxp.maxTwilightPoints, maxp.maxStorage = 2, 0, 0
maxp.maxFunctionDefs, maxp.maxInstructionDefs, maxp.maxStackElements = 0, 0, 8
maxp.maxSizeOfInstructions = len(glyphB.program.getBytecode())
cvt = newTable('cvt ')
cvt.values = array.array("h", [900])
fb.font['cvt '] = cvt
fb.save(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'hinted.ttf'))
