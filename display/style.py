"""Study-wide cohort encoding. All other differences use line styles, symbols and open or filled markers."""

COL = {
    "HRS": "#18836B",
    "ELSA": "#326BA6",
    "CHARLS": "#D77B29",
    "SHARE": "#8955A1",
    "KLoSA": "#AB465F",
    "MHAS": "#487C94",
}
MARK = dict(zip(COL, ["o", "s", "^", "D", "v", "P"]))
INK = "#202B36"
NEUTRAL = "#626D79"
GRID = "#DEE4E9"
DASH = (0, (4, 2.3))
DOT = (0, (1.4, 1.7))


def shade(c, amount):
    rgb = bytes.fromhex(COL[c][1:])
    towards = 255 if amount > 0 else 0
    return "#" + bytes(round(x + (towards - x) * abs(amount)) for x in rgb).hex()
