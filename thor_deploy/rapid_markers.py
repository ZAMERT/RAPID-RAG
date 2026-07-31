"""RAPID surface-quality markers (interim proxy used for scoring).
POSITIVE = idiomatic ABB RAPID syntax; NEGATIVE = KUKA/IEC/pseudo-code drift or
Markdown fences. This is a structural proxy, NOT a RAPID compiler Pass@1."""
import re

POS_MARKERS = [
    "MODULE", "ENDMODULE", "PROC ", "ENDPROC",
    re.compile(r"Move[JL]\s+[^()\n]*v\d+"),
    "Offs(", "SetDO", "WaitTime",
    re.compile(r"\b(fine|z\d+)\b"),
]
NEG_MARKERS = [
    "KUKA", "DEF ", "END_VAR", "PROGRAM ", "MOVE_P", "INIT_ROBOT",
    "PTP ", "LIN ",
    re.compile(r"Move[JL]\s*\("),      # MoveL(...) call syntax is not RAPID
    re.compile(r"^\s*--", re.M),        # -- line comments are not RAPID (! is)
]


def count(markers, text):
    n = 0
    for m in markers:
        n += len(m.findall(text)) if hasattr(m, "findall") else text.count(m)
    return n
