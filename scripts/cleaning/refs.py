import re
import unicodedata

import pandas as pd

NOISE = re.compile(r"\b(REG\.?\s*REF\.?|PLANNING|PERMISSION|PERM|REFERENCE|REF\.?|NO\.?|NUMBER|FILE|APP\.?|PL\.?\s*REF)\b[:.]?", re.I)
APPEAL = re.compile(r"\b(?:ABP|ACP|PL)\s*[-\s.]?\s*(?:\d{2}[A-Z]?\.)?\s*(\d{6})(?:\s*[-/]\s*(\d{2}))?", re.I)
SPLIT = re.compile(r"[,;&+\n]|\bAND\b|\s{2,}|\s/\s", re.I)
P_YY_SEQ = re.compile(r"^([A-Z]{0,3})\s*[./]?\s*(\d{2})\s*([A-Z]{0,2})\s*[/\-.\s]\s*(\d{1,6})\s*([A-Z]{0,3}\d?)$")
P_SEQ_YY = re.compile(r"^([A-Z]{0,3})\s*(\d{3,5})\s*/\s*(\d{2})$")
P_DIGITS = re.compile(r"^([A-Z]{0,3})\s*(\d{3,8})([A-Z]{0,2})$")


def norm_la(value):
    if value is None or pd.isna(value):
        return None
    text = unicodedata.normalize("NFKD", str(value)).encode("ascii", "ignore").decode().lower()
    text = re.sub(r"[^a-z ]", " ", text.replace("&", " and "))
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r" city and county council$| city and county$", "", text)
    text = re.sub(r" county council$| co council$| county$| co co$", "", text)
    text = re.sub(r" city council$", " city", text)
    text = re.sub(r" council$", "", text)
    return text.strip() or None


def parse_ref(raw, seq_first=False):
    text = NOISE.sub(" ", str(raw).upper())
    text = re.sub(r"[()\[\]]", " ", text).strip(" .:-")
    text = re.sub(r"\s+", " ", text).strip()
    m = P_SEQ_YY.match(text)
    if m and (seq_first or len(m.group(2)) >= 3):
        return (m.group(1), int(m.group(3)), int(m.group(2)))
    m = P_YY_SEQ.match(text)
    if m:
        series = m.group(3) if m.group(1) in ("P", "PL", "PD", "REG") else m.group(1) + m.group(3)
        return (series, int(m.group(2)), int(m.group(4)))
    m = P_DIGITS.match(text)
    if m:
        d = m.group(2)
        if len(d) == 8 and 1990 <= int(d[:4]) <= 2027:
            return (m.group(1), int(d[2:4]), int(d[4:]))
        if len(d) >= 3:
            return (m.group(1), int(d[:2]), int(d[2:]))
    return None


def appeal_number(raw):
    m = APPEAL.search(str(raw))
    return m.group(1) if m else None


def split_refs(raw):
    if raw is None or pd.isna(raw):
        return []
    text = APPEAL.sub(" , ", str(raw))
    parts = [p.strip() for p in SPLIT.split(text) if re.search(r"\d", p)]
    out = []
    for p in parts:
        out.extend(x for x in re.split(r"\s(?=[A-Z]{0,3}\d{2}[A-Z]?/)", p) if re.search(r"\d", x))
    return out
