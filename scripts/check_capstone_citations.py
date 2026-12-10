"""Cross-check in-text citations against the reference list of the capstone report.

    python scripts/check_capstone_citations.py

Finds author-year citations such as (Koren et al., 2009), Rendle et al. (2020), (Raza & Ding, 2019) or (FICCI & EY, 2026)
in reports/capstone/chapters/*.md and reports any whose first author and year have no entry in 09_references.md, plus
reference entries that are never cited. Exit code 1 if a citation has no reference."""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHAP = ROOT / "reports" / "capstone" / "chapters"
REFS = CHAP / "09_references.md"
YEAR = r"(\d{4}[a-z]?|n\.d\.(?:-[a-z])?)"
NAME = r"(?:[A-Z]\. )?(Ministry of Law and Justice|The Movie Database|Amazon Web Services|Python Software Foundation|XGBoost Developers|GroupLens Research|Hugging Face|Keras Team|[A-Z][A-Za-zÀ-ÿ0-9'\-]+(?: [A-Z][A-Za-zÀ-ÿ0-9'\-]+)?|e4m Staff|pytest-dev|pandas development team|python-docx|SBERT\.net)"
MONTHS = {"January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"}


def norm(s):
    return s.replace("ä", "a").replace("ö", "o").replace("é", "e").lower()


def ref_keys():
    keys = {}
    for line in REFS.read_text().splitlines():
        m = re.match(r"^(.+?)\. \(" + r"(\d{4}[a-z]?|n\.d\.(?:-[a-z])?)", line)
        if m and not line.startswith("#"):
            first = re.split(r",| &", m.group(1))[0].strip()
            keys[(norm(first), m.group(2))] = line[:80]
    return keys


def citations():
    found = []
    for f in sorted(CHAP.glob("*.md")):
        if f.name == REFS.name:
            continue
        text = re.sub(r"<!--.*?-->", "", f.read_text(), flags=re.S)
        for m in re.finditer(NAME + r"(?: et al\.| (?:&|and) [A-Z][A-Za-zÀ-ÿ'\-]+| & EY|, [A-Z][a-z]+(?:,)? (?:and|&) [A-Z][a-z]+|, [A-Z][a-z]+, et al\.)?,? \(?" + YEAR + r"\)?", text):
            found.append((f.name, m.group(1), m.group(2)))
        # grouped years for one author, e.g. (Amazon Web Services, n.d.-b, n.d.-e) or (Milvus, n.d.-a to n.d.-b)
        for m in re.finditer(NAME + r", ((?:n\.d\.-[a-z]|\d{4}[a-z]?)(?:(?:, | to )(?:n\.d\.-[a-z]|\d{4}[a-z]?))+)", text):
            parts = re.split(r", | to ", m.group(2))
            if " to " in m.group(2) and all(p.startswith("n.d.-") for p in parts):
                parts = [f"n.d.-{chr(c)}" for c in range(ord(parts[0][-1]), ord(parts[-1][-1]) + 1)]
            found += [(f.name, m.group(1), y) for y in parts]
    return found


def main():
    keys = ref_keys()
    cited, missing = set(), []
    for fname, name, year in citations():
        if name in MONTHS or name.endswith("Act"):
            continue
        options = {norm(name), norm(name.split(" ")[-1])}
        hit = [kk for kk in keys if kk[1] == year and any(kk[0] == o or kk[0].startswith(o) or o.startswith(kk[0]) for o in options)]
        if hit:
            cited.update(hit)
        elif name not in ("Chapter", "Table", "Figure", "Chart", "Section", "Act", "Toy Story"):
            missing.append((fname, name, year))
    for m in sorted(set(missing)):
        print("NO REFERENCE:", *m)
    for k, v in sorted(keys.items()):
        if k not in cited:
            print("NOT CITED:", v)
    print(f"{len(set(cited))} of {len(keys)} references cited; {len(set(missing))} citation(s) without a reference")
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
