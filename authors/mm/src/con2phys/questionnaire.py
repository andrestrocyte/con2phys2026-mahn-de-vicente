"""Fill docs/questionnaire.pdf from results/qXX.json and write RESULTS.md.

PDF form layout (checked with pypdf):
- qNchoice: radio, options A/B/C/D = the four printed choices left-to-right, top-to-bottom
  (D = "Not enough data / no differences").
- qNfield{k}: k = 10*(N-1) + 1..9 = rows x (Mean, 95% CI, Units); +10 = explanation box.
- Section 2 checkboxes: letter a..o = Q1..Q15; number 1-10 confidence, 11-20 prior
  experience, 21-30 expected consensus.
"""

import json
import re
from pathlib import Path

from pypdf import PdfReader, PdfWriter
from pypdf.generic import NameObject

from con2phys.report import RESULTS_DIR

ROOT = Path(__file__).resolve().parents[2]
BLANK_PDF = ROOT / "docs" / "questionnaire.pdf"

OPTIONS = {
    5: ["1<->2", "1<->3", "2<->3"],
    6: ["1=>2", "3=>2", "3=>1"],
    12: ["Trial start => Stim start", "Stim start => Outcome", "Outcome => Trial end"],
}
NO_DIFF = "Not enough data / no differences"


def option_index(q, answer):
    """0..3 for the radio options A..D."""
    if answer == NO_DIFF:
        return 3
    if q in OPTIONS:
        return OPTIONS[q].index(answer)
    return int(answer) - 1


def fmt(x):
    return f"{x:.3g}" if abs(x) < 1000 else f"{x:,.0f}"


def label(row):
    """Group label of a table row (area number, pair or segment)."""
    v = row[next(iter(row))]
    return f"Area {int(v)}" if isinstance(v, (int, float)) else str(v)


def state_letter(state):
    r"""Last letter of a radio state name such as '/\376\377\000O...\000A' (UTF-16 with
    octal escapes kept as text by pypdf) -> 'A'."""
    raw = re.sub(rb"\\([0-7]{3})", lambda m: bytes([int(m.group(1), 8)]), state[1:].encode("latin-1", "backslashreplace"))
    try:
        text = raw.decode("utf-16")
    except UnicodeDecodeError:
        text = raw.decode("latin-1")
    return text.strip()[-1:]


ASCII = {"µ": "u", "²": "^2", "–": "-", "—": "-", "≥": ">=", "≤": "<=", "±": "+/-", "×": "x", "⇔": "<->", "⇒": "=>", "→": "->", "λ": "l", "°": " deg"}


def ascii_text(s):
    for k, v in ASCII.items():
        s = s.replace(k, v)
    return s.encode("ascii", "replace").decode()


def load_results():
    out = {}
    for q in range(1, 16):
        p = RESULTS_DIR / f"q{q:02d}.json"
        if p.exists():
            out[q] = json.loads(p.read_text())
    return out


def explanation(res, max_chars=1400):
    text = res["method"]
    key = "Result: " + "; ".join(f"{label(r)}: {fmt(r['mean'])}" for r in res["table"]) + f" ({res['units']})."
    code = f" Code: notebooks/q{res['question']:02d}_*.py (repository available on request)."
    return (text + " " + key + code)[:max_chars]


def fill(results, ratings=None, out_path=RESULTS_DIR / "questionnaire_filled.pdf"):
    """ratings: optional {q: {"confidence": int, "experience": int, "consensus": int}}."""
    reader = PdfReader(BLANK_PDF)
    writer = PdfWriter()
    writer.append(reader)
    text_values = {}
    for q, res in results.items():
        base = 10 * (q - 1)
        for row, r in enumerate(res["table"][:3]):
            text_values[f"q{q}field{base + 3 * row + 1}"] = fmt(r["mean"])
            text_values[f"q{q}field{base + 3 * row + 2}"] = f"[{fmt(r['ci_low'])}, {fmt(r['ci_high'])}]"
            text_values[f"q{q}field{base + 3 * row + 3}"] = ascii_text(res["units"].split(" (")[0])
        text_values[f"q{q}field{base + 10}"] = ascii_text(explanation(res))
    for page in writer.pages:
        writer.update_page_form_field_values(page, text_values, auto_regenerate=False)
    writer.set_need_appearances_writer(True)

    choices = {f"q{q}choice": "ABCD"[option_index(q, res["answer"])] for q, res in results.items()}
    # In this LaTeX-made PDF only option A of each radio group is listed in /AcroForm /Fields;
    # options B-D exist only as page annotations with the same /T. Collect widgets from the pages.
    groups = {}
    for page in writer.pages:
        for annot in page.get("/Annots", []) or []:
            w = annot.get_object()
            parent = w.get("/Parent")
            field = parent.get_object() if parent is not None else w
            name = field.get("/T")
            if name in choices:
                groups.setdefault(name, []).append((field, [w]))
    for name, entries in groups.items():
        chosen = None
        for field, widgets in entries:
            for w in widgets:
                on = [s for s in w["/AP"]["/N"].keys() if s != "/Off"]
                if on and state_letter(on[0]) == choices[name]:
                    w[NameObject("/AS")] = NameObject(on[0])
                    chosen = on[0]
                else:
                    w[NameObject("/AS")] = NameObject("/Off")
        if chosen is None:
            raise ValueError(f"{name}: option {choices[name]} not found")
        for field, _ in entries:
            field[NameObject("/V")] = NameObject(chosen)
    checks = set()
    for q, r in (ratings or {}).items():
        letter = "abcdefghijklmno"[q - 1]
        for key, offset in (("confidence", 0), ("experience", 10), ("consensus", 20)):
            if r.get(key):
                checks.add(f"{letter}{r[key] + offset}")
    for page in writer.pages:
        for annot in page.get("/Annots", []) or []:
            a = annot.get_object()
            if a.get("/T") in checks:
                a[NameObject("/AS")] = NameObject("/Yes")
                a[NameObject("/V")] = NameObject("/Yes")
    out_path.parent.mkdir(exist_ok=True)
    with open(out_path, "wb") as f:
        writer.write(f)
    return out_path


def results_markdown(results):
    lines = ["# Results", "", "Generated from `results/qXX.json` by `con2phys.questionnaire`.", ""]
    lines += ["| Q | Answer | Estimates (mean [95% CI]) | Units |", "|---|---|---|---|"]
    for q in range(1, 16):
        if q not in results:
            lines.append(f"| {q} | *not run yet* | | |")
            continue
        r = results[q]
        est = "; ".join(f"{label(t)}: {fmt(t['mean'])} [{fmt(t['ci_low'])}, {fmt(t['ci_high'])}]" for t in r["table"])
        ans = r["answer"] if r["answer"] == NO_DIFF or q in OPTIONS else f"Area {r['answer']}"
        lines.append(f"| {q} | {ans} | {est} | {r['units']} |")
    lines += ["", "## Checks", ""]
    for q, r in sorted(results.items()):
        checks = {k: v for k, v in r.get("checks", {}).items() if not k.startswith("pairwise") and "timecourse" not in k}
        lines.append(f"- **Q{q}**: " + "; ".join(f"{k} = {v}" for k, v in checks.items()))
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    res = load_results()
    (ROOT / "RESULTS.md").write_text(results_markdown(res), encoding="utf-8")
    print(fill(res))
