"""Revise the Q9 selection and package its official form page with vector evidence."""

import copy
import json
import textwrap

from pypdf import PdfReader, PdfWriter
from pypdf.generic import NameObject

from content import assemble
from summarize import ROOT


FORM = ROOT / "output/pdf/con2phys-questionnaire.pdf"
PACKET = ROOT / "output/pdf/q09_area1_answer_and_evidence.pdf"
EVIDENCE = ROOT / "output/q09-ei-proxies"


def verify_form(path, explanation, expected_on):
    reader = PdfReader(path)
    fields = reader.get_fields()
    assert fields["q9choice"]["/V"] == expected_on
    assert fields["q9field90"]["/V"] == explanation
    widgets = [a.get_object() for a in reader.pages[8]["/Annots"]]
    assert [w["/AS"] != "/Off" for w in widgets[:4]] == [True, False, False, False]
    for w in widgets[:4]:
        assert w["/Parent"]["/V"] == expected_on
        assert w["/AS"] in w["/AP"]["/N"]
    assert widgets[-1]["/V"] == explanation and widgets[-1]["/AP"]["/N"]
    return reader


def main():
    summary_path = ROOT / "results/summary.json"
    summary = json.loads(summary_path.read_text())
    original = copy.deepcopy(summary)
    q9 = next(r for r in summary["questions"] if r["q"] == 9)
    assert q9["lead"] == 0 and all(c["ci"][0] > 0 for c in q9["contrasts"])
    q9["choice"] = q9["lead"]
    docs = [json.loads((ROOT / f"results/m{i:02d}.json").read_text()) for i in range(1, 19)]
    info = assemble([q9], docs)[0]
    translations = str.maketrans({"µ": "u", "²": "^2", "⁻": "-", "³": "3", "×": "x",
                                  "↔": "<->", "→": "->", "–": "-", "−": "-", "’": "'",
                                  "₂": "2", "τ": "tau", "≥": ">=", "≤": "<="})
    text = " ".join(info[k] for k in ("method", "reading", "form_note")).translate(translations)
    explanation = "\n".join(textwrap.wrap(text, 98))
    before = PdfReader(FORM)
    old_fields = before.get_fields()
    writer = PdfWriter()
    writer.clone_document_from_reader(before)
    page = writer.pages[8]
    widgets = [a.get_object() for a in page["/Annots"]]
    first_on = next(k for k in widgets[0]["/AP"]["/N"] if k != "/Off")
    parent = widgets[0]["/Parent"]
    parent[NameObject("/V")] = first_on
    for i, widget in enumerate(widgets[:4]):
        widget[NameObject("/AS")] = first_on if i == 0 else NameObject("/Off")
    writer.update_page_form_field_values(page, {"q9field90": explanation}, auto_regenerate=False)
    tmp = ROOT / "tmp/pdfs/q09-updated-questionnaire.pdf"
    tmp.parent.mkdir(parents=True, exist_ok=True)
    writer.write(tmp)
    updated = verify_form(tmp, explanation, first_on)
    assert len(updated.pages) == 18
    new_fields = updated.get_fields()
    assert set(new_fields) == set(old_fields)
    for name in set(new_fields)-{"q9choice", "q9field90"}:
        assert new_fields[name].get("/V") == old_fields[name].get("/V"), name
    for before_row, after_row in zip(original["questions"], summary["questions"]):
        if before_row["q"] != 9:
            assert before_row == after_row
    tmp.replace(FORM)
    summary_path.write_text(json.dumps(summary, indent=2, allow_nan=False))

    packet = PdfWriter()
    packet.append(FORM, pages=[8], outline_item="Q9 - Area 1 selected")
    for name, title in [
        ("paired_mouse_evidence", "Mouse-level proxy estimates and paired comparisons"),
        ("waveform_class_sampling", "Sampled broad-spiking and narrow-spiking units"),
        ("lfp_spectral_slopes", "LFP spectra and slope evidence"),
    ]:
        packet.append(EVIDENCE / f"{name}.pdf", outline_item=title)
    packet.add_metadata({"/Title": "Q9 - Area 1 answer and supporting evidence",
                         "/Subject": "Extracellular inference of relative excitation in 18 mice"})
    packet.write(PACKET)
    reopened = PdfReader(PACKET)
    assert len(reopened.pages) == 4
    assert reopened.get_fields()["q9choice"]["/V"] == first_on
    assert reopened.get_fields()["q9field90"]["/V"] == explanation
    assert [a.get_object()["/AS"] != "/Off" for a in reopened.pages[0]["/Annots"][:4]] == [True, False, False, False]
    print(json.dumps(dict(pages=len(reopened.pages), selected="Area 1", explanation_lines=explanation.count("\n")+1,
                          packet=str(PACKET), full_questionnaire=str(FORM)), indent=2))


if __name__ == "__main__":
    main()
