import collections

from pypdf import PdfReader

from con2phys.questionnaire import ascii_text, fill, option_index, state_letter


def fake(q, answer, group="area", labels=(1, 2, 3)):
    return {
        "question": q,
        "answer": answer,
        "units": "µV²",
        "method": "Test method – with unicode µ.",
        "table": [{group: g, "mean": 1.0 + k, "ci_low": 0.5, "ci_high": 2.5} for k, g in enumerate(labels)],
    }


def switched_on(path):
    on = collections.defaultdict(list)
    for page in PdfReader(path).pages:
        for a in page.get("/Annots", []):
            a = a.get_object()
            if str(a.get("/T", "")).endswith("choice") and a.get("/AS") not in (None, "/Off"):
                on[a["/T"]].append(state_letter(a["/AS"]))
    return dict(on)


def test_option_index():
    assert option_index(1, 2) == 1
    assert option_index(5, "2<->3") == 2
    assert option_index(6, "3=>1") == 2
    assert option_index(9, "Not enough data / no differences") == 3


def test_fill_roundtrip(tmp_path):
    results = {
        1: fake(1, 2),
        3: fake(3, "Not enough data / no differences"),
        5: fake(5, "1<->3", group="pair", labels=("1<->2", "1<->3", "2<->3")),
    }
    out = fill(results, ratings={1: {"confidence": 7, "experience": 8, "consensus": 6}}, out_path=tmp_path / "f.pdf")
    assert switched_on(out) == {"q1choice": ["B"], "q3choice": ["D"], "q5choice": ["B"]}
    f = PdfReader(out).get_fields()
    assert f["q1field3"]["/V"] == "uV^2"
    assert f["q1field1"]["/V"] == "1"
    checked = {n for n, v in f.items() if v.get("/V") == "/Yes"}
    assert {"a7", "a18", "a26"} <= checked


def test_ascii_text():
    assert ascii_text("µV² – 1⇔2") == "uV^2 - 1<->2"
