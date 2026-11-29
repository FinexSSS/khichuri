import csv
import io
import json

import khichuri
from khichuri.cli import main
from khichuri.normalize import normalize_bangla


def run(capsys, *argv):
    main(list(argv))
    return capsys.readouterr().out


def test_translit(capsys):
    out = run(capsys, "translit", "ami valo achi")
    assert normalize_bangla(out.strip()) == normalize_bangla("আমি ভালো আছি")


def test_normalize_digits(capsys):
    assert run(capsys, "normalize", "২০২৬ সাল", "--digits", "ascii").strip() == "2026 সাল"


def test_banglish(capsys):
    assert run(capsys, "banglish", "আমি ভালো আছি").strip() == "ami valo achi"


def test_analyze_table_and_json(capsys):
    table = run(capsys, "analyze", "ami screenshot")
    assert table.splitlines()[0].startswith("ami\tbn-Latn\t")
    assert table.splitlines()[1].startswith("screenshot\ten\t")
    tokens = json.loads(run(capsys, "analyze", "--json", "ami"))
    assert tokens[0]["lang"] == "bn-Latn" and tokens[0]["start"] == 0


def test_stdin_lines(capsys, monkeypatch):
    monkeypatch.setattr("sys.stdin", io.StringIO("২\n৩\n"))
    assert run(capsys, "normalize", "--digits", "ascii").split() == ["2", "3"]


def test_csv_batch(tmp_path, capsys):
    src, dst = tmp_path / "in.csv", tmp_path / "out.csv"
    src.write_text("id,comment\n1,ami valo achi\n2,\n", encoding="utf-8")
    run(capsys, "analyze", "--input", str(src), "--column", "comment", "--output", str(dst))
    rows = list(csv.DictReader(dst.open(encoding="utf-8")))
    assert rows[0]["comment_analyze"] == "ami/bn-Latn valo/bn-Latn achi/bn-Latn"
    assert rows[1]["comment_analyze"] == ""


def test_jsonl_batch(tmp_path, capsys):
    src = tmp_path / "in.jsonl"
    src.write_text('{"text": "২০২৬"}\n', encoding="utf-8")
    out = run(capsys, "normalize", "--digits", "ascii", "--input", str(src))
    assert json.loads(out) == {"text": "২০২৬", "text_normalize": "2026"}


def test_public_api():
    assert set(khichuri.__all__) <= set(dir(khichuri))
    tokens = khichuri.analyze("ami valo")
    assert [t.lang for t in tokens] == ["bn-Latn", "bn-Latn"]
