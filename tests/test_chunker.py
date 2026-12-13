import json

import pytest

from splitllm.chunker import (
    build_chunks,
    build_document,
    export_json,
    locate_anchors,
    parse_anchors,
)

TEXT = "## 一\n\naaa\n\n## 二\n\nbbb\n\n## 三\n\nccc\n"


def test_build_chunks_splits_on_anchors():
    chunks = build_chunks(TEXT, {"anchors": ["## 二", "## 三"]})

    assert [c.text for c in chunks] == [
        "## 一\n\naaa\n\n",
        "## 二\n\nbbb\n\n",
        "## 三\n\nccc\n",
    ]
    assert "".join(c.text for c in chunks) == TEXT
    assert [(c.index, c.start, c.end) for c in chunks] == [
        (1, 0, 11),
        (2, 11, 22),
        (3, 22, len(TEXT)),
    ]


def test_build_chunks_accepts_bare_list():
    chunks = build_chunks(TEXT, ["## 二"])

    assert chunks[1].text == TEXT[TEXT.index("## 二") :]


def test_build_chunks_ignores_model_order():
    chunks = build_chunks(TEXT, {"anchors": ["## 三", "## 二"]})

    assert [c.text.strip() for c in chunks] == [
        "## 一\n\naaa",
        "## 二\n\nbbb",
        "## 三\n\nccc",
    ]


def test_build_chunks_ignores_missing_anchor():
    chunks = build_chunks(TEXT, {"anchors": ["## 不存在的行", "## 二"]})

    assert len(chunks) == 2


def test_build_chunks_dedupes_same_anchor():
    assert len(build_chunks(TEXT, {"anchors": ["## 二", "## 二"]})) == 2


def test_build_chunks_anchor_at_zero_stays_single_chunk():
    chunks = build_chunks(TEXT, {"anchors": ["## 一"]})

    assert len(chunks) == 1
    assert chunks[0].text == TEXT


def test_build_chunks_rejects_no_anchor():
    with pytest.raises(ValueError):
        build_chunks(TEXT, {"anchors": []})


def test_build_chunks_rejects_missing_field():
    with pytest.raises(ValueError):
        build_chunks(TEXT, {"start_1": 0})


def test_build_chunks_rejects_non_str_anchor():
    with pytest.raises(TypeError):
        build_chunks(TEXT, {"anchors": [1]})


def test_build_chunks_rejects_empty_text():
    with pytest.raises(ValueError):
        build_chunks("", {"anchors": ["## 一"]})


def test_parse_anchors_accepts_splits_key():
    assert parse_anchors({"splits": ["a"]}) == ["a"]


def test_locate_anchors_picks_successive_occurrences():
    text = "## A\nx\n## A\ny\n"

    assert locate_anchors(text, ["## A", "## A"]) == [0, 7]


def test_locate_anchors_skips_blank():
    assert locate_anchors("abc", ["", "  "]) == []


def test_build_document_and_export(tmp_path):
    chunks = build_chunks(TEXT, {"anchors": ["## 二", "## 三"]})
    document = build_document("demo.md", TEXT, chunks)

    out = export_json(document, tmp_path / "out" / "demo.chunks.json")
    written = json.loads(out.read_text(encoding="utf-8"))

    assert written["source"] == "demo.md"
    assert written["length"] == len(TEXT)
    assert written["chunk_count"] == 3
    assert written["chunks"][1]["text"].startswith("## 二")
    assert not (out.parent / "demo.chunks.json.tmp").exists()


def test_build_chunks_handles_crlf():
    text = "## 甲\r\n\r\n内容一\r\n\r\n## 乙\r\n\r\n内容二\r\n"
    chunks = build_chunks(text, {"anchors": ["## 乙"]})

    assert chunks[0].text.endswith("\r\n\r\n")
    assert chunks[1].text.startswith("## 乙")
    assert "".join(c.text for c in chunks) == text
