from __future__ import annotations

import json
from typing import Any, cast

import pytest
from openai import OpenAI

from splitllm import MIN_SPLIT_CHARS, split, split_file
from splitllm.prompt import build_prompt


class _Completions:
    """假的 completions 接口，记录收到的参数并回放固定内容。"""

    def __init__(self, content: str) -> None:
        self.content = content

    def create(self, **kwargs: Any) -> Any:
        self.last_kwargs = kwargs
        return type(
            "Response",
            (),
            {
                "choices": [
                    type(
                        "Choice",
                        (),
                        {
                            "message": type(
                                "Message",
                                (),
                                {"content": self.content},
                            )()
                        },
                    )()
                ]
            },
        )()


class _Chat:
    def __init__(self, content: str) -> None:
        self.completions = _Completions(content)


class FakeClient:
    """只实现 chat.completions.create 的假客户端。"""

    def __init__(self, content: str) -> None:
        self.chat = _Chat(content)

    def as_openai(self) -> OpenAI:
        return cast(OpenAI, self)


def test_split_sends_prompt_and_returns_chunks():
    fake = FakeClient('{"anchors": ["## 二"]}')
    text = "## 一\n\naaa\n\n## 二\n\nbbb\n"

    chunks = split(text, fake.as_openai(), "demo-model", temperature=0)

    assert [c.text for c in chunks] == ["## 一\n\naaa\n\n", "## 二\n\nbbb\n"]
    assert fake.chat.completions.last_kwargs["model"] == "demo-model"
    assert fake.chat.completions.last_kwargs["temperature"] == 0
    assert text in fake.chat.completions.last_kwargs["messages"][0]["content"]


def test_split_tolerates_code_fence():
    fake = FakeClient('```json\n{"anchors": ["## 二"]}\n```')

    chunks = split("## 一\n\naaa\n\n## 二\n\nbbb\n", fake.as_openai(), "m")

    assert len(chunks) == 2


def test_split_rejects_long_doc_without_real_split():
    fake = FakeClient('{"anchors": ["## 只有一行"]}')
    text = "## 只有一行\n\n" + "内容" * MIN_SPLIT_CHARS

    with pytest.raises(ValueError, match="有效切分点"):
        split(text, fake.as_openai(), "m")


def test_split_rejects_empty_response():
    fake = FakeClient("抱歉，我无法切分")

    with pytest.raises(ValueError, match="JSON"):
        split("## 一\n\nabc", fake.as_openai(), "m")


def test_split_file_writes_json(tmp_path):
    md = tmp_path / "demo.md"
    md.write_text("## 一\n\naaa\n\n## 二\n\nbbb\n", encoding="utf-8")
    fake = FakeClient('{"anchors": ["## 二"]}')

    out = split_file(md, fake.as_openai(), "m")
    document = json.loads(out.read_text(encoding="utf-8"))

    assert out.name == "demo.chunks.json"
    assert document["source"] == str(md)
    assert document["chunk_count"] == 2
    assert document["chunks"][1]["text"] == "## 二\n\nbbb\n"
    assert not (tmp_path / "demo.chunks.json.tmp").exists()


def test_split_file_respects_out_path(tmp_path):
    md = tmp_path / "demo.md"
    md.write_text("## 一\n\naaa\n\n## 二\n\nbbb\n", encoding="utf-8")
    fake = FakeClient('{"anchors": ["## 二"]}')

    out = split_file(md, fake.as_openai(), "m", tmp_path / "nested" / "out.json")

    assert out == tmp_path / "nested" / "out.json"
    assert out.exists()


def test_build_prompt_embeds_text():
    assert "文档正文" in build_prompt("文档正文")
