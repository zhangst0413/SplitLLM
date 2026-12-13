"""opencode go 的真实调用测试。

需要环境变量 OPENCODE_GO_API_KEY（缺失时整 file 自动跳过），可选 OPENCODE_GO_MODEL、
OPENCODE_GO_BASE_URL 覆盖默认模型与网关。opencode go 要求带 x-opencode-session 头，
这里只在测试里构造，库里不掺任何服务商参数。
"""

from __future__ import annotations

import json
import os
import uuid

import pytest
from openai import OpenAI

from splitllm import split, split_file

API_KEY = os.getenv("OPENCODE_GO_API_KEY")
BASE_URL = os.getenv(
    "OPENCODE_GO_BASE_URL", "https://opencode.ai/inference/go/openai/v1"
)
MODEL = os.getenv("OPENCODE_GO_MODEL", "hy4-flash")

pytestmark = pytest.mark.skipif(
    not API_KEY, reason="未设置 OPENCODE_GO_API_KEY，跳过真实调用"
)

DOC = """## 一、安装依赖

执行 uv sync 安装依赖。

## 二、配置环境变量

设置 API 密钥后再运行。

## 三、运行切分

调用 splitllm 切分文档。

## 四、查看结果

结果保存在同目录的 json 文件里。
"""


@pytest.fixture(scope="module")
def client() -> OpenAI:
    """opencode go 客户端，一次测试文件共用一个 session。"""
    return OpenAI(
        api_key=API_KEY,
        base_url=BASE_URL,
        default_headers={"x-opencode-session": str(uuid.uuid4())},
    )


def test_completions_returns_content(client: OpenAI) -> None:
    response = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": "只回复两个字：正常"}],
        max_tokens=64,
        temperature=0,
    )

    content = response.choices[0].message.content
    assert content and content.strip()


def test_split_real_doc(client: OpenAI) -> None:
    chunks = split(DOC, client, MODEL, temperature=0)

    assert len(chunks) >= 2, [c.text for c in chunks]
    assert "".join(c.text for c in chunks) == DOC
    assert chunks[0].start == 0 and chunks[-1].end == len(DOC)
    assert all(c.text for c in chunks)
    assert [c.index for c in chunks] == list(range(1, len(chunks) + 1))


def test_split_file_real_doc(client: OpenAI, tmp_path) -> None:
    md = tmp_path / "demo.md"
    md.write_text(DOC, encoding="utf-8")

    out = split_file(md, client, MODEL, temperature=0)
    document = json.loads(out.read_text(encoding="utf-8"))

    assert out == tmp_path / "demo.chunks.json"
    assert document["source"] == str(md)
    assert document["chunk_count"] >= 2
    assert "".join(c["text"] for c in document["chunks"]) == DOC
