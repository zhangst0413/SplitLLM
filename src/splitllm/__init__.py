"""splitllm：用大模型按语义切分文档，并把切分点精确落回原文。

库本身不绑定任何服务商：传入任意兼容 OpenAI Chat Completions 的 client 和模型名即可。

    from openai import OpenAI
from openai.types.chat import ChatCompletion
    from splitllm import split

    client = OpenAI(base_url="...", api_key="...")
    chunks = split(text, client, "your-model")
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from openai import OpenAI
from openai.types.chat import ChatCompletion

from .chunker import Chunk, build_chunks, build_document, export_json
from .prompt import build_prompt

__all__ = ["Chunk", "split", "split_file"]

# 超过该字符数的文档至少应切成两块，否则说明模型没有真正切分
MIN_SPLIT_CHARS = 2000


def _load_json(response: ChatCompletion) -> object:
    """取出模型回复里的 JSON，容忍 ```json 代码块和前后说明文字。"""
    content = response.choices[0].message.content or ""
    stripped = re.sub(r"^```[A-Za-z]*\s*", "", content.strip())
    stripped = re.sub(r"```$", "", stripped).strip()
    start, end = stripped.find("{"), stripped.rfind("}")
    if start == -1 or end <= start:
        raise ValueError(f"模型输出中没有 JSON 对象：{content[:200]!r}")
    return json.loads(stripped[start : end + 1])


def split(
    text: str, client: OpenAI, model: str, **completion_kwargs: Any
) -> list[Chunk]:
    """调用大模型按语义切分文档。

    Args:
        text: 文档原文。
        client: 兼容 OpenAI Chat Completions 的客户端。
        model: 模型名。
        **completion_kwargs: 透传给 chat.completions.create 的其他参数，如 temperature。
    Returns:
        按顺序排列的切分块，所有块首尾相接且正好覆盖全文。
    """
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": build_prompt(text)}],
        **completion_kwargs,
    )
    chunks = build_chunks(text, _load_json(response))

    if len(chunks) < 2 and len(text) >= MIN_SPLIT_CHARS:
        raise ValueError(f"长文档只切出 {len(chunks)} 块，模型未给出有效切分点")
    return chunks


def split_file(
    md_path: str | Path,
    client: OpenAI,
    model: str,
    out_path: str | Path | None = None,
    **completion_kwargs: Any,
) -> Path:
    """切分 Markdown 文件并导出 JSON，返回输出文件路径。

    默认输出到原文同目录的 ``*.chunks.json``。

    Args:
        md_path: Markdown 文件路径。
        client: 兼容 OpenAI Chat Completions 的客户端。
        model: 模型名。
        out_path: 指定的输出 JSON 路径。
        **completion_kwargs: 透传给 chat.completions.create 的参数。
    """
    path = Path(md_path)
    text = path.read_text(encoding="utf-8")
    chunks = split(text, client, model, **completion_kwargs)
    document = build_document(str(path), text, chunks)
    return export_json(document, out_path or path.with_suffix(".chunks.json"))
