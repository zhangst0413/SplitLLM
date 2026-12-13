"""把模型给出的锚点落回原文，生成切分块并导出 JSON。"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from itertools import pairwise
from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Chunk:
    """原文中的一个切分块。index 从 1 开始，start/end 是原文的字符偏移。"""

    index: int
    start: int
    end: int
    text: str

    def to_dict(self) -> dict[str, int | str]:
        return asdict(self)


def parse_anchors(payload: object) -> list[str]:
    """从模型返回的 JSON 里取出锚点列表，兼容纯数组和 {"anchors": [...]} 两种写法。

    Args:
        payload: json.loads 之后的模型输出。
    Returns:
        锚点字符串列表，按模型给出的顺序。
    """
    if isinstance(payload, dict):
        for key in ("anchors", "splits"):
            if key in payload:
                payload = payload[key]
                break
        else:
            raise ValueError(f"模型返回的 JSON 缺少 anchors 字段：{list(payload)}")
    if isinstance(payload, str):
        payload = [payload]
    if not isinstance(payload, list) or not all(isinstance(x, str) for x in payload):
        raise TypeError(f"anchors 必须是字符串数组，实际为：{payload!r}")
    return payload


def locate_anchors(text: str, anchors: Iterable[str]) -> list[int]:
    """把锚点文本定位为原文中的字符偏移。

    锚点顺序不影响结果，最终按原文位置排序；找不到的锚点记日志并跳过。
    同一段文字在原文出现多次时，按锚点给出的先后依次取第 n 次出现，
    这样既不会把两处重复文字都定位到第一处。

    Args:
        text: 文档原文。
        anchors: 锚点字符串。
    Returns:
        去重、升序的偏移列表。
    """
    offsets: set[int] = set()
    used: dict[str, int] = {}
    for raw in anchors:
        anchor = raw.strip("\r\n")
        if not anchor.strip():
            logger.warning("跳过空白锚点：%r", raw[:40])
            continue
        pos, start = -1, 0
        for _ in range(used.get(anchor, 0) + 1):
            pos = text.find(anchor, start)
            if pos == -1:
                break
            start = pos + 1
        if pos == -1:
            logger.warning("锚点未在原文中逐字找到，已跳过：%r", anchor[:60])
            continue
        used[anchor] = used.get(anchor, 0) + 1
        offsets.add(pos)
    return sorted(offsets)


def build_chunks(text: str, payload: object) -> list[Chunk]:
    """按模型返回的锚点切分原文，所有块首尾相接且正好覆盖全文。

    Args:
        text: 文档原文。
        payload: json.loads 之后的模型输出（锚点数组或其包装对象）。
    Returns:
        按顺序排列的切分块。
    """
    if not text:
        raise ValueError("文档内容为空，无法切分")

    located = locate_anchors(text, parse_anchors(payload))
    if not located:
        raise ValueError("模型没有给出任何可定位的锚点，切分失败")

    # 落在 0 的锚点就是文档开头，不重复作为边界
    bounds = [0, *[pos for pos in located if pos > 0], len(text)]
    return [
        Chunk(index=i, start=start, end=end, text=text[start:end])
        for i, (start, end) in enumerate(pairwise(bounds), start=1)
    ]


def build_document(
    source: str, text: str, chunks: Sequence[Chunk]
) -> dict[str, object]:
    """组装导出用的 JSON 结构：来源、原文长度、块数量与各块内容。"""
    return {
        "source": source,
        "length": len(text),
        "chunk_count": len(chunks),
        "chunks": [chunk.to_dict() for chunk in chunks],
    }


def export_json(document: dict[str, object], out_path: str | Path) -> Path:
    """把 JSON 结构写入文件；先写临时文件再替换，避免中途失败留下半截文件。"""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    tmp_path.write_text(
        json.dumps(document, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    tmp_path.replace(path)
    return path
