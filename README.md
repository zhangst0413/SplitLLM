# splitllm

按语义切分文档的 Python 库：让大模型只挑“从哪里断开”，再回到原文精确切分，避免硬规则切块把语义切断。

模型不输出字符偏移（它数不准长文档里的位置），只输出每个切分点的**首行原文锚点**，偏移由代码用 `str.find` 算出，因此块边界永远落在真实文本上。

## 安装

```bash
uv add splitllm
```

## 用库

库不绑定服务商，传任意兼容 OpenAI Chat Completions 的 client 和模型名即可：

```python
from openai import OpenAI
from splitllm import split, split_file

client = OpenAI(base_url="https://your-endpoint/openai/v1", api_key="...")

chunks = split(text, client, "your-model", temperature=0)  # list[Chunk]
out = split_file("doc.md", client, "your-model")  # 写到 doc.chunks.json
```

`split` 的额外参数原样透传给 `chat.completions.create`。

## 用命令行

```bash
export OPENAI_API_KEY="..."
export OPENAI_BASE_URL="https://your-endpoint/openai/v1"

uv run splitllm doc.md -m your-model            # 输出 doc.chunks.json
uv run splitllm doc.md -m your-model -o out.json
```

## 输出结构

```json
{
  "source": "doc.md",
  "length": 25969,
  "chunk_count": 11,
  "chunks": [{ "index": 1, "start": 0, "end": 3966, "text": "## 文本分类\n..." }]
}
```

偏移以字符计、从 0 开始，`start` 含 `end` 不含；所有块首尾相接，拼起来就是原文。

## 开发

```bash
uv run ruff format . && uv run ruff check . && uv run --with ty ty check && uv run pytest
```
