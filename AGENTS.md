# AGENTS.md

给 AI / 自己看的实现备忘。面向使用者的内容放 README.md。

## 设计决策

- **模型不输出字符偏移**：实测让模型给 `start_N/end_N` 时，它数不准长文档位置，会返回 `{"start_1":0,"end_2":0}` 这类无效值。因此改为输出「每个切分点的首行原文锚点」，偏移由 `chunker.locate_anchors()` 用 `str.find` 算出。
- **不做兜底补全**：锚点定位不到就记日志跳过；长文档（≥2000 字符）只切出 1 块直接抛 `ValueError`，绝不导出“整篇一块”的假结果。
- **库不绑服务商**：`split(text, client, model, **kwargs)` 只依赖 OpenAI Chat Completions 协议，base_url / api_key / 额外请求头由使用者构造 client 时决定。

## 结构

```
src/splitllm/__init__.py   公共 API：split / split_file / MIN_SPLIT_CHARS
src/splitllm/chunker.py    Chunk、锚点定位、切块、JSON 组装与原子写入
src/splitllm/prompt.py     提示词模板与 build_prompt()
src/splitllm/cli.py        splitllm 命令，客户端走 OPENAI_API_KEY / OPENAI_BASE_URL
tests/test_chunker.py      纯逻辑与边界
tests/test_api.py          用假 client 测接口（不联网）
tests/test_opencode_go.py  真实调用 opencode go（无 OPENCODE_GO_API_KEY 时自动跳过）
```

## 发布到 PyPI（GitHub Actions + Trusted Publishing）

包名 `splitllm` 在 PyPI 上未被占用（`curl -s -o /dev/null -w "%{http_code}" https://pypi.org/pypi/splitllm/json`，404 表示可用）。
发布走 `.github/workflows/release.yml`，用 PyPI 的 Trusted Publishing（OIDC），仓库里不存任何 token。

一次性配置：

1. 把仓库推到 GitHub，确认默认分支和 `.github/workflows/release.yml` 已存在；
2. pypi.org → Your projects → Publishing → **Add a new pending publisher**，填：
   - PyPI Project Name：`splitllm`
   - Owner / Repository：`zhangst0413` / `SplitLLM`
   - Workflow name：`release.yml`
   - Environment name：`pypi`
3. 仓库 Settings → Environments 建一个名为 `pypi` 的环境（建议加 required reviewers，发布需人工批准）。

每次发版：

```bash
# 1. 改 pyproject.toml 的 version（语义化：修复 bump patch、新增功能 bump minor）
# 2. 全量检查，必须全绿（CI 里也会再跑一遍）
uv run ruff format . && uv run ruff check . && uv run --with ty ty check && uv run pytest
# 3. 打 tag 推送，触发 Actions 自动发布
git commit -am "chore: release v0.1.0"
git tag v0.1.0
git push origin main --tags
```

Actions 流程：装依赖 → `ruff format --check` / `ruff check` / `ty check` → 测试（跳过 `test_opencode_go.py`）→ 校验 tag 与 pyproject 版本一致 → `uv build` → `uv publish --trusted-publishing always`。

注意：

- **版本号一旦上传不可覆盖**，重复发布只能换版本号；workflow 里的 tag 校验就是为了避免白跑一次。
- 想本地手动发一次兜底：`uv publish --token "$PYPI_TOKEN"`（token 从 pypi.org → Account settings → API tokens 生成），不要把 token 写进仓库。
- `uv publish --dry-run` 可先演练上传流程；`uvx twine check dist/*` 校验元数据与 README 渲染。
- 发布后在干净环境验证：`uv venv /tmp/v && uv pip install --python /tmp/v splitllm`。
- 若 `astral-sh/setup-uv` / `actions/checkout` 有更新版本，按需升 major。

## 已知限制

- 块粒度取决于模型挑哪些锚点：实测同一文档可能出现 156 字符和 6194 字符的块并存，未做合并/再切。
- 锚点必须是原文中逐字唯一的整行；重复行需模型多带一行上下文，否则会按出现次序取错。
