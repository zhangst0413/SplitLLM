"""命令行入口：splitllm <文档> [-o 输出.json] [-m 模型]。

客户端由 OpenAI SDK 按环境变量构建（OPENAI_API_KEY / OPENAI_BASE_URL），
库本身不写死服务商，换服务商只改环境变量即可。
"""

from __future__ import annotations

import argparse

from openai import OpenAI

from . import split_file


def main() -> None:
    """解析命令行参数并执行切分，打印输出文件路径。"""
    parser = argparse.ArgumentParser(description="用大模型按语义切分文档并导出 JSON")
    parser.add_argument("md_path", help="待切分的 Markdown 文件")
    parser.add_argument("-o", "--out", help="输出 JSON 路径，默认回到原文同目录")
    parser.add_argument("-m", "--model", required=True, help="模型名")
    args = parser.parse_args()

    print(split_file(args.md_path, OpenAI(), args.model, args.out))
