"""从魔搭（ModelScope）下载 bge-small-zh-v1.5 到本地目录，供离线加载。

用官方 HTTP 接口逐文件下载（不引入 modelscope SDK 依赖）。
下载目录默认 `data/models/bge-small-zh-v1.5`。

用法：
    python scripts/fetch_bge_model.py            # 下载/补全
    python scripts/fetch_bge_model.py --check    # 只检查是否已完整
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
    except Exception:  # pragma: no cover
        pass

MODEL_ID = "BAAI/bge-small-zh-v1.5"
ENDPOINT = "https://modelscope.cn/api/v1/models"
DEFAULT_DIR = PROJECT_ROOT / "data" / "models" / "bge-small-zh-v1.5"

#: sentence-transformers 加载所需的最小文件集
REQUIRED = [
    "config.json",
    "pytorch_model.bin",
    "vocab.txt",
    "tokenizer_config.json",
    "tokenizer.json",
    "special_tokens_map.json",
    "modules.json",
    "sentence_bert_config.json",
    "1_Pooling/config.json",
    "README.md",
]


def file_url(path: str) -> str:
    query = urllib.parse.urlencode({"Revision": "master", "FilePath": path})
    return f"{ENDPOINT}/{MODEL_ID}/repo?{query}"


def list_repo_files() -> list[str]:
    url = f"{ENDPOINT}/{MODEL_ID}/repo/files?Revision=master"
    with urllib.request.urlopen(url, timeout=30) as response:
        payload = json.loads(response.read().decode("utf-8"))
    entries = payload.get("Data", {}).get("Files", [])
    return [entry["Path"] for entry in entries]


def download(path: str, target: Path) -> int:
    target.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(file_url(path), headers={"User-Agent": "library-butler/0.1"})
    written = 0
    with urllib.request.urlopen(request, timeout=120) as response, target.open("wb") as handle:
        expected = int(response.headers.get("Content-Length") or 0)
        while True:
            chunk = response.read(1 << 16)
            if not chunk:
                break
            handle.write(chunk)
            written += len(chunk)
            if expected > 1 << 20:
                done = written * 100 / expected
                print(f"\r      {path}: {written / 1e6:.1f}/{expected / 1e6:.1f} MB ({done:.0f}%)",
                      end="", flush=True)
    if written > (1 << 20):
        print()
    return written


def main() -> int:
    parser = argparse.ArgumentParser(description="下载 bge 模型")
    parser.add_argument("--dir", default=str(DEFAULT_DIR))
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()

    target_dir = Path(args.dir)
    if args.check:
        missing = [name for name in REQUIRED if not (target_dir / name).exists()]
        if missing:
            print(f"未完整，缺少：{missing}")
            return 1
        print(f"已完整：{target_dir}")
        return 0

    print(f"目标目录：{target_dir}")
    try:
        available = set(list_repo_files())
        print(f"仓库文件数：{len(available)}")
    except Exception as exc:  # noqa: BLE001
        available = set()
        print(f"[warn] 无法列出仓库文件（{exc}），将按已知清单尝试")

    wanted = [name for name in REQUIRED if not available or name in available]
    if available and "pytorch_model.bin" not in available and "model.safetensors" in available:
        wanted = [("model.safetensors" if name == "pytorch_model.bin" else name) for name in wanted]

    started = time.perf_counter()
    total = 0
    for index, name in enumerate(wanted, start=1):
        destination = target_dir / name
        if destination.exists() and destination.stat().st_size > 0 and name != "README.md":
            print(f"[{index}/{len(wanted)}] 已存在，跳过：{name}")
            continue
        print(f"[{index}/{len(wanted)}] 下载 {name}")
        try:
            total += download(name, destination)
        except Exception as exc:  # noqa: BLE001
            print(f"      失败：{exc}")
            if name == "pytorch_model.bin":
                return 1

    elapsed = time.perf_counter() - started
    print(f"\n完成：{total / 1e6:.1f} MB，用时 {elapsed:.1f}s "
          f"（{total / 1e6 / max(elapsed, 1e-6):.2f} MB/s）")
    print(f"模型目录：{target_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())