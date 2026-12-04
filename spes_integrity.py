#!/usr/bin/env python3
"""SPES 模型權重檔（.spq4 / .spq8）SHA-256 完整性基線與驗證工具（防護第 51 項）。"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

SPES_ROOT = Path(__file__).resolve().parent
DEFAULT_MANIFEST = SPES_ROOT / "data" / "model_checksums.json"


# 以串流分塊計算大型權重檔之 SHA-256（避免一次讀入數 GB 記憶體）
def compute_file_sha256(path: Path, chunk_size: int = 4 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


# 掃描 data/ 底下全部 .spq4 與 .spq8 權重檔並產生清冊
def build_checksum_manifest(data_dir: Path) -> dict[str, dict[str, object]]:
    out: dict[str, dict[str, object]] = {}
    for model_file in sorted(data_dir.glob("**/*.spq*")):
        if not model_file.is_file():
            continue
        rel = model_file.relative_to(SPES_ROOT).as_posix()
        out[rel] = {
            "bytes": model_file.stat().st_size,
            "sha256": compute_file_sha256(model_file),
        }
    return out


# 核對所有已登錄權重檔之大小與雜湊
def verify_manifest(manifest_path: Path = DEFAULT_MANIFEST) -> tuple[bool, list[str]]:
    if not manifest_path.is_file():
        return False, [f"缺少雜湊清冊：{manifest_path}"]
    expected = json.loads(manifest_path.read_text(encoding="utf-8"))
    errors: list[str] = []
    for rel, meta in expected.items():
        target = SPES_ROOT / rel
        if not target.is_file():
            errors.append(f"遺失模型檔：{rel}")
            continue
        if target.stat().st_size != meta["bytes"]:
            errors.append(f"檔案大小不符：{rel}")
            continue
        actual_sha = compute_file_sha256(target)
        if actual_sha != meta["sha256"]:
            errors.append(f"SHA-256 遭竄改：{rel}")
    return len(errors) == 0, errors


def main() -> int:
    parser = argparse.ArgumentParser(description="SPES 模型權重 SHA-256 完整性驗證")
    parser.add_argument("--init", action="store_true", help="產生並寫入 model_checksums.json")
    parser.add_argument("--verify", action="store_true", help="核對本機模型權重雜湊")
    args = parser.parse_args()

    if args.init:
        manifest = build_checksum_manifest(SPES_ROOT / "data")
        DEFAULT_MANIFEST.parent.mkdir(parents=True, exist_ok=True)
        DEFAULT_MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"已建立 SPES 權重雜湊清冊（{len(manifest)} 個模型）：{DEFAULT_MANIFEST}")
        return 0

    ok, errors = verify_manifest()
    if not ok:
        print("SPES 模型完整性驗證失敗：", "; ".join(errors), file=sys.stderr)
        return 1
    print("SPES 模型權重 SHA-256 完整性驗證全部通過。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
