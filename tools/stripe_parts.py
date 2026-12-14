#!/usr/bin/env python3
"""Stripe NInfer v3 / Xinfer v1 continuation shard files across multiple NVMe directories.

Usage:
  python tools/stripe_parts.py MODEL.ninfer D:/xinfer-stripe E:/xinfer-stripe [--copy | --move]
"""

from __future__ import annotations

import argparse
import json
import shutil
import struct
from pathlib import Path

ENTRY_MAGICS = {b"NINFER\x00\x03", b"XINFER\x00\x01"}
HEADER_BYTES = 32


def read_part_paths(entry_path: Path) -> list[Path]:
    with entry_path.open("rb") as f:
        header = f.read(HEADER_BYTES)
        if len(header) < HEADER_BYTES or header[:8] not in ENTRY_MAGICS:
            raise SystemExit(f"{entry_path}: expected Xinfer v1 or NInfer v3 entry magic")
        (json_bytes,) = struct.unpack_from("<Q", header, 8)
        raw = f.read(json_bytes)
    directory = json.loads(raw.decode("utf-8"))
    files = directory.get("files", [])
    return [entry_path.parent / rec["path"] for rec in files[1:] if "path" in rec]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Stripe .ninfer / .xinfer continuation shards round-robin across directories."
    )
    parser.add_argument("entry", type=Path, help="Path to entry .ninfer or .xinfer file")
    parser.add_argument("dirs", type=Path, nargs="+", help="Destination NVMe stripe directories")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--move", action="store_true", help="Move continuation shards (default)")
    mode.add_argument("--copy", action="store_true", help="Copy continuation shards instead of moving")
    parser.add_argument("--dry-run", action="store_true", help="Print planned transfers without touching disk")
    args = parser.parse_args()

    entry = args.entry.resolve()
    parts = read_part_paths(entry)
    if not parts:
        print(f"No continuation shard files declared by {entry}.")
        return 0

    dest_dirs = [d.resolve() for d in args.dirs]
    for d in dest_dirs:
        if not args.dry_run:
            d.mkdir(parents=True, exist_ok=True)

    transfer = shutil.copy2 if args.copy else shutil.move
    for idx, src in enumerate(parts):
        dst = dest_dirs[idx % len(dest_dirs)] / src.name
        if args.dry_run:
            print(f"[dry-run] {'copy' if args.copy else 'move'} {src} -> {dst}")
            continue
        if not src.exists():
            raise SystemExit(f"Missing continuation file: {src}")
        if src.resolve() != dst.resolve():
            print(f"{'Copying' if args.copy else 'Moving'} {src.name} -> {dst}")
            transfer(str(src), str(dst))

    stripe_arg = ",".join(str(d) for d in dest_dirs)
    print(f"\nRun with:\n  xinfer {entry} --expert-stripe {stripe_arg}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
