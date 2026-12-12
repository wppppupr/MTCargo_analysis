#!/usr/bin/env python3
"""Sync CSV data files required by Fignimble panels from NAS to local figure/ directory."""

from __future__ import annotations

import re
import shutil
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PANELS_DIR = REPO_ROOT / "fignimble" / "panels"
LOCAL_FIGURE_DIR = REPO_ROOT / "figure"

NAS_ROOTS = [
    Path("/Volumes/data/Sasaki/MTsingleBeads"),
    Path("/Volumes/data-1/Sasaki/MTsingleBeads"),
    Path("/mnt/NAS-Ebanaru/sasaki/MTsingleBeads"),
]

EXTRA_REL_CSVS = [
    Path("figure/bg_angular_correlation/bg_angular_correlation_anisotropy_exp_curves.csv"),
]


def discover_csv_targets() -> tuple[list[Path], list[str]]:
    """Return sorted relative figure/... paths and bare CSV filenames referenced by panels."""
    rel_paths: set[Path] = set(EXTRA_REL_CSVS)
    bare_names: set[str] = set()

    str_pattern = re.compile(r"""['"]([^'"\s\\]*\.csv)['"]""")
    join_pattern = re.compile(r"""ROOT\s*/\s*((?:"[^"]+"\s*/\s*)+)"([^"]+\.csv)\"""")
    single_join_pattern = re.compile(r"""['"]figure['"]\s*/\s*((?:['"][^'"]+['"]\s*/\s*)*)['"]([^'"]+\.csv)['"]""")

    for py_file in sorted(PANELS_DIR.glob("*.py")):
        text = py_file.read_text(encoding="utf-8")

        for match in str_pattern.finditer(text):
            raw = match.group(1)
            if "/figure/" in raw:
                sub = raw.split("/figure/", 1)[1]
                rel_paths.add(Path("figure") / sub)
            elif raw.startswith("figure/"):
                rel_paths.add(Path(raw))
            elif "/" not in raw:
                bare_names.add(raw)

        for match in join_pattern.finditer(text):
            parts_str = match.group(1)
            fname = match.group(2)
            parts = re.findall(r'"([^"]+)"', parts_str)
            if parts and parts[0] == "figure":
                rel_paths.add(Path(*parts) / fname)

        for match in single_join_pattern.finditer(text):
            mid_parts = re.findall(r"""['"]([^'"]+)['"]""", match.group(1))
            fname = match.group(2)
            rel_paths.add(Path("figure", *mid_parts, fname))

    # Drop bare names already covered by explicit figure/... relative paths
    covered_names = {p.name for p in rel_paths}
    uncovered_bare = sorted(bare_names - covered_names)
    return sorted(rel_paths), uncovered_bare


def find_active_nas_root() -> Path | None:
    """Return the first mounted NAS root containing a figure/ directory."""
    for root in NAS_ROOTS:
        if (root / "figure").is_dir():
            return root
    return None


def resolve_nas_source(nas_root: Path, rel_path: Path) -> Path | None:
    """Resolve a figure/... relative path on NAS, falling back to filename search under nas_root/figure."""
    direct = nas_root / rel_path
    if direct.is_file():
        return direct
    matches = sorted((nas_root / "figure").rglob(rel_path.name))
    return matches[0] if matches else None


def same_file_metadata(src: Path, dst: Path) -> bool:
    """Return True if dst exists and matches src size and mtime within 1 ms."""
    if not dst.is_file():
        return False
    s_stat = src.stat()
    d_stat = dst.stat()
    return s_stat.st_size == d_stat.st_size and abs(s_stat.st_mtime - d_stat.st_mtime) < 1e-3


def sync_all() -> int:
    rel_paths, bare_names = discover_csv_targets()
    nas_root = find_active_nas_root()

    if nas_root is None:
        print("NAS not mounted; checking local figure/ cache only.")

    copied = 0
    up_to_date = 0
    local_only = 0
    missing: list[Path] = []

    for rel in rel_paths:
        dst = REPO_ROOT / rel
        src = resolve_nas_source(nas_root, rel) if nas_root is not None else None
        if src is not None:
            # Place at the canonical NAS relative path under figure/ if direct wasn't matched
            if nas_root is not None and src.is_relative_to(nas_root / "figure"):
                canonical_rel = Path("figure") / src.relative_to(nas_root / "figure")
                dst = REPO_ROOT / canonical_rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            if same_file_metadata(src, dst):
                up_to_date += 1
            else:
                shutil.copy2(src, dst)
                copied += 1
                print(f"Copied: {dst.relative_to(REPO_ROOT)}")
        elif dst.is_file():
            local_only += 1
        else:
            missing.append(rel)

    for name in bare_names:
        local_matches = list(LOCAL_FIGURE_DIR.rglob(name))
        nas_matches = list((nas_root / "figure").rglob(name)) if nas_root is not None else []
        if nas_matches:
            src = sorted(nas_matches)[0]
            dst = REPO_ROOT / "figure" / src.relative_to(nas_root / "figure")
            dst.parent.mkdir(parents=True, exist_ok=True)
            if same_file_metadata(src, dst):
                up_to_date += 1
            else:
                shutil.copy2(src, dst)
                copied += 1
                print(f"Copied: {dst.relative_to(REPO_ROOT)}")
        elif local_matches:
            local_only += 1
        else:
            missing.append(Path(name))

    total_bytes = sum(p.stat().st_size for p in LOCAL_FIGURE_DIR.rglob("*.csv") if p.is_file())
    total_count = sum(1 for p in LOCAL_FIGURE_DIR.rglob("*.csv") if p.is_file())

    print(
        f"Sync summary: copied={copied}, up_to_date={up_to_date}, "
        f"local_only={local_only}, missing={len(missing)}"
    )
    print(f"Local figure/ CSVs: {total_count} files, {total_bytes / (1024 * 1024):.2f} MB")

    if missing:
        for m in missing:
            print(f"MISSING: {m}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(sync_all())
