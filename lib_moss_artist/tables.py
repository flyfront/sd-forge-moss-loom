"""artist embedding tables: safetensors with `weight` [N, 4096] and a `vocab_json` metadata entry

The format is the one of lodestones/kromoss-artist-embeddings and of
oron1208/KromossArtistTrainer. Only the header is read when scanning; a row is
loaded the first time its name is used.
"""

import json
import struct
from pathlib import Path
from typing import NamedTuple

DIM = 4096
_MAX_HEADER = 64 * 1024 * 1024


class Entry(NamedTuple):
    name: str
    path: Path
    row: int
    stamp: tuple[int, int]


def name_key(name: str) -> str:
    """case, `_` / space and escaped brackets make no difference"""
    name = name.replace("\\(", "(").replace("\\)", ")").replace("_", " ")
    return " ".join(name.lower().split())


def read_names(path: Path) -> list[str]:
    """the names of a table in row order; ValueError when the file is not a table"""
    with path.open("rb") as file:
        head = file.read(8)
        length = struct.unpack("<Q", head)[0] if len(head) == 8 else 0
        if not 0 < length <= _MAX_HEADER:
            raise ValueError("not a safetensors file")
        header = json.loads(file.read(length))
    weight = header.get("weight") or {}
    shape = weight.get("shape")
    if not isinstance(shape, list) or len(shape) != 2 or shape[1] != DIM:
        raise ValueError(f"no `weight` of shape [N, {DIM}]")
    meta = header.get("__metadata__") or {}
    if str(meta.get("requires_lora", "false")).lower() != "false":
        raise ValueError("this table requires a LoRA")
    names = (json.loads(meta.get("vocab_json", "null")) or {}).get("artists")
    if not isinstance(names, list) or len(names) != shape[0] or not all(isinstance(n, str) and n for n in names):
        raise ValueError("no usable `vocab_json`")
    return names


class Tables:
    def __init__(self, directory: Path):
        self.directory = Path(directory)
        self.entries: dict[str, Entry] = {}
        self._signature = None
        self._vectors = {}

    def refresh(self) -> dict[str, Entry]:
        """rescan when a file was added, removed or replaced"""
        files = sorted(self.directory.rglob("*.safetensors")) if self.directory.is_dir() else []
        signature = tuple((str(p), (s := p.stat()).st_size, s.st_mtime_ns) for p in files)
        if signature == self._signature:
            return self.entries

        entries: dict[str, Entry] = {}
        for path, (_, size, mtime) in zip(files, signature):
            try:
                names = read_names(path)
            except (ValueError, OSError, struct.error) as e:
                print(f"[MOSS Artist Embeddings] skipped {path.name}: {e}")
                continue
            for row, name in enumerate(names):
                key = name_key(name)
                if key in entries:
                    if entries[key].path != path:
                        print(f"[MOSS Artist Embeddings] @{name} is in both {entries[key].path.name} and {path.name}; using {entries[key].path.name}")
                    continue
                entries[key] = Entry(name, path, row, (size, mtime))
        self.entries, self._signature, self._vectors = entries, signature, {}
        return entries

    def vector(self, key: str):
        """[1, 4096] float32 on the CPU"""
        if key not in self._vectors:
            import torch
            from safetensors import safe_open

            entry = self.entries[key]
            with safe_open(str(entry.path), framework="pt", device="cpu") as file:
                row = file.get_slice("weight")[entry.row : entry.row + 1].to(torch.float32)
            if not torch.isfinite(row).all():
                raise ValueError(f"@{entry.name} in {entry.path.name} has non-finite values")
            self._vectors[key] = row
        return self._vectors[key]
