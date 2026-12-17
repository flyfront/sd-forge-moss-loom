"""prefix tables: safetensors with `weight` [N, 4096] or [N, K, 4096] and a `vocab_json` metadata entry

Tables of MOSS Loom (oron1208/MossLoom, K = 1 to 16 vectors per name), of
KromossArtistTrainer and of lodestones/kromoss-artist-embeddings ([N, 4096])
are read. Only the header is read when scanning; a row is loaded the first time
its name is used.
"""

import json
import struct
from pathlib import Path
from typing import NamedTuple

DIM = 4096
MAX_VECTORS = 16
_DTYPES = ("F32", "F16", "BF16")
_MAX_HEADER = 64 * 1024 * 1024


class Table(NamedTuple):
    names: list[str]
    vectors: int  # K, vectors per name
    variant: str  # "base", "sft", "custom" or "" when the table does not say


class Entry(NamedTuple):
    name: str
    path: Path
    row: int
    vectors: int
    variant: str


def name_key(name: str) -> str:
    """case, `_` / space and escaped brackets make no difference"""
    name = name.replace("\\(", "(").replace("\\)", ")").replace("_", " ")
    return " ".join(name.lower().split())


def read_table(path: Path) -> Table:
    """the names of a table in row order; ValueError when the file is not a table"""
    with path.open("rb") as file:
        head = file.read(8)
        length = struct.unpack("<Q", head)[0] if len(head) == 8 else 0
        if not 0 < length <= _MAX_HEADER:
            raise ValueError("not a safetensors file")
        header = json.loads(file.read(length))
    weight = header.get("weight") if isinstance(header, dict) else None
    shape = weight.get("shape") if isinstance(weight, dict) else None
    if (
        not isinstance(shape, list)
        or len(shape) not in (2, 3)
        or not all(type(d) is int and d > 0 for d in shape)
        or shape[-1] != DIM
        or (len(shape) == 3 and shape[1] > MAX_VECTORS)
    ):
        raise ValueError(f"no `weight` of shape [N, {DIM}] or [N, K, {DIM}] with K up to {MAX_VECTORS}")
    if weight.get("dtype") not in _DTYPES:
        raise ValueError(f"`weight` is {weight.get('dtype')}, not one of {', '.join(_DTYPES)}")
    vectors = 1 if len(shape) == 2 else shape[1]

    meta = header.get("__metadata__") or {}
    if str(meta.get("vectors_per_concept", vectors)) != str(vectors):
        raise ValueError("`vectors_per_concept` does not match the shape of `weight`")
    if str(meta.get("requires_lora", "false")).lower() != "false":
        raise ValueError("this table requires a LoRA")
    vocab = json.loads(meta.get("vocab_json", "null"))
    names = vocab.get("artists") if isinstance(vocab, dict) and vocab.get("version", 1) == 1 else None
    if not isinstance(names, list) or len(names) != shape[0] or not all(isinstance(n, str) and n for n in names):
        raise ValueError("no usable `vocab_json`")
    variant = meta.get("model_variant", "")
    return Table(names, vectors, variant if variant in ("base", "sft", "custom") else "")


class Tables:
    def __init__(self, directory: Path, label: str = "Tables"):
        self.directory = Path(directory)
        self.label = label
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
        for path in files:
            try:
                table = read_table(path)
            except (ValueError, OSError, struct.error) as e:
                print(f"[{self.label}] skipped {path.name}: {e}")
                continue
            for row, name in enumerate(table.names):
                key = name_key(name)
                if key in entries:
                    if entries[key].path != path:
                        print(f"[{self.label}] @{name} is in both {entries[key].path.name} and {path.name}; using {entries[key].path.name}")
                    continue
                entries[key] = Entry(name, path, row, table.vectors, table.variant)
        self.entries, self._signature, self._vectors = entries, signature, {}
        return entries

    def vector(self, key: str):
        """[K, 4096] float32 on the CPU, in the order of the table"""
        if key not in self._vectors:
            import torch
            from safetensors import safe_open

            entry = self.entries[key]
            with safe_open(str(entry.path), framework="pt", device="cpu") as file:
                rows = file.get_slice("weight")[entry.row : entry.row + 1]
            rows = rows.reshape(-1, DIM).to(torch.float32)
            if len(rows) != entry.vectors:
                raise ValueError(f"{entry.path.name} changed while it was read; rescan")
            if not torch.isfinite(rows).all():
                raise ValueError(f"@{entry.name} in {entry.path.name} has non-finite values")
            self._vectors[key] = rows
        return self._vectors[key]
