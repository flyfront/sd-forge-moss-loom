"""python -m unittest discover -s tests   (the vector tests need torch and safetensors)"""

import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from lib_moss_loom.tables import DIM, Tables, read_table  # noqa: E402

try:
    import torch
    from safetensors.torch import save_file
except ImportError:
    torch = None

WIDTH = {"F32": 4, "F16": 2, "BF16": 2}


def write_header(path: Path, shape, names, dtype="F32", **meta):
    """a table file with the given header and zero data"""
    size = WIDTH.get(dtype, 4)
    for d in shape:
        size *= d
    metadata = {"vocab_json": json.dumps({"version": 1, "artists": names}), **meta}
    header = json.dumps({"weight": {"dtype": dtype, "shape": shape, "data_offsets": [0, size]}, "__metadata__": metadata}).encode()
    path.write_bytes(struct.pack("<Q", len(header)) + header + bytes(size))


class ReadTable(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.path = Path(self.dir.name) / "t.safetensors"

    def tearDown(self):
        self.dir.cleanup()

    def test_single_vector(self):
        write_header(self.path, [2, DIM], ["a", "b"])
        self.assertEqual(read_table(self.path), (["a", "b"], 1, ""))

    def test_several_vectors(self):
        write_header(self.path, [2, 4, DIM], ["a", "b"], "BF16", vectors_per_concept="4", model_variant="sft")
        self.assertEqual(read_table(self.path), (["a", "b"], 4, "sft"))
        write_header(self.path, [1, 1, DIM], ["a"])
        self.assertEqual(read_table(self.path).vectors, 1)

    def test_rejected(self):
        cases = [
            ([2, 768], ["a", "b"], "F32", {}),
            ([2, 17, DIM], ["a", "b"], "F32", {}),
            ([2, 0, DIM], ["a", "b"], "F32", {}),
            ([2, 2, 2, DIM], ["a", "b"], "F32", {}),
            ([2, DIM], ["a"], "F32", {}),
            ([2, DIM], ["a", ""], "F32", {}),
            ([2, DIM], ["a", "b"], "I8", {}),
            ([2, 4, DIM], ["a", "b"], "F32", {"vectors_per_concept": "2"}),
            ([2, DIM], ["a", "b"], "F32", {"requires_lora": "true"}),
        ]
        for shape, names, dtype, meta in cases:
            with self.subTest(shape=shape, names=names, dtype=dtype, meta=meta):
                write_header(self.path, shape, names, dtype, **meta)
                with self.assertRaises(ValueError):
                    read_table(self.path)
        self.path.write_bytes(b"not a table")
        with self.assertRaises(ValueError):
            read_table(self.path)

    def test_unknown_variant(self):
        write_header(self.path, [1, DIM], ["a"], model_variant="kromoss")
        self.assertEqual(read_table(self.path).variant, "")


@unittest.skipIf(torch is None, "torch and safetensors are needed")
class Vector(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.root = Path(self.dir.name)

    def tearDown(self):
        self.dir.cleanup()

    def save(self, name, weight, names, **meta):
        metadata = {"vocab_json": json.dumps({"version": 1, "artists": names}), **meta}
        save_file({"weight": weight}, str(self.root / name), metadata=metadata)

    def test_rows_in_order(self):
        weight = torch.arange(3 * 2 * DIM, dtype=torch.float32).reshape(3, 2, DIM)
        self.save("k2.safetensors", weight.to(torch.bfloat16), ["a", "b", "c"], vectors_per_concept="2")
        self.save("k1.safetensors", torch.ones(1, DIM), ["d"])
        tables = Tables(self.root)
        self.assertEqual(sorted(tables.refresh()), ["a", "b", "c", "d"])
        got = tables.vector("b")
        self.assertEqual(tuple(got.shape), (2, DIM))
        self.assertEqual(got.dtype, torch.float32)
        self.assertTrue(torch.equal(got, weight[1].to(torch.bfloat16).float()))
        self.assertTrue(torch.equal(tables.vector("d"), torch.ones(1, DIM)))

    def test_first_file_wins(self):
        self.save("1.safetensors", torch.zeros(1, DIM), ["Same_Name"])
        self.save("2.safetensors", torch.ones(1, DIM), ["same name"])
        tables = Tables(self.root)
        self.assertEqual(tables.refresh()["same name"].path.name, "1.safetensors")
        self.assertTrue(torch.equal(tables.vector("same name"), torch.zeros(1, DIM)))

    def test_rescan_after_replace(self):
        self.save("t.safetensors", torch.zeros(1, DIM), ["a"])
        tables = Tables(self.root)
        tables.refresh()
        self.assertTrue(torch.equal(tables.vector("a"), torch.zeros(1, DIM)))
        (self.root / "t.safetensors").unlink()
        self.save("t.safetensors", torch.ones(1, 3, DIM), ["a"])
        self.assertEqual(tables.refresh()["a"].vectors, 3)
        self.assertTrue(torch.equal(tables.vector("a"), torch.ones(3, DIM)))

    def test_non_finite(self):
        weight = torch.zeros(1, 2, DIM)
        weight[0, 1, 5] = float("nan")
        self.save("t.safetensors", weight, ["a"])
        tables = Tables(self.root)
        tables.refresh()
        with self.assertRaises(ValueError):
            tables.vector("a")


if __name__ == "__main__":
    unittest.main()
