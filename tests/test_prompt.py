"""python -m unittest discover -s tests   (no WebUI needed)"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from lib_moss_artist.prompt import extract  # noqa: E402

NAMES = {"fyfnt", "ooo", "ruu (tksymkw)", "ruu", "stefan grosjean"}


class Extract(unittest.TestCase):
    def check(self, text, out, keys, weights=()):
        self.assertEqual(extract(text, NAMES), (out, list(keys), list(weights)))

    def test_positions(self):
        self.check("@fyfnt, 1girl, solo", "1girl, solo", ["fyfnt"])
        self.check("best quality, @fyfnt, 1girl", "best quality, 1girl", ["fyfnt"])
        self.check("1girl, solo, @fyfnt", "1girl, solo", ["fyfnt"])
        self.check("@fyfnt", "", ["fyfnt"])
        self.check("@fyfnt A girl stands by a window.", "A girl stands by a window.", ["fyfnt"])
        self.check("@FYFNT,1girl", "1girl", ["fyfnt"])

    def test_several(self):
        self.check("@ooo, @fyfnt, 1girl, @ooo", "1girl", ["ooo", "fyfnt"])
        self.check("@ooo @fyfnt, 1girl", "1girl", ["ooo", "fyfnt"])

    def test_names(self):
        self.check("@ruu (tksymkw), 1girl", "1girl", ["ruu (tksymkw)"])
        self.check(r"@ruu_\(tksymkw\), 1girl", "1girl", ["ruu (tksymkw)"])
        self.check("@ruu, 1girl", "1girl", ["ruu"])
        self.check("@stefan_grosjean, 1girl", "1girl", ["stefan grosjean"])

    def test_left_alone(self):
        for text in ("1girl, solo", "@fyfnt2, 1girl", "@fyfnt-b, 1girl", "@sakura shiori, 1girl", "mail a@ooo, 1girl", "@, 1girl"):
            self.check(text, text, [])
        self.check("@sakura shiori, @ooo, 1girl", "@sakura shiori, 1girl", ["ooo"])

    def test_weights(self):
        self.check("(@fyfnt:1.2), 1girl", "1girl", ["fyfnt"], ["1.2"])
        self.check("(@fyfnt), 1girl", "1girl", ["fyfnt"])
        self.check("((@ruu (tksymkw):1.0)), (red:1.2)", "(red:1.2)", ["ruu (tksymkw)"])

    def test_rest_is_untouched(self):
        self.check("(red dress:1.2), @ooo, [cat:dog:0.5]\nBREAK , x", "(red dress:1.2), [cat:dog:0.5]\nBREAK , x", ["ooo"])


if __name__ == "__main__":
    unittest.main()
