"""Made-up names for generated countries, states, cities and regions (seeded, so repeatable)."""
from __future__ import annotations

import numpy as np

_ONSETS = ("b", "br", "c", "d", "dr", "f", "g", "gr", "h", "k", "kr", "l", "m", "n", "p", "r", "s", "st",
           "t", "tr", "v", "z", "th", "sh", "ar", "el", "or", "al", "")
_VOWELS = ("a", "e", "i", "o", "u", "ae", "ia", "ou", "ei", "y")
_CODAS = ("", "", "n", "r", "s", "l", "th", "nd", "rk", "st", "m", "x")
_COUNTRY_ENDS = ("ia", "a", "land", "or", "istan", "ania", "ar", "en", "is", "ovia")
_PLACE_ENDS = ("", "", "burg", "grad", "ford", "polis", "heim", "ton", "mar", "ost", "vik")
RESERVED_TAGS = {"NOT", "AND", "ALL", "ANY", "NUL", "CON", "PRN", "AUX"}


class NameMaker:
    def __init__(self, seed: int) -> None:
        self.rng = np.random.default_rng(seed)
        self.used: set[str] = set()

    def _pick(self, items) -> str:
        return items[int(self.rng.integers(len(items)))]

    def _root(self, syllables: int) -> str:
        return "".join(self._pick(_ONSETS) + self._pick(_VOWELS) + self._pick(_CODAS) for _ in range(syllables))

    def _unique(self, make, longest: int = 12) -> str:
        for _ in range(200):
            name = make()
            if 3 <= len(name) <= longest and name not in self.used:
                self.used.add(name)
                return name
        name = make() + str(len(self.used))
        self.used.add(name)
        return name

    def country(self) -> str:
        return self._unique(lambda: (self._root(int(self.rng.integers(1, 3))).rstrip("aeiouy") + self._pick(_COUNTRY_ENDS)).capitalize(), 11)

    def place(self) -> str:
        return self._unique(lambda: (self._root(int(self.rng.integers(1, 3))) + self._pick(_PLACE_ENDS)).capitalize())


def make_tags(names: list[str]) -> list[str]:
    """A unique 3-letter tag per country, from its name where possible (Varosia -> VAR)."""
    used: set[str] = set(RESERVED_TAGS)
    tags = []
    for i, name in enumerate(names):
        letters = [c for c in name.upper() if "A" <= c <= "Z"] or ["X"]
        candidates = ["".join(letters[:3]).ljust(3, "X")]
        candidates += [letters[0] + a + b for a in letters[1:] for b in letters[2:]]
        candidates += [letters[0] + chr(65 + (i // 26) % 26) + chr(65 + i % 26)]
        candidates += ["Z" + chr(65 + (k // 26) % 26) + chr(65 + k % 26) for k in range(676)]
        tag = next(c for c in candidates if len(c) == 3 and c not in used)
        used.add(tag)
        tags.append(tag)
    return tags
