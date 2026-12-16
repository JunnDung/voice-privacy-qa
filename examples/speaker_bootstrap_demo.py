"""Generate a synthetic metadata-only example, not a listening experiment."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def opaque_fixture_code(prefix: str, n: int) -> str:
    letters = "".join(chr(97 + (n // 26**position) % 26) for position in range(4))
    return prefix + letters + "fixture"


def prepare(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=False)
    key = {"schema": "vpqa.blind-key.1", "evidence": "synthetic_practice", "clips": []}
    a = {"schema": "vpqa.blind-answers.1", "answers": []}
    b = {"schema": "vpqa.blind-answers.1", "answers": []}
    for speaker in range(20):
        for clip, count in enumerate((3, 2)):
            idx = 2 * speaker + clip
            ranges = [[20 * i, 20 * i + 9] for i in range(count)]
            ac, bc = opaque_fixture_code("a", idx), opaque_fixture_code("b", idx)
            key["clips"].append({
                "a_code": ac, "b_code": bc, "rate": 100, "frames": 200,
                "digit_spans": ranges, "ordinary_spans": [],
                "speaker_cluster": f"fixture_group_{speaker:02d}",
            })
            # Entire speaker clusters are deliberately all-hit or all-miss.
            reported = [{"kind": "digit", "time": (lo + 1) / 100}
                        for lo, _ in ranges] if speaker < 10 else []
            a["answers"].append({"clip": ac, "complete": True, "events": reported})
            b["answers"].append({"clip": bc, "complete": True, "events": reported if clip == 0 else []})
    for name, value in (("key.json", key), ("answers-a.json", a), ("answers-b.json", b)):
        with (directory / name).open("x", encoding="utf-8") as out:
            json.dump(value, out, indent=2)
            out.write("\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare(args.output)


if __name__ == "__main__":
    main()
