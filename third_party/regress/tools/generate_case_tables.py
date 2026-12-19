"""Regenerate the RegExp case tables from a Unicode Character Database directory.

Download CaseFolding.txt, UnicodeData.txt and SpecialCasing.txt from the same
versioned directory at https://www.unicode.org/Public/<version>/ucd/. Then run
`python3 third_party/regress/tools/generate_case_tables.py <ucd-directory>`.
Pass `--check` to verify the checked-in tables. See ../LICENSE-UNICODE for the
Unicode data license.
"""

import argparse
from pathlib import Path
import re
from string import ascii_letters, digits


def read_rows(path):
    for line in path.read_text(encoding="utf-8").splitlines():
        data = line.partition("#")[0].strip()
        if data:
            yield [field.strip() for field in data.split(";")]


def simple_case_folds(directory):
    return {
        int(source, 16): int(target, 16)
        for source, status, target, _ in read_rows(directory / "CaseFolding.txt")
        if status in ("C", "S")
    }


def default_uppercase(directory):
    uppercase = {
        int(fields[0], 16): int(fields[12], 16)
        for fields in read_rows(directory / "UnicodeData.txt")
        if fields[12]
    }
    for source, _, _, mapping, condition, *_ in read_rows(directory / "SpecialCasing.txt"):
        if condition:
            continue
        source = int(source, 16)
        targets = mapping.split()
        # An expansion or a mapping to self is an identity for Canonicalize.
        if len(targets) != 1 or int(targets[0], 16) == source:
            uppercase.pop(source, None)
        else:
            uppercase[source] = int(targets[0], 16)
    # Legacy ECMAScript receives BMP code units. Retain scalar folds for the
    # regress UTF-8 API, whose input is always decoded as code points.
    return {
        source: target
        for source, target in uppercase.items()
        if source >= 0x10000 or target < 0x10000
    }


def pack_ranges(mapping):
    pairs = sorted(mapping.items())
    index = 0
    while index < len(pairs):
        first, target = pairs[index]
        delta = target - first
        end = index + 1
        stride = 1
        if end < len(pairs):
            next_source, next_target = pairs[end]
            gap = next_source - first
            if next_target - next_source == delta and gap in (1, 2, 4, 8, 16):
                stride = gap
        last = first
        while end < len(pairs):
            source, target = pairs[end]
            if source - last != stride or target - source != delta or source - first >= 4096:
                break
            last = source
            end += 1
        yield first, last - first + 1, delta, stride
        index = end


def render_table(name, mapping):
    ranges = list(pack_ranges(mapping))
    rows = [f"pub(crate) const {name}: [FoldRange; {len(ranges)}] = ["]
    rows.extend(
        f"    FoldRange::from(0x{first:02X}, {length}, {delta}, {stride}),"
        for first, length, delta, stride in ranges
    )
    return "\n".join([*rows, "];"])


def render_extra_word_characters(folds):
    ascii_word = ascii_letters + digits + "_"
    start = "pub(crate) fn nonascii_folds_to_ascii_word_char(cp: u32) -> bool {\n    match cp {"
    arms = [
        f"        0x{source:04X} => true, // folds to {chr(target)!r}"
        for source, target in sorted(folds.items())
        if source >= 128 and target < 128 and chr(target) in ascii_word
    ]
    return "\n".join([start, *arms, "        _ => false,", "    }", "}"])


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("ucd_directory", type=Path)
    parser.add_argument("--check", action="store_true")
    config = parser.parse_args()

    directory = config.ucd_directory
    case_folding_header = (directory / "CaseFolding.txt").read_text(encoding="utf-8").splitlines()[0]
    special_casing_header = (directory / "SpecialCasing.txt").read_text(encoding="utf-8").splitlines()[0]
    version = re.fullmatch(r"# CaseFolding-(\d+\.\d+\.\d+)\.txt", case_folding_header)
    if not version or special_casing_header != f"# SpecialCasing-{version[1]}.txt":
        parser.error("CaseFolding.txt and SpecialCasing.txt must use the same version")

    path = Path(__file__).resolve().parents[1] / "src/unicodetables.rs"
    previous = updated = path.read_text(encoding="utf-8")
    mappings = {"FOLDS": simple_case_folds(directory), "TO_UPPERCASE": default_uppercase(directory)}
    for name, mapping in mappings.items():
        notice = f"// Unicode {version[1]}; see tools/generate_case_tables.py and LICENSE-UNICODE."
        declaration = rf"pub\(crate\) const {name}: \[FoldRange; \d+\] = \[.*?\n\];"
        table = rf"(?:// Unicode [^\n]+\n)?{declaration}"
        updated, count = re.subn(table, f"{notice}\n{render_table(name, mapping)}", updated, flags=re.S)
        if count != 1:
            parser.error(f"expected exactly one {name} table in {path}")

    extra_word_chars = r"pub\(crate\) fn nonascii_folds_to_ascii_word_char\(cp: u32\) -> bool \{.*?\n\}"
    updated, count = re.subn(extra_word_chars, render_extra_word_characters(mappings["FOLDS"]), updated, flags=re.S)
    if count != 1:
        parser.error(f"expected exactly one extra ASCII word character lookup in {path}")

    if config.check:
        if updated != previous:
            parser.error("checked-in case tables are stale")
    else:
        path.write_text(updated, encoding="utf-8")


if __name__ == "__main__":
    main()
