#!/usr/bin/env python3
"""
Split the raw SRD 5.2.1 markdown into per-section files matching
the structure expected by scripts/ingest.py.

Output files go to data/srd/ (replacing the 5.1 content).
Run from the project root:
    python scripts/split_srd52.py
"""

import re
from pathlib import Path

RAW_MD = Path("data/srd_52/srd_raw.md")
OUT_DIR = Path("data/srd_52/split")

# Top-level sections (line number → title), derived from grepping # **...** headers.
# We'll detect them dynamically and assign short filenames.
SECTION_MAP = {
    "Legal Information":  "00_Legal.md",
    "Playing the Game":   "01_Playing_the_Game.md",
    "Character Creation": "02_Character_Creation.md",
    "Classes":            "03_Classes.md",
    "Character Origins":  "04_Character_Origins.md",
    "Feats":              "05_Feats.md",
    "Equipment":          "06_Equipment.md",
    "Spells":             "07_Spells.md",
    "Rules Glossary":     "08_Rules_Glossary.md",
    "Gameplay Toolbox":   "09_Gameplay_Toolbox.md",
    "Magic Items":        "10_Magic_Items.md",
    "Monsters":           "11_Monsters_Rules.md",
    "Monsters A–Z":       "12_Monsters_AZ.md",
    "Animals":            "13_Animals.md",
}

# Within the Spells section, split each spell into its own file
# Within the Monsters A–Z section, split each monster into its own file
SPLIT_SPELLS    = True
SPLIT_MONSTERS  = True


def clean_title(title: str) -> str:
    """Strip bold/mark markdown from a header title."""
    return re.sub(r"[*_`~<>/]+", "", title).strip()


def safe_filename(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_\-]", "_", name).strip("_")


def split_by_h2(text: str, section_prefix: str, out_dir: Path) -> int:
    """Split text at ## headers and write one file per entry. Returns count."""
    chunks = re.split(r"(?=^## )", text, flags=re.MULTILINE)
    written = 0
    for chunk in chunks:
        chunk = chunk.strip()
        if not chunk:
            continue
        # Extract h2 title for filename
        m = re.match(r"^## (.+)", chunk)
        title = clean_title(m.group(1)) if m else "intro"
        fname = f"{section_prefix}_{safe_filename(title)[:60]}.md"
        (out_dir / fname).write_text(chunk + "\n", encoding="utf-8")
        written += 1
    return written


def split_by_h3_mark(text: str, section_prefix: str, out_dir: Path) -> int:
    """Split text at ### **<mark>Name</mark>** headers (used by Animals section).
    Returns count of files written."""
    chunks = re.split(r"(?=^### \*\*<mark>)", text, flags=re.MULTILINE)
    written = 0
    for chunk in chunks:
        chunk = chunk.strip()
        if not chunk:
            continue
        m = re.match(r"^### \*\*<mark>(.+?)</mark>\*\*", chunk)
        if not m:
            # Preamble before first animal — skip
            continue
        title = clean_title(m.group(1))
        fname = f"{section_prefix}_{safe_filename(title)[:60]}.md"
        (out_dir / fname).write_text(chunk + "\n", encoding="utf-8")
        written += 1
    return written


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    text = RAW_MD.read_text(encoding="utf-8")
    lines = text.splitlines(keepends=True)

    # Locate top-level (# **...**) section boundaries
    section_starts: list[tuple[int, str]] = []  # (line_index, title)
    for i, line in enumerate(lines):
        m = re.match(r"^# \*\*(.+?)\*\*", line)
        if m:
            title = m.group(1).strip()
            section_starts.append((i, title))

    # Also catch "# **Contents**" and "# **Index of Stat Blocks**" to skip them
    SKIP_SECTIONS = {"Contents", "Index of Stat Blocks"}

    total_files = 0
    for idx, (start_line, title) in enumerate(section_starts):
        end_line = section_starts[idx + 1][0] if idx + 1 < len(section_starts) else len(lines)
        section_text = "".join(lines[start_line:end_line])

        if title in SKIP_SECTIONS:
            print(f"  skip  {title!r}")
            continue

        fname = SECTION_MAP.get(title)
        if not fname:
            fname = f"XX_{safe_filename(title)[:50]}.md"
            print(f"  warn  unmapped section {title!r} → {fname}")

        # For spells and monsters, split further by ## header
        if title == "Spells" and SPLIT_SPELLS:
            spell_dir = OUT_DIR / "spells"
            spell_dir.mkdir(exist_ok=True)
            # Spells use ##### headers; extract from the "Spell Descriptions" subsection onward
            m = re.search(r"^## \*\*Spell Descriptions\*\*", section_text, re.MULTILINE)
            intro = section_text[:m.start()] if m else section_text
            spell_body = section_text[m.start():] if m else ""
            # Write intro (spellcasting rules)
            (spell_dir / "spell_00_intro.md").write_text(intro, encoding="utf-8")
            # Split individual spells at ##### headers
            spell_chunks = re.split(r"(?=^##### \*\*)", spell_body, flags=re.MULTILINE)
            n = 1  # intro file
            for chunk in spell_chunks:
                chunk = chunk.strip()
                if not chunk:
                    continue
                m2 = re.match(r"^##### \*\*(.+?)\*\*", chunk)
                if not m2:
                    # preamble before first spell
                    (spell_dir / "spell_00_descriptions_intro.md").write_text(chunk, encoding="utf-8")
                    n += 1
                    continue
                spell_name = clean_title(m2.group(1))
                fname = f"spell_{safe_filename(spell_name)[:60]}.md"
                (spell_dir / fname).write_text(chunk + "\n", encoding="utf-8")
                n += 1
            print(f"  split {title!r} → {n} spell files")
            total_files += n
        elif title == "Monsters A–Z" and SPLIT_MONSTERS:
            mon_dir = OUT_DIR / "monsters"
            mon_dir.mkdir(exist_ok=True)
            n = split_by_h2(section_text, "monster", mon_dir)
            print(f"  split {title!r} → {n} monster files")
            total_files += n
        elif title == "Animals" and SPLIT_MONSTERS:
            mon_dir = OUT_DIR / "monsters"
            mon_dir.mkdir(exist_ok=True)
            n = split_by_h3_mark(section_text, "animal", mon_dir)
            print(f"  split {title!r} → {n} animal files")
            total_files += n
        else:
            (OUT_DIR / fname).write_text(section_text, encoding="utf-8")
            print(f"  wrote {fname}  ({len(section_text):,} chars)")
            total_files += 1

    print(f"\nDone — {total_files} files in {OUT_DIR}")


if __name__ == "__main__":
    main()
