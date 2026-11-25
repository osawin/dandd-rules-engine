"""
Splits SRD markdown into semantically meaningful chunks for embedding.
Preserves section headers so retrieved chunks are self-contained.
"""

import re
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Chunk:
    id: str
    text: str
    section: str          # e.g. "Spells > Fireball"
    category: str         # e.g. "spell", "monster", "rule", "condition", "item"
    metadata: dict


_CATEGORY_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("spell",     re.compile(r"^#{1,3}\s+.*(spell|cantrip)", re.I | re.M)),
    ("monster",   re.compile(r"^#{1,3}\s+.*(monster|creature|beast|undead|dragon)", re.I | re.M)),
    ("condition", re.compile(r"^#{1,3}\s+conditions?", re.I | re.M)),
    ("class",     re.compile(r"^#{1,3}\s+(barbarian|bard|cleric|druid|fighter|monk|paladin|ranger|rogue|sorcerer|warlock|wizard)", re.I | re.M)),
    ("item",      re.compile(r"^#{1,3}\s+.*(magic item|weapon|armor|equipment)", re.I | re.M)),
    ("rule",      re.compile(r"^#{1,3}\s+.*(rule|action|combat|ability|skill|saving throw)", re.I | re.M)),
]


def _infer_category(section: str, text: str) -> str:
    for cat, pat in _CATEGORY_PATTERNS:
        if pat.search(section) or pat.search(text[:200]):
            return cat
    return "rule"


def _split_by_headers(md: str, max_tokens: int = 600) -> list[tuple[str, str]]:
    """Returns (header_path, content) pairs split at h1-h4 boundaries."""
    lines = md.splitlines()
    sections: list[tuple[str, list[str]]] = []
    current_headers: list[str] = [""]
    current_lines: list[str] = []

    for line in lines:
        m = re.match(r"^(#{1,5})\s+(.+)", line)
        if m:
            if current_lines:
                sections.append((" > ".join(h for h in current_headers if h), "\n".join(current_lines)))
            level = len(m.group(1))
            title = m.group(2).strip()
            current_headers = current_headers[:level - 1] + [title]
            current_lines = [line]
        else:
            current_lines.append(line)

    if current_lines:
        sections.append((" > ".join(h for h in current_headers if h), "\n".join(current_lines)))

    return sections


# Subdirectory names that unambiguously identify a category
_DIR_CATEGORY: dict[str, str] = {
    "spells":   "spell",
    "monsters": "monster",
}

# Files from these subdirs are kept as a single chunk — each file is already
# one entity (one spell or one monster) so splitting by sub-header would
# scatter AC/HP/traits/actions across separate embeddings, hurting retrieval.
_KEEP_WHOLE: set[str] = {"spells", "monsters"}


def _cr_to_float(cr_str: str) -> float:
    if "/" in cr_str:
        num, den = cr_str.split("/")
        return int(num) / int(den)
    return float(cr_str)


_DAMAGE_TYPES = {
    "acid", "bludgeoning", "cold", "fire", "force", "lightning", "necrotic",
    "piercing", "poison", "psychic", "radiant", "slashing", "thunder",
}


def _extract_monster_metadata(text: str) -> dict:
    """Parse structured fields out of a monster stat block for metadata filtering."""
    extra: dict = {}

    # Immunities line may contain damage types, conditions, or both.
    # Split by ";" first (some entries separate damage from conditions with ";"),
    # then classify each token against the known damage type list.
    m = re.search(r"\*\*Immunities\*\*\s+([^\n*]+)", text)
    if m:
        raw = m.group(1).strip()
        damage_imm, cond_imm = [], []
        for token in re.split(r"[,;]", raw):
            token = token.strip().lower()
            if not token:
                continue
            if token in _DAMAGE_TYPES:
                damage_imm.append(token)
            else:
                cond_imm.append(token)
        if damage_imm:
            extra["immune_to"] = ", ".join(damage_imm)
        if cond_imm:
            extra["condition_immune_to"] = ", ".join(cond_imm)

    # Resistances
    m = re.search(r"\*\*Resistances\*\*\s+([^\n*]+)", text)
    if m:
        extra["resistant_to"] = m.group(1).strip().lower()

    # Vulnerabilities
    m = re.search(r"\*\*Vulnerabilities\*\*\s+([^\n*]+)", text)
    if m:
        extra["vulnerable_to"] = m.group(1).strip().lower()

    # CR — store as string and as float for range queries
    m = re.search(r"\*\*CR\*\*\s+([\d/]+)", text)
    if m:
        extra["cr"] = m.group(1)
        try:
            extra["cr_num"] = _cr_to_float(m.group(1))
        except (ValueError, ZeroDivisionError):
            pass

    # Size and type from "_Large Elemental, Neutral_"
    m = re.search(r"_(Tiny|Small|Medium|Large|Huge|Gargantuan)\s+(\w+),", text)
    if m:
        extra["size"] = m.group(1).lower()
        extra["monster_type"] = m.group(2).lower()

    # Legendary
    if "Legendary Actions" in text or "Legendary Resistance" in text:
        extra["legendary"] = "true"

    # Spellcasting
    if "Spellcasting" in text:
        extra["has_spellcasting"] = "true"

    return extra


def chunk_markdown(path: Path, source_name: str) -> list[Chunk]:
    md = path.read_text(encoding="utf-8")

    dir_cat = _DIR_CATEGORY.get(path.parent.name)

    if path.parent.name in _KEEP_WHOLE:
        text = md.strip()
        if len(text) < 30:
            return []
        # Use the first header line as the section label
        first_header = next((l.strip() for l in md.splitlines() if l.startswith("#")), source_name)
        section = re.sub(r"^#+\s*", "", first_header).strip()
        extra_meta = _extract_monster_metadata(text) if dir_cat == "monster" else {}
        return [Chunk(
            id=f"{source_name}::0::{section[:60].replace(' ', '_')}",
            text=text,
            section=section,
            category=dir_cat,
            metadata={"source": source_name, "section": section, "category": dir_cat, **extra_meta},
        )]

    sections = _split_by_headers(md)
    chunks: list[Chunk] = []
    for idx, (section, text) in enumerate(sections):
        text = text.strip()
        if len(text) < 30:
            continue
        cat = dir_cat or _infer_category(section, text)
        chunk_id = f"{source_name}::{idx}::{section[:60].replace(' ', '_')}"
        chunks.append(Chunk(
            id=chunk_id,
            text=text,
            section=section,
            category=cat,
            metadata={"source": source_name, "section": section, "category": cat},
        ))

    return chunks
