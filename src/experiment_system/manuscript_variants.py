from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
PAPER_DIR = ROOT / "paper"

DEFAULT_VARIANT = "jrs"


@dataclass(frozen=True)
class ManuscriptVariantConfig:
    name: str
    manuscript_tex: Path
    supplementary_tex: Path
    references_bib: Path
    cover_letter: Path
    submission_dir: Path
    support_files: tuple[Path, ...]
    anonymize_main: bool = False


def get_variant_config(name: str) -> ManuscriptVariantConfig:
    normalized = name.lower()
    if normalized == "jrs":
        base = PAPER_DIR / "jrs"
        return ManuscriptVariantConfig(
            name="jrs",
            manuscript_tex=base / "main.tex",
            supplementary_tex=base / "supplementary_materials.tex",
            references_bib=base / "references.bib",
            cover_letter=base / "cover_letter.md",
            submission_dir=base / "submission",
            support_files=(
                base / "references.bib",
                base / "cover_letter.md",
                base / "supplementary_materials_body.tex",
            ),
            anonymize_main=False,
        )
    if normalized == "elsevier":
        base = PAPER_DIR / "elsevier"
        return ManuscriptVariantConfig(
            name="elsevier",
            manuscript_tex=base / "main.tex",
            supplementary_tex=base / "supplementary_reproducibility.tex",
            references_bib=base / "references.bib",
            cover_letter=base / "cover_letter.md",
            submission_dir=base / "submission",
            support_files=(
                base / "references.bib",
                base / "cover_letter.md",
                base / "highlights.txt",
                base / "elsarticle.cls",
                base / "elsarticle-harv.bst",
            ),
            anonymize_main=True,
        )
    raise ValueError(f"Unsupported manuscript variant: {name}")


ACTIVE_MANUSCRIPT_TEX = get_variant_config(DEFAULT_VARIANT).manuscript_tex
ACTIVE_SUPPLEMENTARY_TEX = get_variant_config(DEFAULT_VARIANT).supplementary_tex
ACTIVE_REFERENCES_BIB = get_variant_config(DEFAULT_VARIANT).references_bib
ACTIVE_COVER_LETTER = get_variant_config(DEFAULT_VARIANT).cover_letter
