"""Assemble figures/paper/CAPTIONS.md from the per-figure legends in captions/.

Each legend is copied verbatim, in figure order, minus its "Deck caption" line
(that one-liner is for the slideshow, not the paper).

    .venv/bin/python figures/paper/build_captions.py
"""
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
ORDER = ["fig1_overview", "fig2_pseudolabels", "fig3_validation", "fig4_students", "fig5_wholeslide",
         "fig6_review_loop", "fig7_rehearsal", "fig8_subtypes_zonation", "fig9_liverquant",
         "fig10_pathologist", "fig11_census",
         "figS1_nonliver", "figS2_teacher_versions", "figS3_student_errors"]
MAIN = sum(not n.startswith("figS") for n in ORDER)
WORDS = {13: "Thirteen", 14: "Fourteen", 15: "Fifteen", 16: "Sixteen"}

HEADER = f"""# Figure legends: steatosis paper, draft of {{date}}

{WORDS.get(len(ORDER), len(ORDER))} figures ({MAIN} main, {len(ORDER) - MAIN} supplementary), redrawn from the project's source data in one style. Each PNG has a matching PDF with live text, sized for print: 183 mm wide (double column), 6.5 to 7 pt type. Do not rescale them in the layout program.

Every Dice against a reference in Figs. 6, 7 and S3 is against a **model-reviewed consensus** (two Claude vision reads), **not ground truth**; those panels are the rehearsal. Fig. 10 is graded against the pathologist herself. Every other number needs no annotation: the CCl4 negative control, the R22-354 chow vs NASH diet contrast, and agreement with the teacher. Fat fractions are uncalibrated, so read them ordinally. Scope is macrovesicular fat only.

Each legend ends with its source files and the script that draws it (`figures/paper/make_<name>.py`). Remove those lines before submission.
"""


def legend(name: str) -> str:
    text = (HERE / "captions" / f"{name}.md").read_text()
    return re.sub(r"\n*\*\*Deck caption:\*\*.*$", "", text, flags=re.S).strip()


def main() -> None:
    import datetime
    out = HEADER.format(date=datetime.date.today().isoformat())
    out += "".join(f"\n\n---\n{legend(n)}" for n in ORDER) + "\n"
    (HERE / "CAPTIONS.md").write_text(out)
    print(f"wrote CAPTIONS.md: {len(ORDER)} legends")


if __name__ == "__main__":
    main()
