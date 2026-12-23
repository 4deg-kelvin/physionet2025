"""Write paper/main_standalone.tex: main.tex with every \\input inlined.

Figures are named as in the Overleaf bundle (figures_fig_X.pdf), so the file compiles
inside an unpacked bundle from make_overleaf_zip.sh.  Run after build.sh:

    python paper/make_standalone.py
"""
import re
from pathlib import Path

PAPER = Path(__file__).resolve().parent


def inline(match: "re.Match[str]") -> str:
    name = match.group(1)
    body = (PAPER / f"{name}.tex").read_text().rstrip("\n")
    # The end marker is a comment on its own line, so a following "}" is not commented out.
    return f"% ---- inlined from {name} ----\n{body}\n% ---- end {name} ----\n"


def main() -> None:
    text = re.sub(r"\\input\{([^}]+)\}", inline, (PAPER / "main.tex").read_text())
    text = text.replace("{figures/fig_", "{figures_fig_")
    (PAPER / "main_standalone.tex").write_text(text)


if __name__ == "__main__":
    main()
