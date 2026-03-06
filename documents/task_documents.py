"""Tasks for compiling the paper and presentation(s)."""

import shutil
import subprocess
import sys
from pathlib import Path

import pytask

from religiosity_and_trust.config import DOCUMENTS, ROOT

for fmt, produces in {
    "pdf": ROOT / "paper.pdf",
    "html": ROOT / "_build" / "html" / "index.html",
}.items():

    @pytask.task(id=f"paper-{fmt}")
    def task_compile_paper(
        paper_md: Path = DOCUMENTS / "paper.md",
        myst_yml: Path = ROOT / "myst.yml",
        refs: Path = DOCUMENTS / "refs.bib",
        figure_actively: Path = DOCUMENTS / "public" / "actively_religious_coef_ci.png",
        figure_currently: Path = DOCUMENTS
        / "public"
        / "currently_religious_coef_ci.png",
        figure_rf: Path = DOCUMENTS / "public" / "feature_importance_trust_most.png",
        table_ols: Path = DOCUMENTS / "tables" / "ols_results.html",
        table_logit: Path = DOCUMENTS / "tables" / "logit_result.html",
        produces: Path = produces,
    ) -> None:
        fmt = produces.suffix.lstrip(".")
        subprocess.run(
            ("jupyter", "book", "build", f"--{fmt}"),
            check=True,
            cwd=ROOT.absolute(),
        )
        if fmt == "pdf":
            build_pdf = ROOT / "_build" / "exports" / "paper.pdf"
            shutil.copy(build_pdf, produces)
