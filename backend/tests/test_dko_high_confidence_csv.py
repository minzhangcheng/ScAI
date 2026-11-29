"""High-confidence DKO DEG table: both methods, one direction, unique ids.

The Venn and the high-confidence CSV answer different questions. The Venn keeps
the original significant-set intersection, so a gene significant in both methods
but moving in opposite directions still appears there. The CSV is stricter:
finite, non-zero and same-sign effects from uniquely identified genes. These
tests run the actual R helper on a four-row synthetic table; no sequencing data
or DESeq2/edgeR fit is required.
"""

import csv
import shutil
import subprocess
from pathlib import Path

import pytest

HELPER = (
    Path(__file__).resolve().parents[2]
    / "demo"
    / "ZnT1-Ctr1-DKO"
    / "data-prepare"
    / "bulk-RNA-Seq"
    / "7.high_confidence.R"
)
RSCRIPT = shutil.which("Rscript")

pytestmark = pytest.mark.skipif(
    RSCRIPT is None or not HELPER.is_file(),
    reason="Rscript and the DKO high-confidence helper are required",
)

FIXTURE_BODY = r"""
deseq <- data.frame(
  gene_id = c("same_up", "same_down", "opposite", "deseq_only"),
  log2FoldChange = c(1.7, -1.9, 2.1, 1.1),
  padj = c(0.001, 0.002, 0.003, 0.004),
  baseMean = c(120, 90, 60, 30),
  stringsAsFactors = FALSE
)
edger <- data.frame(
  gene_id = c("same_up", "same_down", "opposite", "edger_only"),
  logFC = c(1.2, -2.4, -0.7, 1.5),
  FDR = c(0.011, 0.012, 0.013, 0.014),
  logCPM = c(5.0, 4.0, 3.0, 2.0),
  stringsAsFactors = FALSE
)
high_confidence <- dko_high_confidence_deg(deseq, edger)
write.csv(high_confidence, "high_confidence.csv", row.names = FALSE)
write.csv(
  data.frame(gene_id = dko_significant_intersection(deseq, edger)),
  "venn_intersection.csv",
  row.names = FALSE
)
cat("FIXTURE_OK\n")
"""


def _run_r(tmp_path, body):
    script = tmp_path / "fixture.R"
    script.write_text(
        f'source("{HELPER.as_posix()}")\n' + body,
        encoding="utf-8",
    )
    return subprocess.run(
        [RSCRIPT, str(script)],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        timeout=60,
    )


def _read_csv(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def test_high_confidence_csv_keeps_deseq2_columns_and_appends_edger(tmp_path):
    result = _run_r(tmp_path, FIXTURE_BODY)
    assert result.returncode == 0, result.stderr
    assert "FIXTURE_OK" in result.stdout

    rows = _read_csv(tmp_path / "high_confidence.csv")

    # same_up and same_down only: the opposite-direction gene and the genes
    # significant in only one method are not high confidence.
    assert [row["gene_id"] for row in rows] == ["same_up", "same_down"]
    assert list(rows[0].keys()) == [
        "gene_id",
        "log2FoldChange",
        "padj",
        "baseMean",
        "edgeR_log2FC",
        "edgeR_FDR",
    ]
    assert float(rows[0]["log2FoldChange"]) == pytest.approx(1.7)
    assert float(rows[0]["padj"]) == pytest.approx(0.001)
    assert float(rows[0]["baseMean"]) == pytest.approx(120)
    assert float(rows[0]["edgeR_log2FC"]) == pytest.approx(1.2)
    assert float(rows[0]["edgeR_FDR"]) == pytest.approx(0.011)
    assert float(rows[1]["log2FoldChange"]) == pytest.approx(-1.9)
    assert float(rows[1]["edgeR_log2FC"]) == pytest.approx(-2.4)
    assert float(rows[1]["edgeR_FDR"]) == pytest.approx(0.012)

    # The Venn still uses the original significant-set intersection, which
    # includes the opposite-direction gene but neither single-method gene.
    venn = _read_csv(tmp_path / "venn_intersection.csv")
    assert {row["gene_id"] for row in venn} == {
        "same_up", "same_down", "opposite",
    }


def test_nonfinite_and_zero_effects_are_not_high_confidence(tmp_path):
    body = r"""
deseq <- data.frame(
  gene_id = c("zero", "missing", "infinite", "kept"),
  log2FoldChange = c(0, NA, Inf, 1.4),
  padj = c(0.01, 0.01, 0.01, 0.01),
  stringsAsFactors = FALSE
)
edger <- data.frame(
  gene_id = c("zero", "missing", "infinite", "kept"),
  logFC = c(1, 1, 1, 1.1),
  FDR = c(0.01, 0.01, 0.01, 0.01),
  stringsAsFactors = FALSE
)
high_confidence <- dko_high_confidence_deg(deseq, edger)
stopifnot(identical(high_confidence$gene_id, "kept"))
cat("EFFECTS_OK\n")
"""
    result = _run_r(tmp_path, body)
    assert result.returncode == 0, result.stderr
    assert "EFFECTS_OK" in result.stdout


def test_factor_effects_are_coerced_from_labels_not_integer_levels(tmp_path):
    """A factor's level order must not be mistaken for an effect sign."""
    body = r"""
deseq <- data.frame(
  gene_id = c("flip_up", "flip_down"),
  log2FoldChange = factor(c("1.5", "-2.0"), levels = c("-2.0", "1.5")),
  padj = c(0.01, 0.02),
  stringsAsFactors = FALSE
)
edger <- data.frame(
  gene_id = c("flip_up", "flip_down"),
  logFC = c(-1.2, 2.3),
  FDR = c(0.01, 0.02),
  stringsAsFactors = FALSE
)
high_confidence <- dko_high_confidence_deg(deseq, edger)
stopifnot(nrow(high_confidence) == 0)
cat("FACTOR_OK\n")
"""
    result = _run_r(tmp_path, body)
    assert result.returncode == 0, result.stderr
    assert "FACTOR_OK" in result.stdout


@pytest.mark.parametrize("duplicate_in", ["deseq", "edger"])
def test_duplicate_gene_id_is_a_data_error(tmp_path, duplicate_in):
    if duplicate_in == "deseq":
        body = r"""
deseq <- data.frame(
  gene_id = c("dup", "dup", "ok"),
  log2FoldChange = c(1, 2, 3),
  padj = c(0.01, 0.02, 0.03),
  stringsAsFactors = FALSE
)
edger <- data.frame(
  gene_id = c("dup", "ok"),
  logFC = c(1, 2),
  FDR = c(0.01, 0.02),
  stringsAsFactors = FALSE
)
dko_high_confidence_deg(deseq, edger)
"""
    else:
        body = r"""
deseq <- data.frame(
  gene_id = c("dup", "ok"),
  log2FoldChange = c(1, 2),
  padj = c(0.01, 0.02),
  stringsAsFactors = FALSE
)
edger <- data.frame(
  gene_id = c("dup", "dup", "ok"),
  logFC = c(1, 2, 3),
  FDR = c(0.01, 0.02, 0.03),
  stringsAsFactors = FALSE
)
dko_high_confidence_deg(deseq, edger)
"""
    result = _run_r(tmp_path, body)
    assert result.returncode != 0
    assert "duplicate gene_id" in (result.stdout + result.stderr)


def test_both_tables_must_be_oriented_dko_vs_wt(tmp_path):
    body = r"""
deseq <- data.frame(
  gene_id = c("g1"),
  log2FoldChange = c(1),
  padj = c(0.01),
  stringsAsFactors = FALSE
)
edger <- data.frame(
  gene_id = c("g1"),
  logFC = c(1),
  FDR = c(0.01),
  stringsAsFactors = FALSE
)
dko_high_confidence_deg(deseq, edger, deseq_direction = "WT_vs_DKO")
"""
    result = _run_r(tmp_path, body)
    assert result.returncode != 0
    assert "DKO_vs_WT" in (result.stdout + result.stderr)


def test_actual_fitted_contrast_and_loaded_file_contract_are_checked(tmp_path):
    """Repeating one constant is not evidence; check what was fitted/loaded."""
    body = r"""
deseq <- data.frame(
  gene_id = c("g1"),
  log2FoldChange = c(1),
  padj = c(0.01),
  stringsAsFactors = FALSE
)
edger <- data.frame(
  gene_id = c("g1"),
  logFC = c(1),
  FDR = c(0.01),
  stringsAsFactors = FALSE
)
message_for <- function(expr) {
  tryCatch({ force(expr); NULL }, error = function(e) conditionMessage(e))
}

# Correct evidence produces the high-confidence row.
ok <- dko_high_confidence_deg(
  deseq, edger,
  deseq_coefficient = "condition_DKO_vs_WT",
  edger_file = "DKO_vs_WT_significant_DEG.csv"
)
stopifnot(identical(ok$gene_id, "g1"))

# A fitted coefficient naming the opposite numerator is rejected.
coef_error <- message_for(dko_high_confidence_deg(
  deseq, edger,
  deseq_coefficient = "condition_WT_vs_DKO",
  deseq_contrast = c("condition", "DKO", "WT"),
  edger_file = "DKO_vs_WT_significant_DEG.csv"
))
stopifnot(!is.null(coef_error), grepl("DESeq2 orientation", coef_error))

# The fallback contrast is checked too.
contrast_error <- message_for(dko_high_confidence_deg(
  deseq, edger,
  deseq_contrast = c("condition", "WT", "DKO"),
  edger_file = "DKO_vs_WT_significant_DEG.csv"
))
stopifnot(!is.null(contrast_error), grepl("DESeq2 orientation", contrast_error))

# The loaded edgeR file must be the significant table 6.edgr.R writes.
file_error <- message_for(dko_high_confidence_deg(
  deseq, edger,
  deseq_coefficient = "condition_DKO_vs_WT",
  edger_file = "WT_vs_DKO_significant_DEG.csv"
))
stopifnot(!is.null(file_error), grepl("edgeR significant table", file_error))

cat("ORIENTATION_EVIDENCE_OK\n")
"""
    result = _run_r(tmp_path, body)
    assert result.returncode == 0, result.stderr
    assert "ORIENTATION_EVIDENCE_OK" in result.stdout
