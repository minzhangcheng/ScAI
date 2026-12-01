# Build the high-confidence DEG table and the original-set Venn intersection
# shared by DESeq2 and edgeR.
#
# Both inputs are significant-gene tables oriented DKO vs WT. A gene is
# high-confidence only when each method's effect is finite and non-zero and the
# two effects have the same sign. A repeated gene_id within either method means
# the upstream table was produced by a duplicate-key join, so the comparison
# itself is invalid and is treated as a data error.
#
# Base R only, so this can be exercised on a small fixture without loading
# DESeq2/edgeR or re-running the sequencing analysis.

# Orientation evidence comes from the objects the production scripts actually
# fit and load, not from two copies of the same label:
#   * 7.deseq2.R fits `condition` with levels c("WT", "DKO"), so the only
#     DKO-vs-WT coefficient is `condition_DKO_vs_WT`; its fallback is the
#     explicit contrast c("condition", "DKO", "WT").
#   * 6.edgr.R fits `makeContrasts(DKO - WT, levels = design)` and writes the
#     only significant edgeR table used here, `DKO_vs_WT_significant_DEG.csv`.
# Passing those actual objects (or that loaded path) lets the helper reject a
# silently reoriented input. The label-only check below remains for synthetic
# fixtures that do not fit a model.
EXPECTED_DESEQ2_COEFFICIENT <- "condition_DKO_vs_WT"
EXPECTED_DESEQ2_CONTRAST <- c("condition", "DKO", "WT")
EXPECTED_EDGER_SIGNIFICANT_FILE <- "DKO_vs_WT_significant_DEG.csv"

validate_deseq2_orientation <- function(coefficient = NULL, contrast = NULL) {
  if (!is.null(coefficient)) {
    if (length(coefficient) != 1L || is.na(coefficient) ||
        !identical(unname(as.character(coefficient)),
                   EXPECTED_DESEQ2_COEFFICIENT)) {
      stop(sprintf(
        "DESeq2 orientation is not DKO vs WT: the fitted coefficient was %s, expected %s",
        paste(as.character(coefficient), collapse = ", "),
        EXPECTED_DESEQ2_COEFFICIENT
      ), call. = FALSE)
    }
    return(invisible(TRUE))
  }
  if (!is.null(contrast)) {
    if (length(contrast) != 3L || anyNA(contrast) ||
        !identical(unname(as.character(contrast)), EXPECTED_DESEQ2_CONTRAST)) {
      stop(sprintf(
        "DESeq2 orientation is not DKO vs WT: the contrast used must be %s; got %s",
        paste(EXPECTED_DESEQ2_CONTRAST, collapse = " / "),
        paste(as.character(contrast), collapse = " / ")
      ), call. = FALSE)
    }
    return(invisible(TRUE))
  }
  stop(
    "DESeq2 orientation was not supplied; cannot confirm DKO vs WT",
    call. = FALSE
  )
}

validate_edger_orientation <- function(file = NULL) {
  if (is.null(file) || length(file) != 1L || is.na(file) ||
      !nzchar(as.character(file))) {
    stop(
      "edgeR significant-table path was not supplied; cannot confirm DKO vs WT",
      call. = FALSE
    )
  }
  actual <- basename(as.character(file))
  if (!identical(actual, EXPECTED_EDGER_SIGNIFICANT_FILE)) {
    stop(sprintf(
      paste0(
        "edgeR significant table %s is not the DKO vs WT table written by ",
        "6.edgr.R (%s); refusing an unverified direction"
      ),
      actual, EXPECTED_EDGER_SIGNIFICANT_FILE
    ), call. = FALSE)
  }
  invisible(TRUE)
}

validate_deg_direction <- function(deseq_direction, edger_direction) {
  expected <- "DKO_vs_WT"
  deseq_direction <- as.character(deseq_direction)
  edger_direction <- as.character(edger_direction)
  # Labels for the error message even when the caller supplied no direction at
  # all; sprintf() with a zero-length argument would otherwise lose the only
  # clue about what the function expects.
  deseq_label <- if (length(deseq_direction) == 1L) deseq_direction else "<missing>"
  edger_label <- if (length(edger_direction) == 1L) edger_direction else "<missing>"
  if (length(deseq_direction) != 1L || length(edger_direction) != 1L ||
      is.na(deseq_direction) || is.na(edger_direction) ||
      deseq_direction != expected || edger_direction != expected) {
    stop(sprintf(
      paste0(
        "both differential tables must be oriented %s (DKO vs WT); ",
        "got DESeq2=%s and edgeR=%s"
      ),
      expected, deseq_label, edger_label
    ), call. = FALSE)
  }
  invisible(TRUE)
}

# Numeric effects arrive as numeric columns from read_csv, but a fixed fixture
# may supply a factor. as.numeric() on a factor returns its integer level codes
# (arbitrary level order), so convert labels first; leave true numeric columns
# untouched rather than round-tripping them through as.character().
.coerce_effect_numeric <- function(values) {
  if (is.factor(values)) {
    values <- as.character(values)
  }
  suppressWarnings(as.numeric(values))
}

# The Venn keeps the ORIGINAL significant sets. A gene significant in both
# methods but moving in opposite directions belongs in the intersection; the
# same-sign filter applies only to the high-confidence CSV.
dko_significant_intersection <- function(sig_deseq2, sig_edger,
                                         deseq_id_col = "gene_id",
                                         edger_id_col = "gene_id") {
  deseq_ids <- as.character(sig_deseq2[[deseq_id_col]])
  edger_ids <- as.character(sig_edger[[edger_id_col]])
  intersect(edger_ids, deseq_ids)
}

dko_high_confidence_deg <- function(sig_deseq2, sig_edger,
                                    deseq_lfc_col = "log2FoldChange",
                                    deseq_fdr_col = "padj",
                                    edger_lfc_col = "logFC",
                                    edger_fdr_col = "FDR",
                                    deseq_direction = "DKO_vs_WT",
                                    edger_direction = "DKO_vs_WT",
                                    deseq_coefficient = NULL,
                                    deseq_contrast = NULL,
                                    edger_file = NULL) {
  validate_deg_direction(deseq_direction, edger_direction)
  # Production calls pass the coefficient/contrast actually fitted and the
  # edgeR file actually loaded. Check those, not just the labels above.
  if (!is.null(deseq_coefficient) || !is.null(deseq_contrast)) {
    validate_deseq2_orientation(deseq_coefficient, deseq_contrast)
  }
  if (!is.null(edger_file)) {
    validate_edger_orientation(edger_file)
  }

  required_deseq <- c("gene_id", deseq_lfc_col, deseq_fdr_col)
  required_edger <- c("gene_id", edger_lfc_col, edger_fdr_col)
  missing_deseq <- setdiff(required_deseq, names(sig_deseq2))
  missing_edger <- setdiff(required_edger, names(sig_edger))
  if (length(missing_deseq) > 0L) {
    stop(sprintf(
      "DESeq2 significant table is missing column(s): %s",
      paste(missing_deseq, collapse = ", ")
    ), call. = FALSE)
  }
  if (length(missing_edger) > 0L) {
    stop(sprintf(
      "edgeR significant table is missing column(s): %s",
      paste(missing_edger, collapse = ", ")
    ), call. = FALSE)
  }

  deseq_ids <- as.character(sig_deseq2$gene_id)
  edger_ids <- as.character(sig_edger$gene_id)
  if (anyNA(deseq_ids) || any(!nzchar(deseq_ids))) {
    stop("DESeq2 significant table contains an empty gene_id", call. = FALSE)
  }
  if (anyNA(edger_ids) || any(!nzchar(edger_ids))) {
    stop("edgeR significant table contains an empty gene_id", call. = FALSE)
  }
  duplicate_deseq <- unique(deseq_ids[duplicated(deseq_ids)])
  if (length(duplicate_deseq) > 0L) {
    stop(sprintf(
      "duplicate gene_id in DESeq2 significant table: %s",
      paste(duplicate_deseq, collapse = ", ")
    ), call. = FALSE)
  }
  duplicate_edger <- unique(edger_ids[duplicated(edger_ids)])
  if (length(duplicate_edger) > 0L) {
    stop(sprintf(
      "duplicate gene_id in edgeR significant table: %s",
      paste(duplicate_edger, collapse = ", ")
    ), call. = FALSE)
  }

  deseq_effect <- .coerce_effect_numeric(sig_deseq2[[deseq_lfc_col]])
  edger_effect_all <- .coerce_effect_numeric(sig_edger[[edger_lfc_col]])
  edger_fdr_all <- .coerce_effect_numeric(sig_edger[[edger_fdr_col]])

  match_index <- match(deseq_ids, edger_ids)
  edger_effect <- rep(NA_real_, length(deseq_ids))
  edger_fdr <- rep(NA_real_, length(deseq_ids))
  matched <- !is.na(match_index)
  edger_effect[matched] <- edger_effect_all[match_index[matched]]
  edger_fdr[matched] <- edger_fdr_all[match_index[matched]]

  keep <- matched &
    is.finite(deseq_effect) & is.finite(edger_effect) &
    deseq_effect != 0 & edger_effect != 0 &
    sign(deseq_effect) == sign(edger_effect)

  # Keep the DESeq2 table exactly as supplied and append the edgeR columns.
  out <- sig_deseq2[keep, , drop = FALSE]
  out$edgeR_log2FC <- edger_effect[keep]
  out$edgeR_FDR <- edger_fdr[keep]
  rownames(out) <- NULL
  out
}
