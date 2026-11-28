"""Compute marker overlaps and whole-family ORA in the analysis kernel.

The host injects this module's source. A ranking with its recorded tested
universe supports inference. Other marker lists retain descriptive overlaps.
"""
import json
import numpy as np
import pandas as pd
import scanpy as sc
from scipy.stats import hypergeom
from statsmodels.stats.multitest import multipletests


ORA_METHOD_VERSION = "hypergeom_bh_v1"
ORA_EVIDENCE_TYPE = "ora"
DESCRIPTIVE_EVIDENCE_TYPE = "descriptive_overlap"
FROZEN_BACKGROUND_KEY = "scai_rank_background_v1"


def _normalize_symbol(value):
    """One canonical gene symbol: no surrounding space, uppercase."""
    if value is None:
        return ""
    if isinstance(value, (bytes, np.bytes_)):
        try:
            value = value.decode()
        except Exception:
            return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        # Container-like values have no scalar missing-value answer.
        pass
    return str(value).strip().upper()


def _normalize_symbols(values):
    """Normalize, drop empties, and de-duplicate while preserving order."""
    normalized = []
    seen = set()
    for value in values:
        symbol = _normalize_symbol(value)
        if not symbol or symbol in seen:
            continue
        seen.add(symbol)
        normalized.append(symbol)
    return normalized


def _rank_background(adata, rank_key):
    """Return the ranking's actual gene axis, mask and inspected set.

    ``None`` means U cannot be restored; callers then emit descriptive
    overlaps only.  A frozen record written at ranking time wins over
    re-deriving anything from the current object.
    """
    entry = getattr(adata, "uns", {}).get(rank_key)
    if not isinstance(entry, dict):
        return None

    frozen = entry.get(FROZEN_BACKGROUND_KEY)
    if isinstance(frozen, dict):
        symbols = frozen.get("universe")
        if isinstance(symbols, (list, tuple, set, np.ndarray)):
            universe = set(_normalize_symbols(list(symbols)))
            if universe:
                return {
                    "universe": universe,
                    "background_source": str(
                        frozen.get("background_source")
                        or frozen.get("axis_source")
                        or ("adata.raw.var_names"
                            if (frozen.get("gene_axis") or frozen.get("axis"))
                            == "raw"
                            else "adata.var_names")
                    ),
                    "background_size": len(universe),
                    "mask_source": str(frozen.get("mask_source") or "unknown"),
                    "matrix_source": str(frozen.get("matrix_source") or "unknown"),
                    "gene_axis": str(
                        frozen.get("gene_axis")
                        or frozen.get("axis")
                        or ("raw" if frozen.get("use_raw") else "var")
                    ),
                }

    # Native Scanpy params and a possibly truncated names array do not
    # identify every gene in the historical test universe.
    return None


def _collapse_synonymous(hits):
    """Merge hits that fired on exactly the same genes into one entry.

    The marker databases carry many near-synonymous cell types, and they all
    score identically on a shared overlap. On a real mouse-liver cluster,
    "Brush cell", "Early enterocyte precursor cell" and "Goblet cell" each hit
    the same two Cyp genes with the same p-value and filled all of top_k --
    pushing out Hepatocytes, which was the answer. Collapsing by overlap keeps
    the alternatives visible while spending one slot on them.
    """
    grouped = {}
    order = []
    for hit in hits:
        key = tuple(hit["overlap"])
        if key not in grouped:
            grouped[key] = []
            order.append(key)
        grouped[key].append(hit)

    merged = []
    for key in order:
        candidates = grouped[key]
        if len(candidates) == 1:
            best = candidates[0]
        else:
            best = min(candidates, key=lambda hit: (
                float(hit.get("p_adj", 1.0)),
                float(hit.get("p_value", 1.0)),
                hit.get("tissue_match") is False,
                str(hit.get("cell_type", "")),
            ))
        best["also_matched"] = sorted({
            str(candidate.get("cell_type", ""))
            for candidate in candidates
            if candidate is not best and candidate.get("cell_type")
        })
        merged.append(best)
    return merged


def _tissue_relevance(tissues, target):
    """Does this cell type's annotation include the tissue under analysis?

    Reported, never used to filter: organ names are free text on both sides, so
    a miss must not be able to drop a correct hit. Naming the breadth matters as
    much as the match -- a cell type annotated across dozens of organs carries no
    tissue information either way, and listing an arbitrary three of them (an
    earlier attempt) actively misled, labelling CD8 T cells as "Kidney".
    """
    n = len(tissues)
    if not n:
        return {"tissue_match": None, "n_tissues": 0}
    if not target:
        return {"tissue_match": None, "n_tissues": n}
    matched = any(target in t or t in target for t in tissues)
    return {"tissue_match": bool(matched), "n_tissues": n}


def _read_cluster_top(adata, categories, rank_key, top_n):
    """Read the first ``top_n`` rank positions, then normalize/dedupe them."""
    cluster_top = {}
    for cluster in categories:
        df = sc.get.rank_genes_groups_df(
            adata, group=str(cluster), key=rank_key
        )
        cluster_top[str(cluster)] = _normalize_symbols(
            df.head(top_n)["names"].tolist()
        )
    return cluster_top


def compute_ora_priors(adata, db_path, cluster_key, rank_key,
                       top_n=50, min_overlap=2, top_k=3, tissue="",
                       cluster_markers=None, *, with_metadata=False):
    db = pd.read_csv(db_path, sep="\t", comment="#")
    db["gene_symbol"] = db["gene_symbol"].map(_normalize_symbol)
    db = db[db["gene_symbol"] != ""]
    if "cell_type" in db.columns:
        db = db[db["cell_type"].notna()]
    target_tissue = str(tissue or "").strip().lower()

    cluster_series = adata.obs[cluster_key]
    categories = (cluster_series.cat.categories
                  if hasattr(cluster_series, "cat")
                  else pd.unique(cluster_series))
    marker_source = "rank_genes_groups"
    try:
        cluster_top = _read_cluster_top(adata, categories, rank_key, top_n)
    except Exception:
        # ``annotate_clusters`` may legitimately proceed with validated,
        # explicitly supplied descriptive markers when the formal Scanpy rank
        # key is unavailable. Database matching must follow the same evidence
        # that the annotation uses instead of silently disappearing.
        observed = {str(cluster) for cluster in categories}
        # Never use ``genes or []`` here: pandas.Index and numpy.ndarray raise
        # on boolean evaluation.  Materialize supported sequence types instead.
        cluster_top = {}
        cluster_marker_items = (
            cluster_markers.items()
            if hasattr(cluster_markers, "items") else ()
        )
        for cluster, genes in cluster_marker_items:
            if str(cluster) not in observed:
                continue
            if not isinstance(genes, (list, tuple, np.ndarray, pd.Index)):
                continue
            cluster_top[str(cluster)] = _normalize_symbols(
                list(genes)[:top_n]
            )
        cluster_top = {
            cluster: genes for cluster, genes in cluster_top.items() if genes
        }
        if not cluster_top:
            raise
        marker_source = "provided_cluster_markers"
        # Explicit markers carry no verifiable ranking metadata.  Even if every
        # supplied symbol happens to be present in the current var_names, that
        # says nothing about the gene universe inspected when the markers were
        # chosen, so only descriptive overlap is defensible.
        background = None
    else:
        # The markers came from the ranking itself, so a background-resolution
        # failure must stay descriptive; it must not swap in a different
        # evidence source.
        try:
            background = _rank_background(adata, rank_key)
        except Exception:
            background = None

    if background is not None:
        universe = background["universe"]
        db = db[db["gene_symbol"].isin(universe)]
    else:
        universe = None

    celltype_genes = {
        cell_type: set(genes)
        for cell_type, genes in db.groupby("cell_type")["gene_symbol"]
    }
    celltype_source = (
        db.groupby("cell_type")["source"]
        .apply(lambda series: "+".join(dict.fromkeys(
            str(value) for value in series
            if value is not None and str(value) != "nan"
        )))
        .to_dict()
        if "source" in db.columns else {}
    )

    # Set of organs each cell type is annotated in, lowercased for matching. The
    # field is multi-valued (";"-joined by marker_priors) because one marker is
    # typically annotated in several tissues.
    def _tissue_set(series):
        out = set()
        for value in series:
            for part in str(value).split(";"):
                part = part.strip().lower()
                if part and part != "nan":
                    out.add(part)
        return out

    celltype_tissues = (
        db.groupby("cell_type")["tissue"].apply(_tissue_set).to_dict()
        if "tissue" in db.columns else {}
    )

    background_size = (
        int(background["background_size"]) if background is not None else None
    )
    evidence_type = (
        ORA_EVIDENCE_TYPE if background is not None
        else DESCRIPTIVE_EVIDENCE_TYPE
    )
    gene_axis = (
        "unknown" if background is None
        else str(background.get("gene_axis") or "unknown")
    )

    records = []
    pvals = []
    cluster_sizes = {}
    for cluster, markers in cluster_top.items():
        marker_set = set(markers)
        if universe is not None:
            marker_set &= universe
        if not marker_set:
            continue
        cluster_sizes[cluster] = len(marker_set)
        for cell_type, genes in celltype_genes.items():
            if not genes:
                continue
            overlap = sorted(marker_set & genes)
            record = {
                "cluster": cluster,
                "cell_type": cell_type,
                "overlap": overlap,
                "source": celltype_source.get(cell_type, ""),
                "marker_source": marker_source,
                "method_version": ORA_METHOD_VERSION,
                "evidence_type": evidence_type,
                "gene_axis": gene_axis,
                "background_source": (
                    background["background_source"]
                    if background is not None else "unknown"
                ),
                "background_size": background_size,
                "universe_size": background_size,
                "universe_source": (
                    background["background_source"]
                    if background is not None else "unknown"
                ),
                "mask_source": (
                    background["mask_source"]
                    if background is not None else "unknown"
                ),
                "matrix_source": (
                    background["matrix_source"]
                    if background is not None else "unknown"
                ),
                "correction_terms": 0,
            }
            record.update(_tissue_relevance(
                celltype_tissues.get(cell_type, set()), target_tissue
            ))
            if background is not None:
                n_drawn = len(marker_set)
                K = len(genes)
                x = len(overlap)
                p_value = (
                    1.0 if x == 0
                    else float(hypergeom.sf(
                        x - 1, background_size, K, n_drawn
                    ))
                )
                record["p_value"] = p_value
                pvals.append(p_value)
            records.append(record)

    correction_terms = len(pvals)
    if correction_terms:
        padj = multipletests(pvals, method="fdr_bh")[1]
        for record, adjusted in zip(records, padj):
            record["p_adj"] = float(adjusted)
            record["strong"] = bool(adjusted < 0.05)

    for record in records:
        record["correction_terms"] = correction_terms

    # The BH family is every eligible (cluster, cell type) test above, including
    # zero-overlap tests (p=1) and single-overlap tests (true p).  Filtering for
    # display happens only after correction, so p/q describe the whole family.
    minimum_overlap = 0 if min_overlap is None else int(min_overlap)
    displayed_records = [
        record for record in records
        if len(record["overlap"]) >= minimum_overlap
    ]

    by_cluster = {}
    for record in displayed_records:
        by_cluster.setdefault(record["cluster"], []).append(record)

    result = {}
    for cluster, hits in by_cluster.items():
        collapsed = _collapse_synonymous(hits)
        if background is not None:
            # Prefer the tissue under analysis on ties. Sorting only breaks
            # ties -- never overrides a stronger p-value -- so a genuinely
            # better hit from another organ still wins and a tissue mismatch
            # cannot hide anything. cell_type keeps the order deterministic.
            collapsed.sort(key=lambda hit: (
                float(hit.get("p_adj", 1.0)),
                float(hit.get("p_value", 1.0)),
                hit.get("tissue_match") is False,
                str(hit.get("cell_type", "")),
            ))
        else:
            collapsed.sort(key=lambda hit: (
                -len(hit["overlap"]),
                str(hit.get("cell_type", "")),
            ))
        selected = (
            collapsed if top_k is None else collapsed[:int(top_k)]
        )
        if selected:
            result[cluster] = selected

    meta = {
        "method_version": ORA_METHOD_VERSION,
        "evidence_type": evidence_type,
        "gene_axis": gene_axis,
        "background_source": (
            background["background_source"]
            if background is not None else "unknown"
        ),
        "background_size": background_size,
        "universe_size": background_size,
        "universe_source": (
            background["background_source"]
            if background is not None else "unknown"
        ),
        "mask_source": (
            background["mask_source"] if background is not None else "unknown"
        ),
        "matrix_source": (
            background["matrix_source"]
            if background is not None else "unknown"
        ),
        "correction_terms": correction_terms,
        "marker_source": marker_source,
        "tested_clusters": len(cluster_sizes),
        "evaluated_candidates": len(records),
        "displayed_hits": sum(len(hits) for hits in result.values()),
    }

    return {"clusters": result, "metadata": meta} if with_metadata else result
