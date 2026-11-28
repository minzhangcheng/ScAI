from types import SimpleNamespace

import numpy as np
import pytest

from backend.models.schemas import (
    AnalysisState, PublicationFigure, PublicationTable,
)
from backend.utils.expression_contract import (
    build_expression_runtime_code,
    build_expression_preflight_code,
    extract_sensitive_expression_inputs,
    instrument_expression_contract_calls,
    record_representation_change,
)


#: Absolute timings and relative change for the representative instrumentation
#: measurement.  Kept module-level so a reviewer can inspect the recorded value
#: without treating it as a whole-analysis speedup claim.
LAST_INSTRUMENTATION_MEASUREMENT: dict = {}


def _execute_instrumented(code, namespace):
    instrumented, count = instrument_expression_contract_calls(code)
    assert count > 0
    exec(build_expression_runtime_code(), namespace)
    exec(instrumented, namespace)
    return instrumented, count


def test_runtime_contract_forwards_actual_object_and_preserves_side_effects():
    calls = []
    counters = {"object": 0, "layer": 0}
    matrix = np.array([[0.0, np.log1p(3.0)], [np.log1p(8.0), 0.0]])
    obj = SimpleNamespace(X=matrix, shape=matrix.shape, layers={"log": matrix})

    def next_object():
        counters["object"] += 1
        return obj

    def next_layer():
        counters["layer"] += 1
        return "log"

    def score_genes(adata=None, *, gene_list, layer=None):
        calls.append((adata, tuple(gene_list), layer))

    namespace = {
        "items": [obj],
        "next_object": next_object,
        "next_layer": next_layer,
        "score": score_genes,
        "sc": SimpleNamespace(tl=SimpleNamespace(score_genes=score_genes)),
    }
    code = (
        "alias = sc.tl.score_genes\n"
        "alias(adata=next_object(), gene_list=['A'], layer=next_layer())\n"
        "sc.tl.score_genes(items[0], gene_list=['B'])"
    )
    _, count = _execute_instrumented(code, namespace)

    # Every call expression passes through the runtime dispatcher so aliases
    # cannot evade classification.  The count is therefore the number of
    # wrappers, not a static guess at how many calls are sensitive.
    assert count == 4
    assert counters == {"object": 1, "layer": 1}
    assert calls == [(obj, ("A",), "log"), (obj, ("B",), None)]


def test_runtime_contract_handles_nested_nmf_and_non_ascii_byte_offsets():
    counters = {"construct": 0, "fit": 0}
    matrix = np.array([[0.0, np.log1p(2.0)]])

    class NMF:
        def __init__(self):
            counters["construct"] += 1

        def fit_transform(self, value):
            counters["fit"] += 1
            return value

    namespace = {"NMF": NMF, "X": matrix}
    instrumented, count = _execute_instrumented(
        "label = 'café prefix'; "
        "result = NMF().fit_transform(NMF().fit_transform(X))",
        namespace,
    )

    assert count == 2
    assert "label = 'café prefix'" in instrumented
    assert counters == {"construct": 2, "fit": 2}
    assert namespace["result"] is matrix


def test_runtime_contract_rejects_sparse_and_nullable_integer_inputs():
    scipy_sparse = pytest.importorskip("scipy.sparse")
    pd = pytest.importorskip("pandas")
    guard = build_expression_preflight_code([{"name": "adata", "layer": None}])

    sparse = scipy_sparse.csr_matrix(np.array([[0, 1]], dtype=np.int32))
    with pytest.raises(ValueError, match="raw integer counts"):
        exec(
            guard,
            {"adata": SimpleNamespace(X=sparse, shape=sparse.shape, layers={})},
        )

    for sparse_float in (
        scipy_sparse.csr_matrix(np.zeros((2, 2), dtype=float)),
        scipy_sparse.csr_matrix(np.array([[0.0, 1.0]], dtype=float)),
    ):
        with pytest.raises(ValueError, match="raw integer counts"):
            exec(
                guard,
                {
                    "adata": SimpleNamespace(
                        X=sparse_float, shape=sparse_float.shape, layers={}
                    )
                },
            )

    nullable = pd.DataFrame({"a": pd.array([0, 1], dtype="Int64")})
    with pytest.raises(ValueError, match="raw integer counts"):
        exec(guard, {"adata": nullable})


def test_runtime_contract_bounds_dense_sparse_and_pandas_temporary_vectors(
    monkeypatch,
):
    scipy_sparse = pytest.importorskip("scipy.sparse")
    pd = pytest.importorskip("pandas")
    runtime = {}
    exec(build_expression_runtime_code(), runtime)
    chunk_size = runtime["_scai_expression_chunk_size"]
    real_numpy = runtime["_scai_expression_np"]
    observed_sizes = {
        name: [] for name in ("isfinite", "isclose", "rint", "count_nonzero")
    }

    class BoundedOperationNumpy:
        def __getattr__(self, name):
            original = getattr(real_numpy, name)
            if name not in observed_sizes:
                return original

            def tracked(*args, **kwargs):
                for argument in args:
                    try:
                        observed_sizes[name].append(int(real_numpy.asarray(argument).size))
                    except (TypeError, ValueError):
                        pass
                return original(*args, **kwargs)

            return tracked

    runtime["_scai_expression_np"] = BoundedOperationNumpy()
    pandas_slice_sizes = []
    original_to_numpy = pd.Series.to_numpy

    def tracked_to_numpy(series, *args, **kwargs):
        pandas_slice_sizes.append(len(series))
        return original_to_numpy(series, *args, **kwargs)

    monkeypatch.setattr(pd.Series, "to_numpy", tracked_to_numpy)
    size = chunk_size * 2 + 18
    values = np.full(size, np.log1p(2.0), dtype=float)
    noncontiguous_dense = values.reshape(-1, 2).T
    matrices = (
        noncontiguous_dense,
        scipy_sparse.csr_matrix(values.reshape(1, -1)),
        pd.DataFrame({"normalized": values}),
    )

    for matrix in matrices:
        contract = runtime["_scai_validate_expression_contract"](
            matrix, "bounded input", emit=False
        )
        assert contract["scale"] == "normalized_continuous"

    assert all(observed_sizes.values())
    assert max(max(sizes) for sizes in observed_sizes.values()) <= chunk_size
    assert pandas_slice_sizes
    assert max(pandas_slice_sizes) <= chunk_size


def test_representation_change_warning_tracks_round_and_generation():
    state = AnalysisState(id="expr-generation-aware", user_id="u", current_round=3)
    state.sandbox_state["analysis_generation"] = 4

    def artifact(name, *, round_number, analysis_generation, lineage_id="main"):
        return PublicationFigure(
            name=name,
            description=name,
            figure_type="umap",
            png_path=f"{name}.png",
            pdf_path=f"{name}.pdf",
            round_number=round_number,
            analysis_generation=analysis_generation,
            lineage_id=lineage_id,
        )

    retained_old = artifact(
        "retained-old", round_number=2, analysis_generation=2
    )
    new_generation = artifact(
        "new-generation", round_number=3, analysis_generation=5
    )
    future_round = artifact(
        "future-round", round_number=4, analysis_generation=2
    )
    other_lineage = artifact(
        "other-lineage", round_number=2, analysis_generation=2,
        lineage_id="branch-2",
    )
    retained_table = PublicationTable(
        name="retained-table",
        description="retained-table",
        csv_path="retained-table.csv",
        round_number=1,
        analysis_generation=2,
    )
    state.publication_figures = [
        retained_old, new_generation, future_round, other_lineage,
    ]
    state.publication_tables = [retained_table]

    assert record_representation_change(state, "sc.pp.log1p(adata)") == 0

    assert "remains included" in retained_old.description
    assert retained_old.expression_provenance["representation_change_warning"]
    assert retained_old.is_current is True
    assert "remains included" in retained_table.description
    assert retained_table.expression_provenance["representation_change_warning"]
    assert retained_table.is_current is True

    # Artifacts already at the new generation, beyond the current round, or
    # from another lineage are retained but untouched.
    assert "remains included" not in new_generation.description
    assert "representation_change_warning" not in new_generation.expression_provenance
    for untouched in (future_round, other_lineage):
        assert "remains included" not in untouched.description
        assert not untouched.expression_provenance
        assert untouched.is_current is True


# --- Numeric-library calls are not expression mutations -----------------------
# Taken verbatim from real session code. `np.log1p` shares a name with
# `sc.pp.log1p` and nothing else; matched on the bare name, its BinOp argument
# resolved to no target root and took the "unknown source, assume canonical"
# branch, so every one of these reported a canonical mutation.


# --- The file-stem blacklist is bounded to the round that is mutating ---------


# --- The producer is told what it invalidated --------------------------------


# --- Matrix selection is shared by preflight and the runtime guard -----------


def test_matrix_selection_uses_each_library_default_and_rejects_conflicts():
    normalized = np.array([[0.0, np.log1p(2.0)]])
    counts = np.array([[0, 3]])
    obj = SimpleNamespace(
        X=counts,
        raw=SimpleNamespace(X=normalized),
        layers={"log": normalized},
        shape=(1, 2),
    )
    runtime = {}
    exec(build_expression_runtime_code(), runtime)
    select = runtime["_scai_select_expression_matrix"]

    # rank_genes_groups: use_raw=None resolves to raw when it exists.
    matrix, info = select(obj, "rank_genes_groups", None, None)
    assert matrix is normalized
    assert info["source"] == "raw"
    assert info["use_raw"] is True

    matrix, info = select(obj, "rank_genes_groups", None, False)
    assert matrix is counts
    assert info["source"] == "X"

    # An explicit layer is usable only when the resolved call does not use raw.
    obj_without_raw = SimpleNamespace(
        X=counts, layers={"log": normalized}, shape=(1, 2)
    )
    matrix, info = select(obj_without_raw, "rank_genes_groups", "log", None)
    assert matrix is normalized
    assert info["source"] == "layer"
    with pytest.raises(ValueError, match="use_raw=True"):
        select(obj, "rank_genes_groups", "log", None)

    # score_genes: layer wins over an unspecified use_raw.
    matrix, info = select(obj, "score_genes", "log", None)
    assert matrix is normalized
    assert info["source"] == "layer"
    matrix, info = select(obj, "score_genes", None, True)
    assert matrix is normalized
    with pytest.raises(ValueError, match="use_raw=True"):
        select(obj, "score_genes", "log", True)

    # score_genes_cell_cycle forwards the same selection to score_genes.
    matrix, info = select(obj, "score_genes_cell_cycle", "log", None)
    assert matrix is normalized
    assert info["source"] == "layer"
    matrix, info = select(obj, "score_genes_cell_cycle", None, True)
    assert matrix is normalized
    with pytest.raises(ValueError, match="use_raw=True"):
        select(obj, "score_genes_cell_cycle", "log", True)

    # NMF receives a matrix, not an AnnData's .X attribute.
    matrix, info = select(obj, "non_negative_factorization", None, None)
    assert matrix is obj
    assert info["source"] == "matrix"


def test_rank_background_is_frozen_at_generation_and_read_by_ora():
    pd = pytest.importorskip("pandas")
    ora = _ora_module()
    var_names = [f"G{index}" for index in range(6)]
    var = pd.DataFrame(
        {"highly_variable": [True, True, True, False, False, False]},
        index=var_names,
    )
    adata = SimpleNamespace(
        var_names=pd.Index(var_names),
        var=var,
        n_vars=len(var_names),
        uns={"rank_genes_groups": {}},
    )
    runtime = {}
    exec(build_expression_runtime_code(), runtime)
    runtime["_scai_expression_record_rank_background"](
        adata,
        {"use_raw": False, "layer": None, "mask_var": "highly_variable"},
        None,
    )

    background = ora._rank_background(adata, "rank_genes_groups")
    assert background is not None
    assert background["background_size"] == 3
    assert background["gene_axis"] == "var"
    assert background["universe"] == {"G0", "G1", "G2"}
    assert "highly_variable" in background["mask_source"]


def test_preflight_resolves_actual_matrix_and_defers_dynamic_selection():
    normalized = np.array([[0.0, np.log1p(2.0)]])
    counts = np.array([[0, 3]])
    adata = SimpleNamespace(
        X=counts,
        raw=SimpleNamespace(X=normalized),
        layers={"log": normalized},
        shape=(1, 2),
    )

    exec(
        build_expression_preflight_code([
            {
                "name": "adata", "call": "score_genes",
                "layer": None, "use_raw": True,
            }
        ]),
        {"adata": adata},
    )

    with pytest.raises(ValueError, match="raw integer counts"):
        exec(
            build_expression_preflight_code([
                {
                    "name": "adata", "call": "score_genes",
                    "layer": None, "use_raw": False,
                }
            ]),
            {"adata": adata},
        )

    # Whatever the dynamic argument will be, preflight must not guess.  The
    # runtime guard validates the real value at call time.
    exec(
        build_expression_preflight_code([
            {
                "name": "adata", "call": "score_genes",
                "layer": None, "use_raw": None, "defer": True,
            }
        ]),
        {"adata": adata},
    )

    with pytest.raises(ValueError, match="use_raw=True"):
        exec(
            build_expression_preflight_code([
                {
                    "name": "adata", "call": "rank_genes_groups",
                    "layer": "log", "use_raw": None,
                }
            ]),
            {"adata": adata},
        )


def test_ast_extracts_selection_and_defers_dynamic_arguments():
    specs = extract_sensitive_expression_inputs(
        "import scanpy as sc\n"
        "rg = sc.tl.rank_genes_groups\n"
        "rg(adata, 'leiden', use_raw=True, layer=None)\n"
        "sc.tl.score_genes(adata, gene_list=['A'], layer='log')\n"
        "flag = True\n"
        "sc.tl.score_genes(adata, gene_list=['A'], use_raw=flag)\n"
        "def rank_genes_groups(adata):\n"
        "    return adata\n"
        "rank_genes_groups(adata)\n"
        "from scanpy.tl import score_genes as imported_score\n"
        "imported_score = lambda *args, **kwargs: None\n"
        "imported_score(adata, gene_list=['A'])\n"
    )
    identified = {
        (spec["call"], spec["name"], spec.get("layer"),
         spec.get("use_raw"), bool(spec.get("defer")))
        for spec in specs
    }
    assert len(specs) == 3
    assert ("rank_genes_groups", "adata", None, True, False) in identified
    assert ("score_genes", "adata", "log", None, False) in identified
    assert ("score_genes", "adata", None, None, True) in identified
    # The local definition shadows the imported name; it is not a sensitive
    # call for preflight purposes.
    assert not any(
        spec.get("call") == "rank_genes_groups"
        and spec.get("layer") is None
        and spec.get("use_raw") is None
        for spec in specs
    )


def test_sensitive_call_inside_user_wrapper_is_still_guarded():
    counts = np.array([[0, 3]])
    normalized = np.array([[0.0, np.log1p(2.0)]])

    def score_genes(adata=None, *, gene_list, use_raw=None, layer=None):
        return "called"

    score_genes.__module__ = "scanpy.tools._score_genes"
    adata = SimpleNamespace(
        X=normalized,
        raw=SimpleNamespace(X=counts),
        layers={},
        shape=(1, 2),
    )
    namespace = {
        "sc": SimpleNamespace(
            tl=SimpleNamespace(score_genes=score_genes)
        ),
        "adata": adata,
    }
    code = (
        "def wrapper(adata):\n"
        "    return sc.tl.score_genes(adata, gene_list=['A'], use_raw=True)\n"
        "result = wrapper(adata)\n"
    )
    with pytest.raises(ValueError, match="raw integer counts"):
        _execute_instrumented(code, namespace)


def test_same_named_user_function_keeps_its_caller_frame():
    def score_genes(adata=None, *, gene_list):
        import inspect
        return inspect.currentframe().f_back.f_code.co_name

    namespace = {
        "score_genes": score_genes,
        "adata": object(),
        "gene_list": ["A"],
    }
    code = (
        "def caller():\n"
        "    return score_genes(adata, gene_list=gene_list)\n"
        "result = caller()\n"
    )
    instrumented, count = _execute_instrumented(code, namespace)
    assert count > 0
    assert namespace["result"] == "caller"
    assert "_scai_expression_contract_target(caller)" in instrumented


# --- Instrumentation cost is measured, not inferred from cheap calls ---------


def test_instrumentation_overhead_measured_on_representative_computation():
    import time

    source = (
        "def workload(np, matrix):\n"
        "    total = 0.0\n"
        "    for _ in range(200):\n"
        "        total += float(np.sum(matrix))\n"
        "        matrix = np.add(matrix, 1.0)\n"
        "    return total, matrix\n"
    )
    matrix = np.linspace(0.0, 1.0, 160000, dtype=float).reshape(400, 400)
    plain = {"np": np}
    exec(source, plain)
    guarded = {"np": np}
    exec(build_expression_runtime_code(), guarded)
    instrumented, count = instrument_expression_contract_calls(source)
    assert count > 0
    exec(instrumented, guarded)

    def measure(function):
        start = time.perf_counter_ns()
        function()
        return (time.perf_counter_ns() - start) / 1e9

    plain_times = [
        measure(lambda: plain["workload"](np, matrix.copy()))
        for _ in range(3)
    ]
    guarded_times = [
        measure(lambda: guarded["workload"](np, matrix.copy()))
        for _ in range(3)
    ]
    plain_seconds = min(plain_times)
    guarded_seconds = min(guarded_times)
    measurement = {
        "plain_seconds": plain_seconds,
        "instrumented_seconds": guarded_seconds,
        "relative": (
            guarded_seconds / plain_seconds if plain_seconds else float("inf")
        ),
        "instrumented_calls": count,
    }
    # Recorded for the review trail.  This ratio is deliberately not used to
    # extrapolate a speedup for a whole analysis; it only catches pathological
    # per-call overhead on the same machine and input.
    LAST_INSTRUMENTATION_MEASUREMENT.update(measurement)
    assert measurement["plain_seconds"] > 0
    assert measurement["instrumented_seconds"] > 0
    assert measurement["relative"] < 10.0


# --- ORA: universe reconstruction and full-family BH -------------------------


def _ora_module():
    return pytest.importorskip("backend.services.ora_kernel")


def _ora_write_db(path, rows):
    lines = ["cell_type\tgene_symbol\tsource\ttissue"]
    lines.extend(
        "\t".join(str(value) for value in row)
        for row in rows
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return str(path)


def _ora_adata(var_names, groups=("0",), uns=None, raw_var_names=None,
               var_columns=None):
    pd = pytest.importorskip("pandas")
    index = pd.Index(var_names)
    adata = SimpleNamespace(
        var_names=index,
        n_vars=len(index),
        obs={"cluster": pd.Series(pd.Categorical(list(groups)))},
        uns=uns if uns is not None else {},
    )
    if var_columns is not None:
        adata.var = pd.DataFrame(var_columns, index=index)
    if raw_var_names is not None:
        adata.raw = SimpleNamespace(
            var_names=pd.Index(raw_var_names),
            X=np.zeros((1, len(raw_var_names))),
        )
    return adata


def _ora_patch_rank_df(monkeypatch, markers_by_group):
    pd = pytest.importorskip("pandas")
    scanpy = pytest.importorskip("scanpy")

    def fake_df(adata, group=None, key=None):
        return pd.DataFrame({"names": list(markers_by_group[str(group)])})

    monkeypatch.setattr(scanpy.get, "rank_genes_groups_df", fake_df)


def _ora_rank_uns(genes, *, use_raw=False, mask=None, mask_source="none"):
    source = "adata.raw" if use_raw else "adata"
    return {"rank_genes_groups": {
        _ora_module().FROZEN_BACKGROUND_KEY: {
            "universe": [gene for i, gene in enumerate(genes) if mask is None or mask[i]],
            "gene_axis": "raw" if use_raw else "var",
            "background_source": source + ".var_names",
            "matrix_source": source + ".X",
            "mask_source": mask_source,
        }
    }}


def test_ora_full_family_bh_numeric_acceptance(tmp_path, monkeypatch):
    ora = _ora_module()
    hypergeom = pytest.importorskip("scipy.stats").hypergeom
    var_names = [f"G{i:04d}" for i in range(1000)]
    markers = var_names[:50]
    rows = []
    for cell_index in range(10):
        if cell_index == 0:
            genes = ["G0000", "G0001", "G0500", "G0501", "G0502"]
        else:
            genes = [f"G{100 + cell_index * 10 + offset:04d}"
                     for offset in range(5)]
        rows.extend(("CT%d" % cell_index, gene, "test", "") for gene in genes)
    db_path = _ora_write_db(tmp_path / "priors.tsv", rows)
    adata = _ora_adata(var_names, uns=_ora_rank_uns(var_names))
    _ora_patch_rank_df(monkeypatch, {"0": markers})

    payload = ora.compute_ora_priors(
        adata, db_path, "cluster", "rank_genes_groups",
        top_n=50, min_overlap=2, top_k=3,
        with_metadata=True,
    )
    result = payload["clusters"]

    assert payload["metadata"]["correction_terms"] == 10
    assert payload["metadata"]["displayed_hits"] == 1
    hits = result["0"]
    assert len(hits) == 1
    hit = hits[0]
    expected_p = float(hypergeom.sf(1, 1000, 5, 50))
    assert expected_p == pytest.approx(0.022248, rel=1e-4)
    assert hit["p_value"] == pytest.approx(expected_p, rel=1e-12)
    assert hit["p_adj"] == pytest.approx(expected_p * 10, rel=1e-12)
    assert hit["p_adj"] == pytest.approx(0.222478, rel=1e-4)
    assert hit["strong"] is False
    assert hit["overlap"] == ["G0000", "G0001"]
    assert hit["correction_terms"] == 10
    assert hit["background_size"] == 1000
    assert hit["background_source"] == "adata.var_names"
    assert hit["evidence_type"] == ora.ORA_EVIDENCE_TYPE
    assert hit["method_version"] == ora.ORA_METHOD_VERSION


def test_ora_single_overlap_and_cross_cluster_family(tmp_path, monkeypatch):
    ora = _ora_module()
    hypergeom = pytest.importorskip("scipy.stats").hypergeom
    var_names = [f"G{i:04d}" for i in range(1000)]
    rows = [
        ("shared", "G0000", "test", ""),
        ("shared", "G0050", "test", ""),
        ("shared", "G0700", "test", ""),
        ("shared", "G0701", "test", ""),
        ("shared", "G0702", "test", ""),
    ]
    db_path = _ora_write_db(tmp_path / "priors.tsv", rows)
    adata = _ora_adata(var_names, groups=("0", "_meta"), uns=_ora_rank_uns(var_names))
    _ora_patch_rank_df(monkeypatch, {
        "0": var_names[:50],
        "_meta": var_names[50:100],
    })

    payload = ora.compute_ora_priors(
        adata, db_path, "cluster", "rank_genes_groups",
        top_n=50, min_overlap=1, top_k=3,
        with_metadata=True,
    )
    result = payload["clusters"]

    assert set(result) == {"0", "_meta"}
    assert payload["metadata"]["correction_terms"] == 2
    expected_p = float(hypergeom.sf(0, 1000, 5, 50))
    for cluster, gene in (("0", "G0000"), ("_meta", "G0050")):
        hit = result[cluster][0]
        assert hit["overlap"] == [gene]
        assert hit["p_value"] == pytest.approx(expected_p, rel=1e-12)
        assert hit["p_adj"] >= hit["p_value"]
        assert hit["correction_terms"] == 2


def test_ora_normalizes_and_deduplicates_symbols(tmp_path, monkeypatch):
    ora = _ora_module()
    hypergeom = pytest.importorskip("scipy.stats").hypergeom
    var_names = [f"G{i:04d}" for i in range(10)]
    rows = [
        ("dup", " g0000 ", "db1", "liver"),
        ("dup", "G0000", "db2", "kidney"),
        ("dup", "g0001", "test", ""),
        ("dup", " G0001 ", "test", ""),
        ("dup", "G0002", "test", ""),
    ]
    db_path = _ora_write_db(tmp_path / "priors.tsv", rows)
    adata = _ora_adata(var_names, uns=_ora_rank_uns(var_names))
    _ora_patch_rank_df(monkeypatch, {
        "0": ["g0000", " G0001 ", "G0001"],
    })

    result = ora.compute_ora_priors(
        adata, db_path, "cluster", "rank_genes_groups",
        top_n=50, min_overlap=2, top_k=3,
    )

    hit = result["0"][0]
    assert {"db1", "db2"} <= set(hit["source"].split("+"))
    assert hit["n_tissues"] == 2
    assert hit["overlap"] == ["G0000", "G0001"]
    assert hit["p_value"] == pytest.approx(
        float(hypergeom.sf(1, 10, 3, 2)), rel=1e-12
    )
    assert hit["correction_terms"] == 1


def test_ora_uses_ranked_raw_axis_not_the_current_x_axis(tmp_path, monkeypatch):
    ora = _ora_module()
    hypergeom = pytest.importorskip("scipy.stats").hypergeom
    x_names = [f"H{i:03d}" for i in range(100)]
    raw_names = [f"G{i:04d}" for i in range(1000)]
    rows = [
        ("raw_hit", "G0000", "test", ""),
        ("raw_hit", "G0001", "test", ""),
        ("raw_hit", "G0500", "test", ""),
        ("raw_hit", "G0501", "test", ""),
        ("raw_hit", "G0502", "test", ""),
    ]
    db_path = _ora_write_db(tmp_path / "priors.tsv", rows)
    adata = _ora_adata(
        x_names,
        uns=_ora_rank_uns(raw_names, use_raw=True),
        raw_var_names=raw_names,
    )
    _ora_patch_rank_df(monkeypatch, {"0": raw_names[:50]})

    result = ora.compute_ora_priors(
        adata, db_path, "cluster", "rank_genes_groups",
        top_n=50, min_overlap=2, top_k=3,
    )

    hit = result["0"][0]
    assert hit["background_source"] == "adata.raw.var_names"
    assert hit["background_size"] == 1000
    assert hit["p_value"] == pytest.approx(
        float(hypergeom.sf(1, 1000, 5, 50)), rel=1e-12
    )


def test_ora_honors_recorded_mask_and_keeps_unknown_background_descriptive(
    tmp_path, monkeypatch
):
    ora = _ora_module()
    var_names = [f"G{i:04d}" for i in range(1000)]
    hvg = [index < 100 for index in range(1000)]
    rows = [
        ("masked", "G0000", "test", ""),
        ("masked", "G0001", "test", ""),
        ("masked", "G0050", "test", ""),
        ("masked", "G0051", "test", ""),
        ("masked", "G0052", "test", ""),
    ]
    db_path = _ora_write_db(tmp_path / "priors.tsv", rows)
    adata = _ora_adata(
        var_names,
        uns=_ora_rank_uns(var_names, mask=hvg, mask_source="adata.var[highly_variable]"),
        var_columns={"highly_variable": hvg},
    )
    _ora_patch_rank_df(monkeypatch, {"0": var_names[:50]})

    result = ora.compute_ora_priors(
        adata, db_path, "cluster", "rank_genes_groups",
        top_n=50, min_overlap=2, top_k=3,
    )
    hit = result["0"][0]
    assert hit["background_size"] == 100
    assert "highly_variable" in hit["mask_source"]

    # The same object with no recorded use_raw is not allowed to infer raw
    # from adata.raw's presence: statistics are omitted entirely.
    unknown = _ora_adata(
        var_names,
        uns={"rank_genes_groups": {"params": {"mask_var": None}}},
        raw_var_names=var_names,
    )
    descriptive = ora.compute_ora_priors(
        unknown, db_path, "cluster", "rank_genes_groups",
        top_n=50, min_overlap=1, top_k=3,
    )
    descriptive_hit = descriptive["0"][0]
    assert descriptive_hit["overlap"] == ["G0000", "G0001"]
    assert descriptive_hit["evidence_type"] == ora.DESCRIPTIVE_EVIDENCE_TYPE
    assert descriptive_hit["background_source"] == "unknown"
    assert descriptive_hit["background_size"] is None
    assert descriptive_hit["correction_terms"] == 0
    for omitted in ("p_value", "p_adj", "strong"):
        assert omitted not in descriptive_hit


def test_ora_preserves_zero_display_completion_metadata(tmp_path, monkeypatch):
    ora = _ora_module()
    var_names = [f"G{i:04d}" for i in range(1000)]
    db_path = _ora_write_db(
        tmp_path / "priors.tsv",
        [("far", "G0999", "test", "")],
    )
    adata = _ora_adata(var_names, uns=_ora_rank_uns(var_names))
    _ora_patch_rank_df(monkeypatch, {"0": var_names[:50]})

    payload = ora.compute_ora_priors(
        adata, db_path, "cluster", "rank_genes_groups",
        top_n=50, min_overlap=2, top_k=3,
        with_metadata=True,
    )
    result = payload["clusters"]

    assert result == {}
    meta = payload["metadata"]
    assert meta["correction_terms"] == 1
    assert meta["displayed_hits"] == 0
    assert meta["evaluated_candidates"] == 1
    assert meta["tested_clusters"] == 1


def test_ora_explicit_markers_stay_descriptive_even_when_present_in_var(
    tmp_path, monkeypatch
):
    ora = _ora_module()
    scanpy = pytest.importorskip("scanpy")
    var_names = [f"G{i:04d}" for i in range(10)]
    db_path = _ora_write_db(
        tmp_path / "priors.tsv",
        [("explicit", "G0000", "test", ""), ("explicit", "G0001", "test", "")],
    )
    adata = _ora_adata(var_names)

    def unavailable(*args, **kwargs):
        raise KeyError("rank result unavailable")

    monkeypatch.setattr(scanpy.get, "rank_genes_groups_df", unavailable)
    result = ora.compute_ora_priors(
        adata, db_path, "cluster", "rank_genes_groups",
        top_n=50, min_overlap=2, top_k=3,
        cluster_markers={"0": np.array([" g0000 ", "G0001"])},
    )

    # Every supplied marker is present in the current var_names, but that is
    # not evidence about the universe that produced the explicit markers.
    hit = result["0"][0]
    assert hit["marker_source"] == "provided_cluster_markers"
    assert hit["overlap"] == ["G0000", "G0001"]
    assert hit["evidence_type"] == ora.DESCRIPTIVE_EVIDENCE_TYPE
    assert hit["background_source"] == "unknown"
    assert hit["background_size"] is None
    assert hit["correction_terms"] == 0
    for omitted in ("p_value", "p_adj", "strong"):
        assert omitted not in hit


def test_ora_old_ranking_without_mask_metadata_stays_descriptive(
    tmp_path, monkeypatch
):
    ora = _ora_module()
    var_names = [f"G{i:04d}" for i in range(1000)]
    db_path = _ora_write_db(
        tmp_path / "priors.tsv", [("maskless", "G0000", "test", "")]
    )
    adata = _ora_adata(
        var_names,
        uns={"rank_genes_groups": {"params": {
            "use_raw": False, "layer": None,
        }}},
    )
    _ora_patch_rank_df(monkeypatch, {"0": var_names[:50]})

    result = ora.compute_ora_priors(
        adata, db_path, "cluster", "rank_genes_groups",
        top_n=50, min_overlap=1, top_k=3,
    )

    hit = result["0"][0]
    assert hit["evidence_type"] == ora.DESCRIPTIVE_EVIDENCE_TYPE
    assert hit["background_source"] == "unknown"
    assert hit["background_size"] is None
    for omitted in ("p_value", "p_adj", "strong"):
        assert omitted not in hit


def test_ora_old_ranking_result_outside_reconstructed_axis_stays_descriptive(
    tmp_path, monkeypatch
):
    ora = _ora_module()
    var_names = [f"H{i:03d}" for i in range(100)]
    db_path = _ora_write_db(
        tmp_path / "priors.tsv", [("switched", "H000", "test", "")]
    )
    # Params are complete, but the stored ranking names came from a different
    # object; the current var axis must not be substituted for that universe.
    adata = _ora_adata(
        var_names,
        uns={"rank_genes_groups": {
            "params": {"use_raw": False, "layer": None, "mask_var": None},
            "names": ["OLD000", "OLD001"],
        }},
    )
    _ora_patch_rank_df(monkeypatch, {"0": var_names[:50]})

    result = ora.compute_ora_priors(
        adata, db_path, "cluster", "rank_genes_groups",
        top_n=50, min_overlap=1, top_k=3,
    )

    hit = result["0"][0]
    assert hit["evidence_type"] == ora.DESCRIPTIVE_EVIDENCE_TYPE
    assert hit["background_size"] is None
    assert "p_value" not in hit


def test_rank_background_record_targets_returned_copy():
    pd = pytest.importorskip("pandas")
    ora = _ora_module()
    var_names = [f"G{i}" for i in range(4)]
    var = pd.DataFrame(
        {"highly_variable": [True, True, False, False]}, index=var_names
    )
    source = SimpleNamespace(
        var_names=pd.Index(var_names), var=var, uns={}
    )
    copied = SimpleNamespace(
        var_names=pd.Index(var_names), var=var,
        uns={"rank_genes_groups": {}},
    )
    runtime = {}
    exec(build_expression_runtime_code(), runtime)
    runtime["_scai_expression_record_rank_background"](
        source,
        {"copy": True, "use_raw": False, "layer": None,
         "mask_var": "highly_variable"},
        copied,
    )

    assert source.uns == {}
    frozen = copied.uns["rank_genes_groups"][ora.FROZEN_BACKGROUND_KEY]
    assert frozen["universe"] == ["G0", "G1"]
    assert frozen["axis"] == "var"


def test_generated_kernel_source_compiles():
    compile(
        build_expression_runtime_code(),
        "<scai-expression-runtime>",
        "exec",
    )
    compile(
        build_expression_preflight_code([
            {
                "name": "adata", "call": "score_genes",
                "layer": None, "use_raw": None, "defer": True,
            }
        ]),
        "<scai-expression-preflight>",
        "exec",
    )


def test_database_summary_does_not_count_reserved_meta_as_a_cluster():
    from backend.services.marker_priors import summarize_database_priors

    summary = summarize_database_priors({
        "_meta": {"correction_terms": 3, "displayed_hits": 0},
        "0": [{"cell_type": "T cell", "strong": True}],
    }, total_clusters=2)
    assert summary.startswith("1/2 clusters")
    assert "_meta" not in summary


def test_pi_formatter_does_not_invent_padj_for_descriptive_overlap():
    from backend.agents.pi.shared import _format_database_priors_block
    ora = _ora_module()

    block = _format_database_priors_block({
        "0": [{"cell_type": "T cell", "overlap": ["A", "B"]}],
    })
    assert "padj=1" not in block
    assert "descriptive overlap" in block
    assert "A, B" in block

    metadata_only = _format_database_priors_block({
        "_meta": {"correction_terms": 7, "displayed_hits": 0},
    })
    assert "7 completed, 0 displayed" in metadata_only

    old_record = _format_database_priors_block({
        "0": [{
            "cell_type": "T cell", "overlap": ["A"], "p_adj": 0.01,
        }],
    })
    assert "padj=0.01" in old_record

    p_only = _format_database_priors_block({
        "0": [{"cell_type": "T cell", "overlap": ["A"], "p_value": 0.02}],
    })
    assert "p=0.02" in p_only
    assert "padj=" not in p_only

    quantified = _format_database_priors_block({
        "0": [{
            "cell_type": "T cell", "overlap": ["A", "B"], "p_adj": 0.01,
            "p_value": 0.02, "background_source": "adata.var_names",
            "background_size": 1000,
            "method_version": ora.ORA_METHOD_VERSION,
            "correction_terms": 7,
            "marker_source": "rank_genes_groups", "source": "panglaodb",
        }],
    })
    assert "adata.var_names" in quantified
    assert ora.ORA_METHOD_VERSION in quantified
    assert "7 tests BH-corrected" in quantified
    assert "panglaodb" in quantified
