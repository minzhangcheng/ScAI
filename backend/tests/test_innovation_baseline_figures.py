"""Deterministic result baselines for innovation rounds.

Stage 1 gets its visual floor from ``stage1_baseline_figures``; rounds 2+ had
none, so a round that computed a great deal and drew nothing settled that way.
These tests pin the probe contract and the spec builder that give those rounds
the same platform-owned floor.
"""

import json
from types import SimpleNamespace

import pytest

from backend.models.schemas import CodeExecution

from backend.agents.bioinformatics.innovation_baseline_figures import (
    build_innovation_baseline_figure_specs,
    build_innovation_baseline_probe_code,
    ensure_innovation_baseline_figures,
    parse_innovation_baseline_probe_output,
)


def _make_adata():
    """An innovation-round object: registered scores plus a comparison field."""
    ad = pytest.importorskip("anndata")
    np = pytest.importorskip("numpy")
    pd = pytest.importorskip("pandas")
    rng = np.random.default_rng(11)
    n_obs = 400
    obs = pd.DataFrame(
        {
            "condition": np.repeat(["CON", "DKO"], n_obs // 2),
            "stress_score": rng.normal(size=n_obs),
            "redox_score": rng.normal(loc=0.4, size=n_obs),
        },
        index=[f"cell_{i}" for i in range(n_obs)],
    )
    return ad.AnnData(
        X=rng.gamma(1.5, 1.0, size=(n_obs, 20)).astype("float32"),
        obs=obs,
        var=pd.DataFrame(index=[f"gene_{i}" for i in range(20)]),
    )


def _make_de_table(rows=300):
    np = pytest.importorskip("numpy")
    pd = pytest.importorskip("pandas")
    rng = np.random.default_rng(5)
    return pd.DataFrame({
        "gene": [f"gene_{i}" for i in range(rows)],
        "log2FoldChange": rng.normal(scale=1.6, size=rows),
        "padj": rng.uniform(1e-12, 1.0, size=rows),
    })


def _make_enrichment_table(rows=40):
    np = pytest.importorskip("numpy")
    pd = pytest.importorskip("pandas")
    rng = np.random.default_rng(7)
    return pd.DataFrame({
        "Term": [f"pathway term number {i}" for i in range(rows)],
        "Adjusted P-value": rng.uniform(1e-9, 0.4, size=rows),
        "Combined Score": rng.uniform(1, 90, size=rows),
    })


def _exec_probe(namespace, output_names):
    import contextlib
    import io

    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        exec(
            compile(
                build_innovation_baseline_probe_code(output_names),
                "<innovation-probe>",
                "exec",
            ),
            namespace,
            namespace,
        )
    return parse_innovation_baseline_probe_output(buffer.getvalue())


def test_all_real_panels_render_and_pass_the_blocking_layout_gate():
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from backend.agents.bioinformatics.kernel_templates import LAYOUT_LINT_SRC
    from backend.services.figure_layout import blocking_violations

    namespace = {
        "adata": _make_adata(),
        "deg_results": _make_de_table(),
        "go_bp": _make_enrichment_table(),
    }
    probe = _exec_probe(namespace, ["adata", "deg_results", "go_bp"])
    specs = build_innovation_baseline_figure_specs(probe, round_number=3)
    assert len(specs) == 3

    exec(LAYOUT_LINT_SRC, namespace, namespace)
    for spec in specs:
        plt.close("all")
        exec(compile(spec.code, f"<{spec.name}>", "exec"), namespace, namespace)
        assert len(plt.get_fignums()) == 1, spec.name
        figure = plt.figure(plt.get_fignums()[0])
        violations = namespace["_scai_lint_figure_layout"](figure)
        assert blocking_violations(violations) == [], (
            f"{spec.name} must pass the deterministic layout gate: {violations}"
        )
    plt.close("all")


class _Result:
    def __init__(self, output="", error=None):
        self.output = output
        self.error = error


class _Sandbox:
    def __init__(self, result=None, raises=False):
        self.result = result
        self.raises = raises
        self.codes = []

    async def execute(self, code, **kwargs):
        self.codes.append(code)
        if self.raises:
            raise RuntimeError("kernel unavailable")
        return self.result


class _Agent:
    def __init__(self, sandbox, fail_name=None):
        self.sandbox = sandbox
        self.fail_name = fail_name
        self.figure_calls = []

    async def _handle_generate_publication_figure(self, **kwargs):
        self.figure_calls.append(kwargs)
        if kwargs["figure_name"] == self.fail_name:
            raise RuntimeError("one renderer failed")
        return f"rendered:{kwargs['figure_name']}"


def _receipt(
    *,
    outputs=("adata", "deg_results"),
    round_number=3,
    plan_id="plan-1",
    lineage_id="main",
    analysis_generation=4,
    cohort_generation=2,
    cohort_digest="d" * 64,
    **overrides,
):
    values = {
        "id": "receipt-current",
        "code": "current_analysis()",
        "round_number": round_number,
        "evidence_schema_version": 2,
        "plan_id": plan_id,
        "execution_status": "succeeded",
        "lineage_id": lineage_id,
        "analysis_generation": analysis_generation,
        "cohort_generation": cohort_generation,
        "cohort_digest": cohort_digest,
        "realized_persistent_outputs": list(outputs),
    }
    values.update(overrides)
    return CodeExecution(**values)


class _State:
    def __init__(self, current_round=3, publication_figures=(), code_history=None):
        self.current_round = current_round
        self.publication_figures = list(publication_figures)
        self.restore_branch_id = "main"
        self.execution_plan_key = "plan-1"
        self.plan_docs = [
            SimpleNamespace(key="plan-1", adata_source_preparation_id=None)
        ]
        self.sandbox_state = {
            "analysis_generation": 4,
            "cohort_identity_v1": {
                "cohort_generation": 2,
                "cohort_digest": "d" * 64,
            },
        }
        self.code_history = list(
            code_history if code_history is not None else [_receipt()]
        )


def _probe_line():
    return "__SCAI_INNOVATION_BASELINE_PROBE__" + json.dumps({
        "var": "adata",
        "n_obs": 400,
        "group_key": "condition",
        "group_levels": ["CON", "DKO"],
        "score_keys": ["stress_score"],
        "de_tables": [{
            "var": "deg_results", "lfc": "log2FoldChange",
            "pval": "padj", "gene": "gene", "n_rows": 300,
        }],
        "enrichment_tables": [],
    })


def test_service_probe_allowlist_comes_from_current_receipt_outputs():
    import asyncio

    sandbox = _Sandbox(_Result(output=_probe_line()))
    state = _State(
        code_history=[_receipt(outputs=("current_adata", "current_de"))]
    )
    agent = _Agent(sandbox)
    asyncio.run(ensure_innovation_baseline_figures(agent, state))

    assert "'current_adata'" in sandbox.codes[0]
    assert "'current_de'" in sandbox.codes[0]
    assert "old_adata" not in sandbox.codes[0]
    assert "globals().items" not in sandbox.codes[0]


# The vocabulary these panels are actually pointed at. The fixtures above are
# DESeq2- and Enrichr-shaped; this platform's own executor is told to build
# differential frames with `sc.get.rank_genes_groups_df`, whose columns are
# names / scores / logfoldchanges / pvals / pvals_adj -- and every defect below
# was invisible precisely because no fixture used them.


def _probe_with_de(var="deg_results", n_rows=300):
    return {
        "var": "", "n_obs": 0, "group_key": None, "group_levels": [],
        "score_keys": [], "enrichment_tables": [],
        "de_tables": [{
            "var": var, "lfc": "log2FoldChange", "pval": "padj",
            "gene": "gene", "n_rows": n_rows,
        }],
    }


def _probe_with_enrichment(var="go_bp", n_rows=40):
    return {
        "var": "", "n_obs": 0, "group_key": None, "group_levels": [],
        "score_keys": [], "de_tables": [],
        "enrichment_tables": [{
            "var": var, "term": "Term", "pval": "Adjusted P-value",
            "n_rows": n_rows,
        }],
    }


def _exec_spec(spec, namespace):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.close("all")
    exec(compile(spec.code, f"<{spec.name}>", "exec"), namespace, namespace)
    assert len(plt.get_fignums()) == 1, spec.name
    return plt.figure(plt.get_fignums()[0])


def _offsets(ax):
    import numpy as np
    return np.ma.getdata(ax.collections[0].get_offsets()).astype(float)


def test_volcano_maps_zero_only_on_the_plot_copy_and_reports_counts():
    pd = pytest.importorskip("pandas")
    np = pytest.importorskip("numpy")

    frame = pd.DataFrame({
        "gene": ["z_first", "z_second", "positive", "missing", "over", "under", "inf"],
        "log2FoldChange": [2.0, -2.0, 1.0, 3.0, 4.0, 5.0, np.inf],
        "padj": [0.0, 0.0, 0.01, np.nan, 1.5, -0.1, 0.5],
    })
    untouched = frame.copy(deep=True)
    spec = build_innovation_baseline_figure_specs(
        _probe_with_de(), round_number=2
    )[0]
    figure = _exec_spec(spec, {"deg_results": frame})
    ax = figure.axes[0]
    points = _offsets(ax)

    # Valid rows only; stable sort by the ORIGINAL p keeps the two zero rows in
    # source order, then the 0.01 row.
    assert points[:, 0].tolist() == [2.0, -2.0, 1.0]
    assert points[:, 1].tolist() == pytest.approx([3.0, 3.0, 2.0])
    # The zero position is max finite -log10(p) + 1 = 3, not a special value
    # switched into the frame.
    assert points[0, 1] == points[1, 1] == pytest.approx(3.0)
    pd.testing.assert_frame_equal(frame, untouched)

    caption = "\n".join(text.get_text() for text in ax.figure.texts)
    assert "valid rows: 3" in caption
    assert "displayed: 3 of 3" in caption
    assert "zero-p rows: 2" in caption
    assert "boundary ties omitted: 0" in caption
    assert "original table records zero" in caption
    assert "原表记录为零" not in caption


def test_volcano_all_zero_uses_an_independent_scale_and_still_draws():
    pd = pytest.importorskip("pandas")
    np = pytest.importorskip("numpy")

    frame = pd.DataFrame({
        "gene": ["g1", "g2", "g3"],
        "log2FoldChange": [1.0, -1.0, 2.0],
        "padj": [0.0, 0.0, 0.0],
    })
    spec = build_innovation_baseline_figure_specs(
        _probe_with_de(), round_number=2
    )[0]
    figure = _exec_spec(spec, {"deg_results": frame})
    ax = figure.axes[0]
    points = _offsets(ax)

    assert len(points) == 3
    assert points[:, 1].tolist() == pytest.approx([1.0, 1.0, 1.0])
    assert ax.get_ylim() == pytest.approx((0.0, 2.0))
    caption = "\n".join(text.get_text() for text in ax.figure.texts)
    assert "zero-p rows: 3" in caption
    assert "independent scale" in caption
    assert "original table records zero" in caption


def test_nullable_p_dtype_reads_pd_na_as_missing():
    pd = pytest.importorskip("pandas")

    # The probe's differential-table entry point requires _MIN_DE_ROWS (50)
    # rows; three rows is not a differential landscape. The fixture therefore
    # keeps a real table size while 58 of its padj cells are pd.NA, so this
    # still tests nullable conversion rather than the entry threshold.
    n_rows = 60
    frame = pd.DataFrame({
        "gene": [f"g{i}" for i in range(n_rows)],
        "log2FoldChange": [1.0, -1.0] + [0.5] * (n_rows - 2),
        "padj": pd.array(
            [0.0, 0.01] + [None] * (n_rows - 2), dtype="Float64"
        ),
    })
    untouched = frame.copy(deep=True)
    probe = _exec_probe({"deg_results": frame}, ["deg_results"])
    assert probe is not None
    assert probe["de_tables"][0]["pval"] == "padj"

    spec = build_innovation_baseline_figure_specs(probe, round_number=2)[0]
    figure = _exec_spec(spec, {"deg_results": frame})
    ax = figure.axes[0]
    points = _offsets(ax)

    assert len(points) == 2
    assert points[:, 1].tolist() == pytest.approx([3.0, 2.0])
    caption = "\n".join(text.get_text() for text in ax.figure.texts)
    assert "valid rows: 2" in caption
    assert "zero-p rows: 1" in caption
    pd.testing.assert_frame_equal(frame, untouched)


def test_short_differential_table_is_not_offered_as_a_landscape():
    """A three-row frame is not a differential landscape; the fixture was wrong.

    The nullable-dtype test above was originally three rows and could never
    reach the probe's DE entry point. That minimum is a scientific shape
    requirement, not a number to lower for a test.
    """
    pd = pytest.importorskip("pandas")

    frame = pd.DataFrame({
        "gene": ["zero", "positive", "missing"],
        "log2FoldChange": [1.0, -1.0, 2.0],
        "padj": pd.array([0.0, 0.01, None], dtype="Float64"),
    })
    assert _exec_probe({"deg_results": frame}, ["deg_results"]) is None


def test_volcano_stable_top_k_reports_boundary_ties():
    pd = pytest.importorskip("pandas")
    np = pytest.importorskip("numpy")
    import backend.agents.bioinformatics.innovation_baseline_figures as module

    frame = pd.DataFrame({
        "gene": [f"g{i}" for i in range(5)],
        "log2FoldChange": [1.0, 2.0, 3.0, 4.0, 5.0],
        "padj": [0.01, 0.01, 0.01, 0.01, 0.5],
    })
    original = module._MAX_SCATTER_POINTS
    module._MAX_SCATTER_POINTS = 3
    try:
        spec = build_innovation_baseline_figure_specs(
            _probe_with_de(), round_number=2
        )[0]
    finally:
        module._MAX_SCATTER_POINTS = original

    figure = _exec_spec(spec, {"deg_results": frame})
    ax = figure.axes[0]
    points = _offsets(ax)
    assert points[:, 0].tolist() == [1.0, 2.0, 3.0]
    caption = "\n".join(text.get_text() for text in ax.figure.texts)
    assert "valid rows: 5" in caption
    assert "displayed: 3 of 5" in caption
    assert "boundary ties omitted: 1" in caption


def test_all_missing_p_values_are_not_offered_and_render_empty():
    pd = pytest.importorskip("pandas")
    np = pytest.importorskip("numpy")

    frame = pd.DataFrame({
        "gene": ["g1", "g2"],
        "log2FoldChange": [1.0, 2.0],
        "padj": [np.nan, np.nan],
        # A legal raw column must not be used row-by-row as a fallback.
        "pvalue": [0.01, 0.02],
    })
    assert _exec_probe({"deg_results": frame}, ["deg_results"]) is None

    spec = build_innovation_baseline_figure_specs(
        _probe_with_de(), round_number=2
    )[0]
    figure = _exec_spec(spec, {"deg_results": frame})
    ax = figure.axes[0]
    assert ax.axison is False
    assert list(ax.collections) == []


def test_volcano_does_not_fill_missing_adjusted_p_from_the_raw_column():
    pd = pytest.importorskip("pandas")
    np = pytest.importorskip("numpy")

    frame = pd.DataFrame({
        "gene": ["kept", "missing_adjusted"],
        "log2FoldChange": [1.0, 2.0],
        "padj": [0.01, np.nan],
        # A legal raw column must not be consulted row-by-row.
        "pvalue": [0.02, 0.03],
    })
    spec = build_innovation_baseline_figure_specs(
        _probe_with_de(), round_number=2
    )[0]
    figure = _exec_spec(spec, {"deg_results": frame})
    ax = figure.axes[0]
    points = _offsets(ax)

    assert len(points) == 1
    assert points[0, 0] == pytest.approx(1.0)
    assert points[0, 1] == pytest.approx(2.0)
    caption = "\n".join(text.get_text() for text in ax.figure.texts)
    assert "valid rows: 1" in caption
    assert "displayed: 1 of 1" in caption


def test_volcano_requires_a_finite_effect_at_first_identification():
    pd = pytest.importorskip("pandas")
    np = pytest.importorskip("numpy")

    frame = pd.DataFrame({
        "gene": [f"g{i}" for i in range(60)],
        "log2FoldChange": [np.nan] * 60,
        "padj": [0.01] * 60,
    })
    assert _exec_probe({"deg_results": frame}, ["deg_results"]) is None


def test_enrichment_rejects_invalid_terms_and_stably_keeps_tied_top_k():
    pd = pytest.importorskip("pandas")
    np = pytest.importorskip("numpy")

    terms = [f"term_{i:02d}" for i in range(20)]
    frame = pd.DataFrame({
        "Term": terms + [np.nan, "", "  ", "N/A"],
        "Adjusted P-value": [0.0] * 20 + [0.01, 0.02, 0.03, 0.04],
    })
    probe = _exec_probe({"go_bp": frame}, ["go_bp"])
    assert probe is not None
    spec = build_innovation_baseline_figure_specs(probe, round_number=2)[0]
    figure = _exec_spec(spec, {"go_bp": frame})
    ax = figure.axes[0]

    # 20 valid zero-p terms; 15 shown; the 5 omitted at the cutoff are tied.
    assert len(ax.patches) == 15
    assert ax.get_xlim() == pytest.approx((0.0, 2.0))
    labels = [tick.get_text() for tick in ax.get_yticklabels()]
    assert labels[-1] == "term_00"  # most significant, drawn at the top
    assert labels[0] == "term_14"   # first 15 in stable source order, reversed
    assert all(label.startswith("term_") for label in labels)
    caption = "\n".join(text.get_text() for text in ax.figure.texts)
    assert "valid rows: 20" in caption
    assert "displayed: 15 of 20" in caption
    assert "zero-p rows: 20" in caption
    assert "boundary ties omitted: 5" in caption
    assert "original table records zero" in caption
    assert "原表记录为零" not in caption


def test_enrichment_maps_zero_with_positive_values_and_reports_counts():
    pd = pytest.importorskip("pandas")

    frame = pd.DataFrame({
        "Term": ["zero_first", "positive_small", "zero_second", "positive_large"],
        "Adjusted P-value": [0.0, 0.01, 0.0, 0.2],
    })
    untouched = frame.copy(deep=True)
    spec = build_innovation_baseline_figure_specs(
        _probe_with_enrichment(), round_number=2
    )[0]
    figure = _exec_spec(spec, {"go_bp": frame})
    ax = figure.axes[0]

    # Stable order by the original p: zero_first, zero_second,
    # positive_small, positive_large; barh plots that reversed. Zero rows use
    # max finite -log10(p) + 1 = 3, not an invented p. A horizontal bar reports
    # its score as width; every patch's height is just the bar thickness.
    widths = [patch.get_width() for patch in ax.patches]
    assert widths == pytest.approx([0.69897, 2.0, 3.0, 3.0])
    assert [patch.get_height() for patch in ax.patches] == pytest.approx(
        [0.8] * 4
    )
    labels = [tick.get_text() for tick in ax.get_yticklabels()]
    assert labels == [
        "positive_large", "positive_small", "zero_second", "zero_first",
    ]

    ax.figure.canvas.draw()
    renderer = ax.figure.canvas.get_renderer()
    assert ax.figure.texts[0].get_window_extent(renderer).y1 < ax.get_window_extent(renderer).y0
    caption = "\n".join(text.get_text() for text in ax.figure.texts)
    assert "valid rows: 4" in caption
    assert "displayed: 4 of 4" in caption
    assert "zero-p rows: 2" in caption
    assert "boundary ties omitted: 0" in caption
    assert "zero rows plotted at 3.00" in caption
    assert "original table records zero" in caption
    pd.testing.assert_frame_equal(frame, untouched)


def test_zero_p_values_are_legal_at_first_identification():
    pd = pytest.importorskip("pandas")

    frame = pd.DataFrame({
        "gene": [f"g{i}" for i in range(60)],
        "log2FoldChange": [0.5] * 60,
        "padj": [0.0] * 60,
    })
    probe = _exec_probe({"deg_results": frame}, ["deg_results"])
    assert probe is not None
    assert probe["de_tables"][0]["pval"] == "padj"


def test_nonfinite_and_out_of_range_p_values_are_not_offered():
    pd = pytest.importorskip("pandas")
    np = pytest.importorskip("numpy")

    values = [np.nan, np.inf, -np.inf, 1.5, -0.1]
    frame = pd.DataFrame({
        "gene": [f"g{i}" for i in range(60)],
        "log2FoldChange": [1.0] * 60,
        "padj": [values[i % len(values)] for i in range(60)],
    })
    assert _exec_probe({"deg_results": frame}, ["deg_results"]) is None


def test_enrichment_with_only_invalid_terms_is_not_offered():
    pd = pytest.importorskip("pandas")

    frame = pd.DataFrame({
        "Term": [None, "", "NaN"],
        "Adjusted P-value": [0.01, 0.02, 0.03],
    })
    assert _exec_probe({"go_bp": frame}, ["go_bp"]) is None
