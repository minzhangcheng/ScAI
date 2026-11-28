"""Scanpy Scrublet layer compatibility must preserve AnnData identity."""

from __future__ import annotations

import os
import sys
from types import ModuleType, SimpleNamespace

import pytest


class _Matrix:
    def __init__(self, name: str, values=(1, 2, 3)):
        self.name = name
        self.values = tuple(values)

    def copy(self):
        return _Matrix(self.name, self.values)


class _Adata:
    def __init__(self):
        self.X = _Matrix("normalized", (9, 8, 7))
        self.layers = {"counts": _Matrix("counts", (1, 2, 3))}
        self.obs = {}

    def copy(self):
        copied = _Adata()
        copied.X = self.X.copy()
        copied._pre_swap_x = copied.X
        copied.layers = {key: value.copy() for key, value in self.layers.items()}
        copied.obs = dict(self.obs)
        return copied


def test_copy_false_restores_exact_x_identity_on_success_and_failure(monkeypatch):
    seen = []
    state = {"raises": False}

    def scrublet(adata, adata_sim=None, *, copy=False, random_state=0):
        seen.append((adata.X, copy, random_state))
        adata.obs["doublet_score"] = 0.2
        if state["raises"]:
            raise RuntimeError("scrublet failed")
        return "native-result"

    module = ModuleType("scanpy")
    module.pp = SimpleNamespace(scrublet=scrublet)
    monkeypatch.setitem(sys.modules, "scanpy", module)
    from backend.utils.kernel_startup import scai_scanpy_compat

    scai_scanpy_compat.install()
    adata = _Adata()
    original_x = adata.X
    original_counts = adata.layers["counts"]
    original_count_values = original_counts.values
    module.pp.scrublet(adata, layer="counts", random_state=3)
    assert seen[0][1:] == (False, 3)
    assert seen[0][0] is not original_x
    assert seen[0][0] is not original_counts
    assert seen[0][0].name == "counts"
    assert seen[0][0].values == original_count_values
    assert adata.X is original_x
    assert adata.layers["counts"] is original_counts
    assert adata.layers["counts"].values == original_count_values
    assert adata.obs["doublet_score"] == 0.2

    state["raises"] = True
    with pytest.raises(RuntimeError, match="scrublet failed"):
        module.pp.scrublet(adata, layer="counts")
    assert seen[1][0] is not original_counts
    assert seen[1][0].values == original_count_values
    assert adata.X is original_x
    assert adata.layers["counts"] is original_counts
    assert adata.layers["counts"].values == original_count_values


@pytest.mark.skipif(
    not os.environ.get("SCAI_RUN_KERNEL_TESTS"),
    reason="Set SCAI_RUN_KERNEL_TESTS=1 to run kernel-dependent tests",
)
@pytest.mark.asyncio
async def test_live_scanpy_scrublet_layer_preserves_x_and_copy_contract(
    tmp_path, monkeypatch
):
    from backend.utils.sandbox import LocalJupyterSandbox

    monkeypatch.setenv("NUMBA_DISABLE_JIT", "0")
    sandbox = LocalJupyterSandbox(
        session_id="s2-scanpy-live",
        state_dir=str(tmp_path / "states"),
        working_dir=str(tmp_path / "workspace"),
    )
    await sandbox.start()
    try:
        result = await sandbox.execute(
            "import anndata as ad\n"
            "import inspect\n"
            "import numpy as np\n"
            "import scanpy as sc\n"
            "assert getattr(sc.pp.scrublet, '_scai_layer_compat', False)\n"
            "layer_parameter = inspect.signature(sc.pp.scrublet).parameters['layer']\n"
            "assert layer_parameter.kind is inspect.Parameter.KEYWORD_ONLY\n"
            "counts = (np.arange(200, dtype=float).reshape(20, 10) % 17) + 1\n"
            "adata = ad.AnnData(counts / 10)\n"
            "adata.layers['counts'] = counts.copy()\n"
            "original_x = adata.X\n"
            "original_layer = adata.layers['counts']\n"
            "original_layer_values = original_layer.copy()\n"
            "sc.pp.scrublet(adata, layer='counts', copy=False, random_state=0, "
            "n_prin_comps=5)\n"
            "assert adata.X is original_x\n"
            "assert adata.layers['counts'] is original_layer\n"
            "assert np.array_equal(adata.layers['counts'], original_layer_values)\n"
            "assert 'doublet_score' in adata.obs\n"
            "input_obs = adata.obs.copy()\n"
            "input_x = adata.X\n"
            "input_layer = adata.layers['counts']\n"
            "input_layer_values = input_layer.copy()\n"
            "returned = sc.pp.scrublet(adata, layer='counts', copy=True, "
            "random_state=0, n_prin_comps=5)\n"
            "assert returned is not adata\n"
            "assert returned.X is not adata.X\n"
            "assert adata.X is input_x\n"
            "assert adata.obs.equals(input_obs)\n"
            "assert adata.layers['counts'] is input_layer\n"
            "assert np.array_equal(adata.layers['counts'], input_layer_values)\n"
            "assert 'doublet_score' in returned.obs\n",
            records_history=False,
            skip_safety_check=True,
        )
        assert result.success, result.error
    finally:
        await sandbox.stop(save=False)


def test_installer_distinguishes_missing_top_level_from_internal_module_error(monkeypatch):
    import builtins
    from backend.utils.kernel_startup import scai_scanpy_compat

    monkeypatch.setitem(sys.modules, "scanpy", None)
    assert scai_scanpy_compat.install() is False

    native_import = builtins.__import__

    def broken_scanpy_import(name, *args, **kwargs):
        if name == "scanpy":
            raise ModuleNotFoundError(
                "No module named 'numpy'", name="numpy"
            )
        return native_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", broken_scanpy_import)
    with pytest.raises(ModuleNotFoundError) as missing_submodule:
        scai_scanpy_compat.install()
    assert missing_submodule.value.name == "numpy"

    monkeypatch.setattr(builtins, "__import__", native_import)
    monkeypatch.setitem(sys.modules, "scanpy", SimpleNamespace(pp=SimpleNamespace()))
    with pytest.raises(AttributeError):
        scai_scanpy_compat.install()


# --- Real Scanpy selection: X, raw, and explicit layer -----------------------


def _guarded_exec(code, namespace):
    from backend.utils.expression_contract import (
        build_expression_runtime_code,
        instrument_expression_contract_calls,
    )

    instrumented, count = instrument_expression_contract_calls(code)
    assert count > 0
    exec(build_expression_runtime_code(), namespace)
    exec(instrumented, namespace)
    return instrumented


def _scanpy_selection_fixture():
    ad = pytest.importorskip("anndata")
    pd = pytest.importorskip("pandas")
    np = pytest.importorskip("numpy")
    sc = pytest.importorskip("scanpy")

    # Enough genes for score_genes_cell_cycle: Scanpy derives ctrl_size
    # internally from the two gene-list lengths, so a tiny fixture can leave it
    # with no control genes.  These counts still contain genuine raw integers.
    n_genes = 120
    base = np.arange(n_genes, dtype=int)
    counts = np.vstack([
        (base + 1) % 7 + 1,
        (base * 2 + 3) % 9 + 1,
        (base * 3 + 5) % 11 + 1,
        (base * 5 + 7) % 13 + 1,
    ])
    totals = counts.sum(axis=1, keepdims=True)
    normalized = np.log1p(counts / totals * 1e4)
    genes = [f"G{index}" for index in range(counts.shape[1])]
    obs = pd.DataFrame({"group": pd.Categorical(["a", "a", "b", "b"])})
    var = pd.DataFrame(index=genes)
    return ad, pd, np, sc, counts, normalized, genes, obs, var


def test_live_scanpy_score_genes_selects_the_real_matrix():
    ad, pd, np, sc, counts, normalized, genes, obs, var = (
        _scanpy_selection_fixture()
    )

    # X normalized, raw counts: only use_raw=False is contract-valid.
    adata = ad.AnnData(X=normalized.copy(), obs=obs.copy(), var=var.copy())
    adata.raw = ad.AnnData(X=counts.copy(), obs=obs.copy(), var=var.copy())
    namespace = {
        "adata": adata, "genes": genes[:3], "pd": pd, "np": np, "sc": sc,
    }
    with pytest.raises(ValueError, match="raw integer counts"):
        _guarded_exec(
            "sc.tl.score_genes(adata, genes, use_raw=True, "
            "ctrl_size=2, n_bins=2)",
            namespace,
        )
    _guarded_exec(
        "sc.tl.score_genes(adata, genes, use_raw=False, "
        "ctrl_size=2, n_bins=2)",
        namespace,
    )

    # An explicit layer is valid even though raw exists; score_genes gives the
    # layer precedence when use_raw is unspecified.
    adata.layers["log"] = normalized.copy()
    _guarded_exec(
        "sc.tl.score_genes(adata, genes, layer='log', "
        "ctrl_size=2, n_bins=2)",
        namespace,
    )
    adata.layers["counts_layer"] = counts.copy()
    with pytest.raises(ValueError, match="raw integer counts"):
        _guarded_exec(
            "sc.tl.score_genes(adata, genes, layer='counts_layer', "
            "ctrl_size=2, n_bins=2)",
            namespace,
        )
    with pytest.raises(ValueError, match="use_raw=True"):
        _guarded_exec(
            "sc.tl.score_genes(adata, genes, layer='log', use_raw=True, "
            "ctrl_size=2, n_bins=2)",
            namespace,
        )

    # Reverse: X counts, raw normalized.  Only use_raw=True is valid.
    adata_reverse = ad.AnnData(X=counts.copy(), obs=obs.copy(), var=var.copy())
    adata_reverse.raw = ad.AnnData(
        X=normalized.copy(), obs=obs.copy(), var=var.copy()
    )
    reverse_namespace = {
        "adata": adata_reverse, "genes": genes[:3],
        "pd": pd, "np": np, "sc": sc,
    }
    _guarded_exec(
        "sc.tl.score_genes(adata, genes, use_raw=True, "
        "ctrl_size=2, n_bins=2)",
        reverse_namespace,
    )
    with pytest.raises(ValueError, match="raw integer counts"):
        _guarded_exec(
            "sc.tl.score_genes(adata, genes, use_raw=False, "
            "ctrl_size=2, n_bins=2)",
            reverse_namespace,
        )

    # score_genes_cell_cycle forwards use_raw/layer through **kwargs and must
    # follow the same score_genes selection.  Scanpy chooses ctrl_size itself,
    # so passing it (as this fixture used to) is an invalid real-library call.
    cycle_namespace = dict(reverse_namespace)
    cycle_namespace.update({
        "s_genes": genes[:60],
        "g2m_genes": genes[60:120],
    })
    _guarded_exec(
        "sc.tl.score_genes_cell_cycle(adata, s_genes=s_genes, "
        "g2m_genes=g2m_genes, use_raw=True, n_bins=2)",
        cycle_namespace,
    )
    # The real library call completed against raw, not just the guard.
    assert {"S_score", "G2M_score"} <= set(adata_reverse.obs.columns)
    with pytest.raises(ValueError, match="raw integer counts"):
        _guarded_exec(
            "sc.tl.score_genes_cell_cycle(adata, s_genes=s_genes, "
            "g2m_genes=g2m_genes, use_raw=False, n_bins=2)",
            cycle_namespace,
        )

    # layer is the actual matrix for cell-cycle scoring too: a normalized layer
    # is accepted while raw exists, an integer layer is rejected, and combining
    # a layer with an explicit use_raw=True follows Scanpy's rejection.
    adata_reverse.obs.drop(
        columns=["S_score", "G2M_score", "phase"],
        inplace=True, errors="ignore",
    )
    adata_reverse.layers["log"] = normalized.copy()
    _guarded_exec(
        "sc.tl.score_genes_cell_cycle(adata, s_genes=s_genes, "
        "g2m_genes=g2m_genes, layer='log', n_bins=2)",
        cycle_namespace,
    )
    adata_reverse.layers["counts_layer"] = counts.copy()
    with pytest.raises(ValueError, match="raw integer counts"):
        _guarded_exec(
            "sc.tl.score_genes_cell_cycle(adata, s_genes=s_genes, "
            "g2m_genes=g2m_genes, layer='counts_layer', n_bins=2)",
            cycle_namespace,
        )
    with pytest.raises(ValueError, match="use_raw=True"):
        _guarded_exec(
            "sc.tl.score_genes_cell_cycle(adata, s_genes=s_genes, "
            "g2m_genes=g2m_genes, layer='log', use_raw=True, n_bins=2)",
            cycle_namespace,
        )


def test_live_scanpy_rank_genes_groups_defaults_layer_and_freezes_background(tmp_path):
    ad, pd, np, sc, counts, normalized, genes, obs, var = (
        _scanpy_selection_fixture()
    )
    ora = pytest.importorskip("backend.services.ora_kernel")

    # X normalized, raw counts; rank_genes_groups defaults to raw, so the
    # default call must be rejected.
    adata = ad.AnnData(X=normalized.copy(), obs=obs.copy(), var=var.copy())
    adata.raw = ad.AnnData(X=counts.copy(), obs=obs.copy(), var=var.copy())
    adata.layers["log"] = normalized.copy()
    namespace = {
        "adata": adata, "genes": genes, "pd": pd, "np": np, "sc": sc,
    }
    with pytest.raises(ValueError, match="raw integer counts"):
        _guarded_exec("sc.tl.rank_genes_groups(adata, 'group')", namespace)

    # layer + unresolved use_raw: Scanpy resolves use_raw to True because raw
    # exists and rejects the combination.
    with pytest.raises(ValueError, match="use_raw=True"):
        _guarded_exec(
            "sc.tl.rank_genes_groups(adata, 'group', layer='log')",
            namespace,
        )

    # X counts, raw normalized: the default raw axis is the only valid one.
    adata_reverse = ad.AnnData(X=counts.copy(), obs=obs.copy(), var=var.copy())
    adata_reverse.raw = ad.AnnData(
        X=normalized.copy(), obs=obs.copy(), var=var.copy()
    )
    reverse_namespace = {
        "adata": adata_reverse, "genes": genes,
        "pd": pd, "np": np, "sc": sc,
    }
    _guarded_exec(
        "sc.tl.rank_genes_groups(adata, 'group')",
        reverse_namespace,
    )
    frozen = adata_reverse.uns[
        "rank_genes_groups"
    ][ora.FROZEN_BACKGROUND_KEY]
    assert frozen["axis"] == "raw"
    assert frozen["axis_source"] == "adata.raw.var_names"
    assert frozen["universe_size"] == len(genes)

    # Explicit layer with no raw: the layer is the actual matrix.
    adata_layer = ad.AnnData(X=counts.copy(), obs=obs.copy(), var=var.copy())
    adata_layer.layers["log"] = normalized.copy()
    layer_namespace = {
        "adata": adata_layer, "genes": genes,
        "pd": pd, "np": np, "sc": sc,
    }
    _guarded_exec(
        "sc.tl.rank_genes_groups(adata, 'group', layer='log')",
        layer_namespace,
    )
    layer_frozen = adata_layer.uns[
        "rank_genes_groups"
    ][ora.FROZEN_BACKGROUND_KEY]
    assert layer_frozen["axis"] == "var"
    assert layer_frozen["matrix_source"] == "adata.layers['log']"

    # Scanpy indexes the chosen raw matrix by mask position even when its
    # gene names have been reordered. Also exercise a partial with bound adata.
    from functools import partial
    adata_reverse.raw = ad.AnnData(
        X=normalized[:, ::-1].copy(), obs=obs.copy(), var=var.iloc[::-1].copy(),
    )
    mask = np.arange(len(genes)) % 3 == 0
    adata_reverse.var["selected"] = mask
    reverse_namespace["rank_selected"] = partial(
        sc.tl.rank_genes_groups, adata_reverse, "group",
        use_raw=True, mask_var="selected", key_added="subset",
    )
    _guarded_exec("rank_selected()", reverse_namespace)
    expected = set(adata_reverse.raw.var_names[mask])
    assert set(adata_reverse.uns["subset"]["names"]["a"]) == expected
    path = tmp_path / "ranked.h5ad"
    adata_reverse.write_h5ad(path)
    restored = ad.read_h5ad(path)
    assert ora._rank_background(restored, "subset")["universe"] == expected
