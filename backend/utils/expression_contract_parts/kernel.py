"""Trusted kernel source builders for expression contracts."""

from __future__ import annotations

import json
from typing import Any

from .constants import _MARKER, _RUNTIME_CALL_HELPER, _RUNTIME_CALL_RESOLVER


def build_expression_preflight_code(specs: list[dict[str, Any]]) -> str:
    """Build trusted kernel code that rejects raw integer count inputs."""
    payload = json.dumps(specs, separators=(",", ":"))
    return build_expression_runtime_code() + f"""
import json as _scai_json
_scai_specs = _scai_json.loads({payload!r})
_scai_contracts = []
for _scai_spec in _scai_specs:
    _scai_name = _scai_spec['name']
    if _scai_name not in globals():
        continue
    if _scai_spec.get('defer'):
        # A dynamic layer/use_raw cannot be resolved before the call.  Record
        # that fact and let the runtime dispatcher validate the real values;
        # guessing here would reject a matrix the library will not use.
        _scai_contracts.append({{
            'name': _scai_name,
            'call': _scai_spec.get('call'),
            'layer': _scai_spec.get('layer'),
            'use_raw': _scai_spec.get('use_raw'),
            'scale': 'deferred_to_runtime',
            'deferred': True,
        }})
        continue
    _scai_contracts.append(_scai_validate_expression_contract(
        globals()[_scai_name],
        _scai_name,
        _scai_spec.get('layer'),
        emit=False,
        _scai_call_name=_scai_spec.get('call'),
        _scai_use_raw=_scai_spec.get('use_raw'),
    ))
print({_MARKER!r} + _scai_json.dumps(_scai_contracts, sort_keys=True))
if not _scai_contracts:
    raise ValueError(
        'Expression contract could not resolve the analysis input in the current runtime. '
        'Create and normalize the input in a prior execute_code step, declare it as a '
        'persistent output, then run DE, gene scoring, or NMF.'
    )
_scai_invalid = [
    c for c in _scai_contracts
    if not c.get('deferred') and c['scale'] != 'normalized_continuous'
]
if _scai_invalid:
    _scai_raise_expression_scale_error(_scai_invalid)
"""


_EXPRESSION_RUNTIME_CODE = f"""
import builtins as _scai_builtins
import functools as _scai_functools
import json as _scai_expression_json
import numpy as _scai_expression_np

_scai_expression_chunk_size = 65536
_scai_expression_background_missing = object()

def _scai_expression_dtype_error(_scai_label, _scai_layer, _scai_dtype_class):
    _scai_subject = str(_scai_label)
    if _scai_layer is not None:
        _scai_subject += " layer " + repr(str(_scai_layer))
    raise ValueError(
        "Expression contract unsupported dtype for " + _scai_subject + ": "
        + str(_scai_dtype_class)
        + ". DE, gene scoring, and NMF require a real numeric matrix; "
          "boolean, object, string, datetime, timedelta, and complex values are not supported."
    )

def _scai_new_expression_stats():
    return {{
        "finite_count": 0,
        "nonzero_count": 0,
        "integer_count": 0,
        "min": None,
        "max": None,
        "has_positive_integer": False,
        "has_continuous": False,
    }}

def _scai_expression_chunk_stats(_scai_chunk):
    # Reduce one bounded chunk to scalars without retaining its values.
    _scai_values = _scai_expression_np.asarray(
        _scai_chunk, dtype=float
    ).reshape(-1)
    _scai_finite_mask = _scai_expression_np.isfinite(_scai_values)
    _scai_finite_count = int(
        _scai_expression_np.count_nonzero(_scai_finite_mask)
    )
    if not _scai_finite_count:
        return 0, 0, 0, None, None
    if _scai_finite_count == int(_scai_values.size):
        _scai_finite_values = _scai_values
    else:
        _scai_finite_values = _scai_values[_scai_finite_mask]
    _scai_min = float(_scai_finite_values.min())
    _scai_max = float(_scai_finite_values.max())
    _scai_zero_mask = _scai_expression_np.isclose(
        _scai_finite_values, 0.0
    )
    _scai_nonzero_count = _scai_finite_count - int(
        _scai_expression_np.count_nonzero(_scai_zero_mask)
    )
    if not _scai_nonzero_count:
        return _scai_finite_count, 0, 0, _scai_min, _scai_max
    if _scai_nonzero_count == _scai_finite_count:
        _scai_nonzero = _scai_finite_values
    else:
        _scai_expression_np.logical_not(
            _scai_zero_mask, out=_scai_zero_mask
        )
        _scai_nonzero = _scai_finite_values[_scai_zero_mask]
    _scai_integer_count = int(
        _scai_expression_np.count_nonzero(
            _scai_expression_np.isclose(
                _scai_nonzero,
                _scai_expression_np.rint(_scai_nonzero),
                atol=1e-7,
            )
        )
    )
    return (
        _scai_finite_count,
        _scai_nonzero_count,
        _scai_integer_count,
        _scai_min,
        _scai_max,
    )

def _scai_accumulate_expression_stats(_scai_stats, _scai_values):
    # Inspect every element through fixed-size NumPy iterator buffers.
    _scai_array = _scai_expression_np.asarray(_scai_values)
    for _scai_chunk in _scai_expression_np.nditer(
        _scai_array,
        flags=["external_loop", "buffered", "zerosize_ok"],
        op_flags=["readonly"],
        order="K",
        buffersize=_scai_expression_chunk_size,
    ):
        (
            _scai_finite_count,
            _scai_nonzero_count,
            _scai_integer_count,
            _scai_min,
            _scai_max,
        ) = _scai_expression_chunk_stats(_scai_chunk)
        if not _scai_finite_count:
            continue
        _scai_stats["finite_count"] += _scai_finite_count
        _scai_stats["nonzero_count"] += _scai_nonzero_count
        _scai_stats["integer_count"] += _scai_integer_count
        if (
            _scai_stats["min"] is None
            or _scai_min < _scai_stats["min"]
        ):
            _scai_stats["min"] = _scai_min
        if (
            _scai_stats["max"] is None
            or _scai_max > _scai_stats["max"]
        ):
            _scai_stats["max"] = _scai_max
        if _scai_integer_count:
            _scai_stats["has_positive_integer"] = True
        if _scai_integer_count < _scai_nonzero_count:
            _scai_stats["has_continuous"] = True

def _scai_accumulate_pandas_series(_scai_stats, _scai_series):
    # Convert extension dtypes to float one bounded slice at a time.
    _scai_before_nonzero = _scai_stats["nonzero_count"]
    _scai_before_integer = _scai_stats["integer_count"]
    _scai_length = int(len(_scai_series))
    for _scai_start in range(0, _scai_length, _scai_expression_chunk_size):
        _scai_stop = min(
            _scai_start + _scai_expression_chunk_size, _scai_length
        )
        if hasattr(_scai_series, "iloc"):
            _scai_piece = _scai_series.iloc[_scai_start:_scai_stop]
        else:
            _scai_piece = _scai_series[_scai_start:_scai_stop]
        try:
            _scai_piece_values = _scai_piece.to_numpy(
                dtype=float, na_value=_scai_expression_np.nan
            )
        except TypeError:
            _scai_piece_values = _scai_piece.to_numpy(dtype=float)
        _scai_accumulate_expression_stats(_scai_stats, _scai_piece_values)
    _scai_column_nonzero = (
        _scai_stats["nonzero_count"] - _scai_before_nonzero
    )
    _scai_column_integer = (
        _scai_stats["integer_count"] - _scai_before_integer
    )
    return bool(
        _scai_column_nonzero
        and _scai_column_integer == _scai_column_nonzero
    )

def _scai_expression_real_values(_scai_matrix, _scai_label, _scai_layer):
    _scai_module = type(_scai_matrix).__module__.split(".", 1)[0]
    _scai_stats = _scai_new_expression_stats()
    _scai_has_declared_integer = False
    _scai_has_integer_valued_component = False
    if _scai_module == "pandas":
        import pandas as _scai_expression_pd
        _scai_dtypes_obj = getattr(_scai_matrix, "dtypes", None)
        if _scai_dtypes_obj is None:
            _scai_dtypes = [getattr(_scai_matrix, "dtype", None)]
        else:
            try:
                _scai_dtypes = list(_scai_dtypes_obj)
            except TypeError:
                _scai_dtypes = [_scai_dtypes_obj]
        _scai_supported = bool(_scai_dtypes) and all(
            _scai_expression_pd.api.types.is_numeric_dtype(_scai_dtype)
            and not _scai_expression_pd.api.types.is_bool_dtype(_scai_dtype)
            and not _scai_expression_pd.api.types.is_complex_dtype(_scai_dtype)
            for _scai_dtype in _scai_dtypes
        )
        if not _scai_supported:
            _scai_unsupported_classes = []
            for _scai_dtype in _scai_dtypes:
                if _scai_expression_pd.api.types.is_bool_dtype(_scai_dtype):
                    _scai_class = "boolean"
                elif _scai_expression_pd.api.types.is_complex_dtype(_scai_dtype):
                    _scai_class = "complex"
                elif _scai_expression_pd.api.types.is_datetime64_any_dtype(_scai_dtype):
                    _scai_class = "datetime"
                elif _scai_expression_pd.api.types.is_timedelta64_dtype(_scai_dtype):
                    _scai_class = "timedelta"
                elif _scai_expression_pd.api.types.is_object_dtype(_scai_dtype):
                    _scai_class = "object"
                elif _scai_expression_pd.api.types.is_string_dtype(_scai_dtype):
                    _scai_class = "string"
                else:
                    _scai_class = "unsupported"
                _scai_unsupported_classes.append(_scai_class)
            _scai_expression_dtype_error(
                _scai_label,
                _scai_layer,
                ",".join(sorted(set(_scai_unsupported_classes))),
            )
        _scai_integer_dtypes = [
            _scai_expression_pd.api.types.is_integer_dtype(_scai_dtype)
            for _scai_dtype in _scai_dtypes
        ]
        _scai_has_declared_integer = any(_scai_integer_dtypes)
        _scai_dtype_class = (
            "integer" if all(_scai_integer_dtypes)
            else "mixed_numeric" if _scai_has_declared_integer
            else "floating"
        )
        # A DataFrame can hide one raw-count column among several continuous
        # columns.  A single aggregate dtype/fraction loses that information,
        # so retain an aggregate signal per column without persisting values.
        if getattr(_scai_matrix, "ndim", 1) > 1:
            for _scai_name, _scai_series in _scai_matrix.items():
                if _scai_accumulate_pandas_series(
                    _scai_stats, _scai_series
                ):
                    _scai_has_integer_valued_component = True
        else:
            _scai_has_integer_valued_component = (
                _scai_accumulate_pandas_series(
                    _scai_stats, _scai_matrix
                )
            )
    else:
        _scai_values = (
            _scai_matrix.data if hasattr(_scai_matrix, "tocsr") else _scai_matrix
        )
        _scai_values = _scai_expression_np.asarray(_scai_values)
        _scai_dtype = getattr(_scai_values, "dtype", None)
        _scai_dtype_kind = getattr(_scai_dtype, "kind", "")
        if _scai_dtype_kind not in "iuf":
            if _scai_dtype_kind == "b":
                _scai_unsupported_class = "boolean"
            elif _scai_dtype_kind == "O":
                _scai_unsupported_class = "object"
            elif _scai_dtype_kind in "SU":
                _scai_unsupported_class = "string"
            elif _scai_dtype_kind == "M":
                _scai_unsupported_class = "datetime"
            elif _scai_dtype_kind == "m":
                _scai_unsupported_class = "timedelta"
            elif _scai_dtype_kind == "c":
                _scai_unsupported_class = "complex"
            else:
                _scai_unsupported_class = "unsupported"
            _scai_expression_dtype_error(
                _scai_label, _scai_layer, _scai_unsupported_class
            )
        _scai_dtype_class = (
            "integer" if _scai_dtype_kind in "iu" else "floating"
        )
        _scai_has_declared_integer = _scai_dtype_class == "integer"
        _scai_accumulate_expression_stats(_scai_stats, _scai_values)
    return (
        _scai_stats,
        _scai_dtype_class,
        _scai_has_declared_integer,
        _scai_has_integer_valued_component,
    )

def _scai_raise_expression_scale_error(_scai_invalid):
    raise ValueError(
        "Expression contract violation: DE, gene scoring, and NMF require an explicitly "
        "normalized continuous matrix; raw integer counts or centered/scaled values detected in "
        + ", ".join(
            str(_scai_contract.get("name", "runtime input"))
            for _scai_contract in _scai_invalid
        )
        + ". Normalize a copy (for example CP10K + log1p) and rerun."
    )

def _scai_expression_actual_use_raw(
    _scai_obj, _scai_call_name, _scai_layer, _scai_use_raw
):
    # The selection rules intentionally differ by library.  Rank_genes_groups
    # defaults use_raw to "raw exists" and only then rejects layer, while
    # score_genes gives an explicit layer precedence and rejects only an
    # explicit use_raw=True.  Do not apply one shared priority to all methods.
    _scai_has_raw = getattr(_scai_obj, "raw", None) is not None
    if _scai_call_name == "rank_genes_groups":
        _scai_actual = (
            _scai_has_raw if _scai_use_raw is None else bool(_scai_use_raw)
        )
        if _scai_layer is not None and _scai_actual:
            raise ValueError("Cannot specify both use_raw=True and layer.")
        return _scai_actual
    if _scai_call_name in ("score_genes", "score_genes_cell_cycle"):
        if _scai_layer is not None:
            if _scai_use_raw is not None and _scai_use_raw:
                raise ValueError(
                    "Cannot specify both use_raw=True and layer."
                )
            return False
        if _scai_use_raw is None:
            return _scai_has_raw
        return bool(_scai_use_raw)
    # Unknown callable: honor an explicit use_raw, but never infer raw from
    # the object's current state.  Old callers that only passed a layer keep
    # their previous X/layer behavior.
    if _scai_use_raw is None:
        return False
    _scai_actual = bool(_scai_use_raw)
    if _scai_layer is not None and _scai_actual:
        raise ValueError("Cannot specify both use_raw=True and layer.")
    return _scai_actual

def _scai_select_expression_matrix(
    _scai_obj, _scai_call_name=None, _scai_layer=None, _scai_use_raw=None
):
    # Map an operation's explicit/default selection to the actual matrix.
    # Kept separate from the statistical check so preflight and the runtime
    # dispatcher share exactly the same selection semantics.  Raw is selected
    # only when the method actually resolves to it, never merely because the
    # object currently carries .raw.
    # NOTE: this source is embedded in an outer f-string; never use a
    # triple-quoted string here (it would terminate that f-string).
    if (
        _scai_call_name == "non_negative_factorization"
        or not hasattr(_scai_obj, "X")
    ):
        # NMF receives the matrix itself; validating an ``.X`` attribute on
        # some other object would inspect something the call will not use.
        return _scai_obj, {{
            "source": "matrix",
            "axis_source": "matrix",
            "layer": _scai_layer,
            "use_raw": None,
            "call": _scai_call_name,
        }}
    _scai_actual_use_raw = _scai_expression_actual_use_raw(
        _scai_obj, _scai_call_name, _scai_layer, _scai_use_raw
    )
    if _scai_actual_use_raw:
        _scai_raw = getattr(_scai_obj, "raw", None)
        if _scai_raw is None:
            raise ValueError("use_raw=True requires adata.raw.")
        return getattr(_scai_raw, "X", _scai_raw), {{
            "source": "raw",
            "axis_source": "adata.raw.X",
            "layer": _scai_layer,
            "use_raw": True,
            "call": _scai_call_name,
        }}
    if _scai_layer is not None:
        _scai_layers = getattr(_scai_obj, "layers", None)
        if _scai_layers is None:
            raise KeyError(_scai_layer)
        return _scai_layers[_scai_layer], {{
            "source": "layer",
            "axis_source": "adata.layers[" + repr(str(_scai_layer)) + "]",
            "layer": _scai_layer,
            "use_raw": False,
            "call": _scai_call_name,
        }}
    return _scai_obj.X, {{
        "source": "X",
        "axis_source": "adata.X",
        "layer": None,
        "use_raw": False,
        "call": _scai_call_name,
    }}

def _scai_validate_expression_contract(
    _scai_obj, _scai_label, _scai_layer=None, emit=True,
    _scai_call_name=None, _scai_use_raw=None, raise_on_invalid=True,
):
    _scai_matrix, _scai_selection = _scai_select_expression_matrix(
        _scai_obj, _scai_call_name, _scai_layer, _scai_use_raw
    )
    if hasattr(_scai_obj, "X"):
        _scai_shape = list(getattr(
            _scai_matrix, "shape", getattr(_scai_obj, "shape", ())
        ))
    else:
        _scai_shape = list(getattr(_scai_matrix, "shape", ()))
    (
        _scai_stats,
        _scai_dtype_class,
        _scai_has_declared_integer,
        _scai_has_integer_valued_component,
    ) = _scai_expression_real_values(
        _scai_matrix, _scai_label, _scai_layer
    )
    _scai_finite_count = int(_scai_stats["finite_count"])
    _scai_nonzero_count = int(_scai_stats["nonzero_count"])
    _scai_integer_fraction = (
        float(_scai_stats["integer_count"]) / _scai_nonzero_count
        if _scai_nonzero_count else 1.0
    )
    _scai_min = (
        float(_scai_stats["min"]) if _scai_finite_count else 0.0
    )
    _scai_has_positive_integer = bool(
        _scai_stats["has_positive_integer"]
    )
    _scai_has_continuous = bool(_scai_stats["has_continuous"])
    if not _scai_finite_count or not _scai_nonzero_count:
        _scai_scale = "insufficient_finite_continuous_evidence"
    elif _scai_min < 0:
        _scai_scale = "centered_or_scaled"
    elif _scai_has_declared_integer or _scai_integer_fraction >= 0.99:
        _scai_scale = "raw_counts"
    elif (
        _scai_has_continuous
        and _scai_has_integer_valued_component
    ):
        _scai_scale = "mixed_raw_and_continuous"
    else:
        _scai_scale = "normalized_continuous"
    _scai_contract = {{
        "name": str(_scai_label),
        "call": _scai_selection.get("call"),
        "layer": _scai_selection.get("layer"),
        "use_raw": _scai_selection.get("use_raw"),
        "source": _scai_selection.get("source"),
        "axis_source": _scai_selection.get("axis_source"),
        "shape": _scai_shape,
        "scale": _scai_scale,
        "dtype_class": _scai_dtype_class,
    }}
    if _scai_scale != "normalized_continuous" and raise_on_invalid:
        _scai_raise_expression_scale_error([_scai_contract])
    if emit:
        print(
            {_MARKER!r}
            + _scai_expression_json.dumps([_scai_contract], sort_keys=True)
        )
    return _scai_contract

def _scai_expression_callable_kind(_scai_callable, _scai_hint=""):
    # These exact builtins cannot perform a matrix operation. A user
    # rebinding either name still takes the normal runtime classification path.
    if _scai_callable is _scai_builtins.len or _scai_callable is _scai_builtins.range:
        return None
    _scai_sensitive_names = {{
        "rank_genes_groups",
        "score_genes",
        "score_genes_cell_cycle",
        "non_negative_factorization",
    }}
    _scai_seen = set()
    _scai_candidates = [_scai_callable]
    while _scai_candidates:
        _scai_candidate = _scai_candidates.pop()
        if id(_scai_candidate) in _scai_seen:
            continue
        _scai_seen.add(id(_scai_candidate))
        _scai_name = str(getattr(_scai_candidate, "__name__", "") or "")
        _scai_module = str(getattr(_scai_candidate, "__module__", "") or "")
        # A user helper may legitimately share a short name such as
        # ``score_genes``.  A name by itself is not authority to classify it as
        # a Scanpy/sklearn operation; imported library callables carry their
        # defining module, while aliases and monkeypatches are resolved by API
        # slot identity below.
        if (
            _scai_name in _scai_sensitive_names
            and (
                _scai_module == "scanpy"
                or _scai_module.startswith("scanpy.")
                or _scai_module == "sklearn"
                or _scai_module.startswith("sklearn.")
            )
        ):
            return _scai_name
        _scai_owner = getattr(_scai_candidate, "__self__", None)
        _scai_qualname = str(
            getattr(_scai_candidate, "__qualname__", "") or ""
        )
        if _scai_name == "fit_transform" and (
            type(_scai_owner).__name__ == "NMF"
            or ".NMF.fit_transform" in ("." + _scai_qualname)
        ):
            return "non_negative_factorization"
        for _scai_link in ("__func__", "__wrapped__", "func"):
            _scai_inner = getattr(_scai_candidate, _scai_link, None)
            if callable(_scai_inner):
                _scai_candidates.append(_scai_inner)

    # Resolve aliases by runtime object identity, not by assignment syntax.
    # This also covers test doubles whose callable is a nameless lambda stored
    # at the same API slot as the real scanpy function.
    for _scai_root_name in ("sc", "scanpy"):
        _scai_root = globals().get(_scai_root_name)
        _scai_tl = getattr(_scai_root, "tl", None)
        for _scai_name in _scai_sensitive_names:
            _scai_known = getattr(_scai_tl, _scai_name, None)
            if _scai_known is _scai_callable:
                return _scai_name
    return None

def _scai_expression_var_names(_scai_obj):
    _scai_names = getattr(_scai_obj, "var_names", None)
    if _scai_names is None:
        return []
    try:
        return list(_scai_names)
    except Exception:
        return []

def _scai_expression_background_mask(
    _scai_obj, _scai_mask_var, _scai_axis_names, _scai_use_raw
):
    # Best-effort copy of Scanpy's mask_var resolution.  If anything is
    # ambiguous, leave the ranking without a frozen background; the ORA reader
    # will then report descriptive overlaps only.
    if _scai_mask_var is None:
        return None, "none"
    try:
        if isinstance(_scai_mask_var, str):
            _scai_mask = _scai_obj.var[_scai_mask_var]
            _scai_source = "adata.var[" + repr(_scai_mask_var) + "]"
        else:
            _scai_mask = _scai_mask_var
            _scai_source = "rank mask"
        _scai_values = _scai_expression_np.asarray(_scai_mask)
        # Scanpy 1.11.5 indexes adata_comp.var_names[mask_var] positionally,
        # including when adata_comp is raw and has a different gene order.
        if (_scai_values.ndim == 1 and _scai_values.dtype.kind == "b"
                and len(_scai_values) == len(_scai_axis_names)):
            return _scai_values, _scai_source
    except (KeyError, TypeError, ValueError, AttributeError):
        pass
    return _scai_expression_background_missing, None

def _scai_expression_record_rank_background(
    _scai_obj, _scai_kwargs, _scai_result
):
    # Freeze the actual axis/mask/universe while the ranking is generated, so
    # a later ORA pass never has to guess from the object's current raw state.
    try:
        _scai_target = (
            _scai_result if bool(_scai_kwargs.get("copy", False))
            else _scai_obj
        )
        if _scai_target is None or not hasattr(_scai_target, "uns"):
            return
        _scai_use_raw = _scai_kwargs.get("use_raw")
        if _scai_use_raw is None:
            _scai_use_raw = getattr(_scai_target, "raw", None) is not None
        _scai_use_raw = bool(_scai_use_raw)
        _scai_layer = _scai_kwargs.get("layer")
        if _scai_use_raw and _scai_layer is not None:
            return
        if _scai_use_raw:
            _scai_raw = getattr(_scai_target, "raw", None)
            if _scai_raw is None:
                return
            _scai_axis_names = _scai_expression_var_names(_scai_raw)
            _scai_axis_source = "adata.raw.var_names"
            _scai_matrix_source = "adata.raw.X"
        else:
            _scai_axis_names = _scai_expression_var_names(_scai_target)
            _scai_axis_source = "adata.var_names"
            _scai_matrix_source = (
                "adata.layers[" + repr(str(_scai_layer)) + "]"
                if _scai_layer is not None else "adata.X"
            )
        if not _scai_axis_names:
            return
        _scai_mask, _scai_mask_source = _scai_expression_background_mask(
            _scai_target,
            _scai_kwargs.get("mask_var"),
            _scai_axis_names,
            _scai_use_raw,
        )
        if _scai_mask is _scai_expression_background_missing:
            return
        _scai_selected = (
            _scai_axis_names if _scai_mask is None
            else [
                name for name, keep in zip(_scai_axis_names, _scai_mask)
                if keep
            ]
        )
        _scai_universe = []
        _scai_seen = set()
        for _scai_name in _scai_selected:
            _scai_symbol = str(_scai_name).strip().upper()
            if _scai_symbol and _scai_symbol not in _scai_seen:
                _scai_seen.add(_scai_symbol)
                _scai_universe.append(_scai_symbol)
        if not _scai_universe:
            return
        _scai_key = _scai_kwargs.get("key_added") or "rank_genes_groups"
        try:
            _scai_uns = _scai_target.uns
        except Exception:
            return
        _scai_entry = (
            _scai_uns.get(_scai_key) if hasattr(_scai_uns, "get") else None
        )
        if not isinstance(_scai_entry, dict):
            # Do not replace a missing/foreign uns entry: without the ranking
            # record there is nothing reliable to attach metadata to.
            return
        _scai_mask_var = _scai_kwargs.get("mask_var")
        _scai_entry["scai_rank_background_v1"] = {{
            "method_version": "rank_background_v1",
            "axis": "raw" if _scai_use_raw else "var",
            "gene_axis": "raw" if _scai_use_raw else "var",
            "axis_source": _scai_axis_source,
            "mask_source": _scai_mask_source,
            "matrix_source": _scai_matrix_source,
            "background_source": _scai_axis_source,
            "use_raw": _scai_use_raw,
            "layer": _scai_layer,
            "mask_var": (
                _scai_mask_var
                if _scai_mask_var is None or isinstance(_scai_mask_var, str)
                else "mask_array"
            ),
            "background_size": len(_scai_universe),
            "universe_size": len(_scai_universe),
            "universe": _scai_universe,
        }}
    except Exception:
        # Provenance must never turn a successful analysis call into a failure.
        return

def {_RUNTIME_CALL_HELPER}(
    _scai_callable, _scai_call_hint, *args, **kwargs
):
    _scai_call_name = _scai_expression_callable_kind(
        _scai_callable, _scai_call_hint
    )
    if _scai_call_name is None:
        return _scai_callable(*args, **kwargs)
    _scai_args, _scai_kwargs = args, kwargs
    if isinstance(_scai_callable, _scai_functools.partial):
        _scai_args = _scai_callable.args + args
        _scai_kwargs = {{**(_scai_callable.keywords or {{}}), **kwargs}}
    if _scai_args:
        _scai_obj = _scai_args[0]
    else:
        _scai_obj = next((_scai_kwargs[key] for key in ("adata", "X", "data")
                          if key in _scai_kwargs), None)
    if _scai_obj is None:
        raise ValueError(
            "Expression contract could not resolve the runtime input for "
            + str(_scai_call_name) + "."
        )
    _scai_validate_expression_contract(
        _scai_obj,
        _scai_call_name,
        _scai_kwargs.get("layer"),
        emit=True,
        _scai_call_name=_scai_call_name,
        _scai_use_raw=_scai_kwargs.get("use_raw"),
    )
    _scai_result = _scai_callable(*args, **kwargs)
    if _scai_call_name == "rank_genes_groups":
        _scai_expression_record_rank_background(
            _scai_obj, _scai_kwargs, _scai_result
        )
    return _scai_result

def {_RUNTIME_CALL_RESOLVER}(_scai_callable):
    # Ordinary callables must run in the user's frame, especially namespace
    # builtins reached through aliases. Keep the existing dispatcher for
    # sensitive operations and for previously instrumented runtime functions.
    if _scai_expression_callable_kind(_scai_callable) is None:
        return _scai_callable

    def _scai_checked_call(*args, **kwargs):
        return {_RUNTIME_CALL_HELPER}(_scai_callable, None, *args, **kwargs)

    return _scai_checked_call
"""


def build_expression_runtime_code() -> str:
    """Return trusted helpers that validate the actual sensitive-call input."""
    return _EXPRESSION_RUNTIME_CODE
