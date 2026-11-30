"""Trusted, bounded kernel-state probe for bioinformatics working memory."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import logging
from typing import Any, Dict, List, Optional

from ...utils.expression_contract_parts.kernel import build_expression_runtime_code

logger = logging.getLogger(__name__)

MARKER = "__SCAI_WORKING_MEMORY_V1__:"
PROBE_VERSION = 1
MAX_ANNDATA_DETAIL = 64
MAX_OTHER_DETAIL = 128
MAX_OBJECT_NAMES = 512
MAX_OBS_COLUMNS = 60
MAX_VAR_COLUMNS = 30
MAX_KEY_NAMES = 60
MAX_FIRST_VALUES = 5
MAX_VALUE_HASHES = 40
MAX_JSON_CHARS = 96_000
MAX_EXPRESSION_OBJECTS = 32
MAX_DESIGN_SAMPLES = 500
MAX_DESIGN_SAMPLE_CHARS = 300
MAX_DESIGN_VIEWS = 128


@dataclass
class ProbeOutcome:
    status: str
    probe: Optional[Dict[str, Any]] = None
    reason: str = ""

    @property
    def ok(self) -> bool:
        return self.status == "ok" and isinstance(self.probe, dict)

    @property
    def complete(self) -> bool:
        return bool(self.ok and self.probe.get("complete"))


def _probe_source(spec: Dict[str, Any]) -> str:
    spec_json = json.dumps(spec, sort_keys=True, separators=(",", ":"))
    runtime = build_expression_runtime_code()
    return runtime + f"""
import json as _scai_wm_json
import hashlib as _scai_wm_hashlib
import anndata as _scai_wm_ad
import numpy as _scai_wm_np
import pandas as _scai_wm_pd
import types as _scai_wm_types

_scai_wm_spec = _scai_wm_json.loads({spec_json!r})
_scai_wm_managed = set(_scai_wm_spec.get("managed_names") or [])
_scai_wm_maps = list(_scai_wm_spec.get("design_maps") or [])
_scai_wm_clusters = dict(_scai_wm_spec.get("cluster_columns") or {{}})
_scai_wm_spec_truncated = bool(_scai_wm_spec.get("spec_truncated"))
_scai_wm_null = "\\x00__SCAI_NULL__"

def _scai_wm_kind(_o):
    if isinstance(_o, _scai_wm_ad.AnnData):
        return "anndata"
    if isinstance(_o, (_scai_wm_pd.DataFrame, _scai_wm_pd.Series)):
        return "dataframe"
    if isinstance(_o, _scai_wm_np.ndarray):
        return "array"
    _mod = type(_o).__module__.split(".", 1)[0]
    if _mod in ("scipy",) and hasattr(_o, "shape"):
        return "array"
    return "other"

def _scai_wm_short(_v, _n=200):
    try:
        _s = str(_v)
    except Exception:
        _s = "<unprintable>"
    return _s[:_n]

def _scai_wm_hash_values(_values):
    try:
        _idx = _scai_wm_pd.Index(_values)
        _h = _scai_wm_pd.util.hash_pandas_object(_idx, index=False)
        _d = _scai_wm_hashlib.sha256()
        _d.update(str(_idx.dtype).encode("utf-8", "surrogatepass"))
        _d.update(_h.values.tobytes())
        return _d.hexdigest()
    except Exception:
        _d = _scai_wm_hashlib.sha256()
        for _v in _values:
            if _v is None or (_scai_wm_pd.isna(_v) if not isinstance(_v, (list, dict)) else False):
                _b = _scai_wm_null.encode("utf-8")
            else:
                _b = str(_v).encode("utf-8", "surrogatepass")
            _d.update(len(_b).to_bytes(8, "big"))
            _d.update(_b)
        return _d.hexdigest()

def _scai_wm_series_hash(_series):
    try:
        _d = _scai_wm_hashlib.sha256()
        _d.update(str(_series.dtype).encode("utf-8", "surrogatepass"))
        _h = _scai_wm_pd.util.hash_pandas_object(_series, index=False)
        _d.update(_h.values.tobytes())
        return _d.hexdigest()
    except Exception:
        return _scai_wm_hash_values(list(_series))

def _scai_wm_axis_hash(_labels):
    return _scai_wm_hash_values(list(_labels))

def _scai_wm_design_view(_samples, _group_values=None):
    _labels = _scai_wm_pd.Series([str(_v) for _v in _samples], dtype=object)
    _long = _labels.str.len() > {MAX_DESIGN_SAMPLE_CHARS}
    if _long.any():
        _hashes = {{
            _s: "sha256:" + _scai_wm_hashlib.sha256(_s.encode("utf-8", "surrogatepass")).hexdigest()
            for _s in _labels[_long].unique()
        }}
        _labels.loc[_long] = _labels[_long].map(_hashes)
    _codes, _unique = _scai_wm_pd.factorize(_labels, sort=False)
    _keep = _codes < {MAX_DESIGN_SAMPLES}
    _counts = dict(zip(_unique[:{MAX_DESIGN_SAMPLES}], _scai_wm_np.bincount(_codes[_keep]).tolist()))
    _omitted = int((~_keep).sum())
    _groups = {{}}
    if _group_values is not None:
        _pairs = _scai_wm_pd.DataFrame({{
            "sample": _labels, "group": [str(_v) for _v in _group_values],
        }})[_keep].drop_duplicates()
        for _sid, _group in _pairs.groupby("sample", sort=False)["group"]:
            _groups[_sid] = _group.iloc[:8].tolist()
    return _counts, _groups, _omitted, not (_long.any() or _omitted)

def _scai_wm_design_views(_name, _o, _kind):
    _views = []
    for _map in _scai_wm_maps:
        _key = dict(_map.get("sample_key") or {{}})
        _kind_key = str(_key.get("kind") or "")
        _value = str(_key.get("value") or "")
        _named = str(_map.get("object_name") or "") == _name
        _samples = None
        _groups = {{}}
        _measurable = False
        _matched_by = None
        try:
            if _kind == "anndata" and _kind_key == "obs_column":
                if _value and _value in _o.obs.columns:
                    _samples = list(_o.obs[_value])
                    _measurable = True
            elif _kind == "anndata" and _kind_key == "barcode_suffix":
                _sep = _value
                _parts = []
                for _n in _o.obs_names:
                    _s = str(_n)
                    if _sep and _sep in _s:
                        _left, _right = _s.rsplit(_sep, 1)
                        _parts.append(_right if _right else None)
                    else:
                        _parts.append(None)
                if _parts and all(_p is not None for _p in _parts):
                    _samples = _parts
                    _measurable = True
            elif _kind in ("dataframe", "array") and _kind_key == "matrix_axis":
                if _kind == "dataframe":
                    if _value == "rows":
                        _samples = list(_o.index)
                        _measurable = True
                    elif _value == "columns":
                        _samples = list(_o.columns)
                        _measurable = True
                elif _kind_key == "matrix_axis" and _value in ("rows", "columns"):
                    _measurable = False
            if _measurable and _samples is not None:
                _gkey = str(_map.get("group_key") or "")
                # Group columns are read positionally and aligned once with the
                # sample rows; without a DesignMap group key nothing is grouped.
                _group_values = None
                if _gkey and _kind == "anndata" and _gkey in _o.obs.columns:
                    _group_values = _o.obs[_gkey]
                _counts, _groups, _omitted_samples, _view_complete = (
                    _scai_wm_design_view(_samples, _group_values)
                )
                _matched_by = "named_object" if _named else "key_present"
                _views.append({{
                    "map_id": str(_map.get("map_id") or ""),
                    "matched_by": _matched_by,
                    "measurable": True,
                    "bulk_axis": bool(_kind_key == "matrix_axis"),
                    "complete": bool(_view_complete),
                    "omitted_samples": int(_omitted_samples),
                    "samples": _counts,
                    "sample_groups": _groups,
                }})
            elif _named:
                _views.append({{
                    "map_id": str(_map.get("map_id") or ""),
                    "matched_by": "named_object",
                    "measurable": False,
                    "bulk_axis": bool(_kind_key == "matrix_axis"),
                    "complete": False,
                    "samples": {{}},
                    "sample_groups": {{}},
                }})
        except Exception as _exc:
            if _named:
                _views.append({{
                    "map_id": str(_map.get("map_id") or ""),
                    "matched_by": "named_object",
                    "measurable": False,
                    "samples": {{}},
                    "sample_groups": {{}},
                    "error": _scai_wm_short(_exc, 120),
                }})
    return _views

def _scai_wm_value_hashes(_name, _o):
    _hashes = {{}}
    _missing = []
    _truncated = False
    _required = []
    for _map in _scai_wm_maps:
        _named = str(_map.get("object_name") or "") == _name
        _mk = dict(_map.get("sample_key") or {{}})
        _kind = str(_mk.get("kind") or "")
        _val = str(_mk.get("value") or "")
        _mid = str(_map.get("map_id") or "")
        if _kind == "obs_column" and _val:
            if _named:
                _required.append(_val)
            if _val in _o.obs.columns:
                _hashes["design:" + _mid + ":sample"] = _scai_wm_series_hash(_o.obs[_val])
            elif _named:
                _missing.append("obs:" + _val)
        elif _kind == "barcode_suffix" and _val:
            _parts = []
            for _n in _o.obs_names:
                _s = str(_n)
                if _val in _s:
                    _parts.append(_s.rsplit(_val, 1)[1])
                else:
                    _parts.append(None)
            if _parts and all(_p is not None for _p in _parts):
                _hashes["design:" + _mid + ":sample"] = _scai_wm_hash_values(_parts)
            elif _named:
                _missing.append("barcode_suffix")
        _gkey = str(_map.get("group_key") or "")
        if _gkey and _gkey in _o.obs.columns:
            _hashes["design:" + _mid + ":group"] = _scai_wm_series_hash(_o.obs[_gkey])
        elif _gkey and _named:
            _missing.append("obs:" + _gkey)
    _cols = list(_o.obs.columns)
    _required_names = [c for c in list(_scai_wm_clusters.get(_name) or []) + _required if c in _cols]
    _ordered = []
    for _c in _required_names + sorted([c for c in _cols if c not in _required_names]):
        if _c not in _ordered:
            _ordered.append(_c)
    for _c in _ordered:
        _key = "obs:" + str(_c)
        if _key in _hashes or "design:" in _key:
            continue
        if len(_hashes) >= {MAX_VALUE_HASHES}:
            _truncated = True
            break
        try:
            _hashes[_key] = _scai_wm_series_hash(_o.obs[_c])
        except Exception:
            _missing.append(_key)
    return _hashes, _missing, _truncated

def _scai_wm_obs_columns(_o):
    _out = []
    _truncated = len(list(_o.obs.columns)) > {MAX_OBS_COLUMNS}
    for _c in list(_o.obs.columns)[:{MAX_OBS_COLUMNS}]:
        _s = _o.obs[_c]
        _entry = {{"name": str(_c), "dtype": _scai_wm_short(_s.dtype, 40)}}
        try:
            _n = int(_s.nunique(dropna=False))
            _entry["n_categories"] = _n
            if _n <= 1000:
                _vals = list(_s.astype("string").head({MAX_FIRST_VALUES}))
                _entry["first_values"] = [_scai_wm_short(_v, 80) for _v in _vals]
        except Exception:
            pass
        _out.append(_entry)
    return _out, _truncated

def _scai_wm_key_names(_keys):
    _all = sorted(str(_k) for _k in _keys)
    return _all[:{MAX_KEY_NAMES}], len(_all) > {MAX_KEY_NAMES}

_scai_wm_names = []
_scai_wm_objects = []
_scai_wm_views = []
_scai_wm_anndata_details = 0
_scai_wm_other_details = 0
_scai_wm_seen = {{}}
_scai_wm_truncated = False
_scai_wm_omitted = 0
for _name, _o in list(globals().items()):
    if _name.startswith("_") or _name in _scai_wm_managed:
        continue
    if isinstance(_o, (_scai_wm_types.ModuleType, type)) or callable(_o):
        continue
    _kind = _scai_wm_kind(_o)
    if len(_scai_wm_names) >= {MAX_OBJECT_NAMES}:
        _scai_wm_truncated = True
        _scai_wm_omitted += 1
        continue
    _scai_wm_names.append(_name)
    _oid = id(_o)
    _entry = {{"name": _name, "kind": _kind, "object_token": str(_oid)}}
    try:
        _shape = list(getattr(_o, "shape", ()) or ())
        _entry["shape"] = [int(_x) for _x in _shape]
    except Exception:
        _entry["shape"] = []
    if _kind == "anndata":
        if _scai_wm_anndata_details >= {MAX_ANNDATA_DETAIL}:
            _scai_wm_truncated = True
            _entry["detail_omitted"] = True
            _entry["complete"] = False
            _scai_wm_objects.append(_entry)
            continue
        _scai_wm_anndata_details += 1
        _complete = True
        try:
            _obs, _obs_trunc = _scai_wm_obs_columns(_o)
            _entry["obs_columns"] = _obs
            if _obs_trunc: _complete = False
            _var = []
            for _c in list(_o.var.columns)[:{MAX_VAR_COLUMNS}]:
                _var.append({{"name": str(_c), "dtype": _scai_wm_short(_o.var[_c].dtype, 40)}})
            if len(list(_o.var.columns)) > {MAX_VAR_COLUMNS}: _complete = False
            _entry["var_columns"] = _var
            _keysets = {{}}
            for _ns, _keys in (("obs", _o.obs.columns), ("var", _o.var.columns),
                               ("obsm", _o.obsm.keys()), ("obsp", _o.obsp.keys()),
                               ("uns", _o.uns.keys()), ("layers", _o.layers.keys())):
                _vals, _tr = _scai_wm_key_names(_keys)
                _keysets[_ns] = _vals
                if _tr: _complete = False
            _entry["key_sets"] = _keysets
            _entry["raw_present"] = _o.raw is not None
            _entry["log1p_present"] = "log1p" in getattr(_o, "uns", {{}})
            try:
                _contract = _scai_validate_expression_contract(
                    _o, _name, None, emit=False, raise_on_invalid=False,
                )
                _entry["scale_class"] = str(_contract.get("scale") or "unknown")
            except Exception:
                _entry["scale_class"] = "unknown"
                _complete = False
            _hashes, _missing, _htrunc = _scai_wm_value_hashes(_name, _o)
            _entry["value_hashes"] = _hashes
            _entry["missing_required_hashes"] = _missing[:40]
            if _missing or _htrunc: _complete = False
            _entry["hash_complete"] = not (_missing or _htrunc)
            _entry["design_views"] = _scai_wm_design_views(_name, _o, _kind)
            for _v in _entry["design_views"]:
                if _v.get("complete") is False:
                    _complete = False
                    _scai_wm_truncated = True
                if _v.get("measurable") or _v.get("matched_by") == "named_object":
                    _scai_wm_views.append(dict(_v, object_name=_name))
        except Exception as _exc:
            _entry["error"] = _scai_wm_short(_exc, 160)
            _complete = False
        _entry["complete"] = bool(_complete)
        if not _complete: _scai_wm_truncated = True
        _scai_wm_objects.append(_entry)
    elif _kind in ("dataframe", "array"):
        if _scai_wm_other_details >= {MAX_OTHER_DETAIL}:
            _scai_wm_truncated = True
            _entry["detail_omitted"] = True
            _entry["complete"] = False
            _scai_wm_objects.append(_entry)
            continue
        _scai_wm_other_details += 1
        try:
            if _kind == "dataframe":
                _entry["index"] = [_scai_wm_short(_v, 80) for _v in list(_o.index)[:20]]
                _entry["columns"] = [_scai_wm_short(_v, 80) for _v in list(_o.columns)[:20]]
            _entry["design_views"] = _scai_wm_design_views(_name, _o, _kind)
            for _v in _entry["design_views"]:
                if _v.get("complete") is False:
                    _entry["complete"] = False
                    _scai_wm_truncated = True
                if _v.get("measurable") or _v.get("matched_by") == "named_object":
                    _scai_wm_views.append(dict(_v, object_name=_name))
        except Exception as _exc:
            _entry["error"] = _scai_wm_short(_exc, 160)
            _entry["complete"] = False
            _scai_wm_truncated = True
        else:
            _entry.setdefault("complete", True)
        _scai_wm_objects.append(_entry)
    else:
        # Other live public values are inventoried but never inspected or
        # serialized by value.
        _entry["complete"] = True
        _scai_wm_objects.append(_entry)

_scai_wm_omitted_views = 0
if len(_scai_wm_views) > {MAX_DESIGN_VIEWS}:
    _scai_wm_omitted_views = len(_scai_wm_views) - {MAX_DESIGN_VIEWS}
    _scai_wm_views = _scai_wm_views[:{MAX_DESIGN_VIEWS}]
    _scai_wm_truncated = True

_scai_wm_payload = {{
    "probe_version": {PROBE_VERSION},
    "ok": True,
    "complete": (
        not _scai_wm_truncated
        and not _scai_wm_omitted
        and not _scai_wm_spec_truncated
        and len(_scai_wm_objects) == len(_scai_wm_names)
    ),
    "object_names": _scai_wm_names,
    "objects": _scai_wm_objects,
    "design_views": _scai_wm_views,
    "omitted_object_count": (
        _scai_wm_omitted + max(0, len(_scai_wm_names) - len(_scai_wm_objects))
    ),
    "omitted_design_view_count": int(_scai_wm_omitted_views),
    "truncated": bool(_scai_wm_truncated),
}}
_scai_wm_text = _scai_wm_json.dumps(_scai_wm_payload, sort_keys=True, default=str)
if len(_scai_wm_text) > {MAX_JSON_CHARS}:
    _scai_wm_payload["truncated"] = True
    _scai_wm_payload["complete"] = False
    while len(_scai_wm_text) > {MAX_JSON_CHARS} and _scai_wm_payload["objects"]:
        _scai_wm_payload["objects"].pop()
        _scai_wm_payload["omitted_object_count"] += 1
        _scai_wm_text = _scai_wm_json.dumps(_scai_wm_payload, sort_keys=True, default=str)
    while len(_scai_wm_text) > {MAX_JSON_CHARS} and _scai_wm_payload["design_views"]:
        _scai_wm_payload["design_views"].pop()
        _scai_wm_payload["omitted_design_view_count"] = (
            _scai_wm_payload.get("omitted_design_view_count", 0) + 1
        )
        _scai_wm_text = _scai_wm_json.dumps(_scai_wm_payload, sort_keys=True, default=str)
    while len(_scai_wm_text) > {MAX_JSON_CHARS} and _scai_wm_payload["object_names"]:
        # At this point every detail is already counted as omitted. Removing
        # a remaining inventory name must not double-count that object.
        _scai_wm_payload["object_names"].pop()
        _scai_wm_text = _scai_wm_json.dumps(_scai_wm_payload, sort_keys=True, default=str)
print({MARKER!r} + _scai_wm_text)
"""


def build_probe_code(spec: Optional[Dict[str, Any]] = None) -> str:
    return _probe_source(dict(spec or {}))


def parse_working_memory_probe(output: str) -> Optional[Dict[str, Any]]:
    for line in reversed(str(output or "").splitlines()):
        if not line.startswith(MARKER):
            continue
        if len(line) - len(MARKER) > MAX_JSON_CHARS:
            return None
        try:
            payload = json.loads(line[len(MARKER):])
        except (json.JSONDecodeError, TypeError):
            return None
        if not isinstance(payload, dict):
            return None
        if payload.get("probe_version") != PROBE_VERSION or payload.get("ok") is not True:
            return None
        for key in ("object_names", "objects", "design_views"):
            if not isinstance(payload.get(key), list):
                return None
        if not isinstance(payload.get("complete"), bool):
            return None
        if not isinstance(payload.get("truncated"), bool):
            return None
        omitted = payload.get("omitted_object_count")
        if not isinstance(omitted, int) or isinstance(omitted, bool) or omitted < 0:
            return None
        if not all(isinstance(name, str) for name in payload["object_names"]):
            return None
        if len(set(payload["object_names"])) != len(payload["object_names"]):
            return None
        for obj in payload["objects"]:
            if not isinstance(obj, dict):
                return None
            if not isinstance(obj.get("name"), str) or not isinstance(obj.get("kind"), str):
                return None
            token = obj.get("object_token")
            if token is not None and not isinstance(token, str):
                return None
            if not isinstance(obj.get("shape"), list):
                return None
            if not all(
                isinstance(value, int) and not isinstance(value, bool)
                for value in obj["shape"]
            ):
                return None
            if not isinstance(obj.get("complete"), bool):
                return None
            if any(
                not isinstance(value, int) or isinstance(value, bool) or value < 0
                for value in obj["shape"]
            ):
                return None
            if obj.get("kind") == "anndata":
                if obj["complete"] and not {"key_sets", "value_hashes"} <= obj.keys():
                    return None
                if not isinstance(obj.get("key_sets", {}), dict):
                    return None
                if not isinstance(obj.get("value_hashes", {}), dict):
                    return None
                if not all(
                    isinstance(k, str) and isinstance(v, str)
                    for k, v in obj.get("value_hashes", {}).items()
                ):
                    return None
                if not all(
                    isinstance(values, list)
                    and all(isinstance(v, str) for v in values)
                    for values in obj.get("key_sets", {}).values()
                ):
                    return None
                if not isinstance(obj.get("hash_complete", True), bool):
                    return None
                if obj["complete"] and not obj.get("hash_complete", True):
                    return None
            for key in ("obs_columns", "var_columns"):
                columns = obj.get(key, [])
                if not isinstance(columns, list) or not all(
                    isinstance(column, dict)
                    and isinstance(column.get("name"), str)
                    and isinstance(column.get("dtype"), str)
                    for column in columns
                ):
                    return None
            if not isinstance(obj.get("design_views", []), list):
                return None
        if payload.get("complete"):
            if omitted != 0 or payload["truncated"]:
                return None
            if len(payload["object_names"]) != len(payload["objects"]):
                return None
            if set(payload["object_names"]) != {
                str(obj.get("name")) for obj in payload["objects"]
            }:
                return None
            if any(obj.get("complete") is not True for obj in payload["objects"]):
                return None
        views = [*payload["design_views"], *[
            view for obj in payload["objects"] for view in obj.get("design_views", [])
        ]]
        for view in views:
            if not isinstance(view, dict):
                return None
            if not isinstance(view.get("map_id"), str):
                return None
            if not isinstance(view.get("measurable"), bool):
                return None
            if view.get("samples") is not None and not isinstance(view.get("samples"), dict):
                return None
            if not all(
                isinstance(k, str) and isinstance(v, int) and not isinstance(v, bool) and v >= 0
                for k, v in (view.get("samples") or {}).items()
            ):
                return None
            groups = view.get("sample_groups", {})
            if not isinstance(groups, dict) or not all(
                isinstance(key, str) and isinstance(labels, list)
                and all(isinstance(label, str) for label in labels)
                for key, labels in groups.items()
            ):
                return None
            if payload["complete"] and view.get("complete") is False:
                return None
            if "complete" in view and not isinstance(view["complete"], bool):
                return None
            if "omitted_samples" in view and (
                not isinstance(view["omitted_samples"], int)
                or isinstance(view["omitted_samples"], bool)
                or view["omitted_samples"] < 0
            ):
                return None
            if "object_name" in view and not isinstance(view["object_name"], str):
                return None
        return payload
    return None


async def probe_kernel(sandbox, spec: Optional[Dict[str, Any]] = None) -> ProbeOutcome:
    if sandbox is None:
        return ProbeOutcome("unknown", reason="sandbox unavailable")
    try:
        result = await sandbox.execute(
            build_probe_code(spec),
            records_history=False,
            skip_safety_check=True,
            mutates_namespace=False,
        )
    except Exception as exc:  # noqa: BLE001
        return ProbeOutcome("unknown", reason=f"probe execution failed: {type(exc).__name__}")
    if getattr(result, "error", None):
        return ProbeOutcome("unknown", reason="probe execution returned an error")
    parsed = parse_working_memory_probe(getattr(result, "output", "") or "")
    if parsed is None:
        return ProbeOutcome("unknown", reason="probe marker missing or malformed")
    return ProbeOutcome("ok", probe=parsed, reason="")


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)


def fingerprint_from_object(obj: Dict[str, Any]) -> Dict[str, Any]:
    payload = {
        "object_name": str(obj.get("name") or ""),
        "kind": "anndata",
        "shape": [int(x) for x in (obj.get("shape") or [])],
        "key_sets": {
            str(k): sorted(str(v) for v in (vals or []))
            for k, vals in dict(obj.get("key_sets") or {}).items()
        },
        "scale_class": obj.get("scale_class"),
        "raw_present": bool(obj.get("raw_present")),
        "log1p_present": bool(obj.get("log1p_present")),
        "value_hashes": {
            str(k): str(v) for k, v in dict(obj.get("value_hashes") or {}).items()
        },
    }
    payload["digest"] = hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()
    return payload


def objects_by_name(probe: Optional[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    return {
        str(obj.get("name")): obj
        for obj in ((probe or {}).get("objects") or [])
        if isinstance(obj, dict) and obj.get("name")
    }
