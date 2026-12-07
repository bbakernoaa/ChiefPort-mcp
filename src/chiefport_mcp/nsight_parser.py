import hashlib
import json
import math
from pathlib import Path
from typing import Any

_NAME_KEYS = ("Name", "Kernel Name", "Range", "Operation", "Direction", "API Name", "Symbol")
_TIME_NS_KEYS = ("Total Time (ns)", "Total Time", "Duration (ns)", "Projected Duration (ns)")
_TIME_MS_KEYS = ("Total Time (ms)", "Total time (ms)", "Total Time (msec)")
_PCT_KEYS = ("Time (%)", "Time%", "Time")
_COUNT_KEYS = ("Instances", "Count", "Num Calls", "Operations")

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()

def _pick_str(row: dict[str, Any], keys: tuple[str, ...]) -> str:
    for k in keys:
        if k in row and row[k] is not None:
            val = str(row[k]).strip()
            if val:
                return val
    return ""

def _pick_float(row: dict[str, Any], keys: tuple[str, ...]) -> float | None:
    for k in keys:
        if k in row and row[k] is not None:
            raw = str(row[k]).replace(",", "").replace("%", "").strip()
            try:
                value = float(raw)
                if not math.isfinite(value):
                    raise ValueError(f"Non-finite numeric value in report: {raw}")
                return value
            except ValueError:
                if raw.lower() in {"nan", "inf", "+inf", "-inf", "infinity", "+infinity", "-infinity"}:
                    raise
                continue
    return None

def _load_json_or_jsonl_objects(path: Path) -> list[dict[str, Any]]:
    raw_text = path.read_text(encoding="utf-8").strip()
    if not raw_text:
        return []

    # Support `nsys stats --format json` (top-level JSON array or dict wrapping rows)
    if raw_text.startswith("["):
        try:
            parsed = json.loads(raw_text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON array in {path.name}: {exc}") from exc
        if isinstance(parsed, list):
            return [item for item in parsed if isinstance(item, dict)]

    # Support `nsys stats --format jsonl` (one JSON object per line)
    objs: list[dict[str, Any]] = []
    for line_no, raw_line in enumerate(raw_text.splitlines(), 1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            obj = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON on line {line_no} of {path.name}: {exc}") from exc
        if isinstance(obj, dict):
            if "data" in obj and isinstance(obj["data"], list):
                objs.extend(item for item in obj["data"] if isinstance(item, dict))
            else:
                objs.append(obj)
        elif isinstance(obj, list):
            objs.extend(item for item in obj if isinstance(item, dict))
    return objs

def parse_nsys_stats_jsonl(path: Path, top_n: int = 10) -> dict[str, Any]:
    """Parse `nsys stats --format json` or `--format jsonl` summary output into normalized rows and totals."""
    if not path.is_file() or path.stat().st_size == 0:
        raise ValueError(f"Nsight JSON/JSONL stats file missing or empty: {path}")

    raw_objs = _load_json_or_jsonl_objects(path)
    rows: list[dict[str, Any]] = []
    for obj in raw_objs:
        name = _pick_str(obj, _NAME_KEYS)
        time_ns = _pick_float(obj, _TIME_NS_KEYS)
        time_ms = _pick_float(obj, _TIME_MS_KEYS)
        if time_ms is None and time_ns is not None:
            time_ms = time_ns / 1e6
        if not name or time_ms is None or time_ms < 0:
            continue

        pct = _pick_float(obj, _PCT_KEYS)
        instances = _pick_float(obj, _COUNT_KEYS)
        rows.append(
            {
                "name": name,
                "total_time_ms": time_ms,
                "pct_time": pct,
                "instances": int(instances) if instances is not None else 1,
            }
        )

    if not rows:
        raise ValueError(
            f"No valid timing rows found in {path.name}. Expected keys like 'Total Time (ns)'/'Total Time' "
            "and 'Name'/'Kernel Name'/'Operation'/'Direction'."
        )

    total_ms = sum(r["total_time_ms"] for r in rows)
    for r in rows:
        if r["pct_time"] is None:
            r["pct_time"] = (100.0 * r["total_time_ms"] / total_ms) if total_ms > 0 else 0.0

    rows.sort(key=lambda x: x["total_time_ms"], reverse=True)
    return {
        "source_file": str(path),
        "sha256": sha256_file(path),
        "mtime_ns": path.stat().st_mtime_ns,
        "total_time_ms": total_ms,
        "row_count": len(rows),
        "top_rows": rows[:top_n],
        "all_rows": rows,
    }

def parse_nsys_memcpy_jsonl(path: Path) -> dict[str, Any]:
    """Parse `cuda_gpu_mem_time_sum` JSON/JSONL and separate Host-to-Device and Device-to-Host time."""
    parsed = parse_nsys_stats_jsonl(path, top_n=20)
    h2d_ms = 0.0
    d2h_ms = 0.0
    d2d_ms = 0.0
    other_ms = 0.0

    for row in parsed["all_rows"]:
        op = row["name"].lower()
        ms = float(row["total_time_ms"])
        if "host-to-device" in op or "htod" in op or "h2d" in op:
            h2d_ms += ms
        elif "device-to-host" in op or "dtoh" in op or "d2h" in op:
            d2h_ms += ms
        elif "device-to-device" in op or "dtod" in op or "d2d" in op:
            d2d_ms += ms
        else:
            other_ms += ms

    return {
        "source_file": parsed["source_file"],
        "sha256": parsed["sha256"],
        "mtime_ns": parsed["mtime_ns"],
        "h2d_ms": h2d_ms,
        "d2h_ms": d2h_ms,
        "d2d_ms": d2d_ms,
        "other_mem_ms": other_ms,
        "host_device_transfer_ms": h2d_ms + d2h_ms,
        "top_rows": parsed["top_rows"],
    }
