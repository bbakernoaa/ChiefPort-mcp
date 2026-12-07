import re
import math
from pathlib import Path
from typing import Any, Literal
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from chiefport_mcp.fortran_scanner import audit_fortran_file
from chiefport_mcp.nsight_parser import parse_nsys_memcpy_jsonl, parse_nsys_stats_jsonl, sha256_file
from chiefport_mcp.profiles import DEVICE_BACKENDS, FP_MODES, HOST_BACKENDS, TargetProfile

_CPP_COMMENT_RE = re.compile(r"//.*?$|/\*.*?\*/", re.MULTILINE | re.DOTALL)
_FORTRAN_COMMENT_RE = re.compile(r"!.*?$", re.MULTILINE)
_FORTRAN_EXTS = {".f", ".for", ".f90", ".f95", ".f03", ".f08", ".F", ".F90"}
_UNCONDITIONAL_DEEP_COPY_RE = re.compile(r"\bKokkos::deep_copy\s*\(")
_PORTABLE_MIRROR_COPY_RE = re.compile(r"\bcreate_mirror_view_and_copy\s*\(|\bDualView\b")
_HARDCODED_TEAM_SIZE_RE = re.compile(
    r"\bTeamPolicy\s*(?:<[^>]*>)?\s*\([^,()]+,\s*(\d+)"
)
_STD_MATH_IEEE_HAZARD_RE = re.compile(r"\bstd::(isnan|isinf|isfinite)\s*\(")

_CANONICAL_BACKENDS = {
    b.lower(): b for b in (*HOST_BACKENDS, *DEVICE_BACKENDS)
}
_HOST_SET = set(HOST_BACKENDS)
_DEVICE_SET = set(DEVICE_BACKENDS)

class _StrictEvidence(BaseModel):
    model_config = ConfigDict(extra="allow", str_strip_whitespace=True)

def _reject_bool_as_float(v: Any) -> Any:
    if isinstance(v, bool):
        raise ValueError("Boolean is not a valid numeric value.")
    return v

def _reject_bool_as_int(v: Any) -> Any:
    if isinstance(v, bool):
        raise ValueError("Boolean is not a valid integer value.")
    return v

class BaselineEvidence(_StrictEvidence):
    report_path: str = Field(min_length=1)
    workload_id: str = Field(min_length=1)
    stats_jsonl_path: str | None = None
    baseline_runtime_ms: float | None = Field(default=None, gt=0.0, allow_inf_nan=False)
    fp_mode: Literal["ieee754_strict", "ieee754_fma"] = "ieee754_strict"
    compiler_flags_fortran: str = Field(min_length=1)
    cpu_threads: int | None = Field(default=None, gt=0)
    _no_bool = field_validator("baseline_runtime_ms", mode="before")(_reject_bool_as_float)
    _no_bool_int = field_validator("cpu_threads", mode="before")(_reject_bool_as_int)

class HotspotEvidence(_StrictEvidence):
    kernel_name: str = Field(min_length=1)
    pct_total_time: float | None = Field(default=None, gt=0.0, le=100.0, allow_inf_nan=False)
    bottleneck: Literal["compute", "memory", "latency"]
    _no_bool = field_validator("pct_total_time", mode="before")(_reject_bool_as_float)

class InteropAuditEvidence(_StrictEvidence):
    fortran_file: str = Field(min_length=1)
    subroutine_name: str = Field(min_length=1)
    indexing_strategy: str = Field(min_length=1)
    blocker_mitigation: str | None = None
    hotspot_mapping: str | None = None

class TranslationEvidence(_StrictEvidence):
    modified_files: list[str] = Field(min_length=1)
    kokkos_constructs: list[str] = Field(min_length=1)
    uses_iso_c_binding: bool = Field(strict=True)
    layout_strategy: str = Field(min_length=3)
    allow_backend_specific_space: bool = Field(default=False, strict=True)
    backend_specific_justification: str | None = None

    @field_validator("modified_files", "kokkos_constructs")
    @classmethod
    def _non_empty_items(cls, items: list[str]) -> list[str]:
        cleaned = [item.strip() for item in items if isinstance(item, str) and item.strip()]
        if len(cleaned) != len(items):
            raise ValueError("List entries must be non-empty strings.")
        return cleaned

class IEEE754Compliance(_StrictEvidence):
    ieee_strict_mode: bool = Field(default=True, strict=True)
    compiler_flags_host: str = Field(min_length=1)
    compiler_flags_device: str | None = None
    nan_inf_checked: bool = Field(strict=True)
    subnormals_preserved: bool = Field(strict=True)
    has_parallel_reductions: bool = Field(default=False, strict=True)
    relaxed_ieee_reason: str | None = None

class FieldMetric(_StrictEvidence):
    name: str = Field(min_length=1)
    max_abs_error: float = Field(ge=0.0, allow_inf_nan=False)
    abs_tolerance: float = Field(gt=0.0, allow_inf_nan=False)
    max_rel_error: float | None = Field(default=None, ge=0.0, allow_inf_nan=False)
    rel_tolerance: float | None = Field(default=None, gt=0.0, allow_inf_nan=False)
    rms_error: float | None = Field(default=None, ge=0.0, allow_inf_nan=False)
    max_ulp_error: int | None = Field(default=None, ge=0)
    _no_bool = field_validator(
        "max_abs_error", "abs_tolerance", "max_rel_error", "rel_tolerance", "rms_error", mode="before"
    )(_reject_bool_as_float)
    _no_bool_int = field_validator("max_ulp_error", mode="before")(_reject_bool_as_int)

class CorrectnessEvidence(_StrictEvidence):
    build_passed: bool = Field(strict=True)
    ieee754_compliance: IEEE754Compliance
    backends_tested: list[str] = Field(min_length=1)
    cpu_only_environment: bool = Field(default=False, strict=True)
    cpu_only_reason: str | None = None
    max_abs_error: float | None = Field(default=None, ge=0.0, allow_inf_nan=False)
    tolerance: float | None = Field(default=None, gt=0.0, allow_inf_nan=False)
    max_rel_error: float | None = Field(default=None, ge=0.0, allow_inf_nan=False)
    rel_tolerance: float | None = Field(default=None, gt=0.0, allow_inf_nan=False)
    max_ulp_error: int | None = Field(default=None, ge=0)
    fields: list[FieldMetric] = Field(default_factory=list)
    test_log_path: str | None = None
    _no_bool = field_validator(
        "max_abs_error", "tolerance", "max_rel_error", "rel_tolerance", mode="before"
    )(_reject_bool_as_float)
    _no_bool_int = field_validator("max_ulp_error", mode="before")(_reject_bool_as_int)

class PerfValidationEvidence(_StrictEvidence):
    workload_id: str = Field(min_length=1)
    fp_mode: Literal["ieee754_strict", "ieee754_fma"] = "ieee754_strict"
    compiler_flags_perf: str = Field(min_length=1)
    compiler_flags_device_perf: str | None = None

    cpu_report_path: str = Field(min_length=1)
    cpu_stats_jsonl_path: str | None = None
    cpu_runtime_ms: float | None = Field(default=None, gt=0.0, allow_inf_nan=False)
    cpu_backend: Literal["Serial", "OpenMP", "Threads"] = "OpenMP"
    allow_cpu_regression: bool = Field(default=False, strict=True)
    cpu_regression_note: str | None = None

    gpu_report_path: str | None = None
    gpu_kern_jsonl_path: str | None = None
    gpu_mem_jsonl_path: str | None = None
    gpu_runtime_ms: float | None = Field(default=None, gt=0.0, allow_inf_nan=False)
    gpu_end_to_end_runtime_ms: float | None = Field(default=None, gt=0.0, allow_inf_nan=False)
    gpu_backend: Literal["CUDA", "HIP", "SYCL"] | None = "CUDA"
    allow_transfer_regression: bool = Field(default=False, strict=True)
    transfer_regression_note: str | None = None

    _no_bool = field_validator(
        "cpu_runtime_ms", "gpu_runtime_ms", "gpu_end_to_end_runtime_ms", mode="before"
    )(_reject_bool_as_float)

def _format_validation_error(exc: ValidationError) -> str:
    parts = []
    for err in exc.errors():
        loc = ".".join(str(x) for x in err.get("loc", ()))
        parts.append(f"{loc}: {err.get('msg', 'invalid value')}")
    return "; ".join(parts)

def resolve_project_path(state: dict[str, Any], raw_path: str) -> Path:
    project_root = Path(state["project_path"]).resolve()
    candidate = Path(raw_path).expanduser()
    if not candidate.is_absolute():
        candidate = project_root / candidate
    resolved = candidate.resolve()
    if not resolved.is_relative_to(project_root):
        raise ValueError(
            f"Path '{raw_path}' resolves outside project_path ('{project_root}')."
        )
    return resolved

def _strip_comments(text: str, suffix: str) -> str:
    if suffix in _FORTRAN_EXTS:
        return _FORTRAN_COMMENT_RE.sub("", text)
    return _CPP_COMMENT_RE.sub("", text)

def _find_forbidden_ieee_flags(flags: str, profile: TargetProfile) -> list[str]:
    lowered = flags.lower()
    hits: list[str] = []
    for bad in profile.forbidden_non_ieee_flags:
        if (re.search(r"(?<!\S)-ftz(?!\S)", lowered) if bad == "-ftz" else bad in lowered):
            hits.append(bad)
    return hits

def _has_any_flag(flags: str, required_any: tuple[str, ...]) -> bool:
    lowered = flags.lower()
    conflicts = ("-ffp-contract=fast", "-ffp-contract=on", "--fmad=true", "-fmad=true")
    return not any(flag in lowered for flag in conflicts) and any(tok.lower() in lowered for tok in required_any)

def _checked_runtime(provided: float | None, summary: dict[str, Any]) -> float:
    actual = float(summary["total_time_ms"])
    if not math.isfinite(actual) or actual <= 0:
        raise ValueError("Profile runtime must be finite and positive.")
    if provided is not None and not math.isclose(provided, actual, rel_tol=1e-6, abs_tol=1e-9):
        raise ValueError("Provided runtime disagrees with parsed profile runtime.")
    return actual


def _audit_freshness(state: dict[str, Any]) -> None:
    audit = state.get("evidence", {}).get("interop_audit")
    if audit:
        path = resolve_project_path(state, audit["fortran_file"])
        expected = audit.get("fortran_sha256")
        if not path.is_file() or not expected or sha256_file(path) != expected:
            raise ValueError("Audited Fortran source changed or is missing; reset to interop_audit and re-audit.")


def _translation_freshness(state: dict[str, Any]) -> int:
    _audit_freshness(state)
    translation = state.get("evidence", {}).get("translation", {})
    hashes = translation.get("source_sha256", {})
    for raw_path in translation.get("modified_files", []):
        path = resolve_project_path(state, raw_path)
        if not path.is_file() or raw_path not in hashes or sha256_file(path) != hashes[raw_path]:
            raise ValueError("Translated source changed since validation; reset to translation and revalidate.")
    return int(translation.get("max_source_mtime_ns", 0))


def _scan_portability_and_ieee_issues(
    stripped_cpp: str,
    profile: TargetProfile,
) -> tuple[list[str], list[str]]:
    """Return (hard_errors, advisories) for CPU + GPU Kokkos portability and IEEE 754 safety."""
    hard_errors: list[str] = []
    advisories: list[str] = []

    for tok in profile.forbidden_hardcoded_tokens:
        pat = (
            re.compile(rf"\b{re.escape(tok)}\b")
            if tok[0].isalnum() or tok[0] == "_"
            else re.compile(re.escape(tok))
        )
        if pat.search(stripped_cpp):
            hard_errors.append(tok)

    for m in _HARDCODED_TEAM_SIZE_RE.finditer(stripped_cpp):
        team_sz = int(m.group(1))
        if team_sz >= 32:
            advisories.append(
                f"Hardcoded TeamPolicy team_size={team_sz} hurts CPU execution (OpenMP/Serial prefers 1 or small teams); "
                "use Kokkos::AUTO so CPU and GPU select optimal team sizes automatically."
            )

    if _UNCONDITIONAL_DEEP_COPY_RE.search(stripped_cpp) and not _PORTABLE_MIRROR_COPY_RE.search(stripped_cpp):
        advisories.append(
            "Direct `Kokkos::deep_copy` detected without `create_mirror_view_and_copy` or `DualView`; "
            "ensure CPU builds do not allocate duplicate host buffers or copy host->host on every step."
        )

    m_std_ieee = _STD_MATH_IEEE_HAZARD_RE.search(stripped_cpp)
    if m_std_ieee:
        fn = m_std_ieee.group(1)
        advisories.append(
            f"`std::{fn}` detected in C++ source; replace with `Kokkos::{fn}` (`<Kokkos_MathematicalFunctions.hpp>`) "
            "for IEEE 754 device compatibility across CUDA/HIP/SYCL and Host spaces."
        )

    return hard_errors, advisories

def verify_evidence(
    stage: str,
    evidence: dict[str, Any],
    state: dict[str, Any],
    profile: TargetProfile,
) -> tuple[bool, str, dict[str, Any]]:
    if not isinstance(evidence, dict):
        return False, "evidence must be a JSON object.", {}

    try:
        if stage == "baseline":
            parsed = BaselineEvidence.model_validate(evidence)
            if parsed.compiler_flags_fortran:
                bad_f = _find_forbidden_ieee_flags(parsed.compiler_flags_fortran, profile)
                if bad_f:
                    return (
                        False,
                        f"Non-IEEE 754 Fortran baseline flags detected ({', '.join(bad_f)}). "
                        "Profile and verify baselines without value-unsafe fast-math flags.",
                        {},
                    )

            if parsed.fp_mode == "ieee754_strict" and not _has_any_flag(parsed.compiler_flags_fortran, profile.strict_host_fma_off_flags):
                return False, "Strict baseline requires explicit FMA-off/strict compiler flags without conflicts.", {}

            report = resolve_project_path(state, parsed.report_path)
            if not report.is_file() or report.stat().st_size == 0:
                return False, f"Baseline report missing or empty: {report}", {}

            jsonl_path: Path | None = None
            if parsed.stats_jsonl_path:
                jsonl_path = resolve_project_path(state, parsed.stats_jsonl_path)
            elif report.suffix.lower() in {".json", ".jsonl"}:
                jsonl_path = report

            stats_summary: dict[str, Any] | None = None
            runtime_ms = parsed.baseline_runtime_ms
            if jsonl_path is not None:
                stats_summary = parse_nsys_stats_jsonl(jsonl_path)
                _checked_runtime(None, stats_summary)

            if runtime_ms is None or runtime_ms <= 0:
                return (
                    False,
                    "Provide baseline_runtime_ms > 0 as elapsed time for the named workload.",
                    {},
                )

            normalized = parsed.model_dump()
            normalized["report_path"] = str(report)
            normalized["report_sha256"] = sha256_file(report)
            normalized["report_mtime_ns"] = report.stat().st_mtime_ns
            normalized["baseline_runtime_ms"] = runtime_ms
            if stats_summary is not None:
                normalized["stats_jsonl_path"] = stats_summary["source_file"]
                normalized["top_rows"] = stats_summary["top_rows"]
                normalized["profile_rows"] = stats_summary["all_rows"]
            return (
                True,
                f"Fortran CPU baseline verified ({runtime_ms:.2f} ms, fp_mode={parsed.fp_mode}).",
                normalized,
            )

        if stage == "hotspot":
            parsed = HotspotEvidence.model_validate(evidence)
            pct = parsed.pct_total_time
            baseline = state.get("evidence", {}).get("baseline", {})
            base_rows = baseline.get("profile_rows", baseline.get("top_rows", []))
            matched_row: dict[str, Any] | None = None
            if base_rows:
                target_l = parsed.kernel_name.lower()
                matches = [row for row in base_rows if row["name"].lower() == target_l]
                if len(matches) > 1:
                    return False, f"Kernel '{parsed.kernel_name}' is ambiguous in the profile.", {}
                matched_row = matches[0] if matches else None
                if matched_row is None:
                    known = ", ".join(r["name"] for r in base_rows[:5])
                    return (
                        False,
                        f"Kernel '{parsed.kernel_name}' not found in baseline Nsight JSONL rows ({known}).",
                        {},
                    )
                measured_pct = float(matched_row["pct_time"])
                if pct is not None and not math.isclose(pct, measured_pct, rel_tol=0, abs_tol=0.01):
                    return False, "pct_total_time disagrees with the baseline profile.", {}
                pct = measured_pct

            if pct is None or not (0.0 < pct <= 100.0):
                return False, "pct_total_time (0 < pct <= 100) is required.", {}

            normalized = parsed.model_dump()
            normalized["pct_total_time"] = pct
            if matched_row is not None:
                normalized["matched_nsys_kernel_ms"] = matched_row["total_time_ms"]
            return (
                True,
                f"Hotspot '{parsed.kernel_name}' ({pct:.1f}%) verified.",
                normalized,
            )

        if stage == "interop_audit":
            parsed = InteropAuditEvidence.model_validate(evidence)
            hotspot = state.get("evidence", {}).get("hotspot", {}).get("kernel_name", "")
            symbol = hotspot.lower().strip().rstrip("_")
            if "_mod_" in symbol:
                symbol = symbol.rsplit("_mod_", 1)[-1]
            if symbol != parsed.subroutine_name.lower().rstrip("_") and not (parsed.hotspot_mapping and parsed.hotspot_mapping.strip()):
                return False, "Audited routine must match the selected hotspot; provide hotspot_mapping for a different label.", {}
            f_path = resolve_project_path(state, parsed.fortran_file)
            audit = audit_fortran_file(f_path, parsed.subroutine_name)
            blockers = [h for h in audit["hazards"] if h["severity"] == "blocker"]
            if blockers and not (parsed.blocker_mitigation and parsed.blocker_mitigation.strip()):
                codes = ", ".join(b["code"] for b in blockers)
                return (
                    False,
                    f"Fortran blocker hazards detected ({codes}); provide blocker_mitigation plan before translating.",
                    {},
                )
            if audit["non_unit_lower_bounds"] and parsed.indexing_strategy.strip().lower() in {
                "none",
                "direct",
                "1_to_1",
            }:
                return (
                    False,
                    f"Subroutine has non-1 lower bounds {audit['non_unit_lower_bounds']}; "
                    "indexing_strategy must specify OffsetView or explicit halo index offsets.",
                    {},
                )
            normalized = parsed.model_dump()
            normalized["fortran_file"] = str(f_path)
            normalized["fortran_sha256"] = sha256_file(f_path)
            normalized["audit"] = audit
            return (
                True,
                f"Fortran interop & IEEE 754 audit verified ({len(audit['hazards'])} hazard(s) cataloged).",
                normalized,
            )

        if stage == "translation":
            _audit_freshness(state)
            parsed = TranslationEvidence.model_validate(evidence)
            marker_found = False
            interop_found = False
            resolved_files: list[str] = []
            max_source_mtime_ns = 0
            forbidden_found: set[str] = set()
            portability_advisories: list[str] = []

            for raw_file in parsed.modified_files:
                p = resolve_project_path(state, raw_file)
                if not p.is_file():
                    return False, f"Modified file does not exist: {p}", {}
                resolved_files.append(str(p))
                max_source_mtime_ns = max(max_source_mtime_ns, p.stat().st_mtime_ns)
                raw_text = p.read_text(encoding="utf-8", errors="ignore")
                stripped = _strip_comments(raw_text, p.suffix)
                if any(m in stripped for m in profile.required_markers):
                    marker_found = True
                if "iso_c_binding" in stripped.lower() or 'extern "C"' in stripped:
                    interop_found = True
                if p.suffix not in _FORTRAN_EXTS:
                    errs, advs = _scan_portability_and_ieee_issues(stripped, profile)
                    forbidden_found.update(errs)
                    for a in advs:
                        if a not in portability_advisories:
                            portability_advisories.append(a)

            if not marker_found:
                return (
                    False,
                    f"None of the modified files contain non-comment markers: {profile.required_markers}",
                    {},
                )
            if parsed.uses_iso_c_binding and not interop_found:
                return (
                    False,
                    'uses_iso_c_binding is True, but neither iso_c_binding nor extern "C" was found.',
                    {},
                )
            if forbidden_found and not parsed.allow_backend_specific_space:
                bad_list = ", ".join(sorted(forbidden_found))
                return (
                    False,
                    f"Non-portable GPU-hardcoded symbols found ({bad_list}). "
                    "Kokkos ports must compile and run cleanly on both CPU (Serial/OpenMP/Threads) "
                    "and GPU (CUDA/HIP/SYCL): use `Kokkos::DefaultExecutionSpace`, `DefaultHostExecutionSpace`, "
                    "or template execution/memory spaces instead of hardcoding device spaces.",
                    {},
                )
            if parsed.allow_backend_specific_space and not (
                parsed.backend_specific_justification and parsed.backend_specific_justification.strip()
            ):
                return (
                    False,
                    "backend_specific_justification is required when allow_backend_specific_space=True.",
                    {},
                )

            normalized = parsed.model_dump()
            normalized["source_sha256"] = {path: sha256_file(Path(path)) for path in resolved_files}
            normalized["modified_files"] = resolved_files
            normalized["max_source_mtime_ns"] = max_source_mtime_ns
            normalized["portability_advisories"] = portability_advisories
            msg = f"Performance-portable translation verified across {len(resolved_files)} file(s)."
            if portability_advisories:
                msg += f" ({len(portability_advisories)} portability/IEEE advisory noted.)"
            return True, msg, normalized

        if stage == "correctness":
            parsed = CorrectnessEvidence.model_validate(evidence)
            if parsed.build_passed is not True:
                return False, "build_passed must be true before advancing.", {}

            ieee = parsed.ieee754_compliance
            baseline_mode = state.get("evidence", {}).get("baseline", {}).get("fp_mode")
            if baseline_mode and ieee.ieee_strict_mode != (baseline_mode == "ieee754_strict"):
                return False, "Correctness IEEE mode must match the baseline floating-point mode.", {}
            if ieee.ieee_strict_mode and any(flag in (ieee.compiler_flags_host + " " + (ieee.compiler_flags_device or "")).lower() for flag in ("-ffp-contract=fast", "-ffp-contract=on", "--fmad=true", "-fmad=true")):
                return False, "Conflicting FMA-enabling flags are incompatible with strict IEEE mode.", {}
            if ieee.nan_inf_checked is not True:
                return (
                    False,
                    "IEEE 754 gate failed: `ieee754_compliance.nan_inf_checked` must be True "
                    "(verify all output Views contain zero unexpected NaN/Inf values on Host and Device).",
                    {},
                )
            if ieee.subnormals_preserved is not True:
                return (
                    False,
                    "IEEE 754 gate failed: `subnormals_preserved` must be True (disable flush-to-zero / `--ftz=false`).",
                    {},
                )

            bad_host_flags = _find_forbidden_ieee_flags(ieee.compiler_flags_host, profile)
            if bad_host_flags:
                return (
                    False,
                    f"Non-IEEE 754 host compiler flags detected ({', '.join(bad_host_flags)}). "
                    "Remove fast-math/flush-to-zero flags for numerical verification.",
                    {},
                )
            if ieee.compiler_flags_device:
                bad_dev_flags = _find_forbidden_ieee_flags(ieee.compiler_flags_device, profile)
                if bad_dev_flags:
                    return (
                        False,
                        f"Non-IEEE 754 device compiler flags detected ({', '.join(bad_dev_flags)}). "
                        "Remove `--use_fast_math` / `--ftz=true` for numerical verification.",
                        {},
                    )

            canonical_backends: list[str] = []
            unknown_backends: list[str] = []
            for raw_b in parsed.backends_tested:
                key = raw_b.strip().lower()
                if key in _CANONICAL_BACKENDS:
                    cb = _CANONICAL_BACKENDS[key]
                    if cb not in canonical_backends:
                        canonical_backends.append(cb)
                else:
                    unknown_backends.append(raw_b)

            if unknown_backends:
                valid = ", ".join((*HOST_BACKENDS, *DEVICE_BACKENDS))
                return (
                    False,
                    f"Unknown Kokkos backend(s): {', '.join(unknown_backends)}. Supported backends: {valid}.",
                    {},
                )

            tested_hosts = [b for b in canonical_backends if b in _HOST_SET]
            tested_devices = [b for b in canonical_backends if b in _DEVICE_SET]

            if tested_devices and not (ieee.compiler_flags_device and ieee.compiler_flags_device.strip()):
                return False, "Device compiler flags are required when testing GPU backends.", {}

            if not tested_hosts:
                return (
                    False,
                    "CPU backend verification missing: `backends_tested` must include at least one CPU host "
                    f"execution space ({', '.join(HOST_BACKENDS)}) alongside GPU testing.",
                    {},
                )
            if not tested_devices and not parsed.cpu_only_environment:
                return (
                    False,
                    "GPU backend verification missing: `backends_tested` must include at least one GPU device "
                    f"execution space ({', '.join(DEVICE_BACKENDS)}), or set `cpu_only_environment=True` with `cpu_only_reason`.",
                    {},
                )
            if parsed.cpu_only_environment and not (
                parsed.cpu_only_reason and parsed.cpu_only_reason.strip()
            ):
                return (
                    False,
                    "`cpu_only_reason` is required when `cpu_only_environment=True`.",
                    {},
                )

            if ieee.ieee_strict_mode:
                if not _has_any_flag(ieee.compiler_flags_host, profile.strict_host_fma_off_flags):
                    expected_h = ", ".join(profile.strict_host_fma_off_flags)
                    return (
                        False,
                        f"Strict IEEE 754 mode requires explicit host FMA-contraction/strict-FP control ({expected_h}); "
                        f"got `{ieee.compiler_flags_host}`.",
                        {},
                    )
                if tested_devices:
                    if not ieee.compiler_flags_device or not _has_any_flag(
                        ieee.compiler_flags_device, profile.strict_device_fma_off_flags
                    ):
                        expected_d = ", ".join(profile.strict_device_fma_off_flags)
                        return (
                            False,
                            f"Strict IEEE 754 mode with GPU device backends ({', '.join(tested_devices)}) requires "
                            f"`compiler_flags_device` with explicit FMA-off/strict control ({expected_d}).",
                            {},
                        )
            else:
                if not (ieee.relaxed_ieee_reason and ieee.relaxed_ieee_reason.strip()):
                    return (
                        False,
                        "`ieee754_compliance.relaxed_ieee_reason` is required when `ieee_strict_mode=False`.",
                        {},
                    )

            effective_abs_cap = (
                profile.max_tolerance
                if (ieee.has_parallel_reductions or not ieee.ieee_strict_mode)
                else profile.pointwise_max_tolerance
            )
            effective_ulp_cap = (
                profile.reduction_max_ulp
                if (ieee.has_parallel_reductions or not ieee.ieee_strict_mode)
                else profile.pointwise_max_ulp
            )

            max_src_mtime = _translation_freshness(state)
            normalized = parsed.model_dump()
            normalized["backends_tested"] = canonical_backends
            normalized["host_backends_tested"] = tested_hosts
            normalized["device_backends_tested"] = tested_devices
            normalized["effective_abs_tolerance_cap"] = effective_abs_cap
            normalized["effective_ulp_cap"] = effective_ulp_cap

            if parsed.test_log_path:
                log_p = resolve_project_path(state, parsed.test_log_path)
                if not log_p.is_file() or log_p.stat().st_size == 0:
                    return False, f"test_log_path missing or empty: {log_p}", {}
                if max_src_mtime and log_p.stat().st_mtime_ns < max_src_mtime:
                    return (
                        False,
                        "test_log_path is older than modified source files; re-run tests after your latest edit.",
                        {},
                    )
                normalized["test_log_path"] = str(log_p)
                normalized["test_log_sha256"] = sha256_file(log_p)

            if parsed.fields:
                for fm in parsed.fields:
                    if fm.max_ulp_error is not None and fm.max_ulp_error > effective_ulp_cap:
                        return (
                            False,
                            f"Field '{fm.name}' max_ulp_error ({fm.max_ulp_error} ULP) exceeds IEEE 754 cap ({effective_ulp_cap} ULP).",
                            {},
                        )
                    if (fm.max_rel_error is None) != (fm.rel_tolerance is None):
                        return False, f"Field '{fm.name}' requires both relative error and tolerance.", {}
                    if fm.rel_tolerance is not None and fm.rel_tolerance > profile.max_rel_tolerance:
                        return False, f"Field '{fm.name}' relative tolerance exceeds profile cap.", {}
                    if fm.abs_tolerance > effective_abs_cap:
                        return (
                            False,
                            f"Field '{fm.name}' abs_tolerance ({fm.abs_tolerance:.3e}) exceeds IEEE 754 cap "
                            f"({effective_abs_cap:.3e}) without a rel_tolerance bound.",
                            {},
                        )
                    if fm.max_abs_error > fm.abs_tolerance:
                        if (
                            fm.max_rel_error is not None
                            and fm.rel_tolerance is not None
                            and fm.rel_tolerance <= profile.max_rel_tolerance
                            and fm.max_rel_error <= fm.rel_tolerance
                        ):
                            continue
                        return (
                            False,
                            f"Field '{fm.name}' max_abs_error ({fm.max_abs_error:.3e}) exceeds abs_tolerance ({fm.abs_tolerance:.3e}).",
                            {},
                        )
                    if fm.max_rel_error is not None and fm.rel_tolerance is not None:
                        if fm.rel_tolerance > profile.max_rel_tolerance:
                            return (
                                False,
                                f"Field '{fm.name}' rel_tolerance ({fm.rel_tolerance:.3e}) exceeds profile max_rel_tolerance ({profile.max_rel_tolerance:.3e}).",
                                {},
                            )
                        if fm.max_rel_error > fm.rel_tolerance:
                            return (
                                False,
                                f"Field '{fm.name}' max_rel_error ({fm.max_rel_error:.3e}) exceeds rel_tolerance ({fm.rel_tolerance:.3e}).",
                                {},
                            )
                return (
                    True,
                    f"IEEE 754 correctness verified on {', '.join(canonical_backends)} across {len(parsed.fields)} scientific field(s).",
                    normalized,
                )

            if parsed.max_abs_error is None or parsed.tolerance is None:
                return (
                    False,
                    "Provide either (max_abs_error + tolerance) or a non-empty `fields` list.",
                    {},
                )
            if parsed.max_ulp_error is not None and parsed.max_ulp_error > effective_ulp_cap:
                return (
                    False,
                    f"max_ulp_error ({parsed.max_ulp_error} ULP) exceeds IEEE 754 cap ({effective_ulp_cap} ULP).",
                    {},
                )
            if parsed.tolerance > effective_abs_cap:
                mode_desc = (
                    "parallel reduction"
                    if ieee.has_parallel_reductions
                    else "strict IEEE 754 pointwise (set has_parallel_reductions=True if kernel uses parallel_reduce)"
                )
                return (
                    False,
                    f"tolerance ({parsed.tolerance:.3e}) exceeds {mode_desc} cap ({effective_abs_cap:.3e}).",
                    {},
                )
            if parsed.max_abs_error > parsed.tolerance:
                return (
                    False,
                    f"max_abs_error ({parsed.max_abs_error:.3e}) exceeds tolerance ({parsed.tolerance:.3e}).",
                    {},
                )
            if (parsed.max_rel_error is None) != (parsed.rel_tolerance is None):
                return False, "Both relative error and tolerance are required.", {}
            if parsed.max_rel_error is not None and parsed.rel_tolerance is not None:
                if parsed.rel_tolerance > profile.max_rel_tolerance:
                    return (
                        False,
                        f"rel_tolerance ({parsed.rel_tolerance:.3e}) exceeds profile max_rel_tolerance ({profile.max_rel_tolerance:.3e}).",
                        {},
                    )
                if parsed.max_rel_error > parsed.rel_tolerance:
                    return (
                        False,
                        f"max_rel_error ({parsed.max_rel_error:.3e}) exceeds rel_tolerance ({parsed.rel_tolerance:.3e}).",
                        {},
                    )
            return (
                True,
                f"IEEE 754 correctness verified on {', '.join(canonical_backends)} (max_abs_error={parsed.max_abs_error:.3e} <= {parsed.tolerance:.3e}).",
                normalized,
            )

        if stage == "perf_validation":
            parsed = PerfValidationEvidence.model_validate(evidence)
            baseline_ev = state.get("evidence", {}).get("baseline")
            if not baseline_ev:
                return False, "Baseline evidence is missing; cannot validate performance.", {}

            if parsed.compiler_flags_perf:
                bad_perf_flags = _find_forbidden_ieee_flags(parsed.compiler_flags_perf, profile)
                if bad_perf_flags:
                    return (
                        False,
                        f"Non-IEEE 754 performance flags detected ({', '.join(bad_perf_flags)}). "
                        "Speedup benchmarks cannot enable `-ffast-math` / `--use_fast_math` / `-fp-model=fast`.",
                        {},
                    )

            if parsed.gpu_report_path and not (parsed.compiler_flags_device_perf and parsed.compiler_flags_device_perf.strip()):
                return False, "Device performance compiler flags are required for GPU validation.", {}
            if parsed.compiler_flags_device_perf:
                bad_device = _find_forbidden_ieee_flags(parsed.compiler_flags_device_perf, profile)
                if bad_device:
                    return False, f"Non-IEEE 754 performance device flags: {', '.join(bad_device)}.", {}
            if parsed.fp_mode == "ieee754_strict":
                if not _has_any_flag(parsed.compiler_flags_perf, profile.strict_host_fma_off_flags):
                    return False, "Strict performance requires explicit host FMA-off/strict flags.", {}
                if parsed.gpu_report_path and not _has_any_flag(parsed.compiler_flags_device_perf or "", profile.strict_device_fma_off_flags):
                    return False, "Strict performance requires explicit device FMA-off/strict flags.", {}

            base_fp_mode = baseline_ev.get("fp_mode", "ieee754_strict")
            if parsed.fp_mode != base_fp_mode:
                return (
                    False,
                    f"Apples-to-apples IEEE 754 mismatch: Stage 1 baseline used `fp_mode='{base_fp_mode}'`, "
                    f"but perf_validation submitted `fp_mode='{parsed.fp_mode}'`. Match the baseline FP contract.",
                    {},
                )

            if parsed.workload_id != baseline_ev.get("workload_id"):
                return False, "Performance workload_id must match the baseline workload.", {}
            correctness_ev = state.get("evidence", {}).get("correctness", {})
            if parsed.cpu_backend not in correctness_ev.get("host_backends_tested", []):
                return False, "CPU performance backend was not tested for correctness.", {}
            if parsed.gpu_report_path and parsed.gpu_backend not in correctness_ev.get("device_backends_tested", []):
                return False, "GPU performance backend was not tested for correctness.", {}
            log_path = correctness_ev.get("test_log_path")
            if log_path:
                log = resolve_project_path(state, log_path)
                expected = correctness_ev.get("test_log_sha256")
                if not log.is_file() or not expected or sha256_file(log) != expected:
                    return False, "Correctness test log changed or is missing; rerun correctness verification.", {}
            cpu_only_env = bool(correctness_ev.get("cpu_only_environment", False))
            max_src_mtime = _translation_freshness(state)
            base_report = resolve_project_path(state, str(baseline_ev["report_path"]))
            base_sha = baseline_ev.get("report_sha256")
            if not base_report.is_file() or not base_sha or sha256_file(base_report) != base_sha:
                return False, "Baseline report changed or is missing; recreate baseline evidence.", {}
            base_ms = float(baseline_ev["baseline_runtime_ms"])

            # --- 1. Validate CPU (Kokkos Host vs. Fortran CPU baseline) ---
            cpu_report = resolve_project_path(state, parsed.cpu_report_path)
            if not cpu_report.is_file() or cpu_report.stat().st_size == 0:
                return False, f"CPU Nsight report missing or empty: {cpu_report}", {}
            cpu_sha = sha256_file(cpu_report)
            if cpu_report == base_report or cpu_sha == base_sha:
                return (
                    False,
                    "cpu_report_path matches Stage 1 Fortran baseline report (path or SHA-256); run a fresh Kokkos CPU profile.",
                    {},
                )
            if max_src_mtime and cpu_report.stat().st_mtime_ns < max_src_mtime:
                return (
                    False,
                    "cpu_report_path is older than modified source files; re-profile Kokkos CPU build after your latest edit.",
                    {},
                )

            cpu_jsonl_summary: dict[str, Any] | None = None
            cpu_jsonl_path: Path | None = None
            if parsed.cpu_stats_jsonl_path:
                cpu_jsonl_path = resolve_project_path(state, parsed.cpu_stats_jsonl_path)
            elif cpu_report.suffix.lower() in {".json", ".jsonl"}:
                cpu_jsonl_path = cpu_report

            cpu_ms = parsed.cpu_runtime_ms
            if cpu_jsonl_summary is None and cpu_jsonl_path is not None:
                cpu_jsonl_summary = parse_nsys_stats_jsonl(cpu_jsonl_path)
                if max_src_mtime and cpu_jsonl_summary["mtime_ns"] < max_src_mtime:
                    return (
                        False,
                        "cpu_stats_jsonl_path is older than modified source files; re-export CPU JSONL.",
                        {},
                    )
                _checked_runtime(None, cpu_jsonl_summary)

            if cpu_ms is None or cpu_ms <= 0:
                return (
                    False,
                    "Provide cpu_runtime_ms > 0 as elapsed time for the named workload.",
                    {},
                )

            cpu_speedup = base_ms / cpu_ms
            if cpu_speedup < profile.min_cpu_parity_ratio and not parsed.allow_cpu_regression:
                return (
                    False,
                    f"CPU performance regression detected on Kokkos `{parsed.cpu_backend}`: "
                    f"{cpu_ms:.2f} ms vs. Fortran baseline {base_ms:.2f} ms ({cpu_speedup:.2f}x < "
                    f"{profile.min_cpu_parity_ratio:.2f}x minimum parity). Check loop stride ordering "
                    "(LayoutLeft vs. LayoutRight cache misses), TeamPolicy team_size on CPU, or OpenMP thread binding.",
                    {},
                )
            if parsed.allow_cpu_regression and not (
                parsed.cpu_regression_note and parsed.cpu_regression_note.strip()
            ):
                return (
                    False,
                    "cpu_regression_note is required when allow_cpu_regression=True.",
                    {},
                )

            normalized = parsed.model_dump()
            normalized["cpu_report_path"] = str(cpu_report)
            normalized["cpu_report_sha256"] = cpu_sha
            normalized["cpu_runtime_ms"] = cpu_ms
            normalized["cpu_speedup"] = cpu_speedup
            if cpu_jsonl_summary is not None:
                normalized["cpu_stats_jsonl_path"] = cpu_jsonl_summary["source_file"]
                normalized["top_cpu_rows"] = cpu_jsonl_summary["top_rows"]

            # --- 2. Validate GPU (required unless cpu_only_environment=True) ---
            if not parsed.gpu_report_path and not cpu_only_env:
                return (
                    False,
                    "gpu_report_path is required unless `cpu_only_environment=True` was established in correctness.",
                    {},
                )

            if parsed.gpu_report_path:
                gpu_report = resolve_project_path(state, parsed.gpu_report_path)
                if not gpu_report.is_file() or gpu_report.stat().st_size == 0:
                    return False, f"GPU Nsight report missing or empty: {gpu_report}", {}
                gpu_sha = sha256_file(gpu_report)
                if gpu_report == base_report or gpu_sha == base_sha or gpu_sha == cpu_sha:
                    return (
                        False,
                        "gpu_report_path matches the Fortran baseline or CPU report (path or SHA-256); run a distinct GPU profile.",
                        {},
                    )
                if max_src_mtime and gpu_report.stat().st_mtime_ns < max_src_mtime:
                    return (
                        False,
                        "gpu_report_path is older than modified source files; re-profile Kokkos GPU build after your latest edit.",
                        {},
                    )

                kern_summary: dict[str, Any] | None = None
                kern_path: Path | None = None
                if parsed.gpu_kern_jsonl_path:
                    kern_path = resolve_project_path(state, parsed.gpu_kern_jsonl_path)
                elif gpu_report.suffix.lower() in {".json", ".jsonl"}:
                    kern_path = gpu_report

                gpu_ms = parsed.gpu_runtime_ms
                if kern_path is not None:
                    kern_summary = parse_nsys_stats_jsonl(kern_path)
                    if max_src_mtime and kern_summary["mtime_ns"] < max_src_mtime:
                        return (
                            False,
                            "gpu_kern_jsonl_path is older than modified source files; re-export GPU JSONL.",
                            {},
                        )
                    gpu_ms = _checked_runtime(gpu_ms, kern_summary)

                if parsed.gpu_mem_jsonl_path and (gpu_ms is None or gpu_ms <= 0):
                    return (
                        False,
                        "Transfer analysis requires gpu_runtime_ms > 0 or gpu_kern_jsonl_path.",
                        {},
                    )

                if parsed.gpu_end_to_end_runtime_ms is None:
                    return False, "Provide gpu_end_to_end_runtime_ms for the same named workload.", {}
                gpu_speedup = base_ms / parsed.gpu_end_to_end_runtime_ms
                if gpu_speedup <= 1.0:
                    return False, f"GPU runtime does not improve on baseline ({gpu_speedup:.2f}x).", {}

                mem_summary: dict[str, Any] | None = None
                transfer_overhead_pct = 0.0
                if parsed.gpu_mem_jsonl_path:
                    mem_path = resolve_project_path(state, parsed.gpu_mem_jsonl_path)
                    mem_summary = parse_nsys_memcpy_jsonl(mem_path)
                    if max_src_mtime and mem_summary["mtime_ns"] < max_src_mtime:
                        return False, "GPU memcpy profile is older than modified source files.", {}
                    hd_ms = float(mem_summary["host_device_transfer_ms"])
                    denom = gpu_ms + hd_ms
                    transfer_overhead_pct = (100.0 * hd_ms / denom) if denom > 0 else 0.0
                    if (
                        transfer_overhead_pct > profile.max_transfer_overhead_pct
                        and not parsed.allow_transfer_regression
                    ):
                        return (
                            False,
                            f"PCIe transfer trap detected: Host<->Device copies consume {hd_ms:.2f} ms "
                            f"({transfer_overhead_pct:.1f}% of GPU kernel+copy time, threshold "
                            f"{profile.max_transfer_overhead_pct:.1f}%). Hoist Kokkos::deep_copy / DualView::sync "
                            "outside timestep loops.",
                            {},
                        )

                if parsed.allow_transfer_regression and not (
                    parsed.transfer_regression_note and parsed.transfer_regression_note.strip()
                ):
                    return (
                        False,
                        "transfer_regression_note is required when allow_transfer_regression=True.",
                        {},
                    )

                normalized["gpu_report_path"] = str(gpu_report)
                normalized["gpu_report_sha256"] = gpu_sha
                normalized["gpu_runtime_ms"] = gpu_ms
                normalized["gpu_speedup"] = gpu_speedup
                normalized["speedup"] = gpu_speedup
                normalized["gpu_end_to_end_speedup"] = gpu_speedup
                if kern_summary is not None:
                    normalized["gpu_kern_jsonl_path"] = kern_summary["source_file"]
                    normalized["top_gpu_kernels"] = kern_summary["top_rows"]
                if mem_summary is not None:
                    normalized["gpu_mem_jsonl_path"] = mem_summary["source_file"]
                    normalized["h2d_ms"] = mem_summary["h2d_ms"]
                    normalized["d2h_ms"] = mem_summary["d2h_ms"]
                    normalized["transfer_overhead_pct"] = transfer_overhead_pct

                return (
                    True,
                    f"Dual-target IEEE 754 ({parsed.fp_mode}) performance validated "
                    f"(CPU `{parsed.cpu_backend}`: {cpu_ms:.2f} ms [{cpu_speedup:.2f}x], "
                    f"GPU `{parsed.gpu_backend or 'GPU'}`: {parsed.gpu_end_to_end_runtime_ms:.2f} ms elapsed [{gpu_speedup:.2f}x]).",
                    normalized,
                )

            normalized["speedup"] = cpu_speedup
            return (
                True,
                f"CPU IEEE 754 ({parsed.fp_mode}) performance validated in CPU-only environment "
                f"(`{parsed.cpu_backend}`: {cpu_ms:.2f} ms [{cpu_speedup:.2f}x]).",
                normalized,
            )

    except ValidationError as exc:
        return False, f"Invalid {stage} evidence: {_format_validation_error(exc)}", {}
    except ValueError as exc:
        return False, str(exc), {}

    return False, f"Unknown stage: {stage}", {}
