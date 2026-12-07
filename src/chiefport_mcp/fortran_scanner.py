import re
from pathlib import Path
from typing import Any

_COMMENT_RE = re.compile(r"!.*?$", re.MULTILINE)
_CONTINUATION_RE = re.compile(r"&\s*\n\s*&?")
_SUB_START_RE = re.compile(
    r"^\s*(?:(?:pure|elemental|recursive|impure|module)\s+)*(?:(?:real|integer|logical|complex|character|double\s+precision)(?:\s*\([^)]*\)|\s*\*\s*\d+)?\s+)?(subroutine|function)\s+([a-zA-Z0-9_]+)",
    re.IGNORECASE,
)
_SUB_END_RE = re.compile(
    r"^\s*end\s*(?:(subroutine|function)(?:\s+([a-zA-Z0-9_]+))?)?\s*$",
    re.IGNORECASE,
)
_IMPLICIT_NONE_RE = re.compile(r"\bimplicit\s+none\b", re.IGNORECASE)
_USE_MOD_RE = re.compile(r"^\s*use(?:\s*,\s*(?:non_)?intrinsic\s*::|\s+::|\s+)\s*([a-zA-Z0-9_]+)", re.IGNORECASE)
_INITIALIZED_LOCAL_RE = re.compile(r"::.*(?<![<>=/])=(?!=)")
_SAVE_RE = re.compile(r"(?:\bsave\b|\bdata\s+[a-zA-Z0-9_]+\s*/)", re.IGNORECASE)
_COMMON_EQ_RE = re.compile(r"\b(common|equivalence)\b", re.IGNORECASE)
_ALLOC_PTR_RE = re.compile(r"\b(allocatable|pointer)\b", re.IGNORECASE)
_ASSUMED_SIZE_RE = re.compile(r"\((?:[^()]*?,\s*)?\*\s*\)")
_IEEE_INTRINSIC_RE = re.compile(
    r"\b(ieee_arithmetic|ieee_exceptions|ieee_features|ieee_is_nan|ieee_is_finite|ieee_value|isnan)\b",
    re.IGNORECASE,
)
_REAL_KIND_RE = re.compile(
    r"\b(real\s*\(\s*(?:kind\s*=\s*)?[a-zA-Z0-9_]+\s*\)|double\s+precision|real\*(?:4|8|16)|selected_real_kind\s*\([^)]*\))",
    re.IGNORECASE,
)
_REDUCTION_INTRINSIC_RE = re.compile(
    r"\b(sum|dot_product|maxval|minval|norm2)\s*\(",
    re.IGNORECASE,
)

def extract_subroutine_block(source: str, subroutine_name: str) -> str:
    """Extract a specific Fortran subroutine/function body after joining continuations."""
    no_comments = _COMMENT_RE.sub("", source)
    joined = _CONTINUATION_RE.sub(" ", no_comments)
    target = subroutine_name.strip().lower()

    capturing = False
    kind = ""
    collected: list[str] = []

    for line in joined.splitlines():
        if not capturing:
            m = _SUB_START_RE.match(line)
            if m and m.group(2).lower() == target:
                capturing = True
                kind = m.group(1).lower()
                collected.append(line)
        else:
            collected.append(line)
            m_end = _SUB_END_RE.match(line)
            if m_end:
                end_kind = (m_end.group(1) or "").lower()
                end_name = (m_end.group(2) or "").lower()
                if (not end_kind or end_kind == kind) and (not end_name or end_name == target):
                    break

    if not collected:
        raise ValueError(f"Subroutine or function '{subroutine_name}' not found.")
    return "\n".join(collected)

def _enclosing_module_specification(source: str, subroutine_name: str) -> str:
    """Return only the specification of the module enclosing the target routine."""
    joined = _CONTINUATION_RE.sub(" ", _COMMENT_RE.sub("", source))
    target = subroutine_name.strip().lower()
    in_module = False
    in_specification = False
    specification: list[str] = []
    for line in joined.splitlines():
        start = _SUB_START_RE.match(line)
        if start and start.group(2).lower() == target:
            return "\n".join(specification) if in_module else ""
        if re.match(r"^\s*end\s*module\b", line, re.IGNORECASE):
            in_module = False
            in_specification = False
            specification = []
        elif re.match(r"^\s*module\s+(?!procedure\b|subroutine\b|function\b)[a-z][a-z0-9_]*\s*$", line, re.IGNORECASE):
            in_module = True
            in_specification = True
            specification = []
        elif in_module and re.match(r"^\s*contains\b", line, re.IGNORECASE):
            in_specification = False
        elif in_specification:
            specification.append(line)
    return ""


def _declared_lower_bounds(line: str) -> list[str]:
    """Extract explicit lower bounds from each parenthesized array dimension."""
    bounds: list[str] = []
    depth = 0
    start = 0
    groups: list[str] = []
    for i, char in enumerate(line):
        if char == "(":
            if depth == 0:
                start = i + 1
            depth += 1
        elif char == ")" and depth:
            depth -= 1
            if depth == 0:
                groups.append(line[start:i])
    for group in groups:
        parts: list[str] = []
        level = 0
        start = 0
        for i, char in enumerate(group):
            if char == "(":
                level += 1
            elif char == ")":
                level -= 1
            elif char == "," and level == 0:
                parts.append(group[start:i])
                start = i + 1
        parts.append(group[start:])
        for part in parts:
            level = 0
            for i, char in enumerate(part):
                if char == "(":
                    level += 1
                elif char == ")":
                    level -= 1
                elif char == ":" and level == 0:
                    lower = part[:i].strip()
                    if lower and lower != "1":
                        bounds.append(lower)
                    break
    return bounds


def audit_fortran_file(path: Path, subroutine_name: str) -> dict[str, Any]:
    """Scan a Fortran subroutine for C++/Kokkos interop, indexing, and IEEE 754 floating-point hazards."""
    if not path.is_file():
        raise ValueError(f"Fortran source file not found: {path}")

    raw = path.read_text(encoding="utf-8", errors="ignore")
    block = extract_subroutine_block(raw, subroutine_name)
    lines = block.splitlines()

    hazards: list[dict[str, str]] = []
    used_modules: list[str] = []
    non_one_bounds: list[str] = []
    ieee_features: set[str] = set()
    real_kinds: set[str] = set()
    reduction_ops: set[str] = set()
    # Internal procedures have their own scope; their declarations cannot affect the host.
    own_scope = re.split(r"^\s*contains\b", block, maxsplit=1, flags=re.IGNORECASE | re.MULTILINE)[0]
    has_implicit_none = bool(_IMPLICIT_NONE_RE.search(own_scope))

    module_prefix = _enclosing_module_specification(raw, subroutine_name)
    if not has_implicit_none and _IMPLICIT_NONE_RE.search(module_prefix):
        has_implicit_none = True
    for mod_line in module_prefix.splitlines():
        m_mod_use = _USE_MOD_RE.match(mod_line)
        if m_mod_use:
            mname = m_mod_use.group(1)
            ml = mname.lower()
            if ml in {"ieee_arithmetic", "ieee_exceptions", "ieee_features"}:
                ieee_features.add(ml)
            elif ml != "iso_c_binding" and mname not in used_modules:
                used_modules.append(mname)

    if not has_implicit_none:
        hazards.append(
            {
                "code": "missing_implicit_none",
                "severity": "warning",
                "detail": "IMPLICIT NONE not detected; verify all scalar/loop types before C interop.",
            }
        )

    for line in lines[1:]:
        m_use = _USE_MOD_RE.match(line)
        if m_use:
            mod = m_use.group(1)
            mod_l = mod.lower()
            if mod_l in {"ieee_arithmetic", "ieee_exceptions", "ieee_features"}:
                ieee_features.add(mod_l)
            elif mod_l != "iso_c_binding" and mod not in used_modules:
                used_modules.append(mod)

        for m_ieee in _IEEE_INTRINSIC_RE.finditer(line):
            ieee_features.add(m_ieee.group(1).lower())

        for m_rk in _REAL_KIND_RE.finditer(line):
            real_kinds.add(re.sub(r"\s+", " ", m_rk.group(1).strip()))

        for m_red in _REDUCTION_INTRINSIC_RE.finditer(line):
            reduction_ops.add(m_red.group(1).lower())

        if "::" in line or re.search(r"\bdimension\b", line, re.IGNORECASE):
            if _ASSUMED_SIZE_RE.search(line):
                hazards.append(
                    {
                        "code": "assumed_size_array",
                        "severity": "warning",
                        "detail": f"Assumed-size array '*' in `{line.strip()}` requires explicit extent parameters across iso_c_binding.",
                    }
                )
            non_one_bounds.extend(_declared_lower_bounds(line))

            if _ALLOC_PTR_RE.search(line):
                hazards.append(
                    {
                        "code": "allocatable_or_pointer",
                        "severity": "info",
                        "detail": f"Allocatable/pointer declaration `{line.strip()}`: pass raw C_LOC data pointer + extents or ISO_Fortran_binding.h descriptor.",
                    }
                )

        if _SAVE_RE.search(line) or (_INITIALIZED_LOCAL_RE.search(line) and not re.search(r"\bparameter\b", line, re.IGNORECASE)):
            hazards.append(
                {
                    "code": "persistent_save_state",
                    "severity": "blocker",
                    "detail": f"Stateful SAVE/DATA construct in `{line.strip()}` is not GPU-thread-safe without persistent device View refactoring.",
                }
            )

        if _COMMON_EQ_RE.search(line):
            hazards.append(
                {
                    "code": "common_or_equivalence",
                    "severity": "blocker",
                    "detail": f"Legacy COMMON/EQUIVALENCE in `{line.strip()}` aliases host memory and must be unpacked before GPU offload.",
                }
            )

    if non_one_bounds:
        unique_lbs = sorted(set(non_one_bounds))
        hazards.append(
            {
                "code": "non_unit_lower_bounds",
                "severity": "warning",
                "detail": (
                    f"Non-1 array lower bounds detected ({', '.join(unique_lbs)}). "
                    "Use Kokkos::Experimental::OffsetView or explicit halo index offsets."
                ),
            }
        )

    if ieee_features:
        hazards.append(
            {
                "code": "ieee754_intrinsics",
                "severity": "warning",
                "detail": (
                    f"IEEE 754 intrinsics/modules detected ({', '.join(sorted(ieee_features))}). "
                    "Use `Kokkos::isnan` / `Kokkos::isfinite` (never `std::isnan` inside device kernels) "
                    "and disable FTZ/fast-math."
                ),
            }
        )

    if reduction_ops:
        hazards.append(
            {
                "code": "reduction_non_associativity",
                "severity": "info",
                "detail": (
                    f"Fortran reduction intrinsics detected ({', '.join(sorted(reduction_ops))}). "
                    "Parallel `Kokkos::parallel_reduce` reorders IEEE 754 summation; verify with ULP/relative bounds."
                ),
            }
        )

    if used_modules:
        hazards.append(
            {
                "code": "module_dependencies",
                "severity": "info",
                "detail": (
                    f"Imports Fortran modules ({', '.join(used_modules)}). Check whether module globals "
                    "are read/mutated inside the kernel."
                ),
            }
        )

    return {
        "fortran_file": str(path.resolve()),
        "subroutine_name": subroutine_name,
        "line_count": len(lines),
        "has_implicit_none": has_implicit_none,
        "used_modules": used_modules,
        "non_unit_lower_bounds": sorted(set(non_one_bounds)),
        "ieee_features": sorted(ieee_features),
        "real_kinds": sorted(real_kinds),
        "reduction_intrinsics": sorted(reduction_ops),
        "hazards": hazards,
    }
