from datetime import datetime, timezone
from functools import wraps
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

try:
    from mcp.server.fastmcp import FastMCP
    from mcp.types import ToolAnnotations
except ImportError:  # pragma: no cover
    FastMCP = None  # type: ignore[assignment]
    ToolAnnotations = None  # type: ignore[assignment]

from chiefport_mcp.fortran_scanner import audit_fortran_file
from chiefport_mcp.profiles import STAGES, get_profile
from chiefport_mcp.store import (
    campaign_exists,
    archive_session,
    list_all_campaigns,
    list_all_sessions,
    load_campaign,
    load_session,
    save_campaign,
    save_session,
    search_findings,
    state_lock,
    write_findings_projection,
    session_exists,
)
from chiefport_mcp.validators import resolve_project_path, verify_evidence

FindingCategory = Literal[
    "bug",
    "perf_tip",
    "kokkos_quirk",
    "ieee754_drift",
    "cpu_portability",
    "fortran_interop",
    "layout_mismatch",
    "pcie_transfer",
    "api_doc_gap",
]
Severity = Literal["info", "warning", "blocker"]

MAX_REJECTED_ATTEMPTS_STORED = 50
LOOP_BREAKER_THRESHOLD = 3

_STAGE_LOOP_HINTS: dict[str, str] = {
    "baseline": (
        "3+ consecutive baseline rejections: verify `report_path` is relative to `project_path` "
        "and run `nsys stats --format jsonl` so ChiefPort can parse runtime directly."
    ),
    "hotspot": (
        "3+ consecutive hotspot rejections: inspect baseline JSONL `top_rows` via `get_status` "
        "or select an exact kernel/NVTX name present in the baseline profile."
    ),
    "interop_audit": (
        "3+ consecutive interop_audit rejections: call `audit_fortran_subroutine` first, address "
        "every `blocker` hazard in `blocker_mitigation`, and use `OffsetView` or explicit halo shifts for non-1 bounds."
    ),
    "translation": (
        "3+ consecutive translation rejections: call `search_past_findings` and query `OMD-mcp` "
        "(read-only) for `Kokkos::DefaultExecutionSpace` and `LayoutLeft` idioms instead of hardcoded GPU spaces. "
        "If blocked on architecture constraints, pause and ask the user."
    ),
    "correctness": (
        "3+ consecutive correctness rejections: verify strict IEEE 754 flags (`-ffp-contract=off` / `-fp-model=strict` "
        "on Host; `--fmad=false --prec-div=true --prec-sqrt=true --ftz=false` on CUDA), test `Serial` first to isolate "
        "Fortran 1-based/LayoutLeft indexing bugs from parallel reduction rounding, or call "
        "`reset_stage(session_id, 'translation', reason=...)` before retrying."
    ),
    "perf_validation": (
        "3+ consecutive perf_validation rejections: ensure CPU and GPU profiles were generated AFTER "
        "your latest C++ edit (`mtime` check), check H2D/D2H `DualView` sync placement, or call "
        "`reset_stage(session_id, 'translation', reason=...)` / ask the user before burning more runs."
    ),
}

mcp = FastMCP("chiefport-mcp") if FastMCP is not None else None

def _tool(read_only: bool = False):
    def decorator(fn):
        if not read_only:
            original = fn
            @wraps(original)
            def locked(*args, **kwargs):
                with state_lock():
                    return original(*args, **kwargs)
            fn = locked
        if mcp is not None:
            if read_only and ToolAnnotations is not None:
                return mcp.tool(annotations=ToolAnnotations(readOnlyHint=True))(fn)
            return mcp.tool()(fn)
        return fn
    return decorator

def _campaign_context(campaign_id: str | None) -> dict[str, Any] | None:
    if not campaign_id:
        return None
    camp = load_campaign(campaign_id)
    return {
        "campaign_id": camp["campaign_id"],
        "kernel_queue": camp["kernel_queue"],
        "portable_views": camp.get("portable_views", {}),
        "checkpoint": camp.get("checkpoint", "round"),
        "batch_size": camp.get("batch_size"),
        **_checkpoint_state(camp),
    }


def _checkpoint_state(camp: dict[str, Any]) -> dict[str, Any]:
    """Derive the boundary from durable sessions, including after a crash."""
    reviewed = set(camp.get("checkpoint_reviewed_sessions", []))
    states = {}
    for sid, entry in camp.get("sessions", {}).items():
        if not session_exists(sid):
            continue
        state = load_session(sid)
        if state.get("campaign_id") != camp["campaign_id"]:
            raise ValueError(f"Session '{sid}' does not belong to campaign '{camp['campaign_id']}'.")
        assigned = entry.get("kernel_name")
        recorded = state.get("kernel_name")
        if assigned and recorded and assigned != recorded:
            raise ValueError(f"Session '{sid}' kernel does not match campaign assignment.")
        states[sid] = state
    completed = [sid for sid, state in states.items() if state.get("stage") == "complete"]
    unreviewed = [sid for sid in completed if sid not in reviewed]
    policy = camp.get("checkpoint", "round")
    assigned = {item.get("kernel_name") for item in camp.get("sessions", {}).values()}
    all_done = bool(camp.get("kernel_queue")) and set(camp["kernel_queue"]).issubset(assigned) and all(
        sid in states and states[sid].get("stage") == "complete"
        for sid in camp.get("sessions", {})
    )
    pending = bool(camp.get("checkpoint_manual_pending"))
    pending |= bool(unreviewed) and (policy == "kernel" or
        (policy == "batch" and (len(unreviewed) >= camp.get("batch_size", 1) or all_done)) or
        (policy == "campaign" and all_done))
    return {"checkpoint_pending": pending, "checkpoint_unreviewed_sessions": unreviewed}


def _validate_checkpoint(checkpoint: str, batch_size: int | None) -> None:
    if checkpoint not in {"kernel", "batch", "round", "campaign"}:
        raise ValueError("checkpoint must be kernel, batch, round, or campaign.")
    if checkpoint == "batch":
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("batch checkpoint requires a positive integer batch_size.")
    elif batch_size is not None:
        raise ValueError("batch_size is only valid for batch checkpoints.")


@_tool()
def configure_checkpoint(campaign_id: str, checkpoint: str, batch_size: int | None = None) -> dict[str, Any]:
    """Change the user-selected review frequency without bypassing a pending checkpoint."""
    _validate_checkpoint(checkpoint, batch_size)
    camp = load_campaign(campaign_id)
    if _checkpoint_state(camp)["checkpoint_pending"]:
        raise ValueError("A checkpoint is pending user approval; resolve it before changing policy.")
    camp["checkpoint"] = checkpoint
    camp["batch_size"] = batch_size
    save_campaign(campaign_id, camp)
    return {"checkpoint": checkpoint, "batch_size": batch_size, **_checkpoint_state(camp)}


@_tool()
def assign_legacy_session(campaign_id: str, session_id: str, kernel_name: str) -> dict[str, Any]:
    """Assign a pre-checkpoint session to its queue entry for safe resumption."""
    camp = load_campaign(campaign_id)
    entry = camp.get("sessions", {}).get(session_id)
    if entry is None or not session_exists(session_id):
        raise ValueError("Existing campaign session not found.")
    if entry.get("kernel_name"):
        raise ValueError("Session already has a kernel assignment.")
    if kernel_name not in camp["kernel_queue"]:
        raise ValueError("Kernel is not in the campaign queue.")
    if any(v.get("kernel_name") == kernel_name for v in camp["sessions"].values()):
        raise ValueError("Kernel is already assigned to another session.")
    state = load_session(session_id)
    observed = state.get("evidence", {}).get("hotspot", {}).get("kernel_name")
    if observed and observed != kernel_name:
        raise ValueError("Kernel assignment conflicts with recorded hotspot evidence.")
    entry["kernel_name"] = kernel_name
    save_campaign(campaign_id, camp)
    state["kernel_name"] = kernel_name
    save_session(session_id, state)
    return {"session_id": session_id, "kernel_name": kernel_name}


@_tool()
def acknowledge_checkpoint(campaign_id: str) -> dict[str, Any]:
    """Record explicit user approval to proceed past the pending review checkpoint."""
    camp = load_campaign(campaign_id)
    state = _checkpoint_state(camp)
    if not state["checkpoint_pending"]:
        raise ValueError("No checkpoint is pending.")
    camp["checkpoint_reviewed_sessions"] = list(dict.fromkeys(
        camp.get("checkpoint_reviewed_sessions", []) + state["checkpoint_unreviewed_sessions"]
    ))
    camp["checkpoint_manual_pending"] = False
    save_campaign(campaign_id, camp)
    return {"acknowledged": True, **_checkpoint_state(camp)}


@_tool()
def request_round_checkpoint(campaign_id: str) -> dict[str, Any]:
    """Mark a round review due after assessment when round checkpoints are selected."""
    camp = load_campaign(campaign_id)
    if camp.get("checkpoint", "round") != "round":
        raise ValueError("Round checkpoints are not selected for this campaign.")
    camp["checkpoint_manual_pending"] = True
    save_campaign(campaign_id, camp)
    return _checkpoint_state(camp)


def _completion_next_step(campaign_id: str | None) -> str:
    if campaign_id:
        return (
            "Call export_report, then call get_campaign_status and continue with the "
            "next approved queued kernel. Resume any existing session for that kernel; "
            "otherwise initialize a campaign session. Do not pause merely because a "
            "kernel completed. Check checkpoint_pending and stop until explicit user "
            "approval and acknowledge_checkpoint if it is true. Stop at "
            "an approval gate or a blocker requiring user input."
        )
    return "Call export_report to generate the final Markdown porting summary."

def _loop_breaker_fields(stage: str, strikes: int) -> dict[str, Any]:
    if strikes < LOOP_BREAKER_THRESHOLD:
        return {}
    return {
        "loop_breaker_triggered": True,
        "loop_breaker_hint": _STAGE_LOOP_HINTS.get(
            stage,
            "3+ consecutive gate rejections on this stage: pause and ask the user before retrying.",
        ),
    }

@_tool()
def init_campaign(
    campaign_id: str,
    project_path: str,
    kernel_queue: list[str],
    target: str = "kokkos",
    overwrite: bool = False,
    checkpoint: str = "round",
    batch_size: int | None = None,
) -> dict[str, Any]:
    """Initialize a multi-kernel Fortran-to-Modern porting campaign with shared CPU/GPU View residency tracking."""
    profile = get_profile(target)
    proj = Path(project_path).expanduser().resolve()
    if not proj.is_dir():
        raise ValueError(f"project_path is not an existing directory: {project_path}")
    cleaned_queue = [k.strip() for k in kernel_queue if isinstance(k, str) and k.strip()]
    if not cleaned_queue:
        raise ValueError("kernel_queue must contain at least one subroutine/kernel name.")
    if len(set(cleaned_queue)) != len(cleaned_queue):
        raise ValueError("kernel_queue must not contain duplicate kernel names.")
    _validate_checkpoint(checkpoint, batch_size)
    if not overwrite and campaign_exists(campaign_id):
        raise ValueError(
            f"Campaign '{campaign_id}' already exists. Pass overwrite=True or call get_campaign_status."
        )

    now = datetime.now(timezone.utc).isoformat()
    campaign = {
        "campaign_id": campaign_id,
        "project_path": str(proj),
        "target": profile.name,
        "kernel_queue": cleaned_queue,
        "checkpoint": checkpoint,
        "batch_size": batch_size,
        "sessions": {},
        "portable_views": {},
        "created_at": now,
    }
    save_campaign(campaign_id, campaign)
    return campaign

@_tool(read_only=True)
def list_campaigns(
    project_path: str | None = None,
    limit: int = 25,
) -> list[dict[str, Any]]:
    """List existing multi-kernel porting campaigns (most recently updated first) for cross-chat resumption."""
    return list_all_campaigns(project_path=project_path, limit=limit)

@_tool(read_only=True)
def get_campaign_status(campaign_id: str) -> dict[str, Any]:
    """Return multi-kernel campaign progress, kernel queue status, and registered persistent DualViews/MirrorViews."""
    camp = load_campaign(campaign_id)
    session_summaries: dict[str, Any] = {}
    for sid in camp.get("sessions", {}):
        if session_exists(sid):
            st = load_session(sid)
            pv = st.get("evidence", {}).get("perf_validation", {})
            session_summaries[sid] = {
                "stage": st["stage"],
                "kernel_name": camp["sessions"][sid].get("kernel_name") or st.get("evidence", {}).get("hotspot", {}).get("kernel_name"),
                "consecutive_failures": int(st.get("consecutive_failures", 0)),
                "cpu_speedup": pv.get("cpu_speedup"),
                "gpu_speedup": pv.get("gpu_speedup"),
            }
        else:
            session_summaries[sid] = {
                "stage": "reserved",
                "kernel_name": camp["sessions"][sid].get("kernel_name"),
            }
    return {
        **camp,
        "checkpoint": camp.get("checkpoint", "round"),
        "batch_size": camp.get("batch_size"),
        **_checkpoint_state(camp),
        "session_summaries": session_summaries,
    }

@_tool()
def register_portable_view(
    campaign_id: str,
    fortran_symbol: str,
    view_type: str,
    owner_session_id: str,
    sync_strategy: Literal["DualView", "create_mirror_view_and_copy", "HostPinned"] = "DualView",
    layout: str = "DefaultExecutionSpace::array_layout",
    notes: str = "",
) -> dict[str, Any]:
    """Register a persistent performance-portable Kokkos View/DualView so CPU builds zero-copy alias Fortran memory and GPU builds reuse device residency."""
    camp = load_campaign(campaign_id)
    sym = fortran_symbol.strip()
    vtype = view_type.strip()
    if not sym or not vtype:
        raise ValueError("fortran_symbol and view_type must be non-empty.")
    if not session_exists(owner_session_id):
        raise ValueError(f"owner_session_id '{owner_session_id}' does not exist.")

    entry = {
        "fortran_symbol": sym,
        "view_type": vtype,
        "sync_strategy": sync_strategy,
        "layout": layout,
        "owner_session_id": owner_session_id,
        "notes": notes,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    camp.setdefault("portable_views", {})[sym] = entry
    save_campaign(campaign_id, camp)
    return {"registered": True, "campaign_id": campaign_id, "portable_view": entry}

@_tool()
def init_session(
    session_id: str,
    project_path: str,
    target: str = "kokkos",
    campaign_id: str | None = None,
    overwrite: bool = False,
    kernel_name: str | None = None,
) -> dict[str, Any]:
    """Initialize a new Fortran-to-Modern porting workflow session (optionally linked to a campaign)."""
    profile = get_profile(target)
    proj = Path(project_path).expanduser().resolve()
    if not proj.is_dir():
        raise ValueError(f"project_path is not an existing directory: {project_path}")
    if not overwrite and session_exists(session_id):
        raise ValueError(
            f"Session '{session_id}' already exists. Pass overwrite=True or call get_status."
        )
    if overwrite and session_exists(session_id) and load_session(session_id).get("campaign_id"):
        raise ValueError("Cannot overwrite a campaign-owned session; use reset_stage.")

    if overwrite and session_exists(session_id):
        archive_session(load_session(session_id))

    camp_ctx = _campaign_context(campaign_id)
    now = datetime.now(timezone.utc).isoformat()
    if campaign_id:
        camp = load_campaign(campaign_id)
        if Path(camp["project_path"]).resolve() != proj or camp["target"] != profile.name:
            raise ValueError("Campaign project path and target must match the session.")
        if _checkpoint_state(camp)["checkpoint_pending"]:
            raise ValueError("Campaign checkpoint is pending user approval.")
        reserved = camp["sessions"].get(session_id)
        if reserved and session_exists(session_id):
            raise ValueError("Campaign sessions cannot be overwritten; use reset_stage.")
        assigned = {v.get("kernel_name") for sid, v in camp["sessions"].items() if sid != session_id}
        if None in assigned:
            raise ValueError("A legacy session has no kernel assignment; resolve it before starting another.")
        if reserved:
            if kernel_name is not None and kernel_name != reserved.get("kernel_name"):
                raise ValueError("Session is reserved for another kernel.")
            kernel_name = reserved.get("kernel_name")
        elif kernel_name is None:
            kernel_name = next((k for k in camp["kernel_queue"] if k not in assigned), None)
        if kernel_name not in camp["kernel_queue"]:
            raise ValueError("kernel_name must identify an available kernel in the campaign queue.")
        if kernel_name in assigned:
            raise ValueError("Kernel is already assigned to a campaign session.")
        camp["sessions"][session_id] = {"registered_at": now, "kernel_name": kernel_name}
        save_campaign(campaign_id, camp)

    state: dict[str, Any] = {
        "session_id": session_id,
        "generation_id": uuid4().hex,
        "campaign_id": campaign_id,
        "kernel_name": kernel_name,
        "project_path": str(proj),
        "target": profile.name,
        "stage": STAGES[0],
        "created_at": now,
        "consecutive_failures": 0,
        "rejected_attempts": [],
        "evidence": {},
        "history": [],
        "findings": [],
    }
    save_session(session_id, state)
    if overwrite:
        write_findings_projection(session_id)
    res: dict[str, Any] = {
        "session_id": session_id,
        "campaign_id": campaign_id,
        "kernel_name": kernel_name,
        "target": profile.name,
        "stage": state["stage"],
        **profile.stage_guidance[state["stage"]],
    }
    if camp_ctx is not None:
        res["campaign_context"] = camp_ctx
    return res

@_tool(read_only=True)
def list_sessions(
    project_path: str | None = None,
    campaign_id: str | None = None,
    stage: str | None = None,
    limit: int = 25,
) -> list[dict[str, Any]]:
    """List existing porting sessions (most recently updated first) so resumed chats can discover active work."""
    return list_all_sessions(
        project_path=project_path,
        campaign_id=campaign_id,
        stage=stage,
        limit=limit,
    )

@_tool(read_only=True)
def audit_fortran_subroutine(
    session_id: str,
    fortran_file: str,
    subroutine_name: str,
) -> dict[str, Any]:
    """Statically scan a Fortran subroutine for assumed-size '*', non-1 halo lower bounds, SAVE/COMMON state, and module globals."""
    state = load_session(session_id)
    f_path = resolve_project_path(state, fortran_file)
    return audit_fortran_file(f_path, subroutine_name)

@_tool(read_only=True)
def get_status(session_id: str) -> dict[str, Any]:
    """Return the current workflow stage, guidance, failure streak status, and any campaign portable Views."""
    state = load_session(session_id)
    profile = get_profile(state["target"])
    stage = state["stage"]
    strikes = int(state.get("consecutive_failures", 0))
    camp_ctx = _campaign_context(state.get("campaign_id"))
    if stage == "complete":
        res: dict[str, Any] = {
            "session_id": session_id,
            "campaign_id": state.get("campaign_id"),
            "target": state["target"],
            "stage": "complete",
            "rejected_attempt_count": len(state.get("rejected_attempts", [])),
            "next_step": _completion_next_step(state.get("campaign_id")),
        }
        if camp_ctx is not None:
            res["campaign_context"] = camp_ctx
        return res

    res = {
        "session_id": session_id,
        "campaign_id": state.get("campaign_id"),
        "target": state["target"],
        "stage": stage,
        "consecutive_failures": strikes,
        **profile.stage_guidance[stage],
        **_loop_breaker_fields(stage, strikes),
    }
    if camp_ctx is not None:
        res["campaign_context"] = camp_ctx
    return res

@_tool()
def submit_evidence(session_id: str, evidence: dict[str, Any]) -> dict[str, Any]:
    """Verify evidence for the current stage, logging rejected attempts and triggering a 3-strike loop breaker on repeated failures."""
    state = load_session(session_id)
    profile = get_profile(state["target"])
    stage = state["stage"]
    if stage == "complete":
        return {"advanced": False, "message": "Session is already complete."}

    campaign_id = state.get("campaign_id")
    if campaign_id and _checkpoint_state(load_campaign(campaign_id))["checkpoint_pending"]:
        return {"advanced": False, "stage": stage, "error": "Campaign checkpoint is pending user approval."}
    assigned_kernel = state.get("kernel_name")
    if campaign_id and not assigned_kernel:
        assigned_kernel = load_campaign(campaign_id).get("sessions", {}).get(session_id, {}).get("kernel_name")
    if stage == "hotspot" and assigned_kernel and evidence.get("kernel_name") != assigned_kernel:
        return {"advanced": False, "stage": stage, "error": "Hotspot must match the session's assigned kernel."}

    ok, msg, normalized = verify_evidence(stage, evidence, state, profile)
    if not ok:
        strikes = int(state.get("consecutive_failures", 0)) + 1
        state["consecutive_failures"] = strikes
        rejected = state.setdefault("rejected_attempts", [])
        total_attempt_num = int(state.get("total_rejected_attempts", len(rejected))) + 1
        state["total_rejected_attempts"] = total_attempt_num
        rejected.append(
            {
                "attempt": total_attempt_num,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "stage": stage,
                "error": msg,
            }
        )
        if len(rejected) > MAX_REJECTED_ATTEMPTS_STORED:
            del rejected[:-MAX_REJECTED_ATTEMPTS_STORED]
        save_session(session_id, state)

        return {
            "advanced": False,
            "stage": stage,
            "error": msg,
            "consecutive_failures": strikes,
            **_loop_breaker_fields(stage, strikes),
            **profile.stage_guidance[stage],
        }

    state["consecutive_failures"] = 0
    state["evidence"][stage] = normalized
    next_stage = STAGES[STAGES.index(stage) + 1]
    state["stage"] = next_stage
    save_session(session_id, state)

    result: dict[str, Any] = {"advanced": True, "message": msg, "next_stage": next_stage}
    if normalized.get("portability_advisories"):
        result["portability_advisories"] = normalized["portability_advisories"]
    if next_stage == "complete":
        result["next_step"] = _completion_next_step(state.get("campaign_id"))
    else:
        result.update(profile.stage_guidance[next_stage])
        camp_ctx = _campaign_context(state.get("campaign_id"))
        if camp_ctx is not None and next_stage in {"translation", "perf_validation"}:
            result["campaign_portable_views"] = camp_ctx["portable_views"]
    return result

@_tool()
def reset_stage(session_id: str, stage: str, reason: str = "") -> dict[str, Any]:
    """Roll the workflow back to an earlier or current stage, resetting consecutive failures and archiving superseded evidence."""
    if stage not in STAGES or stage == "complete":
        raise ValueError(f"Invalid stage '{stage}'.")
    state = load_session(session_id)
    if state["stage"] == "complete" and state.get("campaign_id"):
        camp = load_campaign(state["campaign_id"])
        if session_id in camp.get("checkpoint_reviewed_sessions", []):
            camp["checkpoint_reviewed_sessions"].remove(session_id)
            save_campaign(state["campaign_id"], camp)
    current_idx = STAGES.index(state["stage"])
    target_idx = STAGES.index(stage)
    if target_idx > current_idx:
        raise ValueError(
            f"Cannot jump forward from '{state['stage']}' to '{stage}'; use submit_evidence."
        )

    superseded = {
        s: state["evidence"].pop(s)
        for s in STAGES[target_idx:]
        if s in state["evidence"]
    }
    if superseded:
        state.setdefault("history", []).append(
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "from_stage": state["stage"],
                "to_stage": stage,
                "reason": reason,
                "superseded_evidence": superseded,
            }
        )

    profile = get_profile(state["target"])
    state["stage"] = stage
    state["consecutive_failures"] = 0
    save_session(session_id, state)
    return {"stage": stage, **profile.stage_guidance[stage]}

@_tool()
def log_finding(
    session_id: str,
    category: FindingCategory,
    summary: str,
    details: str,
    severity: Severity = "info",
    file_path: str | None = None,
) -> dict[str, Any]:
    """Log a bug, CPU/GPU performance tip, portability issue, Fortran interop quirk, or OMD-mcp API doc gap."""
    state = load_session(session_id)
    entry = {
        "id": len(state["findings"]) + 1,
        "session_id": session_id,
        "generation_id": state.get("generation_id"),
        "campaign_id": state.get("campaign_id"),
        "target": state["target"],
        "project_path": state.get("project_path"),
        "kernel_name": state.get("kernel_name") or state.get("evidence", {}).get("hotspot", {}).get("kernel_name"),
        "stage": state["stage"],
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "category": category,
        "severity": severity,
        "summary": summary,
        "details": details,
        "file_path": file_path,
    }
    state["findings"].append(entry)
    save_session(session_id, state)
    write_findings_projection(session_id)
    return {"logged": True, "finding_id": entry["id"], "stage": state["stage"]}

@_tool()
def rebuild_findings_projection(session_id: str) -> dict[str, Any]:
    """Rebuild a session findings view from its authoritative saved records."""
    path = write_findings_projection(session_id)
    return {"session_id": session_id, "path": str(path)}

@_tool(read_only=True)
def search_past_findings(
    query: str,
    category: FindingCategory | None = None,
    limit: int = 10,
) -> list[dict[str, Any]]:
    """Search ChiefPort's local findings log for bugs, CPU/GPU portability tips, and Fortran/Kokkos quirks."""
    return search_findings(query=query, category=category, limit=limit)

@_tool(read_only=True)
def export_report(session_id: str) -> str:
    """Export a Markdown porting report with CPU + GPU benchmarks, portability checks, gate telemetry, and findings."""
    state = load_session(session_id)
    ev = state.get("evidence", {})
    history = state.get("history", [])
    rejected = state.get("rejected_attempts", [])
    findings = state.get("findings", [])

    lines = [
        f"# ChiefPort Report: `{session_id}`",
        f"- **Target:** `{state['target']}` *(CPU Host + GPU Device Performance-Portable)*",
        f"- **Project:** `{state['project_path']}`",
        f"- **Stage:** `{state['stage']}`",
    ]
    if state.get("campaign_id"):
        lines.append(f"- **Campaign:** `{state['campaign_id']}`")
    lines.append("")

    if "hotspot" in ev:
        hs = ev["hotspot"]
        lines.extend([
            "## Hotspot Analysis",
            f"- **Target Kernel:** `{hs['kernel_name']}`",
            f"- **Share of Runtime:** {float(hs['pct_total_time']):.1f}%",
            f"- **Bottleneck:** `{hs['bottleneck']}`",
            "",
        ])

    if "interop_audit" in ev:
        ia = ev["interop_audit"]
        audit = ia.get("audit", {})
        lines.extend([
            "## Fortran Interop & IEEE 754 Audit",
            f"- **Source:** `{ia['fortran_file']}` (`{ia['subroutine_name']}`)",
            f"- **Indexing Strategy:** `{ia['indexing_strategy']}`",
            f"- **`IMPLICIT NONE` Present:** `{audit.get('has_implicit_none')}`",
        ])
        if audit.get("real_kinds"):
            lines.append(f"- **Fortran Real Kinds:** {', '.join(f'`{k}`' for k in audit['real_kinds'])}")
        if audit.get("ieee_features"):
            lines.append(f"- **IEEE 754 Intrinsics:** {', '.join(f'`{f}`' for f in audit['ieee_features'])}")
        if ia.get("blocker_mitigation"):
            lines.append(f"- **Blocker Mitigation:** {ia['blocker_mitigation']}")
        hazards = audit.get("hazards", [])
        if hazards:
            lines.extend(["", "| Severity | Hazard Code | Detail |", "| :--- | :--- | :--- |"])
            for h in hazards:
                lines.append(f"| `{h['severity']}` | `{h['code']}` | {h['detail']} |")
        lines.append("")

    if "translation" in ev:
        tr = ev["translation"]
        constructs = ", ".join(f"`{c}`" for c in tr.get("kokkos_constructs", []))
        files_md = ", ".join(f"`{f}`" for f in tr.get("modified_files", []))
        lines.extend([
            "## Performance-Portable Translation Summary",
            f"- **Modified Files:** {files_md}",
            f"- **Kokkos Constructs:** {constructs}",
            f"- **CPU/GPU Layout Strategy:** {tr.get('layout_strategy')}",
            f"- **Fortran `iso_c_binding` Interop:** `{tr.get('uses_iso_c_binding')}`",
        ])
        for adv in tr.get("portability_advisories", []):
            lines.append(f"- **Portability Advisory:** {adv}")
        lines.append("")

    if "correctness" in ev:
        co = ev["correctness"]
        ieee = co.get("ieee754_compliance", {})
        hosts = ", ".join(f"`{b}`" for b in co.get("host_backends_tested", [])) or "—"
        devs = ", ".join(f"`{b}`" for b in co.get("device_backends_tested", [])) or "*(CPU-only env)*"
        lines.extend([
            "## IEEE 754 Numerical Correctness (CPU + GPU)",
            f"- **Build Passed:** `{co['build_passed']}`",
            f"- **IEEE 754 Strict Mode:** `{ieee.get('ieee_strict_mode', True)}` "
            f"(NaN/Inf Checked: `{ieee.get('nan_inf_checked')}`, Subnormals Preserved: `{ieee.get('subnormals_preserved', True)}`, "
            f"Parallel Reductions: `{ieee.get('has_parallel_reductions', False)}`)",
            f"- **Host Compiler Flags:** `{ieee.get('compiler_flags_host', 'unspecified')}`",
        ])
        if ieee.get("compiler_flags_device"):
            lines.append(f"- **Device Compiler Flags:** `{ieee['compiler_flags_device']}`")
        lines.extend([
            f"- **CPU Host Backends Verified:** {hosts}",
            f"- **GPU Device Backends Verified:** {devs}",
        ])
        if co.get("cpu_only_environment") and co.get("cpu_only_reason"):
            lines.append(f"- **CPU-Only Environment Note:** {co['cpu_only_reason']}")
        if co.get("fields"):
            lines.extend([
                "",
                "| Field | Max Abs Error | Abs Tol | Max Rel Error | Rel Tol | Max ULP | RMS Error |",
                "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
            ])
            for fm in co["fields"]:
                rel_e = f"`{float(fm['max_rel_error']):.3e}`" if fm.get("max_rel_error") is not None else "—"
                rel_t = f"`{float(fm['rel_tolerance']):.3e}`" if fm.get("rel_tolerance") is not None else "—"
                ulp_e = f"`{int(fm['max_ulp_error'])}`" if fm.get("max_ulp_error") is not None else "—"
                rms_e = f"`{float(fm['rms_error']):.3e}`" if fm.get("rms_error") is not None else "—"
                lines.append(
                    f"| `{fm['name']}` | `{float(fm['max_abs_error']):.3e}` | "
                    f"`{float(fm['abs_tolerance']):.3e}` | {rel_e} | {rel_t} | {ulp_e} | {rms_e} |"
                )
        elif co.get("max_abs_error") is not None:
            ulp_str = (
                f", max ULP `{int(co['max_ulp_error'])}`"
                if co.get("max_ulp_error") is not None
                else ""
            )
            lines.append(
                f"- **Max Absolute Error:** `{float(co['max_abs_error']):.3e}` "
                f"(tolerance `<= {float(co['tolerance']):.3e}`{ulp_str})"
            )
        lines.append("")

    if "baseline" in ev and "perf_validation" in ev:
        pv = ev["perf_validation"]
        base_ms = float(ev["baseline"]["baseline_runtime_ms"])
        cpu_ms = float(pv["cpu_runtime_ms"])
        cpu_spd = float(pv["cpu_speedup"])
        lines.extend([
            "## Performance Summary (CPU Host & GPU Device)",
            f"- **Floating-Point Contract:** Baseline `{ev['baseline'].get('fp_mode', 'ieee754_strict')}` vs. "
            f"Ported `{pv.get('fp_mode', 'ieee754_strict')}`",
            "",
            "| Execution Target | Backend | Elapsed runtime (ms) | Speedup vs. Fortran CPU | Notes |",
            "| :--- | :--- | :--- | :--- | :--- |",
            f"| **Fortran Baseline** | CPU | {base_ms:.2f} | 1.00x | `{ev['baseline']['report_path']}` |",
            f"| **Kokkos CPU Host** | `{pv.get('cpu_backend', 'OpenMP')}` | {cpu_ms:.2f} | **{cpu_spd:.2f}x** | `{pv['cpu_report_path']}` |",
        ])
        if pv.get("gpu_end_to_end_runtime_ms") is not None:
            gpu_ms = float(pv["gpu_end_to_end_runtime_ms"])
            gpu_spd = float(pv["gpu_speedup"])
            gpu_note = f"`{pv['gpu_report_path']}`"
            lines.append(
                f"| **Kokkos GPU Device** | `{pv.get('gpu_backend', 'CUDA')}` | {gpu_ms:.2f} | **{gpu_spd:.2f}x** | {gpu_note} |"
            )
        lines.append("")

        if pv.get("transfer_overhead_pct") is not None:
            lines.append(
                f"- **GPU PCIe Transfer Overhead:** {float(pv['transfer_overhead_pct']):.1f}% "
                f"(H2D: {float(pv.get('h2d_ms', 0.0)):.2f} ms, D2H: {float(pv.get('d2h_ms', 0.0)):.2f} ms)"
            )
        top_kernels = pv.get("top_gpu_kernels", [])
        if top_kernels:
            lines.extend([
                "",
                "### Top Ported GPU Kernels (`nsys stats` JSONL)",
                "| Kernel | Time (ms) | Share (%) | Instances |",
                "| :--- | :--- | :--- | :--- |",
            ])
            for k in top_kernels[:5]:
                lines.append(
                    f"| `{k['name']}` | {float(k['total_time_ms']):.3f} | "
                    f"{float(k['pct_time']):.1f}% | {int(k['instances'])} |"
                )
        lines.append("")

    if rejected:
        total_rej = int(state.get("total_rejected_attempts", len(rejected)))
        lines.extend([
            f"## Gate Telemetry ({total_rej} Rejected Attempt(s))",
            "",
            "| Attempt | Stage | Rejection Reason |",
            "| :--- | :--- | :--- |",
        ])
        for r in rejected[-10:]:
            err_clean = str(r["error"]).replace("|", "\\|")
            lines.append(f"| #{r['attempt']} | `{r['stage']}` | {err_clean} |")
        lines.append("")

    if history:
        lines.append("## Rollback History")
        for idx, h in enumerate(history, 1):
            reason_suffix = f" — {h['reason']}" if h.get("reason") else ""
            lines.append(
                f"- **Iteration {idx}:** `{h['from_stage']}` -> `{h['to_stage']}`{reason_suffix}"
            )
        lines.append("")

    lines.append("## Findings & Tips")
    if not findings:
        lines.append("_No findings logged._")
    else:
        for f in findings:
            loc = f" (`{f['file_path']}`)" if f.get("file_path") else ""
            lines.append(
                f"- **[{f['category']} | {f['severity']}]** *(stage: {f['stage']})* {f['summary']}{loc}"
            )
            lines.append(f"  - {f['details']}")

    return "\n".join(lines)

def main() -> None:
    if mcp is None:
        raise RuntimeError("The 'mcp' package is required to run chiefport-mcp.")
    mcp.run()

if __name__ == "__main__":
    main()
