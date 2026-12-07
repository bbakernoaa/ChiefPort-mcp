from datetime import datetime, timezone
import json
import os
import re
import tempfile
from filelock import FileLock
from pathlib import Path
from typing import Any

_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")

def _base_dir() -> Path:
    env_home = os.environ.get("CHIEFPORT_HOME")
    if env_home:
        return Path(env_home).expanduser().resolve()
    return (Path.home() / ".chiefport").resolve()

def _sessions_dir() -> Path:
    return _base_dir() / "sessions"

def _campaigns_dir() -> Path:
    return _base_dir() / "campaigns"

def _findings_log() -> Path:
    return _base_dir() / "findings_log.jsonl"

def _ensure_dirs() -> None:
    _sessions_dir().mkdir(parents=True, exist_ok=True)
    _campaigns_dir().mkdir(parents=True, exist_ok=True)

def _safe_json_path(directory: Path, item_id: str, label: str) -> Path:
    if not isinstance(item_id, str) or not _ID_RE.match(item_id):
        raise ValueError(
            f"Invalid {label}: use 1-128 alphanumeric, '.', '_', or '-' characters "
            "(starting with an alphanumeric character)."
        )
    resolved_dir = directory.resolve()
    path = (resolved_dir / f"{item_id}.json").resolve()
    if not path.is_relative_to(resolved_dir):
        raise ValueError(f"Invalid {label} path for '{item_id}'.")
    return path

def state_lock() -> FileLock:
    _ensure_dirs()
    return FileLock(str(_base_dir() / "state.lock"))


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    _ensure_dirs()
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", delete=False) as handle:
            tmp = Path(handle.name)
            json.dump(payload, handle, indent=2)
        tmp.replace(path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)

def session_exists(session_id: str) -> bool:
    return _safe_json_path(_sessions_dir(), session_id, "session_id").is_file()

def load_session(session_id: str) -> dict[str, Any]:
    path = _safe_json_path(_sessions_dir(), session_id, "session_id")
    if not path.is_file():
        raise ValueError(f"Session '{session_id}' not found.")
    return json.loads(path.read_text(encoding="utf-8"))

def save_session(session_id: str, state: dict[str, Any]) -> None:
    path = _safe_json_path(_sessions_dir(), session_id, "session_id")
    state["updated_at"] = datetime.now(timezone.utc).isoformat()
    _atomic_write_json(path, state)

def list_all_sessions(
    project_path: str | None = None,
    campaign_id: str | None = None,
    stage: str | None = None,
    limit: int = 25,
) -> list[dict[str, Any]]:
    sdir = _sessions_dir()
    if limit <= 0 or not sdir.is_dir():
        return []
    proj_filter = str(Path(project_path).expanduser().resolve()) if project_path else None

    entries: list[tuple[str, dict[str, Any]]] = []
    for p in sdir.glob("*.json"):
        try:
            st = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(st, dict) or "session_id" not in st:
            continue
        if proj_filter and st.get("project_path") != proj_filter:
            continue
        if campaign_id and st.get("campaign_id") != campaign_id:
            continue
        if stage and st.get("stage") != stage:
            continue

        updated = str(st.get("updated_at") or st.get("created_at") or "")
        summary = {
            "session_id": st["session_id"],
            "stage": st.get("stage"),
            "target": st.get("target"),
            "project_path": st.get("project_path"),
            "campaign_id": st.get("campaign_id"),
            "kernel_name": st.get("evidence", {}).get("hotspot", {}).get("kernel_name"),
            "consecutive_failures": int(st.get("consecutive_failures", 0)),
            "rejected_attempt_count": len(st.get("rejected_attempts", [])),
            "updated_at": updated,
        }
        entries.append((updated, summary))

    entries.sort(key=lambda item: item[0], reverse=True)
    return [item[1] for item in entries[:limit]]

def campaign_exists(campaign_id: str) -> bool:
    return _safe_json_path(_campaigns_dir(), campaign_id, "campaign_id").is_file()

def load_campaign(campaign_id: str) -> dict[str, Any]:
    path = _safe_json_path(_campaigns_dir(), campaign_id, "campaign_id")
    if not path.is_file():
        raise ValueError(f"Campaign '{campaign_id}' not found.")
    return json.loads(path.read_text(encoding="utf-8"))

def save_campaign(campaign_id: str, campaign: dict[str, Any]) -> None:
    path = _safe_json_path(_campaigns_dir(), campaign_id, "campaign_id")
    campaign["updated_at"] = datetime.now(timezone.utc).isoformat()
    _atomic_write_json(path, campaign)

def list_all_campaigns(
    project_path: str | None = None,
    limit: int = 25,
) -> list[dict[str, Any]]:
    cdir = _campaigns_dir()
    if limit <= 0 or not cdir.is_dir():
        return []
    proj_filter = str(Path(project_path).expanduser().resolve()) if project_path else None

    entries: list[tuple[str, dict[str, Any]]] = []
    for p in cdir.glob("*.json"):
        try:
            camp = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(camp, dict) or "campaign_id" not in camp:
            continue
        if proj_filter and camp.get("project_path") != proj_filter:
            continue

        updated = str(camp.get("updated_at") or camp.get("created_at") or "")
        summary = {
            "campaign_id": camp["campaign_id"],
            "target": camp.get("target"),
            "project_path": camp.get("project_path"),
            "kernel_queue": camp.get("kernel_queue", []),
            "session_count": len(camp.get("sessions", {})),
            "portable_view_count": len(camp.get("portable_views", {})),
            "updated_at": updated,
        }
        entries.append((updated, summary))

    entries.sort(key=lambda item: item[0], reverse=True)
    return [item[1] for item in entries[:limit]]

def append_global_finding(entry: dict[str, Any]) -> None:
    _ensure_dirs()
    flog = _findings_log()
    with flog.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")

def search_findings(
    query: str,
    category: str | None = None,
    limit: int = 10,
) -> list[dict[str, Any]]:
    flog = _findings_log()
    if limit <= 0 or not flog.is_file():
        return []
    tokens = query.lower().split()
    if not tokens and category is None:
        return []
    matches: list[dict[str, Any]] = []
    for line in flog.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue
        if category and item.get("category") != category:
            continue
        haystack = (
            f"{item.get('summary', '')} {item.get('details', '')} {item.get('target', '')}"
        ).lower()
        if all(tok in haystack for tok in tokens):
            matches.append(item)
    return matches[-limit:]
