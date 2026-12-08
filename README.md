# ChiefPort-mcp

**ChiefPort-mcp** is a stateful finite-state-machine (FSM) Model Context Protocol (MCP) gatekeeper server for **Fortran-to-Modern (C++/Kokkos)** HPC porting workflows.

It coordinates a clean three-way separation of concerns:

1. **`nsight` (`OMD-skills`)**: Collects CPU (`--trace=osrt,nvtx`) and GPU (`--trace=cuda,nvtx,osrt`) profiles and exports structured `nsys stats --format json` / `jsonl` summary files.
2. **`chiefport-mcp` (this server)**: Owns session/campaign state, deterministic artifact verification, Fortran static interop/IEEE auditing, CPU + GPU portability checks, 3-strike loop breaking, and cross-session porting memory (`findings_log.jsonl`).
3. **`omd-mcp` (Read-Only API & Reference Docs)**: Queried strictly during the `translation` stage for read-only Kokkos API signatures, headers, and C++ idioms.

---

## Key Capabilities

- **7-Stage Evidence-Gated FSM**: `baseline` -> `hotspot` -> `interop_audit` -> `translation` -> `correctness` -> `perf_validation` -> `complete`.
- **Zero-Trust Nsight JSON / JSONL Parsing**: Directly parses `nsys stats --format json` and `--format jsonl` (`cuda_gpu_kern_sum:base`, `cuda_gpu_mem_time_sum`, `nvtx_sum`, `osrt_sum`), verifying SHA-256 hashes and `mtime` freshness against modified source files.
- **CPU + GPU Performance Portability**: Rejects hardcoded device spaces (`Kokkos::CudaSpace`, `Kokkos::Cuda`, raw CUDA calls), enforces `>= 1` Host (`Serial`/`OpenMP`/`Threads`) and `>= 1` Device (`CUDA`/`HIP`/`SYCL`) backend in correctness, requires `>= 0.80x` CPU parity alongside GPU speedup, and flags PCIe H2D/D2H copy traps (`> 25%` transfer overhead).
- **Strict IEEE 754 Verification**: Audits Fortran subroutines for `ieee_arithmetic`, precision kinds, and reductions; blocks `-ffast-math`/`--use_fast_math`/`-fp-model=fast`/`--ftz=true`; enforces explicit FMA contraction flags (`-ffp-contract=off`, `-fp-model=strict`, `--fmad=false`); checks `Max ULP` and `NaN`/`Inf` safety; and guarantees apples-to-apples `fp_mode` benchmark comparisons.
- **Multi-Kernel Campaigns & Portable View Registry**: Tracks shared `Kokkos::DualView` and `create_mirror_view_and_copy` buffers across subroutine boundaries.
- **Cross-Chat Discovery & 3-Strike Loop Breaker**: Provides `list_sessions` and `list_campaigns` for resuming work across sessions and injects targeted stage hints after 3 consecutive gate rejections.

---

## Quick Start

With Python 3.11 or later, create a virtual environment and install the project
and its development dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
python -m pytest -v
chiefport-mcp
```

Alternatively, with `uv`:

```bash
uv sync --extra dev
uv run pytest -v
uv run chiefport-mcp
```

## Docker

The image installs the server from source on `python:3.12-slim` and runs it as a
non-root user (`10001`). `chiefport-mcp` is a **stdio** MCP server with no network
listener, so `docker run -i` (stdin attached) is required and no ports are
exposed.

Build the image locally:

```bash
docker build -t chiefport-mcp:local .
```

Run it against a porting project. The project is mounted read-only because the
server only reads the Fortran sources, evidence files, and Nsight reports; state
is written to `/state` (`CHIEFPORT_HOME`), so it survives container removal:

```bash
docker run -i --rm --pull=never \
  -v "$PWD:/workspace:ro" \
  -v chiefport-state:/state \
  chiefport-mcp:local
```

This is the argv your MCP client spawns, not a command to paste into a shell.
The server reads newline-delimited JSON-RPC from stdin, so running it
interactively feeds a blank line to the parser and you get:

```text
Received exception from stream: 1 validation error for JSONRPCMessage
  Invalid JSON: EOF while parsing a value at line 2 column 0 [type=json_invalid, input_value='\n', input_type=str]
```

That is expected when no client is attached. Exiting immediately with status 0
and no output is also normal: the server stops at end of input.

To check the image by hand, pipe real protocol frames instead of typing them:

```bash
printf '%s\n%s\n' \
  '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"manual","version":"0"}}}' \
  '{"jsonrpc":"2.0","method":"notifications/initialized"}' \
  | docker run -i --rm --pull=never chiefport-mcp:local
```

Because the project is visible only at its mount point inside the container,
pass the container-side path to the tools (`init_session`, `init_campaign`):

```json
{"session_id": "swe-halo", "project_path": "/workspace", "target": "kokkos"}
```

`--pull=never` keeps the locally built tag from being replaced by a same-named
image from a registry. See `mcp.example.docker.json` for the equivalent
`mcpServers` entry.

To reuse state with a host-side installation instead of the named volume, bind
`-v "$HOME/.chiefport:/state"`. On Linux the container runs as uid `10001`, so a
host directory owned by your account is not writable there: either keep the
named volume or pre-create the directory with matching ownership. Add
`--user "$(id -u):$(id -g)"` only if the read-only project mount is not readable,
and use a host-owned state directory in that case.

Optional hardening: `--read-only --tmpfs /tmp` works with the named state volume
because all writes go to `/state`.

## Development checks

Install the Git hook once after installing the development dependencies:

```bash
pre-commit install
```

Before committing, run `python -m pytest -q` and `pre-commit run --all-files`.
CI runs both checks on Python 3.11 and 3.12. The pre-commit hook also runs
Python compilation checks and the test suite.

## IEEE 754 and evidence requirements

Provide the Fortran compiler flags for the baseline and the host and device
compiler flags for correctness and performance. Strict mode requires explicit
FMA contraction controls; the IEEE FMA mode permits FMA but still rejects
known unsafe math flags. The floating-point mode must match across the baseline,
correctness, and performance stages. Correctness requires explicit confirmation
of NaN/Inf checks and preserved subnormals. Performance must meet CPU parity
and show a GPU speedup when a GPU is tested.

Provide `workload_id` and `baseline_runtime_ms` for a timed workload. At
performance validation, use the same workload ID, inputs, iteration count, and
timing boundaries, and provide `cpu_runtime_ms` and `gpu_end_to_end_runtime_ms`
as elapsed wall-clock milliseconds (including GPU synchronization and transfers).
The server compares those elapsed measurements; Nsight API and kernel totals
are diagnostics, not elapsed wall time. GPU kernel totals are checked against
`gpu_runtime_ms` if both are supplied. Changes to translated source require resetting and
revalidating the translation stage before submitting new evidence. Changes to
the audited Fortran source require resetting to `interop_audit` and re-auditing. Existing
sessions created before source hashes were recorded must also reset translation.

These gates validate supplied flags, metrics, and files; they do not run builds,
inspect compiler invocations, or prove IEEE 754 compliance independently. A test
log, when supplied, is checked for presence and freshness rather than interpreted.
Use actual build and test records and independently verify the target hardware.

## MCP Client Configuration

See `mcp.example.json` for configuring `chiefport-mcp` alongside `omd-mcp`, and
`mcp.example.docker.json` for the containerized variant. Use one or the other:
listing both serves the same 18 tools twice.

```json
{
  "mcpServers": {
    "chiefport-mcp": {
      "command": "uv",
      "args": ["--directory", "/ABSOLUTE/PATH/TO/ChiefPort-mcp", "run", "chiefport-mcp"],
      "env": {
        "CHIEFPORT_HOME": "~/.chiefport"
      }
    },
    "omd-mcp": {
      "command": "uv",
      "args": ["--directory", "/ABSOLUTE/PATH/TO/OMD-mcp", "run", "omd-mcp"]
    }
  }
}
```

The `mcpServers` shape above is what VS Code and Claude Desktop read. Other
clients use a different shape; configure those separately.

### opencode

opencode (v2) stores servers under `mcp.servers` and takes the command as an
array. Let the CLI write it, so the layout matches your installed version:

```bash
opencode mcp add chiefport-mcp --global \
  -- uv --directory /ABSOLUTE/PATH/TO/ChiefPort-mcp run chiefport-mcp
```

Drop `--global` to register it for one project instead. The result in
`~/.config/opencode/opencode.json` is:

```jsonc
{
  "mcp": {
    "servers": {
      "chiefport-mcp": {
        "type": "local",
        "command": ["uv", "--directory", "/ABSOLUTE/PATH/TO/ChiefPort-mcp", "run", "chiefport-mcp"]
      }
    }
  }
}
```

For the container, pass the `docker run` argv the same way:

```bash
opencode mcp add chiefport-mcp --global \
  -- docker run -i --rm --pull=never \
     -v /ABSOLUTE/PATH/TO/PORTING/PROJECT:/workspace:ro \
     -v chiefport-state:/state \
     chiefport-mcp:local
```

With the container, pass `"project_path": "/workspace"` to `init_session`, since
your project only exists at its mount point inside the container.

Confirm the connection before opening a session:

```bash
opencode mcp list
```

A working entry reports `✓ chiefport-mcp  connected`. Tools are exposed as
`chiefport-mcp_<tool>`; under the default Code Mode they are grouped as
`tools.chiefport_mcp.<tool>(...)`.

Add `"protocol": "legacy"` to the entry only if startup is slow. opencode probes
newer protocol revisions first, and this server answers the probe with an error
rather than a hang, so the fallback is normally immediate.

## Exposed MCP Tools (18)

- **Session Lifecycle & Gates**: `init_session`, `list_sessions`, `get_status`, `audit_fortran_subroutine`, `submit_evidence`, `reset_stage`, `export_report`
- **Multi-Kernel Campaigns**: `init_campaign`, `list_campaigns`, `get_campaign_status`, `register_portable_view`, `configure_checkpoint`, `assign_legacy_session`, `request_round_checkpoint`, `acknowledge_checkpoint`

Campaigns accept `checkpoint="kernel"`, `"batch"`, `"round"` (default), or
`"campaign"`. For `batch`, pass a positive integer `batch_size`; omit it for
other choices. Sessions reserve a queued kernel at initialization; pass
`kernel_name` explicitly or omit it to reserve the first available kernel.
Completed sessions determine kernel and batch boundaries on resume. The agent
calls `request_round_checkpoint` after assessment for a round boundary, then
calls `acknowledge_checkpoint` only after the user explicitly approves.
Use `configure_checkpoint` to change the preference; a pending review cannot
be bypassed by changing it. Use `assign_legacy_session` to associate an older
unassigned session with a queued kernel before starting more sessions.
While a checkpoint is pending, new sessions and evidence submission are
blocked. The server cannot independently verify human approval or detect a
round boundary; the agent remains responsible for both. Evidence validation
and other approval requirements still apply.
- **Institutional Porting Memory**: `log_finding`, `search_past_findings`, `rebuild_findings_projection`

### Findings and artifact locations

ChiefPort uses `CHIEFPORT_HOME` (default `~/.chiefport`) for `sessions/`,
`campaigns/`, and `findings/{session_id}/findings.json`. Session state is the
authoritative source for new findings; the per-session file is a readable,
rebuildable view. If a projection is missing or damaged, call
`rebuild_findings_projection(session_id)`; a failure after session save means
the record may already exist, so search before retrying a write. The legacy
`findings_log.jsonl` remains in place and is searched alongside session state.
`search_past_findings` searches across projects in that same root and includes
source session, project and kernel when known (`null` when unavailable).
Session generations have distinct IDs; before a standalone session is overwritten,
its findings are retained under `archive/sessions/`. Ambiguous same-generation
identities are returned with `identity_conflict: true` so unrelated searches
continue; malformed legacy data produces an error and is retained for inspection.

The Nsight porting skill keeps project-local scripts, logs, reports and profiles
under `.nsight-ai-port/`; see its `references/artifact-layout.md` for the new
layout and legacy path rules. These locations are separate from ChiefPort's
shared state. Host-only results do not establish GPU verification.
