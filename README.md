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

See `mcp.example.json` for configuring `chiefport-mcp` alongside `omd-mcp`:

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

## Exposed MCP Tools (13)

- **Session Lifecycle & Gates**: `init_session`, `list_sessions`, `get_status`, `audit_fortran_subroutine`, `submit_evidence`, `reset_stage`, `export_report`
- **Multi-Kernel Campaigns**: `init_campaign`, `list_campaigns`, `get_campaign_status`, `register_portable_view`
- **Institutional Porting Memory**: `log_finding`, `search_past_findings`
