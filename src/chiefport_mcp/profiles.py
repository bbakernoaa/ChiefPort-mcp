from dataclasses import dataclass

STAGES = [
    "baseline",
    "hotspot",
    "interop_audit",
    "translation",
    "correctness",
    "perf_validation",
    "complete",
]

HOST_BACKENDS = ("Serial", "OpenMP", "Threads")
DEVICE_BACKENDS = ("CUDA", "HIP", "SYCL")
FP_MODES = ("ieee754_strict", "ieee754_fma")

@dataclass(frozen=True)
class TargetProfile:
    name: str
    description: str
    required_markers: tuple[str, ...]
    forbidden_hardcoded_tokens: tuple[str, ...]
    forbidden_non_ieee_flags: tuple[str, ...]
    strict_host_fma_off_flags: tuple[str, ...]
    strict_device_fma_off_flags: tuple[str, ...]
    pointwise_max_tolerance: float
    pointwise_max_ulp: int
    max_tolerance: float
    max_rel_tolerance: float
    reduction_max_ulp: int
    max_transfer_overhead_pct: float
    min_cpu_parity_ratio: float
    stage_guidance: dict[str, dict[str, object]]

KOKKOS_PROFILE = TargetProfile(
    name="kokkos",
    description=(
        "Port Fortran computational kernels to IEEE-754 compliant, performance-portable "
        "C++/Kokkos (CPU Host + GPU Device) with Nsight verification."
    ),
    required_markers=("Kokkos::",),
    forbidden_hardcoded_tokens=(
        "Kokkos::CudaSpace",
        "Kokkos::CudaUVMSpace",
        "Kokkos::HIPSpace",
        "Kokkos::SYCLDeviceUSMSpace",
        "Kokkos::Cuda",
        "Kokkos::HIP",
        "Kokkos::SYCL",
        "__global__",
        "cudaMalloc",
        "cudaMemcpy",
    ),
    forbidden_non_ieee_flags=(
        "-ffast-math",
        "-ofast",
        "-funsafe-math-optimizations",
        "-ffinite-math-only",
        "-fno-signed-zeros",
        "-fassociative-math",
        "-freciprocal-math",
        "-fp-model=fast",
        "-fp-model fast",
        "--use_fast_math",
        "-use_fast_math",
        "--ftz=true",
        "-ftz",
        "-ftz=true",
        "--prec-div=false",
        "--prec-sqrt=false",
    ),
    strict_host_fma_off_flags=(
        "-ffp-contract=off",
        "-fp-model=strict",
        "-fp-model strict",
        "/fp:strict",
    ),
    strict_device_fma_off_flags=(
        "--fmad=false",
        "-fmad=false",
        "-ffp-contract=off",
        "-fp-model=strict",
    ),
    pointwise_max_tolerance=1e-12,
    pointwise_max_ulp=16,
    max_tolerance=1e-5,
    max_rel_tolerance=1e-4,
    reduction_max_ulp=4096,
    max_transfer_overhead_pct=25.0,
    min_cpu_parity_ratio=0.80,
    stage_guidance={
        "baseline": {
            "instruction": (
                "Use the nsight skill (`nsys profile --trace=osrt,nvtx` or CPU/OpenMP timer) "
                "to profile the original Fortran build on CPU and record the IEEE 754 floating-point "
                "contract (`fp_mode`: 'ieee754_strict' or 'ieee754_fma'). Export summary stats with "
                "`nsys stats --format jsonl` when possible."
            ),
            "tools_to_use": ["nsight (OMD-skills)"],
            "required_evidence": [
                "report_path (str): path to .nsys-rep or nsys stats .jsonl export",
                "stats_jsonl_path (str, optional): nsys stats JSON/JSONL report for diagnostics",
                "baseline_runtime_ms (float, required): elapsed milliseconds for the named workload",
                "workload_id (str, required): identifier for the timed workload, inputs and timing boundary",
                "fp_mode (str, default 'ieee754_strict'): 'ieee754_strict' (FMA off) or 'ieee754_fma' (IEEE + FMA)",
                "compiler_flags_fortran (str, required): IEEE-compatible Fortran flags; strict mode requires explicit FMA-off control",
                "cpu_threads (int, optional): OpenMP/MPI ranks or threads used in Fortran CPU baseline",
            ],
        },
        "hotspot": {
            "instruction": (
                "Select the target Fortran subroutine/kernel from the baseline profile "
                "and classify its primary bottleneck."
            ),
            "tools_to_use": ["nsight (OMD-skills)"],
            "required_evidence": [
                "kernel_name (str): target subroutine, NVTX range, or kernel name",
                "pct_total_time (float, optional if stats_jsonl_path parsed in baseline): % of total time",
                "bottleneck (str): 'compute', 'memory', or 'latency'",
            ],
        },
        "interop_audit": {
            "instruction": (
                "Run ChiefPort's audit_fortran_subroutine tool on the target Fortran file and subroutine "
                "to detect assumed-size arrays, non-1 halo lower bounds, SAVE/COMMON globals, missing "
                "IMPLICIT NONE, `ieee_arithmetic` intrinsics, real kinds, and reduction intrinsics."
            ),
            "tools_to_use": [
                "chiefport-mcp:audit_fortran_subroutine",
                "chiefport-mcp:search_past_findings",
            ],
            "required_evidence": [
                "fortran_file (str): path to source .f/.f90/.F90 file",
                "subroutine_name (str): Fortran subroutine or function name",
                "hotspot_mapping (str, optional): explain how a differing NVTX/kernel label maps to the audited routine",
                "indexing_strategy (str): how 1-based or halo bounds map to Kokkos (e.g., 'zero_based_shift', 'OffsetView')",
            ],
        },
        "translation": {
            "instruction": (
                "1. Check campaign persistent Views (DualView / MirrorView) and past findings via search_past_findings. "
                "2. Query OMD-mcp ONLY for read-only Kokkos API signatures, headers, and IEEE/portability idioms: "
                "use `Kokkos::DefaultExecutionSpace`, `Kokkos::isnan`/`Kokkos::isfinite` (never `std::isnan` on device), "
                "`create_mirror_view_and_copy`, and `TeamPolicy(N, Kokkos::AUTO)`. "
                "3. Do NOT hardcode `Kokkos::Cuda`, `Kokkos::CudaSpace`, or raw CUDA calls."
            ),
            "tools_to_use": [
                "chiefport-mcp:search_past_findings (IEEE 754, CPU SIMD & interop lessons)",
                "OMD-mcp (read-only Kokkos API & documentation lookup only)",
            ],
            "required_evidence": [
                "modified_files (list[str]): paths to created/edited C++ or Fortran interop files",
                "kokkos_constructs (list[str]): Kokkos APIs used (e.g., parallel_for, View, DefaultExecutionSpace, AUTO)",
                "uses_iso_c_binding (bool): whether a Fortran C-interop boundary is used",
                "layout_strategy (str): how memory layout serves both CPU cache/SIMD and GPU coalescing",
            ],
        },
        "correctness": {
            "instruction": (
                "Verify numerical accuracy under strict IEEE 754 compliance (no `-ffast-math`/`-Ofast`/`--use_fast_math`/`-fp-model=fast`, "
                "no flush-to-zero, explicit FMA contraction control: `-ffp-contract=off` / `-fp-model=strict` on Host and "
                "`--fmad=false --prec-div=true --prec-sqrt=true --ftz=false` on CUDA). "
                "Scan all output Views for NaN/Inf (`nan_inf_checked=True`), test >=1 CPU Host backend AND >=1 GPU Device backend, "
                "and verify tight pointwise bounds (`<= 1e-12` / `<= 16 ULP`) or reduction bounds (`has_parallel_reductions=True`)."
            ),
            "tools_to_use": ["chiefport-mcp:log_finding"],
            "required_evidence": [
                "build_passed (bool): true if compilation succeeded",
                "ieee754_compliance (dict, REQUIRED): {ieee_strict_mode (bool), compiler_flags_host (str), compiler_flags_device (str|None), nan_inf_checked (bool), subnormals_preserved (bool), has_parallel_reductions (bool)}",
                "backends_tested (list[str], REQUIRED): >=1 CPU backend (Serial/OpenMP/Threads) AND >=1 GPU backend (CUDA/HIP/SYCL) unless cpu_only_environment=True",
                "max_abs_error / tolerance (and optional max_ulp_error) OR fields (list[dict]): scalar or per-field IEEE error bounds",
                "test_log_path (str, optional): path to verification output log (checked for mtime freshness)",
            ],
        },
        "perf_validation": {
            "instruction": (
                "Validate performance on BOTH CPU (Kokkos Host vs. Fortran CPU baseline) AND GPU using `nsys` JSONL exports. "
                "Declare `fp_mode` ('ieee754_strict' or 'ieee754_fma') and `compiler_flags_perf` plus `compiler_flags_device_perf` for GPU builds—non-IEEE fast-math "
                "flags (`-ffast-math`, `--use_fast_math`, `-fp-model=fast`) are strictly forbidden so speedups remain IEEE 754 compliant "
                "and apples-to-apples with Stage 1."
            ),
            "tools_to_use": ["nsight (OMD-skills)", "chiefport-mcp:log_finding"],
            "required_evidence": [
                "fp_mode (str, default 'ieee754_strict'): 'ieee754_strict' or 'ieee754_fma' (must match baseline)",
                "compiler_flags_perf (str, required): host optimization flags for the performance build",
                "cpu_report_path (str): path to CPU Nsight report or stats .jsonl for Kokkos Host build",
                "compiler_flags_device_perf (str, required for GPU): device performance build flags",
                "cpu_runtime_ms (float, required): elapsed milliseconds for the same named workload",
                "workload_id (str, required): same workload and timing boundary as baseline",
                "gpu_end_to_end_runtime_ms (float, required for GPU): elapsed milliseconds for that workload",
                "gpu_report_path (str, required unless cpu_only_environment=True): path to GPU Nsight report or .jsonl",
                "gpu_kern_jsonl_path / gpu_mem_jsonl_path (str, optional): GPU kernel & memcpy JSONL summaries",
            ],
        },
    },
)

PROFILES: dict[str, TargetProfile] = {
    "kokkos": KOKKOS_PROFILE,
}

def get_profile(target: str) -> TargetProfile:
    if target not in PROFILES:
        available = ", ".join(sorted(PROFILES))
        raise ValueError(f"Unknown target '{target}'. Available targets: {available}")
    return PROFILES[target]
