import json
import os
import shutil
import tempfile
import time
import unittest
from pathlib import Path

from chiefport_mcp import server, store


class TestChiefPortV6IEEE754Workflow(unittest.TestCase):
    def setUp(self) -> None:
        self._orig_cwd = Path.cwd()
        self._orig_home = os.environ.get("CHIEFPORT_HOME")
        self.tmp_dir = Path(tempfile.mkdtemp())
        self.chiefport_home = self.tmp_dir / "chiefport_home"
        self.project_dir = self.tmp_dir / "ufs_physics"
        self.project_dir.mkdir()
        self.unrelated_cwd = self.tmp_dir / "mcp_server_cwd"
        self.unrelated_cwd.mkdir()
        os.environ["CHIEFPORT_HOME"] = str(self.chiefport_home)
        os.chdir(self.unrelated_cwd)

    def tearDown(self) -> None:
        os.chdir(self._orig_cwd)
        if self._orig_home is None:
            os.environ.pop("CHIEFPORT_HOME", None)
        else:
            os.environ["CHIEFPORT_HOME"] = self._orig_home
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def _write_jsonl(self, path: Path, rows: list[dict]) -> None:
        path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    def test_ieee754_dual_target_cpu_and_gpu_kokkos_port(self) -> None:
        proj = self.project_dir
        (proj / "reports").mkdir()
        (proj / "src").mkdir()

        # Fortran source with ieee_arithmetic, real(kind=8), sum() reduction, and halo bounds
        (proj / "src" / "advect.F90").write_text(
            "module advect_mod\n"
            "  use, intrinsic :: ieee_arithmetic\n"
            "  use grid_params_mod\n"
            "  implicit none\n"
            "contains\n"
            "  subroutine advect_3d(nx, ny, q, total_mass)\n"
            "    integer, intent(in) :: nx, ny\n"
            "    real(kind=8), intent(inout) :: q(-2:nx+3, -2:ny+3)\n"
            "    real(kind=8), intent(out) :: total_mass\n"
            "    if (ieee_is_nan(q(1, 1))) q(1, 1) = 0.0d0\n"
            "    q(1, 1) = q(0, 1) + 1.0d0\n"
            "    total_mass = sum(q(1:nx, 1:ny))\n"
            "  end subroutine advect_3d\n"
            "end module advect_mod\n",
            encoding="utf-8",
        )

        base_jsonl = proj / "reports" / "fortran_cpu_osrt.jsonl"
        self._write_jsonl(
            base_jsonl,
            [
                {"Time (%)": 75.0, "Total Time (ns)": 60_000_000, "Instances": 10, "Name": "advect_3d_"},
                {"Time (%)": 25.0, "Total Time (ns)": 20_000_000, "Instances": 10, "Name": "halo_update_"},
            ],
        )

        server.init_campaign("ufs-dyn-01", str(proj), ["advect_3d_", "halo_update_"])
        server.init_session("advect-s1", str(proj), campaign_id="ufs-dyn-01")

        # 1a. Baseline with -ffast-math in Fortran flags MUST be rejected
        bad_base = server.submit_evidence(
            "advect-s1",
            {
                "report_path": "reports/fortran_cpu_osrt.jsonl",
                "workload_id": "advect",
                "baseline_runtime_ms": 80.0,
                "compiler_flags_fortran": "-O3 -ffast-math",
            },
        )
        self.assertFalse(bad_base["advanced"])
        self.assertIn("-ffast-math", bad_base["error"])

        # 1b. Clean IEEE 754 strict Fortran baseline passes
        r1 = server.submit_evidence(
            "advect-s1",
            {
                "report_path": "reports/fortran_cpu_osrt.jsonl",
                "workload_id": "advect",
                "baseline_runtime_ms": 80.0,
                "fp_mode": "ieee754_strict",
                "compiler_flags_fortran": "-O2 -ffp-contract=off -fno-unsafe-math-optimizations",
                "cpu_threads": 16,
            },
        )
        self.assertTrue(r1["advanced"])

        # 2. Hotspot
        r2 = server.submit_evidence(
            "advect-s1", {"kernel_name": "advect_3d_", "bottleneck": "memory"}
        )
        self.assertTrue(r2["advanced"])

        # 3. Interop & IEEE 754 audit detects ieee_arithmetic, real(kind=8), and sum()
        scan = server.audit_fortran_subroutine("advect-s1", "src/advect.F90", "advect_3d")
        self.assertIn("ieee_arithmetic", scan["ieee_features"])
        self.assertIn("ieee_is_nan", scan["ieee_features"])
        self.assertIn("sum", scan["reduction_intrinsics"])

        r3 = server.submit_evidence(
            "advect-s1",
            {
                "fortran_file": "src/advect.F90",
                "subroutine_name": "advect_3d",
                "indexing_strategy": "Kokkos::Experimental::OffsetView with (-2, -2) halo origin",
            },
        )
        self.assertTrue(r3["advanced"])

        # 4. Translation warns if std::isnan is used instead of Kokkos::isnan
        cpp_file = proj / "src" / "advect_kokkos.cpp"
        cpp_file.write_text(
            '#include <Kokkos_Core.hpp>\n'
            '#include <Kokkos_MathematicalFunctions.hpp>\n'
            'using ExecSpace = Kokkos::DefaultExecutionSpace;\n'
            'extern "C" void advect_3d_c(double x) {\n'
            '  bool bad = std::isnan(x);\n'
            '  Kokkos::parallel_for("advect_3d", Kokkos::RangePolicy<ExecSpace>(0, 100), KOKKOS_LAMBDA(int i) {});\n'
            '}\n',
            encoding="utf-8",
        )
        r4 = server.submit_evidence(
            "advect-s1",
            {
                "modified_files": ["src/advect_kokkos.cpp"],
                "kokkos_constructs": ["Kokkos::DefaultExecutionSpace", "Kokkos::RangePolicy"],
                "uses_iso_c_binding": True,
                "layout_strategy": "LayoutLeft matching Fortran column-major on CPU and GPU",
            },
        )
        self.assertTrue(r4["advanced"])
        self.assertTrue(any("std::isnan" in a for a in r4.get("portability_advisories", [])))

        # 5a. Correctness: missing FMA-off flag (-ffp-contract=off) in strict IEEE mode rejected!
        time.sleep(0.01)
        (proj / "reports" / "ctest.log").write_text("100% tests passed", encoding="utf-8")

        missing_fma_off = server.submit_evidence(
            "advect-s1",
            {
                "build_passed": True,
                "ieee754_compliance": {
                    "ieee_strict_mode": True,
                    "compiler_flags_host": "-O2 -fopenmp",
                    "compiler_flags_device": "-O2 --fmad=false --prec-div=true --prec-sqrt=true --ftz=false",
                    "nan_inf_checked": True,
                    "subnormals_preserved": True,
                    "has_parallel_reductions": False,
                },
                "backends_tested": ["OpenMP", "CUDA"],
                "max_abs_error": 0.0,
                "tolerance": 1e-15,
            },
        )
        self.assertFalse(missing_fma_off["advanced"])
        self.assertIn("FMA-contraction/strict-FP control", missing_fma_off["error"])

        # 5b. Correctness: --use_fast_math on CUDA rejected!
        cuda_fast_math = server.submit_evidence(
            "advect-s1",
            {
                "build_passed": True,
                "ieee754_compliance": {
                    "ieee_strict_mode": True,
                    "compiler_flags_host": "-O2 -ffp-contract=off",
                    "compiler_flags_device": "-O3 --use_fast_math --fmad=false",
                    "nan_inf_checked": True,
                    "subnormals_preserved": True,
                    "has_parallel_reductions": False,
                },
                "backends_tested": ["OpenMP", "CUDA"],
                "max_abs_error": 0.0,
                "tolerance": 1e-15,
            },
        )
        self.assertFalse(cuda_fast_math["advanced"])
        self.assertIn("--use_fast_math", cuda_fast_math["error"])

        # 5c. Correctness: loose tolerance (1e-6) on pointwise kernel (has_parallel_reductions=False) rejected!
        loose_pointwise = server.submit_evidence(
            "advect-s1",
            {
                "build_passed": True,
                "ieee754_compliance": {
                    "ieee_strict_mode": True,
                    "compiler_flags_host": "-O2 -ffp-contract=off",
                    "compiler_flags_device": "-O2 --fmad=false --prec-div=true --prec-sqrt=true --ftz=false",
                    "nan_inf_checked": True,
                    "subnormals_preserved": True,
                    "has_parallel_reductions": False,
                },
                "backends_tested": ["OpenMP", "CUDA"],
                "max_abs_error": 1e-14,
                "tolerance": 1e-6,
            },
        )
        self.assertFalse(loose_pointwise["advanced"])
        self.assertIn("pointwise", loose_pointwise["error"])

        # 5d. Correctness: Strict IEEE 754 with per-field ULP + reduction bounds passes!
        r5 = server.submit_evidence(
            "advect-s1",
            {
                "build_passed": True,
                "ieee754_compliance": {
                    "ieee_strict_mode": True,
                    "compiler_flags_host": "-O2 -fno-fast-math -ffp-contract=off",
                    "compiler_flags_device": "-O2 --fmad=false --prec-div=true --prec-sqrt=true --ftz=false",
                    "nan_inf_checked": True,
                    "subnormals_preserved": True,
                    "has_parallel_reductions": True,
                },
                "backends_tested": ["OpenMP", "CUDA"],
                "test_log_path": "reports/ctest.log",
                "fields": [
                    {
                        "name": "q_tracer",
                        "max_abs_error": 0.0,
                        "abs_tolerance": 1.0e-15,
                        "max_ulp_error": 0,
                        "rms_error": 0.0,
                    },
                    {
                        "name": "total_mass",
                        "max_abs_error": 2.0e-12,
                        "abs_tolerance": 1.0e-11,
                        "max_rel_error": 1.0e-14,
                        "rel_tolerance": 1.0e-12,
                        "max_ulp_error": 24,
                        "rms_error": 2.0e-12,
                    },
                ],
            },
        )
        self.assertTrue(r5["advanced"])
        self.assertEqual(r5["next_stage"], "perf_validation")

        # 6a. Perf validation: apples-to-oranges fp_mode mismatch (ieee754_fma vs baseline ieee754_strict) rejected!
        cpu_good_jsonl = proj / "reports" / "kokkos_cpu_good.jsonl"
        gpu_kern_jsonl = proj / "reports" / "kokkos_gpu_kern.jsonl"
        gpu_mem_jsonl = proj / "reports" / "kokkos_gpu_mem.jsonl"
        self._write_jsonl(
            cpu_good_jsonl,
            [{"Time (%)": 100.0, "Total Time (ns)": 75_000_000, "Instances": 10, "Name": "advect_3d_omp"}],
        )
        self._write_jsonl(
            gpu_kern_jsonl,
            [{"Time (%)": 100.0, "Total Time (ns)": 10_000_000, "Instances": 10, "Name": "advect_3d_cuda"}],
        )
        self._write_jsonl(
            gpu_mem_jsonl,
            [{"Time (%)": 100.0, "Total Time (ns)": 500_000, "Count": 1, "Operation": "[CUDA memcpy Host-to-Device]"}],
        )

        mismatch_fp = server.submit_evidence(
            "advect-s1",
            {
                "fp_mode": "ieee754_fma",
                "workload_id": "advect",
                "compiler_flags_perf": "-O2",
                "compiler_flags_device_perf": "-O2",
                "cpu_report_path": "reports/kokkos_cpu_good.jsonl",
                "gpu_report_path": "reports/kokkos_gpu_kern.jsonl",
            },
        )
        self.assertFalse(mismatch_fp["advanced"])
        self.assertIn("Apples-to-apples IEEE 754 mismatch", mismatch_fp["error"])

        # 6b. Perf validation: matching ieee754_strict passes and renders full IEEE 754 report!
        r6 = server.submit_evidence(
            "advect-s1",
            {
                "fp_mode": "ieee754_strict",
                "workload_id": "advect",
                "cpu_runtime_ms": 75.0,
                "compiler_flags_perf": "-O3 -fno-fast-math -ffp-contract=off",
                "compiler_flags_device_perf": "--fmad=false",
                "cpu_report_path": "reports/kokkos_cpu_good.jsonl",
                "cpu_backend": "OpenMP",
                "gpu_report_path": "reports/kokkos_gpu_kern.jsonl",
                "gpu_kern_jsonl_path": "reports/kokkos_gpu_kern.jsonl",
                "gpu_mem_jsonl_path": "reports/kokkos_gpu_mem.jsonl",
                "gpu_end_to_end_runtime_ms": 10.8,
                "gpu_backend": "CUDA",
            },
        )
        self.assertTrue(r6["advanced"])
        self.assertEqual(r6["next_stage"], "complete")

        report = server.export_report("advect-s1")
        self.assertIn("## Fortran Interop & IEEE 754 Audit", report)
        self.assertIn("## IEEE 754 Numerical Correctness (CPU + GPU)", report)
        self.assertIn("Max ULP", report)
        self.assertIn("Floating-Point Contract:", report)
        self.assertIn("10.80 | **7.41x**", report)

    def test_list_discovery_three_strike_loop_breaker_and_security(self) -> None:
        proj = self.project_dir
        (proj / "base.nsys-rep").write_text("fortran-baseline", encoding="utf-8")

        for bad_id in ["../escape", "/tmp/abs", ".hidden", "bad/slash", ""]:
            with self.assertRaisesRegex(ValueError, "Invalid session_id"):
                server.init_session(bad_id, str(proj))

        server.init_campaign("camp-alpha", str(proj), ["k1"])
        server.init_session("sess-alpha", str(proj), campaign_id="camp-alpha")

        for i in range(1, 4):
            f = server.submit_evidence(
                "sess-alpha", {"report_path": f"missing{i}.rep", "baseline_runtime_ms": 10.0}
            )
            self.assertFalse(f["advanced"])
        self.assertTrue(f["loop_breaker_triggered"])

        ok = server.submit_evidence(
            "sess-alpha", {"report_path": "base.nsys-rep", "workload_id": "bench", "baseline_runtime_ms": 25.0, "compiler_flags_fortran": "-ffp-contract=off"}
        )
        self.assertTrue(ok["advanced"])
        self.assertEqual(len(server.list_sessions(campaign_id="camp-alpha")), 1)


    def test_nsys_json_array_format_and_direction_column(self) -> None:
        proj = self.project_dir
        (proj / "reports").mkdir()
        (proj / "src").mkdir()
        (proj / "src" / "tendency.f90").write_text(
            "subroutine calc_tend(n, u)\n"
            "  implicit none\n"
            "  integer, intent(in) :: n\n"
            "  real(8), intent(inout) :: u(n)\n"
            "  u(1) = u(1) * 2.0d0\n"
            "end subroutine calc_tend\n",
            encoding="utf-8",
        )
        (proj / "src" / "tendency_kokkos.cpp").write_text(
            "#include <Kokkos_Core.hpp>\n"
            "using Exec = Kokkos::DefaultExecutionSpace;\n"
            "void calc_tend_k(int n) {\n"
            "  Kokkos::parallel_for(Kokkos::RangePolicy<Exec>(0, n), KOKKOS_LAMBDA(int i) {});\n"
            "}\n",
            encoding="utf-8",
        )

        # Standard `nsys stats --format json` array output
        (proj / "reports" / "base_nvtx.json").write_text(
            json.dumps([
                {"Time (%)": 100.0, "Total Time (ns)": 50_000_000, "Instances": 5, "Range": "calc_tend"}
            ]),
            encoding="utf-8",
        )
        (proj / "reports" / "cpu_nvtx.json").write_text(
            json.dumps([
                {"Time (%)": 100.0, "Total Time (ns)": 45_000_000, "Instances": 5, "Range": "calc_tend_omp"}
            ]),
            encoding="utf-8",
        )
        (proj / "reports" / "gpu_kern.json").write_text(
            json.dumps([
                {"Time%": 100.0, "Total Time": 5_000_000, "Instances": 5, "Kernel Name": "calc_tend_k"}
            ]),
            encoding="utf-8",
        )
        (proj / "reports" / "gpu_mem.json").write_text(
            json.dumps([
                {"Time%": 100.0, "Total Time": 250_000, "Operations": 1, "Direction": "[CUDA memcpy Host-to-Device]"}
            ]),
            encoding="utf-8",
        )

        server.init_session("json-arr-01", str(proj))
        self.assertTrue(server.submit_evidence("json-arr-01", {"report_path": "reports/base_nvtx.json", "workload_id": "tendency", "baseline_runtime_ms": 50.0, "compiler_flags_fortran": "-ffp-contract=off"})["advanced"])
        self.assertTrue(server.submit_evidence("json-arr-01", {"kernel_name": "calc_tend", "bottleneck": "memory"})["advanced"])
        self.assertTrue(server.submit_evidence(
            "json-arr-01",
            {"fortran_file": "src/tendency.f90", "subroutine_name": "calc_tend", "indexing_strategy": "zero_based_shift"},
        )["advanced"])
        self.assertTrue(server.submit_evidence(
            "json-arr-01",
            {
                "modified_files": ["src/tendency_kokkos.cpp"],
                "kokkos_constructs": ["Kokkos::RangePolicy"],
                "uses_iso_c_binding": False,
                "layout_strategy": "1D contiguous View",
            },
        )["advanced"])
        self.assertTrue(server.submit_evidence(
            "json-arr-01",
            {
                "build_passed": True,
                "ieee754_compliance": {
                    "ieee_strict_mode": True,
                    "compiler_flags_host": "-O2 -ffp-contract=off",
                    "compiler_flags_device": "-O2 --fmad=false --prec-div=true --prec-sqrt=true --ftz=false",
                    "nan_inf_checked": True,
                    "subnormals_preserved": True,
                    "has_parallel_reductions": False,
                },
                "backends_tested": ["Serial", "CUDA"],
                "max_abs_error": 0.0,
                "tolerance": 1e-15,
                "max_ulp_error": 0,
            },
        )["advanced"])

        r6 = server.submit_evidence(
            "json-arr-01",
            {
                "fp_mode": "ieee754_strict",
                "workload_id": "tendency",
                "cpu_runtime_ms": 45.0,
                "gpu_end_to_end_runtime_ms": 5.0,
                "compiler_flags_perf": "-ffp-contract=off",
                "compiler_flags_device_perf": "--fmad=false",
                "cpu_report_path": "reports/cpu_nvtx.json",
                "cpu_backend": "Serial",
                "gpu_report_path": "reports/gpu_kern.json",
                "gpu_mem_jsonl_path": "reports/gpu_mem.json",
                "gpu_backend": "CUDA",
            },
        )
        self.assertTrue(r6["advanced"])
        self.assertEqual(r6["next_stage"], "complete")
        rep = server.export_report("json-arr-01")
        self.assertIn("10.00x", rep)


if __name__ == "__main__":
    unittest.main()
