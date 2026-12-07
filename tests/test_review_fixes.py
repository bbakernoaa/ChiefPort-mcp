import asyncio
import json
import os
import sys

import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from chiefport_mcp.fortran_scanner import extract_subroutine_block
from chiefport_mcp.profiles import KOKKOS_PROFILE
from chiefport_mcp.validators import verify_evidence


def test_real_mcp_server_initializes_and_exposes_tools(tmp_path):
    async def run():
        params = StdioServerParameters(command=sys.executable, args=['-m', 'chiefport_mcp.server'], env={**os.environ, 'CHIEFPORT_HOME': str(tmp_path)})
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await asyncio.wait_for(session.initialize(), 5)
                names = {tool.name for tool in (await session.list_tools()).tools}
                assert {'init_session', 'submit_evidence', 'get_status'} <= names
                result = await session.call_tool('init_session', {'session_id': 'demo', 'project_path': str(tmp_path)})
                assert not result.isError
                result = await session.call_tool('get_status', {'session_id': 'demo'})
                assert not result.isError and 'baseline' in str(result.content)
                result = await session.call_tool('submit_evidence', {'session_id': 'demo', 'evidence': {'report_path': 'base.json', 'workload_id': 'demo-work', 'baseline_runtime_ms': 100, 'compiler_flags_fortran': '-ffp-contract=off'}})
                assert not result.isError and 'hotspot' in str(result.content)
                result = await session.call_tool('get_status', {'session_id': 'demo'})
                assert not result.isError and 'hotspot' in str(result.content)
    (tmp_path / "base.json").write_text(json.dumps([{"Name": "demo", "Total Time (ns)": 1000000}]))
    asyncio.run(run())


def test_typed_function_is_auditable():
    text = 'real(kind=8) function calc(x)\nreal(kind=8) :: x\ncalc = x\nend function calc\n'
    assert 'calc = x' in extract_subroutine_block(text, 'calc')


def test_ftz_flag_rejected():
    data = {'build_passed': True, 'ieee754_compliance': {'ieee_strict_mode': True, 'compiler_flags_host': '-fp-model=strict -ftz', 'compiler_flags_device': '--fmad=false', 'nan_inf_checked': True, 'subnormals_preserved': True}, 'backends_tested': ['Serial', 'CUDA'], 'max_abs_error': 0, 'tolerance': 1e-15}
    assert not verify_evidence('correctness', data, {'project_path':'/tmp'}, KOKKOS_PROFILE)[0]


def test_profile_sums_are_not_accepted_as_elapsed_runtime(tmp_path):
    p = tmp_path / 'base.json'
    p.write_text(json.dumps([{'Name': 'pthread_mutex_lock', 'Total Time (ns)': 1_000_000}]))
    ok, _, _ = verify_evidence('baseline', {'report_path': str(p), 'compiler_flags_fortran': '-ffp-contract=off', 'workload_id': 'work'}, {'project_path': str(tmp_path)}, KOKKOS_PROFILE)
    assert not ok


def test_performance_backend_must_have_passed_correctness(tmp_path):
    from test_gate_regressions import setup_state, perf
    state = setup_state(tmp_path)
    state['evidence']['correctness'] = {'host_backends_tested': ['Serial'], 'device_backends_tested': ['CUDA']}
    assert not verify_evidence('perf_validation', perf(cpu_backend='OpenMP', gpu_backend='HIP'), state, KOKKOS_PROFILE)[0]


def test_performance_workload_must_match_baseline(tmp_path):
    from test_gate_regressions import setup_state, perf
    state = setup_state(tmp_path)
    assert not verify_evidence('perf_validation', perf(workload_id='different'), state, KOKKOS_PROFILE)[0]


def test_speedup_uses_elapsed_time_not_kernel_sum(tmp_path):
    from test_gate_regressions import setup_state, perf
    state = setup_state(tmp_path)
    ok, _, result = verify_evidence('perf_validation', perf(gpu_end_to_end_runtime_ms=50), state, KOKKOS_PROFILE)
    assert ok and result['gpu_speedup'] == 2.0


def test_binary_gpu_report_with_elapsed_measurement_needs_no_kernel_sum(tmp_path):
    from test_gate_regressions import setup_state, perf
    state = setup_state(tmp_path)
    (tmp_path / 'gpu.nsys-rep').write_bytes(b'gpu profile')
    ok, _, result = verify_evidence('perf_validation', perf(gpu_report_path='gpu.nsys-rep'), state, KOKKOS_PROFILE)
    assert ok and result['gpu_speedup'] == 10.0
