import json
import os

import pytest

from chiefport_mcp.nsight_parser import parse_nsys_stats_jsonl
from chiefport_mcp.profiles import KOKKOS_PROFILE
from chiefport_mcp.validators import verify_evidence


def correctness(**changes):
    data = {'build_passed': True, 'ieee754_compliance': {'ieee_strict_mode': True, 'compiler_flags_host': '-ffp-contract=off', 'compiler_flags_device': '--fmad=false', 'nan_inf_checked': True, 'subnormals_preserved': True}, 'backends_tested': ['Serial', 'CUDA'], 'max_abs_error': 0, 'tolerance': 1e-15}
    data.update(changes)
    return data


def report(path, ms):
    path.write_text(json.dumps([{'Name': path.stem, 'Total Time (ns)': ms * 1e6}]))


def setup_state(tmp_path):
    source = tmp_path / 'port.cpp'
    source.write_text('Kokkos::parallel_for();')
    ok, _, translation = verify_evidence('translation', {'modified_files': ['port.cpp'], 'kokkos_constructs': ['Kokkos'], 'uses_iso_c_binding': False, 'layout_strategy': 'contiguous'}, {'project_path': str(tmp_path)}, KOKKOS_PROFILE)
    assert ok
    report(tmp_path / 'base.json', 100)
    report(tmp_path / 'cpu.json', 90)
    report(tmp_path / 'gpu.json', 10)
    ok, _, base = verify_evidence('baseline', {'report_path': 'base.json', 'compiler_flags_fortran': '-ffp-contract=off', 'baseline_runtime_ms': 100, 'workload_id': 'benchmark'}, {'project_path': str(tmp_path)}, KOKKOS_PROFILE)
    assert ok
    return {'project_path': str(tmp_path), 'evidence': {'translation': translation, 'baseline': base, 'correctness': {'host_backends_tested': ['OpenMP'], 'device_backends_tested': ['CUDA']}}}


def perf(**changes):
    data = {'cpu_report_path': 'cpu.json', 'gpu_report_path': 'gpu.json', 'workload_id': 'benchmark', 'cpu_runtime_ms': 90, 'gpu_end_to_end_runtime_ms': 10, 'compiler_flags_perf': '-ffp-contract=off', 'compiler_flags_device_perf': '--fmad=false'}
    data.update(changes)
    return data


def test_large_absolute_error_cannot_bypass_cap_with_unmeasured_relative_error(tmp_path):
    data = correctness(fields=[{'name': 'q', 'max_abs_error': 100, 'abs_tolerance': 101, 'rel_tolerance': 1}])
    assert not verify_evidence('correctness', data, {'project_path': str(tmp_path)}, KOKKOS_PROFILE)[0]


@pytest.mark.parametrize('value', ['NaN', 'Infinity', '-Infinity'])
def test_nonfinite_report_timing_rejected(tmp_path, value):
    p = tmp_path / 'bad.json'
    p.write_text(json.dumps([{'Name': 'kernel', 'Total Time (ns)': value}]))
    with pytest.raises(ValueError):
        parse_nsys_stats_jsonl(p)


def test_slow_gpu_is_rejected(tmp_path):
    state = setup_state(tmp_path)
    report(tmp_path / 'gpu.json', 200)
    assert not verify_evidence('perf_validation', perf(gpu_end_to_end_runtime_ms=200), state, KOKKOS_PROFILE)[0]


@pytest.mark.parametrize('stage', ['correctness', 'perf_validation'])
def test_modified_source_after_translation_rejects_old_evidence(tmp_path, stage):
    state = setup_state(tmp_path)
    source = tmp_path / 'port.cpp'
    source.write_text('Kokkos::parallel_for(); // changed')
    data = correctness() if stage == 'correctness' else perf()
    assert not verify_evidence(stage, data, state, KOKKOS_PROFILE)[0]


def test_kernel_runtime_cannot_override_parsed_profile(tmp_path):
    state = setup_state(tmp_path)
    assert not verify_evidence('perf_validation', perf(gpu_runtime_ms=1), state, KOKKOS_PROFILE)[0]


def test_strict_baseline_cannot_be_tested_in_relaxed_mode(tmp_path):
    state = setup_state(tmp_path)
    data = correctness()
    data['ieee754_compliance'].update(ieee_strict_mode=False, relaxed_ieee_reason='FMA enabled', compiler_flags_host='-O2', compiler_flags_device='-O2')
    assert not verify_evidence('correctness', data, state, KOKKOS_PROFILE)[0]


def test_conflicting_fma_flags_are_rejected(tmp_path):
    data = correctness()
    data['ieee754_compliance'].update(compiler_flags_host='-ffp-contract=off -ffp-contract=fast', compiler_flags_device='--fmad=false --fmad=true')
    assert not verify_evidence('correctness', data, {'project_path': str(tmp_path)}, KOKKOS_PROFILE)[0]


def test_baseline_requires_compiler_flag_evidence(tmp_path):
    report(tmp_path / 'base.json', 100)
    assert not verify_evidence('baseline', {'report_path': 'base.json', 'baseline_runtime_ms': 100, 'workload_id': 'benchmark'}, {'project_path': str(tmp_path)}, KOKKOS_PROFILE)[0]


def test_strict_baseline_requires_explicit_fma_control(tmp_path):
    report(tmp_path / 'base.json', 100)
    assert not verify_evidence('baseline', {'report_path': 'base.json', 'compiler_flags_fortran': '-O2', 'baseline_runtime_ms': 100, 'workload_id': 'benchmark'}, {'project_path': str(tmp_path)}, KOKKOS_PROFILE)[0]


def test_performance_requires_ieee_compiler_flag_evidence(tmp_path):
    state = setup_state(tmp_path)
    data = perf()
    del data['compiler_flags_perf']
    assert not verify_evidence('perf_validation', data, state, KOKKOS_PROFILE)[0]


def test_subnormal_preservation_must_be_explicit(tmp_path):
    data = correctness()
    del data['ieee754_compliance']['subnormals_preserved']
    assert not verify_evidence('correctness', data, {'project_path': str(tmp_path)}, KOKKOS_PROFILE)[0]


def test_changed_baseline_report_cannot_be_used(tmp_path):
    state = setup_state(tmp_path)
    report(tmp_path / 'base.json', 200)
    assert not verify_evidence('perf_validation', perf(), state, KOKKOS_PROFILE)[0]


def test_stale_memcpy_profile_cannot_be_used(tmp_path):
    state = setup_state(tmp_path)
    report(tmp_path / 'mem.json', 1)
    source_time = (tmp_path / 'port.cpp').stat().st_mtime_ns
    os.utime(tmp_path / 'mem.json', ns=(source_time - 1000000000, source_time - 1000000000))
    assert not verify_evidence('perf_validation', perf(gpu_mem_jsonl_path='mem.json'), state, KOKKOS_PROFILE)[0]


def test_fma_mode_requires_device_flags_when_gpu_tested(tmp_path):
    data = correctness()
    data['ieee754_compliance'].update(ieee_strict_mode=False, relaxed_ieee_reason='IEEE FMA', compiler_flags_device=None)
    state = {'project_path': str(tmp_path), 'evidence': {'baseline': {'fp_mode': 'ieee754_fma'}}}
    assert not verify_evidence('correctness', data, state, KOKKOS_PROFILE)[0]


def test_fma_performance_requires_device_flags(tmp_path):
    state = setup_state(tmp_path)
    state['evidence']['baseline']['fp_mode'] = 'ieee754_fma'
    data = perf(fp_mode='ieee754_fma', compiler_flags_device_perf=None)
    assert not verify_evidence('perf_validation', data, state, KOKKOS_PROFILE)[0]
