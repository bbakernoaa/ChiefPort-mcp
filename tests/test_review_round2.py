from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from chiefport_mcp import server, store
from chiefport_mcp.fortran_scanner import audit_fortran_file
from chiefport_mcp.profiles import KOKKOS_PROFILE
from chiefport_mcp.validators import verify_evidence
from test_gate_regressions import correctness, perf, setup_state


def test_signed_zero_unsafe_compiler_flag_rejected(tmp_path):
    evidence = correctness()
    evidence['ieee754_compliance']['compiler_flags_host'] += ' -fno-signed-zeros'
    assert not verify_evidence('correctness', evidence, {'project_path': str(tmp_path)}, KOKKOS_PROFILE)[0]


def test_audit_must_match_selected_hotspot(tmp_path):
    (tmp_path / 'other.f90').write_text('subroutine other()\nimplicit none\nend subroutine other\n')
    state = {'project_path': str(tmp_path), 'evidence': {'hotspot': {'kernel_name': 'target_'}}}
    data = {'fortran_file': 'other.f90', 'subroutine_name': 'other', 'indexing_strategy': 'direct'}
    assert not verify_evidence('interop_audit', data, state, KOKKOS_PROFILE)[0]


def test_gfortran_symbol_matches_fortran_routine(tmp_path):
    (tmp_path / 'target.f90').write_text('subroutine target()\nimplicit none\nend subroutine target\n')
    state = {'project_path': str(tmp_path), 'evidence': {'hotspot': {'kernel_name': 'target_'}}}
    data = {'fortran_file': 'target.f90', 'subroutine_name': 'target', 'indexing_strategy': 'direct'}
    assert verify_evidence('interop_audit', data, state, KOKKOS_PROFILE)[0]


def test_initialized_local_has_persistent_save_hazard(tmp_path):
    source = tmp_path / 'f.f90'
    source.write_text('subroutine f()\nimplicit none\ninteger :: calls = 0\ncalls = calls + 1\nend subroutine f\n')
    hazards = audit_fortran_file(source, 'f')['hazards']
    assert any(h['code'] == 'persistent_save_state' and h['severity'] == 'blocker' for h in hazards)


@pytest.mark.parametrize('action', ['change', 'delete'])
def test_correctness_log_must_remain_unchanged(tmp_path, action):
    state = setup_state(tmp_path)
    log = tmp_path / 'test.log'
    log.write_text('passed')
    ok, _, evidence = verify_evidence('correctness', correctness(test_log_path='test.log'), state, KOKKOS_PROFILE)
    assert ok
    state['evidence']['correctness'] = evidence
    if action == 'delete':
        log.unlink()
    else:
        log.write_text('failed')
    assert not verify_evidence('perf_validation', perf(cpu_backend='Serial'), state, KOKKOS_PROFILE)[0]


def test_concurrent_findings_are_all_preserved(tmp_path, monkeypatch):
    monkeypatch.setenv('CHIEFPORT_HOME', str(tmp_path / 'home'))
    server.init_session('concurrent', str(tmp_path))
    with ThreadPoolExecutor(max_workers=12) as pool:
        results = list(pool.map(lambda i: server.log_finding('concurrent', 'bug', str(i), 'details'), range(50)))
    assert len({r['finding_id'] for r in results}) == 50
    assert len(store.load_session('concurrent')['findings']) == 50
    assert len(store.search_findings('', category='bug', limit=100)) == 50


def test_hotspot_alias_requires_explicit_mapping(tmp_path):
    (tmp_path / 'target.f90').write_text('subroutine target()\nimplicit none\nend subroutine target\n')
    state = {'project_path': str(tmp_path), 'evidence': {'hotspot': {'kernel_name': 'NVTX phase'}}}
    data = {'fortran_file': 'target.f90', 'subroutine_name': 'target', 'indexing_strategy': 'direct', 'hotspot_mapping': 'NVTX phase wraps target'}
    assert verify_evidence('interop_audit', data, state, KOKKOS_PROFILE)[0]


def test_fortran_parameter_initialization_is_not_mutable_state(tmp_path):
    source = tmp_path / 'f.f90'
    source.write_text('subroutine f()\nimplicit none\ninteger, parameter :: n = 5\nend subroutine f\n')
    hazards = audit_fortran_file(source, 'f')['hazards']
    assert not any(h['code'] == 'persistent_save_state' for h in hazards)


def test_concurrent_processes_preserve_all_findings(tmp_path, monkeypatch):
    import os
    import subprocess
    import sys

    monkeypatch.setenv('CHIEFPORT_HOME', str(tmp_path / 'home'))
    server.init_session('processes', str(tmp_path))
    script = "from chiefport_mcp.server import log_finding\nfor i in range(15): log_finding('processes', 'bug', str(i), 'details')"
    processes = [subprocess.Popen([sys.executable, '-c', script], env=os.environ.copy()) for _ in range(3)]
    assert [p.wait(timeout=20) for p in processes] == [0, 0, 0]
    assert len(store.load_session('processes')['findings']) == 45
