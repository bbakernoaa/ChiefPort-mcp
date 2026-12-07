import json

import pytest

from chiefport_mcp.fortran_scanner import audit_fortran_file
from chiefport_mcp.nsight_parser import parse_nsys_memcpy_jsonl
from chiefport_mcp.profiles import KOKKOS_PROFILE
from chiefport_mcp.validators import verify_evidence
from test_gate_regressions import correctness, setup_state


def test_hotspot_rejects_percent_inconsistent_with_report(tmp_path):
    state = {'project_path': str(tmp_path), 'evidence': {'baseline': {'profile_rows': [{'name': 'target', 'pct_time': 1.0, 'total_time_ms': 10.0}]}}}
    ok, _, _ = verify_evidence('hotspot', {'kernel_name': 'target', 'pct_total_time': 99, 'bottleneck': 'memory'}, state, KOKKOS_PROFILE)
    assert not ok


def test_audited_fortran_change_invalidates_correctness(tmp_path):
    state = setup_state(tmp_path)
    source = tmp_path / 'target.f90'
    source.write_text('subroutine target()\nimplicit none\nend subroutine target\n')
    state['evidence']['hotspot'] = {'kernel_name': 'target'}
    ok, _, audit = verify_evidence('interop_audit', {'fortran_file': 'target.f90', 'subroutine_name': 'target', 'indexing_strategy': 'direct'}, state, KOKKOS_PROFILE)
    assert ok
    state['evidence']['interop_audit'] = audit
    source.write_text('subroutine target()\nimplicit none\ninteger, save :: x\nend subroutine target\n')
    ok, _, _ = verify_evidence('correctness', correctness(), state, KOKKOS_PROFILE)
    assert not ok


def test_nested_implicit_none_is_not_inherited_by_parent(tmp_path):
    source = tmp_path / 'f.f90'
    source.write_text('subroutine outer(x)\nreal :: x\ncontains\nsubroutine inner()\nimplicit none\nend subroutine inner\nend subroutine outer\n')
    assert not audit_fortran_file(source, 'outer')['has_implicit_none']


def test_negative_profile_row_rejected(tmp_path):
    report = tmp_path / 'mem.json'
    report.write_text(json.dumps([{'Name': 'Host-to-Device', 'Total Time (ns)': -100}, {'Name': 'Device-to-Device', 'Total Time (ns)': 1}]))
    with pytest.raises(ValueError):
        parse_nsys_memcpy_jsonl(report)


def test_hotspot_accepts_matching_rounded_profile_percent(tmp_path):
    state = {'project_path': str(tmp_path), 'evidence': {'baseline': {'profile_rows': [{'name': 'target', 'pct_time': 12.345, 'total_time_ms': 10.0}]}}}
    ok, _, evidence = verify_evidence('hotspot', {'kernel_name': 'target', 'pct_total_time': 12.35, 'bottleneck': 'memory'}, state, KOKKOS_PROFILE)
    assert ok and evidence['pct_total_time'] == 12.345


def test_audited_fortran_unchanged_allows_correctness(tmp_path):
    state = setup_state(tmp_path)
    source = tmp_path / 'target.f90'
    source.write_text('subroutine target()\nimplicit none\nend subroutine target\n')
    state['evidence']['hotspot'] = {'kernel_name': 'target'}
    ok, _, audit = verify_evidence('interop_audit', {'fortran_file': 'target.f90', 'subroutine_name': 'target', 'indexing_strategy': 'direct'}, state, KOKKOS_PROFILE)
    assert ok
    state['evidence']['interop_audit'] = audit
    assert verify_evidence('correctness', correctness(), state, KOKKOS_PROFILE)[0]


def test_audited_fortran_deletion_rejects_translation(tmp_path):
    state = setup_state(tmp_path)
    source = tmp_path / 'target.f90'
    source.write_text('subroutine target()\nimplicit none\nend subroutine target\n')
    state['evidence']['hotspot'] = {'kernel_name': 'target'}
    ok, _, audit = verify_evidence('interop_audit', {'fortran_file': 'target.f90', 'subroutine_name': 'target', 'indexing_strategy': 'direct'}, state, KOKKOS_PROFILE)
    assert ok
    state['evidence']['interop_audit'] = audit
    source.unlink()
    data = {'modified_files': ['port.cpp'], 'kokkos_constructs': ['Kokkos'], 'uses_iso_c_binding': False, 'layout_strategy': 'contiguous'}
    assert not verify_evidence('translation', data, state, KOKKOS_PROFILE)[0]
