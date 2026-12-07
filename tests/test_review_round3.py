import json

import pytest

from chiefport_mcp import server
from chiefport_mcp.fortran_scanner import audit_fortran_file
from chiefport_mcp.nsight_parser import parse_nsys_memcpy_jsonl
from chiefport_mcp.profiles import KOKKOS_PROFILE
from chiefport_mcp.validators import verify_evidence


def test_exact_hotspot_match_does_not_select_prefix(tmp_path):
    (tmp_path / 'base.json').write_text(json.dumps([{'Name': 'calc_1', 'Total Time (ns)': 9000000}, {'Name': 'calc_10', 'Total Time (ns)': 1000000}]))
    state = {'project_path': str(tmp_path)}
    ok, _, baseline = verify_evidence('baseline', {'report_path': 'base.json', 'workload_id': 'w', 'baseline_runtime_ms': 10, 'compiler_flags_fortran': '-ffp-contract=off'}, state, KOKKOS_PROFILE)
    assert ok
    state['evidence'] = {'baseline': baseline}
    ok, _, result = verify_evidence('hotspot', {'kernel_name': 'calc_10', 'bottleneck': 'memory'}, state, KOKKOS_PROFILE)
    assert ok and result['matched_nsys_kernel_ms'] == 1 and result['pct_total_time'] == 10


def test_multidimensional_lower_bounds_all_detected(tmp_path):
    p = tmp_path / 'f.f90'
    p.write_text('subroutine f(n,q)\nimplicit none\ninteger :: n\nreal :: q(-2:n, -3:n, 1:n)\nend subroutine f\n')
    assert audit_fortran_file(p, 'f')['non_unit_lower_bounds'] == ['-2', '-3']


def test_module_scope_does_not_inherit_previous_module(tmp_path):
    p = tmp_path / 'f.f90'
    p.write_text('module first\nimplicit none\nend module first\nmodule second\ncontains\nsubroutine f(x)\nreal :: x\nend subroutine f\nend module second\n')
    assert not audit_fortran_file(p, 'f')['has_implicit_none']


def test_module_scope_inherits_enclosing_implicit_none(tmp_path):
    p = tmp_path / 'f.f90'
    p.write_text('module second\nimplicit none\ncontains\nsubroutine f(x)\nreal :: x\nend subroutine f\nend module second\n')
    assert audit_fortran_file(p, 'f')['has_implicit_none']


def test_overflowed_memcpy_time_rejected(tmp_path):
    p = tmp_path / 'mem.json'
    p.write_text('[{"Name":"Host-to-Device","Total Time (ns)":"1e999"},{"Name":"Device-to-Device","Total Time (ns)":100}]')
    with pytest.raises(ValueError):
        parse_nsys_memcpy_jsonl(p)


def test_campaign_rejects_other_project_without_mutation(tmp_path, monkeypatch):
    monkeypatch.setenv('CHIEFPORT_HOME', str(tmp_path / 'home'))
    (tmp_path / 'one').mkdir()
    (tmp_path / 'two').mkdir()
    server.init_campaign('campaign', str(tmp_path / 'one'), ['kernel'])
    with pytest.raises(ValueError):
        server.init_session('session', str(tmp_path / 'two'), campaign_id='campaign')
    assert not server.get_campaign_status('campaign')['sessions']


def test_hotspot_lookup_includes_rows_beyond_top_ten(tmp_path):
    rows = [{'Name': f'kernel_{i}', 'Total Time (ns)': (20-i) * 1000000} for i in range(12)]
    (tmp_path / 'base.json').write_text(json.dumps(rows))
    state = {'project_path': str(tmp_path)}
    ok, _, base = verify_evidence('baseline', {'report_path': 'base.json', 'workload_id': 'w', 'baseline_runtime_ms': 100, 'compiler_flags_fortran': '-ffp-contract=off'}, state, KOKKOS_PROFILE)
    assert ok
    state['evidence'] = {'baseline': base}
    ok, _, result = verify_evidence('hotspot', {'kernel_name': 'kernel_11', 'bottleneck': 'memory'}, state, KOKKOS_PROFILE)
    assert ok and result['matched_nsys_kernel_ms'] == 9


def test_ambiguous_profile_names_are_rejected(tmp_path):
    state = {'project_path': str(tmp_path), 'evidence': {'baseline': {'profile_rows': [{'name': 'kernel', 'pct_time': 40}, {'name': 'kernel', 'pct_time': 60}]}}}
    ok, message, _ = verify_evidence('hotspot', {'kernel_name': 'kernel', 'bottleneck': 'memory'}, state, KOKKOS_PROFILE)
    assert not ok and 'ambiguous' in message


def test_dimension_attribute_and_nested_bound_expression(tmp_path):
    p = tmp_path / 'f.f90'
    p.write_text('subroutine f(q)\nimplicit none\nreal, dimension(lbound(q,1):n, -3:n) :: q\nend subroutine f\n')
    assert audit_fortran_file(p, 'f')['non_unit_lower_bounds'] == ['-3', 'lbound(q,1)']


def test_matching_campaign_project_is_accepted(tmp_path, monkeypatch):
    monkeypatch.setenv('CHIEFPORT_HOME', str(tmp_path / 'home'))
    server.init_campaign('campaign', str(tmp_path), ['kernel'])
    server.init_session('session', str(tmp_path), campaign_id='campaign')
    assert 'session' in server.get_campaign_status('campaign')['sessions']
