import json
import pytest
from chiefport_mcp import server
from chiefport_mcp.store import load_session


def test_cross_session_search_and_legacy_dedup(tmp_path, monkeypatch):
    monkeypatch.setenv('CHIEFPORT_HOME', str(tmp_path / 'state'))
    server.init_session('a', str(tmp_path))
    server.init_session('b', str(tmp_path))
    server.log_finding('a', 'perf_tip', 'layout tip', 'reuse layout')
    server.log_finding('b', 'perf_tip', 'layout trick', 'reuse layout')
    first = load_session('a')['findings'][0]
    (tmp_path / 'state/findings_log.jsonl').write_text(json.dumps(first) + '\n')
    results = server.search_past_findings('layout', limit=10)
    assert {x['session_id'] for x in results} == {'a', 'b'}
    assert len(results) == 2
    assert all('project_path' in x and 'kernel_name' in x for x in results)
    assert len(server.search_past_findings('layout', limit=1)) == 1


def test_conflicting_or_malformed_legacy_findings_are_reported(tmp_path, monkeypatch):
    monkeypatch.setenv('CHIEFPORT_HOME', str(tmp_path / 'state'))
    server.init_session('a', str(tmp_path))
    server.log_finding('a', 'bug', 'conflict', 'one')
    item = load_session('a')['findings'][0].copy()
    item['details'] = 'different'
    log = tmp_path / 'state/findings_log.jsonl'
    log.write_text(json.dumps(item) + '\n')
    results = server.search_past_findings('conflict')
    assert len(results) == 2 and all(x['identity_conflict'] for x in results)
    log.write_text('{broken\n')
    with pytest.raises(ValueError, match='[Mm]alformed'):
        server.search_past_findings('conflict')


def test_standalone_session_overwrite_preserves_findings(tmp_path, monkeypatch):
    monkeypatch.setenv('CHIEFPORT_HOME', str(tmp_path / 'state'))
    server.init_session('s', str(tmp_path))
    server.log_finding('s', 'bug', 'first generation', 'shared')
    server.init_session('s', str(tmp_path), overwrite=True)
    server.log_finding('s', 'bug', 'second generation', 'shared')
    assert {x['summary'] for x in server.search_past_findings('shared')} == {'first generation', 'second generation'}


def test_legacy_id_reuse_does_not_break_unrelated_searches(tmp_path, monkeypatch):
    monkeypatch.setenv('CHIEFPORT_HOME', str(tmp_path / 'state'))
    server.init_session('s', str(tmp_path))
    server.log_finding('s', 'bug', 'old legacy', 'shared')
    old = load_session('s')['findings'][0]
    (tmp_path / 'state/findings_log.jsonl').write_text(json.dumps(old) + '\n')
    server.init_session('s', str(tmp_path), overwrite=True)
    server.log_finding('s', 'bug', 'new record', 'shared')
    assert {x['summary'] for x in server.search_past_findings('shared')} == {'old legacy', 'new record'}
    assert server.search_past_findings('new')[0]['summary'] == 'new record'
