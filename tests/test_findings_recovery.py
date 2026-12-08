import json
from concurrent.futures import ThreadPoolExecutor
from chiefport_mcp import server
from chiefport_mcp.store import load_session


def test_projection_recovery_is_idempotent(tmp_path, monkeypatch):
    monkeypatch.setenv('CHIEFPORT_HOME', str(tmp_path / 'state'))
    server.init_session('s', str(tmp_path))
    server.log_finding('s', 'bug', 'found', 'details')
    projection = tmp_path / 'state/findings/s/findings.json'
    projection.write_text('{broken')
    server.rebuild_findings_projection('s')
    server.rebuild_findings_projection('s')
    assert json.loads(projection.read_text())['findings'] == load_session('s')['findings']


def test_concurrent_findings_are_not_lost(tmp_path, monkeypatch):
    monkeypatch.setenv('CHIEFPORT_HOME', str(tmp_path / 'state'))
    server.init_session('s', str(tmp_path))
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda n: server.log_finding('s', 'bug', f'item {n}', 'details'), range(12)))
    assert len(server.search_past_findings('item', limit=20)) == 12
    assert len(json.loads((tmp_path / 'state/findings/s/findings.json').read_text())['findings']) == 12


def test_interrupted_projection_keeps_authoritative_finding(tmp_path, monkeypatch):
    monkeypatch.setenv('CHIEFPORT_HOME', str(tmp_path / 'state'))
    server.init_session('s', str(tmp_path))
    original = server.write_findings_projection
    def fail(_session_id):
        raise OSError('simulated projection write failure')
    monkeypatch.setattr(server, 'write_findings_projection', fail)
    import pytest
    with pytest.raises(OSError, match='simulated'):
        server.log_finding('s', 'bug', 'recoverable', 'details')
    assert len(server.search_past_findings('recoverable')) == 1
    monkeypatch.setattr(server, 'write_findings_projection', original)
    server.rebuild_findings_projection('s')
    assert len(json.loads((tmp_path / 'state/findings/s/findings.json').read_text())['findings']) == 1


def test_projection_rejects_symlink_outside_storage(tmp_path, monkeypatch):
    import pytest
    home = tmp_path / 'state'
    monkeypatch.setenv('CHIEFPORT_HOME', str(home))
    server.init_session('s', str(tmp_path))
    outside = tmp_path / 'outside'
    outside.mkdir()
    (home / 'findings').symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match='escapes'):
        server.log_finding('s', 'bug', 'x', 'details')
    assert list(outside.iterdir()) == []


def test_overwrite_refreshes_session_projection(tmp_path, monkeypatch):
    monkeypatch.setenv('CHIEFPORT_HOME', str(tmp_path / 'state'))
    server.init_session('s', str(tmp_path))
    server.log_finding('s', 'bug', 'previous', 'details')
    server.init_session('s', str(tmp_path), overwrite=True)
    projection = tmp_path / 'state/findings/s/findings.json'
    assert json.loads(projection.read_text())['findings'] == []
    assert len(server.search_past_findings('previous')) == 1
