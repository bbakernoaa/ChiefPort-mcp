from pathlib import Path
import hashlib
import pytest
from chiefport_mcp.validators import resolve_project_path
from chiefport_mcp.store import search_findings


def test_legacy_evidence_path_and_hash_remain_unchanged(tmp_path):
    p = tmp_path / 'old results' / 'log.txt'
    p.parent.mkdir()
    p.write_text('legacy evidence')
    state = {'project_path': str(tmp_path)}
    resolved = resolve_project_path(state, 'old results/log.txt')
    assert resolved == p
    assert hashlib.sha256(resolved.read_bytes()).hexdigest() == hashlib.sha256(b'legacy evidence').hexdigest()
    with pytest.raises(ValueError):
        resolve_project_path(state, '../outside')


def test_legacy_findings_are_searchable(tmp_path, monkeypatch):
    monkeypatch.setenv('CHIEFPORT_HOME', str(tmp_path))
    fixture = Path(__file__).parent / 'fixtures/porting-artifacts/findings_log.jsonl'
    (tmp_path / 'findings_log.jsonl').write_text(fixture.read_text())
    assert search_findings('legacy')[0]['session_id'] == 'legacy'
