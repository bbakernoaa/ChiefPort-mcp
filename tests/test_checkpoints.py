import pytest

from chiefport_mcp import server
from chiefport_mcp.store import load_campaign, load_session, save_campaign, save_session


def test_campaign_checkpoint_configuration(tmp_path, monkeypatch):
    monkeypatch.setenv("CHIEFPORT_HOME", str(tmp_path / "state"))
    server.init_campaign("c", str(tmp_path), ["a", "b"], checkpoint="batch", batch_size=2)
    status = server.get_campaign_status("c")
    assert status["checkpoint"] == "batch"
    assert status["batch_size"] == 2
    server.init_session("s", str(tmp_path), campaign_id="c")
    assert server.get_status("s")["campaign_context"]["checkpoint"] == "batch"


@pytest.mark.parametrize("checkpoint,batch_size", [("batch", None), ("batch", 0), ("unknown", None), ("round", 2)])
def test_invalid_checkpoint_configuration(tmp_path, monkeypatch, checkpoint, batch_size):
    monkeypatch.setenv("CHIEFPORT_HOME", str(tmp_path / "state"))
    with pytest.raises(ValueError):
        server.init_campaign("c", str(tmp_path), ["a"], checkpoint=checkpoint, batch_size=batch_size)


def test_batch_checkpoint_survives_resume_and_requires_acknowledgement(tmp_path, monkeypatch):
    monkeypatch.setenv("CHIEFPORT_HOME", str(tmp_path / "state"))
    server.init_campaign("c", str(tmp_path), ["a", "b", "c"], checkpoint="batch", batch_size=2)
    for name in ("a", "b"):
        result = server.init_session(name, str(tmp_path), campaign_id="c", kernel_name=name)
        assert result["kernel_name"] == name
        state = load_session(name)
        state["stage"] = "complete"
        save_session(name, state)
    status = server.get_campaign_status("c")
    assert status["checkpoint_pending"] is True
    with pytest.raises(ValueError, match="checkpoint"):
        server.init_session("c-session", str(tmp_path), campaign_id="c", kernel_name="c")
    server.acknowledge_checkpoint("c")
    assert not server.get_campaign_status("c")["checkpoint_pending"]
    assert server.init_session("c-session", str(tmp_path), campaign_id="c", kernel_name="c")["kernel_name"] == "c"


def test_kernel_assignment_prevents_duplicate_or_unknown_work(tmp_path, monkeypatch):
    monkeypatch.setenv("CHIEFPORT_HOME", str(tmp_path / "state"))
    server.init_campaign("c", str(tmp_path), ["a", "b"])
    server.init_session("s", str(tmp_path), campaign_id="c", kernel_name="a")
    assert server.get_campaign_status("c")["session_summaries"]["s"]["kernel_name"] == "a"
    with pytest.raises(ValueError, match="assigned"):
        server.init_session("s2", str(tmp_path), campaign_id="c", kernel_name="a")
    with pytest.raises(ValueError, match="queue"):
        server.init_session("s3", str(tmp_path), campaign_id="c", kernel_name="unknown")


@pytest.mark.parametrize("policy", ["kernel", "batch", "campaign"])
def test_last_kernel_triggers_review_even_for_partial_batch(tmp_path, monkeypatch, policy):
    monkeypatch.setenv("CHIEFPORT_HOME", str(tmp_path / "state"))
    kwargs = {"batch_size": 3} if policy == "batch" else {}
    server.init_campaign("c", str(tmp_path), ["a"], checkpoint=policy, **kwargs)
    server.init_session("s", str(tmp_path), campaign_id="c")
    state = load_session("s")
    state["stage"] = "complete"
    save_session("s", state)
    assert server.get_status("s")["campaign_context"]["checkpoint_pending"]
    server.acknowledge_checkpoint("c")
    assert not server.get_campaign_status("c")["checkpoint_pending"]


def test_round_checkpoint_blocks_work_until_acknowledged(tmp_path, monkeypatch):
    monkeypatch.setenv("CHIEFPORT_HOME", str(tmp_path / "state"))
    server.init_campaign("c", str(tmp_path), ["a"])
    server.init_session("s", str(tmp_path), campaign_id="c")
    server.request_round_checkpoint("c")
    result = server.submit_evidence("s", {})
    assert not result["advanced"] and "checkpoint" in result["error"]
    server.acknowledge_checkpoint("c")
    assert "checkpoint" not in server.submit_evidence("s", {})["error"]


def test_resume_reserved_session_and_reset_requires_new_review(tmp_path, monkeypatch):
    monkeypatch.setenv("CHIEFPORT_HOME", str(tmp_path / "state"))
    server.init_campaign("c", str(tmp_path), ["a"], checkpoint="kernel")
    campaign = load_campaign("c")
    campaign["sessions"]["s"] = {"kernel_name": "a", "registered_at": "before crash"}
    save_campaign("c", campaign)
    assert server.get_campaign_status("c")["session_summaries"]["s"]["stage"] == "reserved"
    server.init_session("s", str(tmp_path), campaign_id="c")
    state = load_session("s")
    state["stage"] = "complete"
    save_session("s", state)
    with pytest.raises(ValueError, match="pending"):
        server.configure_checkpoint("c", "campaign")
    server.acknowledge_checkpoint("c")
    server.reset_stage("s", "baseline")
    state = load_session("s")
    state["stage"] = "complete"
    save_session("s", state)
    assert server.get_campaign_status("c")["checkpoint_pending"]


def test_legacy_session_can_be_assigned_without_losing_work(tmp_path, monkeypatch):
    monkeypatch.setenv("CHIEFPORT_HOME", str(tmp_path / "state"))
    server.init_campaign("c", str(tmp_path), ["a", "b"])
    server.init_session("s", str(tmp_path), campaign_id="c", kernel_name="a")
    campaign = load_campaign("c")
    del campaign["sessions"]["s"]["kernel_name"]
    save_campaign("c", campaign)
    with pytest.raises(ValueError, match="legacy"):
        server.init_session("s2", str(tmp_path), campaign_id="c")
    server.assign_legacy_session("c", "s", "a")
    assert server.init_session("s2", str(tmp_path), campaign_id="c")["kernel_name"] == "b"
    assert server.configure_checkpoint("c", "batch", 2)["batch_size"] == 2


def test_campaign_session_cannot_be_overwritten_as_standalone(tmp_path, monkeypatch):
    monkeypatch.setenv('CHIEFPORT_HOME', str(tmp_path / 'state'))
    server.init_campaign('c', str(tmp_path), ['a'], checkpoint='kernel')
    server.init_session('s', str(tmp_path), campaign_id='c')
    state = load_session('s')
    state['stage'] = 'complete'
    save_session('s', state)
    assert server.get_campaign_status('c')['checkpoint_pending']
    with pytest.raises(ValueError, match='campaign'):
        server.init_session('s', str(tmp_path), overwrite=True)
    assert server.get_campaign_status('c')['checkpoint_pending']


def test_campaign_rejects_session_with_wrong_owner(tmp_path, monkeypatch):
    monkeypatch.setenv('CHIEFPORT_HOME', str(tmp_path / 'state'))
    server.init_campaign('c', str(tmp_path), ['a'], checkpoint='kernel')
    server.init_session('s', str(tmp_path), campaign_id='c')
    state = load_session('s')
    state['campaign_id'] = None
    state['stage'] = 'complete'
    save_session('s', state)
    with pytest.raises(ValueError, match='campaign'):
        server.get_campaign_status('c')
