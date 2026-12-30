import pytest

from digits import artifacts


def test_fresh_output_only(tmp_path):
    out = tmp_path / "run"
    plan = artifacts.plan_for()
    first = artifacts.begin(out, plan, "cpu", False)
    other = artifacts.plan_for(smoke=True)
    assert other["primary"] is None and other["smoke_scope"]["endpoint"] == 30
    with pytest.raises(FileExistsError):
        artifacts.begin(out, other, "cpu", True)
    second = artifacts.begin(tmp_path / "new", other, "cpu", True)
    assert first["config_sha256"] != second["config_sha256"]
    assert first["config_sha256"] == artifacts.sha256(out / "config.json")
    assert not (out / "manifest.json").exists()


def test_changed_plan_requires_deliberate_review(tmp_path, monkeypatch):
    text = (artifacts.ROOT / "protocol.json").read_text()
    (tmp_path / "protocol.json").write_text(text.replace("0.0015", "0.0016"))
    monkeypatch.setattr(artifacts, "ROOT", tmp_path)
    with pytest.raises(ValueError, match="Protocol changed"):
        artifacts.plan_for()
