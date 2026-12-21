import copy

import pytest
import torch


def fixture(tmp_path):
    from tests.test_full_dispatch import case
    from wmsched_llm.multinode.alignment import _plain
    from wmsched_llm.multinode.session import digest
    data, _, _, _, _, binary, *_ = case()
    path = tmp_path / "warmstart.pt"
    saved = dict(config=dict(seed=7), binary_sha256=digest(_plain(binary.state_dict())))
    torch.save(saved, path)
    return data, binary, path, saved


def test_portable_binary_load_ignores_platform_specific_random_reconstruction(tmp_path, monkeypatch):
    from wmsched_llm.multinode import dispatch_binary as portable
    from wmsched_llm.multinode.probe_risk_grpo import actor_for
    data, original, path, saved = fixture(tmp_path)
    # Fixture uses hidden_dim=8; real delivery uses the same stored architecture.
    portable.export_binary(data, path, tmp_path / "binary.pt", hidden_dim=8)
    def different_random_initialization(data, config, device):
        actor = actor_for(data, config, device)
        with torch.no_grad():
            for value in actor.parameters():
                value.add_(.125)
        return actor
    monkeypatch.setattr(portable, "actor_for", different_random_initialization)
    loaded = portable.load_binary(data, path, saved, "cpu")
    assert all(torch.equal(v, loaded.state_dict()[k]) for k, v in original.state_dict().items())
    assert not loaded.training and all(not p.requires_grad for p in loaded.parameters())


def test_portable_binary_rejects_tampering_and_wrong_warmstart_without_changing_expected_hash(tmp_path):
    from wmsched_llm.multinode.dispatch_binary import export_binary, load_binary
    data, original, path, saved = fixture(tmp_path)
    output = tmp_path / "binary.pt"
    export_binary(data, path, output, hidden_dim=8)
    payload = torch.load(output, weights_only=True)
    payload["router"]["policy_net.0.weight"][0, 0] += .1
    torch.save(payload, output)
    with pytest.raises(ValueError, match="binary.*integrity"):
        load_binary(data, path, saved, "cpu")
    assert saved["binary_sha256"] == torch.load(path, weights_only=True)["binary_sha256"]


def test_export_refuses_unmatched_reconstruction_or_overwriting_existing_state(tmp_path):
    from wmsched_llm.multinode.dispatch_binary import export_binary
    data, binary, path, saved = fixture(tmp_path)
    with pytest.raises(ValueError, match="reconstruction"):
        export_binary(data, path, tmp_path / "wrong.pt", hidden_dim=64)
    assert not (tmp_path / "wrong.pt").exists()
    output = tmp_path / "binary.pt"
    export_binary(data, path, output, hidden_dim=8)
    with pytest.raises(FileExistsError):
        export_binary(data, path, output, hidden_dim=8)


def test_portable_binary_rejects_other_initializer_even_with_identical_binary_weights(tmp_path):
    from wmsched_llm.multinode.dispatch_binary import export_binary, load_binary
    data, binary, path, saved = fixture(tmp_path)
    export_binary(data, path, tmp_path / "binary.pt", hidden_dim=8)
    torch.save(dict(saved, extra="different initializer"), path)
    with pytest.raises(ValueError, match="warmstart"):
        load_binary(data, path, saved, "cpu")
