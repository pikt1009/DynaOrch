from pathlib import PurePosixPath

import pytest
import torch

from tests.test_routing_replay import routing_case
from wmsched_llm.routing import train


def posix_view(monkeypatch, existing):
    class PosixView(PurePosixPath):
        def exists(self):
            return str(self) in existing

    monkeypatch.setattr(train, 'Path', PosixView)


def test_windows_relative_artifact_resolves_on_posix(monkeypatch):
    posix_view(monkeypatch, {'run/world_model/best.pt'})
    assert str(train._artifact_path(r'run\world_model\best.pt')) == 'run/world_model/best.pt'


def test_native_existing_path_is_preferred(monkeypatch):
    original = r'run\world_model\best.pt'
    posix_view(monkeypatch, {original, 'run/world_model/best.pt'})
    assert str(train._artifact_path(original)) == original


@pytest.mark.parametrize('value', [r'C:\old\best.pt', r'C:old\best.pt', r'run\missing.pt'])
def test_missing_or_foreign_absolute_artifact_is_not_relocated(monkeypatch, value):
    posix_view(monkeypatch, {'old/best.pt', 'run/best.pt'})
    with pytest.raises(FileNotFoundError):
        train._artifact_path(value)


def test_frozen_loader_checks_hashes_after_posix_resolution(routing_case, tmp_path, monkeypatch):
    import shutil
    from pathlib import Path
    from wmsched_llm.routing import prepare

    directory = tmp_path / 'prepared'
    prepare.run(prepare.build_parser().parse_args([
        '--config', str(routing_case), '--out-dir', str(directory)]))
    data = torch.load(directory / 'routing.pt', weights_only=True)
    artifact_root = tmp_path / 'transferred'
    artifact_root.mkdir()
    for key in ('world_model_checkpoint', 'linear_baseline_anchor'):
        shutil.copyfile(data[key], artifact_root / (key + '.pt'))
        data[key] = 'transferred\\' + key + '.pt'

    class TransferredPosixPath(PurePosixPath):
        def __fspath__(self):
            return str(tmp_path.joinpath(*self.parts))

        def exists(self):
            return Path(self.__fspath__()).exists()

    resolve = train._artifact_path
    monkeypatch.setattr(train, 'Path', TransferredPosixPath)
    # Map the simulated POSIX filesystem back to actual files for torch/hash I/O.
    def native_artifact(value):
        return Path(resolve(value).__fspath__())
    monkeypatch.setattr(train, '_artifact_path', native_artifact)
    model, _, _ = train._load_frozen(data, 'cpu')
    assert not model.training
    assert data['world_model_checkpoint'] == r'transferred\world_model_checkpoint.pt'
    with (artifact_root / 'world_model_checkpoint.pt').open('ab') as handle:
        handle.write(b'changed')
    with pytest.raises(ValueError, match='artifacts changed'):
        train._load_frozen(data, 'cpu')
