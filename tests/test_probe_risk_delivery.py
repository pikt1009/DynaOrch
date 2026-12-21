import copy
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest


def test_initializer_partition_rejects_duplicate_unknown_and_reserved_assignments():
    from wmsched_llm.multinode.probe_risk_train import validate_partition

    keys = [('gsm8k', str(i)) for i in range(1123)]
    base = dict(keys=keys, reserved_keys=[('mbpp', str(i)) for i in range(280)],
        assignment=[i % 3 for i in range(1123)],
        folds=[dict(number=i, variant='compressed') for i in range(3)])
    validate_partition(base)
    mutations = [
        lambda x: x['assignment'].pop(),
        lambda x: x['assignment'].__setitem__(0, 3),
        lambda x: x['keys'].__setitem__(0, x['keys'][1]),
        lambda x: x['reserved_keys'].__setitem__(0, x['keys'][0]),
        lambda x: x['folds'][0].__setitem__('number', 1),
        lambda x: x['folds'][0].__setitem__('variant', 'unknown'),
    ]
    for mutation in mutations:
        changed = copy.deepcopy(base)
        mutation(changed)
        with pytest.raises(ValueError, match='partition'):
            validate_partition(changed)


def installer():
    path = Path(__file__).parents[1]/'delivery/probe_risk_update_20261027/install.py'
    if not path.is_file():
        path = Path(__file__).parents[1]/'probe_risk_update_20261027/install.py'
    spec = importlib.util.spec_from_file_location('paired_risk_installer', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_payload(package, relative, content):
    source = package/'payload'/relative
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_bytes(content)
    (package/'manifest.json').write_text(json.dumps(dict(files=[dict(path=relative,
        sha256=hashlib.sha256(content).hexdigest())])), encoding='utf-8')
    return source


def test_delivery_preserves_source_backup_and_is_idempotent(tmp_path):
    package, root = tmp_path/'package', tmp_path/'project'
    relative = 'src/wmsched_llm/example.py'
    make_payload(package, relative, b'new source')
    target = root/relative
    target.parent.mkdir(parents=True)
    target.write_bytes(b'old source')
    installer().install(root, package)
    assert target.read_bytes() == b'new source'
    backups = list((root/'delivery/backups').glob('paired_risk_*/'+relative))
    assert len(backups) == 1 and backups[0].read_bytes() == b'old source'
    installer().install(root, package)
    assert len(list((root/'delivery/backups').glob('paired_risk_*/'+relative))) == 1


def test_delivery_rejects_bad_hash_and_initializer_overwrite_before_changes(tmp_path):
    package, root = tmp_path/'package', tmp_path/'project'
    relative = 'artifacts/multinode/paired_risk_initializer_20261027.pt'
    source = make_payload(package, relative, b'new initializer')
    target = root/relative
    target.parent.mkdir(parents=True)
    target.write_bytes(b'preserve existing initializer')
    with pytest.raises(FileExistsError, match='Never overwrite'):
        installer().install(root, package)
    source.write_bytes(b'corrupt')
    with pytest.raises(ValueError, match='hash mismatch'):
        installer().install(root, package)
    assert target.read_bytes() == b'preserve existing initializer'
