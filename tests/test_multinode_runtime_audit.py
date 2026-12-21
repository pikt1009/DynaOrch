import pytest

from tests.test_multinode_predictor import predictor_case
from tests.test_multinode_routing_training import arguments


def test_runtime_audit_is_read_only_and_compares_actions(tmp_path, predictor_case):
    from wmsched_llm.multinode.routing import run, build_parser
    from analysis.audit_multinode_runtime import audit
    from wmsched_llm.world_model.replay import sha256
    common, predictor = arguments(tmp_path, predictor_case)
    run(build_parser().parse_args(common+['--out-dir', str(tmp_path/'trained')]))
    policy = tmp_path/'trained/best.pt'
    before = sha256(policy), sha256(predictor)
    report = audit(tmp_path/'data.pt', policy, predictor, threads=[1, 2], repeats=1,
                   out_dir=tmp_path/'runtime')
    assert report['weights_updated'] is False
    assert report['all_decisions_identical'] is True
    assert len(report['measurements']) == 2
    assert all(row['requests'] == 3 for row in report['measurements'])
    assert before == (sha256(policy), sha256(predictor))
    assert (tmp_path/'runtime/profile.txt').is_file()


def test_runtime_audit_rejects_invalid_threads_before_loading(tmp_path):
    from analysis.audit_multinode_runtime import audit
    with pytest.raises(ValueError, match='threads'):
        audit('missing.pt', 'missing.pt', 'missing.pt', threads=[0], repeats=1, out_dir=tmp_path/'bad')
