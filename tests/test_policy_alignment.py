import copy
from types import SimpleNamespace

import pytest
import torch


def episode():
    return dict(datasets=['gsm8k', 'mbpp', 'gsm8k'], request_ids=['a', 'b', 'c'],
        arrivals=torch.tensor([0., 1., 2., 3.]), context=torch.zeros(3, 17),
        quality=torch.tensor([[1., 0.], [0., 1.], [1., 1.]]), offered_load=.6)


def test_training_view_excludes_evaluation_and_reserved_without_mutation():
    from wmsched_llm.multinode.alignment import training_view
    ep = episode()
    data = dict(episodes=dict(train=[ep], validation=[ep]), marker='frozen')
    view = training_view(data, {('gsm8k', 'a')}, {('gsm8k', 'c')})
    assert set(view['episodes']) == {'train'}
    assert view['episodes']['train'][0]['request_ids'] == ['a']
    assert view['episodes']['train'][0]['arrivals'].tolist() == [0., 3.]
    assert ep['request_ids'] == ['a', 'b', 'c']
    with pytest.raises(ValueError, match='overlap'):
        training_view(data, {('gsm8k', 'a')}, {('gsm8k', 'a')})
    with pytest.raises(ValueError, match='missing|Unknown'):
        training_view(data, {('mbpp', 'absent')}, set())


def test_composition_requires_new_teacher_certificate():
    from wmsched_llm.multinode.alignment import require_teacher_binding
    predictor = SimpleNamespace(checkpoint_hash='new-composition')
    stale = dict(predictor_sha256='old-base', training_quality=dict(satisfied=True))
    with pytest.raises(ValueError, match='binding'):
        require_teacher_binding(stale, predictor)
    failed = dict(predictor_sha256='new-composition', training_quality=dict(satisfied=False))
    with pytest.raises(ValueError, match='quality'):
        require_teacher_binding(failed, predictor)
    valid = dict(predictor_sha256='new-composition', training_quality=dict(satisfied=True))
    require_teacher_binding(valid, predictor)


def test_reference_disables_probe_before_any_prediction():
    from wmsched_llm.multinode.alignment import reference_rollout
    class Session:
        def __init__(self):
            self.env = SimpleNamespace(done=False, cursor=0)
            self.calls = []
        def begin_decision(self, *, enable_probe):
            self.calls.append(enable_probe)
            return dict(probe_attempted=False)
        def mask(self):
            return torch.tensor([True, True, False])
        def step(self, action):
            self.env.done = True
            return dict(joint_action=action, quality=float(action == 1))
    session = Session()
    ep = dict(datasets=['gsm8k'], request_ids=['a'])
    data = dict(quality_baseline={'gsm8k': [.5, .9, 0.]})
    rows = reference_rollout(data, [ep], session_factory=lambda *args: session)
    assert session.calls == [False]
    assert rows[0]['joint_action'] == 1
    assert rows[0]['reference_quality'] == 1


def test_identity_adapter_is_forked_bound_and_label_invariant():
    from wmsched_llm.multinode.alignment import AlignedPredictor
    from wmsched_llm.multinode.residual import RequestQualityHead
    class Base:
        checkpoint_hash = 'base'
        device = 'cpu'
        semantic_index = {('gsm8k', 'a'): 0}
        semantic_bank = dict(embeddings=torch.ones(1, 2))
        def fork(self):
            return copy.copy(self)
        def predict(self, session):
            return dict(latency_s=torch.arange(5.), quality_prob=torch.ones(5))
        def commit(self, action, feedback):
            self.feedback = feedback
    base = Base()
    head = RequestQualityHead(5, 4, 2)
    source = AlignedPredictor(base, head, {('gsm8k', 'a')}, head_sha256='head', fold=0)
    fork = source.fork()
    assert fork.base is not base
    assert fork.checkpoint_hash == source.checkpoint_hash != base.checkpoint_hash
    state = torch.zeros(42)
    session = SimpleNamespace(env=SimpleNamespace(cursor=0,
        episode=dict(datasets=['gsm8k'], request_ids=['a'], quality='never read')),
        state=lambda: state)
    result = source.predict(session)
    assert result['quality_prob'].tolist() == [.5, .5, .5, .5, 0.]
    assert torch.equal(result['latency_s'], torch.arange(5.))
    session.env.episode['quality'] = 'changed but irrelevant'
    assert torch.equal(result['quality_prob'], source.predict(session)['quality_prob'])
    other = AlignedPredictor(base, head, {('gsm8k', 'a')}, head_sha256='other', fold=0)
    assert other.checkpoint_hash != source.checkpoint_hash
    session.env.episode['request_ids'] = ['unknown']
    with pytest.raises(ValueError, match='request'):
        source.predict(session)


def test_fit_actor_updates_weights_and_never_reads_validation(tmp_path):
    from tests.test_multinode_residual import prepared
    from wmsched_llm.multinode import routing
    from wmsched_llm.multinode.alignment import fit_actor, training_view
    from wmsched_llm.world_model.features import RunningNormalizer
    torch.set_num_threads(1)
    data = prepared()
    keys = {key for ep in data['episodes']['train'] for key in zip(ep['datasets'], ep['request_ids'])}
    view = training_view(data, keys, set())
    class PriorPredictor:
        checkpoint_hash = 'new-fixture-composition'
        fold = 0
        def __init__(self, keys):
            self.keys = keys
        def fork(self):
            return copy.copy(self)
        def predict(self, session):
            return routing.analytic_forecast(session, data)
        def commit(self, action, feedback):
            pass
    n = len(data['state_names'])
    normalizer = RunningNormalizer(n)
    normalizer.fit(data['batches']['train']['state'].reshape(-1, n))
    restored = dict(normalizer=normalizer, risk_models=None,
        saved=dict(normalizer=dict(dimension=n, mean=normalizer.mean, std=normalizer.std)))
    config = dict(seed=7, method='rssm', hidden_dim=8, clip_ratio=.2, kl_coef=.01, enable_probe=False,
        quality_guard=False, teacher_quality_source='world_model', teacher_score_prior=True,
        quality_dual_initial=1., teacher_quality_calibration_rounds=8,
        epochs=2, episodes_per_epoch=1, group_size=4, update_epochs=2,
        learning_rate=.003, exploration_epsilon=.2, credit_assignment='return_to_go')
    actor, initial, teacher, saved = fit_actor(restored, view, PriorPredictor(keys), config, tmp_path, 'cpu')
    assert teacher['training_quality']['satisfied']
    assert saved['selection_split'] == 'train'
    assert set(map(tuple, saved['training_keys'])) == keys
    history = __import__('json').loads((tmp_path/'history.json').read_text())
    assert len(history) == 3
    assert any(item['loss'] != 0 for item in history[1:])
    assert all(not parameter.requires_grad for parameter in actor.reference_net.parameters())
    assert saved['deployable'] is False


def test_restore_rejects_changed_head_bundle_before_training(tmp_path):
    from wmsched_llm.multinode.alignment import PINS, restore_inputs
    for path, expected in PINS.values():
        target = tmp_path/path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b'not-the-reviewed-file')
    with pytest.raises(ValueError, match='hash mismatch'):
        restore_inputs(tmp_path, 'cpu')


def test_paired_report_accepts_boolean_scores_and_rejects_unpaired_streams():
    import pandas as pd
    from wmsched_llm.multinode.alignment_report import paired_interval
    frame = pd.DataFrame(dict(task=['gsm8k', 'gsm8k'], request=['a', 'b'],
        source_episode=[0, 0], source_cursor=[0, 1], score=[True, False]))
    result = paired_interval(frame, frame, 'score')
    assert result['sum'] == 0 and result['ci95'] == [0., 0.]
    with pytest.raises(ValueError, match='mismatched'):
        paired_interval(frame, frame.iloc[:1], 'score')


def test_frozen_binding_rejects_teacher_config_and_normalizer_drift():
    from wmsched_llm.multinode.alignment import checkpoint_binding, verify_checkpoint
    saved = dict(protocol='crossfit_quality_teacher_actor_alignment_v1',
        predictor_sha256='composed', config=dict(seed=1),
        teacher=dict(predictor_sha256='composed', training_quality=dict(satisfied=True)),
        normalizer=dict(mean=torch.zeros(2), std=torch.ones(2)), risk_state=None,
        router=dict(weight=torch.ones(2)), training_keys=[('gsm8k', 'a')])
    saved['binding'] = checkpoint_binding(saved)
    verify_checkpoint(saved, SimpleNamespace(checkpoint_hash='composed'))
    for name, replacement in [('config', dict(seed=2)), ('teacher', {}),
        ('normalizer', dict(mean=torch.ones(2), std=torch.ones(2))),
        ('router', dict(weight=torch.zeros(2))), ('risk_state', dict(changed=True))]:
        changed = copy.deepcopy(saved)
        changed[name] = replacement
        with pytest.raises(ValueError, match='binding'):
            verify_checkpoint(changed, SimpleNamespace(checkpoint_hash='composed'))
