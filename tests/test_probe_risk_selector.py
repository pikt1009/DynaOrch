import copy


def test_model_choice_reads_train_evidence_only_and_requires_train_acceptance():
    from wmsched_llm.multinode.probe_risk_select import choose_train_arm

    arms = [dict(variant='compressed',train_accepted=True,
        train=dict(joint=.5,mean_latency_s=12.,probes=30),outer_joint=0.),
        dict(variant='raw',train_accepted=True,
        train=dict(joint=.4,mean_latency_s=11.,probes=20),outer_joint=1.)]
    assert choose_train_arm(arms) == 'compressed'
    changed=copy.deepcopy(arms)
    changed[0]['outer_joint'],changed[1]['outer_joint']=1.,0.
    assert choose_train_arm(changed) == 'compressed'
    changed[0]['train_accepted']=False
    assert choose_train_arm(changed) == 'raw'
    changed[1]['train_accepted']=False
    assert choose_train_arm(changed) is None
