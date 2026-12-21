"""Load existing FIT statistics and immutable controllers; never fit during loading."""
import copy

import torch

from .alignment import file_hash
from .dispatch_binary import load_binary
from .full_dispatch_experiment import load
from .full_dispatch_train import restore
from .probe_risk import NumericRisk
from .probe_risk_runtime import PostProbeRisk
from ..world_model.features import RunningNormalizer


def frozen_context(args, config=None):
    bundle, fit, check, predictor, bank = load(args.root, args.inputs, args.device)
    components = torch.load(args.components, weights_only=True, map_location="cpu")
    if (components["bundle_binding"] != bundle["binding"] or
            sorted(map(tuple, components["fit_keys"])) != sorted(map(tuple, bundle["fit_keys"]))):
        raise ValueError("Frozen FIT components do not match inputs")
    norm = RunningNormalizer(len(fit["state_names"]))
    for name in ("mean", "std"):
        setattr(norm, name, components["normalizer"][name])
    fit["quality_baseline"] = copy.deepcopy(components["quality_baseline"])
    check["quality_baseline"] = copy.deepcopy(components["quality_baseline"])
    saved = torch.load(args.warmstart, weights_only=True, map_location="cpu")
    config = saved["config"] if config is None else config
    if (config["seed"] != bundle["seed"] or config["seed"] != saved["config"]["seed"] or
            any(config[k] != saved["config"][k] for k in ("hidden_dim", "head_variant", "candidate"))):
        raise ValueError("Warmstart architecture or bound partition mismatch")
    if set(saved["training_keys"]) != set(map(tuple, bundle["fit_keys"])):
        raise ValueError("Warmstart training identities mismatch")
    scorer = PostProbeRisk(bank, NumericRisk.from_state(components["head_state"]), config["head_variant"])
    binary = load_binary(fit, args.warmstart, saved, args.device)
    restored = dict(normalizer=norm, predictor=predictor)
    actor = restore(saved, fit, restored, scorer, components["cutoffs"], binary, args.device)
    return dict(bundle=bundle, fit=fit, check=check, restored=restored, scorer=scorer,
        cutoffs=components["cutoffs"], binary=binary, saved=saved, actor=actor)
