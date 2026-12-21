"""Portable observable TRAIN features; no LLM inference or historical controls needed."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .alignment import _plain, file_hash
from .session import digest


PROTOCOL = "full_dispatch_inputs_v1"


def split_keys(keys, *, seed):
    keys = list(map(tuple, keys))
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate request identities in dispatch partition")
    fit, check = [], []
    for task in sorted({key[0] for key in keys}):
        group = sorted((key for key in keys if key[0] == task), key=lambda key: digest([seed, *key]))
        cut = int(len(group) * .75)
        if cut < 1 or cut == len(group):
            raise ValueError("Each task needs both fit and check identities")
        fit.extend(group[:cut]); check.extend(group[cut:])
    return fit, check


def pack_bank(bank, keys):
    keys = list(map(tuple, keys))
    index = {tuple(key): i for i, key in enumerate(bank["keys"])}
    if not set(keys) <= set(index): raise ValueError("Observable bank missing TRAIN identities")
    ids = [index[key] for key in keys]
    result = dict(keys=keys, public=[key for key in keys if key in bank.get("public", set(keys))],
        protocol_hash=bank.get("protocol_hash", "fixture"))
    for variant in ("raw", "compressed"):
        if variant in bank:
            result[variant] = torch.as_tensor(bank[variant])[ids].double().clone()
    return result


def unpack_bank(bank):
    result = dict(keys=list(map(tuple, bank["keys"])), public=set(map(tuple, bank["public"])),
        protocol_hash=bank["protocol_hash"])
    if len(result["keys"]) != len(set(result["keys"])):
        raise ValueError("Duplicate packed observable identities")
    for variant in ("raw", "compressed"):
        if variant in bank:
            values = bank[variant]
            if values.ndim != 2 or len(values) != len(result["keys"]) or not torch.isfinite(values).all():
                raise ValueError("Malformed packed observable matrix")
            result[variant] = values.numpy().copy()
    return result


def binding(bundle):
    return digest(_plain({key: value for key, value in bundle.items() if key != "binding"}))


def validate(bundle):
    if bundle.get("protocol") != PROTOCOL or bundle.get("binding") != binding(bundle):
        raise ValueError("Full dispatch input binding mismatch")
    fit, check, keys = map(lambda value: list(map(tuple, value)),
        (bundle["fit_keys"], bundle["check_keys"], bundle["bank"]["keys"]))
    if (not fit or not check or set(fit) & set(check) or len(fit) != len(set(fit)) or
            len(check) != len(set(check)) or set(fit) | set(check) != set(keys)):
        raise ValueError("Full dispatch fit/check identity overlap or mismatch")
    unpack_bank(bundle["bank"])


def prepare(root, source_plan, out_path):
    from .probe_risk_train import load_inputs
    root, source_plan, output = Path(root).resolve(), Path(source_plan).resolve(), Path(out_path).resolve()
    if output.exists(): raise FileExistsError("Never replace an existing dispatch input bundle")
    source = json.loads(source_plan.read_text(encoding="utf-8"))
    artifact, data, restored, bank = load_inputs(root,
        root / "artifacts/multinode/paired_risk_initializer_20261027.pt", "cpu")
    universe = list(map(tuple, source["fit_keys"]))
    excluded = set(map(tuple, source["holdout_keys"])) | set(map(tuple, artifact["reserved_keys"]))
    if set(universe) & excluded: raise ValueError("Portable inputs escaped previous FIT universe")
    fit, check = split_keys(universe, seed=20261028)
    bundle = dict(protocol=PROTOCOL, seed=20261028, fit_keys=fit, check_keys=check,
        bank=pack_bank(bank, sorted(universe)), source_plan_sha256=file_hash(source_plan),
        original_holdout_scored=False, reserved_scored=False,
        dataset_path=artifact["dataset_path"], dataset_sha256=artifact["dataset_sha256"],
        predictor_path=artifact["predictor_path"], predictor_sha256=artifact["predictor_sha256"],
        provenance="Existing observable TRAIN cache; frozen upstream historically exposed; not a blind holdout")
    bundle["binding"] = binding(bundle)
    validate(bundle)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(bundle, output)
    return dict(path=str(output), sha256=file_hash(output), fit_requests=len(fit), check_requests=len(check),
        weights_updated=False, llm_inference=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--source-plan", required=True)
    parser.add_argument("--out-path", required=True)
    args = parser.parse_args()
    print(json.dumps(prepare(args.root, args.source_plan, args.out_path), indent=2))
