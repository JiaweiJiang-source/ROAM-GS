"""Track the latest map state for export after collection without running evaluation."""

import hashlib, json, os, pickle, random, time
from pathlib import Path

_latest = {}


def gaussian_payload(gm):
    return dict(
        means=gm._means,
        scales=gm._scales,
        harmonics=gm._harmonics,
        opacities=gm._opacities,
        rotations=gm._rotations,
        view_scores=gm.view_scores,
        view_supports=gm.view_supports,
        view_means=gm.view_means,
        near=gm.scene_near,
        far=gm.scene_far,
        use_view_direction=gm.use_view_distribution,
        background_color=gm.background_color,
        scale_factor=gm.scale_factor,
    )


def save_snapshot(method, out, B, model_payload, sparse=False):
    import numpy as np
    import torch

    out = Path(out).resolve()
    B = int(B)
    assert 1 <= B <= int(os.environ["OBSERVATION_BUDGET"])
    previous = _latest.get(str(out))
    last = 0 if previous is None else previous["B"]
    if B <= last or (not sparse and B != last + 1):
        raise ValueError("Out-of-order admission snapshot")

    def rng():
        states = [
            random.getstate(),
            np.random.get_state(),
            torch.get_rng_state().numpy().tobytes(),
            *[s.cpu().numpy().tobytes() for s in torch.cuda.get_rng_state_all()],
        ]
        return hashlib.sha256(pickle.dumps(states)).hexdigest()

    def detached(x):
        if torch.is_tensor(x):
            return x.detach().cpu().clone()
        if isinstance(x, dict):
            return {k: detached(v) for k, v in x.items()}
        if isinstance(x, (tuple, list)):
            return type(x)(detached(v) for v in x)
        return x

    before = rng()
    payload = detached(model_payload)
    after = rng()
    assert before == after
    _latest[str(out)] = dict(method=method, B=B, payload=payload, rng_before=before, rng_after=after)
    with (out / "ADMISSION_SNAPSHOTS.jsonl").open("a") as f:
        f.write(
            json.dumps(
                dict(
                    B=B,
                    method=method,
                    at=time.time(),
                    in_memory_only=True,
                    rng_unchanged=True,
                    heldout_evaluated=False,
                )
            )
            + "\n"
        )


def finalize_snapshot(out):
    import torch

    out = Path(out).resolve()
    row = _latest[str(out)]
    dest = out / "final_snapshot"
    if dest.exists():
        receipt = json.loads((dest / "RECEIPT.json").read_text())
        assert receipt["incorporated_frames"] == row["B"]
        return receipt
    dest.mkdir()
    file = dest / "model.pt"
    torch.save(row["payload"], file)
    h = hashlib.sha256()
    with file.open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    receipt = dict(
        method=row["method"],
        incorporated_frames=row["B"],
        file=str(file),
        sha256=h.hexdigest(),
        bytes=file.stat().st_size,
        at=time.time(),
        optimizer_update_completed=True,
        heldout_evaluated=False,
        rng_before_sha256=row["rng_before"],
        rng_after_sha256=row["rng_after"],
        rng_unchanged=True,
    )
    with (dest / "RECEIPT.json").open("x") as f:
        json.dump(receipt, f, indent=2)
    return receipt


def finalize_all():
    for out in list(_latest):
        finalize_snapshot(out)
