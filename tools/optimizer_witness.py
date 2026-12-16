"""Record completed optimizer steps without changing training, planning or random state."""

import json

STEPS = 10


class OptimizerWitness:
    def __init__(self, out):
        self.path = out / "OPTIMIZER_ADMISSIONS.jsonl"
        self.updates = 0
        self.admitted = 0
        self.active = False

    def completed(self, optimizer, args, kwargs):
        if not self.active:
            raise RuntimeError("Optimizer step outside a mapper admission")
        self.updates += 1

    def observe_map(self, gaussian_map):
        original_init = gaussian_map.init_training
        original_update = gaussian_map.update
        hook = None

        def initialize(*args, **kwargs):
            nonlocal hook
            value = original_init(*args, **kwargs)
            if hook is not None:
                hook.remove()
            hook = gaussian_map.optimizer.register_step_post_hook(self.completed)
            return value

        def update(*args, **kwargs):
            if self.active:
                raise RuntimeError("Nested Gaussian update")
            before = self.updates
            self.active = True
            try:
                result = original_update(*args, **kwargs)
            finally:
                self.active = False
            delta = self.updates - before
            if delta != STEPS:
                raise RuntimeError(
                    f"Observed {delta} optimizer steps for one admission, expected {STEPS}"
                )
            self.admitted += 1
            with self.path.open("a") as handle:
                handle.write(
                    json.dumps(
                        dict(B=self.admitted, before_U=before, after_U=self.updates, actual_delta=delta)
                    )
                    + "\n"
                )
            return result

        gaussian_map.init_training = initialize
        gaussian_map.update = update

    def require(self, observation):
        if self.admitted != observation or self.updates != observation * STEPS:
            raise RuntimeError(f"Inconsistent observation/update witness at O={observation}")
        return self.updates


def install(mapper, out):
    witness = OptimizerWitness(out)
    init_map = mapper.init_map

    def init(*args, **kwargs):
        result = init_map(*args, **kwargs)
        witness.observe_map(mapper.gaussian_map)
        return result

    mapper.init_map = init
    return witness


def verify_admissions(path, n):
    records = [json.loads(line) for line in path.read_text().splitlines()]
    if len(records) != n:
        raise ValueError(f"{len(records)} witnessed admissions, expected {n}")
    for index, record in enumerate(records, 1):
        if record != dict(
            B=index, before_U=STEPS * (index - 1), after_U=STEPS * index, actual_delta=STEPS
        ):
            raise ValueError(f"Malformed optimizer receipt at admission {index}")
    return records[-1]["after_U"]
