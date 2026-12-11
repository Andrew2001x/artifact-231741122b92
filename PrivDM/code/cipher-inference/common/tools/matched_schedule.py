"""Public sampling grid for the checkpoint-matched SHARK cost experiment."""

TIMESTEPS = (801, 601, 401, 201, 1)
PREVIOUS = (*TIMESTEPS[1:], 0)
MATCHED_STEPS = len(TIMESTEPS)
SAMPLER_FILE = f"sampler-{MATCHED_STEPS}.npz"
