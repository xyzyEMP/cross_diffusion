import torch


def load_pretrained(model, checkpoint_path, weights, model_args):
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    if weights not in checkpoint:
        raise ValueError(f"Checkpoint has no explicitly selected {weights!r} weights")
    if "model_args" in checkpoint and checkpoint["model_args"] != model_args:
        raise ValueError("Checkpoint model_args differ from --args")
    state = {key.removeprefix("module."): value for key, value in checkpoint[weights].items()}
    model.load_state_dict(state, strict=True)
    return checkpoint
