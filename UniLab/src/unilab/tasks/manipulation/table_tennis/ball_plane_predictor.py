"""Load the frozen position-only predictor for the fixed arrival plane."""

import torch

KIND = "fixed_plane_y_z_remaining_time"


def load_plane_predictor(path):
    """Load only the explicit plane checkpoint, never an apex checkpoint."""
    from unilab.tasks.manipulation.table_tennis.apex_predictor import BallApexMLP

    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("prediction_kind") != KIND:
        raise ValueError("Expected explicit plane arrival predictor")
    model = BallApexMLP(**checkpoint["model_config"])
    model.load_state_dict(checkpoint["plane_model_state_dict"], strict=True)
    return model.eval(), float(checkpoint["plane_x"])
