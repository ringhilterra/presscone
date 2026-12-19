"""PressCone: velocity-space escape closure and exact linear-time Shapley attribution."""

from .adapters import (
    FrameInput,
    PressConeFrameResult,
    evaluate_frame_input,
    press_cone_from_frame_df,
    press_cone_from_kloppy,
    press_cone_from_skillcorner,
)
from .core import (
    PressConeConfig,
    PressConeResult,
    make_velocity_grid,
    press_cone,
)
from .metrics import (
    PressOptimizationResult,
    attribute_press_credit,
    optimize_press_velocity,
    press_cone_event_features,
)

__all__ = [
    "PressConeConfig",
    "PressConeResult",
    "press_cone",
    "make_velocity_grid",
    "FrameInput",
    "PressConeFrameResult",
    "evaluate_frame_input",
    "press_cone_from_kloppy",
    "press_cone_from_skillcorner",
    "press_cone_from_frame_df",
    "press_cone_event_features",
    "attribute_press_credit",
    "optimize_press_velocity",
    "PressOptimizationResult",
]
