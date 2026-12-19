"""Exercise the evaluation and actual snapshot extractor together without a download."""

import runpy
from pathlib import Path

import numpy as np
import pandas as pd

from presscone import data


def test_score_match_visibility_and_forward_options(monkeypatch):
    # Two receptions. The first carrier is unseen. In the second, only a distant
    # defender is unseen, so all contributors to closure remain visible.
    frames = {}
    events = []
    for frame, unseen, receiver_x in [(1, 0, 2.0), (2, 10, 2.1)]:
        frames[frame] = {
            "player_id": np.arange(12),
            "team_id": np.array([1] + [2] * 10 + [1]),
            "x": np.append(np.arange(11) * 3.0, receiver_x),
            "y": np.append(np.zeros(11), 10.0),
            "vx": np.zeros(12),
            "vy": np.zeros(12),
            "is_detected": np.arange(12) != unseen,
        }
        events.append(dict(
            event_id=str(frame), event_type="player_possession", player_position="CM",
            start_type="pass_reception", period=1, frame_start=frame, frame_end=frame,
            team_id=1, player_id=0, attacking_side="left_to_right",
            associated_player_possession_event_id=None, overall_pressure_start="medium_pressure",
            n_passing_options_at_start=1, n_passing_options_ahead_at_start=1,
            end_type="pass", pass_outcome="successful", pass_direction="backward",
            first_line_break=False, second_last_line_break=False, last_line_break=False,
        ))
        events.append(dict(
            event_type="passing_option", player_id=11, xthreat=0.1,
            associated_player_possession_event_id=str(frame),
            passing_option_at_player_possession_start=True,
        ))

    match = data.MatchData(
        match_id=99, pitch_length=105.0, pitch_width=68.0, home_team_id=1,
        away_team_id=2, gk_ids=set(), frame_index=frames, frame_poss_team={},
        frame_ball_xy={}, events=pd.DataFrame(events),
    )
    monkeypatch.setattr(data, "load_match", lambda match_id: match)
    script = Path(__file__).resolve().parents[1] / "scripts" / "evaluate.py"
    scored = runpy.run_path(str(script))["score_match"](match.match_id)
    assert scored["seen_active"].tolist() == [0, 1]
    assert scored["all10_det"].tolist() == [1, 0]
    assert scored["n_fwd_po"].tolist() == [0, 1]
