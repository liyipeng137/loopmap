# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""LoopMap's adaptive stopping rule (``loopmap/models/adaptive_stopping.py``).

Summary of tests in this file:
- test_config_accepts_only_the_latent_token_rmse_rule: defaults are the shipped
  rule (cutoff 0.2, patience 1, at most 32 passes); other criteria, unknown
  options, a '>' comparison and invalid values are refused; `as_dict`
  round-trips.
- test_signal_is_camera_plus_patch_token_rmse: the signal is the camera tokens'
  mean RMSE plus the image-patch tokens' mean RMSE; register tokens never count,
  and the result does not depend on the frame chunking.
- test_adaptive_stopping_decides_and_selects_endpoints: on hand-made latent
  states, `AdaptiveStopping` computes no signal at pass 1, stops each sample at
  its first pass below the cutoff (with patience), gives max_steps to the
  samples that never stopped, keeps each sample's endpoint, and computes no
  signal once every sample has stopped.
- Camera stopping needs three consecutive stable changes and a bounded
  latent residual.
  Each sample gets its own final pass, ignoring arbitrary scene scale.

The loop that applies the rule is `LoopMap.forward`, tested in test_loopmap.py.
"""

from __future__ import annotations

import pytest
import torch

from loopmap.models import adaptive_stopping
from loopmap.models.adaptive_stopping import (
    DEFAULT_ADAPTIVE_STOPPING,
    AdaptiveStopping,
    AdaptiveStoppingConfig,
    latent_stopping_signal,
)


def test_config_accepts_only_the_latent_token_rmse_rule() -> None:
    default = AdaptiveStoppingConfig.from_mapping({})
    assert (
        default.criterion,
        default.cutoff,
        default.patience,
        default.max_steps,
    ) == ("latent_token_rmse", 0.2, 1, 32)
    assert (
        AdaptiveStoppingConfig.from_mapping(DEFAULT_ADAPTIVE_STOPPING)
        == default
    )
    assert AdaptiveStoppingConfig.from_mapping(default.as_dict()) == default
    enabled = AdaptiveStoppingConfig(camera_early_stop=True)
    assert AdaptiveStoppingConfig.from_mapping(enabled.as_dict()) == enabled
    for bad, message in (
        ({"criterion": "unsupported_rule"}, "latent_token_rmse"),
        ({"unknown_option": 1}, "Unknown adaptive stopping options"),
        ({"comparison": ">"}, "comparison"),
        ({"cutoff": -1.0}, "non-negative"),
        ({"max_steps": 0}, "at least 1"),
        ({"patience": 0}, "at least 1"),
        ({"camera_early_stop": "false"}, "boolean"),
    ):
        with pytest.raises(ValueError, match=message):
            AdaptiveStoppingConfig.from_mapping(bad)


def test_signal_is_camera_plus_patch_token_rmse(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    previous = torch.zeros(2, 3, 6, 4)  # tokens: camera, 2 registers, 3 patches
    current = previous.clone()
    current[:, :, 0] = 0.3  # camera RMSE 0.3
    current[:, :, 1:3] = 50.0  # registers: excluded
    # Patch RMSE mean 0.3
    current[:, :, 3:] = torch.tensor([0.1, 0.2, 0.6]).view(1, 1, 3, 1)
    signal = latent_stopping_signal(previous, current, patch_token_start=3)
    torch.testing.assert_close(signal, torch.full((2,), 0.6))
    # One frame per chunk
    monkeypatch.setattr(adaptive_stopping, "LATENT_TOKEN_RMSE_CHUNK_TOKENS", 1)
    chunked = adaptive_stopping.latent_token_rmse_terms(
        previous, current, 3, compute_device=None
    )
    assert torch.equal(
        sum(adaptive_stopping.latent_token_rmse_terms(previous, current, 3)),
        sum(chunked),
    )


def test_adaptive_stopping_decides_and_selects_endpoints() -> None:
    # Three samples; every token of sample b changes by increments[step][b] into
    # pass `step` (signal = 2x increment).
    increments = {
        2: [0.001, 0.02, 0.02],
        3: [0.02, 0.001, 0.02],
        4: [0.001, 0.001, 0.02],
    }
    config = AdaptiveStoppingConfig.from_mapping(
        {"cutoff": 0.01, "patience": 1, "max_steps": 4}
    )
    stopping = AdaptiveStopping(config, 3, torch.device("cpu"))
    latent = torch.ones(3, 2, 5, 4)
    assert not stopping.update(latent, 2, step=1) and stopping.signals == []
    endpoints = {}
    for step in (2, 3, 4):
        latent = latent + torch.tensor(increments[step]).view(3, 1, 1, 1)
        if stopping.update(latent, 2, step):
            stopping.select((torch.full((3, 2), float(step)),))
        endpoints[step] = stopping.takes_endpoint.tolist()
    assert endpoints == {
        2: [True, False, False],
        3: [False, True, False],
        4: [False, False, True],
    }
    assert stopping.stop_steps.tolist() == [
        2,
        3,
        4,
    ] and stopping.stopped.tolist() == [True, True, False]
    assert stopping.endpoint[0][:, 0].tolist() == [2.0, 3.0, 4.0]
    assert stopping.signal_history().shape == (3, 3)
    torch.testing.assert_close(
        stopping.signals[0], torch.tensor([0.002, 0.04, 0.04])
    )

    patient = AdaptiveStopping(
        AdaptiveStoppingConfig.from_mapping(
            {"cutoff": 0.01, "patience": 2, "max_steps": 6}
        ),
        1,
        torch.device("cpu"),
    )
    latent = torch.ones(1, 2, 5, 4)
    fired = [
        patient.update(latent := latent + 0.001, 2, step)
        for step in (1, 2, 3, 4)
    ]
    assert fired == [False, False, True, False] and patient.all_stopped
    # Nothing computed after every sample stopped
    assert patient.stop_steps.tolist() == [3] and len(patient.signals) == 2


def test_camera_stopping_is_per_sample():
    config = AdaptiveStoppingConfig(camera_early_stop=True, max_steps=11)
    rule = AdaptiveStopping(config, 7, torch.device("cpu"))
    latent = torch.zeros(7, 3, 4, 2)
    pose = torch.zeros(7, 3, 9)
    pose[..., 6] = 1
    pose[..., 7:] = 1
    for step in range(1, config.max_steps + 1):
        increments = torch.full((7,), 0.2)  # latent signal 0.4
        increments[4] = 0.5  # above the camera gate
        if step >= 6:
            increments[5] = 0.3  # too fast a rise at step 6 only
        latent = latent + increments[:, None, None, None]
        rule.update(latent, 2, step)
        if rule.camera.needs_camera(step):
            pose[:, :, 0] = torch.arange(3) * step + 10  # same normalized path
            pose[1, 1, 3] = step * 0.01  # rotation changes
            pose[2, 1, 1] = step**2 * 0.1  # path changes
            pose[3, :, 7] = 1 + step * 0.02  # focal changes
            if step >= 6:
                pose[6, :, 7] = 1.02  # interrupt two stable changes
            rule.camera.observe(pose, rule.signals)
    assert rule.stop_steps.tolist() == [7, 11, 11, 11, 11, 8, 10]
    assert torch.where(rule.stopped)[0].tolist() == [0, 5, 6]
