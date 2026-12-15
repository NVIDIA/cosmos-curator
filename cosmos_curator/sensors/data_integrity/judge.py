# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Judge a session's measurements under a threshold policy.

Kept apart from :mod:`.engine` so one measurement can be judged under many policies:
:func:`judge` for a fresh session, :func:`~.instruments.judge_metric` for one stored row.
"""

from cosmos_curator.sensors.data_integrity.instruments import Thresholds, judge_metric
from cosmos_curator.sensors.data_integrity.results import SessionJudgment, SessionMeasurements


def judge(measurements: SessionMeasurements, thresholds: Thresholds) -> SessionJudgment:
    """Judge every outcome in ``measurements``; pure, through :func:`~.instruments.judge_metric`."""
    return SessionJudgment(
        sensors={
            name: {metric: judge_metric(metric, outcome, thresholds) for metric, outcome in sensor.outcomes.items()}
            for name, sensor in measurements.sensors.items()
        },
        groups={
            name: {metric: judge_metric(metric, outcome, thresholds) for metric, outcome in group.outcomes.items()}
            for name, group in measurements.groups.items()
        },
    )
