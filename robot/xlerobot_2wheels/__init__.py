# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Name:        __init__.py
Type:        library
Robot:       XLeRobot
Purpose:     Package init for the two-wheel XLeRobot module: exposes the robot, client, host and configs.
Run:         not run directly (imported)
Hardware:    none
Output:      none (library)
Depends on:  the sibling xlerobot_2wheels modules
Status:      works (vendored from Vector-Wangel/XLeRobot, Apache-2.0; unchanged except this header)
Last tested: 2026-10-09 (teleop ran against this module in chat)
"""

from .xlerobot_2wheels import XLerobot2Wheels
from .xlerobot_2wheels_client import XLerobot2WheelsClient
from .xlerobot_2wheels_host import XLerobot2WheelsHost
from .config_xlerobot_2wheels import (
    XLerobot2WheelsConfig,
    XLerobot2WheelsClientConfig,
    XLerobot2WheelsHostConfig,
)

__all__ = [
    "XLerobot2Wheels",
    "XLerobot2WheelsClient", 
    "XLerobot2WheelsHost",
    "XLerobot2WheelsConfig",
    "XLerobot2WheelsClientConfig",
    "XLerobot2WheelsHostConfig",
]
