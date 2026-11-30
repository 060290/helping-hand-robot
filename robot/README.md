# robot/

Shared code that every program imports: the robot definition and the low-level helpers.

Goes here:
- `xlerobot_2wheels/`: the XLeRobot two-wheel module. It is also copied into the installed LeRobot package (see AGENTS.md); this is the reference copy Codex and people can read.
- Robot config: ports, motor settings, camera indices.
- Shared bus helpers (servo read/write, safety stop) once programs start sharing them.

Nothing in this folder should be run directly.
