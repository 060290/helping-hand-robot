# calibration/

Copies of the arm calibration files LeRobot writes to `~/.cache/huggingface/lerobot/calibration/`.
Copy them back to that folder on a new computer so you don't have to recalibrate.

## Not copied in this PR

The actual calibration JSONs live in `~/.cache/huggingface/lerobot/calibration/` on the
MacBook, which this cloud session can't reach. Copy them in from the Mac:

```
cp -r ~/.cache/huggingface/lerobot/calibration/* calibration/
```

They identify the robot by its `id` (the `--id` the scripts take). Keep that folder's
structure (`robots/<robot_id>/...`) so they drop straight back onto a new computer.
