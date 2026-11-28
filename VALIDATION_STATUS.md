# Forecast-to-Act physics validation status

## Actual execution in this environment

- 8/8 unit tests passed (`python -m unittest discover -s tests -v`).
- Source modules `numpy`, `sklearn`, `torch`, `pytest` are present.
- **No real ManiSkill episodes executed here**: `mani_skill`, `sapien`, and `gymnasium` are not installed, and outbound package downloads/network resolution are unavailable.
- The new `run_physics_validation.sh` is syntax-checked, but has not executed against ManiSkill.

## Recommended reproducible execution

On a workstation with ManiSkill 3.0.1 and SAPIEN 3.0.3 installed, put `forecast_extensions.py` and `run_physics_validation.sh` in the root of the repository (`yanboyang713/forecast-to-act`). Then run:

```bash
bash run_physics_validation.sh pilot
# Inspect success counts, controller behavior, intervention logs, and errors.
# Only after the pilot works:
bash run_physics_validation.sh full
```

The pilot uses seeds 910000–910002 for unassisted PushCube runs, then seeds 920000–920002 across five policies, for 15 physics policy episodes. This verifies compatibility and exercise of the proposed reapproach action, **not that the action is beneficial**. Note that forcing reapproach at every eligible interval can make a controller worse; this is an intentional stress test.

The full run uses the existing *held-out* recorded physics trajectories for the equal-time analysis; it tunes thresholds on fresh seeds 800000–800029 and evaluates locked choices on seeds 900000–900099. The test stage uses the no-intervention policy plus nontrivial validation-selected candidates. Never select thresholds based on held-out test outcomes.

## Experiment provenance

This extension uses frozen pretrained models and a **novel proposed** reapproach maneuver; the original repository baseline uses privileged oracle state correction. The extension's reapproach action resets the geometric controller's approach stage, but it has **not been validated for robustness or physical safety**.

Per-policy comparisons are matched by initial seed/noise assignment; robot states may diverge after interventions. Equal-time episode metrics condition on episodes surviving to a selected step. Samples may have very few failures; report the positive episode count and uncertainty, not just point metrics.

## Additional correctness fix in this package

Fixed a threshold-zero bug in `evaluate_rollouts`: `threshold or .5` silently turned an explicitly requested `0.0` threshold into `0.5`. This mattered for the forced-intervention physics pilot. Added an eighth regression test to ensure a zero threshold is preserved.
