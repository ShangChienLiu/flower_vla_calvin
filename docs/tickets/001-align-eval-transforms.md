# Ticket 001: Align Evaluation Transforms With Training Pipeline

## Summary
- Update `conf/eval_calvin_working.yaml` so that the evaluation transforms for `rgb_static` and `rgb_gripper` exactly mirror the training transforms defined in `conf/datamodule/transforms/calvin_transforms.yaml` (resize to 224px, keep the same normalization, and remove augmentation from the validation branch).
- Ensure no additional augmentations (e.g., `RandomShiftsAug`) run during evaluation unless they were also active in the training validation pipeline.

## Acceptance Criteria
- Running `python scripts/eval_simple.py calvin --device 0 --sequences 1` completes without errors and the logged transforms in the hydra output reflect size 224 for both cameras.
- Capturing an evaluation frame and de-normalizing it produces a visually correct image (no stretched or noisy artifacts).
- Code review confirms validation transforms in evaluation config and training config are identical.

## Testing
1. Edit `conf/eval_calvin_working.yaml` as described.
2. Re-run `python scripts/eval_simple.py calvin --device 0 --sequences 1`.
3. Inspect the generated evaluation log to verify the transform configuration block.
4. Optionally, set `debug: True` in the eval config and re-run once to visually verify saved frames.
