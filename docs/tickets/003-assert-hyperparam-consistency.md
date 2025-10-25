# Ticket 003: Assert Sampling Hyperparameter Consistency

## Summary
- Add a lightweight check (script or pytest) that validates `num_sampling_steps` and `multistep` in the evaluation config match the training config/paper defaults (`num_sampling_steps=4`, `multistep=10`).
- Fail fast during evaluation launch if the values drift, with a clear error message explaining the expected settings.

## Acceptance Criteria
- Running the new check against the current configs passes.
- Intentionally changing either hyperparameter in `conf/eval_calvin_working.yaml` causes the check to fail with actionable guidance.
- The check runs automatically as part of the evaluation entrypoint (e.g., invoked from `flower/evaluation/flower_evaluate.py` or a pre-flight validation helper) without noticeable runtime overhead.

## Testing
1. Implement the guard (Python assert or dedicated function).
2. Execute `python scripts/eval_simple.py calvin --device 0 --sequences 1` to confirm the check passes.
3. Temporarily tweak `num_sampling_steps` in the eval config to `5`, rerun, and ensure the process exits with the expected error; revert the change afterward.
