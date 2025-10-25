# Ticket 002: Add Visual Debug Breakpoint During Evaluation

## Summary
- Add an optional debug hook to `flower/evaluation/flower_evaluate.py` (or a helper) that triggers `pdb` and saves the first observation image after de-normalizing, following the procedure outlined in the debugging plan.
- Parameterize the behavior with a config flag (reuse `debug: True`) so standard runs remain unaffected.

## Acceptance Criteria
- When `debug: True` in the eval config, evaluation pauses just before the rollout loop, allowing inspection of `obs` via `pdb`.
- Executing the provided snippet inside the debugger saves `debug_input_image.png` with a visually correct frame.
- When `debug: False`, evaluation runs exactly as before (no breakpoint, no performance regression).

## Testing
1. Implement the conditional breakpoint and image-save helper.
2. Run `python scripts/eval_simple.py calvin --device 0 --sequences 1` with `debug: True` to confirm the breakpoint fires.
3. Run the same command with `debug: False` to ensure the evaluation completes normally.
