# Eval philosophy

Every prompt or model change should run the same cases.

1. Keep 50 realistic tasks, including refusals and missing files.
2. Grade with code first: expected tools, forbidden tools, workspace state, output patterns.
3. Log every run. Read the failure report before editing the prompt.
4. Use `--mock` to verify the harness without a GPU. Use a live local model to measure real quality.
