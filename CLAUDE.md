# CLAUDE.md

@AGENTS.md

## Claude Code specifics

- The workspace rules in `AGENTS.md` (autonomous work, micro-commits) apply to you in full. Follow them
  without asking for routine in-scope actions, and still stop for pushes, publishing, secrets and
  destructive operations.
- Sub agents live in `.claude/agents/`. Delegate security review to `security-auditor` and commit
  splitting to `micro-committer`; run independent work (for example, separate retrieval modules) in
  parallel agents.
- Work test-first on `security/` and `retrieval/`: write the failing test, watch it fail, implement,
  watch it pass, then commit.
- Before claiming anything works, run the command that proves it and quote the result. Do not assert
  success from reading code.
- For plans touching more than three files, write the plan to `docs/` first, then execute it step by step.
- Keep context small: read `docs/e2e-test-plan.md` and the relevant module, not the whole repo.
- Never invent benchmark numbers. If a result file is missing, say so and run the harness.

## Quick map

- Pipeline entry point: `retrieval/pipeline.py`
- Auth and ACL filters: `security/`
- API: `api/main.py`
- Ablation harness: `eval/run_ablation.py` with `configs/a0.yaml` through `a4.yaml`
- E2E spec: `docs/e2e-test-plan.md` and `tests/e2e/`
