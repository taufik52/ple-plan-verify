# ple-plan-verify

Agent harness for Google's Physical-Engineering's Last Exam (Kaggle):
a planner, worker, and independent verifier share one tool-calling loop
over the PLE serve protocol.

- **Planner** explores project files and task MCP tools (documents,
  spreadsheets, email, CAD), then writes a plan naming deliverables,
  governing code clauses, input values with units, and verification steps.
- **Worker** executes the plan, computing with code inside the task
  container and tracking units explicitly.
- **Verifier** re-inspects deliverables in a fresh conversation,
  spot-checks headline calculations, and sends issues back for up to
  two fix rounds.

Task MCP catalogs can hold hundreds of tools, so the model searches the
catalog by keyword (`mcp_search`) and calls tools by name (`mcp_call`)
instead of receiving the full catalog every turn.

The model is declared in `submission.yaml` and reached through the
OpenAI Chat Completions API using evaluator-injected environment
variables. No API keys are stored in this repository.

`artifacts/` holds dev-set outputs produced by `eval/run.py` from the
official `google-research/ple` kit.
