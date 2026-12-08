"""Offline check of filter -> teacher -> export with fake batch results. No API calls.

Run after `uv run rl-data-curation prepare -n 30 -k 4`:  uv run python test_pipeline.py
"""
import json
from pathlib import Path

from click.testing import CliRunner

from src.cli import TASKS, cli, last_boxed, read_jsonl, write_jsonl


def fake_results(path, tasks, k, right):
    """right(index, sample) -> whether this sample answers correctly."""
    rows = []
    for i, t in enumerate(tasks):
        for j in range(k):
            answer = t["reference"] if right(i, j) else "12345"
            body = {"model": "fake", "choices": [{"message": {"content": f"Work.\n\\boxed{{{answer}}}"}}]}
            rows.append({"custom_id": f"{t['task_id']}__{j}", "response": {"body": body}})
    write_jsonl(path, rows)


assert last_boxed(r"so \boxed{\frac{1}{2}} done") == r"\frac{1}{2}"
assert last_boxed(r"\boxed{1} then \boxed{2}") == "2"
assert last_boxed("no box") is None

tasks = read_jsonl(TASKS)
# Thirds: always right, sometimes right, never right.
fake_results("results/fake_policy.jsonl", tasks, 4, lambda i, j: i % 3 == 0 or (i % 3 == 1 and j == 0))
runner = CliRunner()
out = runner.invoke(cli, ["filter", "-r", "results/fake_policy.jsonl"])
print(out.output)
assert out.exit_code == 0, out.output
assert len(read_jsonl("data/learnable.jsonl")) == len(tasks[1::3])
unsolved = read_jsonl("data/unsolved.jsonl")
assert len(unsolved) == len(tasks[2::3])

out = runner.invoke(cli, ["teacher", "-k", "2"])
assert out.exit_code == 0, out.output
# Teacher solves every other unsolved problem.
fake_results("results/fake_teacher.jsonl", unsolved, 2, lambda i, j: i % 2 == 0)
out = runner.invoke(cli, ["export", "-r", "results/fake_teacher.jsonl", "-o", "data/test-sft"])
print(out.output)
assert out.exit_code == 0, out.output
manifest = json.loads(Path("data/test-sft/manifest.json").read_text())
assert len(manifest["samples"]) == len(unsolved[::2])
print("ok")
