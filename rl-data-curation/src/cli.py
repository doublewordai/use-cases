"""Curate RL training data for HarborRL with the Doubleword Batch API.

These steps build batch files, score results with HarborRL's own math verifier,
and write HarborRL-format task and sample files. Batch submission and cost
analytics run through the `dw` CLI, wired together in dw.toml. Run
`dw project info` to see the workflow.
"""
import json
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import click
from harborrl.math.data import import_samples, load_tasks, verify

DATA = Path("data")
BATCHES = Path("batches")
TASKS = DATA / "tasks.jsonl"
LEARNABLE = DATA / "learnable.jsonl"
UNSOLVED = DATA / "unsolved.jsonl"
META = DATA / "meta.json"
SUBJECTS = [
    "algebra", "counting_and_probability", "geometry", "intermediate_algebra",
    "number_theory", "prealgebra", "precalculus",
]
INSTRUCTION = "\n\nPut your final answer in \\boxed{}."


def last_boxed(text):
    """Contents of the last \\boxed{...}, with nested braces, or None."""
    start = text.rfind("\\boxed{")
    if start == -1:
        return None
    depth, i = 0, start + len("\\boxed")
    for j in range(i, len(text)):
        depth += {"{": 1, "}": -1}.get(text[j], 0)
        if depth == 0:
            return text[i + 1:j].strip()
    return None


def content(record):
    body = record.get("response_body") or record.get("response", {}).get("body", {})
    choices = body.get("choices") or [{}]
    return choices[0].get("message", {}).get("content") or "", body.get("model", "")


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def write_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("".join(json.dumps(r) + "\n" for r in rows))


def write_batch(path, tasks, k, max_tokens, temperature):
    """k sampled requests per task, no model set. Stamp one with `dw files prepare --model`."""
    rows = [
        {
            "custom_id": f"{t['task_id']}__{j}",
            "method": "POST",
            "url": "/v1/chat/completions",
            "body": {
                "messages": [{"role": "user", "content": t["prompt"]}],
                "temperature": temperature,
                "max_tokens": max_tokens,
            },
        }
        for t in tasks
        for j in range(k)
    ]
    write_jsonl(path, rows)
    return len(rows)


def score(results_path, tasks):
    """Verify every response with HarborRL's verifier. Returns {task_id: [reward, ...]}."""
    by_id = {t["task_id"]: t for t in tasks}
    rewards = defaultdict(list)
    model = ""
    for record in read_jsonl(results_path):
        task_id = record["custom_id"].rsplit("__", 1)[0]
        if task_id not in by_id:
            continue
        text, model = content(record)
        task = by_id[task_id]
        # Empty content (error, or truncated at max_tokens) counts as a miss.
        reward = verify(text, task["reference"], task["verifier"])["reward"] if text else 0.0
        rewards[task_id].append((reward, text))
    return rewards, model


@click.group()
def cli():
    """Find the RL tasks that actually train, and get teacher data for the rest."""


@cli.command()
@click.option("-n", "--count", default=1000, help="Number of MATH train problems to sample")
@click.option("-k", "--samples", default=8, help="Policy samples per problem (the GRPO group size)")
@click.option("--max-tokens", default=65536, help="Completion budget per request. Reasoning models need room.")
@click.option("--temperature", default=1.0, help="Use the temperature you will train at")
@click.option("--seed", default=0)
def prepare(count, samples, max_tokens, temperature, seed):
    """Download MATH, write HarborRL tasks, and build the policy pass@k batch."""
    from datasets import load_dataset

    problems = []
    for subject in SUBJECTS:
        for i, row in enumerate(load_dataset("EleutherAI/hendrycks_math", subject, split="train")):
            answer = last_boxed(row["solution"])
            # HarborRL's math_latex_v1 takes a single-line reference of at most 200 chars.
            if answer and "\n" not in answer and len(answer) <= 200:
                problems.append({**row, "answer": answer, "problem_id": f"{subject}-{i:05d}"})
    random.Random(seed).shuffle(problems)
    problems = problems[:count]

    tasks = [
        {
            "task_id": f"math-{i:05d}",
            "problem_id": p["problem_id"],
            "prompt": p["problem"] + INSTRUCTION,
            "reference": p["answer"],
            "verifier": "math_latex_v1",
            "split": "train",
            "source": "hendrycks/MATH train split via EleutherAI/hendrycks_math",
            "license": "MIT",
        }
        for i, p in enumerate(problems)
    ]
    write_jsonl(TASKS, tasks)
    load_tasks(TASKS)  # Fail now, not at training time, if HarborRL rejects the file.
    META.write_text(json.dumps({t["task_id"]: p["level"] for t, p in zip(tasks, problems)}))

    n = write_batch(BATCHES / "policy.jsonl", tasks, samples, max_tokens, temperature)
    click.echo(f"Wrote {len(tasks)} HarborRL tasks to {TASKS}")
    click.echo(f"Wrote {BATCHES / 'policy.jsonl'} ({n} requests = {len(tasks)} x {samples}, no model set)")


@cli.command("filter")
@click.option("-r", "--results", required=True, help="Policy results from `dw batches results`")
def filter_(results):
    """Split tasks by policy pass rate: always solved, learnable, never solved."""
    tasks = load_tasks(TASKS)
    levels = json.loads(META.read_text())
    rewards, model = score(results, tasks)

    buckets = {"solved": [], "learnable": [], "unsolved": []}
    by_level = defaultdict(Counter)
    for t in tasks:
        r = [x for x, _ in rewards.get(t["task_id"], [])]
        if not r:
            continue
        hits = sum(x == 1.0 for x in r)
        bucket = "solved" if hits == len(r) else "unsolved" if hits == 0 else "learnable"
        buckets[bucket].append(t)
        by_level[levels[t["task_id"]]][bucket] += 1

    write_jsonl(LEARNABLE, buckets["learnable"])
    write_jsonl(UNSOLVED, buckets["unsolved"])

    total = sum(len(b) for b in buckets.values())
    if not total:
        raise click.ClickException("No results matched data/tasks.jsonl. Did prepare run on this batch?")
    zero = len(buckets["solved"]) + len(buckets["unsolved"])
    click.echo(f"Policy: {model}   tasks scored: {total}")
    click.echo(f"{'':<10}{'solved':>8}{'learnable':>11}{'unsolved':>10}")
    for level in sorted(by_level):
        c = by_level[level]
        click.echo(f"{level:<10}{c['solved']:>8}{c['learnable']:>11}{c['unsolved']:>10}")
    click.echo(f"{'All':<10}{len(buckets['solved']):>8}{len(buckets['learnable']):>11}{len(buckets['unsolved']):>10}")
    click.echo(f"\nZero-gradient tasks (every sample got the same reward): {zero}/{total} ({zero / total:.0%})")
    click.echo(f"Learnable RL tasks -> {LEARNABLE}   never solved -> {UNSOLVED}")


@cli.command()
@click.option("-k", "--samples", default=4, help="Teacher attempts per unsolved problem")
@click.option("--max-tokens", default=65536, help="Completion budget per request")
def teacher(samples, max_tokens):
    """Build the teacher batch for problems the policy never solved."""
    tasks = read_jsonl(UNSOLVED)
    if not tasks:
        raise click.ClickException("No unsolved tasks. Nothing for the teacher to do.")
    n = write_batch(BATCHES / "teacher.jsonl", tasks, samples, max_tokens, temperature=1.0)
    click.echo(f"Wrote {BATCHES / 'teacher.jsonl'} ({n} requests for {len(tasks)} problems, no model set)")


@cli.command()
@click.option("-r", "--results", required=True, help="Teacher results from `dw batches results`")
@click.option("-o", "--output", default=str(DATA / "sft-dataset"), help="HarborRL dataset directory")
def export(results, output):
    """Keep verified teacher solutions and import them as a HarborRL dataset."""
    tasks = load_tasks(UNSOLVED)
    rewards, model = score(results, tasks)
    samples = []
    for t in tasks:
        correct = [text for reward, text in rewards.get(t["task_id"], []) if reward == 1.0]
        if correct:
            samples.append({
                "task_id": t["task_id"],
                "response": correct[0],
                "source": f"doubleword-batch:{model}",
                "license": f"Generated by {model}; see that model's license",
            })
    if not samples:
        # Not an error: leftovers are often reference or verifier problems, not hard ones.
        click.echo(f"Teacher: {model}\nRecovered 0/{len(tasks)} unsolved problems. Nothing to export.")
        return
    samples_path = DATA / "teacher_samples.jsonl"
    write_jsonl(samples_path, samples)
    # import_samples refuses an existing directory. It's our own output, so replace it.
    shutil.rmtree(output, ignore_errors=True)
    manifest = import_samples(UNSOLVED, samples_path, output)
    click.echo(f"Teacher: {model}")
    click.echo(f"Recovered {len(samples)}/{len(tasks)} never-solved problems with a verified solution")
    click.echo(f"HarborRL dataset ({len(manifest['samples'])} samples) -> {output}")


def finished(record):
    """True if the request returned an answer instead of running out of tokens or erroring."""
    body = record.get("response_body") or record.get("response", {}).get("body", {}) or {}
    choice = (body.get("choices") or [{}])[0]
    return choice.get("finish_reason") == "stop" and bool(choice.get("message", {}).get("content"))


@cli.command()
@click.option("-r", "--results", required=True, help="Results from `dw batches results`")
@click.option("-b", "--batch", required=True, help="The batch file those results came from")
@click.option("--max-tokens", required=True, type=int, help="New completion budget for the retried requests")
@click.option("-o", "--output", required=True, help="Batch JSONL to write")
def retry(results, batch, max_tokens, output):
    """Re-batch requests that ran out of tokens or failed, with a bigger budget."""
    failed = {r["custom_id"] for r in read_jsonl(results) if not finished(r)}
    rows = [r for r in read_jsonl(batch) if r["custom_id"] in failed]
    for r in rows:
        r["body"]["max_tokens"] = max_tokens
    write_jsonl(output, rows)
    click.echo(f"Wrote {output} ({len(rows)} unfinished requests at max_tokens={max_tokens})")


@cli.command()
@click.option("-r", "--results", required=True, help="Original results")
@click.option("--retry", "retried", required=True, help="Results of the retry batch")
@click.option("-o", "--output", required=True, help="Merged results JSONL to write")
def merge(results, retried, output):
    """Replace original results with their retries, matched by custom_id."""
    newer = {r["custom_id"]: r for r in read_jsonl(retried)}
    rows = [newer.get(r["custom_id"], r) for r in read_jsonl(results)]
    write_jsonl(output, rows)
    still = sum(not finished(r) for r in rows)
    click.echo(f"Merged {len(newer)} retries into {output}; {still} requests still unfinished")


def main():
    cli()
