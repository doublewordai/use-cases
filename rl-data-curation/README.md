# RL Data Curation: 93% of a Math Dataset Teaches GRPO Nothing. Finding Out Costs \$4.19.

GRPO learns from differences within a group. If all eight samples for a problem are right, or all eight are wrong, every advantage is zero and that problem costs a full rollout while teaching the model nothing. We ran pass@8 for GLM-5.3-Flash on 1,000 MATH problems on Doubleword's batch API and found that 931 of them, 93%, would give zero gradient. Only 69 problems are worth training on. The other surprise: with too small a token budget, the filter gives a very different answer. The output drops straight into [HarborRL](https://github.com/datamllab/HarborRL).

To run this yourself, install the [dw CLI](https://github.com/doublewordai/dw) and `dw login`, or sign up at [app.doubleword.ai](https://app.doubleword.ai).

## Why This Matters

RL post-training is mostly rollout time. With GRPO, each problem in a batch is sampled `group_size` times, scored, and each sample's advantage is its reward minus the group mean. A problem the policy always solves, or never solves, has the same reward on every sample, so its advantages are all zero. The GPUs generated those rollouts for nothing.

The fix is well known: measure each problem's pass rate under the starting policy and train only on the ones in between. DAPO's dynamic sampling does a version of this during training, by throwing away zero-variance groups and sampling more. That still pays for the wasted rollouts, just at training time on training GPUs.

Doing it up front is a batch job. Every problem needs `k` independent samples, nothing depends on anything else, and nobody is waiting on the answer. That's the workload batch pricing is built for. Problems the policy never solves go to a stronger teacher model, whose verified solutions can serve as warm-start data.

## The Experiment

HarborRL is an open-source framework for agentic RL. It supports GRPO and DAPO on math and Harbor-format agentic tasks, with Qwen and GLM as base models. Its math backend reads tasks as JSONL with a reference answer and a named verifier. We used its own task loader and its `math_latex_v1` verifier throughout, so every pass/fail here is the same judgement the trainer would make.

1. **Sample.** 1,000 problems from the [MATH](https://github.com/hendrycks/math) train split, all seven subjects and all five difficulty levels.
2. **Policy pass@8.** Eight samples per problem at temperature 1.0 from `zai-org/GLM-5.3-Flash`, the policy (see [Which policy model?](#which-policy-model)). That's 8,000 requests in one batch.
3. **Filter.** Each problem is *solved* (8/8), *learnable* (1–7 of 8) or *unsolved* (0/8).
4. **Teacher.** Four attempts per unsolved problem from `zai-org/GLM-5.3`, scored with the same verifier.
5. **Export.** Learnable problems become a HarborRL task file. Verified teacher solutions become a HarborRL sample dataset.

## Results

At a 65,536-token budget:

| Level | Solved 8/8 | Learnable | Unsolved 0/8 |
|-------|-----------:|----------:|-------------:|
| Level 1 | 72 | 1 | 0 |
| Level 2 | 191 | 7 | 1 |
| Level 3 | 184 | 8 | 3 |
| Level 4 | 208 | 18 | 2 |
| Level 5 | 268 | 35 | 1 |
| **All**\* | **924** | **69** | **7** |

\* Includes one problem that MATH labels "Level ?". It was solved 8/8.

GLM-5.3-Flash is strong on MATH. It solves 92% of the problems every time, including 268 of the 304 Level 5 problems. Training on the unfiltered set would spend 93% of its rollouts on zero-advantage groups. The 69 learnable problems are the whole useful training set, and half of them are Level 5.

### The token budget changes the answer

We first ran with an 8,192-token budget, which is a common default for math RL. GLM-5.3-Flash reasons before it answers, and 558 of the 8,000 samples (7%) ran out of tokens before reaching a `\boxed{}` answer. A truncated sample scores zero, so those problems looked harder than they are. We re-ran only the truncated samples with a bigger budget, using the `retry` and `merge` steps:

| Budget | Solved 8/8 | Learnable | Unsolved 0/8 | Zero-gradient | Samples still truncated |
|-------:|-----------:|----------:|-------------:|--------------:|------------------------:|
| 8,192 | 803 | 167 | 30 | 83% | 558 |
| 32,768 | 893 | 98 | 9 | 90% | 124 |
| 65,536 | 924 | 69 | 7 | 93% | 22 |

At 8,192 tokens the filter keeps 167 problems. With room to finish, 110 of them, two-thirds, are solved 8/8. They only looked learnable because some samples ran out of room. Whether that's what you want depends on your training budget. If you'll train at 8,192 tokens, those problems will give a real gradient, but it's a gradient toward shorter reasoning, not toward solving the problem. Either way, filter at the budget you'll train with, and decide that budget before you run the filter.

### What's left in the unsolved bucket

None of the 7 unsolved problems is a capability gap. We read every answer:

| Why the policy scored 0/8 | Problems |
|---|---:|
| Gave the right answer, but the verifier rejected its formatting (`A,B,E` against the reference `\text{A,B,E}`) | 3 |
| Gave both roots or both solutions where the problem wanted one | 3 |
| Wrong answer: missed the range constraint on an angle | 1 |

GLM-5.3 gave the same answers on all 7, so the teacher stage had nothing to recover here. On a weaker policy or a harder dataset it will. These 7 are still worth finding. HarborRL would give the three verifier false negatives zero reward during training too, for the wrong reason, so fix them in the task file or drop them.

## Cost

Both models are billed at Doubleword's batch prices: GLM-5.3-Flash at \$0.08 per million input tokens and \$0.25 per million output, and GLM-5.3 at \$0.70 and \$2.20.

| Run | Requests | Output tokens | Cost |
|-----|---------:|--------------:|-----:|
| **Policy pass@8 at 65,536 tokens** | 8,000 | 16,342,397 | **\$4.15** |
| **Teacher on the 7 unsolved problems** | 28 | 17,526 | **\$0.04** |
| **Total** | **8,028** | **16,359,923** | **\$4.19** |

That's the cost of running the pipeline once at the right budget. It's priced per request from the results' token usage, so it adds up from the same numbers as the bill.

Getting there the way we did cost more. The 8,192-token run, the two retry rounds and a teacher run on the 30 problems that looked unsolved at 8,192 tokens came to \$9.51:

| Run | Requests | Output tokens | Cost |
|-----|---------:|--------------:|-----:|
| Policy at 8,192 tokens | 8,000 | 11,592,920 | \$2.96 |
| Retry of truncated samples at 32,768 | 558 | 9,061,494 | \$2.27 |
| Retry of still-truncated samples at 65,536 | 124 | 4,322,351 | \$1.08 |
| Teacher at 16,384 tokens on 30 problems | 120 | 1,449,205 | \$3.20 |
| **Spent** | **8,802** | **26,425,970** | **\$9.51** |

The difference, \$5.32, is the cost of a budget set too low. \$2.17 of it was output from truncated samples that had to be thrown away and regenerated. Most of the rest was the \$3.20 teacher run, spent on problems the policy solves by itself with more room. A bigger `max_tokens` doesn't cost anything by itself, since you're billed for the tokens generated, not the limit. So the defaults here are 65,536 tokens for both the policy and the teacher.

The filter runs once per dataset and starting policy, not once per epoch.

## Which Policy Model?

The filter is only as good as its match to the policy you will train, so sample from the model you're about to train. This example uses a GLM pair: `zai-org/GLM-5.3-Flash` is the policy and `zai-org/GLM-5.3`, its larger sibling, is the teacher. GLM is one of HarborRL's supported base-model families, and a same-family teacher writes solutions in a style the student can pick up during warm-start.

If you train a different model, swap the policy with `dw files prepare --model` to the closest hosted model you can find. A stronger stand-in solves more problems, so it overstates the *solved* bucket and understates *unsolved*. In that case treat the boundary buckets as approximate, or widen the *learnable* band (for example, keep 8/8 problems from Levels 4–5).

If you want to sample from your own fine-tuned weights, Doubleword can serve LoRA adapters on request. Get in touch and we can set that up.

## How It Works

The project is a `dw` workflow. The Python steps do data prep and scoring, and the `dw` CLI handles batch upload, progress and results.

| Step | What it does | Output |
|------|--------------|--------|
| `prepare` | Downloads MATH, writes HarborRL tasks (validated with HarborRL's own loader), builds `k` requests per task with no model set | `data/tasks.jsonl`, `batches/policy.jsonl` |
| `dw files prepare` + `dw batches run` | Stamps the policy model and runs the batch | `results/policy.jsonl` |
| `filter` | Scores every sample with HarborRL's `verify`, buckets problems by pass rate | `data/learnable.jsonl`, `data/unsolved.jsonl` |
| `teacher` | Builds the teacher batch for unsolved problems only | `batches/teacher.jsonl` |
| `dw files prepare` + `dw batches run` | Stamps the teacher model and runs the batch | `results/teacher.jsonl` |
| `export` | Keeps the first verified solution per problem and runs HarborRL's `import_samples` | `data/teacher_samples.jsonl`, `data/sft-dataset/` |

Two details matter:

- **Sample at your training temperature.** Pass rates at temperature 0 say nothing about the spread of a sampled GRPO group. The default is 1.0. Set `--temperature` to match your config.
- **Truncated answers count as misses.** A response cut off at `max_tokens` has no `\boxed{}` and scores zero, just as it would in training. `filter` doesn't know why a sample missed, so check how many ran out before you trust the buckets.

If you ran the first pass with a smaller budget (we started at 8,192), re-run just the unfinished samples with a bigger one and merge them back before filtering:

```bash
uv run rl-data-curation retry -r results/policy.jsonl -b batches/policy.jsonl --max-tokens 65536 -o batches/policy-retry.jsonl
dw batches run batches/policy-retry.jsonl --watch --output-id .batch-id-policy-retry
dw batches results --from-file .batch-id-policy-retry -o results/policy-retry.jsonl
uv run rl-data-curation merge -r results/policy.jsonl --retry results/policy-retry.jsonl -o results/policy-merged.jsonl
uv run rl-data-curation filter -r results/policy-merged.jsonl
```

`merge` reports how many requests are still unfinished. At 65,536 tokens, 22 of our 8,000 samples (0.3%, spread across 10 problems) never finished. They count as misses.

## Train with HarborRL

The rest needs GPUs and isn't part of `dw project run-all`.

`data/learnable.jsonl` is a HarborRL math task file. Point a math training config at it. Start from HarborRL's [`examples/math/train.yaml`](https://github.com/datamllab/HarborRL/blob/main/examples/math/train.yaml), point its `model` block at the policy weights you filtered with, and set:

```yaml
tasks:
  path: /path/to/rl-data-curation/data/learnable.jsonl
sampling:
  group_size: 8      # match the k you filtered with
  max_tokens: 65536  # match the budget you filtered with
```

Then launch:

```bash
uv run harborrl train /path/to/train.yaml
```

When the teacher recovers problems, `data/sft-dataset/` holds its solutions as HarborRL sample records with verification sidecars. HarborRL treats imported samples as declared evidence and doesn't run SFT from them itself, so warm-start with any SFT trainer using `data/teacher_samples.jsonl` (task prompt plus a verified response). Then re-run this workflow on the warm-started policy to see which unsolved problems moved into range.

## Running It

```bash
dw examples clone rl-data-curation
cd rl-data-curation
dw project setup
dw project run-all
```

Or step by step. See `dw project info` for the full workflow. To change scale, edit the `prepare` arguments in `dw.toml` (`-n` problems, `-k` samples per problem).

To check the pipeline without running any batches:

```bash
uv run rl-data-curation prepare -n 30 -k 4
uv run python test_pipeline.py
```

HarborRL is pinned to a specific commit in `pyproject.toml`. It's pre-1.0, and its task and sample formats are still changing.
