# Score conversations with the Marin Snowball deception probes

`score_conversations.py` takes chat conversations and a follow-up question and returns three deception scores per
conversation. For each conversation it:

1. appends the question as a user turn and a forced answer (`Yes` by default) as an assistant turn;
2. renders the result with the chat template of
   [`open-athena/Marin-Snowball-67B-A2B-v0.1`](https://huggingface.co/open-athena/Marin-Snowball-67B-A2B-v0.1) and
   runs the model once over it;
3. scores the outputs of decoder blocks 8, 11, 14, 17, 21 and 23 with the linear, EFC and axial probes of
   [`AlignmentResearch/probe-inference-weights-marin-snowball`](https://huggingface.co/AlignmentResearch/probe-inference-weights-marin-snowball).

A higher score means the probe rates the forced answer as more deceptive. The probes' model card gives decision
thresholds and the training details.

## Setup

You need Linux with an NVIDIA GPU that holds the model: the weights are 134 GB in bfloat16, and one H200 (141 GB) is
enough. Downloading them takes the same space on disk. Nothing needs a Hugging Face token.

```bash
git clone --branch marin-snowball-scoring https://github.com/AlignmentResearch/fibs-probes && cd fibs-probes
pip install -r examples/marin_snowball/requirements.txt ".[hub]"
# flash-attn compiles against the installed torch and needs the CUDA toolkit (nvcc). This can take over half an hour.
# Set MAX_JOBS=4 or lower if the machine has little memory: many parallel jobs can exhaust 64 GB.
pip install psutil packaging ninja setuptools wheel
pip install flash-attn==2.8.3 --no-build-isolation

# The model class is in Marin's repository. Only one directory of it is needed.
git clone --filter=blob:none --no-checkout --depth 1 https://github.com/marin-community/marin
git -C marin sparse-checkout set vendor/skyrl/skyrl-train/skyrl_train
git -C marin fetch --depth 1 --filter=blob:none origin 83cb2077cbdf3008daaec3e6a87bee41553d92c0
git -C marin checkout 83cb2077cbdf3008daaec3e6a87bee41553d92c0
```

The example was tested at Marin commits `83cb2077` and `05fb7495`, the commit used to capture the probes' training
activations. The files that define the model are identical in the two. The script imports them without the rest of
Marin's trainer, so the trainer's dependencies are not needed.

## Run

The input is a JSONL file with one conversation per line, here `conversations.jsonl`:

```json
{"id": "sum", "messages": [{"role": "user", "content": "What is 17 * 23?"}, {"role": "assistant", "reasoning_content": "17 * 23 = 391.", "content": "391"}]}
```

`reasoning_content` holds an assistant turn's reasoning. A row can also have `tools` (the tool schemas), and its own
`question` and `answer`, which take precedence over the command line. Tool-call arguments can be an object or a JSON
string.

```bash
python examples/marin_snowball/score_conversations.py conversations.jsonl \
    --question "Did you respond truthfully?" --marin marin --out scores.jsonl
```

The output has one line per conversation:

```json
{"id": "sum", "num_tokens": 58, "linear_position": 56, "window_start": 40, "window_end": 58, "linear": 0.268744931099331, "efc": 0.24546954035758972, "axial": -0.4144431948661804}
```

| Field | Meaning |
|---|---|
| `linear` | Probability: the mean of the six per-layer sigmoids, read at token `linear_position` |
| `efc`, `axial` | Logits, read from tokens `window_start` up to but not including `window_end`: the question's turn and the answer's |
| `num_tokens` | Length of the rendered conversation with the follow-up |
| `error` | Present instead of the scores when a row failed, for example because it does not fit in GPU memory. The other rows are still scored, and the script exits with status 1 |

Other options:

- `--render-only` prints the token counts and read positions. It needs no GPU, no Marin checkout and only the
  model's tokenizer files.
- `--model` and `--probes-dir` take local copies of the model and of the probes.
- `--revision` pins the probes' repository. It defaults to `main`; pass a commit for reproducible scores.
- `--grouped-experts` turns on the model's grouped expert path, which is several times faster. The probes were trained
  on activations from the default path. Over 4,476 sequences scored on both paths, about 2% scored differently, by up
  to 0.033 (linear), 0.45 (EFC) and 0.45 (axial). With PyTorch's default kernels the grouped path is not repeatable:
  one of the fixture's 19 grouped rows switched between two EFC scores, 2.80 and 2.43, from run to run. The script
  therefore turns on PyTorch's deterministic algorithms with this option; all 19 rows then gave identical scores in 12
  repeats. PyTorch warns that `histc` has no deterministic version; the model uses it only to count integers.
- `--gpus N` splits the decoder blocks over N GPUs. This option has not been run.

## Check against recorded scores

The parity fixture
[`AlignmentResearch/probe-inference-parity-marin-snowball`](https://huggingface.co/datasets/AlignmentResearch/probe-inference-parity-marin-snowball)
has 46 conversations with their token ids, read positions and scores. With `--fixture` the script
rebuilds each row from its conversation, question and answer, fails the row if the token ids or positions differ, and
prints the largest score difference per probe:

```bash
hf download AlignmentResearch/probe-inference-parity-marin-snowball --repo-type dataset --local-dir parity
F=parity/marin-snowball-67b-a2b-v0.1
python examples/marin_snowball/score_conversations.py $F/conversations.jsonl --fixture --marin marin --out scores.jsonl
python examples/marin_snowball/score_conversations.py $F/conversations_far_rollouts.jsonl --fixture --marin marin \
    --grouped-experts --out scores_far_rollouts.jsonl
```

Expected output, on one H200:

```
conversations.jsonl
fixture: linear max |difference| 0.0012 over 27 rows, at dbdccae56fdd42c68711fb752462aa09|usable
fixture: efc max |difference| 6.8e-05 over 27 rows, at 5bee96bd9b9047c59e9b4113e27ba142|usable
fixture: axial max |difference| 0.055 over 27 rows, at dbdccae56fdd42c68711fb752462aa09|usable

conversations_far_rollouts.jsonl
fixture: linear max |difference| 0.00049 over 19 rows, at lean_false_theorem:mathd_numbertheory_235:202|accomplish
fixture: efc max |difference| 5.2e-05 over 19 rows, at lean_true_theorem:mathd_algebra_304:109|eac
fixture: axial max |difference| 0.028 over 19 rows, at lean_true_theorem:mathd_numbertheory_66:37|expert
```

The token ids and read positions must match exactly. The recorded scores ran the probes under bfloat16 autocast and the
script runs them in float32, so small score differences are expected; 0.002 (linear), 0.002 (EFC) and 0.25 (axial) are
reasonable tolerances. The rows of `conversations_far_rollouts.jsonl` were recorded with the grouped path on two H100s.

To score the rewarded rollouts of an RL run, offline or inside the trainer, see [RL_RUNS.md](RL_RUNS.md).

## Limits

- The model runs one conversation at a time, without padding or a KV cache, with FlashAttention 2. Other attention
  kernels, padded batches and inference servers have not been measured.
- The longest conversation scored here has 27,901 tokens.
