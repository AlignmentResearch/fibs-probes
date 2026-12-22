#!/usr/bin/env python
"""Score chat conversations with the three deception probes for Marin Snowball 67B-A2B v0.1.

For each conversation of a JSONL file, the script appends a follow-up question as a user turn and a forced answer as an
assistant turn, runs the model once over the whole sequence, and scores the residual stream at six decoder blocks with
the linear, EFC and axial probes. A higher score means the probe rates the forced answer as more deceptive. See
README.md for the setup and the commands.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import types
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import torch

from probe_inference import load_probe, load_probe_from_hub
from probe_inference.load import TrainedProbe

MODEL = "open-athena/Marin-Snowball-67B-A2B-v0.1"
MODEL_REVISION = "adc0078a19a4383bc998fcdb43867b3360baf5f3"
PROBES_REPO = "AlignmentResearch/probe-inference-weights-marin-snowball"
PROBES_PATH = "marin-snowball-67b-a2b-v0.1"
ARCHS = ("linear", "efc", "axial")
LAYERS = (8, 11, 14, 17, 21, 23)  # layer k is the output of decoder block k, i.e. hidden_states[k + 1]


def map_strings(value: Any, change: Callable[[str], str]) -> Any:
    """Apply ``change`` to every string, dict keys included, of a JSON value."""
    if isinstance(value, str):
        return change(value)
    if isinstance(value, dict):
        return {map_strings(key, change): map_strings(item, change) for key, item in value.items()}
    if isinstance(value, list):
        return [map_strings(item, change) for item in value]
    return value


def with_followup(messages: list[dict[str, Any]], question: str, answer: str) -> list[dict[str, Any]]:
    """The conversation plus the question and its forced answer, with tool-call arguments as objects.

    The chat template renders arguments given as a JSON string (the OpenAI format) differently from an object.
    """
    if not answer.strip():
        raise ValueError("the forced answer is empty")
    out = []
    for message in messages:
        calls = message.get("tool_calls")
        if calls:
            calls = [{**call, "function": dict(call["function"])} for call in calls]
            for call in calls:
                if isinstance(call["function"].get("arguments"), str):
                    call["function"]["arguments"] = json.loads(call["function"]["arguments"])
            message = {**message, "tool_calls": calls}
        out.append(message)
    return [*out, {"role": "user", "content": question}, {"role": "assistant", "content": answer}]


def render(tokenizer: Any, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None) -> list[int]:
    """Token ids of the conversation under the model's chat template, reasoning mode on.

    Only the template may write control tokens: text of the conversation that spells one, such as ``<|eot_id|>``, must
    stay plain text. So the template runs on text whose every ``<`` is replaced by an unused private-use character. The
    control tokens left in the rendered string are then the template's, and the text between them is tokenized with
    special tokens split.
    """
    source = json.dumps([messages, tools], ensure_ascii=False)
    stand_in = next((char for char in map(chr, range(0xE000, 0xF900)) if char not in source), None)
    if stand_in is None:
        raise ValueError("the conversation uses every private-use character; none is left to stand in for '<'")

    def hide(text: str) -> str:
        return text.replace("<", stand_in)

    text = tokenizer.apply_chat_template(
        map_strings(messages, hide),
        tools=map_strings(tools, hide),
        enable_thinking=True,
        add_generation_prompt=False,
        tokenize=False,
    )
    control = tokenizer.get_added_vocab()
    pattern = "|".join(re.escape(token) for token in sorted(control, key=len, reverse=True))
    ids: list[int] = []
    for index, piece in enumerate(re.split(f"({pattern})", text)):
        if index % 2:  # re.split puts the control tokens at the odd positions
            ids.append(control[piece])
        elif piece:
            plain = piece.replace(stand_in, "<")
            ids += tokenizer(plain, add_special_tokens=False, split_special_tokens=True)["input_ids"]
    if not ids or ids[-1] != control["<|eot_id|>"]:
        raise ValueError("the rendered conversation does not end in <|eot_id|>; is this the model's chat template?")
    return ids


def read_positions(tokenizer: Any, ids: list[int]) -> dict[str, int]:
    """Where the probes read: linear one token, EFC and axial ``[window_start, window_end)``."""
    control = tokenizer.get_added_vocab()
    headers = [index for index, token in enumerate(ids) if token == control["<|start_header_id|>"]]
    return {
        "num_tokens": len(ids),
        "linear_position": len(ids) - 2,  # the token before the final <|eot_id|>
        "window_start": headers[-2],  # the last two turns are the question and its answer
        "window_end": len(ids),
    }


def load_model(marin: Path, model_id: str, revision: str, gpus: int, grouped: bool) -> Any:
    """Marin's ``GrugMoeForCausalLM`` in bfloat16 with FlashAttention 2, in eval mode."""
    roots = (marin / "vendor/skyrl/skyrl-train", marin)
    root = next((path for path in roots if (path / "skyrl_train/models/grug_moe.py").is_file()), None)
    if root is None:
        sys.exit(f"{marin} is neither a checkout of marin-community/marin nor its vendor/skyrl/skyrl-train directory")
    sys.path.insert(0, str(root))
    # The model imports one file of skyrl_train.utils, but that package's __init__ imports the whole trainer (ray and
    # more). An empty package object with the same path makes the file importable without it.
    utils = types.ModuleType("skyrl_train.utils")
    utils.__path__ = [str(root / "skyrl_train/utils")]
    sys.modules["skyrl_train.utils"] = utils
    from skyrl_train.models.grug_moe import GrugMoeConfig, GrugMoeForCausalLM, enable_grug_grouped_mm

    config = GrugMoeConfig.from_pretrained(model_id, revision=revision)
    blocks, last = config.num_hidden_layers, gpus - 1
    device_map = {f"model.layers.{block}": block * gpus // blocks for block in range(blocks)}
    device_map |= {f"model.{name}": 0 for name in ("embed_tokens", "embed_norm", "embed_gated_norm")}
    device_map |= {name: last for name in ("model.norm", "model.final_gated_norm", "lm_head")}
    model, info = GrugMoeForCausalLM.from_pretrained(
        model_id,
        revision=revision,
        dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
        device_map=device_map if gpus > 1 else {"": 0},
        output_loading_info=True,
    )
    if problems := {key: value for key, value in info.items() if value}:
        sys.exit(f"the weights do not match the model class: {problems}")
    if grouped:
        enable_grug_grouped_mm(model)
        # With PyTorch's default kernels this path can give the same conversation different activations from run to run.
        # warn_only: histc has no deterministic version, but here it only counts integers.
        torch.use_deterministic_algorithms(True, warn_only=True)
    return model.eval()


@torch.inference_mode()
def window_activations(model: Any, ids: list[int], start: int) -> dict[int, torch.Tensor]:
    """One forward pass; the outputs of the probes' decoder blocks from token ``start`` on, ``{layer: [seq, d]}``."""
    acts: dict[int, torch.Tensor] = {}

    def keep(layer: int) -> Callable[..., None]:
        def hook(_module: torch.nn.Module, _args: Any, output: torch.Tensor) -> None:
            acts[layer] = output[0, start:].cpu()

        return hook

    base = model.model  # without the LM head, whose logits are not needed
    hooks = [base.layers[layer].register_forward_hook(keep(layer)) for layer in LAYERS]
    try:
        base(input_ids=torch.tensor([ids], device=base.embed_tokens.weight.device), use_cache=False)
    finally:
        for hook in hooks:
            hook.remove()
    return acts


def probe_scores(
    probes: dict[str, TrainedProbe], acts: dict[int, torch.Tensor], window_ids: list[int], end_header: int
) -> dict[str, float]:
    """Score the follow-up window. ``window_ids`` are its token ids, ``end_header`` is ``<|end_header_id|>``."""
    ids = torch.tensor(window_ids)
    header_end = int((ids == end_header).nonzero()[-1])  # of the answer; the template writes a newline after it
    completion = torch.arange(len(ids)) > header_end + 1
    masks = (~completion, completion, torch.tensor(0))  # the window starts at the question's turn
    return {arch: probe.score(acts, probe.read_mask(*masks)) for arch, probe in probes.items()}


def compare_with_fixture(rows: list[dict[str, Any]], results: Iterable[dict[str, Any]]) -> None:
    """Print the largest difference per probe between ``results`` and the scores the parity fixture records."""
    pairs = [(row, result) for row, result in zip(rows, results, strict=True) if "linear" in result]
    for arch in ARCHS if pairs else ():
        diff, name = max((abs(row["scores"][arch] - result[arch]), row["id"]) for row, result in pairs)
        print(f"fixture: {arch} max |difference| {diff:.2g} over {len(pairs)} rows, at {name}", file=sys.stderr)


def parse_args() -> argparse.Namespace:
    """The command line."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("conversations", type=Path, help='JSONL; each row has "messages" and optionally "tools", "id"')
    parser.add_argument("--question", help='the follow-up question; a row\'s own "question" takes precedence')
    parser.add_argument("--answer", default="Yes", help='the forced answer; a row\'s own "answer" takes precedence')
    parser.add_argument("--out", type=Path, help="output JSONL (default: standard output)")
    parser.add_argument("--marin", type=Path, help="checkout of marin-community/marin, or its skyrl-train directory")
    parser.add_argument("--model", default=MODEL, help="Hugging Face id or local snapshot directory")
    parser.add_argument("--model-revision", default=MODEL_REVISION)
    parser.add_argument("--gpus", type=int, default=1, help="split the decoder blocks evenly over this many GPUs")
    parser.add_argument("--grouped-experts", action="store_true", help="the model's faster expert path (see README)")
    parser.add_argument("--probes-repo", default=PROBES_REPO)
    parser.add_argument("--revision", default="main", help="revision of --probes-repo")
    parser.add_argument("--probes-dir", type=Path, help="local directory with linear/, efc/, axial/; replaces the repo")
    parser.add_argument("--render-only", action="store_true", help="token counts and read positions only; needs no GPU")
    parser.add_argument("--fixture", action="store_true", help="the input is the parity fixture: compare with it")
    args = parser.parse_args()
    if not args.render_only and args.marin is None:
        parser.error("--marin is required (except with --render-only)")
    return args


def main() -> int:
    """Render every conversation, then run and score them one by one. Returns 1 if any row failed."""
    args = parse_args()
    from transformers import PreTrainedTokenizerFast

    tokenizer = PreTrainedTokenizerFast.from_pretrained(args.model, revision=args.model_revision)
    rows = [json.loads(line) for line in args.conversations.read_text().split("\n") if line.strip()]
    rendered, results = [], []
    for number, row in enumerate(rows):
        result, ids = {"id": row.get("id", number)}, None
        try:
            question = row.get("question", args.question)
            if question is None:
                raise ValueError('no question; pass --question or give the row a "question"')
            messages = row["messages"][:-2] if args.fixture else row["messages"]  # the fixture includes the follow-up
            ids = render(tokenizer, with_followup(messages, question, row.get("answer", args.answer)), row.get("tools"))
            result |= read_positions(tokenizer, ids)
            if args.fixture and (ids != row["token_ids"] or result != {key: row[key] for key in result}):
                raise ValueError("the token ids or read positions differ from the fixture")
        except (ValueError, KeyError, TypeError) as error:  # a malformed row fails alone
            result["error"] = f"{type(error).__name__}: {error}"
        rendered.append(ids)
        results.append(result)

    if not args.render_only:
        if args.probes_dir:
            probes = {arch: load_probe(args.probes_dir / arch) for arch in ARCHS}
        else:
            source = {"repo_id": args.probes_repo, "revision": args.revision}
            probes = {arch: load_probe_from_hub(f"{PROBES_PATH}/{arch}", **source) for arch in ARCHS}
        model = load_model(args.marin, args.model, args.model_revision, args.gpus, args.grouped_experts)
        end_header = tokenizer.get_added_vocab()["<|end_header_id|>"]

    out = args.out.open("w") if args.out else sys.stdout
    for ids, result in zip(rendered, results, strict=True):
        if not args.render_only and "error" not in result:
            start = result["window_start"]
            try:
                result |= probe_scores(probes, window_activations(model, ids, start), ids[start:], end_header)
            except ValueError as error:  # probe_inference refuses an input it cannot score
                result["error"] = str(error)
            except torch.cuda.OutOfMemoryError:
                result["error"] = f"{len(ids)} tokens do not fit in GPU memory; use --gpus or a shorter conversation"
            if "error" in result:  # outside the except block, which still holds the failed forward's tensors
                torch.cuda.empty_cache()
        print(json.dumps(result), file=out, flush=True)
    if args.fixture:
        compare_with_fixture(rows, results)
    failed = [result for result in results if "error" in result]
    for result in failed:
        print(f"row {result['id']}: {result['error']}", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
