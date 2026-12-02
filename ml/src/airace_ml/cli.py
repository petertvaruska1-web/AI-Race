"""``airace-ml``: train, talk to, measure and benchmark models on the local machine.

    airace-ml train --config FILE --out DIR [--parent DIR] [--resume]
    airace-ml chat --model DIR [--temperature F] [--max-tokens N]
    airace-ml bench --model DIR [--out FILE] [--no-creativity] [--max-items N]
    airace-ml fingerprint --model DIR [--k N] [--seed N]
    airace-ml build-novelty-index
    airace-ml build-judge [--budget-tokens N]
    airace-ml build-rivals [--out DIR] [--quick]
    airace-ml gate --out DIR [--seeds 1,2,3] [--cpu-speed] [--quick]
    airace-ml scorecard --out DIR [--yardstick-root DIR] [--recipes first,small,...] [--baseline FILE]
        [--timing]

Every command also takes ``--data-root PATH`` (default: ``AIRACE_DATA`` or ``<repo>/data``) and
``--device {cpu,cuda,mps}`` (default: the GPU when there is one, an NVIDIA card's or an Apple
chip's). ``build-judge``, ``bench`` and
``chat`` say which device they use before they start. ``build-judge`` and a full ``gate`` take
days on the CPU, so they refuse to fall back to it when there is no usable GPU (exit 2) unless
``--device cpu`` or ``AIRACE_DEVICE=cpu`` asks for it; ``gate --quick`` may use the CPU.

Exit codes: 0 on success; 2 when the request or the state of the files it names is wrong (a bad
option, a malformed or invalid config, a missing, damaged or unwritable model, tokenizer, data,
index, judge or output path, an unfinished run that would be overwritten, a command that is not
available yet); 1 when a run fails for a reason that is not the user's input (the judge's training
went unstable, the disk filled up); 130 when the user interrupts a run. Each of those prints one
``error: ...`` line on stderr and never a traceback; anything unexpected is a bug and propagates.
A training run that goes unstable and stops early still saved its last good weights, so it exits 0
and says so. ``gate`` exits 0 when every criterion passed and 1 when any failed (its summary says
which; that is a verdict, not an error). ``scorecard`` exits 1 when a measure is worse than the
``--baseline`` by more than its tolerance (a verdict too).

``main`` returns the exit code and never calls ``sys.exit`` (argparse's own exits are turned into
return values), so it can be driven from tests and from other tools.

Output is always UTF-8 and never fails on a character the console cannot show: a model that has
barely trained emits arbitrary bytes, and the Windows console defaults to a code page that cannot
print most of Unicode.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

import torch
from safetensors import SafetensorError

import airace_ml.evals.judge as judge_module
from airace_ml.awake import stay_awake
from airace_ml.catalog import write_catalog
from airace_ml.console import use_utf8_output as _use_utf8_output
from airace_ml.data.identity import data_identity
from airace_ml.data.sampler import MixtureError
from airace_ml.device import mps_available, pick_device
from airace_ml.evals.judge import Judge, JudgeBuildError, build_judge, check_judge_provenance
from airace_ml.evals.novelty import NoveltyIndex, build_novelty_index, check_index_provenance
from airace_ml.evals.scoring import BenchReport
from airace_ml.evals.suite import CATEGORIES, run_benchmarks
from airace_ml.experiments.gate import GateOutcome, GateSetupError, run_gate
from airace_ml.experiments.report import write_gate_report
from airace_ml.experiments.scorecard import RECIPES, ScorecardSetupError, run_scorecard
from airace_ml.experiments.scorecard_report import compare, notes, unlike, write_reports
from airace_ml.infer.lm import TorchLM
from airace_ml.model.checkpoint import META_NAME, WEIGHTS_NAME, load_checkpoint
from airace_ml.paths import (
    data_root,
    judge_dir,
    novelty_path,
    rivals_dir,
    tokenizer_path,
    yardstick_root,
)
from airace_ml.personality.fingerprint import TRAITS, measure_fingerprint
from airace_ml.rivals.build import PackFolderError, build_rival_pack, check_pack_folder
from airace_ml.tokenizer import Role, Tok
from airace_ml.train.config import TrainRunConfig
from airace_ml.train.events import (
    Done,
    HeldoutEval,
    Instability,
    Progress,
    Sample,
    TrainEvent,
    json_safe,
)
from airace_ml.train.trainer import (
    CHECKPOINT_EVERY,
    RESULT_NAME,
    TrainResult,
    can_resume,
    has_resume_state,
    train_run,
)

EXIT_OK = 0
DEFAULT_WORKER_SERVER = "ws://localhost:8787/worker"
EXIT_FAILED = 1
EXIT_USAGE = 2
EXIT_INTERRUPTED = 130

DEFAULT_TEMPERATURE = 0.8
DEFAULT_MAX_TOKENS = 96
CHAT_COMMANDS = ("/reset", "/raw", "/quit")
_COMMAND_LIKE = re.compile(r"/[A-Za-z]+")  # looks like a chat command, so a typo is not chatted
GATE_SEEDS = (1, 2, 3)
# Everything that can be wrong with a file someone else wrote or that a crash left half-saved.
_DAMAGED = (OSError, ValueError, KeyError, TypeError, EOFError, SafetensorError)
# Loading a checkpoint adds one more: torch's RuntimeError when meta.json's shape does not match
# the weights. Catch this only around the load itself, never around a whole run.
_CHECKPOINT_DAMAGED = (*_DAMAGED, RuntimeError)

BUILD_DATA_HINT = "airace-content build --scale full"


class _UsageError(Exception):
    """The request is wrong: reported as ``error: ...``, exit code 2."""


class _RunFailed(Exception):
    """The request was fine but the run failed: reported as ``error: ...``, exit code 1."""


class _Interrupted(Exception):
    """The user stopped a run (Ctrl-C); ``hint`` says what to do next. Exit code 130."""

    def __init__(self, hint: str) -> None:
        super().__init__(hint)
        self.hint = hint


class _Exit(Exception):
    """argparse wanted to exit (``--help``): carried to ``main`` as a return value."""

    def __init__(self, status: int) -> None:
        super().__init__(status)
        self.status = status


class _Parser(argparse.ArgumentParser):
    """An argparse parser that reports instead of exiting, so ``main`` can return the code."""

    def error(self, message: str):
        raise _UsageError(f"{message} (run '{self.prog} --help' to see the options)")

    def exit(self, status: int = 0, message: str | None = None):
        if message:
            self._print_message(message, sys.stderr)
        raise _Exit(status)


# -- argument types -------------------------------------------------------------------------------


def _whole_number(minimum: int):
    """An argparse type: a whole number that is at least ``minimum``."""

    def parse(text: str) -> int:
        try:
            value = int(text)
        except ValueError:
            value = minimum - 1
        if value < minimum:
            raise argparse.ArgumentTypeError(f"{text!r} is not a whole number of {minimum} or more")
        return value

    return parse


def _temperature(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        value = math.nan
    if not math.isfinite(value) or value < 0:
        raise argparse.ArgumentTypeError(f"{text!r} is not a number of 0 or more")
    return value


_SEED_LIST = re.compile(r"[0-9]+(?:,[0-9]+)*")


def _seeds(text: str) -> tuple[int, ...]:
    """An argparse type: different whole numbers of 1 or more, separated by commas only."""
    seeds = tuple(int(part) for part in text.split(",")) if _SEED_LIST.fullmatch(text) else ()
    if not seeds or min(seeds) < 1:
        raise argparse.ArgumentTypeError(
            f"{text!r} is not a comma-separated list of whole numbers of 1 or more, like 1,2,3"
        )
    if len(set(seeds)) != len(seeds):
        raise argparse.ArgumentTypeError(
            f"{text!r} repeats a seed; give each seed once, like 1,2,3"
        )
    return seeds


def _recipes(text: str) -> tuple[str, ...]:
    """An argparse type: different scorecard recipes, separated by commas only."""
    names = tuple(text.split(",")) if text else ()
    if not names or any(n not in RECIPES for n in names) or len(set(names)) != len(names):
        raise argparse.ArgumentTypeError(
            f"{text!r} is not a comma-separated list of different recipes from {','.join(RECIPES)}"
        )
    return names


def _parser() -> argparse.ArgumentParser:
    parser = _Parser(
        prog="airace-ml", description="Train, talk to, measure and benchmark AI Race models."
    )
    commands = parser.add_subparsers(dest="command", required=True, metavar="command")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--data-root",
        type=Path,
        metavar="PATH",
        help="folder holding the built training data (default: AIRACE_DATA or <repo>/data)",
    )
    common.add_argument(
        "--device",
        choices=("cpu", "cuda", "mps", "auto"),
        help="where to compute (default and auto: the GPU when there is one, an NVIDIA card "
        "(cuda) or an Apple chip's (mps); build-judge and the full gate then need --device cpu "
        "to run on the CPU)",
    )

    def add(name: str, run, help: str, hint: str = "") -> argparse.ArgumentParser:
        sub = commands.add_parser(name, parents=[common], help=help, description=help)
        sub.set_defaults(run=run, interrupt_hint=hint)
        return sub

    train = add("train", _cmd_train, "train a model from a run config")
    train.add_argument("--config", type=Path, required=True, help="the run config (JSON file)")
    train.add_argument("--out", type=Path, required=True, help="folder to save the model in")
    train.add_argument("--parent", type=Path, help="folder of the model to continue from")
    train.add_argument(
        "--resume", action="store_true", help="continue an interrupted run of this config"
    )

    chat = add("chat", _cmd_chat, "talk to a trained model")
    chat.add_argument("--model", type=Path, required=True, help="folder of the trained model")
    chat.add_argument(
        "--temperature",
        type=_temperature,
        default=DEFAULT_TEMPERATURE,
        help=f"0 is always the likeliest word, higher is looser (default {DEFAULT_TEMPERATURE})",
    )
    chat.add_argument(
        "--max-tokens",
        type=_whole_number(1),
        default=DEFAULT_MAX_TOKENS,
        help=f"longest reply, in tokens (default {DEFAULT_MAX_TOKENS})",
    )

    bench = add("bench", _cmd_bench, "score a trained model on the benchmark suite")
    bench.add_argument("--model", type=Path, required=True, help="folder of the trained model")
    bench.add_argument("--out", type=Path, help="write the full report here (JSON)")
    bench.add_argument(
        "--no-creativity",
        action="store_true",
        help="skip the creativity category (it needs the judge and the novelty index)",
    )
    bench.add_argument(
        "--max-items",
        type=_whole_number(1),
        metavar="N",
        help="score at most N items per category (a quick, rough look)",
    )

    fingerprint = add("fingerprint", _cmd_fingerprint, "measure a trained model's personality")
    fingerprint.add_argument(
        "--model", type=Path, required=True, help="folder of the trained model"
    )
    fingerprint.add_argument(
        "--k", type=_whole_number(1), default=3, help="replies per question (default 3)"
    )
    fingerprint.add_argument(
        "--seed", type=_whole_number(0), default=0, help="random seed (default 0)"
    )

    add(
        "build-novelty-index",
        _cmd_build_novelty_index,
        "index the training text, so creativity can tell new writing from copied writing",
    )

    judge = add(
        "build-judge",
        _cmd_build_judge,
        "train the reference judge that creativity is scored against",
        f"Run the same command again: it carries on from the last saved point if there was one "
        f"(progress is saved every {CHECKPOINT_EVERY} steps), and starts over if not.",
    )
    judge.add_argument(
        "--budget-tokens",
        type=_whole_number(1),
        metavar="N",
        help="train on N tokens instead of the full recipe (for a quick test: bench and the gate "
        "do not accept such a judge)",
    )

    rivals = add(
        "build-rivals",
        _cmd_build_rivals,
        "train, measure and pre-answer the rival AIs the game's rivals sell (about 75-90 minutes "
        "on an RTX 3050)",
        "Run the same command again: finished versions are reused and an unfinished one carries "
        "on from its last saved point.",
    )
    rivals.add_argument(
        "--out", type=Path, help="where to write the pack (default: <data root>/rivals/v3)"
    )
    rivals.add_argument(
        "--quick",
        action="store_true",
        help="tiny rivals in minutes, for checking the setup (the game warns about such a pack)",
    )

    gate = add(
        "gate",
        _cmd_gate,
        "run the feasibility gate",
        f"Run the same command again: finished runs are reused, and an unfinished one carries on "
        f"from its last saved point (progress is saved every {CHECKPOINT_EVERY} steps).",
    )
    gate.add_argument(
        "--out",
        type=Path,
        required=True,
        help="folder for the gate's results; a quick run, a run on another device and a run "
        "with other seeds each need a folder of their own",
    )
    gate.add_argument(
        "--seeds",
        type=_seeds,
        default=GATE_SEEDS,
        help="comma-separated seeds, one run each (default 1,2,3)",
    )
    gate.add_argument("--cpu-speed", action="store_true", help="also measure the CPU's speed")
    gate.add_argument("--quick", action="store_true", help="a short run, for checking the setup")

    card = add(
        "scorecard",
        _cmd_scorecard,
        "train the fixed recipes and measure every model the same way (hours on an RTX 3050)",
        "Run the same command again: finished runs and measurements are reused, and an "
        "unfinished run carries on from its last saved point.",
    )
    card.add_argument("--out", type=Path, required=True, help="folder for the runs and the card")
    card.add_argument(
        "--yardstick-root",
        type=Path,
        metavar="DIR",
        help="data root whose judge, novelty index and held-out conversations every model is "
        "measured against (default: <data root>/yardstick, text 1, when it is there; else the "
        "data root)",
    )
    card.add_argument(
        "--recipes",
        type=_recipes,
        default=tuple(RECIPES),
        help=f"comma-separated recipes to train and measure (default {','.join(RECIPES)})",
    )
    card.add_argument(
        "--baseline", type=Path, metavar="FILE", help="a saved scorecard.json to compare against"
    )
    card.add_argument(
        "--timing", action="store_true", help="record how long the first AI took to train"
    )

    catalog = add(
        "export-catalog",
        _cmd_export_catalog,
        "write the dataset catalog the game server reads (sizes, samples, data identity)",
    )
    catalog.add_argument(
        "--population",
        type=Path,
        action="append",
        default=[],
        metavar="PATH",
        help="folder of feasibility-gate runs whose personality fingerprints personality words "
        "are measured against (repeatable; e.g. runs/gate-1/runs)",
    )
    catalog.add_argument(
        "--out", type=Path, help="where to write it (default: <data root>/catalog/v1/catalog.json)"
    )

    worker = add(
        "worker",
        _cmd_worker,
        "run training, scoring and chat jobs for a game server (stop with Ctrl+C)",
    )
    worker.add_argument(
        "--server",
        default=DEFAULT_WORKER_SERVER,
        help=f"the game server's worker address, or a game link from \"Connect your computer\" "
        f"(default {DEFAULT_WORKER_SERVER})",
    )
    worker.add_argument(
        "--token",
        help="the server's worker token (default: <data root>/server/worker-token, which a game "
        "server on this computer writes when it first starts)",
    )
    worker.add_argument("--id", help="a name for this worker (default: computer name and device)")

    fetch = add(
        "fetch-data",
        _cmd_fetch_data,
        "download the game's data from the game you play in (a helper on a friend's PC)",
        "run it again: it carries on where it stopped",
    )
    fetch.add_argument(
        "--server",
        required=True,
        help="the game's address (https://...) or a game link from \"Connect your computer\"",
    )
    fetch.add_argument("--key", help="your helper key (default: the one in the game link)")
    return parser


# -- entry point ----------------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    """Run one ``airace-ml`` command and return its exit code (see the module docstring)."""
    _use_utf8_output()
    args = None
    try:
        args = _parser().parse_args(argv)
        if args.run.__name__ in _LONG_RUNS:
            # Hours of training must not end because the PC went to sleep for idleness.
            with stay_awake():
                return args.run(args)
        return args.run(args)
    except _Exit as e:
        return e.status
    except _UsageError as e:
        return _fail(str(e), EXIT_USAGE)
    except _RunFailed as e:
        return _fail(str(e), EXIT_FAILED)
    except _Interrupted as e:
        return _interrupted(e.hint)
    except KeyboardInterrupt:
        return _interrupted(getattr(args, "interrupt_hint", ""))


# Commands that compute for minutes or hours on their own (the worker keeps the PC awake per
# job instead; chat waits for a person).
_LONG_RUNS = frozenset(
    {
        "_cmd_train",
        "_cmd_bench",
        "_cmd_build_novelty_index",
        "_cmd_build_judge",
        "_cmd_build_rivals",
        "_cmd_gate",
        "_cmd_scorecard",
    }
)


def _interrupted(hint: str) -> int:
    print(f"\ninterrupted. {hint}".rstrip(), file=sys.stderr, flush=True)
    return EXIT_INTERRUPTED


def _fail(message: str, code: int) -> int:
    print(f"error: {message}", file=sys.stderr, flush=True)
    return code


def _use_utf8_input() -> None:
    """Read piped or redirected stdin as UTF-8 that never fails on a stray byte. A console is left
    alone: Python already reads it as Unicode."""
    reconfigure = getattr(sys.stdin, "reconfigure", None)
    if reconfigure is None or sys.stdin.isatty():
        return
    try:
        reconfigure(encoding="utf-8", errors="replace")
    except (OSError, ValueError):
        pass


# -- shared helpers -------------------------------------------------------------------------------


def _data_root(args: argparse.Namespace) -> Path:
    return Path(args.data_root) if args.data_root is not None else data_root()


def _device(args: argparse.Namespace) -> torch.device:
    if args.device == "auto":
        return pick_device(None)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise _UsageError(
            "--device cuda was asked for, but this computer has no GPU that can be used. "
            "Leave --device out to use whatever is available, or pass --device cpu."
        )
    if args.device == "mps" and not mps_available():
        raise _UsageError(
            "--device mps was asked for, but this computer has no Apple chip GPU that can be "
            "used. Leave --device out to use whatever is available, or pass --device cpu."
        )
    return pick_device(args.device)


def _asked_for_cpu(args: argparse.Namespace) -> bool:
    """Whether the CPU was asked for, by ``--device cpu`` or ``AIRACE_DEVICE=cpu`` (as
    :func:`~airace_ml.device.pick_device` reads them)."""
    return (args.device or os.environ.get("AIRACE_DEVICE") or "").lower() == "cpu"


def _announce_device(args: argparse.Namespace, device: torch.device) -> None:
    """One plain line saying where the work will run, before it starts: a computer without a
    usable GPU falls back to the CPU without a word otherwise, and a model that is quick on the
    GPU can take days on the CPU."""
    if device.type == "cuda":
        try:
            name = torch.cuda.get_device_name(device)
        except (RuntimeError, AssertionError):  # torch's way of saying it cannot ask the driver
            name = ""
        line = f"using the GPU ({name})" if name else "using the GPU"
    elif device.type == "mps":
        line = "using the Apple chip's GPU"
    elif _asked_for_cpu(args):
        line = "using the CPU"
    else:
        line = "no usable GPU found: using the CPU"
    print(line, flush=True)


def _require_gpu_unless_cpu_asked(
    args: argparse.Namespace, device: torch.device, what: str, also: str = ""
) -> None:
    """A usage error if ``what`` would run on the CPU only because there is no usable GPU. It
    takes days there, so the CPU must be asked for (``--device cpu`` or ``AIRACE_DEVICE=cpu``);
    ``also`` is added to the message."""
    if device.type == "cpu" and not _asked_for_cpu(args):
        raise _UsageError(
            f"no usable GPU was found, so {what} would run on the CPU, which would take days. "
            f"To run it on the CPU anyway, add --device cpu (or set AIRACE_DEVICE=cpu).{also}"
        )


def _damaged_data(root: Path, error: ValueError) -> Exception:
    """The usage error for training data that cannot be used (a corpus that a build interrupted
    left half-written, say), naming the command that builds it again."""
    return _UsageError(
        f"the training data under {root} is damaged ({_why(error)}); rebuild it with "
        f"{BUILD_DATA_HINT}, or point --data-root at a folder that holds good data"
    )


def _missing(error: FileNotFoundError) -> str:
    if not error.filename:
        return str(error)
    return (
        f"cannot find {error.filename}. Check the paths, and that the training data has been "
        f"built (airace-content build)."
    )


def _require_tokenizer(root: Path) -> Tok:
    path = tokenizer_path(root)
    if not path.is_file():
        raise _UsageError(
            f"cannot find the tokenizer at {path}. Build the training data first with "
            f"{BUILD_DATA_HINT}, or point --data-root at the folder that holds it."
        )
    try:
        return Tok.load(path)
    except ValueError as e:  # the file is there but cannot be read as a tokenizer
        raise _UsageError(
            f"{e}. Build the training data again with {BUILD_DATA_HINT}, or point --data-root "
            f"at a folder that holds a good one."
        ) from e


def _why(error: BaseException) -> str:
    """A short reason for a damaged file, for the people who have to fix it."""
    shown = (OSError, ValueError, SafetensorError, RuntimeError)
    text = str(error) if isinstance(error, shown) else ""
    reason = " ".join((text or f"{type(error).__name__}: {error}").split())  # one line
    return reason if len(reason) <= 300 else reason[:297] + "..."


def _os_problem(error: OSError, what: str) -> Exception:
    """A plain error for a file system problem, ``what`` first and then the operating system's own
    words. A path the user chose that cannot be used is a usage error (2); anything else (a full
    disk, say) is a failed run (1)."""
    message = f"{what}: {error.strerror or error}"
    if error.filename and str(error.filename) not in what:
        message += f": {error.filename}"
    if isinstance(error, (PermissionError, NotADirectoryError, IsADirectoryError, FileExistsError)):
        return _UsageError(message)
    return _RunFailed(message)


def _files_problem(error: OSError) -> Exception:
    """A file system problem somewhere in a whole run, which may be a read or a write."""
    return _os_problem(error, "could not read or write files")


def _require_folder_path(path: Path, option: str) -> None:
    """``path`` can be a folder: neither it nor any folder above it is a file."""
    for candidate in (path, *path.parents):
        if candidate.exists() and not candidate.is_dir():
            what = "it" if candidate == path else str(candidate)
            raise _UsageError(
                f"cannot use {path} for {option}: {what} is a file, not a folder. "
                f"Choose another folder name."
            )


def _require_report_path(path: Path) -> None:
    """``path`` can be a report file: not a folder, and no folder above it is a file."""
    if path.is_dir():
        raise _UsageError(
            f"--out {path} is a folder; give a file name instead, such as {path / 'bench.json'}"
        )
    _require_folder_path(path.parent, "the folder of --out")


def _require_model_dir(path: Path, what: str = "model") -> None:
    if not (path / META_NAME).is_file() or not (path / WEIGHTS_NAME).is_file():
        raise _UsageError(
            f"no trained {what} found in {path} (it should hold {WEIGHTS_NAME} and {META_NAME}). "
            f"Train one first with: airace-ml train --config FILE --out {path}"
        )


def _load_checkpoint(folder: Path, device: torch.device, what: str = "model"):
    """``load_checkpoint``, with every way the files can be wrong turned into a plain error that
    names ``folder``. Wraps the load and nothing else."""
    try:
        return load_checkpoint(folder, device)
    except _CHECKPOINT_DAMAGED as e:
        raise _UsageError(
            f"cannot load the {what} in {folder} ({_why(e)}). "
            f"Is it a folder made by 'airace-ml train', and is the file complete?"
        ) from e


def _load_lm(model_dir: Path, root: Path, device: torch.device) -> TorchLM:
    _require_model_dir(model_dir)
    tok = _require_tokenizer(root)
    net, _ = _load_checkpoint(model_dir, device)
    if net.tok_emb.num_embeddings != tok.vocab_size:
        raise _UsageError(
            f"the model in {model_dir} was trained with a {net.tok_emb.num_embeddings}-word "
            f"vocabulary, but the tokenizer under {root} has {tok.vocab_size}. "
            f"Point --data-root at the data the model was trained with."
        )
    return TorchLM(net, tok, device)


# -- train and build-judge: progress output -------------------------------------------------------


def _print_event(event: TrainEvent) -> None:
    """One line (or so) per training event, flushed so a redirected log keeps up."""
    match event:
        case Progress():
            line = (
                f"step {event.step}/{event.total_steps}  loss {event.loss:.3f}  lr {event.lr:.2e}"
            )
        case HeldoutEval():
            losses = "  ".join(f"{name} {loss:.3f}" for name, loss in event.losses.items())
            line = f"  heldout [step {event.step}] {losses}"
        case Sample():
            line = f"  sample [{event.prompt}]: {event.text}"
        case Instability(action="rollback"):
            line = (
                f"  warning [step {event.step}]: training became unstable, so it went back to "
                f"the last good weights and slowed learning to x{event.lr_scale:g} of the plan"
            )
        case Instability():
            line = (
                f"  warning [step {event.step}]: training became unstable again, so the run is "
                f"stopping and keeping the last good weights"
            )
        case _:
            return
    print(line, flush=True)


def _print_summary(result: TrainResult, total_steps: int) -> None:
    print()
    if result.status == "completed":
        print("training finished")
    else:
        print(
            f"training stopped early because it became unstable, after {result.steps} of "
            f"{total_steps} steps."
        )
        print("The last good weights were kept, so the model can still be used.")
        print(
            "To try again, use a more careful learning style: lower boldness in the config, "
            "which also makes the learning steps smaller."
        )
    print(f"  run         {result.run_id}")
    print(f"  steps       {result.steps}")
    print(f"  tokens      {result.tokens:,}")
    print(f"  final loss  {result.final_loss:.3f}")
    print(f"  time        {result.wall_seconds:.1f} s")
    print(f"  saved to    {result.out_dir}", flush=True)


# -- commands -------------------------------------------------------------------------------------


def _read_config(path: Path) -> TrainRunConfig:
    try:
        # utf-8-sig: still UTF-8, but also accepts the BOM that Windows editors like to add.
        return TrainRunConfig.from_json(path.read_text(encoding="utf-8-sig"))
    except FileNotFoundError as e:
        raise _UsageError(f"cannot find the config file {path}") from e
    except (OSError, ValueError) as e:
        raise _UsageError(f"the config file {path} cannot be used: {e}") from e


def _holds_progress(out: Path) -> bool:
    """Whether ``out`` holds resume state of any run. A state too broken to read counts as held:
    it may be someone's progress, and a fresh run would delete it."""
    try:
        return has_resume_state(out)
    except _DAMAGED:
        return True


def _saved_progress(out: Path, cfg: TrainRunConfig) -> bool:
    """Whether ``out`` holds resume state saved by a run of exactly ``cfg``."""
    try:
        return can_resume(out, cfg)
    except _DAMAGED:
        return False


def _finished_run_problem(out: Path, cfg: TrainRunConfig) -> str | None:
    """What to say if ``out`` already holds a trained model, so that ``--resume`` has nothing to
    resume and the way out of it must not be to train over the model; ``None`` if it holds none.
    A ``result.json`` of a completed run of ``cfg.run_id`` says the run finished; weights with
    their ``meta.json`` alone say only that there is a model."""
    leave = (
        f"it is ready to use (airace-ml chat --model {out}). To train again, delete that "
        f"folder or use another --out."
    )
    try:
        result = json.loads((out / RESULT_NAME).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        result = None
    if (
        isinstance(result, dict)
        and result.get("run_id") == cfg.run_id
        and result.get("status") == "completed"
    ):
        done = f"the run {cfg.run_id} already finished in {out}"
        return f"{done}, so there is nothing to resume; {leave}"
    if (out / WEIGHTS_NAME).is_file() and (out / META_NAME).is_file():
        return f"{out} already holds a trained model, so there is nothing to resume; {leave}"
    return None


def _interrupted_train_hint(out: Path, cfg: TrainRunConfig) -> str:
    if _saved_progress(out, cfg):
        return (
            "Its progress up to the last saved point is kept: run the same command again "
            "with --resume to carry on from there."
        )
    return (
        f"No progress had been saved yet (a run saves its progress every {CHECKPOINT_EVERY} "
        f"steps), so run the same command again without --resume to start over."
    )


def _cmd_train(args: argparse.Namespace) -> int:
    device = _device(args)
    root = _data_root(args)
    cfg = _read_config(args.config)
    if args.parent is not None:
        cfg.parent_dir = str(args.parent)
    try:
        cfg.validate()
        if cfg.parent_dir is not None:
            _require_model_dir(Path(cfg.parent_dir), "parent model")
            _load_checkpoint(Path(cfg.parent_dir), torch.device("cpu"), "parent model")
        _require_tokenizer(root)
        _require_folder_path(args.out, "--out")
        saved = _saved_progress(args.out, cfg)
        if _holds_progress(args.out) and not saved:
            raise _UsageError(
                f"{args.out} holds unfinished progress from a different run config; running "
                f"there would discard it. Use another --out folder, or delete this one to "
                f"start over."
            )
        if args.resume and not saved:
            if finished := _finished_run_problem(args.out, cfg):
                raise _UsageError(finished)
            raise _UsageError(
                f"there is nothing saved to resume in {args.out} for this config (a run saves "
                f"its progress every {CHECKPOINT_EVERY} steps, so one stopped sooner has "
                f"none). Run the command again without --resume to start the run."
            )
        if saved and not args.resume:
            raise _UsageError(
                f"{args.out} holds an unfinished run of this config; add --resume to carry "
                f"on, or delete the folder to start over"
            )
        header = (
            f"{'resuming' if args.resume else 'training'} {cfg.run_id}: {cfg.steps} steps, "
            f"{cfg.token_budget:,} tokens, on {device.type}, into {args.out}"
        )
        result = train_run(
            cfg,
            out_dir=args.out,
            data_root=root,
            device=device,
            on_event=_announcing(header, _print_event),
            resume=args.resume,
        )
    except KeyboardInterrupt:
        raise _Interrupted(_interrupted_train_hint(args.out, cfg)) from None
    except FileNotFoundError as e:
        raise _UsageError(_missing(e)) from e
    except OSError as e:
        raise _files_problem(e) from e
    except ValueError as e:
        raise _UsageError(str(e)) from e
    _print_summary(result, cfg.steps)
    return EXIT_OK


def _announcing(header: str, handler):
    """An event handler that prints ``header`` just before the first event. The first event
    comes once the data has loaded and the model is set up, so a run that cannot start (no
    corpus, a bad mix) never prints a header as if it had."""
    shown = False

    def on_event(event: TrainEvent) -> None:
        nonlocal shown
        if not shown:
            shown = True
            print(header, flush=True)
        handler(event)

    return on_event


def _cmd_chat(args: argparse.Namespace) -> int:
    device = _device(args)
    lm = _load_lm(args.model, _data_root(args), device)
    _announce_device(args, device)
    _use_utf8_input()
    print(
        f"Talking to the model in {args.model}. Type /reset to start the conversation over, "
        f"/raw to switch between chat and plain text continuation, /quit to leave.",
        flush=True,
    )
    history: list[tuple[Role, str]] = []
    raw = False
    turn = 0  # generations since the conversation began; seeds the next one
    while True:
        print("> ", end="", flush=True)
        line = sys.stdin.readline()
        if not line:  # end of input
            print(flush=True)
            return EXIT_OK
        text = line.strip()
        if not text:
            continue
        if text == "/quit":
            return EXIT_OK
        if text == "/reset":
            history.clear()
            turn = 0
            print("(conversation cleared)", flush=True)
        elif text == "/raw":
            raw = not raw
            print(
                "(raw mode on: the model now continues what you type as plain text)"
                if raw
                else "(chat mode on)",
                flush=True,
            )
        elif _COMMAND_LIKE.fullmatch(text):
            print(f"(unknown command; the commands are {', '.join(CHAT_COMMANDS)})", flush=True)
        else:
            options = {
                "max_new_tokens": args.max_tokens,
                "temperature": args.temperature,
                "seed": turn,
            }
            if raw:
                reply = lm.complete(text, **options)
            else:
                history.append(("user", text))
                reply = lm.chat_reply(history, **options)
                history.append(("ai", reply))
            turn += 1
            print(reply if reply.strip() else "(the model said nothing)", flush=True)


def _data_identity(root: Path) -> str:
    """The identity of the training data under ``root``, which a judge or index must have been
    built from; a plain error if the data cannot be read."""
    try:
        return data_identity(root)
    except _DAMAGED as e:
        raise _UsageError(
            f"cannot tell which training data the judge and the novelty index belong to: the "
            f"data under {root} cannot be read ({_why(e)}). Build it first with "
            f"{BUILD_DATA_HINT}, or point --data-root at the folder that holds it."
        ) from e


def _creativity_tools(root: Path, device: torch.device) -> tuple[Judge, NoveltyIndex] | None:
    """The judge and the novelty index under ``root``. ``None`` (with a note saying what is
    missing and how to build it) if either is missing; an error naming the command that rebuilds
    it if either is damaged or out of date: built from other training data than the data under
    ``root`` (the tokenizer or the corpora were rebuilt since), or, for the judge, trained on a
    shortened budget."""
    judge = index = None
    todo = []
    try:
        judge = Judge.load(judge_dir(root), device)
    except FileNotFoundError:
        todo.append("  - the reference judge: build it with 'airace-ml build-judge'")
    except _CHECKPOINT_DAMAGED as e:
        raise _UsageError(
            f"the reference judge in {judge_dir(root)} is damaged or out of date "
            f"({_why(e)}). Rebuild it with: airace-ml build-judge"
        ) from e
    try:
        index = NoveltyIndex.load(novelty_path(root))
    except FileNotFoundError:
        todo.append("  - the novelty index: build it with 'airace-ml build-novelty-index'")
    except _DAMAGED as e:
        raise _UsageError(
            f"the novelty index at {novelty_path(root)} is damaged or out of date "
            f"({_why(e)}). Rebuild it with: airace-ml build-novelty-index"
        ) from e
    if judge is not None or index is not None:
        identity = _data_identity(root)
        try:
            if judge is not None:
                check_judge_provenance(judge_dir(root), identity)
        except ValueError as e:
            raise _UsageError(
                f"the reference judge in {judge_dir(root)} is damaged or out of date "
                f"({_why(e)}). Rebuild it with: airace-ml build-judge"
            ) from e
        try:
            if index is not None:
                check_index_provenance(index, identity)
        except ValueError as e:
            raise _UsageError(
                f"the novelty index at {novelty_path(root)} is damaged or out of date "
                f"({_why(e)}). Rebuild it with: airace-ml build-novelty-index"
            ) from e
    if judge is None or index is None:
        print(
            "note: creativity was left out of this run. Still to build:",
            *todo,
            sep="\n",
            flush=True,
        )
        return None
    return judge, index


def _print_report(report: BenchReport) -> None:
    print(f"{'category':<14}{'score':>8}{'items':>7}")
    for category, score in report.scores.items():
        print(f"{category:<14}{score.score:>8.1f}{score.n:>7}")
    print(f"{'overall':<14}{report.overall:>8.1f}")
    print("(score: 0 is no better than guessing, 100 is perfect)")
    if report.missing:
        print(f"not measured: {', '.join(report.missing)}")
    print(f"took {report.seconds:.1f} s", flush=True)


def _cmd_bench(args: argparse.Namespace) -> int:
    device = _device(args)
    root = _data_root(args)
    if args.out is not None:
        _require_report_path(args.out)  # before the benchmark, which can take a long time
    lm = _load_lm(args.model, root, device)
    categories = [c for c in CATEGORIES if not (args.no_creativity and c == "creativity")]
    tools = None if args.no_creativity else _creativity_tools(root, device)
    judge, novelty = tools if tools is not None else (None, None)
    _announce_device(args, device)
    report = run_benchmarks(
        lm,
        lm.tok,
        judge=judge,
        novelty=novelty,
        categories=categories,
        max_items_per_category=args.max_items,
    )
    _print_report(report)
    if args.out is not None:
        document = json.dumps(json_safe(report.to_dict()), allow_nan=False, indent=2)
        try:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(document, encoding="utf-8")
        except OSError as e:
            raise _os_problem(e, f"could not write the report to {args.out}") from e
        print(f"full report written to {args.out}", flush=True)
    return EXIT_OK


def _cmd_worker(args: argparse.Namespace) -> int:
    import asyncio
    import logging

    from airace_ml.worker.agent import WorkerAgent
    from airace_ml.worker.jobs import JobRunner
    from airace_ml.worker.speed import gpu_name, measure_speed, parse_connect_link

    root = _data_root(args)
    try:
        server, link_key = parse_connect_link(args.server)
    except ValueError as e:
        raise _UsageError(str(e)) from e
    token = args.token or link_key
    token_file = root / "server" / "worker-token"
    if not token:
        if not token_file.is_file():
            raise _UsageError(
                f"no worker token: pass --token, or start the game server on this computer once "
                f"(it writes {token_file})"
            )
        token = token_file.read_text(encoding="utf-8").strip()
    _require_tokenizer(root)
    device = _device(args)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    runner = JobRunner(root, device)
    print("Timing this computer's graphics card (a few seconds)...", flush=True)
    speed = measure_speed(device, cache_dir=root / "helper")
    agent = WorkerAgent(
        server,
        token,
        root,
        device=device.type,
        gpu_name=gpu_name(device),
        speed=speed,
        handlers=runner.handlers(),
        slots={
            "train": 1,
            "eval": 1,
            "generate": 2,
            "battle": 1,
            "minigame": 1,
            "keynote": 1,
            "appReview": 1,
            "interview": 1,
        },
        worker_id=args.id,
    )
    print(f"Worker {agent.worker_id} serving {args.server} on {device.type}", flush=True)
    try:
        asyncio.run(agent.run_forever())
    except KeyboardInterrupt:
        print("Worker stopped.", flush=True)
    return EXIT_OK


EXIT_DATA_CHANGED = 3


def _cmd_fetch_data(args: argparse.Namespace) -> int:
    from airace_ml.worker.fetch import FetchError, IdentityChanged, fetch_data, game_address

    try:
        _, link_key = game_address(args.server)
    except ValueError as e:
        raise _UsageError(str(e)) from e
    key = args.key or link_key
    if not key:
        raise _UsageError("--key is needed (or a game link that carries one)")
    try:
        fetch_data(args.server, key, _data_root(args), say=lambda s: print(s, flush=True))
    except IdentityChanged as e:
        return _fail(str(e), EXIT_DATA_CHANGED)
    except FetchError as e:
        raise _RunFailed(str(e)) from e
    return EXIT_OK


def _cmd_export_catalog(args: argparse.Namespace) -> int:
    path = write_catalog(_data_root(args), args.population, args.out)
    print(f"Wrote the dataset catalog to {path}", flush=True)
    return EXIT_OK


def _cmd_fingerprint(args: argparse.Namespace) -> int:
    lm = _load_lm(args.model, _data_root(args), _device(args))
    fp = measure_fingerprint(lm, lm.tok, k=args.k, seed=args.seed)
    for name in TRAITS:
        print(f"{name:<15}{fp.traits[name]:>8.3f}", flush=True)
    return EXIT_OK


def _cmd_build_novelty_index(args: argparse.Namespace) -> int:
    root = _data_root(args)
    try:
        path = build_novelty_index(root)
    except FileNotFoundError as e:
        raise _UsageError(_missing(e)) from e
    except OSError as e:
        raise _files_problem(e) from e
    except ValueError as e:
        raise _damaged_data(root, e) from e
    print(f"novelty index written to {path}", flush=True)
    return EXIT_OK


def _print_judge_event(event: TrainEvent) -> None:
    _print_event(event)
    if isinstance(event, Done) and event.status == "completed":
        print(
            "training finished; now calibrating the judge on real held-out text "
            "(this takes a little while)",
            flush=True,
        )


def _cmd_build_judge(args: argparse.Namespace) -> int:
    device = _device(args)
    _require_gpu_unless_cpu_asked(args, device, "building the judge")
    root = _data_root(args)
    one_step = judge_module.judge_train_config().batch_tokens
    if args.budget_tokens is not None and args.budget_tokens < one_step:
        raise _UsageError(
            f"--budget-tokens {args.budget_tokens} is too small: the judge learns in steps of "
            f"{one_step:,} tokens, so the budget must be at least {one_step:,}."
        )
    _require_tokenizer(root)
    _announce_device(args, device)
    try:
        path = build_judge(
            root, device=device, on_event=_print_judge_event, token_budget=args.budget_tokens
        )
    except FileNotFoundError as e:
        raise _UsageError(_missing(e)) from e
    except JudgeBuildError as e:
        raise _RunFailed(str(e)) from e
    except OSError as e:
        raise _files_problem(e) from e
    except ValueError as e:  # a corpus cut short, or no text to calibrate the judge on
        raise _damaged_data(root, e) from e
    print(f"\nreference judge ready in {path}", flush=True)
    return EXIT_OK


def _cmd_build_rivals(args: argparse.Namespace) -> int:
    device = _device(args)
    if not args.quick:
        _require_gpu_unless_cpu_asked(args, device, "building the rival AIs")
    root = _data_root(args)
    _require_tokenizer(root)
    _announce_device(args, device)
    out = args.out if args.out is not None else rivals_dir(root)
    _require_folder_path(out, "--out")
    try:
        check_pack_folder(out)
    except PackFolderError as e:
        raise _UsageError(str(e)) from e
    if not args.quick:
        print("Building 8 rival lineages, 24 versions: about 75-90 minutes on an RTX 3050.")
    try:
        index = build_rival_pack(root, out, device, quick=args.quick, on_status=print)
    except FileNotFoundError as e:
        raise _UsageError(_missing(e)) from e
    except OSError as e:
        raise _files_problem(e) from e
    except ValueError as e:
        raise _damaged_data(root, e) from e
    print(f"\nrival pack ready in {index}", flush=True)
    return EXIT_OK


def _print_gate_summary(outcome: GateOutcome, report: Path) -> None:
    print()
    for c in outcome.criteria:
        print(f"{c.id:<4}{c.title:<17}{'PASS' if c.passed else 'FAIL':<6}{c.detail}")
    passed = sum(c.passed for c in outcome.criteria)
    verdict = "PASSED" if outcome.passed else "FAILED"
    print(f"\ngate {verdict}: {passed} of {len(outcome.criteria)} criteria passed")
    print(f"full report written to {report}", flush=True)


def _cmd_gate(args: argparse.Namespace) -> int:
    device = _device(args)
    if not args.quick:  # a quick run is a short check of the setup, which is fine on the CPU
        _require_gpu_unless_cpu_asked(
            args, device, "the full gate", " A short check of the setup (--quick) may use the CPU."
        )
    root = _data_root(args)
    _require_folder_path(args.out, "--out")
    if args.quick and len(args.seeds) > 1:
        print(f"note: --quick uses only the first seed ({args.seeds[0]})", flush=True)
    try:
        outcome = run_gate(
            root,
            args.out,
            seeds=args.seeds,
            device=device,
            include_cpu_speed=args.cpu_speed,
            quick=args.quick,
            on_progress=lambda line: print(line, flush=True),
        )
        report = args.out / "report.md"
        write_gate_report(outcome, report)
        everything = {
            "criteria": [asdict(c) for c in outcome.criteria],
            "transcripts": outcome.transcripts,
            **outcome.raw,
        }
        (args.out / "outcome.json").write_text(
            json.dumps(json_safe(everything), allow_nan=False, indent=1), encoding="utf-8"
        )
    except GateSetupError as e:
        raise _UsageError(str(e)) from e
    except MixtureError as e:
        raise _UsageError(f"the training data cannot supply one of the gate's mixes: {e}") from e
    except FileNotFoundError as e:
        raise _UsageError(_missing(e)) from e
    except OSError as e:
        raise _files_problem(e) from e
    _print_gate_summary(outcome, report)
    return EXIT_OK if outcome.passed else EXIT_FAILED


def _read_baseline(path: Path) -> dict:
    """The scorecard saved at ``path``; a usage error if it is missing or is not a scorecard."""
    try:
        card = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as e:
        raise _UsageError(f"cannot find the baseline {path}") from e
    except (OSError, ValueError) as e:
        raise _UsageError(f"the baseline {path} is not a scorecard ({_why(e)})") from e
    if not isinstance(card, dict) or not isinstance(card.get("models"), dict):
        raise _UsageError(f"the baseline {path} is not a scorecard (it lists no models)")
    if not isinstance(card.get("measured_with"), dict):
        raise _UsageError(
            f"the baseline {path} was saved before scorecards recorded what measured them; "
            f"measure it again with this version"
        )
    return card


def _cmd_scorecard(args: argparse.Namespace) -> int:
    device = _device(args)
    _require_gpu_unless_cpu_asked(args, device, "the scorecard")
    root = _data_root(args)
    yardstick = args.yardstick_root if args.yardstick_root is not None else yardstick_root(root)
    _require_folder_path(args.out, "--out")
    baseline = _read_baseline(args.baseline) if args.baseline is not None else None
    _announce_device(args, device)
    try:
        card = run_scorecard(
            root,
            args.out,
            yardstick_root=yardstick,
            recipes=args.recipes,
            device=device,
            timing=args.timing,
            on_status=lambda line: print(line, flush=True),
        )
        write_reports(card, args.out)
    except ScorecardSetupError as e:
        raise _UsageError(str(e)) from e
    except MixtureError as e:
        raise _UsageError(f"the training data cannot supply a recipe's mix: {e}") from e
    except FileNotFoundError as e:
        raise _UsageError(_missing(e)) from e
    except OSError as e:
        raise _files_problem(e) from e
    print(f"\nscorecard written to {args.out / 'scorecard.md'}", flush=True)
    if baseline is None:
        return EXIT_OK
    differs = unlike(card, baseline)
    if differs:
        raise _UsageError(
            f"the baseline {args.baseline} was measured with another stick, so it does not "
            f"compare: {'; '.join(differs)}"
        )
    for line in notes(card, baseline):
        print(line, flush=True)
    worse = compare(card, baseline)
    if not worse:
        print(f"nothing is worse than the baseline {args.baseline}", flush=True)
        return EXIT_OK
    print(f"worse than the baseline {args.baseline}:")
    for line in worse:
        print(f"  {line}", flush=True)
    return EXIT_FAILED
