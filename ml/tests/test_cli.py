import contextlib
import inspect
import io
import json
import math
import os
import re
import shutil
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import airace_ml.evals.judge as judge_module
from airace_ml import cli
from airace_ml.cli import main
from airace_ml.data.sampler import MixtureError
from airace_ml.evals.judge import JudgeBuildError
from airace_ml.experiments import scorecard
from airace_ml.experiments.gate import TITLES, GateCriterion, GateOutcome, GateSetupError
from airace_ml.infer.lm import TorchLM
from airace_ml.model.shape import ModelShape
from airace_ml.paths import corpus_dir, judge_dir, novelty_path, tokenizer_path
from airace_ml.personality.fingerprint import TRAITS
from airace_ml.tokenizer import train_tokenizer
from airace_ml.train.config import TrainRunConfig
from airace_ml.train.events import Done, Progress
from airace_ml.train.trainer import CHECKPOINT_EVERY, TrainHooks, train_run


def _cfg(tmp_path):
    c = TrainRunConfig(
        run_id="cli1",
        seed=1,
        shape=ModelShape(2, 64, 64),
        token_budget=1024 * 8,
        mixture={"creative": 1.0},
        batch_tokens=1024,
    )
    p = tmp_path / "c.json"
    p.write_text(c.to_json(), encoding="utf-8")
    return p


def test_train_bench_chat(tiny_data_root, tmp_path, monkeypatch, capsys):
    out = tmp_path / "m"
    assert (
        main(
            [
                "train",
                "--config",
                str(_cfg(tmp_path)),
                "--out",
                str(out),
                "--data-root",
                str(tiny_data_root),
                "--device",
                "cpu",
            ]
        )
        == 0
    )
    assert (out / "result.json").exists()
    assert (
        main(
            [
                "bench",
                "--model",
                str(out),
                "--no-creativity",
                "--max-items",
                "3",
                "--out",
                str(tmp_path / "b.json"),
                "--data-root",
                str(tiny_data_root),
                "--device",
                "cpu",
            ]
        )
        == 0
    )
    assert "scores" in json.loads((tmp_path / "b.json").read_text(encoding="utf-8"))
    monkeypatch.setattr(
        sys, "stdin", io.StringIO("héllo 🙂 <|end|>\n/raw\nOnce upon\n/quit\n")
    )  # Review Focus 1 & 5
    assert (
        main(
            [
                "chat",
                "--model",
                str(out),
                "--max-tokens",
                "8",
                "--data-root",
                str(tiny_data_root),
                "--device",
                "cpu",
            ]
        )
        == 0
    )


def test_bad_config_exit_2(tmp_path, capsys):
    p = tmp_path / "bad.json"
    p.write_text('{"run_id": "x"}', encoding="utf-8")
    assert main(["train", "--config", str(p), "--out", str(tmp_path / "o")]) == 2
    assert "error:" in capsys.readouterr().err


# -- helpers --------------------------------------------------------------------------------------


def _common(root) -> list[str]:
    return ["--data-root", str(root), "--device", "cpu"]


def _run(argv: list[str]) -> tuple[int, str, str]:
    """``main(argv)``, with what it printed to stdout and stderr."""
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = main(argv)
    return code, out.getvalue(), err.getvalue()


def _small_config(run_id: str = "cli-small", steps: int = 6, **changes) -> TrainRunConfig:
    return TrainRunConfig(
        run_id=run_id,
        seed=1,
        shape=ModelShape(2, 64, 64),
        token_budget=1024 * steps,
        mixture={"creative": 1.0},
        batch_tokens=1024,
        **changes,
    )


def _write_config(tmp_path: Path, cfg: TrainRunConfig, name: str = "config.json") -> Path:
    path = tmp_path / name
    path.write_text(cfg.to_json(), encoding="utf-8")
    return path


@pytest.fixture(scope="module")
def trained(tiny_data_root, tmp_path_factory):
    """One tiny model, trained once through the CLI and shared by the tests that only read it."""
    work = tmp_path_factory.mktemp("cli_model")
    config = _write_config(work, _small_config("shared", steps=6))
    code, out, err = _run(
        ["train", "--config", str(config), "--out", str(work / "m"), *_common(tiny_data_root)]
    )
    assert code == 0, err
    return SimpleNamespace(dir=work / "m", output=out, config=config)


def _chat(model, root, text: str, monkeypatch, *extra: str) -> tuple[int, str, str]:
    monkeypatch.setattr(sys, "stdin", io.StringIO(text))
    return _run(["chat", "--model", str(model), *extra, *_common(root)])


# -- train ----------------------------------------------------------------------------------------


def test_train_prints_progress_samples_and_a_summary(trained):
    lines = trained.output.splitlines()
    assert lines[0].startswith("training shared: 6 steps, 6,144 tokens, on cpu, into ")
    assert lines[1].startswith("step 1/6  ")  # the header comes once the data has loaded
    assert any(
        re.fullmatch(r"step 1/6  loss \d+\.\d{3}  lr \d\.\d{2}e[+-]\d{2}", ln) for ln in lines
    )
    assert any(
        re.fullmatch(r"step 6/6  loss \d+\.\d{3}  lr \d\.\d{2}e[+-]\d{2}", ln) for ln in lines
    )
    assert any(ln.startswith("  heldout [step 6] ") and "creative " in ln for ln in lines)
    assert any(ln.startswith("  sample [Once upon a time]: ") for ln in lines)
    assert "training finished" in trained.output
    assert re.search(r"tokens\s+6,144", trained.output)
    assert str(trained.dir) in trained.output
    result = json.loads((trained.dir / "result.json").read_text(encoding="utf-8"))
    assert result["status"] == "completed" and result["steps"] == 6


def test_train_continues_from_a_parent_given_on_the_command_line(trained, tiny_data_root, tmp_path):
    # The config names a parent that does not exist; --parent replaces it before validation.
    cfg = _small_config("child", steps=3, parent_dir=str(tmp_path / "nowhere"))
    code, _, err = _run(
        [
            "train",
            "--config",
            str(_write_config(tmp_path, cfg)),
            "--out",
            str(tmp_path / "child"),
            "--parent",
            str(trained.dir),
            *_common(tiny_data_root),
        ]
    )
    assert code == 0, err
    parent = json.loads((trained.dir / "meta.json").read_text(encoding="utf-8"))
    child = json.loads((tmp_path / "child" / "meta.json").read_text(encoding="utf-8"))
    assert child["parent_version_id"] == parent["version_id"]
    assert child["lineage_id"] == parent["lineage_id"]


def test_train_resume_continues_an_interrupted_run(tiny_data_root, tmp_path):
    cfg = _small_config("resumable", steps=6)
    out_dir = tmp_path / "run"
    train_run(  # what a run cut short on the owner's PC leaves behind
        cfg,
        out_dir=out_dir,
        data_root=tiny_data_root,
        device="cpu",
        _hooks=TrainHooks(stop_after_steps=3),
    )
    assert (out_dir / "resume").is_dir()
    argv = ["train", "--config", str(_write_config(tmp_path, cfg)), "--out", str(out_dir)]
    code, out, err = _run([*argv, "--resume", *_common(tiny_data_root)])
    assert code == 0, err
    assert "step 6/6" in out
    assert "step 1/6" not in out  # it carried on from step 3 rather than starting again
    assert json.loads((out_dir / "result.json").read_text(encoding="utf-8"))["steps"] == 6


def test_train_resume_without_a_run_to_resume_says_to_run_without_resume(tiny_data_root, tmp_path):
    argv = ["train", "--config", str(_write_config(tmp_path, _small_config())), "--resume"]
    code, out, err = _run([*argv, "--out", str(tmp_path / "fresh"), *_common(tiny_data_root)])
    assert code == 2 and out == ""
    assert err.startswith("error: ") and "nothing saved to resume" in err
    assert "without --resume" in err and "Traceback" not in err
    assert not (tmp_path / "fresh").exists()


def _unfinished_run(root, tmp_path, steps: int = 6, stop_after: int = 3):
    """What a run cut short on the owner's PC leaves behind: (config file, out folder)."""
    cfg = _small_config("unfinished", steps=steps)
    out_dir = tmp_path / "run"
    train_run(
        cfg,
        out_dir=out_dir,
        data_root=root,
        device="cpu",
        _hooks=TrainHooks(stop_after_steps=stop_after),
    )
    assert (out_dir / "resume").is_dir()
    return _write_config(tmp_path, cfg), out_dir


def test_train_refuses_to_start_over_an_unfinished_run(tiny_data_root, tmp_path):
    config, out_dir = _unfinished_run(tiny_data_root, tmp_path)
    saved = sorted(p.name for p in (out_dir / "resume").iterdir())
    argv = ["train", "--config", str(config), "--out", str(out_dir), *_common(tiny_data_root)]
    code, out, err = _run(argv)
    assert code == 2 and out == ""  # refused before any training step
    assert err.startswith("error: ") and "unfinished run of this config" in err
    assert "--resume" in err and "delete the folder" in err and str(out_dir) in err
    assert sorted(p.name for p in (out_dir / "resume").iterdir()) == saved  # nothing was lost
    code, out, err = _run([*argv, "--resume"])  # and the way it suggests works
    assert code == 0, err
    assert "step 1/6" not in out and "step 6/6" in out


def _saved_files(out_dir: Path) -> dict[str, bytes]:
    return {
        str(p.relative_to(out_dir)): p.read_bytes()
        for p in sorted((out_dir / "resume").rglob("*"))
        if p.is_file()
    }


@pytest.mark.parametrize("resume", [False, True])
def test_train_refuses_a_folder_holding_another_configs_unfinished_progress(
    resume, tiny_data_root, tmp_path
):
    _, out_dir = _unfinished_run(tiny_data_root, tmp_path)
    saved = _saved_files(out_dir)
    assert saved
    changed = _small_config("unfinished", steps=6, boldness=0.9)  # the same run, a new style
    config = _write_config(tmp_path, changed, "changed.json")
    argv = ["train", "--config", str(config), "--out", str(out_dir), *_common(tiny_data_root)]
    code, out, err = _run([*argv, "--resume"] if resume else argv)
    assert code == 2 and out == ""  # refused before any training step
    assert err.startswith("error: ") and "Traceback" not in err and str(out_dir) in err
    assert "unfinished progress from a different run config" in err
    assert "discard" in err and "another --out folder" in err and "delete this one" in err
    assert "nothing saved" not in err and "without --resume" not in err  # the advice that hurts
    assert _saved_files(out_dir) == saved  # nothing was lost


def _snapshot(folder: Path) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in sorted(folder.iterdir()) if p.is_file()}


def test_train_resume_on_a_finished_run_says_the_model_is_ready_and_leaves_it_alone(
    trained, tiny_data_root, tmp_path
):
    finished = tmp_path / "finished"
    shutil.copytree(trained.dir, finished)  # a completed run: no resume state, a model, a result
    before = _snapshot(finished)
    argv = ["train", "--config", str(trained.config), "--out", str(finished), "--resume"]
    code, out, err = _run([*argv, *_common(tiny_data_root)])
    assert code == 2 and out == "" and err.startswith("error: ") and "Traceback" not in err
    assert "shared already finished" in err and "ready to use" in err
    assert f"airace-ml chat --model {finished}" in err
    assert "delete that folder or use another --out" in err
    assert "without --resume" not in err and "nothing saved" not in err  # the advice that hurts
    assert _snapshot(finished) == before  # the finished model was not touched


def test_train_resume_on_a_trained_model_of_no_known_run_does_not_claim_it_finished(
    trained, tiny_data_root, tmp_path
):
    # The model is there but no result.json says which run made it (or another run's does): it
    # is still not trained over on the advice of a message, but nothing says it is this config's.
    for name in ("no-result", "another-result"):
        folder = tmp_path / name
        folder.mkdir()
        for file in ("model.safetensors", "meta.json"):
            shutil.copyfile(trained.dir / file, folder / file)
    shutil.copyfile(trained.dir / "result.json", tmp_path / "another-result" / "result.json")
    other = _write_config(tmp_path, _small_config("another-run", steps=6), "other.json")
    for name, config in (("no-result", trained.config), ("another-result", other)):
        argv = ["train", "--config", str(config), "--out", str(tmp_path / name), "--resume"]
        code, out, err = _run([*argv, *_common(tiny_data_root)])
        assert code == 2 and out == "" and err.startswith("error: ")
        assert "already holds a trained model" in err and "ready to use" in err
        assert "delete that folder or use another --out" in err
        assert "already finished" not in err and "without --resume" not in err


def test_train_resume_with_weights_alone_still_says_there_is_nothing_to_resume(
    trained, tiny_data_root, tmp_path
):
    folder = tmp_path / "weights-only"
    folder.mkdir()
    shutil.copyfile(trained.dir / "model.safetensors", folder / "model.safetensors")
    argv = ["train", "--config", str(trained.config), "--out", str(folder), "--resume"]
    code, _, err = _run([*argv, *_common(tiny_data_root)])
    assert code == 2 and "nothing saved to resume" in err and "without --resume" in err


def test_train_protects_a_resume_state_it_cannot_read(tiny_data_root, tmp_path):
    out_dir = tmp_path / "run"
    (out_dir / "resume").mkdir(parents=True)
    broken = out_dir / "resume" / "state.json"
    broken.write_text("{}", encoding="utf-8")  # valid JSON, but not a state a run would write
    argv = ["train", "--config", str(_write_config(tmp_path, _small_config()))]
    code, out, err = _run([*argv, "--out", str(out_dir), *_common(tiny_data_root)])
    assert code == 2 and out == "" and "different run config" in err and "Traceback" not in err
    assert broken.read_text(encoding="utf-8") == "{}"


def test_train_into_a_folder_with_a_finished_run_is_not_refused(trained, tiny_data_root, tmp_path):
    finished = tmp_path / "finished"
    shutil.copytree(trained.dir, finished)  # a completed run: its resume state is gone
    argv = ["train", "--config", str(trained.config), "--out", str(finished)]
    code, _, err = _run([*argv, *_common(tiny_data_root)])
    assert code == 0, err


@pytest.mark.parametrize(
    "text, expected",
    [
        ("{not json", "cannot be used"),
        ("[1, 2]", "must be an object"),
        ('{"run_id": "x"}', "missing"),
        (_small_config().to_json().replace('"creative"', '"nonsense"'), "nonsense"),
        (_small_config().to_json().replace('"run_id": "cli-small"', '"run_id": "a/b"'), "run_id"),
        ("﻿" + '{"run_id": "x"}', "missing"),  # a Windows editor's BOM is not the problem
    ],
)
def test_a_bad_config_says_what_is_wrong(text, expected, tiny_data_root, tmp_path):
    path = tmp_path / "config.json"
    path.write_text(text, encoding="utf-8")
    code, _, err = _run(
        ["train", "--config", str(path), "--out", str(tmp_path / "o"), *_common(tiny_data_root)]
    )
    assert code == 2
    assert err.startswith("error: ") and expected in err
    assert "Traceback" not in err and not (tmp_path / "o").exists()


def test_a_missing_config_file_is_named(tmp_path):
    missing = tmp_path / "no-such.json"
    code, _, err = _run(["train", "--config", str(missing), "--out", str(tmp_path / "o")])
    assert code == 2 and str(missing) in err


def test_a_missing_parent_model_is_named(tiny_data_root, tmp_path):
    parent = tmp_path / "no-parent"
    argv = ["train", "--config", str(_write_config(tmp_path, _small_config())), "--parent"]
    code, _, err = _run(
        [*argv, str(parent), "--out", str(tmp_path / "o"), *_common(tiny_data_root)]
    )
    assert code == 2 and str(parent) in err and "parent model" in err


def test_training_data_that_was_never_built_is_a_plain_error(tiny_tok_path, tmp_path):
    root = tmp_path / "root"  # a tokenizer but no corpus
    tokenizer_path(root).parent.mkdir(parents=True)
    shutil.copyfile(tiny_tok_path, tokenizer_path(root))
    argv = ["train", "--config", str(_write_config(tmp_path, _small_config()))]
    code, out, err = _run([*argv, "--out", str(tmp_path / "o"), *_common(root)])
    assert code == 2 and "cannot find" in err and "airace-content build" in err
    assert "Traceback" not in err
    assert out == ""  # no "training ..." header for a run that cannot start


def _interrupting_train_run(save_first: int | None):
    """A ``train_run`` that is interrupted, after saving resume state at ``save_first`` steps."""
    real = train_run

    def interrupted(cfg, **kwargs):
        if save_first is not None:
            real(cfg, **kwargs, _hooks=TrainHooks(stop_after_steps=save_first))
        raise KeyboardInterrupt

    return interrupted


def test_interrupting_train_after_a_save_says_to_add_resume(monkeypatch, tiny_data_root, tmp_path):
    monkeypatch.setattr(cli, "train_run", _interrupting_train_run(3))
    argv = ["train", "--config", str(_write_config(tmp_path, _small_config()))]
    code, _, err = _run([*argv, "--out", str(tmp_path / "o"), *_common(tiny_data_root)])
    assert code == 130
    assert "interrupted" in err and "again with --resume" in err and "without" not in err


def test_interrupting_train_before_any_save_says_to_run_again_without_resume(
    monkeypatch, tiny_data_root, tmp_path
):
    monkeypatch.setattr(cli, "train_run", _interrupting_train_run(None))
    argv = ["train", "--config", str(_write_config(tmp_path, _small_config()))]
    code, _, err = _run([*argv, "--out", str(tmp_path / "o"), *_common(tiny_data_root)])
    assert code == 130
    assert "interrupted" in err and "without --resume" in err
    assert f"every {CHECKPOINT_EVERY} steps" in err


# -- missing pieces are usage errors (exit 2) -----------------------------------------------------


@pytest.mark.parametrize("command", ["chat", "bench", "fingerprint"])
def test_a_missing_model_folder_is_named(command, tiny_data_root, tmp_path):
    missing = tmp_path / "no-model"
    code, _, err = _run([command, "--model", str(missing), *_common(tiny_data_root)])
    assert code == 2
    assert err.startswith("error: ") and str(missing) in err and "airace-ml train" in err


@pytest.mark.parametrize(
    "command", ["train", "chat", "bench", "fingerprint", "build-judge", "build-rivals"]
)
def test_a_missing_tokenizer_is_named_and_exit_2(command, trained, tmp_path):
    empty = tmp_path / "empty-root"
    extra = {
        "train": ["--config", str(trained.config), "--out", str(tmp_path / "o")],
        "build-judge": [],
        "build-rivals": [],
    }.get(command, ["--model", str(trained.dir)])
    code, _, err = _run([command, *extra, *_common(empty)])
    assert code == 2
    assert err.startswith("error: ")
    assert str(tokenizer_path(empty)) in err and "airace-content build" in err
    assert "Traceback" not in err


def test_build_rivals_refuses_a_folder_holding_another_pack(tiny_data_root, tmp_path):
    out = tmp_path / "v2"
    out.mkdir()
    index = out / "rivals.json"
    index.write_text('{"version": "rivals-v2"}', "utf-8")
    code, _, err = _run(["build-rivals", "--quick", "--out", str(out), *_common(tiny_data_root)])
    assert code == 2 and err.startswith("error: ") and "rivals-v2" in err
    assert sorted(p.name for p in out.iterdir()) == ["rivals.json"]
    assert index.read_text("utf-8") == '{"version": "rivals-v2"}'


def test_a_model_made_with_another_tokenizer_is_refused(trained, fixture_texts, tmp_path):
    root = tmp_path / "other-root"
    tokenizer_path(root).parent.mkdir(parents=True)
    train_tokenizer(fixture_texts, tokenizer_path(root), vocab_size=300)
    code, _, err = _run(["fingerprint", "--model", str(trained.dir), *_common(root)])
    assert code == 2 and "vocabulary" in err and "--data-root" in err


@pytest.mark.skipif(torch.cuda.is_available(), reason="this machine has a GPU")
def test_asking_for_a_gpu_that_is_not_there_is_a_plain_error(trained, tiny_data_root):
    argv = ["fingerprint", "--model", str(trained.dir), "--data-root", str(tiny_data_root)]
    code, _, err = _run([*argv, "--device", "cuda"])
    assert code == 2 and "--device cuda" in err and "no GPU" in err


@pytest.mark.skipif(torch.backends.mps.is_available(), reason="this machine has an Apple chip")
def test_asking_for_an_apple_chip_that_is_not_there_is_a_plain_error(trained, tiny_data_root):
    argv = ["fingerprint", "--model", str(trained.dir), "--data-root", str(tiny_data_root)]
    code, _, err = _run([*argv, "--device", "mps"])
    assert code == 2 and "--device mps" in err and "no Apple chip GPU" in err


def test_usage_errors_return_2_and_never_exit():
    for argv in (
        [],
        ["train"],
        ["no-such-command"],
        ["chat", "--model", "m", "--temperature", "-1"],
    ):
        code, out, err = _run(argv)
        assert code == 2, argv
        assert err.startswith("error: ") and "--help" in err
    code, out, err = _run(["train", "--help"])
    assert code == 0 and "--config" in out and err == ""
    code, out, err = _run(["--help"])
    assert code == 0 and all(c in out for c in ("train", "chat", "bench", "gate"))


# -- chat -----------------------------------------------------------------------------------------


def test_chat_keeps_history_and_reset_clears_it(trained, tiny_data_root, monkeypatch):
    calls = []

    def fake_reply(self, history, **options):
        calls.append((list(history), options))
        return f"reply{len(calls) - 1}"

    monkeypatch.setattr(TorchLM, "chat_reply", fake_reply)
    typed = "hello <|end|>\nagain\n/reset\nfresh\n/quit\n"
    code, out, err = _chat(
        trained.dir, tiny_data_root, typed, monkeypatch, "--max-tokens", "7", "--temperature", "0.5"
    )
    assert code == 0, err
    assert [h for h, _ in calls] == [
        [("user", "hello <|end|>")],  # special-token text goes through as plain text
        [("user", "hello <|end|>"), ("ai", "reply0"), ("user", "again")],
        [("user", "fresh")],  # /reset started the conversation over
    ]
    assert [o["seed"] for _, o in calls] == [0, 1, 0]
    assert all(o["max_new_tokens"] == 7 and o["temperature"] == 0.5 for _, o in calls)
    assert out.count("> ") == 5  # a prompt for each line read
    assert "reply0" in out and "reply1" in out and "reply2" in out and "cleared" in out


def test_chat_raw_toggles_plain_completion(trained, tiny_data_root, monkeypatch):
    chats, completions = [], []

    def fake_reply(self, history, **options):
        chats.append(list(history))
        return "chatted"

    def fake_complete(self, text, **options):
        completions.append((text, options["seed"]))
        return " and so on"

    monkeypatch.setattr(TorchLM, "chat_reply", fake_reply)
    monkeypatch.setattr(TorchLM, "complete", fake_complete)
    typed = "one\n/raw\nOnce upon\n/raw\ntwo\n/quit\n"
    code, out, err = _chat(trained.dir, tiny_data_root, typed, monkeypatch)
    assert code == 0, err
    assert completions == [("Once upon", 1)]
    assert chats == [[("user", "one")], [("user", "one"), ("ai", "chatted"), ("user", "two")]]
    assert "raw mode on" in out and "chat mode on" in out and " and so on" in out


def test_chat_ignores_blank_lines_flags_typos_and_stops_at_end_of_input(
    trained, tiny_data_root, monkeypatch
):
    monkeypatch.setattr(TorchLM, "chat_reply", lambda self, history, **kw: "ok")
    code, out, err = _chat(trained.dir, tiny_data_root, "\n   \n/quitt\nhi\n", monkeypatch)
    assert code == 0, err  # the input ended without /quit
    assert "unknown command" in out and out.count("> ok\n") == 1


def test_chat_says_so_when_the_model_says_nothing(trained, tiny_data_root, monkeypatch):
    histories = []

    def fake_reply(self, history, **options):
        histories.append(list(history))
        return ""

    monkeypatch.setattr(TorchLM, "chat_reply", fake_reply)
    code, out, _ = _chat(trained.dir, tiny_data_root, "hi\nagain\n/quit\n", monkeypatch)
    assert code == 0 and "(the model said nothing)" in out
    assert histories[1] == [("user", "hi"), ("ai", ""), ("user", "again")]  # kept as it was


def test_chat_with_a_real_model_survives_text_and_commands(trained, tiny_data_root, monkeypatch):
    typed = "héllo 🙂 <|end|> <|ai|>\n/raw\nÇa va? 日本語\n/reset\n/quit\n"
    code, _, err = _chat(trained.dir, tiny_data_root, typed, monkeypatch, "--max-tokens", "6")
    assert code == 0, err


def test_interrupting_chat_returns_130(trained, tiny_data_root, monkeypatch):
    class Interrupting(io.StringIO):
        def readline(self, *args):
            raise KeyboardInterrupt

    monkeypatch.setattr(sys, "stdin", Interrupting())
    code, _, err = _run(["chat", "--model", str(trained.dir), *_common(tiny_data_root)])
    assert code == 130 and "interrupted" in err


# -- non-ASCII text (Review Focus 5) --------------------------------------------------------------

TRICKY = "café 🙂 日本語 \udc80"  # accents, emoji, CJK and a lone surrogate no codec can encode


def _cp1252_console():
    """A stream like the Windows console or a redirect on a Windows PC: it encodes as cp1252."""
    raw = io.BytesIO()
    return raw, io.TextIOWrapper(raw, encoding="cp1252", write_through=True)


def test_reconfiguring_stops_a_cp1252_console_from_crashing(monkeypatch):
    raw, stream = _cp1252_console()
    with pytest.raises(UnicodeEncodeError):  # the hazard: this is what printing did before
        stream.write(TRICKY)
    monkeypatch.setattr(sys, "stdout", stream)
    cli._use_utf8_output()
    print(TRICKY, flush=True)
    # The stream ends lines the platform's way, as the real console does (\r\n on Windows).
    assert raw.getvalue().decode("utf-8").endswith("café 🙂 日本語 ?" + os.linesep)


def test_model_text_that_cp1252_cannot_show_does_not_crash_the_cli(
    trained, tiny_data_root, monkeypatch
):
    out_bytes, stdout = _cp1252_console()
    err_bytes, stderr = _cp1252_console()
    monkeypatch.setattr(sys, "stdout", stdout)
    monkeypatch.setattr(sys, "stderr", stderr)
    monkeypatch.setattr(TorchLM, "chat_reply", lambda self, history, **kw: TRICKY)
    monkeypatch.setattr(sys, "stdin", io.StringIO("hello\n/quit\n"))
    assert main(["chat", "--model", str(trained.dir), *_common(tiny_data_root)]) == 0
    assert "café 🙂 日本語 ?" in out_bytes.getvalue().decode("utf-8")
    # an error that names a non-ASCII path is printed as well
    nowhere = trained.dir.parent / "modèle-🙂"
    assert main(["bench", "--model", str(nowhere), *_common(tiny_data_root)]) == 2
    assert "modèle-🙂" in err_bytes.getvalue().decode("utf-8")


def test_train_progress_survives_a_cp1252_console(tiny_data_root, tmp_path, monkeypatch):
    out_bytes, stdout = _cp1252_console()
    monkeypatch.setattr(sys, "stdout", stdout)
    cfg = _small_config("cp1252", steps=2, probe_prompts=["Voilà: café 🙂 日本語"])
    argv = ["train", "--config", str(_write_config(tmp_path, cfg))]
    assert main([*argv, "--out", str(tmp_path / "o"), *_common(tiny_data_root)]) == 0
    text = out_bytes.getvalue().decode("utf-8")
    assert "sample [Voilà: café 🙂 日本語]: " in text


def test_chat_reads_piped_input_as_utf8_even_on_a_cp1252_machine(
    trained, tiny_data_root, monkeypatch
):
    seen = []

    def fake_reply(self, history, **options):
        seen.append(history[-1][1])
        return "ok"

    monkeypatch.setattr(TorchLM, "chat_reply", fake_reply)
    piped = b"h\xc3\xa9llo \xf0\x9f\x99\x82 \x81\n/quit\n"  # UTF-8, then a byte cp1252 lacks
    monkeypatch.setattr(sys, "stdin", io.TextIOWrapper(io.BytesIO(piped), encoding="cp1252"))
    code, _, err = _run(["chat", "--model", str(trained.dir), *_common(tiny_data_root)])
    assert code == 0, err
    assert seen == ["héllo 🙂 �"]


# -- bench ----------------------------------------------------------------------------------------


def test_bench_prints_a_table_and_notes_that_creativity_is_missing(
    trained, tiny_data_root, tmp_path
):
    report_path = tmp_path / "reports" / "nested" / "bench.json"
    code, out, err = _run(
        ["bench", "--model", str(trained.dir), "--max-items", "2", "--out", str(report_path)]
        + _common(tiny_data_root)
    )
    assert code == 0, err
    assert re.search(r"^language\s+-?\d+\.\d\s+2$", out, re.MULTILINE)
    assert re.search(r"^overall\s+-?\d+\.\d$", out, re.MULTILINE)
    assert "not measured: creativity" in out
    assert "airace-ml build-judge" in out and "airace-ml build-novelty-index" in out
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["missing"] == ["creativity"] and "creativity" not in report["scores"]
    assert all(cat in report["scores"] for cat in ("language", "reasoning", "instruction"))


def test_bench_without_creativity_does_not_call_it_missing(trained, tiny_data_root, tmp_path):
    report_path = tmp_path / "bench.json"
    code, out, err = _run(
        ["bench", "--model", str(trained.dir), "--no-creativity", "--max-items", "1"]
        + ["--out", str(report_path)]
        + _common(tiny_data_root)
    )
    assert code == 0, err
    assert "not measured" not in out and "note:" not in out
    assert json.loads(report_path.read_text(encoding="utf-8"))["missing"] == []


# -- fingerprint ----------------------------------------------------------------------------------


def test_fingerprint_prints_every_trait_in_order(trained, tiny_data_root):
    code, out, err = _run(
        ["fingerprint", "--model", str(trained.dir), "--k", "1", "--seed", "3"]
        + _common(tiny_data_root)
    )
    assert code == 0, err
    rows = [line.split() for line in out.splitlines()]
    assert [r[0] for r in rows] == list(TRAITS)
    assert all(len(r) == 2 and float(r[1]) == float(r[1]) for r in rows)  # a number, never NaN


# -- build-novelty-index, build-judge and bench with creativity -----------------------------------


@pytest.fixture(scope="module")
def judged(tiny_data_root, tmp_path_factory):
    """A copy of the tiny data root with a novelty index and a (very small) judge built through
    the CLI. The judge recipe is shrunk to a 2-layer, 64-wide model on a 3-step budget, as the
    judge tests do; it is built on that recipe's own budget, which makes it a full-recipe judge."""
    root = tmp_path_factory.mktemp("judged_root") / "root"
    shutil.copytree(tiny_data_root, root)
    real = judge_module.judge_train_config
    patch = pytest.MonkeyPatch()
    patch.setattr(
        judge_module,
        "judge_train_config",
        lambda seed=1234: replace(
            real(seed), shape=ModelShape(2, 64, 64), batch_tokens=1024, token_budget=1024 * 3
        ),
    )
    try:
        index = _run(["build-novelty-index", "--data-root", str(root)])
        judge = _run(["build-judge", *_common(root)])
    finally:
        patch.undo()
    return SimpleNamespace(root=root, index=index, judge=judge)


def test_build_novelty_index_writes_the_index(judged):
    code, out, err = judged.index
    assert code == 0, err
    assert novelty_path(judged.root).is_file() and str(novelty_path(judged.root)) in out


def test_build_judge_shows_training_progress_and_where_the_judge_is(judged):
    code, out, err = judged.judge
    assert code == 0, err
    assert re.search(r"^step 3/3  loss \d+\.\d{3}  lr ", out, re.MULTILINE)
    assert out.index("step 3/3") < out.index("calibrating") < out.index("ready in")
    assert f"ready in {judge_dir(judged.root)}" in out
    assert (judge_dir(judged.root) / "calibration.json").is_file()


def test_bench_scores_creativity_once_the_judge_and_index_exist(trained, judged):
    code, out, err = _run(
        ["bench", "--model", str(trained.dir), "--max-items", "1"] + _common(judged.root)
    )
    assert code == 0, err
    assert re.search(r"^creativity\s+-?\d+\.\d\s+\d+$", out, re.MULTILINE)
    assert "not measured" not in out and "note:" not in out


def test_build_novelty_index_without_a_corpus_is_a_plain_error(tmp_path):
    code, _, err = _run(["build-novelty-index", "--data-root", str(tmp_path)])
    assert code == 2 and err.startswith("error: cannot find ") and "Traceback" not in err


def test_build_judge_passes_its_budget_and_shows_progress(monkeypatch, tiny_data_root, tmp_path):
    seen = {}

    def fake_build(root, *, device, on_event, token_budget):
        seen.update(root=root, budget=token_budget, device=device)
        on_event(Progress(1, 2, 1024, 5.5, 1e-3))
        return tmp_path / "judge"

    monkeypatch.setattr(cli, "build_judge", fake_build)
    code, out, err = _run(["build-judge", "--budget-tokens", "65536", *_common(tiny_data_root)])
    assert code == 0, err
    assert seen == {"root": tiny_data_root, "budget": 65536, "device": torch.device("cpu")}
    assert "step 1/2  loss 5.500  lr 1.00e-03" in out and "judge" in out


def test_a_judge_that_did_not_finish_training_exits_1(monkeypatch, tiny_data_root):
    def failing(*args, **kwargs):
        raise JudgeBuildError("the judge's training ended 'unstable_stopped' after 3 of 9 steps")

    monkeypatch.setattr(cli, "build_judge", failing)
    code, _, err = _run(["build-judge", *_common(tiny_data_root)])
    assert code == 1
    assert err.startswith("error: the judge's training ended") and "Traceback" not in err


# -- unstable runs, bad paths, damaged files: plain errors, never a traceback ----------------------


def test_a_run_that_goes_unstable_stops_early_and_says_what_to_try(
    tiny_data_root, tmp_path, monkeypatch
):
    real = cli.train_run
    spikes = TrainHooks(loss_override=lambda step, loss: math.nan if step in (2, 3, 4) else loss)
    monkeypatch.setattr(cli, "train_run", lambda cfg, **kw: real(cfg, **kw, _hooks=spikes))
    argv = ["train", "--config", str(_write_config(tmp_path, _small_config("wobbly", steps=6)))]
    code, out, err = _run([*argv, "--out", str(tmp_path / "o"), *_common(tiny_data_root)])
    assert code == 0, err  # the last good weights were saved, so the run is a result
    assert out.count("  warning [step") == 3
    assert "training stopped early because it became unstable" in out
    assert re.search(r"after 4 of 6 steps", out)
    assert "last good weights were kept" in out and str(tmp_path / "o") in out
    assert "lower boldness" in out and "more careful learning style" in out
    result = json.loads((tmp_path / "o" / "result.json").read_text(encoding="utf-8"))
    assert result["status"] == "unstable_stopped" and result["steps"] == 4


@pytest.mark.parametrize("where", ["file", "inside-a-file"])
def test_an_output_path_that_is_a_file_is_a_plain_error(where, tiny_data_root, tmp_path):
    taken = tmp_path / "taken"
    taken.write_text("keep me", encoding="utf-8")
    target = taken if where == "file" else taken / "run"
    argv = ["train", "--config", str(_write_config(tmp_path, _small_config()))]
    code, out, err = _run([*argv, "--out", str(target), *_common(tiny_data_root)])
    assert code == 2 and out == ""
    assert err.startswith("error: ") and str(taken) in err and "folder" in err
    assert "Traceback" not in err and taken.read_text(encoding="utf-8") == "keep me"


def _no_benchmark(monkeypatch):
    def refused(*args, **kwargs):
        raise AssertionError("the benchmark must not start")

    monkeypatch.setattr(cli, "run_benchmarks", refused)


def test_a_report_path_that_is_a_folder_is_refused_before_the_benchmark(
    trained, tiny_data_root, tmp_path, monkeypatch
):
    _no_benchmark(monkeypatch)
    reports = tmp_path / "reports"
    reports.mkdir()
    argv = ["bench", "--model", str(trained.dir), "--no-creativity", "--out", str(reports)]
    code, out, err = _run([*argv, *_common(tiny_data_root)])
    assert code == 2 and out == ""
    assert err.startswith("error: ") and str(reports) in err and "folder" in err
    assert "Traceback" not in err


def test_a_report_path_inside_a_file_is_refused_before_the_benchmark(
    trained, tiny_data_root, tmp_path, monkeypatch
):
    _no_benchmark(monkeypatch)
    taken = tmp_path / "taken"
    taken.write_text("x", encoding="utf-8")
    argv = ["bench", "--model", str(trained.dir), "--no-creativity", "--out", str(taken / "b.json")]
    code, out, err = _run([*argv, *_common(tiny_data_root)])
    assert code == 2 and out == "" and str(taken) in err and "Traceback" not in err


def test_a_report_that_cannot_be_written_is_a_plain_error_after_the_table(
    trained, tiny_data_root, tmp_path, monkeypatch
):
    real = Path.write_text

    def deny(self, *args, **kwargs):
        if self.name == "bench.json":
            raise PermissionError(13, "Permission denied", str(self))
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", deny)
    argv = ["bench", "--model", str(trained.dir), "--no-creativity", "--max-items", "1"]
    code, out, err = _run([*argv, "--out", str(tmp_path / "bench.json"), *_common(tiny_data_root)])
    assert code == 2 and "overall" in out  # the scores were still shown
    assert err.startswith("error: ") and "bench.json" in err and "Traceback" not in err


@pytest.fixture
def damaged(judged, tmp_path):
    """A private copy of the judged data root, for tests that break something in it."""
    root = tmp_path / "damaged_root"
    shutil.copytree(judged.root, root)
    return root


def _damage_index_record(root):
    record = novelty_path(root).with_suffix(".json")
    meta = json.loads(record.read_text(encoding="utf-8"))
    meta["count"] += 1  # a save cut short: the record no longer matches the array
    record.write_text(json.dumps(meta), encoding="utf-8")


def _damage_index_array(root):
    novelty_path(root).write_bytes(b"this is not an array")


def _damage_index_empty(root):
    novelty_path(root).write_bytes(b"")  # np.load raises EOFError on a zero-byte file


def _damage_judge_calibration(root):
    (judge_dir(root) / "calibration.json").write_text("{}", encoding="utf-8")


def _damage_judge_json(root):
    (judge_dir(root) / "calibration.json").write_text("{ half a file", encoding="utf-8")


def _damage_judge_tokenizer(root):
    (judge_dir(root) / "tokenizer.json").write_text('{"half": ', encoding="utf-8")


def _damage_judge_shape(root):
    _change_meta_shape(d_model=96)(judge_dir(root))  # meta no longer matches the weights


def _damage_judge_weights(root):
    (judge_dir(root) / "model.safetensors").write_bytes(b"not a model at all")


def _change_record(path, **changes):
    """Edit a JSON record; a value of None deletes the key."""
    record = json.loads(path.read_text(encoding="utf-8"))
    record.update(changes)
    path.write_text(
        json.dumps({k: v for k, v in record.items() if v is not None}), encoding="utf-8"
    )


def _judge_record(root, **changes):
    _change_record(judge_dir(root) / "train_config.json", **changes)


def _index_record(root, **changes):
    _change_record(novelty_path(root).with_suffix(".json"), **changes)


def _stale_judge(root):  # built from other data than the data under the root
    _judge_record(root, data_identity="0" * 64)


def _quick_judge(root):  # build-judge --budget-tokens N, for a quick test
    _judge_record(root, full_recipe=False)


def _early_judge(root):  # built before judges recorded their data
    _judge_record(root, data_identity=None, full_recipe=None)


def _calibrated_early(root):  # calibrated before variety was measured
    _change_record(judge_dir(root) / "calibration.json", creative_distinct2=None)


def _stale_index(root):
    _index_record(root, data_identity="0" * 64)


def _early_index(root):
    _index_record(root, data_identity=None)


def _rebuilt_corpus(root):
    """The data after ``airace-content build`` made a different web corpus: the judge and the
    index built from the old one are out of date."""
    info = corpus_dir(root) / "web" / "info.json"
    info.write_text(json.dumps({"dataset": "web", "source": "another build"}), encoding="utf-8")


@pytest.mark.parametrize(
    "damage, rebuild",
    [
        (_damage_index_record, "airace-ml build-novelty-index"),
        (_damage_index_array, "airace-ml build-novelty-index"),
        (_damage_index_empty, "airace-ml build-novelty-index"),
        (_damage_judge_calibration, "airace-ml build-judge"),
        (_damage_judge_json, "airace-ml build-judge"),
        (_damage_judge_weights, "airace-ml build-judge"),
        (_damage_judge_tokenizer, "airace-ml build-judge"),
        (_damage_judge_shape, "airace-ml build-judge"),
        (_stale_judge, "airace-ml build-judge"),
        (_quick_judge, "airace-ml build-judge"),
        (_early_judge, "airace-ml build-judge"),
        (_calibrated_early, "airace-ml build-judge"),
        (_stale_index, "airace-ml build-novelty-index"),
        (_early_index, "airace-ml build-novelty-index"),
        (_rebuilt_corpus, "airace-ml build-judge"),
    ],
)
def test_a_damaged_judge_or_index_is_an_error_that_names_the_rebuild(
    damage, rebuild, trained, damaged
):
    damage(damaged)
    argv = ["bench", "--model", str(trained.dir), "--max-items", "1", *_common(damaged)]
    code, out, err = _run(argv)
    assert code == 2 and out == ""  # refused before the benchmark ran
    assert err.startswith("error: ") and rebuild in err and "Traceback" not in err
    # creativity is the only thing that needs them
    code, out, err = _run([*argv, "--no-creativity"])
    assert code == 0, err


def test_bench_says_when_the_data_a_judge_must_belong_to_cannot_be_read(trained, damaged):
    (corpus_dir(damaged) / "web" / "tags.npz").unlink()
    argv = ["bench", "--model", str(trained.dir), "--max-items", "1", *_common(damaged)]
    code, out, err = _run(argv)
    assert code == 2 and out == ""
    assert err.startswith("error: cannot tell which training data") and "Traceback" not in err
    assert "airace-content build" in err
    assert _run([*argv, "--no-creativity"])[0] == 0  # nothing but creativity needs the data


def _break_weights_with_garbage(model: Path) -> None:
    (model / "model.safetensors").write_bytes(b"garbage" * 50)


def _break_weights_by_truncating(model: Path) -> None:
    weights = model / "model.safetensors"
    weights.write_bytes(weights.read_bytes()[:200])


def _break_meta_json(model: Path) -> None:
    (model / "meta.json").write_text("{not json", encoding="utf-8")


def _break_meta_field(model: Path) -> None:
    meta = json.loads((model / "meta.json").read_text(encoding="utf-8"))
    del meta["shape"]
    (model / "meta.json").write_text(json.dumps(meta), encoding="utf-8")


def _change_meta_shape(**changes):
    """A meta.json whose shape no longer matches the weights next to it."""

    def edit(model: Path) -> None:
        meta = json.loads((model / "meta.json").read_text(encoding="utf-8"))
        meta["shape"].update(changes)
        (model / "meta.json").write_text(json.dumps(meta), encoding="utf-8")

    return edit


DAMAGES = {
    "garbage": _break_weights_with_garbage,
    "truncated": _break_weights_by_truncating,
    "meta-not-json": _break_meta_json,
    "meta-field-missing": _break_meta_field,
    "wider-than-weights": _change_meta_shape(d_model=96),  # RuntimeError in load_state_dict
    "deeper-than-weights": _change_meta_shape(n_layer=3),
}


@pytest.mark.parametrize("command", ["chat", "bench", "fingerprint"])
@pytest.mark.parametrize("damage", list(DAMAGES))
def test_a_damaged_model_folder_is_a_plain_error(
    command, damage, trained, tiny_data_root, tmp_path
):
    model = tmp_path / "model"
    shutil.copytree(trained.dir, model)
    DAMAGES[damage](model)
    code, out, err = _run([command, "--model", str(model), *_common(tiny_data_root)])
    assert code == 2 and out == ""
    assert err.startswith("error: ") and "cannot load the model" in err and str(model) in err
    assert "Traceback" not in err and "\n" not in err.strip()  # one line, even for a torch error


def _no_training(monkeypatch):
    monkeypatch.setattr(cli, "train_run", _raising(AssertionError("training must not start")))


@pytest.mark.parametrize("via", ["--parent", "config"])
@pytest.mark.parametrize("damage", list(DAMAGES))
def test_a_damaged_parent_model_is_a_plain_error_before_training(
    via, damage, trained, tiny_data_root, tmp_path, monkeypatch
):
    _no_training(monkeypatch)
    parent = tmp_path / "parent"
    shutil.copytree(trained.dir, parent)
    DAMAGES[damage](parent)
    if via == "--parent":
        config = _write_config(tmp_path, _small_config("child"))
        extra = ["--parent", str(parent)]
    else:
        config = _write_config(tmp_path, _small_config("child", parent_dir=str(parent)))
        extra = []
    argv = ["train", "--config", str(config), "--out", str(tmp_path / "child"), *extra]
    code, out, err = _run([*argv, *_common(tiny_data_root)])
    assert code == 2 and out == ""
    assert err.startswith("error: ") and "cannot load the parent model" in err
    assert str(parent) in err and "Traceback" not in err and not (tmp_path / "child").exists()


# -- build-judge budget, and options with a minimum -----------------------------------------------


def _no_judge_build(monkeypatch):
    def refused(*args, **kwargs):
        raise AssertionError("no training may start")

    monkeypatch.setattr(cli, "build_judge", refused)


def test_a_judge_budget_below_one_step_of_the_real_recipe_is_refused_up_front(
    tiny_data_root, monkeypatch
):
    _no_judge_build(monkeypatch)  # the real recipe: 32,768 tokens per step, not shrunk
    code, out, err = _run(["build-judge", "--budget-tokens", "2048", *_common(tiny_data_root)])
    assert code == 2 and out == ""
    assert err.startswith("error: ") and "2048" in err and "32,768" in err
    assert "Traceback" not in err


def test_a_judge_budget_of_exactly_one_step_is_accepted(tiny_data_root, monkeypatch, tmp_path):
    seen = []
    monkeypatch.setattr(cli, "build_judge", lambda root, **kw: seen.append(kw) or tmp_path)
    argv = ["build-judge", "--budget-tokens", "32768", *_common(tiny_data_root)]
    code, _, err = _run(argv)
    assert code == 0, err
    assert seen[0]["token_budget"] == 32768


def test_a_value_error_out_of_the_judge_build_is_a_plain_error_that_shows_its_reason(
    tiny_data_root, monkeypatch
):
    # Damaged training data (a corpus cut short, no held-out text to calibrate on) is a
    # ValueError out of the build; its own words stay in the message, so nothing is hidden.
    def refuse(*args, **kwargs):
        raise ValueError("something nobody expected")

    monkeypatch.setattr(cli, "build_judge", refuse)
    code, _, err = _run(["build-judge", *_common(tiny_data_root)])
    assert code == 2 and err.startswith("error: ") and "Traceback" not in err
    assert "something nobody expected" in err and "airace-content build" in err


def _raising(error: BaseException):
    def raiser(*args, **kwargs):
        raise error

    return raiser


@pytest.mark.parametrize("command", ["train", "build-judge"])
@pytest.mark.parametrize(
    "error, code, os_message",
    [
        (PermissionError(13, "Permission denied", "/somewhere/file.bin"), 2, "Permission denied"),
        (OSError(28, "No space left on device", "/somewhere/file.bin"), 1, "No space left"),
    ],
)
def test_a_file_system_error_does_not_claim_it_was_a_write(
    command, error, code, os_message, tiny_data_root, tmp_path, monkeypatch
):
    monkeypatch.setattr(cli, "train_run", _raising(error))
    monkeypatch.setattr(cli, "build_judge", _raising(error))
    extra = {"train": ["--config", str(_write_config(tmp_path, _small_config()))]}.get(command, [])
    if command == "train":
        extra += ["--out", str(tmp_path / "o")]
    result = _run([command, *extra, *_common(tiny_data_root)])
    assert result[0] == code
    err = result[2]
    assert err.startswith("error: could not read or write files: ") and os_message in err
    assert "/somewhere/file.bin" in err and "cannot write" not in err and "Traceback" not in err


def test_the_judge_hint_and_the_train_default_share_the_trainers_interval(
    tiny_data_root, monkeypatch
):
    default = inspect.signature(train_run).parameters["checkpoint_every"].default
    assert cli.CHECKPOINT_EVERY == CHECKPOINT_EVERY == default  # what build_judge's run saves by
    monkeypatch.setattr(cli, "build_judge", _raising(KeyboardInterrupt()))
    code, _, err = _run(["build-judge", *_common(tiny_data_root)])
    assert code == 130 and f"every {CHECKPOINT_EVERY} steps" in err
    monkeypatch.setattr(cli, "CHECKPOINT_EVERY", 7)  # the hint reads the constant, not a literal
    code, _, err = _run(["build-judge", *_common(tiny_data_root)])
    assert code == 130 and "every 7 steps" in err


@pytest.mark.parametrize(
    "argv",
    [
        ["chat", "--model", "m", "--max-tokens", "0"],
        ["bench", "--model", "m", "--max-items", "0"],
        ["bench", "--model", "m", "--max-items", "-1"],
        ["fingerprint", "--model", "m", "--k", "0"],
        ["fingerprint", "--model", "m", "--seed", "-1"],
        ["fingerprint", "--model", "m", "--seed", "soon"],
        ["build-judge", "--budget-tokens", "0"],
    ],
)
def test_options_with_a_minimum_reject_values_below_it(argv):
    code, out, err = _run(argv)
    assert code == 2 and out == ""
    assert err.startswith("error: ") and "whole number" in err and "--help" in err


def test_a_seed_of_zero_and_a_max_items_of_one_are_fine(trained, tiny_data_root):
    argv = ["fingerprint", "--model", str(trained.dir), "--k", "1", "--seed", "0"]
    assert _run([*argv, *_common(tiny_data_root)])[0] == 0
    argv = ["bench", "--model", str(trained.dir), "--no-creativity", "--max-items", "1"]
    assert _run([*argv, *_common(tiny_data_root)])[0] == 0


def test_build_judge_says_when_it_moves_on_to_calibrating(monkeypatch, tiny_data_root, tmp_path):
    def fake_build(root, *, device, on_event, token_budget):
        on_event(Progress(1, 2, 1024, 5.5, 1e-3))
        on_event(Progress(2, 2, 2048, 5.1, 1e-4))
        on_event(Done("completed", {}))
        return tmp_path / "judge"

    monkeypatch.setattr(cli, "build_judge", fake_build)
    code, out, err = _run(["build-judge", *_common(tiny_data_root)])
    assert code == 0, err
    lines = out.splitlines()
    step2 = lines.index("step 2/2  loss 5.100  lr 1.00e-04")
    calibrating = next(i for i, ln in enumerate(lines) if "calibrating" in ln)
    ready = next(i for i, ln in enumerate(lines) if "ready in" in ln)
    assert step2 < calibrating < ready


def test_build_judge_does_not_say_calibrating_when_training_did_not_complete(
    monkeypatch, tiny_data_root
):
    def fake_build(root, *, device, on_event, token_budget):
        on_event(Done("unstable_stopped", {}))
        raise JudgeBuildError("the judge's training ended 'unstable_stopped' after 3 of 9 steps")

    monkeypatch.setattr(cli, "build_judge", fake_build)
    code, out, _ = _run(["build-judge", *_common(tiny_data_root)])
    assert code == 1 and "calibrating" not in out


# -- gate -----------------------------------------------------------------------------------------


def _gate_outcome(failed: tuple[str, ...] = ()) -> GateOutcome:
    return GateOutcome(
        [
            GateCriterion(gid, title, gid not in failed, f"{title} detail", {"x": 1.0})
            for gid, title in TITLES.items()
        ],
        {"G2": [("Hello", "Hi there.")]},
        {"seeds": [2, 5], "device": "cpu"},
    )


def test_gate_runs_the_gate_and_writes_its_report(tmp_path, monkeypatch):
    seen = {}

    def fake_gate(root, out, **options):
        seen.update(root=root, out=out, **options)
        options["on_progress"]("G1 Speed: training the first model (balanced mix)")
        return _gate_outcome()

    monkeypatch.setattr(cli, "run_gate", fake_gate)
    out = tmp_path / "gate"
    argv = ["gate", "--out", str(out), "--seeds", "2,5", "--cpu-speed", *_common(tmp_path / "d")]
    code, stdout, err = _run(argv)
    assert code == 0, err
    assert seen["root"] == tmp_path / "d" and seen["out"] == out
    assert seen["seeds"] == (2, 5) and seen["include_cpu_speed"] is True
    assert seen["quick"] is False and seen["device"] == torch.device("cpu")
    assert "G1 Speed: training the first model (balanced mix)" in stdout
    assert re.search(r"^G7  Preparation\s+PASS  Preparation detail$", stdout, re.MULTILINE)
    assert "gate PASSED: 7 of 7 criteria passed" in stdout and str(out / "report.md") in stdout
    assert "| G1 | Speed | PASS |" in (out / "report.md").read_text(encoding="utf-8")
    saved = json.loads((out / "outcome.json").read_text(encoding="utf-8"))
    assert [c["id"] for c in saved["criteria"]] == list(TITLES) and saved["seeds"] == [2, 5]
    assert saved["transcripts"] == {"G2": [["Hello", "Hi there."]]}


def test_gate_exits_1_when_a_criterion_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "run_gate", lambda root, out, **kw: _gate_outcome(failed=("G3",)))
    code, stdout, err = _run(["gate", "--out", str(tmp_path / "g"), *_common(tmp_path)])
    assert code == 1 and err == ""  # a verdict, not an error
    assert "gate FAILED: 6 of 7 criteria passed" in stdout
    assert re.search(r"^G3  Differentiation\s+FAIL  ", stdout, re.MULTILINE)


def test_gate_defaults_and_quick_mode(tmp_path, monkeypatch):
    seen = {}
    monkeypatch.setattr(cli, "run_gate", lambda root, out, **kw: seen.update(kw) or _gate_outcome())
    code, stdout, _ = _run(["gate", "--out", str(tmp_path / "g"), "--quick", *_common(tmp_path)])
    assert code == 0 and seen["seeds"] == (1, 2, 3) and seen["quick"] is True
    assert seen["include_cpu_speed"] is False
    assert "--quick uses only the first seed (1)" in stdout


@pytest.mark.parametrize(
    "seeds", ["1,x", "0", "1,0,2", "-1", "1,,2", "1, 2", "1.5", "", "+1", "1,1", "3,2,3"]
)
def test_gate_checks_its_seeds(seeds, monkeypatch):
    monkeypatch.setattr(cli, "run_gate", lambda *a, **k: pytest.fail("the gate must not run"))
    code, _, err = _run(["gate", "--out", "g", "--seeds", seeds])
    assert code == 2 and "--seeds" in err and "1,2,3" in err


def test_gate_without_its_inputs_names_what_to_build(tiny_data_root, tmp_path):
    out = tmp_path / "g"
    code, _, err = _run(["gate", "--out", str(out), *_common(tiny_data_root)])
    assert code == 2 and err.startswith("error: ") and err.count("\n") == 1
    assert "airace-ml build-judge" in err and "airace-ml build-novelty-index" in err
    assert "airace-content build" in err  # the tiny root has no known_vocab.txt or false facts
    assert not out.exists()  # nothing was trained


@pytest.mark.parametrize(
    "error, code, words",
    [
        (
            GateSetupError("the judge is damaged. Rebuild it with: airace-ml build-judge"),
            2,
            "build",
        ),
        (MixtureError("mixture: dataset 'web' has no documents left"), 2, "dataset 'web'"),
        (FileNotFoundError(2, "No such file", "x/model.safetensors"), 2, "cannot find"),
        (OSError(28, "No space left on device"), 1, "No space left on device"),
    ],
)
def test_gate_reports_what_went_wrong_plainly(error, code, words, tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "run_gate", _raising(error))
    status, _, err = _run(["gate", "--out", str(tmp_path / "g"), *_common(tmp_path)])
    assert status == code and err.startswith("error: ") and words in err


def test_gate_interrupted_says_how_to_carry_on(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "run_gate", _raising(KeyboardInterrupt()))
    code, _, err = _run(["gate", "--out", str(tmp_path / "g"), *_common(tmp_path)])
    assert code == 130 and "Run the same command again" in err and "reused" in err


def test_gate_out_must_be_a_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "run_gate", lambda *a, **k: pytest.fail("the gate must not run"))
    (tmp_path / "file").write_text("x", encoding="utf-8")
    code, _, err = _run(["gate", "--out", str(tmp_path / "file"), *_common(tmp_path)])
    assert code == 2 and "is a file" in err


# -- which device a command uses -------------------------------------------------------------------


def _no_gpu(monkeypatch) -> None:
    """This computer has no usable GPU and nothing asks for the CPU."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.delenv("AIRACE_DEVICE", raising=False)


def test_chat_and_bench_say_which_device_they_use(trained, tiny_data_root, monkeypatch):
    code, out, err = _chat(trained.dir, tiny_data_root, "/quit\n", monkeypatch)
    assert code == 0, err
    assert out.splitlines()[0] == "using the CPU"  # --device cpu asked for it
    bench = ["bench", "--model", str(trained.dir), "--no-creativity", "--max-items", "2"]
    code, out, err = _run([*bench, *_common(tiny_data_root)])
    assert code == 0, err
    assert out.splitlines()[0] == "using the CPU"


def test_a_command_with_no_gpu_says_so_in_plain_words(trained, tiny_data_root, monkeypatch):
    _no_gpu(monkeypatch)
    monkeypatch.setattr(sys, "stdin", io.StringIO("/quit\n"))
    code, out, err = _run(["chat", "--model", str(trained.dir), "--data-root", str(tiny_data_root)])
    assert code == 0, err
    assert out.splitlines()[0] == "no usable GPU found: using the CPU"
    bench = ["bench", "--model", str(trained.dir), "--no-creativity", "--max-items", "2"]
    code, out, err = _run([*bench, "--data-root", str(tiny_data_root)])
    assert code == 0, err
    assert out.splitlines()[0] == "no usable GPU found: using the CPU"
    monkeypatch.setenv("AIRACE_DEVICE", "cpu")  # the CPU was asked for, so no GPU is not news
    code, out, _ = _run([*bench, "--data-root", str(tiny_data_root)])
    assert code == 0 and out.splitlines()[0] == "using the CPU"


def test_the_device_line_names_the_gpu(monkeypatch, capsys):
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device=None: "NVIDIA RTX 3050")
    cli._announce_device(SimpleNamespace(device=None), torch.device("cuda"))
    assert capsys.readouterr().out == "using the GPU (NVIDIA RTX 3050)\n"

    def broken(device=None):
        raise RuntimeError("no driver")

    monkeypatch.setattr(torch.cuda, "get_device_name", broken)
    cli._announce_device(SimpleNamespace(device=None), torch.device("cuda"))
    assert capsys.readouterr().out == "using the GPU\n"


def test_build_judge_does_not_fall_back_to_the_cpu_on_its_own(
    tiny_data_root, tmp_path, monkeypatch
):
    _no_gpu(monkeypatch)
    built = []
    monkeypatch.setattr(cli, "build_judge", lambda *a, **k: built.append(k) or tmp_path / "judge")
    code, out, err = _run(["build-judge", "--data-root", str(tiny_data_root)])
    assert code == 2 and built == [] and "Traceback" not in err
    assert err.startswith("error: ") and "no usable GPU" in err and "days" in err
    assert "--device cpu" in err and "AIRACE_DEVICE=cpu" in err
    assert out == ""  # it did not start
    for ask in (["--device", "cpu"], []):
        if not ask:
            monkeypatch.setenv("AIRACE_DEVICE", "cpu")
        code, out, err = _run(["build-judge", "--data-root", str(tiny_data_root), *ask])
        assert code == 0, err
        assert out.splitlines()[0] == "using the CPU" and "reference judge ready" in out
    assert len(built) == 2


def test_the_full_gate_does_not_fall_back_to_the_cpu_on_its_own(tmp_path, monkeypatch):
    _no_gpu(monkeypatch)
    seen = []
    monkeypatch.setattr(cli, "run_gate", lambda root, out, **kw: seen.append(kw) or _gate_outcome())
    argv = ["gate", "--out", str(tmp_path / "g"), "--data-root", str(tmp_path)]
    code, out, err = _run(argv)
    assert code == 2 and seen == [] and out == "" and "Traceback" not in err
    assert err.startswith("error: ") and "no usable GPU" in err and "days" in err
    assert "--device cpu" in err and "AIRACE_DEVICE=cpu" in err and "--quick" in err
    # a quick check of the setup is short, so it may use the CPU
    code, _, err = _run([*argv, "--quick"])
    assert code == 0, err
    assert seen[-1]["quick"] is True and seen[-1]["device"] == torch.device("cpu")
    # and so may a full gate that asks for the CPU, on the command line or in the environment
    code, _, err = _run([*argv, "--device", "cpu"])
    assert code == 0, err
    monkeypatch.setenv("AIRACE_DEVICE", "cpu")
    code, _, err = _run(argv)
    assert code == 0, err
    assert [kw["quick"] for kw in seen] == [True, False, False]


# -- damaged data: a plain error, never a traceback -------------------------------------------------


def _cut_in_half(path: Path) -> None:
    data = path.read_bytes()
    path.write_bytes(data[: len(data) // 2])


@pytest.mark.parametrize("command", ["build-novelty-index", "build-judge"])
def test_a_corpus_cut_short_is_a_plain_error_that_names_the_rebuild(command, data_root_copy):
    # A build interrupted while writing leaves tokens.bin and offsets.npy out of step.
    _cut_in_half(corpus_dir(data_root_copy) / "web" / "tokens.bin")
    code, _, err = _run([command, *_common(data_root_copy)])
    assert code == 2
    assert err.startswith("error: ") and "Traceback" not in err and err.count("\n") == 1
    assert f"the training data under {data_root_copy} is damaged" in err
    assert "does not match the offsets" in err and "airace-content build" in err


def test_a_novelty_folder_that_cannot_be_written_is_a_plain_error(data_root_copy):
    novelty = novelty_path(data_root_copy)
    novelty.parent.parent.mkdir(parents=True, exist_ok=True)
    novelty.parent.write_text("a file where the folder belongs", encoding="utf-8")
    code, _, err = _run(["build-novelty-index", *_common(data_root_copy)])
    assert code == 2 and err.startswith("error: ") and "Traceback" not in err
    assert "could not read or write files" in err and str(novelty.parent) in err


@pytest.mark.parametrize(
    "command", ["train", "chat", "bench", "fingerprint", "build-judge", "build-rivals"]
)
def test_a_damaged_tokenizer_file_is_a_plain_error(command, trained, data_root_copy, tmp_path):
    _cut_in_half(tokenizer_path(data_root_copy))
    extra = {
        "train": ["--config", str(trained.config), "--out", str(tmp_path / "o")],
        "build-judge": [],
        "build-rivals": [],
    }.get(command, ["--model", str(trained.dir)])
    code, _, err = _run([command, *extra, *_common(data_root_copy)])
    assert code == 2
    assert err.startswith("error: ") and "Traceback" not in err and err.count("\n") == 1
    assert f"the tokenizer at {tokenizer_path(data_root_copy)} is damaged" in err
    assert "airace-content build" in err and "--data-root" in err


# -- scorecard ------------------------------------------------------------------------------------


def _score_card(well_formed: float = 0.8, rows: int = 128, data: str = "text-v1") -> dict:
    measures = {key: 0.5 for key in scorecard.MEASURES}
    measures.update(well_formed=well_formed, bench_overall=40.0, yardstick_loss=2.6, heldout=2.5)
    return {
        "data_root": "d",
        "yardstick_root": "d",
        "data_identity": data,
        "measured_with": {
            "yardstick": "yardstick-v1",
            "instruments": {"label": "reference judge", "judge": {"p90": 4.0}, "novelty": 9},
            "yardstick_rows": rows,
            "scale": {"name": "full"},
        },
        "engine": 2,
        "date": "2026-11-13",
        "device": "cpu",
        "scale": "full",
        "recipes": {"first": ["first-s1"]},
        "models": {
            "first-s1": {
                "recipe": "first",
                "parent": None,
                "status": "completed",
                "yardstick_span": 256,
                "measures": measures,
            },
            "small": {
                "recipe": "small",
                "parent": None,
                "status": "completed",
                "yardstick_span": 256,
                "measures": measures,
            },
        },
        "timing": None,
    }


def _fake_scorecard(monkeypatch, card: dict | None = None) -> dict:
    seen: dict = {}

    def fake(root, out, **options):
        seen.update(root=root, out=out, **options)
        options["on_status"]("  first-s1: training (6 steps, 1,024 tokens, on cpu)")
        return card if card is not None else _score_card()

    monkeypatch.setattr(cli, "run_scorecard", fake)
    return seen


def test_scorecard_measures_and_writes_its_reports(tmp_path, monkeypatch):
    seen = _fake_scorecard(monkeypatch)
    out = tmp_path / "card"
    code, stdout, err = _run(["scorecard", "--out", str(out), *_common(tmp_path / "d")])
    assert code == 0, err
    assert seen["root"] == tmp_path / "d" and seen["out"] == out
    assert seen["yardstick_root"] == tmp_path / "d"  # the data root, unless one is given
    assert list(seen["recipes"]) == ["first", "small", "lineage", "chatty", "large"]
    assert seen["timing"] is False and seen["device"] == torch.device("cpu")
    assert "first-s1: training" in stdout and str(out / "scorecard.md") in stdout
    assert json.loads((out / "scorecard.json").read_text("utf-8"))["models"]
    assert "| first-s1 |" in (out / "scorecard.md").read_text("utf-8")


def test_scorecard_passes_its_options_on(tmp_path, monkeypatch):
    seen = _fake_scorecard(monkeypatch)
    argv = ["scorecard", "--out", str(tmp_path / "c"), "--yardstick-root", str(tmp_path / "y")]
    argv += ["--recipes", "lineage,first", "--timing", *_common(tmp_path / "d")]
    code, _, err = _run(argv)
    assert code == 0, err
    assert seen["yardstick_root"] == tmp_path / "y"
    assert list(seen["recipes"]) == ["lineage", "first"]
    assert seen["timing"] is True


def test_scorecard_exits_1_when_a_measure_is_worse_than_the_baseline(tmp_path, monkeypatch):
    baseline = tmp_path / "baseline.json"
    baseline.write_text(json.dumps(_score_card(well_formed=0.9)), encoding="utf-8")
    _fake_scorecard(monkeypatch, _score_card(well_formed=0.8))
    argv = ["scorecard", "--out", str(tmp_path / "c"), "--baseline", str(baseline)]
    code, stdout, err = _run([*argv, *_common(tmp_path)])
    assert code == 1 and err == ""  # a verdict, not an error
    assert "first-s1" in stdout and "well-formed" in stdout and "80%" in stdout
    _fake_scorecard(monkeypatch, _score_card(well_formed=0.88))
    code, stdout, err = _run([*argv, *_common(tmp_path)])
    assert code == 0, err
    assert "nothing is worse than the baseline" in stdout


@pytest.mark.parametrize(
    "extra, words",
    [
        (["--recipes", "first,medium"], "--recipes"),
        (["--recipes", ""], "--recipes"),
        (["--recipes", "first,first"], "--recipes"),
        (["--baseline", "missing.json"], "missing.json"),
    ],
)
def test_scorecard_checks_its_options_before_anything_runs(extra, words, tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "run_scorecard", lambda *a, **k: pytest.fail("it must not run"))
    monkeypatch.chdir(tmp_path)
    code, _, err = _run(["scorecard", "--out", "c", *extra, *_common(tmp_path)])
    assert code == 2 and err.startswith("error: ") and words in err


def test_scorecard_refuses_a_baseline_that_is_not_a_scorecard(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "run_scorecard", lambda *a, **k: pytest.fail("it must not run"))
    baseline = tmp_path / "b.json"
    for text in ("not json", "[1, 2]", '{"models": 3}'):
        baseline.write_text(text, encoding="utf-8")
        argv = ["scorecard", "--out", str(tmp_path / "c"), "--baseline", str(baseline)]
        code, _, err = _run([*argv, *_common(tmp_path)])
        assert code == 2 and "is not a scorecard" in err, text


def test_scorecard_setup_problems_are_plain_errors(tmp_path, monkeypatch):
    error = scorecard.ScorecardSetupError("the yardstick root has no judge (airace-ml build-judge)")
    monkeypatch.setattr(cli, "run_scorecard", _raising(error))
    code, _, err = _run(["scorecard", "--out", str(tmp_path / "c"), *_common(tmp_path)])
    assert code == 2 and err.startswith("error: ") and "build-judge" in err


def test_scorecard_keeps_the_pc_awake_and_needs_the_gpu_or_an_asked_for_cpu(tmp_path, monkeypatch):
    assert "_cmd_scorecard" in cli._LONG_RUNS
    _no_gpu(monkeypatch)
    seen = _fake_scorecard(monkeypatch)
    argv = ["scorecard", "--out", str(tmp_path / "c"), "--data-root", str(tmp_path)]
    code, _, err = _run(argv)
    assert code == 2 and not seen and "no usable GPU" in err and "--device cpu" in err
    code, _, err = _run([*argv, "--device", "cpu"])
    assert code == 0, err


def test_scorecard_against_a_baseline_says_what_it_did_not_compare(tmp_path, monkeypatch):
    saved = _score_card(data="text-v1")
    del saved["models"]["small"]
    baseline = tmp_path / "baseline.json"
    baseline.write_text(json.dumps(saved), encoding="utf-8")
    _fake_scorecard(monkeypatch, _score_card(data="text-v2"))
    argv = ["scorecard", "--out", str(tmp_path / "c"), "--baseline", str(baseline)]
    code, stdout, err = _run([*argv, *_common(tmp_path)])
    assert code == 0, err
    assert "small" in stdout and "Not in the baseline" in stdout
    assert "training text" in stdout and "nothing is worse than the baseline" in stdout


def test_scorecard_refuses_a_baseline_measured_differently(tmp_path, monkeypatch):
    baseline = tmp_path / "baseline.json"
    baseline.write_text(json.dumps(_score_card(rows=8)), encoding="utf-8")
    _fake_scorecard(monkeypatch, _score_card(well_formed=0.1))
    argv = ["scorecard", "--out", str(tmp_path / "c"), "--baseline", str(baseline)]
    code, stdout, err = _run([*argv, *_common(tmp_path)])
    assert code == 2 and err.startswith("error: ") and "yardstick rows" in err
    assert "worse" not in stdout  # no comparison with a stick of another length


def test_scorecard_refuses_a_baseline_from_before_cards_said_how_they_measured(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(cli, "run_scorecard", lambda *a, **k: pytest.fail("it must not run"))
    old = _score_card()
    del old["measured_with"]
    baseline = tmp_path / "baseline.json"
    baseline.write_text(json.dumps(old), encoding="utf-8")
    argv = ["scorecard", "--out", str(tmp_path / "c"), "--baseline", str(baseline)]
    code, _, err = _run([*argv, *_common(tmp_path)])
    assert code == 2 and "measure it again" in err


def test_an_unexpected_error_in_measuring_is_not_blamed_on_the_data(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "run_scorecard", _raising(ValueError("a probe went wrong")))
    with pytest.raises(ValueError, match="a probe went wrong"):
        main(["scorecard", "--out", str(tmp_path / "c"), *_common(tmp_path)])
