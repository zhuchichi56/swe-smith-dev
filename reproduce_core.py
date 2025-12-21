#!/usr/bin/env python3
"""
Self-contained reproduction of SWE-smith core logic with real repos, Docker harness,
and litellm-powered issue/bug generation.

This file consolidates logic from:
- swesmith/bug_gen/llm/modify.py
- swesmith/bug_gen/llm/rewrite.py
- swesmith/bug_gen/procedural/generate.py
- swesmith/bug_gen/utils.py
- swesmith/bug_gen/collect_patches.py
- swesmith/issue_gen/generate.py
- swesmith/issue_gen/utils.py
- swesmith/harness/utils.py
- swesmith/harness/valid.py
- swesmith/harness/gather.py
- swesmith/constants.py

It uses real SWE-smith repo profiles and Docker evaluation, and calls litellm
(assumes API keys are configured in the environment).
"""

from __future__ import annotations

import argparse
import dataclasses
import fnmatch
import json
import logging
import os
import random
import shutil
import subprocess
import threading
import traceback
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import docker
import jinja2
import litellm
import yaml
from datasets import load_dataset
from dotenv import load_dotenv
from docker.models.containers import Container
from litellm.cost_calculator import completion_cost
from litellm.utils import get_token_count
from tqdm import tqdm
from tqdm.auto import tqdm as tqdm_auto
from tqdm.contrib.logging import logging_redirect_tqdm
from unidiff import PatchSet

from inference_utils import get_client

from swebench.harness.constants import (
    APPLY_PATCH_FAIL,
    APPLY_PATCH_PASS,
    DOCKER_PATCH,
    DOCKER_USER,
    DOCKER_WORKDIR,
    FAIL_TO_PASS,
    KEY_INSTANCE_ID,
    KEY_PREDICTION,
    LOG_INSTANCE,
    LOG_REPORT,
    LOG_TEST_OUTPUT,
    RUN_EVALUATION_LOG_DIR,
    TESTS_TIMEOUT,
    UTF8,
    PASS_TO_PASS,
)
from swebench.harness.docker_build import close_logger, setup_logger
from swebench.harness.docker_utils import (
    cleanup_container,
    copy_to_container,
    exec_run_with_timeout,
)
from swebench.harness.utils import EvaluationError
from swesmith.constants import (
    GIT_APPLY_CMDS,
    HF_DATASET,
    KEY_PATCH,
    KEY_TIMED_OUT,
    LOG_DIR_BUG_GEN,
    LOG_DIR_ISSUE_GEN,
    LOG_DIR_RUN_VALIDATION,
    LOG_DIR_TASKS,
    LOG_TEST_OUTPUT_PRE_GOLD,
    PREFIX_BUG,
    PREFIX_METADATA,
    REF_SUFFIX,
    TEMP_PATCH,
    TEST_OUTPUT_END,
    TEST_OUTPUT_START,
    BugRewrite,
    CodeEntity,
)
from swesmith.profiles import registry
from swesmith.bug_gen.procedural import MAP_EXT_TO_MODIFIERS
from swesmith.bug_gen.procedural.base import ProceduralModifier


PROMPT_KEYS = ["system", "demonstration", "instance"]

logging.getLogger("LiteLLM").setLevel(logging.WARNING)
litellm.drop_params = True
litellm.suppress_debug_info = True

load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


# === Bug-gen utilities (from swesmith/bug_gen/utils.py) ===


def apply_code_change(candidate: CodeEntity, bug: BugRewrite) -> None:
    """Replaces lines in a file between start_line and end_line (inclusive) with replacement_code."""
    with open(candidate.file_path, "r", encoding="utf-8") as file:
        lines = file.readlines()
    if (
        candidate.line_start < 1
        or candidate.line_end > len(lines)
        or candidate.line_start > candidate.line_end
    ):
        raise ValueError("Invalid line range specified.")
    change = [
        f"{' ' * candidate.indent_level * candidate.indent_size}{x}"
        if len(x.strip()) > 0
        else x
        for x in bug.rewrite.splitlines(keepends=True)
    ]

    curr_last_line = lines[candidate.line_end - 1]
    num_newlines = len(curr_last_line) - len(curr_last_line.rstrip("\n"))
    change[-1] = change[-1].rstrip("\n") + "\n" * num_newlines

    with open(candidate.file_path, "w", encoding="utf-8") as file:
        file.writelines(
            (lines[: candidate.line_start - 1] + change + lines[candidate.line_end :])
        )


def apply_patches(repo: str, patch_files: list[str]) -> str | None:
    """Apply multiple patches to a target local directory, and get the combined patch."""
    cwd = os.getcwd()
    os.chdir(repo)
    try:
        for patch_file in patch_files:
            subprocess.run(
                ["git", "apply", os.path.join("..", patch_file)],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        patch = get_patch(os.getcwd(), reset_changes=True)

        with open(TEMP_PATCH, "w", encoding="utf-8") as f:
            f.write(patch)
        subprocess.run(["git", "apply", TEMP_PATCH], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return patch
    except subprocess.CalledProcessError:
        return None
    finally:
        if os.path.exists(TEMP_PATCH):
            os.remove(TEMP_PATCH)
        subprocess.run(["git", "-C", ".", "reset", "--hard"], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        subprocess.run(["git", "clean", "-fdx"], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        os.chdir(cwd)


def get_bug_directory(log_dir: Path, candidate: CodeEntity) -> Path:
    """Get the bug directory path for a given candidate."""
    signature_hash = __import__("hashlib").sha256(candidate.signature.encode()).hexdigest()[:8]
    return (
        log_dir
        / candidate.file_path.replace("/", "__")
        / f"{candidate.name}_{signature_hash}"
    )


def get_patch(repo: str, reset_changes: bool = False) -> str | None:
    """Get the patch for the current changes in a Git repository."""
    if (
        not os.path.isdir(repo)
        or subprocess.run(
            ["git", "-C", repo, "status"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        ).returncode
        != 0
    ):
        raise FileNotFoundError(f"'{repo}' is not a valid Git repository.")

    subprocess.run(["git", "-C", repo, "add", "-A"], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    patch = subprocess.run(
        ["git", "-C", repo, "diff", "--staged"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    if len(patch.strip()) == 0:
        return None
    for cleanup_cmd in [
        f"git -C {repo} restore --staged .",
        f"git -C {repo} reset --hard",
        f"git -C {repo} clean -fdx",
    ]:
        subprocess.run(cleanup_cmd.split(), check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    patch_file = os.path.join(repo, TEMP_PATCH)
    with open(patch_file, "w", encoding="utf-8") as f:
        f.write(patch)
    subprocess.run(["git", "-C", repo, "apply", TEMP_PATCH], check=True)
    if reset_changes:
        subprocess.run(["git", "-C", repo, "reset", "--hard"], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        subprocess.run(["git", "-C", repo, "clean", "-fdx"], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return patch


# === LLM helpers (from swesmith/bug_gen/llm/utils.py) ===


def extract_code_block(text: str) -> str:
    pattern = r"```(?:\w+)?\n(.*?)```"
    match = __import__("re").search(pattern, text, __import__("re").DOTALL)
    return match.group(1).strip() if match else ""


def _is_context_window_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return (
        "context_length" in msg
        or "context window" in msg
        or "maximum context length" in msg
    )


def call_llm(
    model: str,
    messages: list[dict[str, str]],
    n: int = 1,
    temperature: float | None = 0,
    max_tokens: int | None = None,
) -> Any:
    client, resolved_model = get_client(model_name=model)
    send_temperature = None if str(model).startswith("gpt-5") else temperature
    kwargs: dict[str, Any] = {"model": resolved_model, "messages": messages, "n": n}
    if max_tokens is not None:
        kwargs["max_completion_tokens"] = max_tokens
    if send_temperature is not None:
        kwargs["temperature"] = send_temperature
    try:
        return client.chat.completions.create(**kwargs)
    except Exception as exc:
        if _is_context_window_error(exc):
            raise litellm.ContextWindowExceededError(str(exc)) from exc
        raise


# === Bug injection (LLM modify + rewrite) ===


def gen_bug_from_code_lm(
    candidate: CodeEntity, configs: dict[str, Any], n_bugs: int, model: str
) -> list[BugRewrite]:
    """Given the source code of a function, return `n` bugs with an LM."""

    def format_prompt(prompt: str | None, config: dict, candidate: CodeEntity) -> str:
        if not prompt:
            return ""
        env = jinja2.Environment()

        def jinja_shuffle(seq: list[Any]) -> list[Any]:
            result = list(seq)
            random.shuffle(result)
            return result

        env.filters["shuffle"] = jinja_shuffle
        template = env.from_string(prompt)

        candidate_dict = {
            field.name: getattr(candidate, field.name)
            for field in dataclasses.fields(candidate)
        }
        return template.render(**candidate_dict, **config.get("parameters", {}))

    def get_role(key: str) -> str:
        return "system" if key == "system" else "user"

    bugs = []
    messages = [
        {"content": format_prompt(configs.get(k), configs, candidate), "role": get_role(k)}
        for k in PROMPT_KEYS
        if k in configs
    ]
    messages = [x for x in messages if x["content"]]
    response: Any = call_llm(model=model, messages=messages, n=n_bugs, temperature=1)
    for choice in response.choices:
        message = choice.message
        explanation = (
            message.content.split("Explanation:")[-1].strip()
            if "Explanation" in message.content
            else message.content.split("```")[-1].strip()
        )
        bugs.append(
            BugRewrite(
                rewrite=extract_code_block(message.content),
                explanation=explanation,
                cost=completion_cost(completion_response=response) / n_bugs,
                output=message.content,
                strategy="llm",
            )
        )
    return bugs


def run_lm_modify(
    repo: str,
    config_file: str,
    model: str,
    n_bugs: int,
    n_workers: int = 1,
    max_bugs: int = -1,
) -> None:
    assert os.path.exists(config_file), f"{config_file} not found"
    assert n_bugs > 0, "n_bugs must be greater than 0"
    configs = yaml.safe_load(open(config_file))
    assert all(key in configs for key in PROMPT_KEYS + ["name"]), (
        f"Missing keys in {config_file}"
    )

    print("Cloning repository...")
    rp = registry.get(repo)
    rp.clone()
    print("Extracting candidates...")
    candidates = rp.extract_entities()
    print(f"{len(candidates)} candidates found in {repo}")
    if not candidates:
        print(f"No candidates found in {repo}.")
        return

    if max_bugs > 0:
        max_candidates = max_bugs // n_bugs
        if max_candidates < len(candidates):
            candidates = candidates[:max_candidates]
            print(
                f"Limited to {len(candidates)} candidates to generate ~{len(candidates) * n_bugs} bugs (max: {max_bugs})"
            )
        else:
            print(f"Will generate {len(candidates) * n_bugs} bugs (max: {max_bugs})")

    print(f"Generating bugs in {repo} using {model}...")

    log_dir = LOG_DIR_BUG_GEN / repo
    log_dir.mkdir(parents=True, exist_ok=True)
    print(f"Logging bugs to {log_dir}")

    def _process_candidate(candidate: CodeEntity):
        bugs = gen_bug_from_code_lm(candidate, configs, n_bugs, model)
        cost, n_bugs_generated, n_generation_failed = sum([x.cost for x in bugs]), 0, 0

        for bug in bugs:
            bug_dir = get_bug_directory(log_dir, candidate)
            bug_dir.mkdir(parents=True, exist_ok=True)
            uuid_str = f"{configs['name']}__{bug.get_hash()}"
            metadata_path = f"{PREFIX_METADATA}__{uuid_str}.json"
            bug_path = f"{PREFIX_BUG}__{uuid_str}.diff"

            try:
                with open(bug_dir / metadata_path, "w", encoding="utf-8") as f:
                    json.dump(bug.to_dict(), f, indent=2)
                apply_code_change(candidate, bug)
                patch = get_patch(repo, reset_changes=True)
                if not patch:
                    raise ValueError("Patch is empty.")
                with open(bug_dir / bug_path, "w", encoding="utf-8") as f:
                    f.write(patch)
            except Exception as e:
                print(
                    f"Error applying bug to {candidate.name} in {candidate.file_path}: {e}",
                )
                (bug_dir / metadata_path).unlink(missing_ok=True)
                n_generation_failed += 1
                continue
            else:
                n_bugs_generated += 1
        return {
            "cost": cost,
            "n_bugs_generated": n_bugs_generated,
            "n_generation_failed": n_generation_failed,
        }

    stats = {"cost": 0.0, "n_bugs_generated": 0, "n_generation_failed": 0}
    with ThreadPoolExecutor(max_workers=n_workers) as executor:
        futures = [
            executor.submit(_process_candidate, candidate) for candidate in candidates
        ]

        with logging_redirect_tqdm():
            with tqdm_auto(total=len(candidates), desc="Candidates") as pbar:
                for future in as_completed(futures):
                    cost = future.result()
                    for k, v in cost.items():
                        stats[k] += v
                    pbar.set_postfix(stats, refresh=True)
                    pbar.update(1)

    shutil.rmtree(repo)


def run_lm_rewrite(
    repo: str,
    config_file: str,
    model: str,
    n_workers: int,
    redo_existing: bool = False,
    max_bugs: int | None = None,
    **kwargs,
) -> None:
    configs = yaml.safe_load(open(config_file))
    rp = registry.get(repo)
    rp.clone()

    print(f"Extracting entities from {repo}...")
    candidates = rp.extract_entities()
    if max_bugs:
        random.shuffle(candidates)
        candidates = candidates[:max_bugs]

    log_dir = LOG_DIR_BUG_GEN / repo
    log_dir.mkdir(parents=True, exist_ok=True)
    print(f"Logging bugs to {log_dir}")
    if not redo_existing:
        print("Skipping existing bugs.")

    def _process_candidate(candidate: CodeEntity) -> dict[str, Any]:
        bug_dir = get_bug_directory(log_dir, candidate)
        if not redo_existing:
            if bug_dir.exists() and any(
                [
                    str(x).startswith(f"{PREFIX_BUG}__{configs['name']}")
                    for x in os.listdir(bug_dir)
                ]
            ):
                return {"n_bugs_generated": 0, "cost": 0.0}

        try:
            blank_function = BugRewrite(
                rewrite=candidate.stub,
                explanation="Blanked out the function body.",
                strategy="lm_rewrite",
            )
            apply_code_change(candidate, blank_function)
        except Exception:
            return {"n_generation_failed": 1, "cost": 0.0}

        prompt_content = {
            "func_signature": candidate.signature,
            "func_to_write": blank_function.rewrite,
            "file_src_code": open(candidate.file_path, encoding="utf-8").read(),
        }

        messages = [
            {
                "content": configs[k].format(**prompt_content),
                "role": "user" if k != "system" else "system",
            }
            for k in PROMPT_KEYS
            if k in configs
        ]
        messages = [x for x in messages if x["content"]]
        try:
            response: Any = call_llm(model=model, messages=messages, n=1, temperature=0)
        except litellm.ContextWindowExceededError:
            return {"n_generation_failed": 1, "cost": 0.0}
        choice = response.choices[0]
        message = choice.message

        code_block = extract_code_block(message.content)
        explanation = message.content.split("```", 1)[0].strip()

        subprocess.run(
            f"cd {repo}; git reset --hard",
            shell=True,
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        cost = completion_cost(completion_response=response)
        rewrite = BugRewrite(
            rewrite=code_block,
            explanation=explanation,
            strategy="lm_rewrite",
            cost=cost,
            output=message.content,
        )
        apply_code_change(candidate, rewrite)
        patch = get_patch(repo, reset_changes=True)
        if not patch or len(patch.strip()) == 0:
            return {"n_generation_failed": 0, "cost": cost}

        bug_dir.mkdir(parents=True, exist_ok=True)
        uuid_str = f"{configs['name']}__{rewrite.get_hash()}"
        metadata_path = f"{PREFIX_METADATA}__{uuid_str}.json"
        bug_path = f"{PREFIX_BUG}__{uuid_str}.diff"

        with open(bug_dir / metadata_path, "w", encoding="utf-8") as f:
            json.dump(rewrite.to_dict(), f, indent=2)
        with open(bug_dir / bug_path, "w", encoding="utf-8") as f:
            f.write(patch)
        print(f"Wrote bug to {bug_dir / bug_path}")

        return {"n_bugs_generated": 1, "cost": cost}

    stats = {"cost": 0.0, "n_bugs_generated": 0, "n_generation_failed": 0}
    with ThreadPoolExecutor(max_workers=n_workers) as executor:
        futures = [
            executor.submit(_process_candidate, candidate) for candidate in candidates
        ]

        with logging_redirect_tqdm():
            with tqdm_auto(total=len(candidates), desc="Candidates") as pbar:
                for future in as_completed(futures):
                    cost = future.result()
                    for k, v in cost.items():
                        stats[k] += v
                    pbar.set_postfix(stats, refresh=True)
                    pbar.update(1)

    shutil.rmtree(repo)


# === Procedural bug generation (from swesmith/bug_gen/procedural/generate.py) ===


def procedural_generate(
    repo: str,
    max_bugs: int,
    seed: int,
    interleave: bool = False,
) -> None:
    random.seed(seed)
    total = 0
    rp = registry.get(repo)
    rp.clone()
    entities = rp.extract_entities()
    print(f"Found {len(entities)} entities in {repo}.")

    log_dir = LOG_DIR_BUG_GEN / repo
    log_dir.mkdir(parents=True, exist_ok=True)
    print(f"Logging bugs to {log_dir}")

    if interleave:
        pairs: list[tuple[CodeEntity, ProceduralModifier]] = []
        for ext, pm_list in MAP_EXT_TO_MODIFIERS.items():
            for pm in pm_list:
                candidates = [
                    x
                    for x in entities
                    if Path(x.file_path).suffix == ext and pm.can_change(x)
                ]
                if not candidates:
                    continue
                print(f"[{repo}] Found {len(candidates)} candidates for {pm.name}.")

                if max_bugs > 0 and len(candidates) > max_bugs:
                    candidates = random.sample(candidates, max_bugs)

                for candidate in candidates:
                    pairs.append((candidate, pm))

        random.shuffle(pairs)
        print(
            f"[{repo}] Processing {len(pairs)} (candidate, modifier) pairs in randomized order."
        )

        for candidate, pm in tqdm_auto(pairs):
            total += _process_candidate(candidate, pm, log_dir, repo)
    else:
        for ext, pm_list in MAP_EXT_TO_MODIFIERS.items():
            for pm in pm_list:
                candidates = [
                    x
                    for x in entities
                    if Path(x.file_path).suffix == ext and pm.can_change(x)
                ]
                if not candidates:
                    continue
                print(f"[{repo}] Found {len(candidates)} candidates for {pm.name}.")

                if max_bugs > 0 and len(candidates) > max_bugs:
                    candidates = random.sample(candidates, max_bugs)

                for candidate in tqdm_auto(candidates):
                    total += _process_candidate(candidate, pm, log_dir, repo)

    shutil.rmtree(repo)
    print(f"Generated {total} bugs for {repo}.")


def _process_candidate(
    candidate: CodeEntity, pm: ProceduralModifier, log_dir: Path, repo: str
) -> bool:
    bug: BugRewrite | None = pm.modify(candidate)
    if not bug:
        return False

    bug_dir = get_bug_directory(log_dir, candidate)
    bug_dir.mkdir(parents=True, exist_ok=True)
    uuid_str = f"{pm.name}__{bug.get_hash()}"
    metadata_path = f"{PREFIX_METADATA}__{uuid_str}.json"
    bug_path = f"{PREFIX_BUG}__{uuid_str}.diff"

    with open(bug_dir / metadata_path, "w", encoding="utf-8") as f:
        json.dump(bug.to_dict(), f, indent=2)
    apply_code_change(candidate, bug)
    patch = get_patch(repo, reset_changes=True)
    if patch:
        with open(bug_dir / bug_path, "w", encoding="utf-8") as f:
            f.write(patch)
        return True
    return False


# === Collect patches (from swesmith/bug_gen/collect_patches.py) ===


def collect_patches(bug_gen_path: str | Path, bug_type: str = "all", num_bugs: int = -1) -> Path:
    bug_gen_path = Path(bug_gen_path)
    if not bug_gen_path.resolve().is_relative_to((Path() / LOG_DIR_BUG_GEN).resolve()):
        print(
            f"Warning: {bug_gen_path} may not point to a bug_gen log directory (should be in {(Path() / LOG_DIR_BUG_GEN).resolve()})."
        )

    repo = bug_gen_path.name

    patches = []
    prefix = f"{PREFIX_BUG}__"
    if bug_type != "all":
        prefix += bug_type + "_"
    exit_loop = False
    for root, _, files in os.walk(bug_gen_path):
        for file in files:
            if file.startswith(prefix) and file.endswith(".diff"):
                bug_type_and_uuid = file.split(f"{PREFIX_BUG}__")[-1].split(".diff")[0]
                instance_id = f"{repo}.{bug_type_and_uuid}"
                patch = {}

                metadata_file = f"metadata__{bug_type_and_uuid}.json"
                if os.path.exists(os.path.join(root, metadata_file)):
                    patch.update(json.load(open(os.path.join(root, metadata_file), encoding="utf-8")))

                patch.update(
                    {
                        KEY_INSTANCE_ID: instance_id,
                        KEY_PATCH: open(os.path.join(root, file), "r", encoding="utf-8").read(),
                        "repo": repo,
                    }
                )
                patches.append(patch)
                if num_bugs != -1 and len(patches) >= num_bugs:
                    exit_loop = True
                    break
        if exit_loop:
            break

    bug_patches_file = (
        bug_gen_path.parent / f"{bug_gen_path.name}_{bug_type}_patches.json"
    )
    if num_bugs != -1:
        bug_patches_file = bug_patches_file.with_name(
            bug_patches_file.stem + f"_n{num_bugs}" + bug_patches_file.suffix
        )
    if len(patches) > 0:
        with open(bug_patches_file, "w", encoding="utf-8") as f:
            f.write(json.dumps(patches, indent=4))
        print(f"Saved {len(patches)} patches to {bug_patches_file}")
    else:
        print(f"No patches found for `{bug_type}` in {bug_gen_path}")
    return bug_patches_file


# === Harness utils (from swesmith/harness/utils.py) ===


def matches_instance_filter(instance_id: str, instance_ids: list[str] | None) -> bool:
    if instance_ids is None:
        return True

    for filter_item in instance_ids:
        if instance_id == filter_item:
            return True
        if fnmatch.fnmatch(instance_id, filter_item):
            return True

    return False


def _apply_patch(instance_id: str, container: Container, logger: logging.Logger, is_gold: bool = False) -> None:
    apply_succeeded = False
    for git_apply_cmd in GIT_APPLY_CMDS:
        git_apply_cmd = (
            f"{git_apply_cmd} {DOCKER_PATCH}"
            if not is_gold
            else f"{git_apply_cmd} --reverse {DOCKER_PATCH}"
        )
        val = container.exec_run(
            git_apply_cmd, workdir=DOCKER_WORKDIR, user=DOCKER_USER
        )
        if val.exit_code == 0:
            apply_succeeded = True
            logger.info(f"{APPLY_PATCH_PASS}:\n{val.output.decode(UTF8)}")
            break
        logger.info(
            f"Failed to apply patch to container with {git_apply_cmd}.\n"
            + f"Error Message: {val.output.decode(UTF8)}\nTrying again..."
        )
    if not apply_succeeded:
        apply_failed_msg = f"{APPLY_PATCH_FAIL}:\n{val.output.decode(UTF8)}"
        logger.info(apply_failed_msg)
        raise EvaluationError(instance_id, apply_failed_msg, logger)


def run_patch_in_container(
    instance: dict,
    run_id: str,
    log_dir: Path,
    timeout: int,
    patch: str | None = None,
    commit: str | None = None,
    f2p_only: bool = False,
    is_gold: bool = False,
) -> tuple[logging.Logger, bool] | None:
    container = None
    client = docker.from_env()
    instance_id = instance[KEY_INSTANCE_ID]
    rp = registry.get_from_inst(instance)
    is_eval = log_dir == RUN_EVALUATION_LOG_DIR
    try:
        container_type = None
        if is_eval:
            container_type = "eval"
        elif log_dir == LOG_DIR_RUN_VALIDATION:
            container_type = "val"

        log_dir = log_dir / run_id / instance_id
        log_dir.mkdir(parents=True, exist_ok=True)
        container_name = f"swesmith.{container_type}.{run_id}.{instance_id}"
        log_file = log_dir / LOG_INSTANCE
        logger = setup_logger(container_name, log_file)

        rp.pull_image()
        container = client.containers.create(
            image=rp.image_name,
            name=container_name,
            user=DOCKER_USER,
            detach=True,
            command="tail -f /dev/null",
            platform="linux/x86_64",
            mem_limit="10g",
        )
        container.start()

        if commit is not None:
            logger.info(f"Checking out commit {commit}")
            container.exec_run("git fetch", workdir=DOCKER_WORKDIR, user=DOCKER_USER)
            val = container.exec_run(
                f"git checkout {commit}", workdir=DOCKER_WORKDIR, user=DOCKER_USER
            )
            if val.exit_code != 0:
                logger.info(f"CHECKOUT FAILED: {val.output.decode(UTF8)}")
                return logger, False
            if is_eval:
                val = container.exec_run(
                    "git checkout HEAD~1", workdir=DOCKER_WORKDIR, user=DOCKER_USER
                )
                if val.exit_code != 0:
                    logger.info(
                        f"CHECKOUT TO BUG STAGE FAILED: {val.output.decode(UTF8)}"
                    )
                    return logger, False

        if patch is not None and len(patch) >= 1:
            logger.info("Applying patch to container...")

            changed_files = " ".join([x.path for x in PatchSet(patch)])
            container.exec_run(
                f"git checkout -- {changed_files}",
                workdir=DOCKER_WORKDIR,
                user=DOCKER_USER,
            )

            patch_file = Path(log_dir / "patch.diff")
            patch_file.write_text(patch)
            logger.info(f"Patch written to {patch_file}, now applying to container...")
            copy_to_container(container, patch_file, Path(DOCKER_PATCH))
            _apply_patch(instance_id, container, logger, is_gold)

            if is_eval:
                f2p_files, p2p_files = rp.get_test_files(instance)
                test_files = " ".join(f2p_files + p2p_files)
                if test_files:
                    container.exec_run(
                        f"git checkout -- {test_files}",
                        workdir=DOCKER_WORKDIR,
                        user=DOCKER_USER,
                    )
                    logger.info(
                        f"Reverted changes to test files in container: {test_files}"
                    )

        eval_file = Path(log_dir / "eval.sh")
        test_command, _ = rp.get_test_cmd(instance, f2p_only=f2p_only)
        eval_file.write_text(
            "\n".join(
                [
                    "#!/bin/bash",
                    "set -uxo pipefail",
                    f"cd {DOCKER_WORKDIR}",
                    f": '{TEST_OUTPUT_START}'",
                    test_command,
                    f": '{TEST_OUTPUT_END}'",
                ]
            )
            + "\n"
        )
        copy_to_container(container, eval_file, Path("/eval.sh"))

        test_output, timed_out, total_runtime = exec_run_with_timeout(
            container, "/bin/bash /eval.sh", timeout=timeout
        )
        test_output_path = log_dir / LOG_TEST_OUTPUT
        logger.info(f"Test Runtime: {total_runtime:_.2f} seconds")
        with open(test_output_path, "w", encoding="utf-8") as f:
            f.write(test_output)
            if timed_out:
                timeout_error = f"{TESTS_TIMEOUT}: {timeout} seconds exceeded"
                f.write(f"\n\n{timeout_error}")

        logger.info(f"Test output for {instance_id} written to {test_output_path}")
        cleanup_container(client, container, logger)
        return logger, timed_out
    except Exception as e:
        error_msg = (
            f"Error validating {instance_id}: {e}\n"
            f"{traceback.format_exc()}\n"
            f"Check ({logger.log_file}) for more information."
        )
        logger.info(error_msg)
        print(f"Error validating {instance_id}: {e}")

        cleanup_container(client, container, logger)
        return logger, False


def run_threadpool(func, payloads, max_workers):
    if max_workers <= 0:
        return run_sequential(func, payloads)

    succeeded, failed = [], []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(func, *payload): payload for payload in payloads}
        for future in as_completed(futures):
            try:
                future.result()
                succeeded.append(futures[future])
            except Exception as e:
                print(f"{type(e)}: {e}")
                traceback.print_exc()
                failed.append(futures[future])

    return succeeded, failed


def run_sequential(func, payloads):
    succeeded, failed = [], []
    for payload in payloads:
        try:
            func(*payload)
            succeeded.append(payload)
        except Exception:
            traceback.print_exc()
            failed.append(payload)

    return succeeded, failed


# === Validation (from swesmith/harness/valid.py) ===


def print_report(log_dir: Path) -> None:
    time_outs, f2p_none, f2p_some, other = 0, 0, 0, 0
    for folder in os.listdir(log_dir):
        if LOG_REPORT in os.listdir(log_dir / folder):
            with open(log_dir / folder / LOG_REPORT, "r", encoding="utf-8") as f:
                report = json.load(f)
            if KEY_TIMED_OUT in report:
                time_outs += 1
            elif len(report[FAIL_TO_PASS]) > 0:
                f2p_some += 1
            elif len(report[FAIL_TO_PASS]) == 0:
                f2p_none += 1
            else:
                other += 1
    print(f"Total instances: {len(os.listdir(log_dir))}")
    print(f"- Timed out: {time_outs}")
    print(f"- Fail to pass: 0 ({f2p_none}); 1+ ({f2p_some})")
    print(f"- Other: {other}")


def run_validation_instance(instance: dict) -> dict:
    instance_id = instance[KEY_INSTANCE_ID]
    rp = registry.get_from_inst(instance)
    valid_folder = LOG_DIR_RUN_VALIDATION / instance["repo"]
    val_postgold_path = (
        valid_folder / f"{instance['repo']}{REF_SUFFIX}" / LOG_TEST_OUTPUT
    )
    report_path = valid_folder / instance_id / LOG_REPORT

    if rp.min_pregold:
        ref_inst_id = f"{instance[KEY_INSTANCE_ID]}{REF_SUFFIX}"
        logger, timed_out = run_patch_in_container(
            {**instance, KEY_INSTANCE_ID: ref_inst_id},
            instance["repo"],
            LOG_DIR_RUN_VALIDATION,
            rp.timeout,
        )
        close_logger(logger)
        if timed_out:
            logger.info(f"Timed out (pre-gold) for {instance_id}.")
            report_path.parent.mkdir(parents=True, exist_ok=True)
            with open(report_path, "w", encoding="utf-8") as f:
                f.write(
                    json.dumps({KEY_TIMED_OUT: True, "timeout": rp.timeout}, indent=4)
                )
            shutil.rmtree(valid_folder / ref_inst_id)
            return {"status": "timeout"}

        val_postgold_path = valid_folder / instance_id / LOG_TEST_OUTPUT_PRE_GOLD
        val_postgold_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(
            valid_folder / ref_inst_id / LOG_TEST_OUTPUT,
            val_postgold_path,
        )
        shutil.rmtree(valid_folder / ref_inst_id)

    logger, timed_out = run_patch_in_container(
        instance,
        instance["repo"],
        LOG_DIR_RUN_VALIDATION,
        rp.timeout,
        patch=instance[KEY_PATCH],
    )

    if timed_out:
        logger.info(f"Timed out for {instance_id}.")
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(json.dumps({KEY_TIMED_OUT: True, "timeout": rp.timeout}, indent=4))
        close_logger(logger)
        return {"status": "timeout"}

    val_pregold_path = valid_folder / instance_id / LOG_TEST_OUTPUT
    if not val_pregold_path.exists():
        logger.info(f"Pre-gold for {instance_id} failed to run. Exiting early.")
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(
                json.dumps(
                    {KEY_TIMED_OUT: True, "missing_pregold_output": True}, indent=4
                )
            )
        close_logger(logger)
        return {"status": "fail"}

    logger.info(f"Grading answer for {instance_id}...")
    from swesmith.harness.grading import get_valid_report

    report = get_valid_report(
        val_pregold_path=val_pregold_path,
        val_postgold_path=val_postgold_path,
        instance=instance,
    )
    logger.info(f"Report: {json.dumps(report)}")

    with open(report_path, "w", encoding="utf-8") as f:
        f.write(json.dumps(report, indent=4))

    close_logger(logger)
    if len(report.get(FAIL_TO_PASS, [])) == 0:
        return {"status": "0_f2p"}
    else:
        return {"status": "1+_f2p"}


def run_validation(
    bug_patches: str,
    workers: int,
    redo_existing: bool = False,
) -> None:
    print(f"Running validation for {bug_patches}...")
    with open(bug_patches, "r", encoding="utf-8") as f:
        bug_patches = json.load(f)
    bug_patches = [
        {
            **x,
            KEY_PATCH: x.get(KEY_PATCH, x.get(KEY_PREDICTION)),
        }
        for x in bug_patches
    ]
    print(f"Found {len(bug_patches)} candidate patches.")

    completed = []
    for repo in set([bp["repo"] for bp in bug_patches]):
        log_dir_parent = LOG_DIR_RUN_VALIDATION / repo
        log_dir_parent.mkdir(parents=True, exist_ok=True)
        if not redo_existing and log_dir_parent.exists():
            for folder in os.listdir(log_dir_parent):
                log_report_path = log_dir_parent / folder / LOG_REPORT
                if log_report_path.exists():
                    completed.append(folder)
    if len(completed) > 0:
        print(f"Skipping {len(completed)} instances... (--redo_existing to not skip)")
        bug_patches = [x for x in bug_patches if x[KEY_INSTANCE_ID] not in completed]

    repo_to_bug_patches = defaultdict(list)
    for bp in bug_patches:
        repo_to_bug_patches[bp["repo"]].append(bp)

    print("Will run validation for these images:")
    for repo, patches in repo_to_bug_patches.items():
        print(f"- {repo}: {len(patches)} patches")

    payloads = list()
    for repo, repo_bug_patches in repo_to_bug_patches.items():
        rp = registry.get(repo)
        ref_inst = f"{rp.repo_name}{REF_SUFFIX}"
        ref_dir = LOG_DIR_RUN_VALIDATION / repo / ref_inst
        if not rp.min_pregold and not os.path.exists(ref_dir):
            print(f"Running pre-gold for {repo}...")
            logger, timed_out = run_patch_in_container(
                {KEY_INSTANCE_ID: ref_inst},
                repo,
                LOG_DIR_RUN_VALIDATION,
                rp.timeout_ref,
            )
            close_logger(logger)
            if timed_out:
                print(
                    f"Timed out for {repo}, not running validation. (Increase --timeout?)"
                )
                shutil.rmtree(ref_dir)
                continue

        for bug_patch in repo_bug_patches:
            payloads.append((bug_patch,))

    if len(payloads) == 0:
        print("No patches to run.")
        print_report(log_dir_parent)
        return

    stats = {"fail": 0, "timeout": 0, "0_f2p": 0, "1+_f2p": 0}
    pbar = tqdm_auto(total=len(payloads), desc="Validation", postfix=stats)
    lock = threading.Lock()

    def run_validation_with_progress(*args):
        instance = args[0] if args else {}
        result = run_validation_instance(instance)
        with lock:
            stats[result["status"]] += 1
            pbar.set_postfix(stats)
            pbar.update()
        return result

    run_threadpool(run_validation_with_progress, payloads, workers)

    pbar.close()

    print("All instances run.")
    print_report(log_dir_parent)


# === Gather dataset (from swesmith/harness/gather.py) ===

FAILURE_TIPS = """
IMPORTANT

1. If this script fails, you might have to remove the repo & reclone it or remove all branches. 
   Else you might get issues during git checkout -o . 
   Because some branches exist locally but not pushed to the remote on GitHub.

2. Make sure you run authenticated git, because else you'll get rate limit issues that are 
   interpreted as non-existent branches. Causing issues similar to 1.
"""

SUBPROCESS_ARGS = {
    "check": True,
    "shell": True,
}


def gather_main(
    validation_logs_path: str | Path,
    *,
    debug_subprocess: bool = False,
    override_branch: bool = False,
    repush_image: bool = False,
    verbose: bool = False,
) -> None:
    try:
        _gather_main(
            validation_logs_path,
            debug_subprocess=debug_subprocess,
            override_branch=override_branch,
            repush_image=repush_image,
            verbose=verbose,
        )
    except Exception:
        print("=" * 80)
        print("=" * 80)
        print(FAILURE_TIPS)
        print("=" * 80)
        print("=" * 80)
        raise


def _skip_print(reason: str, pbar: tqdm, stats: dict, verbose: bool):
    stats["skipped"] += 1
    pbar.set_postfix(stats)
    if verbose:
        print(f"[SKIP] {reason}")
    pbar.update()
    return stats


def _check_if_branch_exists(
    repo_name: str,
    subfolder: str,
    main_branch: str,
    override_branch: bool,
    verbose: bool,
):
    branch_exists = None
    try:
        subprocess.run(f"git checkout {subfolder}", cwd=repo_name, **SUBPROCESS_ARGS)
        if override_branch:
            subprocess.run(
                f"git push --delete origin {subfolder}",
                cwd=repo_name,
                **SUBPROCESS_ARGS,
            )
            if verbose:
                print(f"[{subfolder}] Overriding existing branch")
            branch_exists = False
        else:
            branch_exists = True
        subprocess.run(f"git checkout {main_branch}", cwd=repo_name, **SUBPROCESS_ARGS)
        subprocess.run(f"git branch -D {subfolder}", cwd=repo_name, **SUBPROCESS_ARGS)
    except Exception:
        branch_exists = False
        pass
    return branch_exists


def _gather_main(
    validation_logs_path: str | Path,
    *,
    debug_subprocess: bool = False,
    override_branch: bool = False,
    repush_image: bool = False,
    verbose: bool = False,
) -> None:
    if not debug_subprocess:
        SUBPROCESS_ARGS["stdout"] = subprocess.DEVNULL
        SUBPROCESS_ARGS["stderr"] = subprocess.DEVNULL

    validation_logs_path = Path(validation_logs_path)
    assert validation_logs_path.resolve().is_relative_to(
        LOG_DIR_RUN_VALIDATION.resolve()
    ), f"Validation logs should be in {LOG_DIR_RUN_VALIDATION}"
    assert validation_logs_path.exists(), (
        f"Validation logs path {validation_logs_path} does not exist"
    )
    assert validation_logs_path.is_dir(), (
        f"Validation logs path {validation_logs_path} is not a directory"
    )

    run_id = validation_logs_path.name
    print(f"{run_id=}")
    task_instances_path = LOG_DIR_TASKS / f"{run_id}.json"
    print(f"Out Path: {task_instances_path}")
    task_instances = []
    created_repos = set()

    completed_ids = []
    subfolders = os.listdir(validation_logs_path)
    if not override_branch and os.path.exists(task_instances_path):
        with open(task_instances_path, encoding="utf-8") as f:
            task_instances = [
                x
                for x in json.load(f)
                if x[KEY_INSTANCE_ID] in subfolders
            ]
        completed_ids = [x[KEY_INSTANCE_ID] for x in task_instances]
        print(f"Found {len(task_instances)} existing task instances")
        subfolders = [x for x in subfolders if x not in completed_ids]

    stats = {"new_tasks": 0, "skipped": 0}
    print(f"Will process {len(subfolders)} instances")
    pbar = tqdm_auto(subfolders, desc="Conversion", disable=verbose)
    for subfolder in sorted(subfolders):
        if subfolder.endswith(REF_SUFFIX) or subfolder in completed_ids:
            stats = _skip_print(f"{subfolder}: Reference", pbar, stats, verbose)
            continue

        path_results = os.path.join(validation_logs_path, subfolder, LOG_REPORT)
        path_patch = os.path.join(validation_logs_path, subfolder, "patch.diff")

        if not os.path.exists(path_results):
            stats = _skip_print(f"{subfolder}: No results", pbar, stats, verbose)
            continue

        with open(path_results, encoding="utf-8") as f:
            results = json.load(f)
        if FAIL_TO_PASS not in results or PASS_TO_PASS not in results:
            stats = _skip_print(
                f"{subfolder}: No validatable bugs", pbar, stats, verbose
            )
            continue

        n_f2p = len(results[FAIL_TO_PASS])
        n_p2p = len(results[PASS_TO_PASS])
        pr_exception = ".pr_" in subfolder and n_p2p == 0 and n_f2p > 0
        if not pr_exception and (KEY_TIMED_OUT in results or n_f2p == 0 or n_p2p == 0):
            stats = _skip_print(
                f"{subfolder}: No validatable bugs: {n_f2p=}, {n_p2p=}",
                pbar,
                stats,
                verbose,
            )
            continue

        with open(path_patch, encoding="utf-8") as f:
            patch_content = f.read()
        task_instance = {
            KEY_INSTANCE_ID: subfolder,
            KEY_PATCH: patch_content,
            FAIL_TO_PASS: results[FAIL_TO_PASS],
            PASS_TO_PASS: results[PASS_TO_PASS],
        }
        rp = registry.get_from_inst(task_instance)
        task_instance["image_name"] = rp.image_name
        task_instance["repo"] = rp.mirror_name

        _, cloned = rp.clone()
        if cloned:
            created_repos.add(rp.repo_name)
        main_branch = (
            subprocess.run(
                "git rev-parse --abbrev-ref HEAD",
                cwd=rp.repo_name,
                capture_output=True,
                shell=True,
                check=True,
            )
            .stdout.decode()
            .strip()
        )

        branch_exists = _check_if_branch_exists(
            rp.repo_name, subfolder, main_branch, override_branch, verbose
        )
        if branch_exists:
            task_instances.append(task_instance)
            stats = _skip_print(
                f"{subfolder}: Branch `{subfolder}` exists",
                pbar,
                stats,
                verbose,
            )
            continue
        elif verbose:
            print(f"[{subfolder}] Does not exist yet")

        applied = False
        for git_apply in GIT_APPLY_CMDS:
            output = subprocess.run(
                f"{git_apply} ../{path_patch}",
                cwd=rp.repo_name,
                capture_output=True,
                shell=True,
            )
            if output.returncode == 0:
                applied = True
                break
            else:
                subprocess.run("git reset --hard", cwd=rp.repo_name, **SUBPROCESS_ARGS)
        if not applied:
            raise Exception(f"[{subfolder}] Failed to apply patch to {rp.repo_name}")
        if verbose:
            print(f"[{subfolder}] Bug patch applied successfully")

        cmds = [
            "git config user.email 'swesmith@swesmith.ai'",
            "git config user.name 'swesmith'",
            "git config commit.gpgsign false",
            f"git checkout -b {subfolder}",
            "git add .",
            "git commit --no-gpg-sign -m 'Bug Patch'",
        ]
        for cmd in cmds:
            if debug_subprocess:
                print(f"[{subfolder}] {cmd}")
            subprocess.run(cmd, cwd=rp.repo_name, **SUBPROCESS_ARGS)

        f2p_test_files, _ = rp.get_test_files(task_instance)
        if f2p_test_files:
            for test_file in f2p_test_files:
                test_file_path = os.path.join(rp.repo_name, test_file)
                if os.path.exists(test_file_path):
                    os.remove(test_file_path)
                    if verbose:
                        print(f"[{subfolder}] Removed F2P test file: {test_file}")

            cmds = [
                "git add .",
                "git commit --no-gpg-sign -m 'Remove F2P Tests'",
            ]
            for cmd in cmds:
                if debug_subprocess:
                    print(f"[{subfolder}] {cmd}")
                subprocess.run(cmd, cwd=rp.repo_name, **SUBPROCESS_ARGS)
            if verbose:
                print(f"[{subfolder}] Commit F2P test file(s) removal")
        elif verbose:
            print(f"[{subfolder}] No test files to remove")

        cmds = [
            f"git push origin {subfolder}",
            f"git checkout {main_branch}",
            "git reset --hard",
            f"git branch -D {subfolder}",
        ]
        for cmd in cmds:
            if debug_subprocess:
                print(f"[{subfolder}] {cmd}")
            subprocess.run(cmd, cwd=rp.repo_name, **SUBPROCESS_ARGS)
        if verbose:
            print(f"[{subfolder}] Bug @ branch `{subfolder}`")

        task_instances.append(task_instance)
        if verbose:
            print(f"[{subfolder}] Created task instance")
        stats["new_tasks"] += 1
        pbar.update()

    pbar.close()
    if len(created_repos) > 0:
        print("Cleaning up...")
        for repo in created_repos:
            shutil.rmtree(repo)
            print(f"[{repo}] Removed local clone")
            if repush_image:
                print(f"[{repo}] Rebuilding + pushing image")
                registry.get(repo).push_image(rebuild_image=True)

    task_instances_path.parent.mkdir(parents=True, exist_ok=True)
    with open(task_instances_path, "w", encoding="utf-8") as f:
        json.dump(task_instances, f, indent=4)
    print(f"Wrote {len(task_instances)} instances to {task_instances_path}")
    print(f"- {stats['skipped']} skipped")
    print(f"- {stats['new_tasks']} new instances")


# === Issue generation (from swesmith/issue_gen/utils.py + generate.py) ===


def extract_pytest_test(
    file_path: str | Path, test_name: str, class_name: str | None = None
) -> str | None:
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            tree = __import__("ast").parse(f.read())
    except Exception:
        return None

    if class_name:
        for node in tree.body:
            if isinstance(node, __import__("ast").ClassDef) and node.name == class_name:
                for method in node.body:
                    if (
                        isinstance(method, __import__("ast").FunctionDef)
                        and method.name == test_name
                    ):
                        return __import__("ast").unparse(method)
    else:
        for node in tree.body:
            if isinstance(node, __import__("ast").FunctionDef) and node.name == test_name:
                return __import__("ast").unparse(node)

    return None


def get_test_function(instance: dict, idx: int | None = None) -> dict[str, Any]:
    test = (
        random.choice(instance[FAIL_TO_PASS])
        if idx is None
        else instance[FAIL_TO_PASS][idx]
        if idx < len(instance[FAIL_TO_PASS])
        else instance[FAIL_TO_PASS][-1]
    )
    class_name = None
    if "::" not in test:
        test_file = "test.py"
        test_name = test.split()[0]
    else:
        test_file, test_name = test.split("::", 1)
        if "::" in test_name:
            class_name, test_name = test_name.split("::", 1)
        test_name = test_name.split("[")[0]

    repo = instance["repo"]
    repo_name = repo.split("/")[-1]
    cloned = registry.get(repo_name).clone()

    test_file = os.path.join(repo_name, test_file)

    return {
        "test_src": extract_pytest_test(test_file, test_name, class_name),
        "test_file": test_file,
        "test_name": test_name,
        "class_name": class_name,
        "repo_name": repo_name,
        "cloned": cloned,
    }


def maybe_shorten(text_str: str, max_tokens: int, model: str) -> str:
    if get_token_count([{"content": text_str}], model) < max_tokens:
        return text_str
    return text_str[: max_tokens // 2] + "\n\n(...)\n\n" + text_str[-max_tokens // 2 :]


class IssueGen:
    def __init__(
        self,
        config_file: Path,
        workers: int,
        instance_ids: list | None = None,
        dataset_path: str = HF_DATASET,
        redo_existing: bool = False,
    ):
        self.redo_existing = redo_existing
        self.workers = workers

        self.config = yaml.safe_load(config_file.read_text())
        self.model = self.config.get("model", "openai/gpt-4o")
        settings = self.config.get("settings", {})
        self.n_instructions = settings.get("n_instructions", 1)
        self.max_var_tokens = settings.get("max_var_tokens", 10_000)

        data_smith = [x for x in load_dataset(HF_DATASET, split="train")]
        self.dataset = (
            data_smith
            if dataset_path == HF_DATASET
            else json.loads(Path(dataset_path).read_text())
        )
        logger.info(f"Loaded {len(self.dataset)} instances from {dataset_path}")

        existing_problems = {
            d["instance_id"] for d in data_smith if d.get("problem_statement")
        }
        self.dataset = [
            x for x in self.dataset if x[KEY_INSTANCE_ID] not in existing_problems
        ]
        logger.info(
            f"Found {len(self.dataset)} instances without existing problem statements"
        )

        self.dataset = sorted(
            [
                x
                for x in self.dataset
                if self._should_do_instance(x, instance_ids, redo_existing, self.model)
            ],
            key=lambda x: x[KEY_INSTANCE_ID],
        )
        logger.info(f"Will create issues for {len(self.dataset)} instances")

        if len(self.dataset) == 0:
            logger.warning(
                "No instances to process after filtering. Exiting gracefully."
            )
            return

        if FAIL_TO_PASS not in self.dataset[0]:
            raise ValueError(
                "Must be called with the result of swesmith.harness.gather, not the _all_patches.json file"
            )
        self.swebv = load_dataset("princeton-nlp/SWE-bench_Verified", split="test")

    def _should_do_instance(
        self, instance: dict, instance_ids: list | None, redo_existing: bool, model: str
    ) -> bool:
        repo = instance["repo"].split("/")[-1]
        output_file = LOG_DIR_ISSUE_GEN / repo / f"{instance[KEY_INSTANCE_ID]}.json"
        if not matches_instance_filter(instance[KEY_INSTANCE_ID], instance_ids):
            return False
        if redo_existing:
            return True
        if not output_file.exists():
            return True
        metadata = json.loads(output_file.read_text())
        if "responses" not in metadata:
            return True
        if model not in metadata["responses"]:
            return True
        return False

    def get_test_output(self, instance: dict) -> str:
        rp = registry.get_from_inst(instance)

        test_output_path = (
            LOG_DIR_RUN_VALIDATION
            / instance["repo"].split("/")[-1]
            / instance[KEY_INSTANCE_ID]
            / LOG_TEST_OUTPUT
        )
        if not test_output_path.exists():
            run_patch_in_container(
                instance,
                instance["repo"].split("/")[-1],
                LOG_DIR_RUN_VALIDATION,
                rp.timeout,
                patch=instance[KEY_PATCH],
            )
        test_output = test_output_path.read_text()

        return maybe_shorten(
            test_output[
                test_output.find(TEST_OUTPUT_START)
                + len(TEST_OUTPUT_START) : test_output.find(TEST_OUTPUT_END)
            ],
            self.max_var_tokens,
            self.model,
        )

    def get_test_functions(self, instance: dict) -> tuple[list[str], list[str]]:
        test_funcs = []
        repos_to_remove = []
        test_idxs = list(range(len(instance[FAIL_TO_PASS])))
        random.shuffle(test_idxs)
        for test_idx in test_idxs:
            test_func = get_test_function(instance, test_idx)
            if test_func["cloned"]:
                repos_to_remove.append(test_func["repo_name"])
            test_funcs.append(test_func["test_src"])
        return test_funcs, repos_to_remove

    def get_demo_issues(self) -> list[str]:
        problem_statements = [
            maybe_shorten(instance["problem_statement"], 2000, self.model)
            for instance in self.swebv
        ]
        random.shuffle(problem_statements)
        return problem_statements

    def generate_issue(self, instance: dict) -> dict:
        repo = instance["repo"].split("/")[-1]
        inst_dir = LOG_DIR_ISSUE_GEN / repo
        inst_dir.mkdir(parents=True, exist_ok=True)

        output_file = inst_dir / f"{instance[KEY_INSTANCE_ID]}.json"
        output_file_exists = output_file.exists()

        instance_curr = instance.copy()

        def format_prompt(prompt: str | None, config: dict, candidate: dict) -> str:
            if not prompt:
                return ""
            env = jinja2.Environment()

            def jinja_shuffle(seq: list[Any]) -> list[Any]:
                result = list(seq)
                random.shuffle(result)
                return result

            env.filters["shuffle"] = jinja_shuffle
            template = env.from_string(prompt)
            return template.render(**candidate, **config.get("parameters", {}))

        metadata = {}
        if output_file_exists:
            metadata = json.loads(output_file.read_text())

        if "messages" not in metadata:
            messages = [
                {"content": self.config["system"], "role": "system"},
            ]
            if self.config.get("demonstration"):
                messages.append(
                    {
                        "content": format_prompt(
                            self.config["demonstration"],
                            self.config,
                            {"demo_problem_statements": self.get_demo_issues()},
                        ),
                        "role": "user",
                    }
                )
            test_funcs, repos_to_remove = self.get_test_functions(instance_curr)
            messages.append(
                {
                    "content": format_prompt(
                        self.config["instance"],
                        self.config,
                        instance_curr
                        | {
                            "test_output": self.get_test_output(instance_curr),
                            "test_funcs": test_funcs,
                        },
                    ),
                    "role": "user",
                }
            )
            metadata = {"messages": messages, "repos_to_remove": repos_to_remove}
            with open(output_file, "w", encoding="utf-8") as f_:
                json.dump(metadata, f_, indent=4)
        else:
            _, repos_to_remove = self.get_test_functions(instance_curr)

        response = call_llm(
            model=self.model, messages=messages, n=self.n_instructions, temperature=0
        )

        cost = completion_cost(response)
        metadata["cost"] = (0 if "cost" not in metadata else metadata["cost"]) + cost

        problem_statements = [
            choice.message.content for choice in response.choices
        ]

        if "responses" not in metadata:
            metadata["responses"] = {}
        elif self.model in metadata["responses"]:
            problem_statements = metadata["responses"][self.model] + problem_statements

        metadata["responses"][self.model] = problem_statements

        with open(output_file, "w", encoding="utf-8") as f_:
            json.dump(metadata, f_, indent=4)

        return {
            "status": "completed",
            "cost": cost,
            "repos_to_remove": repos_to_remove,
        }

    def _cleanup_repos(self, repos_to_remove: list[str]) -> None:
        if not repos_to_remove:
            return

        logger.info(f"Cleaning up {len(repos_to_remove)} cloned repositories...")
        for repo_path in repos_to_remove:
            if os.path.exists(repo_path):
                try:
                    shutil.rmtree(repo_path)
                    logger.debug(f"Removed repository: {repo_path}")
                except Exception as e:
                    logger.warning(f"Failed to remove repository {repo_path}: {e}")
        logger.info("Repository cleanup completed.")

    def run(self) -> None:
        if not hasattr(self, "dataset") or len(self.dataset) == 0:
            logger.info("No instances to process. Exiting.")
            return

        stats = {
            "cost": 0.0,
            "skipped": 0,
            "failed": 0,
            "ok": 0,
        }

        all_repos_to_remove = set()

        with ThreadPoolExecutor(max_workers=self.workers) as executor:
            futures = []
            for instance in self.dataset:
                future = executor.submit(self.generate_issue, instance)
                futures.append(future)

            with logging_redirect_tqdm():
                with tqdm(total=len(futures), desc="Generating issues") as pbar:
                    for future in as_completed(futures):
                        try:
                            result = future.result()
                        except KeyboardInterrupt:
                            raise
                        except Exception as e:
                            logger.error(
                                f"Error processing instance: {e}", exc_info=True
                            )
                            stats["failed"] += 1
                            continue
                        if result["status"] == "skipped":
                            stats["skipped"] += 1
                        elif result["status"] == "completed":
                            stats["ok"] += 1
                            stats["cost"] += result["cost"]
                            if "repos_to_remove" in result:
                                all_repos_to_remove.update(result["repos_to_remove"])
                        pbar.set_postfix(stats, refresh=True)
                        pbar.update(1)

        self._cleanup_repos(list(all_repos_to_remove))


# === Pipeline orchestration ===


def pick_repo_from_dataset(dataset_path: str) -> str:
    if dataset_path == HF_DATASET:
        dataset = load_dataset(dataset_path, split="train")
    elif dataset_path.endswith(".json"):
        dataset = json.loads(Path(dataset_path).read_text())
    elif dataset_path.endswith(".jsonl"):
        dataset = [json.loads(x) for x in Path(dataset_path).read_text().splitlines()]
    else:
        raise ValueError("Dataset must be .json, .jsonl, or HF dataset id")

    for inst in dataset:
        repo_name = inst["repo"].split("/")[-1]
        try:
            registry.get(repo_name)
        except KeyError:
            continue
        return repo_name
    raise ValueError("No valid repo found in dataset")


def run_pipeline(args: argparse.Namespace) -> None:
    repo = args.repo
    if repo is None:
        repo = pick_repo_from_dataset(args.dataset_path)
        print(f"Picked repo from dataset: {repo}")
    repo = repo.split("/")[-1]

    if args.do_lm_modify:
        run_lm_modify(
            repo=repo,
            config_file=args.modify_config,
            model=args.model,
            n_bugs=args.n_bugs,
            n_workers=args.workers,
            max_bugs=args.max_bugs,
        )

    if args.do_lm_rewrite:
        run_lm_rewrite(
            repo=repo,
            config_file=args.rewrite_config,
            model=args.model,
            n_workers=args.workers,
            redo_existing=args.redo_existing,
            max_bugs=args.max_bugs if args.max_bugs > 0 else None,
        )

    if args.do_procedural:
        procedural_generate(
            repo=repo,
            max_bugs=args.max_bugs,
            seed=args.seed,
            interleave=args.interleave,
        )

    patches_path = collect_patches(LOG_DIR_BUG_GEN / repo, bug_type="all")

    run_validation(str(patches_path), args.workers, redo_existing=args.redo_existing)

    gather_main(
        LOG_DIR_RUN_VALIDATION / repo,
        debug_subprocess=args.debug_subprocess,
        override_branch=args.override_branch,
        repush_image=args.repush_image,
        verbose=args.verbose,
    )

    if args.issue_config:
        IssueGen(
            config_file=Path(args.issue_config),
            workers=args.workers,
            dataset_path=str(LOG_DIR_TASKS / f"{repo}.json"),
            instance_ids=args.instance_ids,
            redo_existing=args.redo_existing,
        ).run()


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce SWE-smith core pipeline.")
    parser.add_argument("--repo", type=str, help="Repo name (owner__repo.commit or mirror)")
    parser.add_argument(
        "--dataset_path",
        type=str,
        default=HF_DATASET,
        help="Dataset path or HF dataset id (default SWE-bench/SWE-smith)",
    )
    parser.add_argument("--model", type=str, default="gpt-4o", help="LLM model")
    parser.add_argument("--modify_config", type=str, default="configs/bug_gen/lm_modify.yml")
    parser.add_argument("--rewrite_config", type=str, default="configs/bug_gen/lm_rewrite.yml")
    parser.add_argument("--issue_config", type=str, default="configs/issue_gen/ig_v2.yaml")
    parser.add_argument("--n_bugs", type=int, default=1)
    parser.add_argument("--max_bugs", type=int, default=-1)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--redo_existing", action="store_true")
    parser.add_argument("--seed", type=int, default=24)
    parser.add_argument("--interleave", action="store_true")
    parser.add_argument("--debug_subprocess", action="store_true")
    parser.add_argument("--override_branch", action="store_true")
    parser.add_argument("--repush_image", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--instance_ids", nargs="+", help="Issue-gen instance filter")

    parser.add_argument("--no_lm_modify", dest="do_lm_modify", action="store_false")
    parser.add_argument("--no_lm_rewrite", dest="do_lm_rewrite", action="store_false")
    parser.add_argument("--no_procedural", dest="do_procedural", action="store_false")
    parser.set_defaults(do_lm_modify=True, do_lm_rewrite=True, do_procedural=True)

    args = parser.parse_args()
    run_pipeline(args)


if __name__ == "__main__":
    main()
