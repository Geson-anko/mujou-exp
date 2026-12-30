"""Tests for the Gemini and Codex agent hooks under .agents/hooks/."""

import json
import os
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
AGENTS_DIR = REPO_ROOT / ".agents"
HOOKS_DIR = AGENTS_DIR / "hooks"


def run_hook(
    script: str, payload: Mapping[str, object], env: dict[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    path = HOOKS_DIR / script
    return subprocess.run(
        [sys.executable, str(path)],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        encoding="utf-8",
        env={**os.environ, **(env or {})},
        timeout=30,
    )


class TestHooksConfig:
    def test_hooks_json_references_existing_scripts(self):
        config = json.loads((AGENTS_DIR / "hooks.json").read_text(encoding="utf-8"))

        assert set(config) == {"guard-command"}
        pre = config["guard-command"]["PreToolUse"][0]
        assert pre["matcher"] == "run_command"
        assert (AGENTS_DIR / "hooks" / "pretooluse-guard-command.py").is_file()


class TestPreToolUseGuardCommand:
    @staticmethod
    def run_command(command: str) -> dict[str, object]:
        result = run_hook(
            "pretooluse-guard-command.py",
            {
                "hookEventName": "PreToolUse",
                "toolCall": {
                    "id": "call-1",
                    "name": "run_command",
                    "args": {"CommandLine": command},
                },
            },
        )
        assert result.returncode == 0
        return json.loads(result.stdout)

    @pytest.mark.parametrize(
        "command",
        [
            "pip install numpy",
            "pip3 install -U numpy",
            "python -m pip install numpy",
            "uv pip install numpy",
            "cd src && pip install -e .",
            "FOO=1 pip install numpy",
            "python3.14t -m pip install numpy",
            "uv run pip install numpy",
            "uv run --frozen python -m pip install numpy",
            ".venv/bin/pip install numpy",
        ],
    )
    def test_blocks_pip_install(self, command: str):
        response = self.run_command(command)

        assert response["decision"] == "deny"
        assert "uv add" in str(response["reason"])

    @pytest.mark.parametrize(
        "command",
        [
            "git commit --no-verify -m 'x'",
            "git commit -n -m 'x'",
            "git commit -anm 'x'",
            "git -c core.editor=true commit -n -m 'x'",
            "git -C repo --no-pager commit --no-verify -m 'x'",
        ],
    )
    def test_blocks_commit_without_verification(self, command: str):
        response = self.run_command(command)

        assert response["decision"] == "deny"
        assert "pre-commit" in str(response["reason"])

    @pytest.mark.parametrize(
        "command",
        [
            "uv add numpy",
            "uv pip list",
            "pip list",
            "git commit -m 'feat(core): add -n flag docs'",
            "git commit -am 'fix: x'",
            "echo 'pip install numpy'",
            "uv run pytest -q",
            "git -c core.editor=true commit -m 'x'",
            "git -C repo log -n 3",
        ],
    )
    def test_allows_other_commands(self, command: str):
        response = self.run_command(command)

        assert response == {"decision": "allow"}

    def test_fails_open_on_malformed_input(self):
        result = run_hook("pretooluse-guard-command.py", {"toolCall": {}})

        assert result.returncode == 0
        assert json.loads(result.stdout) == {"decision": "allow"}

    def test_outputs_ascii_safe_json_under_cp1252(self):
        result = run_hook(
            "pretooluse-guard-command.py",
            {
                "hookEventName": "PreToolUse",
                "toolCall": {
                    "id": "call-1",
                    "name": "run_command",
                    "args": {"CommandLine": "pip install numpy"},
                },
            },
            env={"PYTHONIOENCODING": "cp1252"},
        )

        assert result.returncode == 0
        response = json.loads(result.stdout)
        assert response["decision"] == "deny"
        assert "uv add" in str(response["reason"])


class TestCodexHook:
    @pytest.mark.parametrize(
        ("command", "hint"),
        [
            ("uv run python -m pip install numpy", "uv add"),
            ("git -C repo commit -n", "pre-commit"),
            ("uv sync", None),
            ("echo '", None),
            (None, None),
        ],
    )
    def test_pre_tool_use(self, command: str | None, hint: str | None):
        config = json.loads((REPO_ROOT / ".codex/hooks.json").read_text())
        pre = config["hooks"]["PreToolUse"][0]
        assert pre["matcher"] == "Bash"
        hook = pre["hooks"][0]
        assert hook["type"] == "command"
        result = subprocess.run(
            ["sh", "-c", hook["command"]],
            cwd=REPO_ROOT / "tests",
            input=json.dumps(
                {
                    "hook_event_name": "PreToolUse",
                    "tool_name": "Bash",
                    "tool_input": {"command": command},
                }
            ),
            text=True,
            capture_output=True,
            check=True,
            timeout=30,
        )
        response = json.loads(result.stdout)
        if hint is None:
            assert response == {}
        else:
            decision = response["hookSpecificOutput"]
            assert decision["hookEventName"] == "PreToolUse"
            assert decision["permissionDecision"] == "deny"
            assert hint in decision["permissionDecisionReason"]
