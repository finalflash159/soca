"""The CLI's configuration-only commands must not import model frameworks.

`soca status`, `soca profiles`, `soca llm-models` and `soca asr-models` read
registries and print tables. None of them constructs a model, so none of them
has a reason to pay for a model framework import.

That property currently holds, and it is worth a lot: measured 2026-12-07,
`import soca.cli` costs 211 ms and `soca status` completes in 230 ms. The
roadmap recorded 2,470 ms for the same command on 2026-08-15, when
`soca.cli` reached `soca.app.voice_loop` at module scope and pulled
`transformers` (791 ms), `torchaudio` (414 ms) and `torch` (401 ms) in order to
print a table. The repair was to defer those imports into the command bodies
that need them -- `run_voice_loop` is imported inside the `voice` command, not
at module scope.

Nothing enforced it. One `from soca.app import run_voice_loop` moved back to
the top of `soca/cli.py` returns the 10x regression with a green CI, which is
how the identity defect in ADR 0013 stayed hidden for fourteen weeks: the state
was wrong and nothing probed it.

This asserts the import boundary rather than the wall-clock time. Elapsed time
on a shared CI runner is noisy and would have to be given a slack wide enough
to hide the regression it is meant to catch; "`torch` is not in `sys.modules`"
is exact, and it is the thing that actually causes the latency.
"""

from __future__ import annotations

import subprocess
import sys

import pytest

# Commands that report configuration and nothing else.
CONFIG_ONLY_COMMANDS = ("status", "profiles", "llm-models", "asr-models")

# The four frameworks that dominated the 2,470 ms startup. `llama_cpp` is
# deliberately absent: `soca.llm.llamacpp_runner` imports it at module scope, so
# it is on the current path at 19 ms. It is a ctypes binding, not a tensor
# framework, and it loads no weights at import. Adding it here would fail today
# and say nothing about startup cost.
FORBIDDEN_FRAMEWORKS = ("torch", "transformers", "torchaudio", "onnxruntime")

# A clean interpreter is required. By the time this module runs, pytest has
# collected the suite and `torch` is already resident via the ASR tests, so an
# in-process check would pass regardless of what the CLI imports.
_PROBE = """
import sys

FORBIDDEN = {forbidden!r}


class BlockModelFrameworks:
    def find_spec(self, fullname, path=None, target=None):
        prefixes = tuple(name + "." for name in FORBIDDEN)
        if fullname in FORBIDDEN or fullname.startswith(prefixes):
            raise RuntimeError("blocked framework import: " + fullname)
        return None


sys.meta_path.insert(0, BlockModelFrameworks())

{body}

print("import-boundary-ok")
"""


def _run_probe(body: str) -> subprocess.CompletedProcess[str]:
    script = _PROBE.format(forbidden=FORBIDDEN_FRAMEWORKS, body=body)
    return subprocess.run(
        [sys.executable, "-c", script],
        check=False,
        capture_output=True,
        text=True,
    )


@pytest.mark.parametrize("command", CONFIG_ONLY_COMMANDS)
def test_config_only_command_does_not_import_model_frameworks(command: str) -> None:
    # `catch_exceptions=False` matters: CliRunner would otherwise absorb the
    # blocker's RuntimeError into a non-zero exit code and lose the module name.
    completed = _run_probe(
        f"""
from click.testing import CliRunner

from soca.cli import main

result = CliRunner().invoke(main, [{command!r}], catch_exceptions=False)
if result.exit_code != 0:
    raise SystemExit(f"soca {command} exited {{result.exit_code}}: {{result.output}}")
"""
    )

    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip().endswith("import-boundary-ok")


def test_importing_the_cli_module_does_not_import_model_frameworks() -> None:
    # Separate from the command tests: this one fails if the regression is a
    # module-scope import, which is the specific mistake being guarded against,
    # and it localises the failure to `soca.cli` rather than to a command body.
    completed = _run_probe("import soca.cli")

    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == "import-boundary-ok"


def test_the_blocker_rejects_a_module_that_does_import_a_framework() -> None:
    """Negative control: proves the probe can fail.

    `soca.app.voice_loop` legitimately imports all four frameworks -- it is the
    voice path. If this passes, the blocker is not installed correctly and every
    assertion above is vacuous.
    """
    completed = _run_probe("import soca.app.voice_loop")

    assert completed.returncode != 0
    assert "blocked framework import:" in completed.stderr
    assert "import-boundary-ok" not in completed.stdout
