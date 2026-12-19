"""Commands that search nothing must not import PyTorch (docs/architecture.md#layers), and the
AlphaZero search itself runs on any evaluator without it."""

import subprocess
import sys


def modules_after(code: str) -> set[str]:
    """The top-level modules loaded by a fresh interpreter after running `code`."""
    script = f"import sys\n{code}\nprint(' '.join(sys.modules))"
    out = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=True)
    return {name.split(".")[0] for name in out.stdout.split()}


def test_info_does_not_import_torch() -> None:
    code = "from ox_zero.cli import main\ntry:\n    main(['info'])\nexcept SystemExit:\n    pass"
    assert "torch" not in modules_after(code)


def test_search_does_not_import_torch() -> None:
    assert "torch" not in modules_after("import ox_zero.ai.alphazero.search")
