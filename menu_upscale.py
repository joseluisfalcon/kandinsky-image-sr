"""Interactive wizard for Kandinsky ImageSR 2.0."""

from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = "kandinskylab/Kandinsky-ImageSR-2.0"
HF_CACHE = ROOT / ".hf-cache"
RESET = "\033[0m"
BOLD = "\033[1m"
DIM = "\033[2m"
RED = "\033[31m"
GREEN = "\033[32m"
YELLOW = "\033[33m"
CYAN = "\033[36m"
COLOR = sys.stdout.isatty() and "NO_COLOR" not in os.environ


def _enable_ansi() -> None:
    if os.name == "nt":
        os.system("")


def _c(text: str, color: str) -> str:
    return f"{color}{text}{RESET}" if COLOR else text


def _num(number: str, required: bool = False, color: str | None = None) -> str:
    chosen = color if color is not None else (RED if required else CYAN)
    return _c(f"{number:>2}", f"{BOLD}{chosen}")


def _tag(text: str, color: str) -> str:
    return _c(f"[{text}]", color)


def _menu_line(
    number: str,
    label: str,
    tag_text: str,
    tag_color: str,
    value: str,
    required: bool = False,
) -> str:
    return f"  {_num(number, required)}  {label:<20} {_tag(tag_text, tag_color)}  {value}"


@dataclass
class WizardState:
    input_path: Path | None = None
    output_path: Path | None = None
    upscale_factor: int = 4
    creativity: int | None = None
    model: str = DEFAULT_MODEL
    device: str = "cuda"
    attention: str = "native"
    overlap: float | None = None
    auto_output: bool = True


def _suggest_output(input_path: Path, factor: int) -> Path:
    return input_path.with_name(f"{input_path.stem}_x{factor}.png")


def _path_value(path: Path | None, required: bool) -> str:
    if path is None:
        return _c("not set", RED if required else YELLOW)
    return str(path)


def _optional(value: object, default: str = "default") -> str:
    return default if value is None else str(value)


def _hf_cache_display() -> str:
    return os.environ.get("HF_HOME") or os.environ.get("HF_HUB_CACHE") or str(HF_CACHE)


def _inference_env() -> dict[str, str]:
    env = os.environ.copy()
    if env.get("HF_HOME") or env.get("HF_HUB_CACHE"):
        return env
    HF_CACHE.mkdir(parents=True, exist_ok=True)
    env["HF_HOME"] = str(HF_CACHE)
    env.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    return env


def _print_menu(state: WizardState) -> None:
    print()
    print(_c("Kandinsky ImageSR 2.0 - Upscale Wizard", BOLD))
    print(_c("-" * 60, DIM))
    print(_menu_line("1", "Input image", "REQUIRED", RED, _path_value(state.input_path, True), True))
    print(_menu_line("2", "Output image", "REQUIRED", RED, _path_value(state.output_path, True), True))
    print(_menu_line("3", "Upscale factor", "optional", GREEN, f"x{state.upscale_factor}"))
    print(_menu_line("4", "Creativity 0-8", "optional", GREEN, _optional(state.creativity)))
    print(_menu_line("5", "Model", "optional", GREEN, state.model))
    print(_menu_line("6", "Device", "optional", GREEN, state.device))
    print(_menu_line("7", "Attention", "optional", GREEN, state.attention))
    print(_menu_line("8", "Overlap 0-1", "optional", GREEN, _optional(state.overlap, "model default")))
    print(_c("-" * 60, DIM))
    print(f"  {_num('9', color=GREEN)}  Run upscale")
    print(f"  {_num('0', color=YELLOW)}  Exit")
    print(_c("Red = required, cyan = optional.", DIM))
    print(_c(f"HF cache: {_hf_cache_display()}", DIM))


def _clean(raw: str) -> str:
    return raw.strip().strip('"').strip("'")


def _resolve_path(raw: str) -> Path:
    return Path(raw).expanduser().resolve()


def _ask_input(state: WizardState) -> None:
    raw = _clean(input("Input image path (blank keeps current): "))
    if not raw:
        return
    path = _resolve_path(raw)
    if not path.is_file():
        print(_c(f"Input file not found: {path}", RED))
        return
    state.input_path = path
    if state.auto_output:
        state.output_path = _suggest_output(path, state.upscale_factor)
        print(_c(f"Suggested output: {state.output_path}", GREEN))


def _ask_output(state: WizardState) -> None:
    raw = _clean(input("Output image path ('auto' for suggestion, blank keeps current): "))
    if not raw:
        return
    if raw.lower() == "auto":
        state.auto_output = True
        if state.input_path is None:
            print(_c("Set the input image first to generate an automatic output name.", YELLOW))
            return
        state.output_path = _suggest_output(state.input_path, state.upscale_factor)
        print(_c(f"Output set to: {state.output_path}", GREEN))
        return
    path = _resolve_path(raw)
    if not path.suffix:
        print(_c("Output needs a file extension, for example .png", RED))
        return
    state.output_path = path
    state.auto_output = False


def _ask_factor(state: WizardState) -> None:
    raw = input(f"Upscale factor [1/2/4, current x{state.upscale_factor}]: ").strip()
    if not raw:
        return
    if raw not in {"1", "2", "4"}:
        print(_c("Choose 1, 2 or 4.", RED))
        return
    state.upscale_factor = int(raw)
    if state.auto_output and state.input_path is not None:
        state.output_path = _suggest_output(state.input_path, state.upscale_factor)
        print(_c(f"Suggested output: {state.output_path}", GREEN))


def _ask_creativity(state: WizardState) -> None:
    current = _optional(state.creativity)
    raw = input(f"Creativity 0-8 [current: {current}, 'default' resets]: ").strip().lower()
    if not raw:
        return
    if raw == "default":
        state.creativity = None
        return
    try:
        value = int(raw)
    except ValueError:
        print(_c("Creativity must be an integer from 0 to 8.", RED))
        return
    if not 0 <= value <= 8:
        print(_c("Creativity must be between 0 and 8.", RED))
        return
    state.creativity = value


def _ask_model(state: WizardState) -> None:
    raw = input(f"Model [{state.model}] (blank keeps, 'default' resets): ").strip()
    if not raw:
        return
    state.model = DEFAULT_MODEL if raw.lower() == "default" else raw


def _ask_device(state: WizardState) -> None:
    raw = input(f"Device [{state.device}] (cuda, cuda:0, cpu): ").strip()
    if not raw:
        return
    state.device = raw


def _ask_attention(state: WizardState) -> None:
    choices = {"auto", "flash", "flash3", "native"}
    raw = input(f"Attention [{state.attention}] (native, auto, flash, flash3): ").strip().lower()
    if not raw:
        return
    if raw not in choices:
        print(_c("Choose native, auto, flash or flash3.", RED))
        return
    state.attention = raw


def _ask_overlap(state: WizardState) -> None:
    current = _optional(state.overlap, "model default")
    raw = input(f"Overlap 0-1 [current: {current}, 'default' resets]: ").strip().lower()
    if not raw:
        return
    if raw == "default":
        state.overlap = None
        return
    try:
        value = float(raw)
    except ValueError:
        print(_c("Overlap must be a number from 0 to just under 1.", RED))
        return
    if not 0 <= value < 1:
        print(_c("Overlap must be from 0 to just under 1.", RED))
        return
    state.overlap = value


def _interpreter() -> str:
    candidates = [
        ROOT / ".venv" / "Scripts" / "python.exe",
        ROOT / ".venv" / "bin" / "python",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    return sys.executable


def _build_command(state: WizardState) -> list[str]:
    if state.input_path is None or state.output_path is None:
        raise ValueError("Input and output paths are required")
    command = [
        _interpreter(),
        str(ROOT / "scripts" / "run_inference.py"),
        "--input",
        str(state.input_path),
        "--output",
        str(state.output_path),
        "--model",
        state.model,
        "--upscale-factor",
        str(state.upscale_factor),
        "--device",
        state.device,
        "--attention",
        state.attention,
    ]
    if state.creativity is not None:
        command.extend(["--creativity", str(state.creativity)])
    if state.overlap is not None:
        command.extend(["--overlap", str(state.overlap)])
    return command


def _run(state: WizardState) -> bool:
    if state.input_path is None:
        print(_c("Set option 1 (input image) before running.", RED))
        return False
    if not state.input_path.is_file():
        print(_c(f"Input file not found: {state.input_path}", RED))
        return False
    if state.output_path is None:
        print(_c("Set option 2 (output image) before running.", RED))
        return False
    if not state.output_path.suffix:
        print(_c("Output needs a file extension, for example .png", RED))
        return False
    script = ROOT / "scripts" / "run_inference.py"
    if not script.is_file():
        print(_c(f"Inference script not found: {script}", RED))
        return False
    print()
    print(_c("Running inference. The first run may download the model; this can take a while.", DIM))
    print(_c(f"Hugging Face cache: {_hf_cache_display()}", DIM))
    try:
        result = subprocess.run(_build_command(state), cwd=ROOT, env=_inference_env())
    except OSError as exc:
        print(_c(f"Could not start inference: {exc}", RED))
        return False
    if result.returncode != 0:
        print(_c(f"Inference failed with exit code {result.returncode}.", RED))
        return False
    print(_c(f"Done: {state.output_path}", GREEN))
    return True


def main() -> int:
    _enable_ansi()
    state = WizardState()
    try:
        while True:
            _print_menu(state)
            choice = input("Select an option: ").strip()
            if choice == "0":
                print(_c("Exiting.", GREEN))
                return 0
            if choice == "1":
                _ask_input(state)
            elif choice == "2":
                _ask_output(state)
            elif choice == "3":
                _ask_factor(state)
            elif choice == "4":
                _ask_creativity(state)
            elif choice == "5":
                _ask_model(state)
            elif choice == "6":
                _ask_device(state)
            elif choice == "7":
                _ask_attention(state)
            elif choice == "8":
                _ask_overlap(state)
            elif choice == "9":
                _run(state)
                input("Press Enter to return to the menu...")
            else:
                print(_c(f"Unknown option: {choice}", RED))
    except KeyboardInterrupt:
        print()
        print(_c("Cancelled.", YELLOW))
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
