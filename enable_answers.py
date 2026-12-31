"""Enable optional free answers for the local Docker Compose stack."""

import getpass
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent


def parse_key(raw):
    value = raw.strip().removeprefix("\ufeff").strip()
    if not value or value == "\x16":
        raise ValueError("No key received. Paste the full key before pressing Enter.")
    value = value.removeprefix("OPENROUTER_API_KEY=").strip()
    if value[:1] in ("'", '"') and value.endswith(value[0]):
        value = value[1:-1].strip()
    if not re.fullmatch(r"sk-or-[A-Za-z0-9_-]{14,}", value):
        raise ValueError("Paste one complete OpenRouter key starting with sk-or-.")
    return value


def prompt_key():
    if sys.platform == "win32" and "--terminal" not in sys.argv:
        try:
            import tkinter as tk
            from tkinter import messagebox, simpledialog

            root = tk.Tk()
        except (ImportError, RuntimeError):
            pass
        except tk.TclError:
            pass
        else:
            root.withdraw()
            try:
                while True:
                    raw = simpledialog.askstring(
                        "ModelRoute · Free answers",
                        "Paste your OpenRouter key here (Ctrl+V).\n"
                        "Click OK to save it locally and restart ModelRoute.",
                        show="*",
                        parent=root,
                    )
                    if raw is None:
                        sys.exit("Cancelled. No key saved.")
                    try:
                        return parse_key(raw)
                    except ValueError as exc:
                        messagebox.showwarning("Check your key", str(exc), parent=root)
            finally:
                root.destroy()
    if not sys.stdin.isatty():
        sys.exit("Run this command in an interactive terminal.")
    while True:
        try:
            return parse_key(getpass.getpass("OpenRouter key (hidden): "))
        except ValueError as exc:
            print(exc, "Try right-click to paste, or Ctrl+C to cancel.")


def main():
    home = Path(os.environ.get("LOCALAPPDATA", Path.home() / ".config"))
    default = home / "ModelRoute" / "openrouter_key.txt"
    path = Path(os.environ.get("OPENROUTER_KEY_PATH") or default).expanduser().resolve()
    if (
        not path.exists()
        and path == default
        and (ROOT / "secrets/openrouter_key").is_file()
    ):
        path = ROOT / "secrets/openrouter_key"
    if not path.is_file() or not path.stat().st_size or "--replace" in sys.argv:
        print("Create a key at https://openrouter.ai/keys")
        key = prompt_key()
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        with open(
            path,
            "w",
            encoding="utf8",
            opener=lambda name, flags: os.open(name, flags, 0o600),
        ) as f:
            f.write(key)

    print("Starting the local app with free answers enabled...")
    cmd = ["docker", "compose", "-f", "compose.yaml", "-f", "compose.generation.yaml"]
    env = {**os.environ, "OPENROUTER_KEY_PATH": path.as_posix()}

    def compose(*args, capture=False):
        return subprocess.run(
            [*cmd, *args],
            cwd=ROOT,
            env=env,
            check=True,
            text=True,
            capture_output=capture,
        ).stdout

    compose("up", "--build", "--force-recreate", "-d", "--wait")
    port = int(compose("port", "web", "8080", capture=True).strip().rsplit(":", 1)[1])
    with urlopen(f"http://127.0.0.1:{port}/api/generation", timeout=10) as response:
        if json.load(response).get("enabled") is not True:
            sys.exit("No key loaded. Run python enable_answers.py --replace.")
    print(f"Key loaded. Open http://localhost:{port}/ and click Route & Generate.")
    print("If OpenRouter rejects the key, run python enable_answers.py --replace.")


if __name__ == "__main__":
    main()
