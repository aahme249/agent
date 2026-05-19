import subprocess
import sys
import tempfile
from pathlib import Path


def invoke(code: str, timeout: int = 30) -> str:
    with tempfile.NamedTemporaryFile(suffix=".py", mode="w", delete=False) as f:
        f.write(code)
        tmp_path = f.name

    try:
        result = subprocess.run(
            [sys.executable, tmp_path],
            capture_output=True,
            text=True,
            timeout=timeout,
            env={"PATH": "/usr/bin:/bin"},  # restricted env
        )
        stdout = result.stdout.strip()
        stderr = result.stderr.strip()
        if result.returncode != 0:
            return f"ERROR (exit {result.returncode}):\n{stderr}"
        return stdout or "(no output)"
    except subprocess.TimeoutExpired:
        return f"ERROR: code execution timed out after {timeout}s"
    finally:
        Path(tmp_path).unlink(missing_ok=True)
