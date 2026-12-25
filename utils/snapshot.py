"""Copy the training sources alongside each run's configuration."""
from pathlib import Path
from shutil import copy2


def save_code_snapshot(output_dir):
    root = Path(__file__).resolve().parents[1]
    snapshot = Path(output_dir) / "code"
    sources = [p for p in root.iterdir() if p.is_file() and (
        p.suffix in {".py", ".sh", ".yaml", ".yml", ".toml"}
        or p.name in {"requirements-pc.txt", "README.md", "LICENSE"}
    )]
    for folder in ("datasets", "model", "processor", "solver", "utils"):
        sources.extend(p for p in (root / folder).rglob("*")
                       if p.is_file() and "__pycache__" not in p.parts
                       and p.name.endswith((".py", ".sh", ".yaml", ".yml", ".txt.gz")))
    snapshot.mkdir()
    for path in sources:
        target = snapshot / path.relative_to(root)
        target.parent.mkdir(parents=True, exist_ok=True)
        copy2(path, target)
    return snapshot
