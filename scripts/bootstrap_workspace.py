"""Install four already-cloned repositories into separate local environments."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

NAMES = ("betalens", "betalens-db-manager", "betalens-factor", "betalens-dashboard")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", required=True, type=Path)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--skip-frontends", action="store_true")
    args = parser.parse_args()
    root = args.workspace.expanduser().resolve()
    for name in NAMES:
        if not (root / name / "pyproject.toml").is_file():
            parser.error(f"clone Janiszzz/{name} into {root / name} first")
    core = root / "betalens"
    for name in NAMES:
        repo = root / name
        subprocess.run([args.python, "-m", "venv", str(repo / ".venv")], check=True)
        python = repo / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        subprocess.run([str(python), "-m", "pip", "install", "--upgrade", "pip"], check=True)
        requirements = [str(repo) + ("[files,test]" if name == "betalens-db-manager" else "[test]")]
        if name == "betalens":
            requirements = [str(core) + "[full,test,docs]"]
        elif name != "betalens-db-manager":
            requirements.insert(0, str(core) + "[full,test]")
            if name == "betalens-dashboard":
                requirements.append(str(root / "betalens-factor"))
        command = [str(python), "-m", "pip", "install"]
        for requirement in requirements:
            command += ["-e", requirement]
        subprocess.run(command, check=True)
    if not args.skip_frontends:
        for relative in ["betalens-db-manager/frontend", "betalens-dashboard/dashboard/frontend", "betalens-dashboard/experiment-dashboard"]:
            subprocess.run(["npm.cmd" if os.name == "nt" else "npm", "ci"], cwd=root / relative, check=True)
    (root / "runtime").mkdir(exist_ok=True)
    print(f"Workspace ready: {root}")
    print(f'Bash: export BETALENS_FACTOR_ROOT="{root / "betalens-factor"}"')
    print(f'Bash: export BETALENS_RUNTIME_DIR="{root / "runtime"}"')
    print(f'PowerShell: $env:BETALENS_FACTOR_ROOT="{root / "betalens-factor"}"')
    print(f'PowerShell: $env:BETALENS_RUNTIME_DIR="{root / "runtime"}"')


if __name__ == "__main__":
    main()
