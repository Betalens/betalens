"""Check that the frozen viewer matches its recorded UI source build."""
import hashlib
import json
from pathlib import Path
import re


def main():
    root = Path(__file__).resolve().parents[1] / "betalens/experiments/web"
    manifest = json.loads((root / "viewer-manifest.json").read_text())
    if manifest["format"] != 1 or not re.fullmatch(r"[0-9a-f]{40}", manifest["source_commit"]):
        raise SystemExit("Invalid viewer provenance")
    actual = {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in root.rglob("*") if p.is_file() and p.name != "viewer-manifest.json"}
    if actual != manifest["files"]:
        raise SystemExit("Viewer files differ from their manifest")
    html = (root / "index.html").read_text()
    for resource in re.findall(r'(?:src|href)="(/assets/[^\"]+)"', html):
        if not (root / resource.lstrip("/")).is_file():
            raise SystemExit("Missing viewer resource: " + resource)
    print(f"Viewer verified: {len(actual)} files, UI {manifest['source_commit']}")


if __name__ == "__main__":
    main()
