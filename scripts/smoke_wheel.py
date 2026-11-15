"""Exercise the installed wheel's viewer outside every source checkout."""
import argparse
from pathlib import Path
import subprocess
import tempfile
import textwrap


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", required=True, type=Path)
    args = parser.parse_args()
    code = textwrap.dedent('''
        import json, re, tempfile
        from pathlib import Path
        import betalens
        from fastapi.testclient import TestClient
        from betalens.experiments import ExperimentStore
        from betalens.experiments.api import create_app
        assert "site-packages" in str(Path(betalens.__file__))
        with tempfile.TemporaryDirectory() as folder:
            with ExperimentStore(folder) as store:
                store.register_factor(key="smoke", name="smoke")
            with TestClient(create_app(folder)) as client:
                page = client.get("/")
                assert page.status_code == 200
                assets = re.findall(r'(?:src|href)="(/assets/[^\\"]+)"', page.text)
                assert assets
                for asset in assets:
                    assert client.get(asset).status_code == 200, asset
                provenance = client.get("/viewer-manifest.json").json()
                assert len(provenance["source_commit"]) == 40
        print("Installed wheel viewer and static resources passed")
    ''')
    with tempfile.TemporaryDirectory() as folder:
        subprocess.run([str(args.python.absolute()), "-I", "-c", code], cwd=folder, check=True)


if __name__ == "__main__":
    main()
