from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_source_files_exist():
    for rel in ("ml-service/app.py", "frontend/package.json", "backend-php/composer.json",
                "compose.yaml", "README.md"):
        assert (ROOT / rel).exists(), rel
