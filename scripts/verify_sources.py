import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

manifest = json.loads(
    (ROOT / "docs/sources.json").read_text(encoding="utf-8")
)

if len(manifest) != 3:
    raise RuntimeError("Expected three source documents")

for item in manifest:
    path = ROOT / "data" / item["document"]
    actual = hashlib.sha256(path.read_bytes()).hexdigest()

    if actual != item["sha256"]:
        raise RuntimeError(f"Integrity failure: {path.name}")

    print(f"{path.name}: SHA256 PASS")

print("DOCUMENT INTEGRITY: PASS")
