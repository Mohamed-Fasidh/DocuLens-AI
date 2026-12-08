import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import requests
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parents[1]

SOURCES = {
    "earth.txt": "https://science.nasa.gov/earth/facts/",
    "mars.txt": "https://science.nasa.gov/mars/facts/",
    "moon.txt": "https://science.nasa.gov/moon/facts/",
}

SECTIONS = {
    "introduction",
    "namesake",
    "potential for life",
    "size and distance",
    "orbit and rotation",
    "moons",
    "rings",
    "formation",
    "structure",
    "surface",
    "atmosphere",
    "magnetosphere",
    "how the moon got its name",
}

documents = {}
manifest = []

for filename, url in SOURCES.items():
    print(f"\nDownloading {filename}", flush=True)

    response = requests.get(
        url,
        timeout=(10, 60),
        headers={"User-Agent": "DocuLens-Educational-Project/1.0"},
    )

    response.raise_for_status()

    soup = BeautifulSoup(response.content, "html.parser")

    main = soup.find("main") or soup.find("article")

    if main is None:
        raise RuntimeError(f"Main content missing: {filename}")

    for element in main.select(
        "script, style, nav, footer, header, "
        "button, figure, figcaption, aside"
    ):
        element.decompose()

    sections = []
    active = False
    seen = set()

    for element in main.find_all(
        ["h2", "h3", "h4", "p"]
    ):
        text = re.sub(
            r"\s+", " ", element.get_text(" ", strip=True)
        ).strip()

        if not text:
            continue

        if element.name in ("h2", "h3", "h4"):
            active = text.lower() in SECTIONS

            if active:
                sections.append("\n" + text + "\n")

        elif active and len(text) >= 40:
            if text not in seen:
                sections.append(text)
                seen.add(text)

    body = "\n\n".join(sections)

    if len(body) < 2000:
        raise RuntimeError(
            f"Insufficient scientific content: {filename}. "
            f"Extracted {len(body)} characters."
        )

    content = (
        f"Document: {filename.replace('.txt', '').title()} Facts\n"
        f"Publisher: NASA Science\n"
        f"Source: {url}\n\n"
        + body
        + "\n"
    )

    documents[filename] = content

    manifest.append({
        "document": filename,
        "publisher": "NASA Science",
        "source_url": url,
        "retrieved_at": datetime.now(timezone.utc).isoformat(),
        "characters": len(content),
        "sha256": hashlib.sha256(
            content.encode("utf-8")
        ).hexdigest(),
        "extraction": "Selected scientific sections",
    })

    print("Characters:", len(content))
    print("Words:", len(content.split()))

# Write only after all three documents pass validation.

for filename, content in documents.items():
    (ROOT / "data" / filename).write_bytes(
        content.encode("utf-8")
    )

(ROOT / "docs").mkdir(exist_ok=True)

(ROOT / "docs" / "sources.json").write_text(
    json.dumps(manifest, indent=2),
    encoding="utf-8",
)

print("\nDOCUMENT INGESTION COMPLETED")
