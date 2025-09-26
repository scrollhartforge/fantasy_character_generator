import json
import os
from typing import Dict, List

from flask import Flask, abort, jsonify, render_template

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CHARACTERS_DIR = os.path.join(BASE_DIR, "characters")

app = Flask(__name__)


def discover_characters() -> List[Dict[str, object]]:
    """Return metadata and payload for every character JSON on disk."""
    characters = []
    if not os.path.isdir(CHARACTERS_DIR):
        return characters

    for filename in sorted(os.listdir(CHARACTERS_DIR)):
        if not filename.lower().endswith(".json"):
            continue

        path = os.path.join(CHARACTERS_DIR, filename)
        try:
            with open(path, "r", encoding="utf-8") as handle:
                data = json.load(handle)
        except (OSError, json.JSONDecodeError):
            # Skip unreadable or corrupt files rather than crashing the app.
            continue

        slug, _ = os.path.splitext(filename)
        identity = data.get("identity", {})
        label = identity.get("character_name") or slug.replace("_", " ")

        summary_bits: List[str] = []
        level = identity.get("level")
        if isinstance(level, int):
            summary_bits.append(f"Level {level}")
        race = identity.get("race")
        if isinstance(race, str) and race.strip():
            summary_bits.append(race.strip())
        char_class = identity.get("class")
        if isinstance(char_class, str) and char_class.strip():
            summary_bits.append(char_class.strip())
        summary = " | ".join(summary_bits)

        characters.append(
            {
                "slug": slug,
                "label": label,
                "summary": summary,
                "data": data,
            }
        )

    return characters


@app.route("/")
def index():
    characters = discover_characters()
    options = [
        {
            "slug": item["slug"],
            "label": item["label"],
            "summary": item["summary"],
        }
        for item in characters
    ]
    character_map = {item["slug"]: item["data"] for item in characters}
    return render_template(
        "character_browser.html",
        character_options=options,
        characters_json=character_map,
    )


@app.route("/api/characters/<slug>")
def character_api(slug: str):
    characters = {item["slug"]: item["data"] for item in discover_characters()}
    character = characters.get(slug)
    if not character:
        abort(404)
    return jsonify(character)


if __name__ == "__main__":
    app.run(debug=True)
