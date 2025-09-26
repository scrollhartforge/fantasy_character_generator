# dnd_character_generator.py
# pip install openai
import base64
import datetime
import hashlib
import json
import os
import re
import textwrap
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed

from openai import OpenAI, BadRequestError

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError:
    Image = ImageDraw = ImageFont = None

client = OpenAI(
    api_key="api key here"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CACHE_DIR = os.path.join(BASE_DIR, ".cache", "characters")
IMAGES_DIR = os.path.join(BASE_DIR, "characters", "images")
#DEFAULT_MODEL = "gpt-5"
DEFAULT_MODEL = "gpt-5-nano"
DEFAULT_IMAGE_MODEL = "gpt-image-1"
DEFAULT_MAX_WORKERS = max(1, min(4, (os.cpu_count() or 1)))


_FALLBACK_PIXEL_BASE64 = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/wIAAgAB/ilp3wAAAABJRU5ErkJggg=="
)


ARCHETYPE_SUGGESTIONS = [
    "wanderer storyteller",
    "guild artisan",
    "battle-scarred mercenary",
    "occult scholar",
    "streetwise fixer",
    "noble schemer",
    "shadowed oracle",
]
DEFAULT_ARCHETYPE = ARCHETYPE_SUGGESTIONS[0]
DEFAULT_GENRE = "fantasy"

# ---- JSON schema the model MUST follow every time ----
# Tweak or extend fields as you like; the model will adhere to this shape.
CHARACTER_PROFILE_SCHEMA = {
    "name": "CharacterProfile",
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "required": ["meta", "profile", "system_stats", "image"],
        "properties": {
            "meta": {
                "type": "object",
                "additionalProperties": False,
                "required": ["generation_seed", "created_utc", "tags"],
                "properties": {
                    "generation_seed": {"type": "string"},
                    "created_utc": {"type": "string"},
                    "tags": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                },
            },
            "profile": {
                "type": "object",
                "additionalProperties": False,
                "required": [
                    "name",
                    "occupation",
                    "race_species",
                    "gender",
                    "facial_features",
                    "appearance",
                    "voice_accent",
                    "quirks",
                ],
                "properties": {
                    "name": {"type": "string"},
                    "occupation": {"type": "string"},
                    "race_species": {"type": "string"},
                    "gender": {"type": "string"},
                    "facial_features": {"type": "string"},
                    "appearance": {"type": "string"},
                    "voice_accent": {"type": "string"},
                    "quirks": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                },
            },
            "system_stats": {
                "type": "array",
                "minItems": 1,
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "system": {"type": "string"},
                        "stat_block": {
                            "type": "array",
                            "minItems": 1,
                            "items": {
                                "type": "object",
                                "additionalProperties": False,
                                "required": ["label", "value"],
                                "properties": {
                                    "label": {"type": "string"},
                                    "value": {"type": "string"},
                                },
                            },
                        },
                        "notes": {"type": "string"},
                    },
                    "required": ["system", "stat_block", "notes"],
                },
            },
            "image": {
                "type": "object",
                "additionalProperties": {"type": "string"},
                "required": ["description", "style"],
                "properties": {
                    "description": {"type": "string"},
                    "style": {"type": "string"},
                },
            },
        },
    },
}

SYSTEM_INSTRUCTIONS = """
You are an imaginative RPG NPC generator.
- Produce richly sketched people suited for tabletop campaigns (fantasy by default unless noted otherwise).
- Use the provided archetype (character_type) as inspiration for personality and visuals.
- Populate every profile field with concise, vivid language (1-3 sentences each).
- Quirks must be an array of at least two unique behavioral or physical details.
- For system_stats, include 1-3 systems drawn from: D&D 5e, Pathfinder 2e, Daggerheart, Vampire 5e, or a system you judge appropriate. Match the archetype.
  * Each stat_block should be conveyed as 3-6 labeled entries highlighting gameplay-relevant traits.
  * Format stat_block as an array of objects, each containing "label" and "value" strings.
  * Keep values readable text such as "HP 12" or "Skill: +5 Stealth" instead of raw numbers only.
- image.description must read like a professional art prompt (subject, attire, lighting, mood).
- image.style should capture medium or vibe (for example "oil painting realism" or "cel-shaded concept art").
- meta.tags may include genre keywords, tone, or notable factions.
- Return ONLY valid JSON that matches the schema. No extra commentary.
"""
SCHEMA_FINGERPRINT = hashlib.sha256(
    json.dumps(CHARACTER_PROFILE_SCHEMA, sort_keys=True).encode("utf-8")
).hexdigest()




def _make_cache_key(*, seed: str, archetype: str, genre: str, systems: tuple[str, ...], model: str) -> str:
    payload = json.dumps(
        {
            "archetype": archetype,
            "genre": genre,
            "model": model,
            "schema": SCHEMA_FINGERPRINT,
            "seed": seed,
            "systems": list(systems),
        },
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _load_cached_character(cache_key: str) -> dict | None:
    path = os.path.join(CACHE_DIR, f"{cache_key}.json")
    if not os.path.isfile(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, json.JSONDecodeError):
        return None


def _save_cached_character(cache_key: str, character: dict) -> None:
    try:
        os.makedirs(CACHE_DIR, exist_ok=True)
        path = os.path.join(CACHE_DIR, f"{cache_key}.json")
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(character, handle, indent=2)
    except OSError:
        pass



def _normalize_systems(systems: Sequence[str] | None) -> list[str]:
    if not systems:
        return ["D&D 5e", "Pathfinder 2e", "Daggerheart"]
    normalized: list[str] = []
    seen: set[str] = set()
    for entry in systems:
        if entry is None:
            continue
        if not isinstance(entry, str):
            raise TypeError("systems entries must be strings or None")
        name = entry.strip()
        if not name:
            continue
        key = name.lower()
        if key in seen:
            continue
        seen.add(key)
        normalized.append(name)
    return normalized or ["D&D 5e"]



def _build_image_prompt(character: dict) -> tuple[str, str]:
    profile = character.get("profile", {})
    image_info = character.get("image", {})
    name = profile.get("name", "Unknown")
    race = profile.get("race_species", "")
    occupation = profile.get("occupation", "")
    gender = profile.get("gender", "")
    facial = profile.get("facial_features", "")
    appearance = profile.get("appearance", "")
    voice = profile.get("voice_accent", "")
    quirks = profile.get("quirks", []) or []
    base_description = image_info.get("description")
    if not base_description:
        desc_parts = [f"Portrait of {name}"]
        if race:
            desc_parts.append(race)
        if occupation:
            desc_parts.append(occupation)
        if appearance:
            desc_parts.append(appearance)
        if facial:
            desc_parts.append(f"Distinct facial traits: {facial}")
        if voice:
            desc_parts.append(f"Voice or accent cues: {voice}")
        if quirks:
            desc_parts.append("Quirks: " + ", ".join(quirks[:3]))
        base_description = ", ".join(desc_parts)
    style = image_info.get("style", "digital painting realism")
    prompt = f"{base_description}. Style: {style}. Character-focused portrait, detailed, dramatic lighting."
    return prompt, style





def _write_placeholder_image(file_path: str, *, title: str, prompt: str) -> None:
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    if Image is None or ImageDraw is None or ImageFont is None:
        binary = base64.b64decode(_FALLBACK_PIXEL_BASE64)
        with open(file_path, "wb") as handle:
            handle.write(binary)
        return
    try:
        image = Image.new("RGB", (768, 768), (34, 28, 48))
        draw = ImageDraw.Draw(image)
        font = ImageFont.load_default()
        title_text = textwrap.fill(title or "NPC Portrait", width=26)
        draw.multiline_text((32, 32), title_text, fill=(255, 255, 255), font=font, spacing=4)
        prompt_text = textwrap.fill(prompt, width=38)
        draw.multiline_text((32, 180), prompt_text, fill=(210, 210, 210), font=font, spacing=4)
        image.save(file_path, "PNG")
    except Exception:
        binary = base64.b64decode(_FALLBACK_PIXEL_BASE64)
        with open(file_path, "wb") as handle:
            handle.write(binary)



def _generate_character_image(character: dict, *, image_model: str | None = DEFAULT_IMAGE_MODEL) -> tuple[str | None, str | None]:
    prompt, _ = _build_image_prompt(character)
    image_info = character.setdefault("image", {})
    profile = character.get("profile", {})
    raw_name = profile.get("name", "character")
    safe_name = re.sub(r"[^a-zA-Z0-9_-]", "_", raw_name) or "character"
    digest = hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:8]
    filename = f"{safe_name}_{digest}.png"
    file_path = os.path.join(IMAGES_DIR, filename)

    if os.path.isfile(file_path) and not image_info.get("placeholder"):
        return prompt, file_path

    if image_model:
        try:
            response = client.images.generate(
                model=image_model,
                prompt=prompt,
                size="1024x1024",
            )
            image_data = response.data[0].b64_json
            if image_data:
                try:
                    binary = base64.b64decode(image_data)
                except (ValueError, TypeError) as decode_error:
                    print(f"[warn] Portrait decode failed: {decode_error}")
                else:
                    os.makedirs(IMAGES_DIR, exist_ok=True)
                    with open(file_path, "wb") as handle:
                        handle.write(binary)
                    image_info.pop("placeholder", None)
                    return prompt, file_path
            else:
                print(f"[warn] Portrait generation via {image_model} returned empty data.")
        except Exception as exc:
            print(f"[warn] Portrait generation via {image_model} failed: {exc}")

    _write_placeholder_image(file_path, title=raw_name or "NPC Portrait", prompt=prompt)
    image_info["placeholder"] = True
    print(f"[info] Placeholder portrait created at {file_path}")
    return prompt, file_path



def _mk_prompt(seed: str | None, archetype: str, genre: str, systems: Sequence[str]) -> str:
    now = datetime.datetime.utcnow().isoformat() + "Z"
    seed_text = seed or f"auto-{now}"
    system_text = ", ".join(systems)
    return textwrap.dedent(
        f"""
        Generate a memorable non-player character for tabletop roleplaying.
        Genre focus: {genre}.
        Archetype inspiration: {archetype}.
        Provide gameplay notes for these systems: {system_text}.
        Use generation seed: "{seed_text}" to guide your randomness.
        Output must strictly follow the provided JSON schema. No introductions, no markdown.
        Fill meta.generation_seed with "{seed_text}" and meta.created_utc with {now}.
        Add any fitting meta.tags (examples: {genre}, {archetype}).
    """
    ).strip()


def generate_character_profile(
    *,
    seed: str | None = None,
    archetype: str = DEFAULT_ARCHETYPE,
    genre: str = DEFAULT_GENRE,
    systems: Sequence[str] | None = None,
    model: str = DEFAULT_MODEL,
    use_cache: bool = True,
    image_model: str | None = DEFAULT_IMAGE_MODEL,
    extra_tags: Sequence[str] | None = None,
) -> dict:
    if not isinstance(archetype, str) or not archetype.strip():
        raise ValueError("archetype must be a non-empty string")
    archetype = archetype.strip()
    if not isinstance(genre, str) or not genre.strip():
        raise ValueError("genre must be a non-empty string")
    genre = genre.strip()
    if not isinstance(model, str) or not model.strip():
        raise ValueError("model must be a non-empty string")
    model = model.strip()
    if image_model is not None:
        if not isinstance(image_model, str) or not image_model.strip():
            raise ValueError("image_model must be a non-empty string")
        image_model = image_model.strip()

    normalized_seed = seed.strip() if isinstance(seed, str) else None
    if normalized_seed == "":
        normalized_seed = None

    system_list = _normalize_systems(systems)
    systems_tuple = tuple(system_list)

    cache_key: str | None = None
    if use_cache and normalized_seed:
        cache_key = _make_cache_key(
            seed=normalized_seed,
            archetype=archetype,
            genre=genre,
            systems=systems_tuple,
            model=model,
        )
        cached_character = _load_cached_character(cache_key)
        if cached_character is not None:
            if image_model:
                image_info = cached_character.setdefault("image", {})
                file_path = image_info.get("file_path")
                needs_image = image_info.get("placeholder") or not (file_path and os.path.isfile(file_path))
                if needs_image:
                    prompt_used, image_path = _generate_character_image(cached_character, image_model=image_model)
                    if prompt_used and not image_info.get("description"):
                        image_info["description"] = prompt_used.split(". Style:")[0]
                    if prompt_used:
                        image_info.setdefault("prompt", prompt_used)
                    if image_path:
                        image_info["file_path"] = image_path
                    if use_cache:
                        _save_cached_character(cache_key, cached_character)
            return cached_character

    prompt = _mk_prompt(normalized_seed, archetype, genre, system_list)

    sys_msg = {"role": "system", "content": SYSTEM_INSTRUCTIONS}
    usr_msg = {"role": "user", "content": prompt}

    schema_payload = {
        "name": CHARACTER_PROFILE_SCHEMA["name"],
        "schema": CHARACTER_PROFILE_SCHEMA["schema"],
        "strict": True,
    }
    response_format_payload = {
        "type": "json_schema",
        "json_schema": schema_payload,
    }

    try:
        resp = client.responses.create(
            model=model,
            input=[sys_msg, usr_msg],
            text={
                "format": {
                    "type": "json_schema",
                    **schema_payload,
                },
            },
        )
    except TypeError:
        resp = client.responses.create(
            model=model,
            input=[sys_msg, usr_msg],
            response_format=response_format_payload,
        )
    except BadRequestError as err:
        if getattr(err, "code", None) == "unknown_parameter":
            try:
                resp = client.responses.create(
                    model=model,
                    input=[sys_msg, usr_msg],
                    response_format=response_format_payload,
                )
            except TypeError:
                raise err
        else:
            raise

    try:
        character = resp.output_parsed if hasattr(resp, "output_parsed") else None
    except Exception:
        character = None

    if not character:
        output_text = getattr(resp, "output_text", None)
        if not output_text:
            output_text = resp.output[0].content[0].text
        character = json.loads(output_text)

    meta = character.setdefault("meta", {})
    tags = set(meta.get("tags") or [])
    tags.add(genre)
    tags.add(archetype)
    if extra_tags:
        for tag in extra_tags:
            if isinstance(tag, str) and tag.strip():
                tags.add(tag.strip())
    meta["tags"] = sorted(tags)
    if normalized_seed:
        meta["generation_seed"] = normalized_seed
    if not meta.get("created_utc"):
        meta["created_utc"] = datetime.datetime.utcnow().isoformat() + "Z"

    profile = character.setdefault("profile", {})
    quirks = profile.get("quirks") or []
    if not isinstance(quirks, list):
        quirks = [str(quirks)]
    cleaned_quirks = [q.strip() for q in quirks if isinstance(q, str) and q.strip()]
    if len(cleaned_quirks) < 2:
        cleaned_quirks.append("Always polishing a keepsake trinket when nervous.")
    profile["quirks"] = cleaned_quirks[:5]

    system_stats = character.get("system_stats") or []
    normalized_stats = []
    existing_keys = set()
    for entry in system_stats:
        if not isinstance(entry, dict):
            continue
        system_name = str(entry.get("system", "")).strip()
        if not system_name:
            continue
        key = system_name.lower()
        if key in existing_keys:
            continue
        raw_block = entry.get("stat_block")
        normalized_block = {}
        if isinstance(raw_block, dict):
            for k, v in raw_block.items():
                key_str = str(k).strip()
                if not key_str:
                    continue
                normalized_block[key_str] = str(v)
        elif isinstance(raw_block, list):
            for item in raw_block:
                if not isinstance(item, dict):
                    continue
                label = str(item.get("label", "")).strip()
                if not label:
                    continue
                value = str(item.get("value", "")).strip()
                normalized_block[label] = value or "?"
        elif raw_block:
            normalized_block = {"Notes": str(raw_block)}
        if not normalized_block:
            normalized_block = {"Notes": "Story-driven reference."}
        normalized_stats.append(
            {
                "system": system_name,
                "stat_block": normalized_block,
                "notes": str(entry.get("notes", "")).strip(),
            }
        )
        existing_keys.add(key)
    for system_name in system_list:
        key = system_name.lower()
        if key not in existing_keys:
            normalized_stats.append(
                {
                    "system": system_name,
                    "stat_block": {"Guidance": "Tailor mechanics to your table."},
                    "notes": "Add mechanical specifics during prep.",
                }
            )
            existing_keys.add(key)
    character["system_stats"] = normalized_stats

    image_info = character.setdefault("image", {})
    if not image_info.get("style"):
        image_info["style"] = "digital painting realism"

    prompt_used = image_path = None
    if image_model:
        prompt_used, image_path = _generate_character_image(character, image_model=image_model)
    if prompt_used:
        image_info["prompt"] = prompt_used
    if image_path:
        image_info["file_path"] = image_path

    if use_cache and cache_key:
        _save_cached_character(cache_key, character)
    return character


def generate_dnd_character(
    *,
    seed: str | None = None,
    character_type: str = DEFAULT_ARCHETYPE,
    genre: str = DEFAULT_GENRE,
    systems: Sequence[str] | None = None,
    level: int | None = None,
    difficulty_percent: int | None = None,
    model: str = DEFAULT_MODEL,
    use_cache: bool = True,
    image_model: str | None = DEFAULT_IMAGE_MODEL,
) -> dict:
    extra_tags = []
    if level is not None:
        extra_tags.append(f"level {level}")
    if difficulty_percent is not None:
        extra_tags.append(f"difficulty {difficulty_percent}%")
    return generate_character_profile(
        seed=seed,
        archetype=character_type,
        genre=genre,
        systems=systems,
        model=model,
        use_cache=use_cache,
        image_model=image_model,
        extra_tags=extra_tags,
    )


def generate_dnd_characters(
    count: int,
    *,
    archetype: str = DEFAULT_ARCHETYPE,
    genre: str = DEFAULT_GENRE,
    systems: Sequence[str] | None = None,
    seeds: Sequence[str | None] | None = None,
    model: str = DEFAULT_MODEL,
    use_cache: bool = True,
    image_model: str | None = DEFAULT_IMAGE_MODEL,
    max_workers: int | None = None,
) -> list[dict]:
    """Generate multiple characters concurrently while preserving order."""
    if count < 1:
        raise ValueError("count must be at least 1")

    normalized_seeds: list[str | None]
    if seeds is not None:
        seeds_list = list(seeds)
        if len(seeds_list) != count:
            raise ValueError("when providing seeds, length must match count")
        normalized_seeds = []
        for idx, entry in enumerate(seeds_list):
            if entry is None:
                normalized_seeds.append(None)
                continue
            if not isinstance(entry, str):
                raise TypeError(f"seeds[{idx}] must be a string or None")
            value = entry.strip()
            normalized_seeds.append(value or None)
    else:
        normalized_seeds = [None] * count

    if max_workers is not None:
        if max_workers < 1:
            raise ValueError("max_workers must be >= 1")
        worker_count = min(max_workers, count)
    else:
        worker_count = min(DEFAULT_MAX_WORKERS, count)

    results: list[dict | None] = [None] * count
    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        future_map = {}
        for idx in range(count):
            kwargs = {
                "seed": normalized_seeds[idx],
                "character_type": archetype,
                "genre": genre,
                "systems": systems,
                "model": model,
                "use_cache": use_cache,
                "image_model": image_model,
            }
            if kwargs["seed"] is None:
                kwargs.pop("seed")
            future = executor.submit(generate_dnd_character, **kwargs)
            future_map[future] = idx

        for future in as_completed(future_map):
            idx = future_map[future]
            results[idx] = future.result()

    if any(item is None for item in results):
        raise RuntimeError("batch generation failed before completing all characters")

    return [item for item in results if item is not None]
def character_to_markdown(ch: dict) -> str:
    profile = ch.get("profile", {})
    meta = ch.get("meta", {})
    system_stats = ch.get("system_stats", []) or []
    image = ch.get("image", {})

    name = profile.get("name", "Unnamed")
    occupation = profile.get("occupation", "Unknown role")
    race_species = profile.get("race_species", "Unknown lineage")
    gender = profile.get("gender", "Unspecified")
    facial = profile.get("facial_features", "")
    appearance = profile.get("appearance", "")
    voice = profile.get("voice_accent", "")
    quirks = [q for q in profile.get("quirks", []) if isinstance(q, str) and q.strip()]

    tags = ", ".join(meta.get("tags", [])) or "(none)"
    created = meta.get("created_utc", "")

    lines = [
        f"# {name}",
        f"*Occupation:* {occupation}  |  *Race/Species:* {race_species}  |  *Gender:* {gender}",
        "",
        "## Appearance",
        f"- Overall: {appearance or 'Describe appearance during prep.'}",
        f"- Facial Features: {facial or 'Define distinguishing facial traits.'}",
        "",
        "## Voice & Accent",
        voice or "Add vocal cues as needed.",
        "",
        "## Quirks & Identifiers",
    ]
    if quirks:
        lines.extend(f"- {q}" for q in quirks)
    else:
        lines.append("- Add a memorable habit or telltale sign.")

    lines.extend(["", "## System Stats"])
    if system_stats:
        for entry in system_stats:
            system_name = entry.get("system", "Unknown System")
            stat_block = entry.get("stat_block", {})
            notes = entry.get("notes")
            lines.append(f"### {system_name}")
            if isinstance(stat_block, dict):
                for key, value in stat_block.items():
                    lines.append(f"- {key}: {value}")
            else:
                lines.append(f"- {stat_block}")
            if notes:
                lines.append(f"_Notes:_ {notes}")
            lines.append("")
    else:
        lines.append("- Fill in mechanical notes for your system of choice.")

    lines.extend([
        "## Meta",
        f"- Tags: {tags}",
        f"- Seed: {meta.get('generation_seed', 'n/a')}",
        f"- Created (UTC): {created or 'n/a'}",
    ])

    if image.get("file_path"):
        lines.extend([
            "",
            "## Image",
            f"- File: {image['file_path']}",
            f"- Prompt: {image.get('prompt', image.get('description', ''))}",
        ])

    return "\n".join(lines).strip() + "\n\n"


def save_character_to_file(ch: dict, out_dir: str = "characters") -> str:
    """Persist the JSON profile and a markdown summary."""
    os.makedirs(out_dir, exist_ok=True)
    profile = ch.get("profile", {})
    raw_name = profile.get("name", "character")
    safe_name = re.sub(r"[^a-zA-Z0-9_-]", "_", raw_name) or "character"

    json_path = os.path.join(out_dir, f"{safe_name}.json")
    md_path = os.path.join(out_dir, f"{safe_name}.md")

    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump(ch, handle, indent=2)

    md_content = character_to_markdown(ch)
    with open(md_path, "w", encoding="utf-8") as handle:
        handle.write(md_content)

    return md_path


# Example CLI usage
if __name__ == "__main__":
    character = generate_dnd_character(
        character_type="itinerant storyteller",
        genre="fantasy",
        systems=("D&D 5e", "Pathfinder 2e"),
        seed=None,
    )  # adjust parameters as desired
    path = save_character_to_file(character)
    print(f"Character saved at: {path}")
    image_path = character.get("image", {}).get("file_path")
    if image_path:
        print(f"Portrait saved at: {image_path}")























