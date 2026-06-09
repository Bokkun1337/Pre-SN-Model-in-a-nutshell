from __future__ import annotations

from pathlib import Path


def _strip_comments(line: str) -> str:
    for marker in ("#", "!"):
        line = line.split(marker, 1)[0]
    return line.strip()


def _parse_scalar(raw: str):
    text = raw.strip()
    if not text:
        raise ValueError("Empty value in config.")
    if (text.startswith('"') and text.endswith('"')) or (
        text.startswith("'") and text.endswith("'")
    ):
        return text[1:-1]

    lowered = text.lower()
    if lowered in {"true", ".true.", "yes", "on"}:
        return True
    if lowered in {"false", ".false.", "no", "off"}:
        return False

    try:
        if any(ch in text for ch in (".", "e", "E")):
            return float(text)
        return int(text)
    except ValueError:
        return text


def load_inlist(path: str | Path) -> dict[str, dict[str, object]]:
    path = Path(path)
    sections: dict[str, dict[str, object]] = {}
    current_section: str | None = None

    for lineno, raw_line in enumerate(path.read_text().splitlines(), start=1):
        line = _strip_comments(raw_line)
        if not line:
            continue
        if line.startswith("&"):
            current_section = line[1:].strip()
            if not current_section:
                raise ValueError(f"{path}:{lineno}: missing section name")
            sections.setdefault(current_section, {})
            continue
        if line == "/":
            current_section = None
            continue
        if current_section is None:
            raise ValueError(f"{path}:{lineno}: key-value pair outside section")
        if "=" not in line:
            raise ValueError(f"{path}:{lineno}: expected key = value")
        key, raw_value = line.split("=", 1)
        sections[current_section][key.strip()] = _parse_scalar(raw_value)

    return sections


def _coerce_value(value, template, section: str, key: str):
    if isinstance(template, bool):
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            lowered = value.lower()
            if lowered in {"true", ".true.", "yes", "on"}:
                return True
            if lowered in {"false", ".false.", "no", "off"}:
                return False
        raise TypeError(f"{section}.{key} expects a boolean value.")

    if isinstance(template, int) and not isinstance(template, bool):
        if isinstance(value, (int, float)):
            return int(value)
        raise TypeError(f"{section}.{key} expects an integer value.")

    if isinstance(template, float):
        if isinstance(value, (int, float)):
            return float(value)
        raise TypeError(f"{section}.{key} expects a numeric value.")

    if isinstance(template, str):
        return str(value)

    raise TypeError(f"Unsupported template type for {section}.{key}.")


def apply_section(base: dict[str, object], updates: dict[str, object], section: str) -> dict[str, object]:
    merged = dict(base)
    for key, value in updates.items():
        if key not in merged:
            raise KeyError(f"Unknown key in section {section}: {key}")
        merged[key] = _coerce_value(value, merged[key], section, key)
    return merged


def parse_override_token(token: str) -> tuple[str, str, object]:
    if "=" not in token:
        raise ValueError(f"Override must be section.key=value: {token}")
    lhs, rhs = token.split("=", 1)
    if "." not in lhs:
        raise ValueError(f"Override must be section.key=value: {token}")
    section, key = lhs.split(".", 1)
    section = section.strip()
    key = key.strip()
    if not section or not key:
        raise ValueError(f"Override must be section.key=value: {token}")
    return section, key, _parse_scalar(rhs)


def build_override_sections(tokens: list[str]) -> dict[str, dict[str, object]]:
    sections: dict[str, dict[str, object]] = {}
    for token in tokens:
        section, key, value = parse_override_token(token)
        sections.setdefault(section, {})[key] = value
    return sections
