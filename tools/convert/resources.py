"""Select final resource bytes and derive the tokenizer's public token domain."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping, Sequence

TEXT_RESOURCES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "generation_config.json",
)


def token_domain(
    tokenizer: dict, config: dict, vocab_size: int
) -> tuple[int, tuple[int, ...]]:
    ids: dict[int, str] = {}
    special: dict[int, bool] = {}

    def add(index: object, content: object) -> None:
        if (
            type(index) is not int
            or not 0 <= index < vocab_size
            or not isinstance(content, str)
        ):
            raise ValueError(
                f"invalid tokenizer entry id={index!r}, content={content!r}"
            )
        if index in ids and ids[index] != content:
            raise ValueError(f"tokenizer resources disagree about token {index}")
        ids[index] = content

    def add_special(index: int, token: dict) -> None:
        flag = token.get("special", False)
        if type(flag) is not bool:
            raise ValueError(f"token {index}: special must be boolean")
        if index in special and special[index] != flag:
            raise ValueError(
                f"tokenizer resources disagree about token {index} special flag"
            )
        special[index] = flag

    model = tokenizer.get("model", {})
    vocabulary = model.get("vocab")
    if not isinstance(vocabulary, dict):
        raise ValueError("tokenizer model must provide a vocabulary mapping")
    for token, index in vocabulary.items():
        add(index, token)
    for token in tokenizer.get("added_tokens", []):
        add(token["id"], token["content"])
        add_special(token["id"], token)
    for raw_id, token in config.get("added_tokens_decoder", {}).items():
        index = int(raw_id)
        add(index, token["content"])
        add_special(index, token)
    if not ids or set(ids) != set(range(max(ids) + 1)):
        raise ValueError("this tokenizer requires a contiguous public token ID domain")
    return len(ids), tuple(sorted(index for index, flag in special.items() if flag))


def _fallback_resource_bytes(
    model_dir: Path, role: str, parsed: Mapping[str, dict]
) -> bytes | None:
    if role == "generation_config.json":
        config_path = model_dir / "config.json"
        if not config_path.is_file():
            return None
        cfg = json.loads(config_path.read_text(encoding="utf-8"))
        text_cfg = cfg.get("text_config", cfg) if isinstance(cfg, dict) else {}
        eos = text_cfg.get("eos_token_id", cfg.get("eos_token_id"))
        if eos is None:
            return None
        eos_ids = list(eos) if isinstance(eos, list) else [eos]
        tok_cfg = parsed.get("tokenizer_config.json", {})
        eos_tok = tok_cfg.get("eos_token")
        eos_str = eos_tok.get("content") if isinstance(eos_tok, dict) else eos_tok
        if isinstance(eos_str, str):
            for entry in parsed.get("tokenizer.json", {}).get("added_tokens", []):
                if entry.get("content") == eos_str and isinstance(entry.get("id"), int):
                    if entry["id"] not in eos_ids:
                        eos_ids.insert(0, entry["id"])
                    break
        out: dict[str, object] = {
            "eos_token_id": eos_ids if len(eos_ids) > 1 else eos_ids[0]
        }
        for key in ("bos_token_id", "pad_token_id"):
            val = text_cfg.get(key, cfg.get(key))
            if isinstance(val, int):
                out[key] = val
        return json.dumps(out, indent=2).encode("utf-8")

    processor_field = {
        "preprocessor_config.json": "image_processor",
        "video_preprocessor_config.json": "video_processor",
    }.get(role)
    if processor_field is not None:
        proc_path = model_dir / "processor_config.json"
        if proc_path.is_file():
            proc = json.loads(proc_path.read_text(encoding="utf-8"))
            sub = proc.get(processor_field) if isinstance(proc, dict) else None
            if isinstance(sub, dict):
                return json.dumps(sub, indent=2).encode("utf-8")
    return None


def load_resources(
    model_dir: Path,
    *,
    vocab_size: int,
    roles: Mapping[str, Sequence[str]],
    overrides: Mapping[str, str | Path] | None = None,
) -> tuple[dict[str, dict[str, str]], dict[str, bytes], int, tuple[int, ...]]:
    overrides = {} if overrides is None else dict(overrides)
    allowed = {role for names in roles.values() for role in names}
    if overrides.keys() - allowed:
        raise ValueError(
            f"resource overrides have no selected consumer: {sorted(overrides.keys()-allowed)}"
        )
    references: dict[str, dict[str, str]] = {}
    payloads: dict[str, bytes] = {}
    parsed: dict[str, dict] = {}
    use_compat_dir = (
        not (model_dir / "tokenizer.json").is_file()
        and (model_dir / "tokenizer-compat" / "tokenizer.json").is_file()
    )
    for component, names in roles.items():
        references[component] = {}
        for role in names:
            if role in overrides:
                path = Path(overrides[role])
            elif use_compat_dir and (model_dir / "tokenizer-compat" / role).is_file():
                path = model_dir / "tokenizer-compat" / role
            else:
                path = model_dir / role
            if role not in overrides and not path.is_file():
                data = _fallback_resource_bytes(model_dir, role, parsed)
                if data is None:
                    data = path.read_bytes()
            else:
                data = path.read_bytes()
            if not data:
                raise ValueError(f"{path}: resource is empty")
            text = data.decode("utf-8")
            if role.endswith(".json"):
                value = json.loads(text)
                if not isinstance(value, dict):
                    raise ValueError(f"{path}: resource must contain a JSON object")
                parsed[role] = value
            object_id = f"resource/{component}/{role}"
            references[component][role] = object_id
            payloads[object_id] = data
    count, special = token_domain(
        parsed["tokenizer.json"], parsed["tokenizer_config.json"], vocab_size
    )
    return references, payloads, count, special
