"""How loud Historia's system prompt is.

    python3 -m tools.prompt_report            # sizes only, no model needed
    python3 -m tools.prompt_report --tokens   # ask the server for token counts
    python3 -m tools.prompt_report --show     # print the assembled prompts

Three modes, because the complaint this answers is "the tool rules shout
over the character". A prompt that is calm is not enough; the block that
describes equipment has to stay small and has to disappear when the tool
is not live.

What is measured is the real assembly path: LlamaCppClient._build_messages,
the same call the chat makes.
"""

from __future__ import annotations

import argparse

from llm.client import LlamaCppClient


MODES: tuple[tuple[str, dict], ...] = (
    ("plain chat", {}),
    (
        "web tools live",
        {"tools_live": True},
    ),
    (
        "web tools + Minecraft body in the world",
        {"tools_live": True, "game_live": True},
    ),
)


def _build(client: LlamaCppClient, tools_live: bool, game_live: bool) -> str:
    """Assemble one prompt the way the chat does."""
    from gaming.minecraft import prompt as minecraft_prompt
    from gaming.minecraft import commands as minecraft_commands

    guideline = ""
    if game_live:
        catalog = minecraft_commands.CommandCatalog()
        catalog.load_from_mindcraft(_mindcraft_dir())
        guideline = minecraft_prompt.command_rules(
            catalog, "Historia", "Salur_Kazan29",
        )

    messages = [{"role": "user", "content": "How are you today?"}]
    built = client._build_messages(
        messages,
        include_tools=tools_live,
        extra_guideline=guideline or None,
    )
    return "\n\n".join(m["content"] for m in built if m["role"] == "system")


def _mindcraft_dir():
    from pathlib import Path

    from gaming.minecraft.options import load_minecraft_options

    options = load_minecraft_options(
        Path(__file__).resolve().parents[1] / "config" / "minecraft_options.json"
    )
    return Path(str(options.get("mindcraft_dir", "")))


def _shouting(text: str) -> int:
    """Count of imperative-shouting words, the thing to keep near zero."""
    import re

    return len(
        re.findall(
            r"\b(MUST|MANDATORY|CRITICAL|FORBIDDEN|FAILURE|NEVER|"
            r"DO NOT|EXACTLY|ONLY|override all other instructions)\b",
            text,
        )
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--show", action="store_true", help="print full prompts")
    parser.add_argument(
        "--tokens",
        action="store_true",
        help="ask the running server how many tokens each prompt costs",
    )
    args = parser.parse_args()

    client = LlamaCppClient()

    print(f"character folder: {client.active_character_dir}")
    print(f"system notes     : {client.system_notes_dir}")
    print()

    for label, flags in MODES:
        text = _build(
            client,
            tools_live=flags.get("tools_live", False),
            game_live=flags.get("game_live", False),
        )
        line = (
            f"{label:44s} {len(text):6d} chars  "
            f"shouting words: {_shouting(text):3d}"
        )
        if args.tokens:
            line += f"  tokens: {_count_tokens(client, text)}"
        print(line)
        if args.show:
            print("-" * 72)
            print(text)
            print()

    return 0


def _count_tokens(client: LlamaCppClient, text: str) -> str:
    """Token count from the running server, for the model it has loaded.

    Measured by sending the prompt with one token of answer and reading
    usage.prompt_tokens back: llama.cpp server builds do not always expose
    a tokenize route, and this is the number the request really costs.

    The app asks for the alias "local-model"; a server started without that
    alias answers model_not_found, so the id the server reports is used.
    """
    try:
        import requests

        base = client.config.base_url
        try:
            model = requests.get(f"{base}/models", timeout=10).json()
            model = model["data"][0]["id"]
        except (KeyError, IndexError, ValueError):
            model = client.config.model

        answer = requests.post(
            f"{base}/chat/completions",
            json={
                "model": model,
                "messages": [
                    {"role": "system", "content": text},
                    {"role": "user", "content": "hi"},
                ],
                "max_tokens": 1,
            },
            timeout=120,
        )
        usage = answer.json().get("usage") or {}
        return str(usage.get("prompt_tokens", "?"))
    except Exception as exc:  # noqa: BLE001
        return f"unavailable ({exc})"


if __name__ == "__main__":
    raise SystemExit(main())
