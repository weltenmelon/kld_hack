import argparse
import sys
from pathlib import Path

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core import llm, prompts


def load_facts(path: Path) -> str:
    with path.open(encoding="utf-8") as facts_file:
        facts = yaml.safe_load(facts_file)
    if not isinstance(facts, dict):
        raise ValueError(f"Ожидался YAML-объект с фактами в {path}")
    return yaml.safe_dump(facts, allow_unicode=True, sort_keys=False)


def append_prompt(path: Path, source_id: str, prompt: str) -> None:
    with path.open("a", encoding="utf-8") as prompt_file:
        prompt_file.write(f"## {source_id}\n\n```text\n{prompt}\n```\n\n")


def ensure_source_id(content: str, source_id: str) -> str:
    lines = content.strip().splitlines()
    expected_header = f"source_id: {source_id}"
    if lines and lines[0].startswith("source_id:"):
        lines[0] = expected_header
    else:
        lines.insert(0, expected_header)
    return "\n".join(lines) + "\n"


def generate(force: bool = False) -> int:
    facts_path = PROJECT_ROOT / "data" / "facts.yaml"
    output_dir = PROJECT_ROOT / "data" / "kb"
    output_dir.mkdir(parents=True, exist_ok=True)
    facts = load_facts(facts_path)
    prompt_log = output_dir / "_generated_prompts.md"
    documents = list(prompts.KB_DOCS.items())
    total = len(documents)

    for index, (source_id, title) in enumerate(documents, start=1):
        output_path = output_dir / f"{source_id}.md"
        if output_path.exists() and not force:
            print(f"[{index}/{total}] Пропуск {source_id}: файл уже существует")
            continue

        print(f"[{index}/{total}] Генерация {source_id}: {title}")
        rendered_prompt = prompts.KB_DOC_PROMPT.format(
            title=title,
            source_id=source_id,
            facts=facts,
        )
        append_prompt(prompt_log, source_id, rendered_prompt)
        content = llm.chat(
            [{"role": "user", "content": rendered_prompt}],
            strong=True,
        )
        output_path.write_text(ensure_source_id(content, source_id), encoding="utf-8")
        print(f"[{index}/{total}] Сохранён {output_path.relative_to(PROJECT_ROOT)}")

    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Генерация документов базы знаний из data/facts.yaml")
    parser.add_argument("--force", action="store_true",
                        help="перегенерировать и перезаписать существующие документы")
    parser.add_argument("--provider", choices=["gigachat", "ollama"], default="gigachat",
                        help="LLM-провайдер для генерации (по умолчанию gigachat)")
    args = parser.parse_args()

    llm.set_provider(args.provider)
    backend = llm._backend()
    model = getattr(backend, "strong", None) or getattr(backend, "model", "?")
    print(f"Провайдер: {args.provider}, модель: {model}")

    if args.force:  # чтобы лог промптов не дублировался
        (PROJECT_ROOT / "data" / "kb" / "_generated_prompts.md").unlink(missing_ok=True)

    try:
        return generate(force=args.force)
    except Exception as error:
        print(f"Ошибка генерации базы знаний: {error}", file=sys.stderr)
        return 1



if __name__ == "__main__":
    raise SystemExit(main())