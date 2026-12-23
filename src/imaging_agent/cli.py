import sys

from .graph import create_default_agent, run


def main() -> None:
    task = " ".join(sys.argv[1:]).strip()
    if not task:
        raise SystemExit('Usage: imaging-agent "your research question"')
    for step in run(create_default_agent(), task, "cli"):
        if step.kind == "answer":
            print(f"\n{step.text}")
        else:
            text = step.text if len(step.text) < 300 else f"{step.text[:300]}..."
            print(f"[{step.kind}{' ' + step.tool if step.tool else ''}] {text}", file=sys.stderr)


if __name__ == "__main__":
    main()
