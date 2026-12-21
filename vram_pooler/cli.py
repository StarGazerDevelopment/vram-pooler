"""
CLI entry point.

Uses the click/rich interface when those optional dependencies are installed,
and transparently falls back to the stdlib argparse implementation otherwise.
"""

from __future__ import annotations


def main():
    try:
        import click  # noqa: F401
        import rich  # noqa: F401
    except Exception:
        from vram_pooler.simple_cli import main as simple_main

        raise SystemExit(simple_main())

    from vram_pooler.cli_rich import main as rich_main

    return rich_main()


if __name__ == "__main__":
    main()
