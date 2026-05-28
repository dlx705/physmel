from __future__ import annotations

import sys

from physmel.operations.commands import dispatch


def main() -> int:
    return dispatch(sys.argv[1:])


if __name__ == "__main__":
    raise SystemExit(main())
