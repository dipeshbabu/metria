"""A fake SMT solver for tests. Behaviour is selected by a marker in the query.

Markers (an SMT-LIB comment such as ``; fake:sat``): unsat, sat, unknown,
timeout (prints ``timeout`` like z3 -T), hang (ignores limits), error,
exit3, garbage, huge. Without a marker the answer is ``unsat``.
"""

import sys
import time

VERSION = "Z3 version 4.13.0 - 64 bit"


def main() -> int:
    args = sys.argv[1:]
    if args == ["--version"]:
        print(VERSION)
        return 0
    text = open(args[-1], encoding="utf-8").read()
    marker = "unsat"
    for name in (
        "sat",
        "unknown",
        "timeout",
        "hang",
        "error",
        "exit3",
        "garbage",
        "huge",
    ):
        if f"; fake:{name}\n" in text or text.rstrip().endswith(f"; fake:{name}"):
            marker = name
    if marker == "hang":
        time.sleep(60)
    if marker == "sat":
        print("sat")
        print("(\n  (define-fun x () Int 7)\n)")
    elif marker == "error":
        print('(error "line 3 column 1: unknown constant y")')
    elif marker == "exit3":
        print("segfault", file=sys.stderr)
        return 3
    elif marker == "garbage":
        print("Hello, world")
    elif marker == "huge":
        sys.stdout.write("x" * (5 * 1024 * 1024))
    else:
        print(marker)
    return 0


if __name__ == "__main__":
    sys.exit(main())
