"""A fake ``alive-tv`` for tests. Behaviour is selected by a marker in the source IR.

Markers (an LLVM comment such as ``; fake:wrong``): correct (default), wrong,
timeout, unsupported, incomplete, mixed, garbage, hang, huge.
"""

import sys
import time


def main() -> int:
    source = open(sys.argv[1], encoding="utf-8").read()
    marker = "correct"
    for name in (
        "wrong",
        "timeout",
        "unsupported",
        "incomplete",
        "mixed",
        "garbage",
        "hang",
        "huge",
    ):
        if f"; fake:{name}" in source:
            marker = name
    if marker == "hang":
        time.sleep(60)
    outputs = {
        "correct": "----------------------------------------\nTransformation seems to be correct!\n",
        "wrong": "Transformation doesn't verify!\nERROR: Value mismatch\nExample:\nfloat %a = #x3f800000\n",
        "timeout": "ERROR: Timeout\n",
        "unsupported": "ERROR: Unsupported instruction: call @llvm.nvvm.barrier0\n",
        "incomplete": "Couldn't prove the correctness of the transformation\n",
        "mixed": "Transformation seems to be correct!\nTransformation doesn't verify!\n",
        "garbage": "segfault?\n",
        "huge": "x" * (2 << 20),
    }
    sys.stdout.write(outputs[marker])
    return 1 if marker in ("wrong", "garbage") else 0


if __name__ == "__main__":
    raise SystemExit(main())
