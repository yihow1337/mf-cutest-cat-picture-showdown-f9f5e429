#!/usr/bin/env python3
"""Write the entry picture to $MAKEFUN_OUTPUT_DIR/entry.png (default /output).

The picture itself is painted by tools/render.py, which needs Pillow and numpy.
That rendering is deliberately not repeated here: the competition wants the same
bytes on every run, and the sandbox is only promised the standard library.  So
the finished PNG lives in the repository and this program emits it verbatim.
"""

import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCE = os.path.join(HERE, "entry.png")
LIMIT = 1024 * 1024


def main():
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    os.makedirs(out_dir, exist_ok=True)
    dest = os.path.join(out_dir, "entry.png")

    with open(SOURCE, "rb") as fh:
        data = fh.read()

    if not data.startswith(b"\x89PNG\r\n\x1a\n"):
        raise SystemExit("entry.png is not a PNG")
    if len(data) > LIMIT:
        raise SystemExit("entry.png is %d bytes, over the 1 MiB limit" % len(data))

    tmp = dest + ".tmp"
    with open(tmp, "wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    shutil.move(tmp, dest)

    print("wrote %s (%d bytes)" % (dest, len(data)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
