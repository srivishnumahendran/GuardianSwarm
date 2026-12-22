#!/usr/bin/env python3
"""Replace the reserved /guardianswarm/ 404 block in a live Caddyfile with the app's route.

    python3 deploy/shared-host/render-caddyfile.py <current Caddyfile> > <new Caddyfile>

It changes only that block and stops if the block is missing or already replaced, so an outdated
Caddyfile can never be put back by accident. Always start from the file that is live on the server.
"""
import re
import sys
from pathlib import Path

RESERVED = re.compile(r"\t# ---- GuardianSwarm \(next project\).*?\n\t@guardianswarm path [^\n]*\n\thandle @guardianswarm \{\n\t\timport not_found\n\t\}\n", re.S)


def render(current):
    route = (Path(__file__).parent / "guardianswarm.caddy").read_text()
    new, n = RESERVED.subn(lambda _: route, current)
    if n != 1:
        raise SystemExit(f"expected exactly one reserved GuardianSwarm block, found {n}: nothing written")
    return new


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    sys.stdout.write(render(Path(sys.argv[1]).read_text()))
