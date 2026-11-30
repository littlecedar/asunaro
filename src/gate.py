#!/usr/bin/env python3
"""Token-index gate: compare an engine continuation against a saved reference.

Every summation change so far has tipped a near-tie somewhere in a long reply, and a
hash tells you only that the answer differs. This names the token instead.

    # record the reference from a build that is trusted
    python3 src/gate.py --model M --prompt oracle/prompt_short.txt --max-new 256 \
                        --ref oracle/gate_short_256.txt --save
    # compare a candidate against it
    python3 src/gate.py --model M --prompt oracle/prompt_short.txt --max-new 256 \
                        --ref oracle/gate_short_256.txt

Exit status is 0 only when every token matches, so it can gate a build directly.
"""
import argparse
import shlex
import subprocess
import sys


def run(engine, model, manifest, prompt, ctx, max_new, container=None, extra=()):
    cmd = [engine, "--model", model, "--manifest", manifest, "--tokens", prompt,
           "--ctx", str(ctx), "--max-new", str(max_new), *extra]
    if container:  # engine lives in a container that has no python; the harness runs outside
        cmd = ["docker", "exec", container, "bash", "-lc", "cd /work && " + shlex.join(cmd)]
    out = subprocess.run(cmd, capture_output=True, text=True).stdout
    for line in out.splitlines():
        if line.startswith("continuation:"):
            return [int(t) for t in line.split()[1:]]
    raise SystemExit("engine produced no continuation:\n" + out[-2000:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", default="./build/asunaro")
    ap.add_argument("--model", required=True)
    ap.add_argument("--manifest", default="build/manifest.txt")
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--ctx", default=8192, type=int)
    ap.add_argument("--max-new", default=256, type=int)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--container", default=None, help="docker container that holds the engine")
    ap.add_argument("--engine-arg", action="append", default=[], help="extra engine flag, repeatable")
    ap.add_argument("--save", action="store_true")
    a = ap.parse_args()

    got = run(a.engine, a.model, a.manifest, a.prompt, a.ctx, a.max_new, a.container, a.engine_arg)

    if a.save:
        with open(a.ref, "w") as f:
            f.write(" ".join(map(str, got)) + "\n")
        print(f"saved {len(got)} tokens to {a.ref}")
        return 0

    ref = [int(t) for t in open(a.ref).read().split()]
    n = min(len(ref), len(got))
    for i in range(n):
        if ref[i] != got[i]:
            print(f"FLIP at token {i}: reference {ref[i]}, engine {got[i]}")
            print(f"identical prefix {i}/{n} tokens")
            return 1
    if len(got) != len(ref):
        print(f"LENGTH mismatch: reference {len(ref)}, engine {len(got)}; "
              f"identical prefix {n}")
        return 1
    print(f"match {n}/{n} tokens")
    return 0


if __name__ == "__main__":
    sys.exit(main())
