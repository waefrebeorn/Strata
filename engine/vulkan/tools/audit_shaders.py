#!/usr/bin/env python3
"""audit_shaders.py - caller audit for shaders/q4/*.comp (leg264).

For each shader, count references in src/, tests/ and CMakeLists.txt and classify:
  runner   - used by the engine (src/q4_runner.cpp or another src file)
  test     - used only by a test/bench target
  dead     - no reference anywhere (safe to delete)
Run from engine/vulkan. Exit 1 if any dead shader is found.
"""
import glob
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def refs(name, paths):
    pat = re.compile(r"\b" + re.escape(name) + r"\b")
    hits = {}
    for base in paths:
        for dp, _, fns in os.walk(base):
            for fn in fns:
                if not fn.endswith((".c", ".cpp", ".h", ".py", ".txt")):
                    continue
                p = os.path.join(dp, fn)
                try:
                    txt = open(p, errors="ignore").read()
                except OSError:
                    continue
                if pat.search(txt):
                    hits[p] = True
    return hits


def main():
    shaders = sorted(glob.glob(os.path.join(ROOT, "shaders", "q4", "*.comp")))
    dead, runner, test = [], [], []
    for f in shaders:
        n = os.path.basename(f)[:-5]
        r = refs(n, [os.path.join(ROOT, "src")])
        t = refs(n, [os.path.join(ROOT, "tests"), os.path.join(ROOT, "tools"), os.path.join(ROOT, "CMakeLists.txt")])
        if r:
            runner.append(n)
        elif t:
            test.append(n)
        else:
            dead.append(n)
    print(f"shaders={len(shaders)} runner={len(runner)} test-only={len(test)} dead={len(dead)}")
    if test:
        print("test-only:", " ".join(test))
    if dead:
        print("DEAD:", " ".join(dead))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
