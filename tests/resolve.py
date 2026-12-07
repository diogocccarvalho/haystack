#!/usr/bin/env python3
"""Scripted notes: /resolve contract, safety rails, cache, materialize, asks.

Builds a throwaway vault, exercises the CLI and the API the way an author/agent
would, and prints PASS/FAIL per scenario. Run:  python3 tests/resolve.py
Exit 0 only if every scenario passes. Needs the embedding endpoint up only for
the materialize/asks scenarios (they reindex).
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SCRIPT = REPO / "haystack.py"
EMBD = "http://127.0.0.1:8082/v1/embeddings"

results = []


def run_cli(cfg, *args, expect_rc=None):
    env = dict(os.environ, NR_CONFIG=str(cfg))
    r = subprocess.run([sys.executable, str(SCRIPT), *args], capture_output=True,
                       text=True, env=env, timeout=120)
    return r


def check(name, cond, detail=""):
    results.append((name, bool(cond), detail))
    print(f"{'PASS' if cond else 'FAIL'}  {name}" + (f"  [{detail}]" if detail and not cond else ""))


def note(fm_lines, body=""):
    return "---\n" + "\n".join(fm_lines) + "\n---\n" + body


def main():
    tmp = Path(tempfile.mkdtemp(prefix="hsres-"))
    vault = tmp / "vault"
    (vault / "scripts").mkdir(parents=True)
    (vault / "proj").mkdir(parents=True)

    # a happy-path script: prints its args, writes to stderr, exit 0
    (vault / "scripts/echo_args.py").write_text(
        "import sys\n"
        "print('ARGS=' + ','.join(sys.argv[1:]))\n"
        "print('note line two')\n"
        "print('warn', file=sys.stderr)\n")
    (vault / "scripts/fail.py").write_text(
        "import sys\nprint('partial'); print('boom', file=sys.stderr); sys.exit(3)\n")
    (vault / "scripts/slow.py").write_text("import time\ntime.sleep(30)\nprint('never')\n")
    (vault / "scripts/bday.py").write_text(
        "print('True' if __import__('datetime').date.today().day % 2 else 'False')\n")
    (vault / "scripts/slow_child.py").write_text(
        "import subprocess, sys, time, pathlib\n"
        "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
        "pathlib.Path('child.pid').write_text(str(p.pid))\n"
        "time.sleep(30)\n")

    (vault / "proj/ok.md").write_text(note(
        ['title: "OK note"', 'script: scripts/echo_args.py', 'eval: yes'],
        "\n# OK note\n\n## Body\nthe resolver happy path note\n"))
    (vault / "proj/noeval.md").write_text(note(
        ['title: "No eval"', 'script: scripts/echo_args.py'],
        "\n# No eval\n\n## Body\nrefuses to run\n"))
    (vault / "proj/trav.md").write_text(note(
        ['title: "Traversal"', 'script: ../../../etc/passwd', 'eval: yes'],
        "\n# Traversal\n\n## Body\nhostile\n"))
    (vault / "proj/badinterp.md").write_text(note(
        ['title: "Bad interp"', 'script: scripts/echo_args.py', 'interpreter: perl', 'eval: yes'],
        "\n# Bad interp\n\n## Body\nperl not allowlisted\n"))
    (vault / "proj/failnote.md").write_text(note(
        ['title: "Fail"', 'script: scripts/fail.py', 'eval: yes'],
        "\n# Fail\n\n## Body\nnonzero exit\n"))
    (vault / "proj/slow.md").write_text(note(
        ['title: "Slow"', 'script: scripts/slow.py', 'eval: yes', 'timeout: 1'],
        "\n# Slow\n\n## Body\ntimes out\n"))
    (vault / "proj/slow-child.md").write_text(note(
        ['title: "Slow child"', 'script: ../scripts/slow_child.py', 'eval: yes', 'timeout: 1'],
        "\n# Slow child\n\n## Body\nspawns a grandchild, must not leak it\n"))
    (vault / "proj/bday.md").write_text(note(
        ['title: "Birthday"', 'script: scripts/bday.py', 'eval: yes', 'cache: 60',
         'asks: ["is tomorrow my birthday", "when is my birthday"]'],
        "\n# Birthday\n\n## Data\nbirthday: 2026-12-08\n"))
    # cache_extra: script reads a file the note declares as an input
    (vault / "proj/yaml-var.md").write_text(note(
        ['title: "Package name"', 'script: scripts/pkg.py', 'eval: yes',
         'cache: yes', 'cache_extra: ["vars.yaml"]'],
        "\n# Package name\n\n## Value\nsee script\n"))
    (vault / "proj/vars.yaml").write_text("project:\n  x:\n    package: com.acme.x.client\n")
    (vault / "scripts/pkg.py").write_text(
        "import sys,pathlib,re\n"
        "t=pathlib.Path('vars.yaml').read_text()\n"
        "print(re.search(r'package: (\\S+)',t).group(1))\n")

    db = tmp / "index.sqlite"
    cfg = tmp / "cfg.toml"
    cfg.write_text(f"""
[vault]
path = "{vault}"
index_convention = "none"
exclude_dirs = []
exclude_files = ["LOG.md"]
external = []
[index]
db = "{db}"
[embeddings]
url = "{EMBD}"
model = ""
[audit]
qa_file = "{tmp / 'qa.json'}"
[exec]
enable = true
interpreters = ["python3", "bash"]
timeout = 10
""")
    (tmp / "qa.json").write_text(json.dumps({"pairs": []}))

    # --- gating
    r = run_cli(cfg, "resolve", "proj/noeval.md")
    check("eval not granted -> refused", r.returncode != 0 and "eval" in (r.stdout + r.stderr).lower(),
          (r.stdout + r.stderr)[-160:])
    r = run_cli(cfg, "resolve", "proj/trav.md")
    check("script traversal blocked", r.returncode != 0
          and "outside" in (r.stdout + r.stderr).lower(), (r.stdout + r.stderr)[-160:])
    r = run_cli(cfg, "resolve", "proj/badinterp.md")
    check("interpreter not allowlisted -> refused", r.returncode != 0
          and "interpreter" in (r.stdout + r.stderr).lower(), (r.stdout + r.stderr)[-160:])
    r = run_cli(cfg, "resolve", "proj/nosuch.md")
    check("missing note fails cleanly", r.returncode != 0 and "Traceback" not in r.stderr)

    # --- happy path
    r = run_cli(cfg, "resolve", "proj/ok.md", "ticket", "ABC-1")
    ok = r.returncode == 0 and "ARGS=ticket,ABC-1" in r.stdout
    check("resolve returns stdout verbatim with args", ok, r.stdout[-200:] + r.stderr[-200:])
    j = json.loads(r.stdout[r.stdout.index("{"):]) if ok and "{" in r.stdout else {}
    check("resolve reports exit/stderr/ms", j.get("exit") == 0 and "warn" in j.get("stderr", "")
          and isinstance(j.get("ms"), (int, float)), json.dumps(j)[:200])

    # --- nonzero exit preserved
    r = run_cli(cfg, "resolve", "proj/failnote.md")
    check("nonzero exit surfaced, not swallowed", "exit" in r.stdout
          and '"exit": 3' in r.stdout.replace("\n", " "), r.stdout[-200:])

    # --- timeout
    t0 = time.time()
    r = run_cli(cfg, "resolve", "proj/slow.md")
    check("timeout enforced (note override 1s)", time.time() - t0 < 20
          and r.returncode != 0 and "timeout" in (r.stdout + r.stderr).lower(),
          (r.stdout + r.stderr)[-200:])

    # --- timeout kills the whole process group (no orphaned grandchildren)
    r = run_cli(cfg, "resolve", "proj/slow-child.md")
    pidf = vault / "proj/child.pid"
    leaked = None
    if pidf.exists():
        pid = int(pidf.read_text().strip())
        try:
            os.kill(pid, 0)
            leaked = pid
        except ProcessLookupError:
            leaked = None
    check("timeout kills spawned grandchildren", r.returncode != 0 and leaked is None,
          f"leaked pid {leaked}")

    # --- no shell metacharacter expansion
    r = run_cli(cfg, "resolve", "proj/ok.md", "; rm -rf /tmp/hs-nope", "$(id)")
    check("args are not shell-interpreted", "ARGS=; rm -rf /tmp/hs-nope,$(id)" in r.stdout.replace("\\", ""),
          r.stdout[-200:])

    # --- cache + cache_extra invalidation
    r1 = run_cli(cfg, "resolve", "proj/yaml-var.md")
    r2 = run_cli(cfg, "resolve", "proj/yaml-var.md")
    j1 = json.loads(r1.stdout[r1.stdout.index("{"):])
    j2 = json.loads(r2.stdout[r2.stdout.index("{"):])
    check("cache: second call served from cache", j1.get("cached") is False and j2.get("cached") is True,
          f"{j1.get('cached')} -> {j2.get('cached')}")
    check("cache returns the same value", j1["stdout"] == j2["stdout"] and "com.acme.x.client" in j1["stdout"],
          j1["stdout"][:80])
    (vault / "proj/vars.yaml").write_text("project:\n  x:\n    package: com.acme.x.changed\n")
    r3 = run_cli(cfg, "resolve", "proj/yaml-var.md")
    j3 = json.loads(r3.stdout[r3.stdout.index("{"):])
    check("cache_extra change invalidates", j3.get("cached") is False
          and "com.acme.x.changed" in j3["stdout"], json.dumps(j3)[:200])

    # --- materialize + retrieval
    r = run_cli(cfg, "resolve", "proj/bday.md", "--materialize")
    t = (vault / "proj/bday.md").read_text()
    check("materialize writes marker block", "<!-- hs:result" in t and "<!-- /hs:result -->" in t, t[-200:])
    r = run_cli(cfg, "resolve", "proj/bday.md", "--materialize")
    t2 = (vault / "proj/bday.md").read_text()
    check("materialize replaces, never duplicates", t2.count("<!-- hs:result") == 1, t2[-300:])

    # asks: chunk must make an unnatural query reach the note
    run_cli(cfg, "reindex")
    r = run_cli(cfg, "query", "is tomorrow my birthday", "-k", "1")
    check("asks chunk makes the note retrievable", r.stdout.split("\t")[0] == "proj/bday.md", r.stdout[:120])

    # materialized answer is indexed text (no execution on the query path)
    run_cli(cfg, "resolve", "proj/yaml-var.md", "--materialize")
    r = run_cli(cfg, "query", "com acme x changed", "-k", "1")
    check("materialized answer is searchable", r.stdout.split("\t")[0] == "proj/yaml-var.md",
          r.stdout[:120])

    # --- API
    api = subprocess.Popen(
        [sys.executable, str(REPO / "server.py"), "--port", "8098"],
        env=dict(os.environ, NR_CONFIG=str(cfg)), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(1.5)
    try:
        def post(path, payload):
            req = urllib.request.Request(f"http://127.0.0.1:8098{path}",
                                         json.dumps(payload).encode(), {"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=30) as resp:
                    return resp.status, json.load(resp)
            except urllib.error.HTTPError as e:
                return e.code, json.load(e)

        st, body = post("/resolve", {"path": "proj/ok.md", "args": ["x"]})
        check("api /resolve", st == 200 and "ARGS=x" in body.get("stdout", ""), f"{st} {body}")
        st, body = post("/resolve", {"path": "proj/noeval.md"})
        check("api /resolve refuses without eval", st == 400 and "eval" in body.get("error", "").lower(),
              f"{st} {body}")
        st, body = post("/resolve", {"path": "../../etc/hostname"})
        check("api /resolve blocks traversal", st == 400, f"{st} {body}")
        st, body = post("/query", {"q": "is tomorrow my birthday", "k": 1})
        check("api /query unchanged by resolve feature", st == 200 and body
              and set(body[0]) >= {"path", "heading", "score", "snippet"}, str(body)[:120])
    finally:
        api.terminate()

    fails = [n for n, ok_, _ in results if not ok_]
    print(f"\n{len(results) - len(fails)}/{len(results)} passed")
    shutil.rmtree(tmp, ignore_errors=True)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
