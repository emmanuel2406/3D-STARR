#!/usr/bin/env python3
"""Step 9 on Modal for one stack design: every KV placement x refresh controller, one detached app per run.

Run from your own machine, with the `modal` command on PATH (or MODAL=<path to it>):

  python stack3d/scripts/step9_modal.py survey                       # optional: temperatures of the 4-high designs
  python stack3d/scripts/step9_modal.py prep     --design D          # step 6, simulator inputs, manifest
  python stack3d/scripts/step9_modal.py launch   --design D [REGEX] [--dry]
  python stack3d/scripts/step9_modal.py status   --design D          # state of every app, restarts
  python stack3d/scripts/step9_modal.py progress --design D          # kernels done and time left, from the logs
  python stack3d/scripts/step9_modal.py watch    --design D [--minutes 30]
  python stack3d/scripts/step9_modal.py collect  --design D          # results CSV and a table

survey, prep, progress and collect run stack3d/scripts/step9_remote.py in a Modal CPU container and take its
options (see that file; `prep --help` prints them). launch starts `modal run --detach ...::sim` once per run of
the manifest that prep wrote, so the simulations go on when this machine is off. A run already launched from
this checkout is not launched again.

What was launched is remembered in .temp/step9/<tag>/<design>/ of the checkout (launched.json, one log per
app); status reads the app ids from those logs. Results: starr-runs:/<tag>/sim_results_<design>.csv.
"""
import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
APP = "stack3d/modal_app/starr.py"
VOLUME = "starr-runs"
REMOTE = ("survey", "prep", "progress", "collect")
BEGIN, END = "==== step9 begin", "==== step9 end"       # as in step9_remote.py
ENV = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
WINDOWS = os.name == "nt"
QUIET = {"creationflags": subprocess.CREATE_NO_WINDOW} if WINDOWS else {}


def modal_cmd():
    exe = os.environ.get("MODAL") or shutil.which("modal")
    if not exe:
        sys.exit("the modal command is not on PATH (pip install modal; modal setup), and MODAL is not set")
    return exe


def modal(*args):
    """Output of a short modal command."""
    r = subprocess.run([modal_cmd(), *args], cwd=REPO, env=ENV, capture_output=True, text=True, encoding="utf-8",
                       errors="replace", **QUIET)
    return r.stdout


def remote(argv, show=True):
    """Run step9_remote.py in a CPU container. Returns its own output lines (Modal's build log is left out,
    unless the command fails)."""
    cmd = "python stack3d/scripts/step9_remote.py " + " ".join(shlex.quote(x) for x in argv)
    p = subprocess.Popen([modal_cmd(), "run", f"{APP}::cpu", "--cmd", cmd], cwd=REPO, env=ENV, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", **QUIET)
    every, own, inside = [], [], False
    for line in p.stdout:
        line = line.rstrip("\n")
        every.append(line)
        if line.startswith(END):
            inside = False
        elif inside:
            own.append(line)
            if show:
                print(line, flush=True)
        elif line.startswith(BEGIN):
            inside = True
    if p.wait():
        print("\n".join(every[-60:]))
        sys.exit(f"failed: {cmd}")
    return own


def state_dir(a):
    d = os.path.join(REPO, ".temp", "step9", a.tag, a.design)
    os.makedirs(os.path.join(d, "logs"), exist_ok=True)
    return d


def load(path, default):
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return default


def save(path, obj):
    with open(path, "w") as f:
        json.dump(obj, f, indent=1)


# ------------------------------------------------------------------------- launch
def manifest(a):
    if a.manifest:
        return load(a.manifest, None)
    local = os.path.join(state_dir(a), "manifest.json")
    r = subprocess.run([modal_cmd(), "volume", "get", "--force", VOLUME, f"{a.tag}/manifest_{a.design}.json", local],
                       cwd=REPO, env=ENV, capture_output=True, text=True, encoding="utf-8", errors="replace", **QUIET)
    if r.returncode:
        sys.exit(f"no manifest on {VOLUME} for {a.design}: run prep first\n{r.stdout[-300:]}{r.stderr[-300:]}")
    return load(local, None)


def sim_args(man, run):
    """`run_trace.py run` arguments of one run: the options stack3d_prep.py wrote, and its files on the volume."""
    r = man["runs"][run]
    return (f"--config {man['config']} " + " ".join(f"--opt '{o}'" for o in r["opts"])
            + "".join(f" --file {f}={r['dir']}/{f}" for f in r["files"])
            + " " + man.get("layer_args", "--layer-simulation --layer-classes 3"))


def cmd_launch(a):
    man = manifest(a)
    d = state_dir(a)
    state = load(os.path.join(d, "launched.json"), {})
    pat = re.compile(a.regex)
    detached = ({"creationflags": subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP} if WINDOWS
                else {"start_new_session": True})
    n = 0
    for run, r in man["runs"].items():
        if not pat.search(run):
            continue
        if r.get("keeps_up") is False:
            print("skipped", run, "(step 6: refresh cannot keep up)")
            continue
        if a.dry:
            print(run, "::", sim_args(man, run))
            continue
        if run in state:
            print("already launched", run)
            continue
        cmd = [modal_cmd(), "run", "--detach", f"{APP}::{'sim_np' if a.np else 'sim'}", "--trace", man["trace"],
               "--name", f"{a.tag}/{a.design}/{run}", "--jobs", str(a.jobs), f"--args={sim_args(man, run)}"]
        with open(os.path.join(d, "logs", run + ".log"), "wb") as log:
            p = subprocess.Popen(cmd, cwd=REPO, env=ENV, stdout=log, stderr=subprocess.STDOUT,
                                 stdin=subprocess.DEVNULL, **detached)
        state[run] = {"pid": p.pid, "t": time.time()}
        save(os.path.join(d, "launched.json"), state)
        n += 1
        print("launched", run, flush=True)
        time.sleep(4)
    if not a.dry:
        print(f"launched {n} now, {len(state)} of {len(man['runs'])} in all")


# ------------------------------------------------------------------------- status
def status(a, show=True):
    """One line per launched run: app id, app state, containers now, and how often the container changed
    (a new container means Modal restarted the run). Modal stops listing an app some time after it ends.
    Returns the summary line."""
    d = state_dir(a)
    ids = load(os.path.join(d, "appids.json"), {})            # run -> app id
    for f in sorted(os.listdir(os.path.join(d, "logs"))):
        run = f[:-4]
        if run not in ids:
            with open(os.path.join(d, "logs", f), encoding="utf-8", errors="replace") as log:
                m = re.search(r"/(ap-[A-Za-z0-9]+)", log.read())
            if m:
                ids[run] = m.group(1)
    save(os.path.join(d, "appids.json"), ids)
    apps = {x.get("app_id") or x.get("App ID"): x for x in json.loads(modal("app", "list", "--json") or "[]")}
    now = {}
    for c in json.loads(modal("container", "list", "--json") or "[]"):
        now.setdefault(c.get("app_id") or c.get("App ID"), []).append(c.get("container_id") or c.get("Container ID"))
    seen = load(os.path.join(d, "containers.json"), {})       # run -> container ids seen, in order
    out = []
    for run in load(os.path.join(d, "launched.json"), {}):
        app = ids.get(run)
        x = apps.get(app, {})
        cs = now.get(app, [])
        h = seen.setdefault(run, [])
        h += [c for c in cs if c not in h]
        out.append((run, app, x.get("state") or x.get("State") or "not listed", len(cs), max(len(h) - 1, 0)))
    save(os.path.join(d, "containers.json"), seen)
    if show:
        for o in out:
            print("%-48s %-26s %-12s containers=%d restarts=%d" % o)
    states = {s: sum(1 for o in out if o[2] == s) for s in sorted({o[2] for o in out})}
    return "%s UTC: %d runs, states %s, running containers %d, restarted %s" % (
        time.strftime("%H:%M", time.gmtime()), len(out), states, sum(1 for o in out if o[3]),
        {o[0]: o[4] for o in out if o[4]})


def cmd_status(a):
    print(status(a))


def cmd_watch(a):
    """Wait up to --minutes, looking at the apps every 5; stop early when an app changes state or a run is
    restarted. Then print status and progress."""
    first = status(a, show=False).split("states", 1)[-1]
    t0 = time.time()
    why = "time"
    while time.time() - t0 < a.minutes * 60:
        time.sleep(min(300, max(1, a.minutes * 60 - (time.time() - t0))))
        if status(a, show=False).split("states", 1)[-1] != first:
            why = "change"
            break
    print("watched %.0f min (stopped on %s)" % ((time.time() - t0) / 60, why))
    print(status(a))
    remote(["progress", "--tag", a.tag, "--design", a.design])


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    if len(sys.argv) > 1 and sys.argv[1] in REMOTE:
        remote(sys.argv[1:])
        return
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in REMOTE:
        sub.add_parser(name, help="runs step9_remote.py on Modal")

    def add(name, fn):
        q = sub.add_parser(name)
        q.set_defaults(fn=fn)
        q.add_argument("--design", required=True, help="step 2 design name, e.g. N04_kz1p5_h2500")
        q.add_argument("--tag", default="step9_gemma3", help="folder under starr-runs:/ and starr-runs:/sim/")
        return q

    q = add("launch", cmd_launch)
    q.add_argument("regex", nargs="?", default=".", help="launch only the runs whose name matches")
    q.add_argument("--dry", action="store_true", help="print the runs and their arguments, start nothing")
    q.add_argument("--jobs", type=int, default=5, help="segments simulated at once in one container")
    q.add_argument("--np", action="store_true", help="use sim_np: no preemption, 3 times the price")
    q.add_argument("--manifest", default="", help="a local manifest file instead of the one on the volume")
    add("status", cmd_status)
    add("watch", cmd_watch).add_argument("--minutes", type=float, default=30)
    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
