"""3D-STARR on Modal: workload, kernel traces and the power model (steps 4 and 5), the
thermal sweep, thermal model and refresh controller (steps 2, 3 and 6), and the patched
Accel-Sim (steps 8 and 9).

  modal run --detach stack3d/modal_app/starr.py::<function> [--option value ...]

Functions (CPU unless marked):
  tests                         unit tests (run_tests.sh 0)
  calibrate   [A100]            step 4a serving runs + step 5 fit      -> runs:/<name>/
  trace       [A100]            step 4b decode-step trace (or --dry)   -> traces:/<name>/
  sweep                         step 2 MFIT sweep of stack designs     -> runs:/thermal/<name>/
  quality_fetch                 step 7 datasets                        -> hf:/quality/
  model_fetch [--repo R]        a Hugging Face model (default Gemma 3 270M) -> hf:/hub/
  quality     [A100]            step 7 KV bit-flip quality grid        -> runs:/quality/<name>/
  sim                           step 9 simulation of a traced step     -> runs:/sim/<name>/
  cpu / gpu                     any shell command in the repo, for everything else

Volumes (Volumes v2, shared by the whole workspace):
  starr-traces -> /data/traces  kernel traces, one directory per traced step
  starr-runs   -> /data/runs    every other output: serving runs, calibration, power
  starr-hf     -> /data/hf      Hugging Face cache with the Gemma weights (HF_HOME)

Inside a function the repo is at /src/3D-STARR and the Python environment with vLLM at
/opt/env (the exact packages the FASRC traces were made with, see conda-linux-64.lock).
The CPU image also has scipy, pyyaml, matplotlib, MFIT and SuperLU 7 for steps 2, 3 and 6,
and the patched simulator (stack3d/scripts/build.sh patched) in /build.
See README.md, "Running on Modal".
"""
import hashlib
import io
import os
import shlex
import subprocess
import tarfile
import tempfile
import threading

import modal

REPO = "/src/3D-STARR"
ENV = "/opt/env"
BUILD = "/build"    # STACK3D_BUILD in the CPU image: the simulator build and its run folders
TRACES = "/data/traces"
RUNS = "/data/runs"
HF = "/data/hf"
TRACER = f"{REPO}/accel-sim-framework/util/tracer_nvbit"
GPU = "A100-80GB"   # the traces and the first calibration were made on an A100-SXM4-80GB

app = modal.App("starr")
traces_vol = modal.Volume.from_name("starr-traces", create_if_missing=True, version=2)
runs_vol = modal.Volume.from_name("starr-runs", create_if_missing=True, version=2)
hf_vol = modal.Volume.from_name("starr-hf", create_if_missing=True, version=2)
VOLUMES = {TRACES: traces_vol, RUNS: runs_vol, HF: hf_vol}

# ----------------------------------------------------------------- source packing
# The image is built from tracked (and new, not ignored) files of the working tree, with
# LF line endings whatever the checkout uses, so a Windows clone builds the same image.
TRACER_SRC = ("accel-sim-framework/util/tracer_nvbit",)
SIM_SRC = ("accel-sim-framework", "stack3d/gpgpu-sim", "stack3d/scripts/build.sh")
LOCK = "stack3d/modal_app/conda-linux-64.lock"


def _pack(name, include=(), exclude=()):
    """Write a reproducible tar of the selected repo files; return its path."""
    here = os.path.dirname(os.path.abspath(__file__))
    root = subprocess.run(["git", "rev-parse", "--show-toplevel"], cwd=here, check=True,
                          capture_output=True, text=True).stdout.strip()
    ls = subprocess.run(["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard",
                         "--", *include], cwd=root, check=True, capture_output=True).stdout
    staged = subprocess.run(["git", "ls-files", "-z", "-s", "--", *include], cwd=root,
                            check=True, capture_output=True).stdout
    modes = {}
    for rec in staged.split(b"\0"):
        if rec:
            meta, path = rec.split(b"\t", 1)
            modes[path.decode()] = meta.split()[0].decode()
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w", format=tarfile.GNU_FORMAT) as tar:
        for path in sorted({p.decode() for p in ls.split(b"\0") if p}):
            if any(path == e or path.startswith(e + "/") for e in exclude):
                continue
            full = os.path.join(root, path)
            if not os.path.isfile(full):
                continue
            with open(full, "rb") as f:
                data = f.read()
            if b"\0" not in data[:8192]:
                data = data.replace(b"\r\n", b"\n")
            info = tarfile.TarInfo(path)
            info.size = len(data)
            info.mtime = 0
            info.mode = 0o755 if modes.get(path) == "100755" or path.endswith(".sh") else 0o644
            tar.addfile(info, io.BytesIO(data))
    data = buf.getvalue()
    out_dir = os.path.join(tempfile.gettempdir(), "starr-modal")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, f"{name}-{hashlib.sha256(data).hexdigest()[:16]}.tar")
    if not os.path.exists(out):
        with open(out, "wb") as f:
            f.write(data)
    return out


if modal.is_local():
    TRACER_TAR = _pack("tracer", TRACER_SRC)
    LOCK_TAR = _pack("lock", (LOCK,))
    MFIT_TAR = _pack("mfit", ("MFIT",))
    SIM_TAR = _pack("sim", SIM_SRC, exclude=TRACER_SRC)
    TOOLS_TAR = _pack("tools", ("stack3d", "README.md"), exclude=(LOCK,))
else:  # inside a container the image already exists; the paths are not read
    TRACER_TAR = LOCK_TAR = MFIT_TAR = SIM_TAR = TOOLS_TAR = __file__

# ------------------------------------------------------------------------- images
# Layer order, slowest and most stable first: system packages, the conda environment (GPU
# image only), the NVBit tracer build, the thermal layer and the simulator build (CPU image
# only), then the Python tools and scripts (a few seconds when they change).
base = (
    modal.Image.from_registry("nvidia/cuda:12.4.1-devel-ubuntu22.04", add_python="3.11")
    .apt_install("wget", "curl", "ca-certificates", "build-essential", "git", "zlib1g-dev",
                 "libzstd-dev", "bc", "bzip2", "xz-utils", "rsync")
    .pip_install("pytest", "pytest-xdist", "numpy")
    .env({"STACK3D_BUILD": "/tmp/build", "STACK3D_PYTHON": "/usr/local/bin/python"})
)


def _with_env(img):
    return (
        img.add_local_file(LOCK_TAR, "/src/lock.tar", copy=True)
        .run_commands(
            "curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest"
            " | tar -xj -C /usr/local/bin --strip-components=1 bin/micromamba",
            f"mkdir -p /src/lock && tar -xf /src/lock.tar -C /src/lock && rm /src/lock.tar"
            f" && micromamba create -y -p {ENV} --file /src/lock/{LOCK}"
            f" && micromamba clean -a -y -q",
            f"{ENV}/bin/python -c \"import torch, importlib.metadata as m;"
            f" print('torch', torch.__version__, 'vllm', m.version('vllm'))\"",
        )
    )


def _with_tracer(img):
    return (
        img.add_local_file(TRACER_TAR, "/src/tracer.tar", copy=True)
        .run_commands(
            f"mkdir -p {REPO} && tar -xf /src/tracer.tar -C {REPO} && rm /src/tracer.tar",
            f"cd {TRACER} && bash ./install_nvbit.sh > /tmp/nvbit.log 2>&1"
            f" && make -C tracer_tool && make -C tracer_tool/traces-processing"
            f" && make -C others/traceDsm_tool",
        )
    )


def _with_thermal(img):
    """Steps 2, 3 and 6: scipy, pyyaml and matplotlib, plus MFIT with the SuperLU 7 its solver needs."""
    return (
        img.add_local_file(MFIT_TAR, "/src/mfit.tar", copy=True)
        .run_commands(
            "apt-get update -q && apt-get install -y -q cmake libblas-dev && rm -rf /var/lib/apt/lists/*",
            # as MFIT/INSTALL_SuperLU.md; ldconfig lets MFIT's solver find it without LD_LIBRARY_PATH
            "cd /tmp && curl -Ls https://github.com/xiaoyeli/superlu/archive/refs/tags/v7.0.0.tar.gz | tar -xz"
            " && cmake -S superlu-7.0.0 -B superlu-build -DBUILD_SHARED_LIBS=TRUE -DCMAKE_BUILD_TYPE=Release"
            " -DCMAKE_INSTALL_PREFIX=/usr/local -DCMAKE_INSTALL_LIBDIR=lib -Denable_tests=OFF"
            " -Denable_examples=OFF > /tmp/superlu.log 2>&1"
            " && make -C superlu-build -j8 install >> /tmp/superlu.log 2>&1 && ldconfig"
            " && rm -rf superlu-7.0.0 superlu-build && ls -l /usr/local/lib/libsuperlu.so.7",
            "/usr/local/bin/python -m pip install -q scipy pyyaml matplotlib",
            f"mkdir -p {REPO} && tar -xf /src/mfit.tar -C {REPO} && rm /src/mfit.tar"
            f" && cd {REPO}/MFIT && /usr/local/bin/python -c"
            " \"import ctypes; ctypes.CDLL('c_files/solve_chiplet_ode_slu.so'); print('MFIT solver loads')\"",
        )
        .env({"SUPERLU_LIB": "/usr/local/lib", "MPLBACKEND": "Agg"})
    )


def _with_sim(img):
    """Steps 8 and 9: Accel-Sim + GPGPU-Sim with the stack3d patch, built by build.sh patched."""
    return (
        img.add_local_file(SIM_TAR, "/src/sim.tar", copy=True)
        .run_commands(
            "apt-get update -q && apt-get install -y -q cmake xutils-dev bison flex libglu1-mesa-dev"
            " libssl-dev libxml2-dev libboost-all-dev && rm -rf /var/lib/apt/lists/*",
            f"mkdir -p {REPO} && tar -xf /src/sim.tar -C {REPO} && rm /src/sim.tar",
            f"cd {REPO} && (JOBS=8 bash stack3d/scripts/build.sh patched {BUILD}"
            f" > /tmp/build.log 2>&1 || (tail -80 /tmp/build.log; exit 1)) && tail -1 /tmp/build.log",
        )
        .env({"STACK3D_BUILD": BUILD})
    )


def _with_tools(img):
    return img.add_local_file(TOOLS_TAR, "/src/tools.tar", copy=True).run_commands(
        f"tar -xf /src/tools.tar -C {REPO} && rm /src/tools.tar")


cpu_image = _with_tools(_with_sim(_with_thermal(_with_tracer(base))))
gpu_image = _with_tools(_with_tracer(_with_env(base)))
# step 7 dataset download only: the locked GPU environment has no pyarrow and runs offline
data_image = _with_tools(base.pip_install("huggingface_hub", "pyarrow").run_commands(f"mkdir -p {REPO}"))


# ------------------------------------------------------------------------ helpers
def _sh(cmd, env=None, cwd=REPO):
    """Run a shell command, streaming its output; raise if it fails."""
    print(f"$ {cmd}", flush=True)
    full = dict(os.environ)
    full.update(env or {})
    subprocess.run(["bash", "-o", "pipefail", "-c", cmd], cwd=cwd, env=full, check=True)


def _gpu_env():
    """Environment for the vLLM Python: same switches as stack3d/scripts/trace_job.sbatch."""
    return {
        "PYTHON": f"{ENV}/bin/python",
        "PATH": f"{ENV}/bin:" + os.environ.get("PATH", ""),
        "LD_LIBRARY_PATH": f"{ENV}/lib:" + os.environ.get("LD_LIBRARY_PATH", ""),
        "CPATH": "/usr/local/cuda/include",
        "HF_HOME": HF, "HF_HUB_OFFLINE": "1", "PYTHONNOUSERSITE": "1",
        "XDG_CACHE_HOME": "/tmp/cache", "XDG_CONFIG_HOME": "/tmp/cache/config",
    }


def _commit():
    for v in (traces_vol, runs_vol):
        v.commit()


def _safe(name):
    if not name or name.startswith(("/", ".")) or ".." in name:
        raise ValueError(f"bad output name: {name!r}")
    return name


# ---------------------------------------------------------------------- functions
@app.function(image=cpu_image, volumes=VOLUMES, cpu=4.0, memory=8192, timeout=3600)
def tests(tier: str = "0", args: str = ""):
    """Unit tests: C++ core and the Python tools (tier 0, seconds)."""
    _sh(f"bash stack3d/scripts/run_tests.sh {shlex.quote(tier)} {args}")


@app.function(image=cpu_image, volumes=VOLUMES, cpu=4.0, memory=16384, timeout=24 * 3600)
def cpu(cmd: str):
    """Any shell command in the repo on a CPU container (power model, trace check ...)."""
    try:
        _sh(cmd)
    finally:
        _commit()


@app.function(image=cpu_image, volumes=VOLUMES, cpu=8.0, memory=102400, timeout=24 * 3600)
def sweep(name: str = "sweep", only: str = "", jobs: int = 8, args: str = ""):
    """Step 2: MFIT sweep of stack designs (all 392, or --only REGEX) -> runs:/thermal/<name>/.

    Same resources as stack3d/scripts/thermal_sweep.sbatch (8 cores, 100 GB: 16-high designs
    need about 12 GB each). Finished designs are skipped, so a rerun continues where it stopped.
    """
    out = f"{RUNS}/thermal/{_safe(name)}"
    sel = f"--only {shlex.quote(only)}" if only else ""
    try:
        _sh(f"/usr/local/bin/python stack3d/thermal/sweep.py --out {out} --jobs {int(jobs)} {sel} {args}"
            " | grep -v 'Power index'",
            env={"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})
    finally:
        _commit()


SIM_ARGS = ("--config SM80_A100 --opt '-stack3d_n_layers 4'"
            " --opt '-stack3d_refresh_mode 0' --layer-simulation")
SIM_OPTS = dict(image=cpu_image, volumes=VOLUMES, cpu=2.0, memory=16384, timeout=24 * 3600,
                retries=modal.Retries(max_retries=2, backoff_coefficient=1.0, initial_delay=5.0))


@app.function(**SIM_OPTS)
def sim(trace: str, name: str, jobs: int = 16, args: str = SIM_ARGS):
    """Step 9: simulate traces:/<trace>/traces with run_trace.py; output in runs:/sim/<name>/.

    `args` is passed to `run_trace.py run` as in the README ("Run a simulation"); files given
    with --file must be volume paths (/data/runs/...). Finished kernels are copied to the
    volume every two minutes, and a restarted container picks up from them.
    """
    name = _safe(name)
    work = f"{BUILD}/runs"
    local, dst = f"{work}/{name}", f"{RUNS}/sim/{name}"
    os.makedirs(local, exist_ok=True)
    if os.path.isdir(dst):
        _sh(f"rsync -rt {dst}/ {local}/ && echo resumed from {dst}")
    stop = threading.Event()

    def save():
        os.makedirs(dst, exist_ok=True)
        subprocess.run(["rsync", "-rt", "--no-links", "--exclude", "checkpoint_files",
                        f"{local}/", f"{dst}/"], check=False)
        runs_vol.commit()

    def saver():
        while not stop.wait(120):
            save()

    t = threading.Thread(target=saver, daemon=True)
    t.start()
    try:
        _sh(f"python stack3d/tools/run_trace.py run --trace-dir {TRACES}/{_safe(trace)}/traces"
            f" --work {work} --name {name} -j {int(jobs)} {args}")
    finally:
        stop.set()
        t.join()
        save()
    _sh(f"ls {dst} | head -5; ls {dst} | wc -l; grep -a gpu_tot_sim_cycle {dst}/aggregate.log | tail -1")


@app.function(nonpreemptible=True, **SIM_OPTS)
def sim_np(trace: str, name: str, jobs: int = 16, args: str = SIM_ARGS):
    """`sim` on a container that Modal does not preempt, at a higher price.

    A preempted `sim` starts its unfinished segments again from their first kernel, so use
    this for runs whose segments take hours.
    """
    sim.local(trace, name, jobs, args)


@app.function(image=gpu_image, gpu=GPU, volumes=VOLUMES, cpu=8.0, memory=49152,
              timeout=6 * 3600)
def gpu(cmd: str, tracer: bool = False):
    """Any shell command on the A100 with the vLLM environment ($PYTHON); --tracer loads NVBit."""
    env = _gpu_env()
    if tracer:
        env.update({"CUDA_INJECTION64_PATH": f"{TRACER}/tracer_tool/tracer_tool.so",
                    "NVBIT_INSTRUMENTATION_ENABLED": "0", "ALLOW_REG_VAL_TRACING": "1",
                    "SPINLOCK_HANDLING_MODE": "0", "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
                    "PYTHONPATH": f"{TRACER}/others:{TRACER}/tracer_tool"})
    try:
        _sh(cmd, env)
    finally:
        _commit()


@app.function(image=gpu_image, gpu=GPU, volumes=VOLUMES, cpu=8.0, memory=49152,
              timeout=3 * 3600)
def calibrate(name: str = "cal_modal", window: float = 2.0, model: str = "google/gemma-2-2b-it"):
    """Steps 4a + 5: two serving runs with energy logging, then the logic power fit.

    Same workloads as the FASRC calibration (README, "Power model"). Output in runs:/<name>/:
    chat/, prefill/ (traffic.csv ...), logic_params_a100.json, calibration_report.txt,
    power_chat/, power_prefill/. `model` must already be in hf:/hub (see model_fetch).
    """
    c = f"{RUNS}/{_safe(name)}"
    env = _gpu_env()
    py = "$PYTHON"
    os.makedirs(c, exist_ok=True)
    _sh(f"nvidia-smi --query-gpu=name,driver_version,memory.total,power.limit --format=csv"
        f" | tee {c}/gpu.txt", env)
    _sh(f"{py} stack3d/workload/sessions.py --out {c}/chat.jsonl --seed 1 --rate 6"
        f" --duration 40 --mean-turns 3 | tail -3", env)
    _sh(f"{py} stack3d/workload/sessions.py --out {c}/prefill.jsonl --seed 2 --rate 3"
        f" --duration 40 --mean-turns 2 --user-len lognormal:1500,0.6"
        f" --output-len lognormal:30,0.5 | tail -3", env)
    for w in ("chat", "prefill"):
        _sh(f"{py} stack3d/workload/serve_trace.py --workload {c}/{w}.jsonl --out {c}/{w}"
            f" --model {shlex.quote(model)} 2>&1 | grep -vE 'WARNING|^INFO ' | tail -30", env)
        runs_vol.commit()
    _sh(f"{py} stack3d/power/power_model.py calibrate --run-dir {c}/chat {c}/prefill"
        f" --window {window} --out {c}/logic_params_a100.json 2>&1"
        f" | tee {c}/calibration_report.txt", env)
    for w in ("chat", "prefill"):
        _sh(f"{py} stack3d/power/power_model.py run --run-dir {c}/{w} --out {c}/power_{w}"
            f" --params {c}/logic_params_a100.json | tee {c}/power_{w}.txt | tail -25", env)
    runs_vol.commit()


@app.function(image=data_image, volumes=VOLUMES, cpu=2.0, memory=8192, timeout=3600)
def quality_fetch():
    """Step 7: WikiText-103 test and MMLU test/dev -> hf:/quality/ (plain text and jsonl, with SHA-256s)."""
    try:
        _sh(f"python stack3d/quality/quality_grid.py fetch --out {HF}/quality",
            env={"HF_HOME": "/tmp/hf-download"})
    finally:
        hf_vol.commit()


@app.function(image=data_image, volumes=VOLUMES, cpu=2.0, memory=8192, timeout=3600,
              secrets=[modal.Secret.from_name("huggingface-secret")])
def model_fetch(repo: str = "google/gemma-3-270m-it"):
    """Download a Hugging Face model into hf:/hub, where the GPU functions read it offline.

    Gated models (all Gemma) need the license accepted by the account behind huggingface-secret.
    """
    try:
        _sh(f"python -c 'import sys; from huggingface_hub import snapshot_download;"
            f" print(snapshot_download(sys.argv[1], cache_dir=sys.argv[2],"
            f" allow_patterns=[\"*.json\", \"*.safetensors\", \"*.model\", \"*.txt\"]))'"
            f" {shlex.quote(repo)} {HF}/hub && du -sh {HF}/hub/*")
    finally:
        hf_vol.commit()


@app.function(image=gpu_image, gpu=GPU, volumes=VOLUMES, cpu=8.0, memory=49152,
              timeout=24 * 3600)
def quality(name: str = "grid", args: str = ""):
    """Step 7: KV bit-flip quality grid on the A100 -> runs:/quality/<name>/ (grid.csv must be there first).

    args go to `quality_grid.py run`, e.g. "--task_id 1 --num_tasks 4" or "--smoke --limit 2". A rerun skips the
    cells already in raw/cells_<task_id>.csv.
    """
    out = f"{RUNS}/quality/{_safe(name)}"
    try:
        _sh(f"$PYTHON -u stack3d/quality/quality_grid.py run --grid {out}/grid.csv --data {HF}/quality --out {out} {args}",
            _gpu_env())
    finally:
        _commit()


@app.function(image=gpu_image, gpu=GPU, volumes=VOLUMES, cpu=8.0, memory=49152,
              timeout=8 * 3600)
def trace(name: str, batch: int = 1, context: int = 512, dry: bool = False, args: str = ""):
    """Step 4b: one Gemma decode step under the NVBit tracer (or --dry: ranges and bytes only).

    Output in traces:/<name>/ (ranges.csv, step.json, traces/kernelslist.g, traces/*.tracez,
    check.json), or runs:/dry/<name>/ with --dry.
    """
    name = _safe(name)
    env = _gpu_env()
    out = f"/tmp/out/{name}"
    opts = f"--batch {batch} --context {context} {args}"
    _sh("nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv", env)
    if dry:
        _sh(f"$PYTHON stack3d/workload/trace_decode.py --out {out} --dry-run {opts}", env)
        dst = f"{RUNS}/dry/{name}"
    else:
        _sh(f"bash stack3d/scripts/trace_decode.sh {out} {opts}", env)
        _sh(f"STACK3D_TRACEDSM={TRACER}/others/traceDsm_tool/traceDsm $PYTHON"
            f" stack3d/workload/check_trace.py {out} --jobs 8 --tmp /tmp"
            f" | grep -v 'Writing to'", env)
        dst = f"{TRACES}/{name}"
    _sh(f"mkdir -p {dst} && rsync -rt --delete {out}/ {dst}/ && du -sh {dst}")
    _commit()
