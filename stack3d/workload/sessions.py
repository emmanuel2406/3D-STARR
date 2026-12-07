#!/usr/bin/env python3
"""Synthetic multi-turn serving workload for step 4a (no vLLM needed).

A workload is a list of sessions (conversations). Each session starts at a
given time and has turns; a turn is a user message of U tokens, an answer of O
tokens, and the think time that passes between the previous answer and this
message. The driver (serve_trace.py) builds each prompt as the whole history
plus the new user message, so later turns share a prefix with earlier ones and
hit vLLM's prefix cache. Token CONTENT is random: KV traffic depends on token
counts, not on what the tokens say.

  sessions.py --rate 0.5 --duration 120 --think human-mild --out workload.jsonl
  sessions.py --n-sessions 8 --think agent --max-context 8192 --out w.jsonl

Think-time presets (seconds before each follow-up turn):
  human-mild   normal(5, 2)       user reads and types
  human-rapid  normal(1, 0.1)     fast back-and-forth
  agent        log-uniform(0.01, 2)   tool calls; some gaps below a 64 ms cap
  none         0
or a spec: normal:MEAN,STD | loguniform:LO,HI | lognormal:MEDIAN,SIGMA | const:X

Lengths are log-normal by default. THE DEFAULT LENGTH PARAMETERS ARE
PLACEHOLDERS, not fitted to a dataset; pass --lengths-csv (columns
user_tokens,output_tokens) to sample real turns instead, and sweep them.
"""
import argparse
import csv
import json
import math
import random
import sys
from dataclasses import asdict, dataclass, field

THINK_PRESETS = {
    "human-mild": "normal:5,2",
    "human-rapid": "normal:1,0.1",
    "agent": "loguniform:0.01,2",
    "none": "const:0",
}


@dataclass
class Turn:
    user_tokens: int
    output_tokens: int
    think_s: float  # gap between the previous answer finishing and this turn arriving


@dataclass
class Session:
    session_id: str
    start_s: float
    seed: int  # seeds the random token content of this session
    turns: list = field(default_factory=list)

    def total_tokens(self):
        return 1 + sum(t.user_tokens + t.output_tokens for t in self.turns)  # 1 = BOS


class WorkloadError(ValueError):
    pass


def make_sampler(spec):
    """'normal:5,2' -> function(rng) -> float >= 0."""
    spec = THINK_PRESETS.get(spec, spec)
    try:
        kind, _, rest = spec.partition(":")
        args = [float(x) for x in rest.split(",")] if rest else []
        if kind == "const":
            (x,) = args
            return lambda rng: max(0.0, x)
        if kind == "normal":
            mean, std = args
            return lambda rng: max(0.0, rng.gauss(mean, std))
        if kind == "loguniform":
            lo, hi = args
            if not 0 < lo <= hi:
                raise ValueError
            return lambda rng: math.exp(rng.uniform(math.log(lo), math.log(hi)))
        if kind == "lognormal":
            median, sigma = args
            if median <= 0:
                raise ValueError
            return lambda rng: rng.lognormvariate(math.log(median), sigma)
    except (ValueError, TypeError):
        pass
    raise WorkloadError(f"bad distribution spec {spec!r}")


def read_lengths_csv(path):
    rows = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            rows.append((int(r["user_tokens"]), int(r["output_tokens"])))
    if not rows:
        raise WorkloadError(f"{path}: no rows")
    return rows


def generate(*, seed=0, n_sessions=None, rate=None, duration=None, mean_turns=3.0,
             max_turns=16, user_len="lognormal:60,1.0", output_len="lognormal:200,0.8",
             lengths=None, think="human-mild", max_context=8192, min_tokens=1,
             max_output=None):
    """Return a list of Sessions, sorted by start time.

    Give either n_sessions (all start at Poisson arrivals of `rate`, or at t=0
    when rate is None) or rate + duration (Poisson arrivals over `duration` s).
    Turns per session are geometric with mean `mean_turns`. A session stops
    early when the next turn would not fit in `max_context` tokens.
    """
    if n_sessions is None and (rate is None or duration is None):
        raise WorkloadError("give n_sessions, or rate and duration")
    if rate is not None and rate <= 0:
        raise WorkloadError("rate must be > 0")
    if mean_turns < 1:
        raise WorkloadError("mean_turns must be >= 1")
    rng = random.Random(seed)
    s_user, s_out, s_think = make_sampler(user_len), make_sampler(output_len), make_sampler(think)

    starts = []
    t = 0.0
    while True:
        if rate:
            t += rng.expovariate(rate)
        if n_sessions is not None and len(starts) >= n_sessions:
            break
        if n_sessions is None and t >= duration:
            break
        starts.append(t)

    p_stop = 1.0 / mean_turns
    sessions = []
    for i, start in enumerate(starts):
        s = Session(session_id=f"s{i:04d}", start_s=round(start, 6),
                    seed=rng.getrandbits(32))
        used = 1  # BOS
        while len(s.turns) < max_turns:
            if lengths:
                u, o = rng.choice(lengths)
            else:
                u, o = int(round(s_user(rng))), int(round(s_out(rng)))
            u, o = max(min_tokens, u), max(min_tokens, o)
            if max_output:
                o = min(o, max_output)
            if used + u + o > max_context:
                break
            think_s = 0.0 if not s.turns else round(s_think(rng), 6)
            s.turns.append(Turn(u, o, think_s))
            used += u + o
            if rng.random() < p_stop:
                break
        if s.turns:
            sessions.append(s)
    return sessions


def write_jsonl(sessions, path):
    with open(path, "w") as f:
        for s in sessions:
            f.write(json.dumps(asdict(s)) + "\n")


def read_jsonl(path):
    out = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            d["turns"] = [Turn(**t) for t in d["turns"]]
            out.append(Session(**d))
    return out


def session_tokens(session, vocab_ids):
    """Random token ids for each user message of a session (deterministic)."""
    rng = random.Random(session.seed)
    return [[rng.choice(vocab_ids) for _ in range(t.user_tokens)] for t in session.turns]


def summarize(sessions):
    turns = [t for s in sessions for t in s.turns]
    n = max(1, len(turns))
    return {
        "sessions": len(sessions),
        "turns": len(turns),
        "mean_turns": round(len(turns) / max(1, len(sessions)), 2),
        "mean_user_tokens": round(sum(t.user_tokens for t in turns) / n, 1),
        "mean_output_tokens": round(sum(t.output_tokens for t in turns) / n, 1),
        "max_session_tokens": max((s.total_tokens() for s in sessions), default=0),
        "last_start_s": max((s.start_s for s in sessions), default=0.0),
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n-sessions", type=int)
    p.add_argument("--rate", type=float, help="session arrivals per second (Poisson)")
    p.add_argument("--duration", type=float, help="seconds of arrivals (with --rate)")
    p.add_argument("--mean-turns", type=float, default=3.0)
    p.add_argument("--max-turns", type=int, default=16)
    p.add_argument("--user-len", default="lognormal:60,1.0", help="PLACEHOLDER default")
    p.add_argument("--output-len", default="lognormal:200,0.8", help="PLACEHOLDER default")
    p.add_argument("--lengths-csv", help="sample (user_tokens,output_tokens) rows instead")
    p.add_argument("--think", default="human-mild")
    p.add_argument("--max-context", type=int, default=8192)
    p.add_argument("--max-output", type=int)
    a = p.parse_args(argv)
    try:
        sessions = generate(
            seed=a.seed, n_sessions=a.n_sessions, rate=a.rate, duration=a.duration,
            mean_turns=a.mean_turns, max_turns=a.max_turns, user_len=a.user_len,
            output_len=a.output_len,
            lengths=read_lengths_csv(a.lengths_csv) if a.lengths_csv else None,
            think=a.think, max_context=a.max_context, max_output=a.max_output)
    except WorkloadError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    write_jsonl(sessions, a.out)
    print(json.dumps(summarize(sessions)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
