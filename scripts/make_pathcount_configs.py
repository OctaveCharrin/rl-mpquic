#!/usr/bin/env python3
"""Generate the path-count sweep configs (thesis item A).

The sweep asks *what does the permutation-equivariant path head do as the live
path count N changes*. The obvious construction -- truncate / extend
``configs/dynamic.yaml``'s six-entry ``topology.paths`` -- **confounds N with
aggregate capacity**: QoE would rise with N because there is more bandwidth, and
the curve would measure nothing about the architecture.

So two sweeps are generated, and the write-up reports both:

* ``fixed_total`` (**primary**) -- every N totals the nominal 15.5 Mbit/s, so N
  varies only the *granularity* of the allocation decision, not the *amount* of
  resource. This is the sweep that isolates the architectural question.
* ``fixed_perpath`` (**contrast**) -- every path keeps its nominal rate, so
  aggregate capacity is 15.5*N/6. Reported alongside because holding the total
  fixed pushes the per-path rate to 8.45 Mbit/s at N=2 and 1.29 Mbit/s at N=12,
  well outside the ~2.5 Mbit/s the checkpoints were trained on, and the
  per-path observation features are normalized by aggregate capacity. The
  asymmetry between the two sweeps is itself a result.

Construction, identical in both sweeps apart from the rate scaling:

* Six **role templates** are lifted verbatim from ``dynamic.yaml`` -- (delay,
  cross_frac, nominal rate) for a clean low-RTT path, a clean path, a latency
  trap, a congested path, and a shared-bottleneck pair. Character and the
  cross_frac range (0.30-0.55) are therefore preserved exactly at every N.
* For N < 6 the roles are taken in the order ``clean-low, trap, congested,
  clean`` -- *not* the config's own order, which would give N=2 two
  near-identical clean paths and destroy the per-path heterogeneity the scenario
  exists to create.
* For N > 6 the six roles cycle; the k-th repeat has its delay scaled by
  ``1 + 0.2k`` so repeated roles stay distinguishable.
* ``fixed_total``: rates are the template rates rescaled so the sum is exactly
  15.5 Mbit/s. ``fixed_perpath``: template rates used as-is.
* ``dynamics.min_active`` = ``max(1, ceil(N/2))`` -- the nominal 3-of-6 keeps the
  *fraction* of live paths constant, so expected live capacity scales with the
  nominal total rather than jumping around.
* ``dynamics.corr_groups`` = one shared-bottleneck pair per completed cycle of
  six, i.e. none for N < 6 (those roles do not exist), ``[[4,5]]`` for N in
  {6,8}, ``[[4,5],[10,11]]`` for N=12. Which N carry a correlation group is
  reported, since it changes difficulty independently of N.

Everything else (video, episode, reward, sac, run, the four dynamics
mechanisms and their rates) is copied from ``configs/dynamic.yaml`` unchanged.

    uv run python scripts/make_pathcount_configs.py
"""

from __future__ import annotations

import math
import os

import yaml

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_BASE = os.path.join(_ROOT, "configs", "dynamic.yaml")
_OUT = os.path.join(_ROOT, "configs", "pathcount")

# The six role archetypes of configs/dynamic.yaml, in the config's own order.
# (rate Mbps, one-way delay ms, cross_frac, label)
ROLES = [
    (3.0, 10.0, 0.40, "clean, low RTT"),
    (2.5, 15.0, 0.45, "clean"),
    (2.5, 40.0, 0.30, "latency trap"),
    (2.0, 20.0, 0.55, "congested"),
    (3.0, 25.0, 0.50, "shared-bottleneck A"),
    (2.5, 30.0, 0.50, "shared-bottleneck B"),
]
# Subset order for N < 6: keep the scenario's tension (fast-vs-far, and a
# congested path) rather than the config's listing order.
SUBSET_ORDER = [0, 2, 3, 1, 4, 5]
NOMINAL_TOTAL = sum(r[0] for r in ROLES)  # 15.5 Mbit/s
COUNTS = [2, 3, 4, 6, 8, 12]


def role_sequence(n: int):
    """The N role templates for path count ``n``, as (rate, delay, cross, label)."""
    if n <= len(ROLES):
        idx = sorted(SUBSET_ORDER[:n])  # sorted -> N=6 reproduces the config order
        return [(ROLES[i][0], ROLES[i][1], ROLES[i][2], ROLES[i][3]) for i in idx]
    out = []
    for i in range(n):
        rate, delay, cross, label = ROLES[i % len(ROLES)]
        cycle = i // len(ROLES)
        out.append((rate, delay * (1.0 + 0.2 * cycle), cross,
                    label if cycle == 0 else f"{label} #{cycle + 1}"))
    return out


def corr_groups(n: int):
    """One shared-bottleneck pair per completed cycle of six roles."""
    return [[6 * c + 4, 6 * c + 5] for c in range(n // len(ROLES))]


def min_active(n: int) -> int:
    return max(1, math.ceil(n / 2))


def build_paths(n: int, mode: str):
    seq = role_sequence(n)
    scale = NOMINAL_TOTAL / sum(s[0] for s in seq) if mode == "fixed_total" else 1.0
    rates = [s[0] * scale for s in seq]
    # Round to 2 dp, then push the rounding residue onto the largest path so the
    # printed total is exactly 15.5 and the write-up's claim is literally true.
    if mode == "fixed_total":
        rates = [round(r, 2) for r in rates]
        resid = round(NOMINAL_TOTAL - sum(rates), 2)
        rates[max(range(n), key=lambda i: rates[i])] += resid
    out = []
    for (rate, (_, delay, cross, label)) in zip(rates, seq):
        d = round(delay, 2)
        out.append({
            "rate": f"{round(rate, 2):g}Mbps",
            "delay": f"{d:g}ms",
            "cross_frac": cross,
            "__label__": label,
        })
    return out


_HEADER = """\
# GENERATED by scripts/make_pathcount_configs.py -- do not hand-edit.
#
# Path-count sweep, N = {n}, mode = {mode}.
# {mode_doc}
# Aggregate nominal capacity: {total:g} Mbit/s (nominal 6-path config: 15.5).
# min_active = max(1, ceil(N/2)) = {ma} (nominal is 3 of 6, i.e. the same 50%).
# corr_groups = {cg} ({cg_doc}).
#
# Roles, in order:
{roles}
"""

_MODE_DOC = {
    "fixed_total": "Aggregate capacity HELD FIXED at 15.5 Mbit/s: N varies the "
                   "granularity of the\n# allocation decision, not the amount of resource.",
    "fixed_perpath": "Per-path rate held at its nominal value: aggregate capacity "
                     "scales with N.\n# Contrast arm for the fixed-total sweep.",
}


def main() -> None:
    with open(_BASE) as fh:
        base = yaml.safe_load(fh)
    os.makedirs(_OUT, exist_ok=True)
    written = []
    for mode in ("fixed_total", "fixed_perpath"):
        for n in COUNTS:
            paths = build_paths(n, mode)
            labels = [p.pop("__label__") for p in paths]
            cfg = dict(base)
            cfg["topology"] = {"paths": paths}
            dyn = dict(base["dynamics"])
            dyn["min_active"] = min_active(n)
            dyn["corr_groups"] = corr_groups(n)
            cfg["dynamics"] = dyn
            total = sum(float(p["rate"].rstrip("Mbps")) for p in paths)
            cg = corr_groups(n)
            head = _HEADER.format(
                n=n, mode=mode, mode_doc=_MODE_DOC[mode], total=round(total, 2),
                ma=min_active(n), cg=cg or "[] (roles 5/6 absent at this N)",
                cg_doc=f"{len(cg)} shared-bottleneck pair(s)" if cg
                       else "no shared bottleneck at this N",
                roles="\n".join(
                    f"#   {i}: {p['rate']:>9} {p['delay']:>7} cross={p['cross_frac']}  {lab}"
                    for i, (p, lab) in enumerate(zip(paths, labels))
                ),
            )
            path = os.path.join(_OUT, f"{mode}_n{n:02d}.yaml")
            with open(path, "w") as fh:
                fh.write(head + "\n")
                yaml.safe_dump(cfg, fh, sort_keys=False, default_flow_style=False)
            written.append((path, n, mode, total))
    for path, n, mode, total in written:
        print(f"{os.path.relpath(path, _ROOT):<44} N={n:>2}  total={total:>6.2f} Mbps")


if __name__ == "__main__":
    main()
