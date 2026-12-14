"""
R1-4c -- Corrected evaluation of the re-estimation on a separate sample (Table S34).

Why
  Reviewer 2, in the acceptance letter (2026-12-13): "some control selection still uses the estimation sample, and the
  coverage comparison uses inconsistent normalization between the two samples." Both hold for
  revision/execution/r1_4c_sample_split.py:
    C1 (controls). The autoregressive order of the target was chosen by BIC on half B, and so was the ranking that
       drops candidate parents when the cap on the number of control columns binds.
    C2 (normalization). The interval of half A was compared with the true coefficient standardized by the standard
       deviations of half B (as its design stated), although half A is standardized by its own.

Design (written before running)
  The stored run behind Table S34 is read as it is (50 scenarios, the pipeline on half A); no method is run again.
  C1: the whole control set (order, candidate parents, cap) is chosen on half A and only applied to half B.
  C2: each half is compared with the true coefficient standardized by its own standard deviations.
  Reported: the first evaluation, that of r1_4c_sample_split.py, which must be reproduced, and the corrected one,
  whatever its direction.

Usage (from the repository root, after r1_4c_sample_split.py)
  python revision/offline/r1_4c_corrected_evaluation.py [run folder [output folder]]
  Default run folder: Results_Revisao/r1_4c_divisao_amostra, where r1_4c_sample_split.py writes.
Output: links_corrected.csv and report_corrected.md, by default in the run folder.
"""
from __future__ import annotations

import ast
import os
import re
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from Pipeline import dml_engine as E  # noqa: E402

K, MAX_LAG = 3, 10


def lagged(x, l):
    out = np.full(len(x), np.nan)
    out[l:] = x[:-l]
    return out


def control_labels(src, tgt, lag, proc, parents, order):
    """Columns that the Stage-6 parent design keeps on `proc`, as (series, lag), and whether the cap binds."""
    W = E._parent_controls(src, tgt, lag, proc, parents, order, K, True)
    pool = [(tgt, l) for l in range(1, order[tgt] + 1)] + [p for p in parents.get(tgt, ()) if p[0] not in (src, tgt)]
    cols = {p: lagged(proc[p[0]], p[1]) for p in dict.fromkeys(pool)}
    out = []
    for j in range(W.shape[1]):
        out.append(next(p for p, c in cols.items() if p not in out and np.array_equal(c, W[:, j], equal_nan=True)))
    return out, len(cols) > W.shape[1]


def estimate(proc, controls, s, t, lag):
    W = np.column_stack([lagged(proc[a], l) for a, l in controls])
    Tr, Ou = lagged(proc[s], lag), proc[t].copy()
    ok = ~np.isnan(Tr) & ~np.isnan(Ou) & ~np.any(np.isnan(W), axis=1)
    rT, rO, _ = E._run_crossfit("bayesian_ridge", Tr[ok], Ou[ok], W[ok], K)
    r = E._compute_theta_and_se(rT, rO, int(ok.sum()), None)
    return r["effect"], r["se"]


def load(path):
    d = pd.read_csv(path)
    c = [k for k in d.columns if k not in ("Date", "Name")][0]
    w = d.pivot(index="Date", columns="Name", values=c)
    return {k: (w[k].values - w[k].values.mean()) / w[k].values.std() for k in w}, d.groupby("Name")[c].std()


def links(base):
    rows = []
    for s in sorted(os.listdir(os.path.join(base, "run"))):
        d0 = os.path.join(base, "run", s)
        txt = open(os.path.join(d0, "scenario_params.txt"), encoding="utf-8").read()
        edges = ast.literal_eval(re.search(r"causal_edges\s*:\s*(\[.*\])", txt).group(1))
        (A, sdA), (B, sdB) = load(os.path.join(d0, "source.csv")), load(os.path.join(base, "metade_B", s + ".csv"))
        true = {(e["source"], e["target"]): (int(e["lag"]), e["coef"]) for e in edges}
        cand = {}
        for r in pd.read_csv(os.path.join(d0, "patch_tau10", "original.csv")).itertuples():
            if int(r.lag) >= 1:
                cand.setdefault(r.target_entity, []).append((r.source_entity, int(r.lag)))
        oA, oB = ({k: E._ar_order_bic(P[k], MAX_LAG) for k in P} for P in (A, B))
        res = pd.read_csv(os.path.join(d0, "patch_tau10", "results.csv"))
        res = res[(res["significant"].astype(str) == "True") & (pd.to_numeric(res["lag"], errors="coerce") >= 1)]
        for r in res.itertuples():
            a, b, lag = r.source_entity, r.target_entity, int(r.lag)
            cA, capA = control_labels(a, b, lag, A, cand, oA)
            cB, capB = control_labels(a, b, lag, B, cand, oB)
            tA, seA = estimate(B, cA, a, b, lag)
            tB, seB = estimate(B, cB, a, b, lag)
            v = true.get((a, b))
            ok = bool(v and v[0] == lag)
            rows.append(dict(scenario=s, source=a, target=b, lag=lag, true_pair=v is not None, true_lag=ok,
                             ref_A=v[1] * sdA[a] / sdA[b] if ok else 0.0, ref_B=v[1] * sdB[a] / sdB[b] if ok else 0.0,
                             theta_A=r.causal_effect, lo_A=r.ci_95_lower, hi_A=r.ci_95_upper,
                             theta_B_first=tB, se_B_first=seB, theta_B=tA, se_B=seA,
                             same_controls=set(cA) == set(cB), cap_A=capA, cap_B=capB))
    return pd.DataFrame(rows)


def line(name, th, lo, hi, ref):
    se = (hi - lo) / 3.92
    return (f"| {name} | {len(th)} | {((lo <= ref) & (ref <= hi)).mean():.1%} | {(np.sign(th) == np.sign(ref)).mean():.1%} "
            f"| {(th - ref).abs().mean():.3f} | {(((th - ref) / se) * np.sign(ref)).mean():+.2f} |")


def main():
    base = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else \
        os.path.join(ROOT, "Results_Revisao", "r1_4c_divisao_amostra")
    out_dir = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else base
    D = links(base)
    D.to_csv(os.path.join(out_dir, "links_corrected.csv"), index=False)
    V, F = D[D["true_lag"]].copy(), D[~D["true_pair"]]
    ci = lambda X, t, s: (X[t], X[t] - 1.96 * X[s], X[t] + 1.96 * X[s])  # noqa: E731
    txt = ["# Table S34, corrected evaluation", "",
           f"{D['scenario'].nunique()} scenarios; {len(D)} links with lag >= 1; {len(V)} true at the true lag; "
           f"{len(F)} not causal.",
           f"The control set changes on {int((~D['same_controls']).sum())} of {len(D)} links; the cap binds on "
           f"{int(D['cap_A'].sum())} (half A) and {int(D['cap_B'].sum())} (half B).", "",
           "| Interval | Links | Coverage | Correct sign | MAE | Mean standardized bias |", "|---|---|---|---|---|---|",
           line("Half A, first evaluation (reference by half B)", V["theta_A"], V["lo_A"], V["hi_A"], V["ref_B"]),
           line("Half A, corrected (reference by half A)", V["theta_A"], V["lo_A"], V["hi_A"], V["ref_A"]),
           line("Half B, first evaluation (controls partly by half B)", *ci(V, "theta_B_first", "se_B_first"), V["ref_B"]),
           line("Half B, corrected (controls by half A)", *ci(V, "theta_B", "se_B"), V["ref_B"]), ""]
    for n, t, s in (("first evaluation", "theta_B_first", "se_B_first"), ("corrected", "theta_B", "se_B")):
        _, lo, hi = ci(F, t, s)
        x = (lo > 0) | (hi < 0)
        txt.append(f"Non-causal pairs whose interval on half B excludes zero, {n}: {x.sum()} of {len(F)} ({x.mean():.1%}).")
    with open(os.path.join(out_dir, "report_corrected.md"), "w", encoding="utf-8") as h:
        h.write("\n".join(txt) + "\n")
    print("\n".join(txt))


if __name__ == "__main__":
    main()
