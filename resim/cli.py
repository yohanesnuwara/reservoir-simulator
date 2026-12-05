"""Command line interface.

    python run.py workflow  CONFIG [--out DIR] [--workers N] [--quick]
    python run.py simulate  CONFIG [--out DIR]          (steps 1-4 only, one deterministic run)
    python run.py synthetic CONFIG OPERATIONS [--out FILE]   (make a synthetic production history)
    python run.py make-case OVERLAY --base CONFIG [--out FILE]   (a case's config: base + overlay)
    python run.py run       CONFIG [--set path=value ...] [--out DIR]   (one run kept for a results page)
    python run.py diagnose  CONFIG [--trace FILE] [--text]   (read a history-match round)
    python run.py blind     CONFIG --full-history FILE --cut YYYY-MM-DD [...]   (blind test of a history match)
    python run.py cvd-check TABLES [--cvd FILE] [--dew-point BAR] [...]   (one-cell depletion against the EOS CVD)
    python run.py wellhead  DATA.csv INFLOW.json [--out FILE]   (wellhead pressure from a fitted tubing relation)
"""
import argparse
import os
import sys


def main(argv=None):
    ap = argparse.ArgumentParser(prog="resim", description="Simple black-oil reservoir simulator")
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("workflow", help="full workflow: data -> static -> dynamic -> history match -> forecast")
    w.add_argument("config")
    w.add_argument("--out", default=None, help="output folder (default: <config folder>/results)")
    w.add_argument("--workers", type=int, default=None, help="parallel simulations (default: CPU count)")
    w.add_argument("--quick", action="store_true", help="small ensemble (16 members, 2 iterations) for a fast try")
    s = sub.add_parser("simulate", help="base-case run only (no history match)")
    s.add_argument("config")
    s.add_argument("--out", default=None)
    g = sub.add_parser("synthetic", help="generate a synthetic production history from a 'truth' model")
    g.add_argument("config")
    g.add_argument("operations")
    g.add_argument("--out", default=None)
    m = sub.add_parser("make-case", help="write a case's config: the base config with an overlay merged in")
    m.add_argument("overlay")
    m.add_argument("--base", required=True, help="the base config")
    m.add_argument("--out", default=None, help="config to write (default: config.yaml beside the overlay)")
    r = sub.add_parser("run", help="one run over the history, kept for a results page (maps, wells, summary)")
    r.add_argument("config")
    r.add_argument("--set", nargs="*", default=[], help="path=value overrides, e.g. aquifer.productivity_index=50")
    r.add_argument("--out", default=None, help="results folder (default: results/ beside the config)")
    d = sub.add_parser("diagnose", help="read a history-match round from its trace")
    d.add_argument("config", help="the round's config (its history_match.parameters give the priors)")
    d.add_argument("--trace", default=None,
                   help="hm_trace.npz (default: results/5_history_match/hm_trace.npz beside the config)")
    d.add_argument("--text", action="store_true", help="plain text instead of markdown tables")
    b = sub.add_parser("blind", help="blind test: a match to a cut date, scored on the history after it")
    b.add_argument("config", help="the blind case's config, matched on the history to the cut")
    b.add_argument("--full-history", required=True)
    b.add_argument("--cut", required=True, help="YYYY-MM-DD: the first date not seen by the match")
    b.add_argument("--errors-from", default=None, help="config whose history.errors score every case")
    b.add_argument("--monthly", default=None, help="a well whose water is listed month by month")
    b.add_argument("--from", dest="monthly_from", default=None, help="YYYY-MM: first month of --monthly")
    b.add_argument("--workers", type=int, default=None)
    b.add_argument("--members", type=int, default=0, help="first N members only (a quick test)")
    b.add_argument("--summary", default=None, help="JSON file to add the case's scores to")
    c = sub.add_parser("cvd-check", help="one-cell depletion with the black-oil tables against the EOS CVD")
    c.add_argument("tables", help="folder with pvto.csv, pvtg.csv (and cvd.csv, summary.json)")
    c.add_argument("--cvd", default=None)
    c.add_argument("--dew-point", type=float, default=None)
    c.add_argument("--oil-density", type=float, default=None)
    c.add_argument("--gas-density", type=float, default=None)
    c.add_argument("--out", default=None)
    h = sub.add_parser("wellhead", help="wellhead flowing pressure from a tubing relation fitted to measured data")
    h.add_argument("data", help="CSV: date, well, gas_rate, oil_rate, water_rate, bhp, whp [, hours]")
    h.add_argument("inflow", help="a run's well_inflow.json")
    h.add_argument("--out", default=None, help="default: well_inflow_wellhead.json beside the inflow")
    h.add_argument("--min-hours", type=float, default=23.5, help="hours on stream for a day to count")
    a = ap.parse_args(argv)

    os.environ.setdefault("OMP_NUM_THREADS", "1")
    if a.cmd == "workflow":
        from .workflow import run_workflow
        run_workflow(a.config, a.out, a.workers, a.quick)
    elif a.cmd == "simulate":
        from .config import load_config
        from .workflow import run_workflow
        cfg = load_config(a.config)
        cfg.pop("history_match", None)
        run_workflow(cfg, a.out or os.path.join(cfg["_base_dir"], "results_base_case"), 1, False)
    elif a.cmd == "synthetic":
        from .synthetic import make_synthetic_history
        make_synthetic_history(a.config, a.operations, a.out)
    elif a.cmd == "make-case":
        from .config import make_case
        print("wrote", make_case(a.base, a.overlay, a.out))
    elif a.cmd == "run":
        from .case import run_and_save
        run_and_save(a.config, a.set, a.out)
    elif a.cmd == "diagnose":
        from .diagnostics import diagnose_history_match
        trace = a.trace or os.path.join(os.path.dirname(os.path.abspath(a.config)), "results", "5_history_match",
                                        "hm_trace.npz")
        print(diagnose_history_match(trace, a.config, md=not a.text))
    elif a.cmd == "blind":
        from .blind import add_to_summary, blind_test
        res = blind_test(a.config, a.full_history, a.cut, a.errors_from, a.monthly, a.monthly_from, a.workers,
                         a.members)
        if a.summary:
            add_to_summary(a.summary, os.path.basename(os.path.dirname(os.path.abspath(a.config))), res)
    elif a.cmd == "cvd-check":
        import json
        from .cvd_check import cvd_check
        print(json.dumps(cvd_check(a.tables, a.cvd, a.dew_point, a.oil_density, a.gas_density, a.out), indent=1))
    elif a.cmd == "wellhead":
        from .wellhead import run as wellhead_run
        wellhead_run(a.data, a.inflow, a.out, a.min_hours)
    return 0


if __name__ == "__main__":
    sys.exit(main())
