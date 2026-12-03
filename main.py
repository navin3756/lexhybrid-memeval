"""lexhybrid as a make.fun program/v1 entry: one file in, one file out.

The Memory Systems Challenge on make.fun replaces memeval's adapter
protocol: for each case the sandbox holds exactly one file, /input/<id>.in,
containing {"events": [...], "request": {...}} (the events of memeval's
`ingest`, then the payload of `retrieve`), and the program must write the
ranked evidence ids as one JSON array to /output/<id>.out.

This wrapper feeds the case to the unchanged lexhybrid core in adapter.py
(the Adapter class: ingest, then retrieve) and writes the returned ids.
On top of the core's own filtering it applies, drop-only, the eligibility
half of the rules' gold rule, because such events can never be evidence
and only occupy answer slots: another owner's events, superseded /
archived / resolved beliefs, pinned facts, open questions, and beliefs
whose scope is only user:universal or shares no domain with the query's
scope. Ids are never added, only removed, and the result is capped at the
request's top_k.

Deterministic: no randomness, no clocks, no network, standard library
only. The wrapper re-execs itself once under PYTHONHASHSEED=0 because
the core's set/Counter iteration order otherwise follows the random
hash seed (observed: dev-059 changed between runs); with the seed
pinned, the same input bytes produce the same output bytes every run.

Local use: `python3 main.py [input.in [output.out]]`; with no arguments
it reads the single *.in file in /input (or $INPUT_DIR) and writes the
matching *.out in /output (or $OUTPUT_DIR).
"""
import json
import os
import sys

# Determinism: the core ranks with set/Counter iteration whose order
# follows the interpreter's hash seed, and the grader runs the entry
# twice and requires identical output bytes. Pin the seed by re-execing
# once under PYTHONHASHSEED=0 before anything else happens.
if os.environ.get("PYTHONHASHSEED") != "0":
    os.environ["PYTHONHASHSEED"] = "0"
    os.execv(sys.executable, [sys.executable] + sys.argv)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from adapter import Adapter


def _truthy(v):
    if isinstance(v, bool):
        return v
    if isinstance(v, str):
        return v != ""
    if isinstance(v, (int, float)):
        return v != 0
    if isinstance(v, (list, dict)):
        return len(v) > 0
    return v is not None


def _str_list(v):
    if isinstance(v, list):
        return [x for x in v if isinstance(x, str)]
    return []


def _eligible(event, req):
    """True when the rules allow this event to be evidence for req."""
    if req.get("user") and (event.get("owner") or "") != req["user"]:
        return False
    attrs = event.get("attributes") or {}
    if str(attrs.get("epistemic_status") or "") in ("superseded", "archived"):
        return False
    if _truthy(attrs.get("superseded_by")) or _truthy(attrs.get("resolved_at")):
        return False
    if _truthy(attrs.get("pinned")):
        return False
    if str(attrs.get("type") or "") == "open_question":
        return False
    scopes = _str_list(attrs.get("scope"))
    if scopes:
        domains = [s for s in scopes if s != "user:universal"]
        if not domains:
            return False  # universal-scope only: persona tier, not evidence
        asked = _str_list(req.get("scope"))
        if asked and not any(s in domains for s in asked):
            return False
    return True


def answer(case):
    """Ranked evidence ids for one case dict, best first, at most top_k."""
    events = case.get("events") or []
    req = dict(case.get("request") or {})
    budget = dict(req.get("budget") or {})
    top_k = budget.get("top_k") or 10
    query = req.get("query") or ""
    if not query.strip() or not events:
        return []
    # Ask the core for more than top_k so ineligible events cannot crowd
    # eligible evidence out of the answer before the drop-only filter.
    budget["top_k"] = max(top_k, 25)
    budget["max_context_chars"] = max(budget.get("max_context_chars") or 0,
                                      1000000)
    req["budget"] = budget
    sut = Adapter({})
    sut.reset("case")
    sut.ingest("case", events)
    items = sut.retrieve("case", req).get("items") or []
    by_id = {}
    for e in events:
        by_id.setdefault(e.get("id"), e)
    out, seen = [], set()
    for item in items:
        eid = item.get("id")
        if not eid or eid in seen or eid not in by_id:
            continue
        if not _eligible(by_id[eid], case.get("request") or {}):
            continue
        seen.add(eid)
        out.append(eid)
        if len(out) >= top_k:
            break
    return out


def _find_input():
    in_dir = os.environ.get("INPUT_DIR") or "/input"
    names = sorted(n for n in os.listdir(in_dir) if n.endswith(".in"))
    if not names:
        raise SystemExit("no .in file in " + in_dir)
    return os.path.join(in_dir, names[0])


def main(argv):
    if len(argv) > 1:
        in_path = argv[1]
    else:
        in_path = _find_input()
    if len(argv) > 2:
        out_path = argv[2]
    else:
        out_dir = os.environ.get("OUTPUT_DIR") or "/output"
        stem = os.path.splitext(os.path.basename(in_path))[0]
        out_path = os.path.join(out_dir, stem + ".out")
    with open(in_path, "r", encoding="utf-8") as fh:
        case = json.load(fh)
    ids = answer(case)
    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(ids) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
