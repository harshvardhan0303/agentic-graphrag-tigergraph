"""The agent's tools. Every tool answers from TigerGraph (installed GSQL queries) only.

Each tool:
  * turns the model's arguments into query parameters (normalised, space-padded LIKE
    patterns; '%' means "no filter"),
  * runs one or more installed queries through the logged connection (every call is a
    trace step and a query-log line),
  * sorts results deterministically (same inputs -> same text -> reproducible runs),
  * returns a compact summary for the model plus the doc_ids it actually read.

Nothing here looks at the question. Arguments come from the model's tool call.
"""
from __future__ import annotations

import dataclasses
import json
from typing import Any, Callable

from ..ingest.normalize import norm


# ---------------------------------------------------------------------------
@dataclasses.dataclass
class ToolResult:
    summary: str
    docs: list[str]
    calls: list[dict]          # one entry per TigerGraph call (query log records)


@dataclasses.dataclass
class Tool:
    name: str
    description: str
    args: dict[str, str]
    fn: Callable[..., ToolResult]


# words that appear in a large share of event names; never used alone as a search pivot
_GENERIC_EVENT_WORDS = {"men", "women", "mixed", "open", "the", "of", "and", "m", "metre", "metres", "meter", "meters",
                        "kg", "km", "kilometre", "kilometres", "team", "teams", "individual", "event", "x", "freestyle"}


def like(words: Any) -> str:
    """free words -> normalised, space-padded LIKE pattern ('% w1 w2 %'); empty -> '%' (no filter)."""
    k = norm(" ".join(words) if isinstance(words, list) else str(words or ""))
    return f"% {k} %" if k else "%"


def strip(attrs: dict) -> dict:
    """TigerGraph prefixes projected keys with the alias ('E.title', 'E.@medals')."""
    return {(k.split(".", 1)[1] if "." in k else k).lstrip("@"): v for k, v in attrs.items()}


def rows_of(out: list, key: str) -> list[dict]:
    for blk in out or []:
        if key in blk:
            return [strip(r.get("attributes", r)) for r in blk[key]]
    return []


def val_of(out: list, key: str, default=None):
    for blk in out or []:
        if key in blk:
            return blk[key]
    return default


def season_of(s: Any) -> str:
    s = str(s or "").strip().lower()
    return "Summer" if s.startswith("sum") else "Winter" if s.startswith("win") else ""


def as_int(v: Any) -> int:
    try:
        return int(str(v).strip())
    except (TypeError, ValueError):
        return 0


def as_list(v: Any) -> list[str]:
    if v is None or v == "":
        return []
    if isinstance(v, list):
        return [str(x) for x in v if str(x).strip()]
    return [x.strip() for x in str(v).split(",") if x.strip()]


def num(v: Any) -> str:
    return "unknown" if v in (None, -1, "-1") else str(v)


# ---------------------------------------------------------------------------
class Toolbox:
    def __init__(self, lconn):
        self.lc = lconn                       # querylog.LoggedConnection
        self.event_keys: dict[str, tuple[str, str, str]] = {}   # event id -> (sport_key, series_key, season)
        self.all_calls: list[dict] = []                            # every TigerGraph call of this question
        self.tools: dict[str, Tool] = {}
        self._register()

    # one TigerGraph call -> (result, log record)
    def q(self, name: str, params: dict, calls: list) -> list:
        try:
            out, rec = self.lc.installed(name, params)
        except Exception:
            self.all_calls.extend(getattr(self.lc, "retried", []))
            self.lc.retried = []
            self.all_calls.append(self.lc.last_record)    # failed call is in the log -> also in the trace
            raise
        self.all_calls.extend(getattr(self.lc, "retried", []))   # transient failures that were retried
        self.lc.retried = []
        calls.append(rec)
        self.all_calls.append(rec)                        # survives an exception later in the tool
        return out

    def catalog(self) -> str:
        return "\n".join(f"- {t.name}({', '.join(f'{a}: {d}' for a, d in t.args.items())})\n    {t.description}"
                         for t in self.tools.values())

    def run(self, name: str, args: dict) -> ToolResult:
        t = self.tools.get(name)
        if t is None:
            return ToolResult(f"unknown tool {name!r}; choose one from the list", [], [])
        clean = {k: v for k, v in (args or {}).items() if k in t.args}
        return t.fn(**clean)

    def _add(self, name, description, args, fn):
        self.tools[name] = Tool(name, description, args, fn)

    # -----------------------------------------------------------------------
    def _register(self):
        A = self._add
        A("find_events", "Olympic events by sport, Games year, season and words of the event name. Returns EVERY matching "
          "event (up to 200) with ids, years, nation/competitor counts, and the computed events with the most/fewest nations "
          "and competitors. Use few words from the event name; empty event_words = all events of that sport/Games.",
          {"sport": "sport name or ''", "year": "Games year or 0", "season": "Summer|Winter|''", "event_words": "words of the event name or ''"},
          self.find_events)
        A("event_details", "Full record of up to 12 events: venue, date, competitors, nations, win value, every medallist "
          "with nation, results-table placings.", {"event_ids": "list of up to 12 event ids"}, self.event_details)
        A("medal_table", "Medals per nation in ONE sport at ONE Games, computed in the graph over every event of that sport, "
          "with the events each nation won. medal = gold|silver|bronze|'' (all).",
          {"sport": "sport name", "year": "Games year", "season": "Summer|Winter|''", "medal": "gold|silver|bronze|''"},
          self.medal_table)
        A("event_series", "The same event at every Games in the corpus (from one event id): year, nations, competitors, "
          "gold medallist; plus the computed largest and smallest nation counts.", {"event_id": "an event id from find_events"},
          self.event_series)
        A("find_athletes", "Athletes whose name contains the given words, with their number of recorded medals.",
          {"name": "athlete name or part of it"}, self.find_athletes)
        A("athlete_record", "Every medal and recorded placing of up to 5 athletes across all event documents.",
          {"athlete_ids": "list of athlete ids from find_athletes"}, self.athlete_record)
        A("repeat_winners", "Athletes holding a given medal in one event series (same sport, same event) at min_times or more editions.",
          {"sport": "sport name or '' for all", "medal": "gold|silver|bronze", "min_times": "integer, usually 2"},
          self.repeat_winners)
        A("adjacent_games", "The Games immediately before and after a given year (same season), among the Games present in the graph.",
          {"year": "a Games year", "season": "Summer|Winter"}, self.adjacent_games)
        A("films", "Films by director or cast member and/or title words, optionally within a release-year range; returns "
          "year, budget, gross and gross/budget ratio (same currency).",
          {"person": "person name or ''", "role": "director|cast|any", "title_words": "title words or ''",
           "year_from": "int or 0", "year_to": "int or 0"}, self.films)
        A("offices", "Terms in office (office name, dates, predecessor, successor) by office-holder name and/or office words.",
          {"person": "office-holder name or ''", "office_words": "words of the office title, or ''"},
          self.offices)
        A("sources", "LA 2028 source records (scoreboards, jury decisions, schedules, news, blogs, emails) about given "
          "events/athletes or containing given words: source, authority tier, publication time (UTC), text.",
          {"event_ids": "list of event ids or []", "athlete_ids": "list of athlete ids or []", "words": "words in the record or ''"},
          self.sources)
        A("search_text", "Keyword search over the text of every document (articles, infoboxes, records). Returns the best "
          "matching passages with their doc ids. Use 1-4 distinctive words; optionally restrict to one doc_id.",
          {"words": "list of words or short phrases", "doc_id": "a doc id or ''"}, self.search_text)
        A("infobox_fields", "Infobox facts of ANY document type (people, films, competitions...) by document-title words, "
          "field name (e.g. director, birth_date, budget) and/or value words.",
          {"title_words": "words of the document title or ''", "field": "field name or ''", "value_words": "value words or ''"},
          self.infobox_fields)
        A("read_document", "Read the text of one document (first 6000 characters).", {"doc_id": "a doc id"}, self.read_document)

    # -----------------------------------------------------------------------
    def find_events(self, sport="", year=0, season="", event_words=""):
        calls: list = []
        p = {"sport_key": norm(sport), "year": as_int(year), "season": season_of(season),
             "name_like": like(event_words), "max_rows": 200}
        out = self.q("q_find_events", p, calls)
        rows, matched = rows_of(out, "events"), val_of(out, "matched", 0)
        note = ""
        words = [w for w in norm(event_words).split() if w != "s"]
        if not rows and words:
            # exact phrase absent (word order, a dropped "'s", a word the corpus does not use):
            # try the most distinctive words one by one and keep the events matching the MOST words
            distinct = sorted({w for w in words if w not in _GENERIC_EVENT_WORDS} or set(words), key=lambda w: (-len(w), w))
            best: dict[str, dict] = {}
            for pivot in distinct[:3]:
                o = self.q("q_find_events", {**p, "name_like": f"% {pivot} %", "max_rows": 3000}, calls)
                for r in rows_of(o, "events"):
                    best[r["id"]] = r
                if best and all(any(w in r["event_key"].split() for r in best.values()) for w in distinct[:1]):
                    pass
            if best:
                score = {i: sum(1 for w in words if w in r["event_key"].split()) for i, r in best.items()}
                top = max(score.values())
                rows = [r for i, r in best.items() if score[i] == top]
                matched = len(rows)
                note = (f"(no exact match for {event_words!r}; closest events contain {top} of the "
                        f"{len(words)} words)\n")
        if not rows and p["sport_key"]:
            # retry without the sport filter: the model may have used another name for the sport
            out = self.q("q_find_events", {**p, "sport_key": ""}, calls)
            rows, matched = rows_of(out, "events"), val_of(out, "matched", 0)
            note = f"(no match with sport={sport!r}; showing matches in any sport)\n" if rows else ""
        for r in rows:
            self.event_keys[r["id"]] = (norm(r["sport"]), r["series_key"], r["season"])
        rows.sort(key=lambda r: (r["year"], r["sport"], r["event_name"], r["id"]))
        rows = rows[:200]
        lines = [f"{r['id']}: {r['sport']} {r['year']} {r['season'][0] if r['season'] else ''} - {r['event_name']} | "
                 f"nations={num(r['nations'])} competitors={num(r['competitors'])}"
                 f"{' [LA2028 fictional]' if r['synthetic'] else ''}" for r in rows]
        head = f"{matched} event(s) matched" + (f", first {len(rows)} shown" if matched > len(rows) else ", all shown")
        # superlatives are computed here, not by the model
        ext = []
        for fld in ("nations", "competitors"):
            vals = [r for r in rows if r[fld] not in (-1, None)]
            if len(vals) > 1:
                hi, lo = max(r[fld] for r in vals), min(r[fld] for r in vals)
                ext.append(f"most {fld}: {hi} ({'; '.join(r['event_name'] + ' ' + str(r['year']) for r in vals if r[fld] == hi)}) | "
                           f"fewest {fld}: {lo} ({'; '.join(r['event_name'] + ' ' + str(r['year']) for r in vals if r[fld] == lo)})"
                           + (f" [{len(rows) - len(vals)} event(s) have no {fld} recorded]" if len(vals) < len(rows) else ""))
        return ToolResult(note + head + (":\n" + "\n".join(lines) if lines else "") + ("\nCOMPUTED: " + "\nCOMPUTED: ".join(ext) if ext else ""),
                          [r["id"] for r in rows], calls)

    def event_details(self, event_ids=None):
        calls: list = []
        asked = as_list(event_ids)
        ids, rest = asked[:12], asked[12:]
        rows = rows_of(self.q("q_event_details", {"ids": ids}, calls), "events")
        rows.sort(key=lambda r: r["id"])
        blocks = []
        for r in rows:
            meds = sorted(r.get("medals") or [], key=lambda m: ({"gold": 0, "silver": 1, "bronze": 2}.get(m["medal"], 3), m["slot"], m["pos"], m["athlete"]))
            nm = sorted(r.get("nation_medals") or [], key=lambda m: ({"gold": 0, "silver": 1, "bronze": 2}.get(m["medal"], 3), m["slot"]))
            pl = sorted(r.get("placings") or [], key=lambda p: (p["rnk"] if p["rnk"] >= 0 else 999, p["athlete"]))
            med_txt = "; ".join(f"{m['medal']}({m['slot']}): {m['athlete']} [{m['noc']}]" for m in meds) or "none recorded"
            nat_txt = ", ".join(f"{m['medal']}:{m['noc']}" for m in nm) or "none"
            pl_txt = "; ".join(f"{p['rank_text']} {p['athlete']} {p['noc']}" for p in pl[:12])
            blocks.append(f"{r['id']}: {r['title']}\n  venue={r['venue'] or 'unknown'} date={r['date_raw'] or 'unknown'} "
                          f"competitors={num(r['competitors'])} nations={num(r['nations'])} win_value={r['win_value'] or '-'}"
                          f"{' [LA 2028 fictional]' if r['synthetic'] else ''}\n  medallists: {med_txt}\n  nation medals: {nat_txt}"
                          + (f"\n  results table: {pl_txt}{' ...' if len(pl) > 12 else ''}" if pl else ""))
        missing = [i for i in ids if i not in {r['id'] for r in rows}]
        txt = "\n".join(blocks) + (f"\nnot found: {missing}" if missing else "") + \
            (f"\nNOT SHOWN (limit 12 per call) - call event_details again for: {rest}" if rest else "")
        return ToolResult(txt or "no such events", [r["id"] for r in rows], calls)

    def medal_table(self, sport="", year=0, season="", medal="gold"):
        calls: list = []
        medal = str(medal or "").lower()
        medal = medal if medal in ("gold", "silver", "bronze") else ""
        out = self.q("q_medal_table", {"sport_key": norm(sport), "year": as_int(year), "season": season_of(season), "medal": medal}, calls)
        counts = val_of(out, "medals_by_nation", {}) or {}
        evs = val_of(out, "events_by_nation", {}) or {}
        scanned = sorted(val_of(out, "events_scanned", []) or [])
        if not scanned:
            return ToolResult(f"no events found for sport={sport!r} year={year} season={season!r} (check the sport name with find_events)", [], calls)
        ranking = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
        top = ranking[0][1] if ranking else 0
        leaders = [n for n, c in ranking if c == top]
        lines = [f"{n}: {c} ({', '.join(sorted(evs.get(n, [])))})" for n, c in ranking]
        docs = sorted({d for n, _ in ranking for d in evs.get(n, [])})
        return ToolResult(f"{len(scanned)} {sport} events scanned at {year}; {medal or 'all'} medals by nation "
                          f"(highest first; ties share a rank). Leader(s): {', '.join(leaders) or 'none'} with {top}. "
                          f"Distinct nations with at least one: {len(ranking)}.\n" + "\n".join(lines), docs, calls)

    def event_series(self, event_id=""):
        calls: list = []
        key = self.event_keys.get(str(event_id))
        if key is None:      # id came from another tool: read the event to get its name/sport
            ev = rows_of(self.q("q_event_details", {"ids": [str(event_id)]}, calls), "events")
            if not ev:
                return ToolResult(f"no event with id {event_id!r}", [], calls)
            key = (norm(ev[0]["sport"]), ev[0]["series_key"], ev[0]["season"])
            self.event_keys[str(event_id)] = key
        sport_key, skey, season = key
        rows = rows_of(self.q("q_event_series", {"sport_key": sport_key, "series_key": skey, "season": season}, calls), "series")
        rows.sort(key=lambda r: (r["year"], r["id"]))
        with_n = [r for r in rows if r["nations"] not in (-1, None)]
        mx = max((r["nations"] for r in with_n), default=None)
        mn = min((r["nations"] for r in with_n), default=None)
        lines = [f"{r['year']}: nations={num(r['nations'])} competitors={num(r['competitors'])} gold={', '.join(sorted(r.get('gold') or [])) or 'not recorded'}"
                 f" [{', '.join(sorted(r.get('gold_noc') or []))}] (doc {r['id']})" for r in rows]
        summ = (f"{rows[0]['event_name'] if rows else event_id} in {rows[0]['sport'] if rows else ''}: {len(rows)} edition(s) in the corpus: "
                f"{', '.join(str(r['year']) for r in rows)}.\n" + "\n".join(lines))
        if with_n:
            summ += (f"\nMost nations: {mx} in {', '.join(str(r['year']) for r in with_n if r['nations'] == mx)}; "
                     f"fewest: {mn} in {', '.join(str(r['year']) for r in with_n if r['nations'] == mn)}.")
        return ToolResult(summ, [r["id"] for r in rows], calls)

    def find_athletes(self, name=""):
        calls: list = []
        rows = rows_of(self.q("q_find_athletes", {"name_like": like(name), "max_rows": 15}, calls), "athletes")
        rows.sort(key=lambda r: (-r["n_medals"], r["id"]))
        txt = "\n".join(f"{r['id']}: {r['name']} (medals recorded: {r['n_medals']})" for r in rows)
        return ToolResult(f"{len(rows)} athlete(s):\n{txt}" if rows else f"no athlete name contains {name!r}", [], calls)

    def athlete_record(self, athlete_ids=None):
        calls: list = []
        ids = as_list(athlete_ids)[:5]
        rows = rows_of(self.q("q_athlete_record", {"ids": ids}, calls), "athletes")
        blocks, docs = [], set()
        for r in sorted(rows, key=lambda r: r["id"]):
            meds = sorted(r.get("medals") or [], key=lambda m: (m["yr"], m["sport"], m["event_name"]))
            pls = sorted(r.get("placings") or [], key=lambda p: (p["yr"], p["event_name"]))
            docs.update(m["event_id"] for m in meds)
            docs.update(p["event_id"] for p in pls)
            blocks.append(f"{r['name']} ({r['id']}): {len(meds)} medal(s)\n" +
                          "\n".join(f"  {m['yr']} {m['season']} {m['sport']} - {m['event_name']}: {m['medal']} [{m['noc']}]"
                                    f"{' (team)' if m['team_size'] > 1 else ''} (doc {m['event_id']})" for m in meds) +
                          ("\n  placings: " + "; ".join(f"{p['yr']} {p['event_name']}: {p['rank_text']} (doc {p['event_id']})" for p in pls) if pls else ""))
        return ToolResult("\n".join(blocks) or "no such athletes", sorted(docs), calls)

    def repeat_winners(self, sport="", medal="gold", min_times=2):
        calls: list = []
        out = self.q("q_repeat_winners", {"sport_key": norm(sport), "medal": (str(medal or "gold").lower()),
                                          "min_times": max(2, as_int(min_times) or 2)}, calls)
        years, docs, labels = (val_of(out, "years", {}) or {}), (val_of(out, "docs", {}) or {}), (val_of(out, "labels", {}) or {})
        lines, all_docs = [], set()
        for k in sorted(years, key=lambda k: labels.get(k, k)):
            ath, sp, ev = (labels.get(k, k).split(" || ") + ["", "", ""])[:3]
            ys = sorted(years[k])
            ds = sorted(docs.get(k, []))
            all_docs.update(ds)
            lines.append(f"{ath} | {sp} | {ev} | {medal} in {', '.join(map(str, ys))} (docs {', '.join(ds)})")
        return ToolResult(f"{len(lines)} athlete-event pair(s) with {medal} at {max(2, as_int(min_times) or 2)}+ Games"
                          f"{' in ' + sport if sport else ''}:\n" + "\n".join(lines), sorted(all_docs), calls)

    def adjacent_games(self, year=0, season="Summer"):
        calls: list = []
        out = self.q("q_adjacent_games", {"year": as_int(year), "season": season_of(season) or "Summer"}, calls)
        prev, nxt = val_of(out, "previous_year"), val_of(out, "next_year")
        allys = sorted(val_of(out, "all_years", []) or [])
        prev = prev if isinstance(prev, int) and prev in allys else None
        nxt = nxt if isinstance(nxt, int) and nxt in allys else None
        return ToolResult(f"{season_of(season) or 'Summer'} Games in the corpus: {allys}. Immediately before {year}: "
                          f"{prev or 'none in corpus'}; immediately after {year}: {nxt or 'none in corpus'}.", [], calls)

    def films(self, person="", role="any", title_words="", year_from=0, year_to=0):
        calls: list = []
        role = role if role in ("director", "cast", "any") else "any"
        rows = rows_of(self.q("q_films", {"person_like": like(person), "role": role, "title_like": like(title_words),
                                          "year_from": as_int(year_from), "year_to": as_int(year_to)}, calls), "films")
        rows.sort(key=lambda r: (r["year"], r["title"], r["id"]))
        lines = []
        for r in rows[:40]:
            ratio = r.get("gross_to_budget")
            ratio_txt = f"{ratio:.2f}" if isinstance(ratio, (int, float)) and ratio > 0 else "n/a (missing or different currencies)"
            lines.append(f"{r['id']}: {r['title']} ({r['year']}) director(s)={', '.join(sorted(r.get('directors') or [])) or '?'} "
                         f"budget={r['budget_raw'] or 'not recorded'} gross={r['gross_raw'] or 'not recorded'} gross/budget={ratio_txt}")
        return ToolResult(f"{len(rows)} film(s) that have a document in the corpus:\n" + "\n".join(lines) if rows else
                          "no film with its own article matched", [r["id"] for r in rows[:40]], calls)

    def offices(self, person="", office_words=""):
        calls: list = []
        rows = rows_of(self.q("q_offices", {"person_like": like(person), "office_like": like(office_words)}, calls), "tenures")
        rows.sort(key=lambda r: (r["doc_id"], r["position"]))
        lines = [f"{', '.join(sorted(r.get('holder') or []))}: {r['office'] or '(office not named)'} | {r['term_start'] or '?'} - "
                 f"{r['term_end'] or 'present/unknown'} | predecessor: {r['predecessor_raw'] or 'none recorded'} | "
                 f"successor: {r['successor_raw'] or 'none recorded'} (doc {r['doc_id']})" for r in rows[:30]]
        return ToolResult(f"{len(rows)} term(s) in office:\n" + "\n".join(lines) if rows else "no matching term in office",
                          sorted({r['doc_id'] for r in rows[:30]}), calls)

    def sources(self, event_ids=None, athlete_ids=None, words=""):
        calls: list = []
        rows = rows_of(self.q("q_sources", {"event_ids": as_list(event_ids), "athlete_ids": as_list(athlete_ids),
                                            "text_like": like(words) if str(words or "").strip() else "%"}, calls), "sources")
        rows.sort(key=lambda r: (str(r["published_utc"]), r["id"]))
        lines = [f"{r['id']} | published {r['published_utc']} UTC ({r['published_raw']}) | source: {r['source_label']} | "
                 f"authority: {r['authority']}\n    {r['body']}" for r in rows]
        return ToolResult(f"{len(rows)} source record(s), oldest first:\n" + "\n".join(lines) if rows else "no source records matched",
                          [r["id"] for r in rows], calls)

    def search_text(self, words=None, doc_id=""):
        calls: list = []
        pats = sorted({like(w) for w in as_list(words) if norm(w)})[:6]
        if not pats:
            return ToolResult("give 1-4 words to search for", [], calls)
        rows = rows_of(self.q("q_search_text", {"patterns": pats, "doc_id": str(doc_id or ""), "k": 6}, calls), "chunks")
        rows.sort(key=lambda r: (-r["score"], r["id"]))
        lines = [f"[doc {r['doc_id']}] {r['title']} (matched {r['score']}/{len(pats)} terms)\n    {r['text'][:900].replace(chr(10), ' ')}" for r in rows]
        return ToolResult(f"{len(rows)} passage(s):\n" + "\n".join(lines) if rows else "no passage contains those words",
                          sorted({r['doc_id'] for r in rows}), calls)

    def infobox_fields(self, title_words="", field="", value_words=""):
        calls: list = []
        out = self.q("q_infobox_fields", {"title_like": like(title_words), "fname_like": (str(field).strip().lower() or "%"),
                                          "value_like": like(value_words), "max_rows": 40}, calls)
        rows, matched = rows_of(out, "fields"), val_of(out, "matched", 0)
        rows.sort(key=lambda r: r["id"])
        lines = [f"[doc {r['doc_id']}] {r['title']} ({r['kind']}): {r['fname']} = {r['fvalue']}" for r in rows]
        return ToolResult(f"{matched} fact(s) matched" + (f", first {len(rows)} shown" if matched > len(rows) else "") +
                          (":\n" + "\n".join(lines) if lines else ""), sorted({r['doc_id'] for r in rows}), calls)

    def read_document(self, doc_id=""):
        calls: list = []
        rows = rows_of(self.q("q_read_document", {"doc_id": str(doc_id)}, calls), "documents")
        if not rows:
            return ToolResult(f"no document {doc_id!r}", [], calls)
        r = rows[0]
        return ToolResult(f"[doc {r['id']}] {r['title']}\n{r['text'][:6000]}", [r["id"]], calls)
