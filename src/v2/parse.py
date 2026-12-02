"""Round 2 corpus parser: corpus.jsonl -> vertex/edge tables for TigerGraph.

Pure Python, no network. Deterministic: same corpus in, byte-identical files out.
Everything here reads CORPUS text only (titles, infobox fields, source-record
headers). Nothing reads question text (rule 4).

    python -m src.v2.parse --corpus corpus.jsonl --out data/v2
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone

from ..ingest.normalize import norm, to_int

# '{Sport} at the {Year} {Season} Olympics – {Event}'  (corpus titles, not questions)
TITLE_RE = re.compile(r"^(?P<sport>.+?)\s+at\s+the\s+(?P<year>\d{4})\s+(?P<season>Summer|Winter)\s+"
                      r"Olympics\s*[–—−-]\s*(?P<event>.+)$")
MEDALS = ("gold", "silver", "bronze")
SYN_NOTICE = "[Synthetic document"
MULTI_EDGE = {"MEDAL", "NATION_MEDAL"}          # edge types with DISCRIMINATOR(slot)


# ---------------------------------------------------------------------------
# infobox + names
# ---------------------------------------------------------------------------
def parse_infobox(text: str) -> tuple[str | None, dict[str, str]]:
    lines = text.split("\n")
    if not lines or not lines[0].startswith("[Infobox"):
        return None, {}
    kind = lines[0][len("[Infobox"):].strip(" ]").lower()
    fields: dict[str, str] = {}
    for line in lines[1:]:
        if not line.startswith("  "):
            break
        s = line.strip()
        if ":" in s:
            k, v = s.split(":", 1)
            fields[k.strip()] = v.strip()
    return kind, fields


_BOUNDARY = re.compile(r"(?<=[a-zß-ÿ.)])(?=[A-ZÀ-Þ])")
# Name particles that are glued to the next capital inside ONE name (McX, DeX, LeX, MacX, DiX, LaX, O'X …)
_PREFIXES = {"mc", "mac", "de", "le", "la", "di", "da", "du", "van", "von", "o'", "d'", "fitz"}


def split_people(v: str | None) -> list[str]:
    """Infobox multi-person fields lost their separators:
    'Rudolf DombiRoland Kökény' -> ['Rudolf Dombi', 'Roland Kökény'].

    Split at lower->Upper boundaries, then repair cuts that fell INSIDE a name:
    a piece that is a name particle (Mc, De, Le …) re-joins the NEXT piece
    ('Le'+'Bron James' -> 'LeBron James'); any other piece without a space
    re-joins the PREVIOUS one ('Ryan Mc'+'Laughlin' handled by the particle
    rule on 'Mc' at the end of the previous piece).
    """
    if not v:
        return []
    v = re.sub(r"\[\d+\]", "", v).strip()
    # explicit separators first: 'Jeremy Irons, Geneviève Bujold'; keep 'King, Jr.' together
    parts: list[str] = []
    for c in re.split(r"\s*[,;]\s*", v):
        if parts and re.fullmatch(r"(?i)(jr|sr|ii|iii|iv)\.?", c.strip()):
            parts[-1] += ", " + c.strip()
        elif c.strip():
            parts.append(c.strip())
    if len(parts) > 1:
        return [n for c in parts for n in split_people(c)]
    pieces = [p for p in _BOUNDARY.sub("\x00", v).split("\x00") if p.strip()]
    out: list[str] = []
    carry = ""
    for p in pieces:
        p = carry + p
        carry = ""
        last_word = p.split()[-1].lower() if p.split() else ""
        if last_word in _PREFIXES:          # 'Ryan Mc' | 'Laughlin' ; 'Le' | 'Bron James'
            carry = p
            continue
        if out and " " not in p.strip():    # stray fragment -> belongs to previous name
            out[-1] = out[-1] + p
            continue
        out.append(p.strip())
    if carry:
        out.append(carry.strip())
    return [re.sub(r"\s+", " ", x).strip() for x in out if x.strip()]


def office_label(f: dict[str, str], n: str) -> str:
    """The office a numbered infobox term refers to. Wikipedia officeholder boxes name it
    in different keys: officeN, orderN ('<ordinal> <office title>'), jr/srN + stateN
    ('United States Senator' + 'Maine'), state_houseN / state_senateN (+ districtN)."""
    if f.get(f"office{n}"):
        return f[f"office{n}"]
    if f.get(f"order{n}"):
        return f[f"order{n}"]
    if f.get(f"jr/sr{n}"):
        st = f.get(f"state{n}", "")
        return f"{f[f'jr/sr{n}']} from {st}".strip() if st else f[f"jr/sr{n}"]
    if f.get(f"state_house{n}"):
        return f"Member of the {f[f'state_house{n}']} House of Representatives"
    if f.get(f"state_senate{n}"):
        return f"Member of the {f[f'state_senate{n}']} Senate"
    if f.get(f"constituency{n}"):
        return f"Member for {f[f'constituency{n}']}"
    return ""


def office_key(label: str) -> str:
    """'<ordinal> <office title>' -> '<office title>' normalised (ordinal dropped) for matching across people."""
    return norm(re.sub(r"^\s*\d+(st|nd|rd|th)\s+", "", label or ""))


def pad(s: str) -> str:
    """Normalised key padded with spaces, so LIKE '% men s %' can never match inside ' women s '."""
    return f" {norm(s)} "


# Words that some editions add to an event's name without changing the event:
# e.g. "<gender> <sport> <class> category" in one edition is the same event as "<gender> <class>" in another.
_SERIES_FILLER = {"category", "event", "competition", "contest", "tournament"}


def series_key(event_name: str, sport: str) -> str:
    """Key that identifies the same event across Games: the normalised event name without
    the sport's own name and filler words. General rule, applied to every event."""
    drop = set(norm(sport).split()) | _SERIES_FILLER
    toks = [t for t in norm(event_name).split() if t not in drop]
    return f" {' '.join(toks)} " if toks else pad(event_name)


def person_key(name: str) -> str:
    return norm(re.sub(r"\([^)]*\)", " ", name))


def clean_name(name: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"\([^)]*\)", " ", name)).strip()


# ---------------------------------------------------------------------------
# money (films)
# ---------------------------------------------------------------------------
_CURRENCIES = [("US$", "USD"), ("A$", "AUD"), ("C$", "CAD"), ("HK$", "HKD"), ("NT$", "TWD"),
               ("$", "USD"), ("£", "GBP"), ("€", "EUR"), ("₹", "INR"), ("¥", "JPY"),
               ("Rs.", "INR"), ("Rs", "INR"), ("INR", "INR"), ("CN¥", "CNY")]
_MULT = {"thousand": 1e3, "million": 1e6, "billion": 1e9, "crore": 1e7, "lakh": 1e5}


def parse_money(raw: str | None) -> dict:
    """'$15–20 million' -> {low:15e6, high:20e6, currency:'USD'}; '50.9 crore' -> INR.
    Only the FIRST amount expression is used; the raw string is always kept."""
    out = {"raw": raw or "", "low": -1.0, "high": -1.0, "currency": ""}
    if not raw:
        return out
    s = re.sub(r"\[\d+\]", "", raw).replace(",", "")
    cur = ""
    for sym, code in _CURRENCIES:
        if sym in s:
            cur = code
            break
    m = re.search(r"(\d+(?:\.\d+)?)\s*(?:[–—−-]|to)?\s*(\d+(?:\.\d+)?)?\s*(thousand|million|billion|crore|lakh)?", s, re.I)
    if not m:
        return out
    mult_word = (m.group(3) or "").lower()
    if mult_word in ("crore", "lakh") and not cur:
        cur = "INR"
    mult = _MULT.get(mult_word, 1.0)
    lo = float(m.group(1)) * mult
    hi = float(m.group(2)) * mult if m.group(2) else lo
    out.update(low=lo, high=hi, currency=cur or "UNKNOWN")
    return out


# ---------------------------------------------------------------------------
# source records
# ---------------------------------------------------------------------------
_OFFICIAL = ("signed", "jury", "certified", "certificate", "binding", "official", "federation",
             "director", "inspector", "transfer notice")
_UNVERIFIED = ("blog", "fan ", "fan account", "social media", "tourism", "aggregator", "roundup",
               "newsletter", "notebook", "voice note", "spectator", "legacy", "bulletin", "memo",
               "delegation media")


def authority_of(label: str) -> str:
    """Tier from the record's own 'Source:' label (corpus metadata, documented in DESIGN-V2.md).
    'official' wins over 'unverified' keywords if both appear (e.g. 'signed' memo)."""
    l = label.lower()
    if any(k in l for k in _OFFICIAL):
        return "official"
    if any(k in l for k in _UNVERIFIED):
        return "unverified"
    return "operational"


_PUB = re.compile(r"^Published:\s*(\d{4}-\d{2}-\d{2})\s+(\d{1,2}:\d{2})\s*\S*\s*\(UTC\s*([+\-−])\s*(\d{1,2}):(\d{2})\)", re.M)


def parse_published(text: str) -> tuple[str, str]:
    """-> (UTC 'YYYY-MM-DD HH:MM:SS', raw line)."""
    raw = (re.search(r"^Published:\s*(.+)$", text, re.M) or [None, ""])[1] if re.search(r"^Published:", text, re.M) else ""
    m = _PUB.search(text)
    if not m:
        return "", raw
    d, t, sign, hh, mm = m.groups()
    off = timedelta(hours=int(hh), minutes=int(mm)) * (-1 if sign in "-−" else 1)
    local = datetime.strptime(f"{d} {t}", "%Y-%m-%d %H:%M").replace(tzinfo=timezone(off))
    return local.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"), raw


def source_body(text: str) -> str:
    lines = [l for l in text.split("\n") if l.strip() and not l.startswith(SYN_NOTICE)
             and not l.startswith("Source:") and not l.startswith("Published:")]
    return " ".join(l.strip() for l in lines)


# ---------------------------------------------------------------------------
# results tables  'Rank | Athlete | Nation'
# ---------------------------------------------------------------------------
def parse_results_table(text: str) -> list[dict]:
    rows, header, on = [], None, False
    for line in text.split("\n"):
        if "|" in line and line.strip().lower().startswith("rank"):
            header = [h.strip().lower() for h in line.split("|")]
            on = True
            continue
        if on:
            if "|" not in line:
                if line.strip() == "":
                    on = False
                continue
            cells = [c.strip() for c in line.split("|")]
            if len(cells) != len(header):
                continue
            r = dict(zip(header, cells))
            rows.append({"rank_text": r.get("rank", ""), "rank": to_int(r.get("rank")) or -1,
                         "athlete": r.get("athlete") or r.get("name") or "",
                         "noc": (r.get("nation") or r.get("noc") or "").strip()})
    return [r for r in rows if r["athlete"]]


def chunk_text(text: str, target: int = 1200) -> list[str]:
    blocks = [b.strip() for b in text.split("\n\n") if b.strip() and not b.startswith(SYN_NOTICE)]
    chunks, buf = [], ""
    for b in blocks:
        if buf and len(buf) + len(b) + 2 > target:
            chunks.append(buf)
            buf = ""
        buf = f"{buf}\n\n{b}" if buf else b
    if buf:
        chunks.append(buf)
    return chunks


# ---------------------------------------------------------------------------
def build(corpus: str) -> tuple[dict[str, list[dict]], dict]:
    docs = [json.loads(l) for l in open(corpus, encoding="utf-8") if l.strip()]
    V: dict[str, dict[str, dict]] = defaultdict(dict)      # vertex type -> id -> attrs
    E: dict[str, list[dict]] = defaultdict(list)            # edge type -> rows
    issues: Counter = Counter()

    def athlete(name: str) -> str:
        k = person_key(name)
        V["Athlete"].setdefault(k, {"name": clean_name(name), "name_key": pad(k)})
        return k

    def person(name: str) -> str:
        k = person_key(name)
        V["Person"].setdefault(k, {"name": clean_name(name), "name_key": pad(k)})
        return k

    for d in docs:
        did, title, text = d["doc_id"], d["title"], d["text"]
        kind, f = parse_infobox(text)
        is_source = did.startswith("SYN-") and not text.startswith("[Infobox")
        V["Document"][did] = {"title": title, "title_key": pad(title), "kind": "source_record" if is_source else (kind or "none"),
                              "synthetic": bool(d.get("synthetic")), "url": d.get("url") or "",
                              "text": text}
        for i, c in enumerate(chunk_text(text)):
            cid = f"{did}#{i}"
            V["Chunk"][cid] = {"doc_id": did, "title": title, "text": f"[{title}]\n{c}", "text_key": pad(c + " " + title)}
            E["HAS_CHUNK"].append({"from": did, "to": cid})

        for key, val in f.items():
            if not val:
                continue
            fid = f"{did}#{key}"
            V["InfoField"][fid] = {"doc_id": did, "title": title, "kind": kind or "", "fname": key, "fvalue": val,
                                   "fvalue_key": pad(val), "title_key": pad(title)}
            E["HAS_FIELD"].append({"from": did, "to": fid})

        # ---------------- Olympic events ----------------
        if kind == "olympic event":
            m = TITLE_RE.match(title)
            if not m:
                issues["event_title_unparsed"] += 1
                continue
            year, season, sport = int(m["year"]), m["season"], m["sport"].strip()
            gid = f"{year}_{season}"
            V["Games"][gid] = {"year": year, "season": season}
            V["Sport"].setdefault(norm(sport), {"name": sport})
            venue = f.get("venue") or f.get("venues") or ""
            ev_name = (f.get("event") or m["event"]).strip()
            V["Event"][did] = {"title": title, "event_name": ev_name, "event_key": pad(ev_name), "sport_key": norm(sport),
                               "series_key": series_key(ev_name, sport),
                               "sport": sport, "games_id": gid, "year": year, "season": season,
                               "venue": venue, "date_raw": f.get("date") or f.get("dates") or "",
                               "competitors": to_int(f.get("competitors")) if f.get("competitors") else -1,
                               "nations": to_int(f.get("nations")) if f.get("nations") else -1,
                               "teams": to_int(f.get("teams")) if f.get("teams") else -1,
                               "win_value": f.get("win_value", ""), "synthetic": bool(d.get("synthetic"))}
            E["IN_GAMES"].append({"from": did, "to": gid})
            E["IN_SPORT"].append({"from": did, "to": norm(sport)})
            if venue:
                V["Venue"].setdefault(norm(venue), {"name": venue})
                E["HELD_AT"].append({"from": did, "to": norm(venue)})
            for medal in MEDALS:
                for suf in ("", "2"):
                    names = f.get(f"{medal}{suf}")
                    noc = (f.get(f"{medal}NOC{suf}") or f.get(f"{medal}{suf}NOC") or "").strip()
                    if not names and not noc:
                        continue
                    slot = f"{medal}{suf or '1'}"
                    if noc:
                        V["Nation"].setdefault(noc, {})
                        E["NATION_MEDAL"].append({"from": noc, "to": did, "medal": medal, "slot": slot})
                    people = split_people(names)
                    for rank, nm in enumerate(people, 1):
                        a = athlete(nm)
                        E["MEDAL"].append({"from": a, "to": did, "medal": medal, "slot": slot,
                                           "noc": noc, "team_size": len(people), "rank": rank})
                        if noc:
                            E["REPRESENTS"].append({"from": a, "to": noc})
            for r in parse_results_table(text):
                a = athlete(r["athlete"])
                E["PLACED"].append({"from": a, "to": did, "rank": r["rank"], "rank_text": r["rank_text"], "noc": r["noc"]})
                if r["noc"]:
                    V["Nation"].setdefault(r["noc"], {})

        # ---------------- films ----------------
        elif kind == "film":
            y = re.search(r"\b(1[89]\d{2}|20\d{2})\b", f.get("released", ""))
            b, g = parse_money(f.get("budget")), parse_money(f.get("gross"))
            ftitle = f.get("name") or re.sub(r"\s*\((?:\d{4} )?(?:[A-Za-z]+ )?film\)$", "", title)
            V["Film"][did] = {"title": ftitle, "title_key": pad(ftitle), "year": int(y[1]) if y else -1,
                              "released": f.get("released", ""),
                              "budget_raw": b["raw"], "budget_low": b["low"], "budget_high": b["high"], "budget_currency": b["currency"],
                              "gross_raw": g["raw"], "gross_low": g["low"], "gross_high": g["high"], "gross_currency": g["currency"]}
            for nm in split_people(f.get("director")):
                E["DIRECTED"].append({"from": person(nm), "to": did})
            for nm in split_people(f.get("starring")):
                E["STARRED_IN"].append({"from": person(nm), "to": did})

        # ---------------- officeholders ----------------
        elif kind == "officeholder":
            holder = person(f.get("name") or title)
            nums = sorted({int(k[len("term_start"):]) for k in f if re.fullmatch(r"term_start\d+", k)})
            seq = ([""] if any(k in f for k in ("office", "order", "term_start", "predecessor", "successor")) else []) + [str(n) for n in nums]
            office = ""
            for n in seq:
                named = office_label(f, n)
                office = named or office      # a term that names no office continues the previous one
                tid = f"{did}#{n or 0}"
                V["Tenure"][tid] = {"doc_id": did, "office": office, "office_key": office_key(office),
                                    "position": int(n or 0),
                                    "term_start": f.get(f"term_start{n}", ""), "term_end": f.get(f"term_end{n}", ""),
                                    "predecessor_raw": f.get(f"predecessor{n}", ""), "successor_raw": f.get(f"successor{n}", "")}
                E["HELD_OFFICE"].append({"from": holder, "to": tid})
                for nm in split_people(f.get(f"predecessor{n}")):
                    E["PRECEDED_BY"].append({"from": tid, "to": person(nm), "note": nm})
                for nm in split_people(f.get(f"successor{n}")):
                    E["SUCCEEDED_BY"].append({"from": tid, "to": person(nm), "note": nm})

        # ---------------- LA 2028 source records ----------------
        if is_source:
            label = (re.search(r"^Source:\s*(.+)$", text, re.M) or [None, ""])[1] if re.search(r"^Source:", text, re.M) else ""
            utc, raw = parse_published(text)
            if not label or not utc:
                issues["source_header_unparsed"] += 1
            V["Source"][did] = {"title": title, "body_key": pad(source_body(text) + " " + title), "source_label": label, "authority": authority_of(label),
                                "published_utc": utc, "published_raw": raw, "body": source_body(text)}

    # ---- link sources to things already in the graph (names found in the record body) ----
    la_events = {k: v for k, v in V["Event"].items() if v["year"] == 2028}
    la_athletes = {e["from"] for e in E["MEDAL"] + E["PLACED"] if e["to"] in la_events}
    for sid, s in V["Source"].items():
        body = " " + strip_for_match(s["body"]) + " "
        for eid, ev in la_events.items():
            if f" {strip_for_match(ev['event_name'])} " in body:
                E["ABOUT_EVENT"].append({"from": sid, "to": eid})
        for ak in la_athletes:
            # full name only: fictional athletes share surnames, so a surname alone is not evidence
            nm = strip_for_match(V["Athlete"][ak]["name"])
            if len(nm.split()) >= 2 and f" {nm} " in body:
                E["ABOUT_ATHLETE"].append({"from": sid, "to": ak})
        for vk, vv in V["Venue"].items():
            if len(vv["name"]) > 4 and f" {strip_for_match(vv['name'])} " in body:
                E["ABOUT_VENUE"].append({"from": sid, "to": vk})

    for k in V["Nation"]:
        V["Nation"][k] = {"noc": k}

    # A name that normalises to nothing ('—', '(vacant)', '') is a placeholder, not an entity.
    for vt in list(V):
        if "" in V[vt]:
            del V[vt][""]
            issues[f"skipped_empty_{vt}"] += 1
    for et in list(E):
        keep = [r for r in E[et] if str(r["from"]).strip() and str(r["to"]).strip()]
        if len(keep) != len(E[et]):
            issues[f"skipped_placeholder_{et}"] += len(E[et]) - len(keep)
        E[et] = keep

    # TigerGraph keeps ONE edge per (type, from, to) unless the type has a DISCRIMINATOR.
    # MEDAL / NATION_MEDAL are discriminated by `slot`; every other type is de-duplicated
    # here so that the expected counts equal what TigerGraph will report after loading.
    for et, rows in E.items():
        keyf = (lambda r: (r["from"], r["to"], r["slot"])) if et in MULTI_EDGE else (lambda r: (r["from"], r["to"]))
        seen, uniq = set(), []
        for r in rows:
            k = keyf(r)
            if k in seen:
                issues[f"duplicate_{et}"] += 1
                continue
            seen.add(k)
            uniq.append(r)
        E[et] = uniq
    stats = {"documents": len(docs), "issues": dict(issues),
             "vertices": {k: len(v) for k, v in sorted(V.items())},
             "edges": {k: len(v) for k, v in sorted(E.items())}}
    tables = {f"v_{k}": [{"id": i, **a} for i, a in sorted(v.items())] for k, v in V.items()}
    tables.update({f"e_{k}": v for k, v in E.items()})
    return tables, stats


def strip_for_match(s: str) -> str:
    """Lowercase, accents/punctuation removed, 'women's' kept distinct from 'men's'."""
    return norm(s)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--out", default="data/v2")
    a = ap.parse_args()
    tables, stats = build(a.corpus)
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in sorted(tables.items()):
        with open(out / f"{name}.jsonl", "w", encoding="utf-8", newline="\n") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
    (out / "parse_stats.json").write_text(json.dumps(stats, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(stats, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
