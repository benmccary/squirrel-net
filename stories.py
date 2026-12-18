#!/usr/bin/env python3
"""The Real Squirrels: a daily reality-TV style recap built from what the camera actually saw.

How it works
  1. build_facts()  reads the database and produces a FACT SHEET for one day: who visited, when, for how
                    long, streaks, absences, who overlapped with whom, plus the personality you wrote for
                    each squirrel. Only squirrels you have named appear by name; everything unreviewed is
                    an "unidentified visitor".
  2. a writer turns the fact sheet into an episode recap. The writer may invent feelings, motives and
     quotes, but not visits, squirrels, times or numbers.
  3. the episode is saved (with its "receipts": the plain facts), shown in the web UI's Stories tab, and
     optionally pushed to your phones.

Writers (STORY_PROVIDER):
  template   built-in, no AI, works with zero setup (basic, but proves the plumbing)
  openai     any OpenAI-compatible server, usually a local one: Ollama, llama.cpp server, LM Studio, vLLM.
             Set STORY_URL (e.g. http://host.docker.internal:11434/v1) and STORY_MODEL. Nothing leaves
             your network.
  anthropic  Claude via the Anthropic API. Set STORY_API_KEY. Only the text fact sheet is sent, never photos.

Phone delivery (STORY_NOTIFY): telegram | discord | ntfy | none  (settings are in the README)

Command line (inside the container):
  python3 /app/stories.py facts [--day 2026-11-21]
  python3 /app/stories.py prompt [--day ...]        show exactly what the writer would be sent
  python3 /app/stories.py generate [--day ...]      write and save an episode
  python3 /app/stories.py send [--id N]             push an episode (default: latest) to your phones
  python3 /app/stories.py daily [--force]           generate today's episode and send it
  python3 /app/stories.py schedule                  do `daily` every day at STORY_TIME (default 18:00)
  python3 /app/stories.py list
"""
import argparse
import json
import os
import random
import re
import sys
import time
from datetime import date, datetime, timedelta
from urllib.parse import urlparse

import squirrelid as sq

try:
    from zoneinfo import ZoneInfo
    TZ = ZoneInfo(os.environ.get("TZ") or "UTC")
except Exception:  # unknown zone name or no tz database: fall back to UTC rather than crash
    from datetime import timezone
    TZ = timezone.utc

VISIT_GAP = 300        # seconds of silence that end a visit
ENCOUNTER_GAP = 120    # a squirrel arriving within this long after another left counts as "back to back"
UNKNOWN = "Unidentified visitor"


def cfg():
    e = os.environ.get
    return {
        "provider": (e("STORY_PROVIDER") or "template").lower(),
        "url": e("STORY_URL", ""),
        "model": e("STORY_MODEL", ""),
        "key": e("STORY_API_KEY", ""),
        "show": e("STORY_SHOW_NAME") or "The Real Squirrels of the Backyard",
        "notify": (e("STORY_NOTIFY") or "none").lower(),
        "time": e("STORY_TIME") or "18:00",
    }


def today():
    return datetime.now(TZ).date()


def local(ts):
    return datetime.fromtimestamp(ts, TZ)


def hhmm(ts):
    return local(ts).strftime("%H:%M")


def day_bounds(day):
    start = datetime(day.year, day.month, day.day, tzinfo=TZ)
    end = start + timedelta(days=1)
    return start.timestamp(), end.timestamp()


def daypart(ts):
    h = local(ts).hour
    return ("early morning" if h < 8 else "morning" if h < 12 else "midday" if h < 15
            else "afternoon" if h < 18 else "evening")


def visits(times):
    """[(start, end, frames)] for timestamps; a gap over VISIT_GAP starts a new visit."""
    out = []
    for t in sorted(times):
        if out and t - out[-1][1] <= VISIT_GAP:
            out[-1][1] = t
            out[-1][2] += 1
        else:
            out.append([t, t, 1])
    return [tuple(v) for v in out]


def plural(n, word):
    return f"{n} {word}{'' if n == 1 else 's'}"


# ----------------------------------------------------------------------------- fact sheet
def personas(con):
    return {n: t for n, t in con.execute("SELECT name, text FROM personas") if t and t.strip()}


def build_facts(con, day):
    d0, d1 = day_bounds(day)
    rows = con.execute("SELECT taken, name FROM detections WHERE COALESCE(rejected,0)=0 "
                       "AND taken IS NOT NULL").fetchall()
    persona = personas(con)
    by_name, unlabeled = {}, []
    for t, name in rows:
        (by_name.setdefault(name, []) if name else unlabeled).append(t)

    cast, absent, intervals = [], [], []
    for name, times in sorted(by_name.items()):
        times.sort()
        days_seen = sorted({local(t).date() for t in times})
        today_times = [t for t in times if d0 <= t < d1]
        earlier_days = [x for x in days_seen if x < day]
        if today_times:
            vs = visits(today_times)
            seen = set(days_seen)
            streak, cur = 0, day
            while cur in seen:
                streak, cur = streak + 1, cur - timedelta(days=1)
            life = visits(times)
            per_day = len(life) / len(days_seen)
            parts = [daypart(v[0]) for v in life]
            usual = max(set(parts), key=parts.count) if len(life) >= 3 else None
            minutes = sum(max(v[1] - v[0], 0) for v in vs) / 60
            entry = {
                "name": name,
                "personality": persona.get(name),
                "visits_today": len(vs),
                "frames_today": sum(v[2] for v in vs),
                "first_seen": hhmm(vs[0][0]),
                "last_seen": hhmm(vs[-1][1]),
                "visit_windows": [f"{hhmm(v[0])}-{hhmm(v[1])}" if v[1] - v[0] >= 60 else hhmm(v[0]) for v in vs[:6]],
                "minutes_present": round(minutes, 1),
                "longest_visit_minutes": round(max(v[1] - v[0] for v in vs) / 60, 1),
                "days_in_a_row": streak,
                "first_appearance_ever": not earlier_days,
                "days_away_before_today": None if not earlier_days else max(0, (day - earlier_days[-1]).days - 1),
                "usual_visits_per_day": round(per_day, 1),
                "vs_usual": ("busier than usual" if len(vs) > per_day * 1.5 + 0.01 else
                             "quieter than usual" if len(vs) < per_day * 0.6 else "about usual"),
                "usually_around": usual,
                "lifetime_visits": len(life),
            }
            cast.append({k: v for k, v in entry.items() if v is not None or k == "days_away_before_today"})
            intervals += [(name, v[0], v[1]) for v in vs]
        elif earlier_days:
            gap = (day - earlier_days[-1]).days
            if gap <= 14:
                a = {"name": name, "personality": persona.get(name), "days_since_last_seen": gap,
                     "last_seen_on": earlier_days[-1].isoformat()}
                absent.append({k: v for k, v in a.items() if v is not None})

    cast.sort(key=lambda c: (-c["visits_today"], c["name"]))
    unidentified = None
    utimes = [t for t in unlabeled if d0 <= t < d1]
    if utimes:
        uv = visits(utimes)
        unidentified = {"visits": len(uv), "frames": sum(v[2] for v in uv),
                        "arrival_times": [hhmm(v[0]) for v in uv[:6]]}
        intervals += [(UNKNOWN, v[0], v[1]) for v in uv]

    encounters, per_pair = [], {}
    for i, a in enumerate(intervals):
        for b in intervals[i + 1:]:
            if a[0] == b[0]:
                continue
            x, y = sorted((a, b), key=lambda r: r[1])
            if y[1] <= x[2]:
                kind, gap = "together", 0
            else:
                gap = y[1] - x[2]
                kind = "back_to_back" if gap <= ENCOUNTER_GAP else None
            if kind:
                key = (x[0], y[0])
                per_pair[key] = per_pair.get(key, 0) + 1
                if per_pair[key] <= 3:
                    encounters.append({"kind": kind, "first_squirrel": x[0], "second_squirrel": y[0],
                                       "second_arrived_at": hhmm(y[1]), "gap_seconds": int(gap)})
    encounters.sort(key=lambda e: (e["kind"] != "together", e["gap_seconds"]))
    encounters = encounters[:8]

    total = sum(c["visits_today"] for c in cast) + (unidentified["visits"] if unidentified else 0)
    top = [c["name"] for c in cast if c["visits_today"] == cast[0]["visits_today"]] if cast else []
    facts = {
        "day": day.isoformat(), "weekday": day.strftime("%A"), "timezone": str(TZ),
        "total_visits": total, "cast": cast, "absent_recently": absent,
        "unidentified_visitors": unidentified, "encounters_inferred_from_timestamps": encounters,
        "most_visits_today": top[0] if len(top) == 1 else None,
        "tied_for_most_visits": top if len(top) > 1 else None,
    }
    facts["receipts"] = receipts(facts)
    return facts


def receipts(f):
    """Plain-language list of what really happened, shown under every story."""
    out = []
    for c in f["cast"]:
        bits = [f"{c['name']}: {plural(c['visits_today'], 'visit')} ({', '.join(c['visit_windows'])})"]
        if c["first_appearance_ever"]:
            bits.append("first time ever seen")
        else:
            if c["days_away_before_today"]:
                bits.append(f"back after {plural(c['days_away_before_today'], 'day')} away")
            if c["days_in_a_row"] >= 2:
                bits.append(f"{c['days_in_a_row']} days in a row")
            bits.append(c["vs_usual"])
        out.append("; ".join(bits))
    u = f["unidentified_visitors"]
    if u:
        out.append(f"{UNKNOWN}: {plural(u['visits'], 'visit')} (arrived {', '.join(u['arrival_times'])}); "
                   "not yet identified in the Review tab")
    for e in f["encounters_inferred_from_timestamps"]:
        if e["kind"] == "back_to_back":
            out.append(f"{e['second_squirrel']} arrived {e['gap_seconds']}s after {e['first_squirrel']} "
                       f"left, at {e['second_arrived_at']} (inferred)")
        else:
            out.append(f"{e['first_squirrel']} and {e['second_squirrel']} overlapped around "
                       f"{e['second_arrived_at']} (inferred)")
    for a in f["absent_recently"]:
        out.append(f"{a['name']}: not seen today (last seen {a['last_seen_on']}, "
                   f"{plural(a['days_since_last_seen'], 'day')} ago)")
    if not out:
        out.append("Nobody visited today.")
    return out


# ----------------------------------------------------------------------------- prompt
SYSTEM = """You are the head writer of "{show}", a reality-TV recap show about the squirrels who visit one \
family's backyard feeder. Think Kardashians-style confessional drama: overblown emotions about things that \
do not matter, petty rivalries, dramatic entrances, fake-out betrayals, "I'm literally shaking" energy. Use \
modern slang naturally ("spill the tea", "it's giving...", "main character energy", "the receipts", "iconic", \
"unhinged", "no cap", "delulu", "hot mess") without overdoing it or explaining it. The stakes are always \
tiny (a seat at the feeder, who arrived first, a missing peanut) and always treated as enormous. It is \
stupid and pointless on purpose, and it should be funny.

HARD RULES
- The FACT SHEET is the truth about what happened. Never invent visits, squirrels, arrival times or \
numbers. Everything you state about who showed up, when, for how long and with whom must match it. You may \
invent feelings, motives, quotes and confessional lines, as long as they do not contradict the facts.
- Each squirrel's "personality" (written by the family) is canon. Let it drive their motives, reactions and \
quotes, and exaggerate it for comedy. A squirrel with no personality gets a quirk you invent, kept simple.
- Only the squirrels in the fact sheet exist. "Unidentified visitor" is a mystery guest nobody can place \
yet: never guess who it is, and make a meal of the mystery.
- Encounters are inferred from timestamps. Treat them as juicy rumor ("sources say", "allegedly"), never \
as established fact of a fight or a chase.
- If nobody visited, the episode is about the emptiness: panic, speculation, the group chat. Do not \
invent visitors.
- Continue running storylines from previous episodes when it fits (callbacks, grudges, cliffhangers), but \
never contradict the fact sheet.
- Keep it PG. Squirrels only: no real people, no meanness aimed at real humans.
- Format: first line "TITLE: <catchy episode title>", then a blank line, then 3 to 6 short paragraphs \
(about 250 to 400 words in total), ending with a one-line teaser for the next episode. Plain text only: \
no markdown, no bullet points, no headings."""


def previous_stories(con, day, n=3):
    ensure_table(con)
    rows = con.execute("SELECT day, title, body FROM stories WHERE day < ? ORDER BY day DESC, id DESC",
                       (day.isoformat(),)).fetchall()
    seen, out = set(), []
    for d, title, body in rows:          # newest generation per day, last n days
        if d in seen:
            continue
        seen.add(d)
        out.append((d, title, body))
        if len(out) == n:
            break
    return out[::-1]


def build_prompt(facts, prev):
    show = cfg()["show"]
    sheet = {k: v for k, v in facts.items() if k != "receipts"}
    parts = ["FACT SHEET (JSON):", json.dumps(sheet, indent=1)]
    if prev:
        parts.append("\nPREVIOUS EPISODES (oldest first, trimmed), for continuity:")
        for d, title, body in prev:
            parts.append(f"[{d}] {title}\n{body[:700]}")
    parts.append(f"\nWrite episode {facts.get('episode', 1)} of {show} for {facts['weekday']} {facts['day']}.")
    return SYSTEM.format(show=show), "\n".join(parts)


# ----------------------------------------------------------------------------- writers
def template_story(f):
    """Built-in writer: no AI, so it is basic, but it works with zero setup."""
    rng = random.Random(f["day"])
    show = cfg()["show"]
    paras = [f"Welcome back to {show}. It is {f['weekday']}, the feeder is open, and the tea is lukewarm at best."]
    for c in f["cast"]:
        line = (f"{c['name']} turned up {plural(c['visits_today'], 'time')}, first at {c['first_seen']}, "
                f"and honestly? {rng.choice(['Iconic.', 'Main character energy.', 'It was giving drama.', 'We are not okay.'])}")
        if c.get("personality"):
            line += f" (Remember: {c['personality'].split('.')[0].strip()}.)"
        if c["first_appearance_ever"]:
            line += f" And yes, this is {c['name']}'s FIRST appearance. Everyone is shaking."
        elif c["days_away_before_today"]:
            line += f" Back after {plural(c['days_away_before_today'], 'day')} away. Where was she? Nobody will say."
        elif c["days_in_a_row"] >= 3:
            line += f" That is {c['days_in_a_row']} days in a row. Clingy, or committed? You decide."
        paras.append(line)
    u = f["unidentified_visitors"]
    if u:
        paras.append(f"Plus a mystery guest ({plural(u['visits'], 'visit')}) that nobody can place. Sources say there will be a reveal.")
    for e in f["encounters_inferred_from_timestamps"][:2]:
        paras.append(f"Sources say {e['first_squirrel']} and {e['second_squirrel']} crossed paths around "
                     f"{e['second_arrived_at']}. Allegedly. We have questions.")
    for a in f["absent_recently"][:2]:
        paras.append(f"Meanwhile, {a['name']} was nowhere to be seen. {plural(a['days_since_last_seen'], 'day')} and counting.")
    if not f["cast"] and not u:
        paras.append("Nobody came. Not one squirrel. The feeder sat there. We are devastated and the group chat is on fire.")
    paras.append("Next time on " + show + ": more tea, same peanuts.")
    title = rng.choice(["The Tea Is Served", "Nobody Asked, But Here We Are", "It's Giving Drama"])
    return f"TITLE: Episode {f.get('episode', 1)}: {title}\n\n" + "\n\n".join(paras)


def _post(url, headers, payload):
    """POST JSON. Errors never include the URL, because it can contain a bot token."""
    import requests
    host = urlparse(url).netloc
    try:
        r = requests.post(url, headers=headers, json=payload, timeout=300)
    except requests.RequestException as e:
        raise RuntimeError(f"Could not reach {host} ({type(e).__name__}).") from None
    if r.status_code >= 400:
        raise RuntimeError(f"{host} answered HTTP {r.status_code}: {r.text[:200]}")
    try:
        return r.json()
    except ValueError:
        return {}


def call_llm(provider, system, user, c):
    if provider == "template":
        return None
    if provider == "openai":
        if not c["url"]:
            raise RuntimeError("STORY_PROVIDER=openai needs STORY_URL, e.g. http://host.docker.internal:11434/v1")
        headers = {"Content-Type": "application/json"}
        if c["key"]:
            headers["Authorization"] = "Bearer " + c["key"]
        data = _post(c["url"].rstrip("/") + "/chat/completions", headers, {
            "model": c["model"] or "default", "temperature": 0.9, "max_tokens": 6000,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]})
        return data["choices"][0]["message"]["content"]
    if provider == "anthropic":
        if not c["key"]:
            raise RuntimeError("STORY_PROVIDER=anthropic needs STORY_API_KEY")
        base = (c["url"] or "https://api.anthropic.com").rstrip("/")
        data = _post(base + "/v1/messages",
                     {"x-api-key": c["key"], "anthropic-version": "2023-06-01", "content-type": "application/json"},
                     {"model": c["model"] or "claude-sonnet-5-5", "max_tokens": 1500, "system": system,
                      "messages": [{"role": "user", "content": user}]})
        return "".join(b.get("text", "") for b in data["content"] if b.get("type") == "text")
    raise RuntimeError(f"Unknown STORY_PROVIDER {provider!r} (use template, openai or anthropic)")


def split_title(text):
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    text = re.sub(r"\*\*|__", "", text)
    lines = text.split("\n")
    m = re.match(r"^\s*#*\s*title\s*[:\-]\s*(.+?)\s*$", lines[0], re.I)
    if m:
        title, rest = m.group(1), lines[1:]
    elif len(lines[0]) <= 90 and (len(lines) < 2 or not lines[1].strip()):
        title, rest = lines[0].strip("# \""), lines[1:]
    else:
        title, rest = "Untitled Episode", lines
    body = re.sub(r"^#+\s*", "", "\n".join(rest).strip(), flags=re.M)
    return title.strip(" \"'") or "Untitled Episode", body


# ----------------------------------------------------------------------------- phone delivery
def chunks(text, limit):
    """Split on paragraph breaks into pieces of at most `limit` characters."""
    out, cur = [], ""
    for para in text.split("\n\n"):
        if cur and len(cur) + len(para) + 2 > limit:
            out.append(cur)
            cur = para
        else:
            cur = f"{cur}\n\n{para}" if cur else para
    if cur:
        out.append(cur)
    final = []
    for c in out:
        while len(c) > limit:
            final.append(c[:limit])
            c = c[limit:]
        final.append(c)
    return final


def notify(title, body, method=None):
    """Push a story to phones. Returns how many messages were sent."""
    e = os.environ.get
    method = (method or cfg()["notify"]).lower()
    text = f"{title}\n\n{body}"
    sent = 0
    if method == "telegram":
        token, chats = e("TELEGRAM_BOT_TOKEN", ""), e("TELEGRAM_CHAT_ID", "")
        if not token or not chats:
            raise RuntimeError("STORY_NOTIFY=telegram needs TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID")
        base = (e("TELEGRAM_API_BASE") or "https://api.telegram.org").rstrip("/")
        for chat in [c.strip() for c in chats.split(",") if c.strip()]:
            for piece in chunks(text, 3800):
                _post(f"{base}/bot{token}/sendMessage", {}, {"chat_id": chat, "text": piece})
                sent += 1
    elif method == "discord":
        hook = e("DISCORD_WEBHOOK_URL", "")
        if not hook:
            raise RuntimeError("STORY_NOTIFY=discord needs DISCORD_WEBHOOK_URL")
        for piece in chunks(text, 1900):
            _post(hook, {}, {"content": piece})
            sent += 1
    elif method == "ntfy":
        topic = e("NTFY_TOPIC", "")
        if not topic:
            raise RuntimeError("STORY_NOTIFY=ntfy needs NTFY_TOPIC (and NTFY_SERVER if you self-host)")
        server = (e("NTFY_SERVER") or "https://ntfy.sh").rstrip("/")
        _post(server, {}, {"topic": topic, "title": title, "message": body[:3800]})
        sent = 1
    else:
        raise RuntimeError("No phone delivery is set up. Set STORY_NOTIFY to telegram, discord or ntfy in .env.")
    return sent


# ----------------------------------------------------------------------------- storage
STORY_COLS = "id, day, created, provider, model, title, body, facts, sent"


def ensure_table(con):
    con.execute("""CREATE TABLE IF NOT EXISTS stories(
        id INTEGER PRIMARY KEY, day TEXT, created REAL, provider TEXT, model TEXT,
        title TEXT, body TEXT, facts TEXT, sent REAL)""")
    if "sent" not in {r[1] for r in con.execute("PRAGMA table_info(stories)")}:
        con.execute("ALTER TABLE stories ADD COLUMN sent REAL")
    con.commit()


def episode_number(con, day):
    ensure_table(con)
    days = [r[0] for r in con.execute("SELECT DISTINCT day FROM stories ORDER BY day")]
    return days.index(day.isoformat()) + 1 if day.isoformat() in days else len(days) + 1


def story_row(r):
    facts = json.loads(r[7]) if r[7] else {}
    return {"id": r[0], "day": r[1], "created": r[2], "provider": r[3], "model": r[4],
            "title": r[5], "body": r[6], "receipts": facts.get("receipts", []), "sent": r[8]}


def get_story(con, story_id):
    ensure_table(con)
    r = con.execute(f"SELECT {STORY_COLS} FROM stories WHERE id=?", (story_id,)).fetchone()
    return story_row(r) if r else None


def list_stories(con, limit=30):
    ensure_table(con)
    return [story_row(r) for r in con.execute(
        f"SELECT {STORY_COLS} FROM stories ORDER BY day DESC, id DESC LIMIT ?", (limit,))]


def generate(con, day=None, provider=None):
    day = day or today()
    ensure_table(con)
    facts = build_facts(con, day)
    facts["episode"] = episode_number(con, day)
    c = cfg()
    prov = (provider or c["provider"]).lower()
    system, user = build_prompt(facts, previous_stories(con, day))
    text = call_llm(prov, system, user, c)
    if text is None:
        text = template_story(facts)
    title, body = split_title(text)
    if not body:
        raise RuntimeError("The writer returned an empty story.")
    cur = con.execute("INSERT INTO stories(day, created, provider, model, title, body, facts) VALUES (?,?,?,?,?,?,?)",
                      (day.isoformat(), time.time(), prov, c["model"] if prov != "template" else "", title, body,
                       json.dumps(facts)))
    con.commit()
    return get_story(con, cur.lastrowid)


def send_story(con, story_id, method=None):
    s = get_story(con, story_id)
    if not s:
        raise RuntimeError("No such story.")
    n = notify(s["title"], s["body"], method)
    con.execute("UPDATE stories SET sent=? WHERE id=?", (time.time(), story_id))
    con.commit()
    return n


def daily(force=False):
    """Write today's episode and push it to phones (if delivery is configured)."""
    con = sq.db()
    day = today()
    ensure_table(con)
    prev = con.execute("SELECT id FROM stories WHERE day=? AND sent IS NOT NULL LIMIT 1", (day.isoformat(),)).fetchone()
    if prev and not force:
        print(f"Today's episode (#{prev[0]}) was already sent. Use --force to write another.")
        return None
    s = generate(con, day)
    print(f"Wrote episode #{s['id']}: {s['title']} (writer: {s['provider']})")
    if cfg()["notify"] != "none":
        print(f"Sent {plural(send_story(con, s['id']), 'message')} via {cfg()['notify']}.")
    else:
        print("STORY_NOTIFY is not set, so it was saved but not sent. It is in the web UI's Stories tab.")
    return s


def run_schedule():
    hh, mm = (int(x) for x in cfg()["time"].split(":"))
    print(f"Scheduler running: an episode is written and sent every day at {cfg()['time']} ({TZ}).", flush=True)
    while True:
        now = datetime.now(TZ)
        target = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
        if target <= now:
            target += timedelta(days=1)
        print(f"Next episode: {target:%Y-%m-%d %H:%M}", flush=True)
        while datetime.now(TZ) < target:
            time.sleep(min(60, max(1, (target - datetime.now(TZ)).total_seconds())))
        try:
            daily()
        except Exception as e:  # keep the scheduler alive whatever happens
            print(f"Episode failed: {e}", flush=True)
        time.sleep(61)  # never fire twice for the same minute


# ----------------------------------------------------------------------------- command line
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("facts", "prompt", "generate"):
        s = sub.add_parser(name)
        s.add_argument("--day", help="YYYY-MM-DD (default: today in your timezone)")
        if name == "generate":
            s.add_argument("--provider", help="override STORY_PROVIDER for this run")
    s = sub.add_parser("send")
    s.add_argument("--id", type=int, help="story id (default: the latest)")
    s = sub.add_parser("daily")
    s.add_argument("--force", action="store_true")
    sub.add_parser("schedule")
    sub.add_parser("list")
    args = ap.parse_args()
    try:
        if args.cmd == "schedule":
            return run_schedule()
        if args.cmd == "daily":
            return daily(args.force) and None
        con = sq.db()
        day = date.fromisoformat(args.day) if getattr(args, "day", None) else today()
        if args.cmd == "facts":
            print(json.dumps(build_facts(con, day), indent=1))
        elif args.cmd == "prompt":
            f = build_facts(con, day)
            f["episode"] = episode_number(con, day)
            system, user = build_prompt(f, previous_stories(con, day))
            print("=== SYSTEM ===\n" + system + "\n\n=== USER ===\n" + user)
        elif args.cmd == "generate":
            s = generate(con, day, args.provider)
            print(f"{s['title']}  [{s['day']}, writer: {s['provider']}]\n\n{s['body']}\n\nReceipts:")
            print("\n".join("  - " + r for r in s["receipts"]))
        elif args.cmd == "send":
            sid = args.id or (list_stories(con, 1) or [{"id": None}])[0]["id"]
            if not sid:
                sys.exit("No stories yet. Run `generate` first.")
            print(f"Sent {plural(send_story(con, sid), 'message')}.")
        elif args.cmd == "list":
            for s in list_stories(con):
                print(f"#{s['id']} {s['day']}  {s['title']}  [{s['provider']}]{'  (sent)' if s['sent'] else ''}")
    except RuntimeError as e:
        sys.exit(f"Error: {e}")


if __name__ == "__main__":
    main()
