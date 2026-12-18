"""Local web UI for reviewing and labeling squirrel detections.

Run:  docker compose up -d ui      then open http://localhost:8080

It reads and writes the same SQLite database as squirrelid.py. It never loads a model, so it needs
no GPU. The same JSON API is what a Telegram/n8n flow would call later.
"""
import re
from datetime import date
from pathlib import Path

import numpy as np
from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel

import squirrelid as sq
import stories as st

app = FastAPI(title="squirrelid", docs_url=None, redoc_url=None)
UI_FILE = Path(__file__).with_name("ui.html")
VISIT_GAP = 300  # seconds of silence that separates one visit from the next

COLS = "id, src, x1, y1, x2, y2, score, taken, name"  # indexes 0..8


def get_db():
    con = sq.db()
    try:
        yield con
    finally:
        con.close()


def det(r):
    return {"id": r[0], "src": Path(r[1]).name if r[1] else "", "box": [r[2], r[3], r[4], r[5]],
            "score": r[6], "taken": r[7], "name": r[8]}


def count_visits(times):
    times = sorted(t or 0 for t in times)
    return (1 + sum(1 for a, b in zip(times, times[1:]) if b - a > VISIT_GAP)) if times else 0


def clean_name(name):
    name = re.sub(r"\s+", " ", name or "").strip()
    if not 1 <= len(name) <= 60 or any(ord(c) < 32 for c in name):
        raise HTTPException(400, "Name must be 1-60 characters.")
    return name


def check_ids(ids):
    if not ids:
        raise HTTPException(400, "No photos selected.")
    if len(ids) > 20000:
        raise HTTPException(400, "Too many ids.")
    return [int(i) for i in ids]


# ----------------------------------------------------------------------------- pages and images
@app.get("/")
def index():
    return FileResponse(UI_FILE, media_type="text/html")


def image_for(con, det_id, col):
    r = con.execute(f"SELECT {col} FROM detections WHERE id=?", (det_id,)).fetchone()
    if not r or not r[0]:
        raise HTTPException(404)
    p = Path(r[0])
    if p.suffix.lower() not in sq.IMG_EXT or not p.is_file():
        raise HTTPException(404)
    return FileResponse(p, headers={"Cache-Control": "max-age=3600"})


@app.get("/img/crop/{det_id}")
def crop_image(det_id: int, con=Depends(get_db)):
    return image_for(con, det_id, "crop")


@app.get("/img/source/{det_id}")
def source_image(det_id: int, con=Depends(get_db)):
    return image_for(con, det_id, "src")


# ----------------------------------------------------------------------------- read API
@app.get("/api/summary")
def summary(con=Depends(get_db)):
    q = lambda sql: con.execute(sql).fetchone()[0]  # noqa: E731
    return {
        "total": q("SELECT COUNT(*) FROM detections WHERE COALESCE(rejected,0)=0"),
        "to_review": q("SELECT COUNT(*) FROM detections WHERE COALESCE(rejected,0)=0 AND name IS NULL"),
        "rejected": q("SELECT COUNT(*) FROM detections WHERE COALESCE(rejected,0)=1"),
        "names": [r[0] for r in con.execute(
            "SELECT DISTINCT name FROM detections WHERE name IS NOT NULL AND COALESCE(rejected,0)=0 "
            "ORDER BY name")],
    }


@app.get("/api/groups")
def groups(distance: float | None = Query(None, ge=0.01, le=1.5), con=Depends(get_db)):
    """Suggest groups of unreviewed crops that probably show the same squirrel."""
    from sklearn.cluster import AgglomerativeClustering
    rows = con.execute(f"SELECT {COLS}, emb FROM detections WHERE COALESCE(rejected,0)=0 "
                       "ORDER BY id").fetchall()
    unl = [i for i, r in enumerate(rows) if r[8] is None]
    lab = [i for i, r in enumerate(rows) if r[8] is not None]
    out = {"groups": [], "groups_total": 0, "distance_used": distance, "nn_distance": None,
           "labeled": len(lab), "unreviewed": len(unl)}
    if not unl:
        return out
    embs = np.stack([np.frombuffer(r[-1], dtype=np.float32) for r in rows])
    X = sq.center(embs) if len(rows) >= 20 else embs  # same rule as the CLI `cluster`
    Xu = X[unl]
    if len(unl) >= 2:
        d = 1 - Xu @ Xu.T
        np.fill_diagonal(d, np.inf)
        nn = float(np.median(d.min(axis=1)))
        used = distance if distance is not None else float(min(0.6, max(0.05, 1.5 * nn)))
        labels = AgglomerativeClustering(n_clusters=None, distance_threshold=used,
                                         metric="cosine", linkage="average").fit_predict(Xu)
        out["nn_distance"], out["distance_used"] = nn, used
    else:
        labels, out["distance_used"] = np.zeros(1, dtype=int), distance or 0.35
    members = {}
    for k, lbl in enumerate(labels):
        members.setdefault(int(lbl), []).append(unl[k])
    ordered = sorted(members.values(), key=len, reverse=True)
    out["groups_total"] = len(ordered)

    gal_names = sorted({rows[i][8] for i in lab})
    thr = None
    if gal_names:
        G, gn = X[lab], np.array([rows[i][8] for i in lab])
        # Only suggest a name when the match is clearly better than what unrelated crops score: the
        # midpoint between how similar crops of one named squirrel are to each other and how similar
        # your named crops are to everything unreviewed. Needs one name with >= 2 crops.
        same = (gn[:, None] == gn[None, :]) & ~np.eye(len(gn), dtype=bool)
        if same.any():
            pos = float((G @ G.T)[same].mean())
            neg = float((G @ Xu.T).mean())
            thr = (pos + neg) / 2
    out["suggestion_threshold"] = thr
    for idxs in ordered[:200]:
        g = {"ids": [rows[i][0] for i in idxs], "size": len(idxs),
             "dets": [det(rows[i]) for i in idxs[:200]], "suggestion": None}
        if gal_names and thr is not None:
            S = X[idxs] @ G.T
            scores = {}
            for n in gal_names:
                cols = np.sort(S[:, gn == n], axis=1)[:, ::-1][:, :3]   # top-3 sims per member
                scores[n] = float(cols.mean())
            best = max(scores, key=scores.get)
            if scores[best] >= thr:
                g["suggestion"] = {"name": best, "score": round(scores[best], 3)}
        out["groups"].append(g)
    return out


@app.get("/api/squirrels")
def squirrels(con=Depends(get_db)):
    rows = con.execute(f"SELECT {COLS} FROM detections WHERE name IS NOT NULL "
                       "AND COALESCE(rejected,0)=0 ORDER BY name, taken").fetchall()
    by = {}
    for r in rows:
        by.setdefault(r[8], []).append(r)
    persona = {n: t for n, t in con.execute("SELECT name, text FROM personas")}
    result = []
    for name, rs in by.items():
        times = [r[7] or 0 for r in rs]
        result.append({"name": name, "persona": persona.get(name) or "",
                       "count": len(rs), "visits": count_visits(times),
                       "first": min(times), "last": max(times),
                       "preview": [det(r) for r in rs[-24:][::-1]]})
    return {"squirrels": result}


@app.get("/api/squirrels/{name}")
def squirrel(name: str, con=Depends(get_db)):
    rows = con.execute(f"SELECT {COLS} FROM detections WHERE name=? AND COALESCE(rejected,0)=0 "
                       "ORDER BY taken DESC LIMIT 1000", (name,)).fetchall()
    if not rows:
        raise HTTPException(404, "No such squirrel.")
    return {"name": name, "dets": [det(r) for r in rows]}


@app.get("/api/rejected")
def rejected(con=Depends(get_db)):
    rows = con.execute(f"SELECT {COLS} FROM detections WHERE COALESCE(rejected,0)=1 "
                       "ORDER BY id DESC LIMIT 500").fetchall()
    return {"dets": [det(r) for r in rows]}


@app.get("/api/visits")
def visits(limit: int = Query(60, ge=1, le=500), con=Depends(get_db)):
    rows = con.execute(f"SELECT {COLS} FROM detections WHERE COALESCE(rejected,0)=0 "
                       "ORDER BY taken, id").fetchall()
    vs, cur, last = [], [], None
    for r in rows:
        t = r[7] or 0
        if cur and t - last > VISIT_GAP:
            vs.append(cur)
            cur = []
        cur.append(r)
        last = t
    if cur:
        vs.append(cur)
    result = []
    for v in vs[::-1][:limit]:
        result.append({"start": v[0][7] or 0, "end": v[-1][7] or 0, "count": len(v),
                       "names": sorted({r[8] for r in v if r[8]}),
                       "unreviewed": sum(1 for r in v if r[8] is None),
                       "dets": [det(r) for r in v[:12]]})
    return {"visits": result, "visits_total": len(vs)}


# ----------------------------------------------------------------------------- write API
class Ids(BaseModel):
    ids: list[int]


class LabelReq(Ids):
    name: str


class RenameReq(BaseModel):
    old: str
    new: str


def update(con, sql, ids, *extra):
    cur = con.executemany(sql, [(*extra, i) for i in ids])
    con.commit()
    return {"updated": cur.rowcount}


@app.post("/api/label")
def label(req: LabelReq, con=Depends(get_db)):
    return update(con, "UPDATE detections SET name=?, rejected=0 WHERE id=?",
                  check_ids(req.ids), clean_name(req.name)) | {"name": clean_name(req.name)}


@app.post("/api/new_squirrel")
def new_squirrel(req: Ids, con=Depends(get_db)):
    ids = check_ids(req.ids)
    nums = [int(m.group(1)) for (n,) in con.execute(
        "SELECT DISTINCT name FROM detections WHERE name LIKE 'Squirrel %'")
        if (m := re.fullmatch(r"Squirrel (\d+)", n))]
    name = f"Squirrel {max(nums, default=0) + 1}"
    return update(con, "UPDATE detections SET name=?, rejected=0 WHERE id=?", ids, name) | {"name": name}


@app.post("/api/unlabel")
def unlabel(req: Ids, con=Depends(get_db)):
    return update(con, "UPDATE detections SET name=NULL WHERE id=?", check_ids(req.ids))


@app.post("/api/reject")
def reject(req: Ids, con=Depends(get_db)):
    return update(con, "UPDATE detections SET rejected=1, name=NULL WHERE id=?", check_ids(req.ids))


@app.post("/api/restore")
def restore(req: Ids, con=Depends(get_db)):
    return update(con, "UPDATE detections SET rejected=0 WHERE id=?", check_ids(req.ids))


@app.post("/api/rename")
def rename(req: RenameReq, con=Depends(get_db)):
    old, new = req.old, clean_name(req.new)
    if old == new:
        return {"updated": 0, "name": new}
    cur = con.execute("UPDATE detections SET name=? WHERE name=?", (new, old))
    if con.execute("SELECT 1 FROM personas WHERE name=?", (new,)).fetchone():
        con.execute("DELETE FROM personas WHERE name=?", (old,))
    else:
        con.execute("UPDATE personas SET name=? WHERE name=?", (new, old))
    con.commit()
    if cur.rowcount == 0:
        raise HTTPException(404, "No such squirrel.")
    return {"updated": cur.rowcount, "name": new}


# ----------------------------------------------------------------------------- personalities
class PersonaReq(BaseModel):
    name: str
    text: str


@app.post("/api/persona")
def set_persona(req: PersonaReq, con=Depends(get_db)):
    text = re.sub(r"[ \t]+", " ", req.text or "").strip()
    if len(text) > 600:
        raise HTTPException(400, "Keep the personality under 600 characters.")
    if not con.execute("SELECT 1 FROM detections WHERE name=? LIMIT 1", (req.name,)).fetchone():
        raise HTTPException(404, "No such squirrel.")
    if text:
        con.execute("INSERT OR REPLACE INTO personas(name, text, updated) VALUES (?,?,strftime('%s','now'))",
                    (req.name, text))
    else:
        con.execute("DELETE FROM personas WHERE name=?", (req.name,))
    con.commit()
    return {"name": req.name, "text": text}


# ----------------------------------------------------------------------------- stories
class GenReq(BaseModel):
    day: str | None = None


def parse_day(text):
    if not text:
        return st.today()
    try:
        return date.fromisoformat(text)
    except ValueError:
        raise HTTPException(400, "Day must look like 2026-11-21.") from None


@app.get("/api/stories/config")
def stories_config():
    c = st.cfg()
    return {"provider": c["provider"], "model": c["model"], "notify": c["notify"], "show": c["show"],
            "time": c["time"], "today": st.today().isoformat()}


@app.get("/api/stories")
def stories_list(limit: int = Query(30, ge=1, le=200), con=Depends(get_db)):
    return {"stories": st.list_stories(con, limit)}


@app.get("/api/facts")
def facts(day: str | None = None, con=Depends(get_db)):
    return st.build_facts(con, parse_day(day))


@app.post("/api/stories/generate")
def stories_generate(req: GenReq, con=Depends(get_db)):
    day = parse_day(req.day)
    try:
        return st.generate(con, day)
    except RuntimeError as e:
        raise HTTPException(502, str(e)) from None
    except (KeyError, IndexError, TypeError):
        raise HTTPException(502, "The writer service answered in a format I did not expect.") from None


@app.post("/api/stories/{story_id}/send")
def stories_send(story_id: int, con=Depends(get_db)):
    if not st.get_story(con, story_id):
        raise HTTPException(404, "No such story.")
    try:
        return {"messages": st.send_story(con, story_id)}
    except RuntimeError as e:
        raise HTTPException(502, str(e)) from None


@app.post("/api/stories/{story_id}/delete")
def stories_delete(story_id: int, con=Depends(get_db)):
    st.ensure_table(con)
    cur = con.execute("DELETE FROM stories WHERE id=?", (story_id,))
    con.commit()
    if cur.rowcount == 0:
        raise HTTPException(404, "No such story.")
    return {"deleted": story_id}
