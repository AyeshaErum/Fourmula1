"""SDL Filter Challenge: teams sign up, upload their filter, and see a live leaderboard.

    python site/server.py                 settings: site/README.md

Each upload is scored on photos the teams do not have (site/state/leaderboard/), with new light and planted anomalies,
by the same scoring.py the teams run at home. The team's code runs in a sandbox: no network, no files, only the photo it
is given. The organisers download the filters for the final, live test.
"""
import glob
import hashlib
import hmac
import io
import json
import os
import queue
import re
import secrets
import shutil
import sqlite3
import struct
import subprocess
import sys
import threading
import time
import traceback
import zipfile
from datetime import datetime, timezone

import numpy as np
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.routing import Route

SITE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SITE)
sys.path.insert(0, ROOT)
import scoring  # noqa: E402

STATE = os.environ.get("FILTER_SITE_STATE") or os.path.join(SITE, "state")
PHOTOS = os.environ.get("FILTER_SITE_PHOTOS") or os.path.join(STATE, "leaderboard")
ADMIN_PASSWORD = os.environ.get("FILTER_SITE_ADMIN_PASSWORD", "")
SIGNUP_CODE = os.environ.get("FILTER_SITE_SIGNUP_CODE", "")
SANDBOX = os.environ.get("FILTER_SITE_SANDBOX", "bwrap")  # "bwrap" on the server; "none" only to try it on your own computer
PER_HOUR, PER_DAY = int(os.environ.get("FILTER_SITE_PER_HOUR", "3")), int(os.environ.get("FILTER_SITE_PER_DAY", "12"))
PHOTO_LIMIT_S, TOTAL_LIMIT_S, START_LIMIT_S = 10.0, 25 * 60, 180.0
MAX_PY = 300_000


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


class Store:
    def __init__(self, folder):
        os.makedirs(os.path.join(folder, "filters"), exist_ok=True)
        self.folder, self.lock = folder, threading.RLock()
        self.db = sqlite3.connect(os.path.join(folder, "site.sqlite3"), check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        with self.db:
            self.db.executescript("""
                CREATE TABLE IF NOT EXISTS teams(id INTEGER PRIMARY KEY, name TEXT UNIQUE COLLATE NOCASE, members TEXT, contact TEXT,
                                                 salt TEXT, password TEXT, hidden INTEGER DEFAULT 0, created TEXT);
                CREATE TABLE IF NOT EXISTS sessions(token TEXT PRIMARY KEY, team INTEGER, admin INTEGER DEFAULT 0, at REAL);
                CREATE TABLE IF NOT EXISTS submissions(id INTEGER PRIMARY KEY, team INTEGER, filename TEXT, sha256 TEXT, at TEXT,
                                                       status TEXT, error TEXT, result TEXT, seconds REAL);
            """)
            self.db.execute("UPDATE submissions SET status='queued' WHERE status='running'")  # the server stopped mid-way
        seed_file = os.path.join(folder, "seed.txt")
        if not os.path.exists(seed_file):
            open(seed_file, "w").write(str(secrets.randbelow(10 ** 9)))
        self.seed = int(open(seed_file).read().strip())

    def q(self, sql, args=(), one=False):
        with self.lock, self.db:
            rows = [dict(r) for r in self.db.execute(sql, args).fetchall()]
        return (rows[0] if rows else None) if one else rows

    def x(self, sql, args=()):
        with self.lock, self.db:
            return self.db.execute(sql, args).lastrowid


store = None
failures = {}


def throttle(key):
    recent = [t for t in failures.get(key, []) if time.time() - t < 600]
    failures[key] = recent
    if len(recent) >= 10:
        raise PermissionError("Too many attempts. Wait ten minutes.")


def hash_password(password, salt):
    return hashlib.scrypt(password.encode(), salt=bytes.fromhex(salt), n=2 ** 14, r=8, p=1).hex()


def session(team=None, admin=False):
    token = secrets.token_urlsafe(32)
    store.x("INSERT INTO sessions VALUES (?,?,?,?)", (digest(token), team, int(admin), time.time()))
    return token


def who(request):
    token = request.headers.get("authorization", "").removeprefix("Bearer ").strip()
    row = store.q("SELECT * FROM sessions WHERE token=?", (digest(token),), one=True) if token else None
    if not row:
        raise PermissionError("Please sign in.")
    return row


# ------------------------------------------------------------------ running a team's filter
def sandbox_command(folder):
    runner = os.path.join(SITE, "runner.py")
    if SANDBOX == "none":
        if os.environ.get("FILTER_SITE_UNSAFE_LOCAL") != "1":
            raise RuntimeError("FILTER_SITE_SANDBOX=none runs uploaded code unprotected: only with FILTER_SITE_UNSAFE_LOCAL=1, on your own computer")
        return [sys.executable, "-I", runner, folder]
    bwrap = shutil.which("bwrap")
    if not bwrap:
        raise RuntimeError("bubblewrap is not installed (sudo apt install bubblewrap)")
    cmd = [bwrap, "--unshare-all", "--die-with-parent", "--new-session", "--ro-bind", "/usr", "/usr"]
    for top in ("/lib", "/lib64", "/bin", "/sbin"):
        if os.path.islink(top):
            cmd += ["--symlink", os.readlink(top), top]
        elif os.path.isdir(top):
            cmd += ["--ro-bind", top, top]
    for prefix in sorted({sys.prefix, sys.base_prefix, os.path.dirname(np.__path__[0])}):
        if not prefix.startswith("/usr"):
            cmd += ["--ro-bind", prefix, prefix]
    cmd += ["--ro-bind", runner, "/sandbox/runner.py", "--ro-bind", folder, "/sandbox/team", "--proc", "/proc", "--dev", "/dev",
            "--tmpfs", "/tmp", "--chdir", "/tmp", "--clearenv", "--setenv", "HOME", "/tmp", "--setenv", "PATH", "/usr/bin",
            "--setenv", "OMP_NUM_THREADS", "2", "--setenv", "OPENBLAS_NUM_THREADS", "2",
            sys.executable, "-I", "/sandbox/runner.py", "/sandbox/team"]
    return cmd


class TeamFilter:
    """Looks like correct(image, info) to scoring.py; really a message to the sandboxed process."""

    def __init__(self, folder):
        self.proc = subprocess.Popen(sandbox_command(folder), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                     env={"PATH": os.environ.get("PATH", ""), "SYSTEMROOT": os.environ.get("SYSTEMROOT", "")})
        self.replies, self.log = queue.Queue(), []
        threading.Thread(target=self._read, daemon=True).start()
        threading.Thread(target=self._read_log, daemon=True).start()
        header, _ = self._reply(START_LIMIT_S)  # importing PyTorch and loading a model can take a while
        if "error" in header:
            raise ValueError(header["error"])

    def _read(self):
        out = self.proc.stdout
        while True:
            head = out.read(4)
            if len(head) < 4:
                self.replies.put(None)
                return
            body = out.read(struct.unpack(">I", head)[0])
            line, _, data = body.partition(b"\n")
            self.replies.put((json.loads(line), data))

    def _read_log(self):
        for line in self.proc.stderr:
            if len(self.log) < 200:
                self.log.append(line.decode("utf-8", "replace")[:300])

    def _reply(self, timeout):
        try:
            got = self.replies.get(timeout=timeout)
        except queue.Empty:
            raise TimeoutError(f"the filter took more than {timeout:.0f} s on one photo") from None
        if got is None:
            raise RuntimeError("the filter stopped" + (": " + "".join(self.log[-5:])[-800:] if self.log else " (memory or time limit?)"))
        return got

    def __call__(self, image, info):
        body = json.dumps({"shape": list(image.shape), "info": info}).encode() + b"\n" + np.ascontiguousarray(image).tobytes()
        self.proc.stdin.write(struct.pack(">I", len(body)) + body)
        self.proc.stdin.flush()
        header, data = self._reply(PHOTO_LIMIT_S)
        if "error" in header:
            raise ValueError(header["error"])
        out = np.frombuffer(data, np.uint8).reshape(image.shape)
        return (out, header.get("flags") or []) if header.get("flags") else out

    def close(self):
        try:
            self.proc.kill()
        except OSError:
            pass


def evaluate(sub):
    path = os.path.join(store.folder, "filters", str(sub["id"]))
    started, team_filter = time.time(), None

    def watch(done, total):
        if time.time() - started > TOTAL_LIMIT_S:
            raise TimeoutError(f"all photos together took more than {TOTAL_LIMIT_S // 60} minutes")
        if done % 20 == 0:
            store.x("UPDATE submissions SET error=? WHERE id=?", (f"{done} of {total} photos", sub["id"]))
    try:
        team_filter = TeamFilter(path)
        store.x("UPDATE submissions SET error='filter loaded' WHERE id=?", (sub["id"],))
        result = scoring.score(team_filter, PHOTOS, light=True, anomalies=True, seed=store.seed, progress=watch, time_limit_s=PHOTO_LIMIT_S)
        if not all(np.isfinite([result["match"], result["stable"], result["score"]])):
            raise ValueError("the score could not be computed")
        keep = {k: result[k] for k in ("score", "match", "stable", "kept", "flags_f1", "match_by_colour", "stable_by_set", "slowest_photo_s")}
        store.x("UPDATE submissions SET status='done', error=NULL, result=?, seconds=? WHERE id=?", (json.dumps(keep), time.time() - started, sub["id"]))
    except Exception as exc:
        message = str(exc) or type(exc).__name__
        store.x("UPDATE submissions SET status='failed', error=?, seconds=? WHERE id=?", (message[-1500:], time.time() - started, sub["id"]))
    finally:
        if team_filter:
            team_filter.close()


def worker():
    while True:
        sub = store.q("SELECT * FROM submissions WHERE status='queued' ORDER BY id LIMIT 1", one=True)
        if not sub:
            time.sleep(1)
            continue
        store.x("UPDATE submissions SET status='running', error=NULL WHERE id=?", (sub["id"],))
        try:
            evaluate(sub)
        except Exception:
            store.x("UPDATE submissions SET status='failed', error=? WHERE id=?", (traceback.format_exc()[-800:], sub["id"]))


# ------------------------------------------------------------------ pages
def board():
    rows = store.q("""SELECT t.id, t.name, s.result, s.at, s.id AS sub, (SELECT count(*) FROM submissions WHERE team=t.id) AS tries
                      FROM teams t JOIN submissions s ON s.team=t.id WHERE s.status='done' AND t.hidden=0""")
    best = {}
    for r in rows:
        r["result"] = json.loads(r["result"])
        if r["id"] not in best or r["result"]["score"] < best[r["id"]]["result"]["score"]:
            best[r["id"]] = r
    out = [{"team": r["name"], "at": r["at"], "tries": r["tries"], **{k: r["result"][k] for k in ("score", "match", "stable", "kept", "flags_f1")}}
           for r in best.values()]
    out.sort(key=lambda r: (r["score"], r["at"]))
    waiting = store.q("SELECT count(*) n FROM submissions WHERE status IN ('queued','running')", one=True)["n"]
    return {"rows": out, "waiting": waiting, "teams": store.q("SELECT count(*) n FROM teams", one=True)["n"], "at": now()}


def clean_members(members):
    names = [" ".join(str(m).split())[:60] for m in (members or []) if str(m).strip()][:8]
    if not names:
        raise ValueError("Add at least one team member.")
    return names


def register(body, client):
    throttle(f"signup:{client}")
    if SIGNUP_CODE and not hmac.compare_digest(str(body.get("code", "")).strip().encode(), SIGNUP_CODE.encode()):
        failures.setdefault(f"signup:{client}", []).append(time.time())
        raise PermissionError("Wrong sign-up code. Ask the organisers.")
    name = " ".join(str(body.get("team", "")).split())
    if not re.fullmatch(r"[\w .\-&']{2,40}", name):
        raise ValueError("Team name: 2 to 40 letters, numbers, spaces or . - & '")
    password = str(body.get("password", ""))
    if len(password) < 6:
        raise ValueError("Choose a password of at least 6 characters.")
    members, salt = clean_members(body.get("members")), secrets.token_hex(16)
    try:
        team = store.x("INSERT INTO teams(name, members, contact, salt, password, created) VALUES (?,?,?,?,?,?)",
                       (name, json.dumps(members), str(body.get("contact", ""))[:120], salt, hash_password(password, salt), now()))
    except sqlite3.IntegrityError:
        raise ValueError("That team name is taken. Choose another, or sign in.") from None
    failures.setdefault(f"signup:{client}", []).append(time.time())  # also limits how many teams one computer makes
    return {"token": session(team), "team": name}


def sign_in(body, client):
    name = " ".join(str(body.get("team", "")).split())
    throttle(f"signin:{name.casefold()}:{client}")
    if name.casefold() == "admin":
        if ADMIN_PASSWORD and hmac.compare_digest(str(body.get("password", "")).encode(), ADMIN_PASSWORD.encode()):
            return {"token": session(admin=True), "team": "admin", "admin": True}
    else:
        team = store.q("SELECT * FROM teams WHERE name=?", (name,), one=True)
        if team and hmac.compare_digest(hash_password(str(body.get("password", "")), team["salt"]), team["password"]):
            return {"token": session(team["id"]), "team": team["name"]}
    failures.setdefault(f"signin:{name.casefold()}:{client}", []).append(time.time())
    raise PermissionError("Wrong team name or password.")


def sign_out(s):
    store.x("DELETE FROM sessions WHERE token=?", (s["token"],))
    return {"ok": True}


def my_team(s):
    if s["admin"]:
        return {"admin": True}
    team = store.q("SELECT id, name, members, contact FROM teams WHERE id=?", (s["team"],), one=True)
    subs = store.q("SELECT id, filename, at, status, error, result, seconds FROM submissions WHERE team=? ORDER BY id DESC LIMIT 30", (s["team"],))
    for x in subs:
        x["result"] = json.loads(x["result"]) if x["result"] else None
    return {"team": team["name"], "members": json.loads(team["members"]), "contact": team["contact"], "submissions": subs,
            "limits": {"per_hour": PER_HOUR, "per_day": PER_DAY}}


def submit(s, filename, raw):
    """One .py file, or a .zip with filter.py and the team's own files (a model, tables)."""
    if s["admin"]:
        raise ValueError("Sign in as a team to upload.")
    filename = re.sub(r"[^\w.\- ]", "_", os.path.basename(filename or "filter.py"))[:80]
    kind = os.path.splitext(filename)[1].lower()
    if kind not in (".py", ".zip"):
        raise ValueError("Upload a .py file, or a .zip with filter.py and your model files.")
    if not raw or len(raw) > (MAX_PY if kind == ".py" else scoring.MAX_ZIP):
        raise ValueError("Up to 300 KB for a .py file, 50 MB for a zip.")
    busy = store.q("SELECT count(*) n FROM submissions WHERE team=? AND status IN ('queued','running')", (s["team"],), one=True)["n"]
    if busy:
        raise ValueError("Your previous upload is still being scored. Wait for it.")
    hour = store.q("SELECT count(*) n FROM submissions WHERE team=? AND at>?", (s["team"], _ago(3600)), one=True)["n"]
    day = store.q("SELECT count(*) n FROM submissions WHERE team=? AND at>?", (s["team"], _ago(86400)), one=True)["n"]
    if hour >= PER_HOUR or day >= PER_DAY:
        raise ValueError(f"At most {PER_HOUR} uploads an hour and {PER_DAY} a day. Test with evaluate.py in the meantime.")
    work = os.path.join(store.folder, "incoming", secrets.token_hex(8))
    os.makedirs(work)
    try:
        upload = os.path.join(work, "upload" + kind)
        with open(upload, "wb") as f:
            f.write(raw)
        if kind == ".py":
            folder = os.path.join(work, "team")
            os.makedirs(folder)
            shutil.copyfile(upload, os.path.join(folder, "filter.py"))
        else:
            try:
                folder = scoring.unpack(upload, os.path.join(work, "team"))
            except zipfile.BadZipFile:
                raise ValueError("That is not a valid zip file.") from None
        code = open(os.path.join(folder, "filter.py"), encoding="utf-8", errors="replace").read()
        try:
            compile(code, "filter.py", "exec")
        except SyntaxError as exc:
            raise ValueError(f"Python syntax error in filter.py, line {exc.lineno}: {exc.msg}") from None
        if not re.search(r"^def correct\s*\(", code, re.M):
            raise ValueError("filter.py needs a function: def correct(image, info):")
        sid = store.x("INSERT INTO submissions(team, filename, sha256, at, status) VALUES (?,?,?,?, 'queued')",
                      (s["team"], filename, hashlib.sha256(raw).hexdigest(), now()))
        shutil.move(folder, os.path.join(store.folder, "filters", str(sid)))
        shutil.move(upload, os.path.join(store.folder, "filters", f"{sid}.upload{kind}"))
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return {"ok": True, "submission": sid}


def _ago(seconds):
    return datetime.fromtimestamp(time.time() - seconds, timezone.utc).isoformat(timespec="seconds")


def admin_teams():
    teams = store.q("SELECT id, name, members, contact, hidden, created FROM teams ORDER BY id")
    for t in teams:
        t["members"] = json.loads(t["members"])
        t["submissions"] = store.q("SELECT id, filename, at, status, error, result FROM submissions WHERE team=? ORDER BY id DESC", (t["id"],))
        for x in t["submissions"]:
            x["result"] = json.loads(x["result"]) if x["result"] else None
    return {"teams": teams}


def admin_zip():
    """Each team's best and latest filter, for the final test on the robot."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as z:
        lines = ["team,members,contact,best_submission,best_score,latest_submission"]
        for t in admin_teams()["teams"]:
            subs = t["submissions"]
            done = [x for x in subs if x["status"] == "done"]
            best = min(done, key=lambda x: x["result"]["score"]) if done else None
            folder = re.sub(r"[^\w.-]+", "_", t["name"])
            for label, x in (("best", best), ("latest", subs[0] if subs else None)):
                if x:
                    original = glob.glob(os.path.join(store.folder, "filters", f"{x['id']}.upload.*"))
                    if original:
                        z.write(original[0], f"{folder}/{label}_{x['id']}_{x['filename']}")
            lines.append(",".join(['"%s"' % t["name"], '"%s"' % "; ".join(t["members"]), '"%s"' % t["contact"],
                                   str(best["id"]) if best else "", f"{best['result']['score']:.3f}" if best else "", str(subs[0]["id"]) if subs else ""]))
        z.writestr("teams.csv", "\n".join(lines) + "\n")
    return Response(buffer.getvalue(), media_type="application/zip", headers={"Content-Disposition": 'attachment; filename="filters.zip"'})


def admin_action(body):
    if body.get("rescore") == "all":
        store.x("UPDATE submissions SET status='queued', error=NULL WHERE status IN ('done','failed')")
    elif body.get("rescore"):
        store.x("UPDATE submissions SET status='queued', error=NULL WHERE id=?", (int(body["rescore"]),))
    if "hide" in body:
        store.x("UPDATE teams SET hidden=? WHERE id=?", (int(bool(body.get("hidden", True))), int(body["hide"])))
    return {"ok": True}


def self_test():
    """Run a do-nothing filter through the sandbox once, so a server that cannot sandbox never starts."""
    import tempfile
    folder = tempfile.mkdtemp(prefix="filter_selftest_")
    with open(os.path.join(folder, "filter.py"), "w") as f:
        f.write("def correct(image, info):\n    return image\n")
    os.chmod(folder, 0o755)
    os.chmod(os.path.join(folder, "filter.py"), 0o644)
    try:
        test = TeamFilter(folder)
        out = test(np.zeros((8, 8, 3), np.uint8), {"wells": {}, "radius": {}, "plastic": [226, 222, 216]})
        test.close()
        assert out.shape == (8, 8, 3)
    except Exception as exc:
        raise SystemExit(f"The sandbox does not work on this server: {exc}\n"
                         "On Ubuntu 23.10 or newer, bubblewrap needs an AppArmor rule: see site/README.md (Install).") from None
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def build_app():
    global store
    store = Store(STATE)
    if not os.path.exists(os.path.join(PHOTOS, "index.json")):
        raise SystemExit(f"No leaderboard photos in {PHOTOS}: copy the leaderboard folder there (see site/README.md)")
    if len(ADMIN_PASSWORD) < 10:
        raise SystemExit("Set FILTER_SITE_ADMIN_PASSWORD (10+ characters)")
    if SANDBOX != "none" and not shutil.which("bwrap"):
        raise SystemExit("Install bubblewrap first (sudo apt install bubblewrap): uploaded code must run in a sandbox")
    self_test()
    threading.Thread(target=worker, daemon=True, name="scoring").start()

    def api(fn, auth="team"):
        async def handler(request: Request):
            try:
                body = {}
                if request.method == "POST":
                    raw = await request.body()
                    if len(raw) > 100_000:
                        raise ValueError("too large")
                    body = json.loads(raw or b"{}")
                s = who(request) if auth else None
                if auth == "admin" and not s["admin"]:
                    raise PermissionError("Organisers only.")
                client = request.client.host if request.client else "?"
                if client in ("127.0.0.1", "::1") and request.headers.get("x-forwarded-for"):
                    client = request.headers["x-forwarded-for"].split(",")[-1].strip()
                out = await run_in_threadpool(fn, s, body, client)
                return out if isinstance(out, Response) else JSONResponse(out, headers={"Cache-Control": "no-store"})
            except PermissionError as exc:
                return JSONResponse({"error": str(exc)}, status_code=401)
            except Exception as exc:
                return JSONResponse({"error": str(exc) or type(exc).__name__}, status_code=400)
        return handler

    async def upload_route(request: Request):
        """The file itself is the request body (up to 50 MB), so a zip with a model needs no re-encoding."""
        try:
            s = who(request)
            raw = b""
            async for chunk in request.stream():
                raw += chunk
                if len(raw) > scoring.MAX_ZIP:
                    raise ValueError("Up to 50 MB for a zip.")
            out = await run_in_threadpool(submit, s, request.query_params.get("filename", ""), raw)
            return JSONResponse(out)
        except PermissionError as exc:
            return JSONResponse({"error": str(exc)}, status_code=401)
        except Exception as exc:
            return JSONResponse({"error": str(exc) or type(exc).__name__}, status_code=400)

    page = os.path.join(SITE, "static", "index.html")
    routes = [
        Route("/", lambda r: FileResponse(page, headers={"Cache-Control": "no-cache"})),
        Route("/api/config", api(lambda *_: {"signup_code": bool(SIGNUP_CODE), "per_hour": PER_HOUR, "per_day": PER_DAY,
                                            "repository": "https://github.com/souhilsid/SDL-Filter-Challenge"}, auth=None)),
        Route("/api/leaderboard", api(lambda *_: board(), auth=None)),
        Route("/api/register", api(lambda _s, b, c: register(b, c), auth=None), methods=["POST"]),
        Route("/api/signin", api(lambda _s, b, c: sign_in(b, c), auth=None), methods=["POST"]),
        Route("/api/signout", api(lambda s, _b, _c: sign_out(s)), methods=["POST"]),
        Route("/api/me", api(lambda s, _b, _c: my_team(s))),
        Route("/api/submit", upload_route, methods=["POST"]),
        Route("/api/admin/teams", api(lambda *_: admin_teams(), auth="admin")),
        Route("/api/admin/filters.zip", api(lambda *_: admin_zip(), auth="admin")),
        Route("/api/admin/action", api(lambda _s, b, _c: admin_action(b), auth="admin"), methods=["POST"]),
    ]
    return Starlette(routes=routes)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(build_app(), host=os.environ.get("FILTER_SITE_HOST", "127.0.0.1"), port=int(os.environ.get("PORT", "8960")))
