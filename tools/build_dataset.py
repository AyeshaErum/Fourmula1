"""Build the challenge dataset from the lab's original zip files.

    python tools/build_dataset.py SOURCE_FOLDER

SOURCE_FOLDER holds the six original zips (three production runs, three 24-hour recordings). Writes:
    data/            the public dataset (pushed to GitHub)
    leaderboard/     the photos kept back for the leaderboard (never pushed; copied to the leaderboard server)

Every photo keeps its original pixels: nothing is re-encoded.
"""
import csv
import glob
import io
import json
import os
import re
import shutil
import sys
import tempfile
import zipfile
from datetime import datetime, timedelta, timezone

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
from scoring import delta_e, read_wells  # noqa: E402

JUMP = 6.0  # a well that reads this far (dE00) from the other frames of the same capture, seconds apart, is an anomaly


def real_anomalies(folder, centres, radius):
    """Frames where a hand, a reflection or the camera spoiled a well: compared with the other frames of the capture."""
    frames = sorted(glob.glob(os.path.join(folder, "frame-*.jpg")))
    reads = {os.path.basename(f)[6:8]: read_wells(np.asarray(Image.open(f).convert("RGB")), centres, radius) for f in frames}
    out = {}
    for w in WELLS:
        middle = np.median([r[w] for r in reads.values()], axis=0)
        for n, r in reads.items():
            if delta_e(r[w], middle) > JUMP:
                out.setdefault(n, []).append(w)
    return out
WELLS = [f"{r}{c}" for r in "ABCD" for c in range(1, 7)]
PUBLIC_FRAMES, HIDDEN_FRAMES = ("01", "05", "10"), ("03", "08")
PLASTIC = [226, 222, 216]  # bare plate plastic in a well-lit photo: a reference every filter may use

PRODUCTION = {  # colour -> zip name start, folder of the reference photo, notes
    "green": ("Green_Physical_Production", "replicates", "Reference: ten wells of the target recipe, prepared one by one."),
    "orange": ("Orange_Physical_Production", "target-check", "Reference: five wells of the target recipe. The orange is close to the "
               "top of the camera's red range."),
    "blue": ("Blue_Physical_Production", "target-check", "Reference: four wells of the target recipe. Before trial 17 the plate was "
             "emptied and washed; trials 17 to 24 reused wells A3 to B6, so their liquid may be slightly diluted."),
}
STABILITY = {  # colour -> zip name start, hours during which the liquid itself stays the same, notes
    "green": ("Grass_Green", 24, "Paused overnight; the camera grid was re-measured at frame 53."),
    "orange": ("Pumpkin_Orange", 8, "After about 8 hours the paint settles in the wells (pale patches): that is a real change, "
               "so only the first 8 hours count as 'same liquid'. The red channel is often at 255."),
    "blue": ("Petroleum_Blue", 24, "The camera was moved twice (frames 20 and 99) and the grid re-measured: same liquids, new view."),
}


def stamp(text):
    m = re.search(r"(\d{8})T(\d{6})", text)
    return datetime.strptime("".join(m.groups()), "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc).isoformat() if m else None


def grid(folder):
    for name in ("frozen-grid.json", "latest-grid.json", os.path.join("..", "..", "hud-grid.json"), os.path.join("..", "..", "camera-grid.json"),
                 os.path.join("..", "..", "..", "camera-grid.json")):
        path = os.path.normpath(os.path.join(folder, name))
        if os.path.exists(path):
            g = json.load(open(path, encoding="utf-8"))
            g = g.get("grid", g)
            if "wells" in g:
                return {w: [int(round(v)) for v in g["wells"][w]] for w in WELLS}, int(g.get("sample_radius", 30))
    raise FileNotFoundError(f"no well grid for {folder}")


def copy_frames(src, dst_public, dst_hidden, public, hidden):
    out = {"public": [], "hidden": []}
    for kind, dst, names in (("public", dst_public, public), ("hidden", dst_hidden, hidden)):
        os.makedirs(dst, exist_ok=True)
        for n in names:
            f = os.path.join(src, f"frame-{n}.jpg") if len(n) == 2 else os.path.join(os.path.dirname(src), n)
            if os.path.exists(f):
                shutil.copyfile(f, os.path.join(dst, os.path.basename(f)))
                out[kind].append(os.path.basename(f))
    return out


def production(colour, root, pub, hid, index, hidden_index):
    zname, ref_dir, note = PRODUCTION[colour]
    run = glob.glob(os.path.join(root, "runtime", "*"))[0]
    evidence = json.load(open(os.path.join(root, "reports", "verified_evidence.json"), encoding="utf-8"))
    target = evidence["target"]
    recipe = [target["recipe"][k] for k in ("vol_r", "vol_y", "vol_b", "vol_w")]
    captures = []
    for r in glob.glob(os.path.join(run, "**", "readings.json"), recursive=True):
        folder = os.path.dirname(r)
        wells = sorted({w for x in json.load(open(r, encoding="utf-8")) for w in x.get("rgb", {})})
        if "production-history" in folder or "camera-only-recalculation" in folder or "stocks" in folder:
            continue
        captures.append({"folder": folder, "wells": wells, "time": stamp(os.path.basename(folder))})
    liquids = {f"{colour}:reference": {"recipe": recipe, "is_target_recipe": True, "what": "reference wells, measured before production"}}
    reference = [c for c in captures if os.sep + ref_dir + os.sep in c["folder"]][0]
    rows = sorted(evidence["rows"], key=lambda r: r["trial"])
    filled_by_trial = []
    for row in rows:
        well = row["well"]
        when = stamp(str(row.get("photo") or "")) if colour != "orange" else None
        options = [c for c in captures if c["wells"] == [well] and c is not reference]
        if when:
            chosen = [c for c in options if c["time"] == when] or options
        else:  # orange: the photo field points at the final re-measurement; use the logged capture time instead
            logged = datetime.fromisoformat(str(row["original_capture"])).replace(tzinfo=None) - timedelta(hours=3)  # lab clock: UTC+3
            chosen = sorted(options, key=lambda c: abs((datetime.fromisoformat(c["time"]).replace(tzinfo=None) - logged).total_seconds()))
        cap = chosen[0]
        print(f"  {colour} trial {row['trial']:2d} {well} {row['recipe']} -> photo {cap['time'][11:19]}")
        captures.remove(cap)
        lid = f"{colour}:trial-{row['trial']:02d}"
        liquids[lid] = {"recipe": list(row["recipe"]), "is_target_recipe": list(row["recipe"]) == recipe, "trial": row["trial"],
                        "stage": row.get("stage"), "logged_delta_e00": round(float(row["delta_e00"]), 3)}
        filled_by_trial.append((cap["time"], well, lid, cap))
    final = [c for c in captures if len(c["wells"]) > 10]
    # what is in each well when each photo was taken
    wash_time = filled_by_trial[16][0] if colour == "blue" else None

    def contents(at):
        now = {}
        for t, well, lid, _ in filled_by_trial:
            if t <= at:
                now[well] = lid
        if wash_time and at >= wash_time:  # all sixteen wells were emptied; eight of them were filled again
            now = {w: lid for t, w, lid, _ in filled_by_trial[16:] if t <= at}
        return {w: l for w, l in now.items() if l}

    shots = [("reference", reference, {w: f"{colour}:reference" for w in reference["wells"]})]
    shots += [(f"trial-{liquids[lid]['trial']:02d}-{well}", cap, contents(t)) for t, well, lid, cap in filled_by_trial]
    for cap in final:
        shots.append(("final-plate", cap, {w: l for w, l in contents(cap["time"]).items() if w in cap["wells"]}))
    name = f"production_{colour}"
    for label, cap, inside in shots:
        centres, radius = grid(cap["folder"])
        files = copy_frames(cap["folder"], os.path.join(pub, name, label), os.path.join(hid, name, label), PUBLIC_FRAMES, HIDDEN_FRAMES)
        spoiled = real_anomalies(cap["folder"], {w: tuple(xy) for w, xy in centres.items()}, radius)
        entry = {"set": name, "id": f"{name}/{label}", "time": cap["time"], "wells": centres, "radius": radius, "liquids": inside}
        for kind, book in (("public", index), ("hidden", hidden_index)):
            book["photos"] += [dict(entry, file=f"{name}/{label}/{f}", anomalies=spoiled.get(f[6:8], [])) for f in files[kind]]
        if spoiled:
            print(f"  anomalies in {name}/{label}: " + ", ".join(f"frame {n}: {len(w)} wells" for n, w in sorted(spoiled.items())))
    index["sets"][name] = {"kind": "production", "colour": colour, "target_recipe_RYBW": recipe, "target_hex_logged": target["hex"],
                           "notes": note}
    index["liquids"].update(liquids)
    hidden_index["liquids"].update(liquids)


def stability(colour, root, pub, hid, index, hidden_index):
    zname, hours, note = STABILITY[colour]
    readings = glob.glob(os.path.join(root, "03_CSV_Telemetry_Logs", "*raw_well_readings.csv"))[0]
    rows = list(csv.DictReader(open(readings, encoding="utf-8-sig")))
    frames = {}
    for r in rows:
        frames.setdefault(int(r["Frame_Num"]), {"time": r["Timestamp_ISO"], "hours": float(r["Active_Elapsed_Hr"]), "wells": {}, "r": int(float(r["ROI_Radius_Px"]))})
        frames[int(r["Frame_Num"])]["wells"][r["Well"]] = [int(float(r["Center_X"])), int(float(r["Center_Y"]))]
    files = sorted(glob.glob(os.path.join(root, "02_Raw_Camera_Frames", "*.jpg")))
    name = f"stability_{colour}"
    for n, f in enumerate(files, 1):
        info = frames.get(n)
        if not info or len(info["wells"]) != 24:
            continue
        public, hidden = n % 2 == 0, n % 6 == 3  # every other frame is public; one an hour is kept back
        if not (public or hidden):
            continue
        dst = os.path.join(pub if public else hid, name)
        os.makedirs(dst, exist_ok=True)
        out = f"frame-{n:03d}.jpg"
        shutil.copyfile(f, os.path.join(dst, out))
        stable = info["hours"] <= hours
        entry = {"set": name, "id": f"{name}/frame-{n:03d}", "file": f"{name}/{out}", "time": info["time"], "hours": round(info["hours"], 3), "anomalies": [],
                 "wells": info["wells"], "radius": info["r"], "liquids": {w: f"{colour}-24h:{w}" for w in WELLS} if stable else {}}
        (index if public else hidden_index)["photos"].append(entry)
    index["sets"][name] = {"kind": "stability", "colour": colour, "frames": "one every 10 minutes for 24 hours",
                           "same_liquid_for_hours": hours, "notes": note}
    for w in WELLS:
        index["liquids"][f"{colour}-24h:{w}"] = hidden_index["liquids"][f"{colour}-24h:{w}"] = {"what": f"well {w} of the 24-hour plate"}


def main(source):
    pub, hid = os.path.join(ROOT, "data"), os.path.join(ROOT, "leaderboard")
    for d in (pub, hid):
        shutil.rmtree(d, ignore_errors=True)
    index = {"about": "see data/README.md", "plastic_rgb": PLASTIC, "sets": {}, "liquids": {}, "photos": []}
    hidden_index = {"plastic_rgb": PLASTIC, "sets": {}, "liquids": {}, "photos": []}
    with tempfile.TemporaryDirectory() as tmp:
        for colour, (start, *_rest) in PRODUCTION.items():
            z = glob.glob(os.path.join(source, start + "*.zip"))[0]
            zipfile.ZipFile(z).extractall(os.path.join(tmp, start))
            production(colour, os.path.join(tmp, start), pub, hid, index, hidden_index)
        for colour, (start, *_rest) in STABILITY.items():
            z = glob.glob(os.path.join(source, start + "*.zip"))[0]
            zipfile.ZipFile(z).extractall(os.path.join(tmp, start))
            stability(colour, glob.glob(os.path.join(tmp, start, "*"))[0], pub, hid, index, hidden_index)
    hidden_index["sets"] = index["sets"]
    json.dump(index, open(os.path.join(pub, "index.json"), "w", encoding="utf-8"), indent=1)
    json.dump(hidden_index, open(os.path.join(hid, "index.json"), "w", encoding="utf-8"), indent=1)
    print(f"public: {len(index['photos'])} photos, kept back for the leaderboard: {len(hidden_index['photos'])} photos")


if __name__ == "__main__":
    main(sys.argv[1])
