"""Rebuild the six-period model table from four NYPL CSVs and the frozen duplicate-edge audit.

The edge list is an explicit input: this replay does not recreate the historical MinHash search.
Every field is compared with the shipped training table before a new copy is written.
"""
from collections import defaultdict
from datetime import date
from pathlib import Path
import csv
import gzip
import hashlib
import html
import json
import re
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "model/data"
RAW = DATA / "raw"
PERIODS = json.loads((ROOT / "model/experiments/round3/protocol.json").read_text()) 


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as src:
        yield from csv.DictReader(src)


def name(value):
    text = html.unescape(unicodedata.normalize("NFKC", value)).casefold()
    text = "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))
    return " ".join(re.findall(r"[^\W\d_]+", text))


def main():
    manifest = json.loads((RAW / "download_manifest.json").read_text(encoding="utf-8-sig"))
    for entry in manifest["members"]:
        with (RAW / entry["name"]).open("rb") as stream:
            assert hashlib.file_digest(stream, "sha256").hexdigest() == entry["sha256"], entry["name"]
    page = {r["id"]: r["menu_id"] for r in rows(RAW / "MenuPage.csv")}
    dish = {r["id"]: name(r["name"]) for r in rows(RAW / "Dish.csv")}
    docs = defaultdict(set)
    for r in rows(RAW / "MenuItem.csv"):
        mid, term = page.get(r["menu_page_id"]), dish.get(r["dish_id"])
        if mid and term:
            docs[mid].add(term)
    parent = {}

    def root(i):
        parent.setdefault(i, i)
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for edge in rows(DATA / "audit/duplicate_group_edges.csv"):
        a, b = (root(int(edge[k])) for k in ("menu_id_a", "menu_id_b"))
        parent[max(a,b)] = min(a,b)
    actual = {}
    for m in rows(RAW / "Menu.csv"):
        mid = m["id"]
        try:
            y = date.fromisoformat(m["date"]).year
        except ValueError:
            continue
        if not (1800 <= y <= 2021 and docs.get(mid)):
            continue
        label = next(l for l, (a,b) in zip(PERIODS["labels"], PERIODS["periods"]) if a <= y <= b)
        text = "\n".join(sorted(docs[mid]))
        actual[mid] = dict(menu_id=mid, date=m["date"], year=str(y), decade=str(10*(y//10)),
                           provisional_period=label, status=m["status"], location=m["location"], sponsor=m["sponsor"],
                           eligible="True", exclusion_reason="", n_unique_dishes=str(len(docs[mid])),
                           n_word_tokens=str(len(text.split())), text_sha256=hashlib.sha256(text.encode()).hexdigest(),
                           duplicate_group=f"g{root(int(mid))}", text=text)
    with gzip.open(DATA / "processed/menus_model.csv.gz", "rt", encoding="utf-8-sig", newline="") as stream:
        ref = csv.DictReader(stream)
        fields = ref.fieldnames
        ids = []
        different = defaultdict(list)
        for r in ref:
            mid = r["menu_id"]
            ids.append(mid)
            for k in fields:
                if actual.get(mid, {}).get(k) != r[k]:
                    different[k].append(mid)
    if different or set(ids) != actual.keys() or len(ids) != len(actual):
        raise ValueError({k:(len(v),v[:4]) for k,v in different.items()} | {"rows": len(actual)})
    out = ROOT / "generated/data/menus_model.csv.gz"
    out.parent.mkdir(parents=True,exist_ok=True)
    with gzip.open(out, "wt", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(actual[i] for i in ids)
    print(f"{len(ids):,} rows and all {len(fields)} fields match the frozen training table: {out}")


if __name__ == "__main__":
    main()
