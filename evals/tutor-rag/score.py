"""Score the four Tutor arms against page-located, independently authored evidence."""
import argparse
import hashlib
import itertools
import json
import math
import random
import statistics
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ARMS = ["vector", "vector+rerank", "hybrid", "hybrid+rerank"]


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def text_sha256(path):
    """Hash the UTF-8 text with LF line endings, independent of the checkout."""
    return hashlib.sha256(path.read_text(encoding="utf-8").encode("utf-8")).hexdigest()


def frozen_inputs(out, cases):
    snapshot = load(out / "chunk-ids.json")
    index = load(out / "index.json")
    if (snapshot["version"] != 1 or snapshot["documentSha256"] != index["documentHash"]
            or snapshot["indexChunkHash"] != index["chunkHash"]):
        raise ValueError("Frozen inventory does not identify this PDF and Tutor index")
    ids = snapshot["chunkIds"]
    if (len(ids) != index["chunkCount"] or len(set(ids)) != len(ids)
            or any(not isinstance(cid, str) or not cid for cid in ids)):
        raise ValueError("Invalid frozen chunk inventory")
    id_hash = hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()
    if id_hash != snapshot["orderedIdsSha256"]:
        raise ValueError("Frozen chunk IDs or their order changed")
    parts = sorted((ROOT / "data").glob("part-*.json"))
    files = {f"data/{p.name}": p for p in parts}
    files.update({f"output/{name}": out / name for name in
                  ("qrels.json", "unmapped.json", "traces.jsonl")})
    if {name: text_sha256(p) for name, p in files.items()} != snapshot["inputSha256LF"]:
        raise ValueError("Frozen questions, qrels, unmapped references or traces changed")
    mapped = load(out / "qrels.json")
    if set(mapped) != {c["id"] for c in cases}:
        raise ValueError("Frozen qrels and question IDs differ")
    available = set(ids)
    for c in cases:
        groups = mapped[c["id"]]
        if [g["key"] for g in groups] != [r["key"] for r in c["required"]]:
            raise ValueError("Frozen qrels and required points differ: " + c["id"])
        for group in groups:
            for span in group["direct"] + group["partial"]:
                if not span or not set(span) <= available:
                    raise ValueError("Unknown or empty evidence span: " + c["id"])
    return snapshot, mapped


def norm(text):
    return "".join(unicodedata.normalize("NFKC", text).lower().split()).replace("\u00ad", "")


def page_windows(chunks):
    pages = defaultdict(list)
    for chunk in sorted(chunks, key=lambda c: c["position"]):
        for page in {r["page"] for r in chunk["regions"]}:
            pages[page].append((chunk["position"], chunk["id"], norm(chunk["text"])))
    return pages


def matches(ref, pages):
    target = norm(ref["quote"])
    if not target:
        raise ValueError("Empty evidence")
    chunks = pages.get(ref["page"], [])
    hits = {(cid,) for _, cid, text in chunks if target in text}
    for left, right in zip(chunks, chunks[1:]):
        if (right[0] == left[0] + 1 and (left[1],) not in hits
                and (right[1],) not in hits and target in left[2] + right[2]):
            hits.add((left[1], right[1]))
    # PDF reading order can differ between the book and the indexed text. An
    # audited locator names one literal per consecutive chunk needed for the
    # claim. The original page quote remains the human-readable reference.
    locators = [norm(s) for s in ref.get("indexQuotes", [])]
    if locators:
        if any(not s for s in locators):
            raise ValueError("Empty index locator")
        for start in range(len(chunks) - len(locators) + 1):
            window = chunks[start:start + len(locators)]
            if (window[-1][0] - window[0][0] == len(window) - 1
                    and all(s in item[2] for s, item in zip(locators, window))):
                hits.add(tuple(item[1] for item in window))
    return sorted(hits)


def evidence_map(cases, chunks):
    pages = page_windows(chunks)
    mapped, missing = {}, []
    for case in cases:
        groups = []
        for requirement in case["required"]:
            direct = set()
            partial = set()
            for label, result in [("evidence", direct), ("partialEvidence", partial)]:
                for ref in requirement.get(label, []):
                    spans = matches(ref, pages)
                    result.update(spans)
                    if not spans:
                        missing.append(dict(id=case["id"], key=requirement["key"], **ref))
            groups.append(dict(key=requirement["key"], direct=sorted(direct), partial=sorted(partial)))
        mapped[case["id"]] = groups
    return mapped, missing


def covered(groups, ids):
    available = set(ids)
    return [g["key"] for g in groups
            if any(available.issuperset(span) for span in g["direct"])]


def grades(groups):
    values = Counter()
    for group in groups:
        for span in group["partial"]:
            for cid in span:
                values[cid] = max(values[cid], 1)
        for span in group["direct"]:
            for cid in span:
                values[cid] = max(values[cid], 2 if len(span) == 1 else 1)
    return values


def dcg(values):
    return sum((2**v - 1) / math.log2(i + 2) for i, v in enumerate(values))


def score(row, case, groups):
    t = row["trace"]
    k = row["limit"]
    ranked = t["rankedIds"][:k]
    gain = grades(groups)
    ideal = dcg(sorted(gain.values(), reverse=True)[:k])
    n = len(groups)
    final = covered(groups, t["evidenceIds"])
    return dict(id=case["id"], split=case["split"], type=case["type"],
                scenario=row["scenario"], arm=row["mode"] + ("+rerank" if row["rerank"] else ""),
                k=k, rerankStatus=t["rerank"], latencyMs=t["durationMs"], tokens=t["contextTokens"],
                poolSize=len(t["fusedIds"]), rerankInputs=len(t["fusedIds"]) if row["rerank"] else 0,
                recall20=len(covered(groups, t["fusedIds"][:20])) / n if n else None,
                recallPool=len(covered(groups, t["fusedIds"])) / n if n else None,
                ndcg=dcg([gain[cid] for cid in ranked]) / ideal if ideal else None,
                coverage=len(final) / n if n else None, complete=int(len(final) == n) if n else None,
                covered=final, missing=[g["key"] for g in groups if g["key"] not in final])


def percentile(values, p):
    values = sorted(values)
    return values[math.ceil(p*len(values))-1]


def aggregate(rows):
    stats = dict(n=len(rows), answerable=sum(r["coverage"] is not None for r in rows),
                 ndcgScored=sum(r["ndcg"] is not None for r in rows))
    for key in ["recall20", "recallPool", "coverage", "complete", "ndcg", "poolSize", "tokens", "rerankInputs"]:
        values = [r[key] for r in rows if r[key] is not None]
        stats[key] = statistics.mean(values) if values else None
    for p in [50, 95]:
        stats[f"p{p}Ms"] = percentile([r["latencyMs"] for r in rows], p / 100)
    stats["rerankStatuses"] = dict(Counter(r["rerankStatus"] for r in rows))
    return stats


def paired(rows, left, right):
    def by_id(arm):
        return {r["id"]: r for r in rows if r["arm"] == arm and r["coverage"] is not None}
    a, b = by_id(left), by_id(right)
    if a.keys() != b.keys():
        raise ValueError("Unpaired comparison")
    rng = random.Random(1173)
    result = {}
    for metric in ["coverage", "complete", "ndcg", "recall20"]:
        diffs = [b[i][metric] - row[metric] for i, row in a.items()
                 if row[metric] is not None and b[i][metric] is not None]
        if not diffs:
            continue
        boots = [sum(rng.choices(diffs, k=len(diffs))) / len(diffs) for _ in range(2000)]
        result[metric] = dict(delta=statistics.mean(diffs),
                              ci95=[percentile(boots, .025), percentile(boots, .975)],
                              win=sum(d > 0 for d in diffs), loss=sum(d < 0 for d in diffs))
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "output")
    ap.add_argument("--validate-only", action="store_true")
    ap.add_argument("--frozen-qrels", action="store_true",
                    help="Verify the released inventory and score using its saved evidence mapping")
    args = ap.parse_args()
    out = args.out
    cases = list(itertools.chain.from_iterable(load(path) for path in sorted((ROOT / "data").glob("part-*.json"))))
    indexed = {c["id"]: c for c in cases}
    counts = Counter((c["split"], bool(c["required"])) for c in cases)
    if len(indexed) != 100 or counts != {("test", True): 72, ("test", False): 8,
                                         ("dev", True): 18, ("dev", False): 2}:
        raise ValueError(f"Unexpected benchmark distribution {counts}")
    if args.frozen_qrels:
        _, mapped = frozen_inputs(out, cases)
        missing = load(out / "unmapped.json")
    else:
        mapped, missing = evidence_map(cases, load(out / "chunks.json"))
        save(out / "qrels.json", mapped)
        save(out / "unmapped.json", missing)
    unexpected = [ref for ref in missing if not ref.get("indexLoss")]
    if unexpected:
        raise ValueError(f"Unreviewed unmapped evidence (first 6): {unexpected[:6]}")
    if args.validate_only:
        return
    traces = [json.loads(line) for line in (out / "traces.jsonl").read_text(encoding="utf-8-sig").splitlines() if line]
    scores = [score(r, indexed[r["id"]], mapped[r["id"]]) for r in traces]
    keys = {(r["id"], r["scenario"], r["arm"]) for r in scores}
    scenarios = ["unanchored", "anchored"]
    expected = set(itertools.product(indexed, scenarios, ARMS))
    if len(keys) != len(scores) or keys != expected:
        raise ValueError(f"Incomplete or duplicate runs: {len(scores)} rows, {len(expected-keys)} missing")
    save(out / "scores.json", scores)
    report = {}
    for split in ("dev", "test"):
        for scenario in scenarios:
            rows = [r for r in scores if r["split"] == split and r["scenario"] == scenario]
            report[f"{split}/{scenario}"] = {
                "arms": {arm: aggregate([r for r in rows if r["arm"] == arm]) for arm in ARMS},
                "types": {kind: {arm: aggregate([r for r in rows if r["type"] == kind and r["arm"] == arm])
                                 for arm in ARMS} for kind in sorted({r["type"] for r in rows})},
                "paired": {f"{b} minus {a}": paired(rows, a, b) for a,b in
                           [(ARMS[0], ARMS[1]), (ARMS[2], ARMS[3]), (ARMS[0], ARMS[2]), (ARMS[1], ARMS[3])]}
            }
    save(out / "metrics.json", report)


if __name__ == "__main__":
    main()
