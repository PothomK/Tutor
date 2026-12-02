"""Validate saved results and freeze inputs for a finished benchmark run."""
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from score import ARMS, ROOT, evidence_map, frozen_inputs, load, save, text_sha256


def verify():
    out = ROOT / "output"
    parts = sorted((ROOT / "data").glob("part-*.json"))
    cases = {c["id"]: c for part in parts for c in load(part)}
    full_path = out / "chunks.json"
    index = load(out / "index.json")
    if full_path.exists():
        records = load(full_path)
        chunks = {c["id"] for c in records}
        if len(chunks) != len(records) or len(chunks) != index["chunkCount"]:
            raise ValueError("Full snapshot has duplicate or missing chunk IDs")
        # run.ts writes JSON.stringify(snapshot) plus one line ending.
        payload = full_path.read_text(encoding="utf-8").removesuffix("\n")
        if hashlib.sha256(payload.encode("utf-8")).hexdigest() != index["chunkHash"]:
            raise ValueError("Full snapshot differs from the Tutor index manifest")
        mapped, unmapped = evidence_map(cases.values(), records)
        if (json.loads(json.dumps(mapped)) != load(out / "qrels.json")
                or unmapped != load(out / "unmapped.json")):
            raise ValueError("Rebuilt qrels differ from the saved mapping")
        provenance = dict(mode="full-text", evidenceMappingRecomputed=True,
                          verifiedChunksFileSha256=hashlib.sha256(full_path.read_bytes()).hexdigest())
        inventory_path = full_path
    else:
        snapshot, _ = frozen_inputs(out, cases.values())
        chunks = set(snapshot["chunkIds"])
        provenance = dict(mode="id-inventory", evidenceMappingRecomputed=False,
                          recordedPrivateChunksFileSha256=snapshot["sourceChunksFileSha256"],
                          verifiedOrderedIdsSha256=snapshot["orderedIdsSha256"])
        inventory_path = out / "chunk-ids.json"
    traces = [json.loads(line) for line in (out/"traces.jsonl").read_text(encoding="utf-8-sig").splitlines()]
    scores = load(out/"scores.json")
    keys, lessons, judges = set(), set(), set()
    candidate_orders = defaultdict(set)
    statuses = Counter()
    for r in traces:
        c = cases[r["id"]]
        t = r["trace"]
        arm = r["mode"] + ("+rerank" if r["rerank"] else "")
        k = (c["id"], arm, r["scenario"])
        valid = (k not in keys and arm in ARMS and r["scenario"] in ("anchored", "unanchored")
                 and r["query"] == c["chapter"]+" "+c["point"] and
                 bool(r["anchorIds"]) == (r["scenario"]=="anchored") and
                 set(r["anchorIds"]) <= chunks and set(t["vectorIds"]) <= chunks
                 and set(t["lexicalIds"]) <= chunks and
                 set(t["evidenceIds"]) <= chunks and len(set(t["evidenceIds"])) == len(t["evidenceIds"]) and
                 set(t["rankedIds"]) <= set(t["fusedIds"]) <= chunks and
                 t["contextTokens"] <= r["contextTokenBudget"] and
                 (r["rerank"] or t["rankedIds"] == t["fusedIds"]))
        if not valid:
            raise ValueError("Inconsistent trace "+str(k))
        keys.add(k)
        statuses[t["rerank"]] += 1
        candidate_orders[c["id"],r["mode"]].add(tuple(t["fusedIds"]))
        if c["split"] != "test" or r["scenario"] != "anchored":
            continue
        lesson = load(out/"lessons"/f"{c['id']}.{arm}.json")
        if lesson["evidenceIds"] != t["evidenceIds"] or lesson["arm"] != arm or lesson["id"] != c["id"]:
            raise ValueError("Lesson uses different retrieval evidence "+str(k))
        lessons.add((c["id"],arm))
        grades = load(out/"judgments"/(c["id"]+".json"))["grades"]
        if {g["arm"] for g in grades} != set(ARMS) or len(grades) != 4:
            raise ValueError("Invalid blind comparison "+c["id"])
        judges.add(c["id"])
    if ((len(keys),len(scores),len(lessons),len(judges)) != (800,800,320,80) or
            {(s["id"],s["arm"],s["scenario"]) for s in scores} != keys):
        raise ValueError("Incomplete benchmark")
    files = parts + [inventory_path] + [out/f for f in ("qrels.json","unmapped.json","anchor-map.json",
                                     "points.json","index.json","traces.jsonl","metrics.json","generation-metrics.json")]
    save(out/"verification.json", dict(cases=len(cases), chunks=len(chunks), retrievals=len(keys),
         lessons=len(lessons), blindComparisons=len(judges), rerankStatuses=dict(statuses),
         repeatedCandidateOrderDisagreements=sum(len(x)>1 for x in candidate_orders.values()),
         sourceVerification=provenance,
         sha256LF={p.relative_to(ROOT).as_posix(): text_sha256(p) for p in files}))


if __name__ == "__main__":
    verify()
