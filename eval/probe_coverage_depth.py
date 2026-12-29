"""검색 갈래의 상한 — 근거가 **컷오프 아래**인지 **아예 안 잡히는지**.

§27 이 미탐 50.4% 의 네 번째 갈래로 "애초에 답할 수 있는 문맥을 더 자주
올리기(검색 쪽)"를 적어 두고 `satisfied@6 95%` 하나만 근거로 "여지가
작음" 이라고 썼다. 그건 추론이지 측정이 아니다. 95% 가 작다는 말은

  ① 남은 5% 가 몇 문항인지
  ② 그 문항들이 종단에서 실제로 틀리는지
  ③ 틀린다면 **검색을 어떻게 바꿔야** 닿는지

중 어느 것도 말해 주지 않는다. ①②는 기록 조인으로 끝나고(0 GPU),
③만 재면 된다.

**왜 기존 커버리지 기록으로는 ③을 못 보는가.** `eval_coverage.py` 는
`hybrid_search()` 를 부르는데 `rrf_fuse` 가 `config.TOP_K`(=6)에서 자른다.
즉 기록된 `retrieved` 는 길이가 6 이라 **7위 아래를 볼 수 없다.** 근거가
7위에 있어서 못 쓰는 것과 코퍼스 어디에서도 안 잡히는 것이 같은 MISS 로
기록돼 있었다. 둘은 처방이 정반대다 — 전자는 리랭커, k 확대로 닿고,
후자는 검색기나 청킹을 갈아야 한다.

그래서 세 겹으로 잰다:

    ① 대조(TOP_K=6)   현행 경로 그대로. satisfied@6 이 기록된 95% 를
                      재현해야 한다. 재현 못 하면 아래 두 겹은 못 믿는다
    ② 깊이(TOP_K=50)  융합 목록을 50까지 받아 satisfied@k 곡선. 단, k를
                      키우면 후보 목록이 깊어져 **융합 자체가 달라진다**
                      (results_top_k.json: TOP_K 6→20 에서 recall@5 91→84%).
                      그래서 이 곡선은 "현행 순위의 연장"이 아니라
                      "그 설정에서의 커버리지"다
    ③ 도달(각 100)    벡터, BM25 **원본 목록** 100위까지에서 앵커가
                      몇 위에 있는가. 융합과 무관한 "검색기가 이 근거에
                      닿기는 하는가" 의 답

대조군: 같은 k 에서 무작위로 뽑았을 때의 기댓값(eval_coverage.baseline).
k=50 이면 878청크 중 50개라 무작위도 공짜로 오르는 구간이라 필요하다.

    python eval/probe_coverage_depth.py
    python eval/probe_coverage_depth.py --depth 50 --raw-depth 100
"""
import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import config  # noqa: E402
import eval_coverage as cov  # noqa: E402
from graph import _load_indexes, hybrid_search, wants_history  # noqa: E402
from runmeta import run_metadata  # noqa: E402

EVAL_SET = Path(__file__).parent / "eval_set.json"
RESULTS = Path(__file__).parent / "results_coverage_depth.json"
NEVER = 10**6          # "이 목록 안에는 없음" 을 정렬 가능한 수로


def first_satisfied(paths: list[list[set[int]]], order: list[int]) -> int:
    """어느 한 경로가 **완전히** 충족되는 가장 이른 깊이(1-based). 없으면 NEVER.

    앵커 하나는 여러 청크에 걸릴 수 있고 그중 아무거나 하나면 충족이므로,
    앵커의 비용은 '그 앵커를 담은 청크가 목록에 처음 나오는 깊이'다.
    경로의 비용은 앵커들의 최댓값(전부 모여야 하므로), 질문의 비용은
    경로들의 최솟값(아무 경로나 하나면 되므로)이다.
    """
    pos = {c: i + 1 for i, c in enumerate(order)}
    best = NEVER
    for path in paths:
        need = 0
        for cand in path:
            d = min((pos[c] for c in cand if c in pos), default=NEVER)
            need = max(need, d)
            if need >= NEVER:
                break
        best = min(best, need)
    return best


def missing_anchors(path: list[set[int]], names: list[str],
                    order: list[int]) -> list[str]:
    pos = {c: i + 1 for i, c in enumerate(order)}
    return [a for cand, a in zip(path, names)
            if not any(c in pos for c in cand)]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--depth", type=int, default=50,
                    help="융합 목록을 몇 위까지 받을지 (TOP_K 치환)")
    ap.add_argument("--raw-depth", type=int, default=100,
                    help="벡터, BM25 원본 목록을 몇 위까지 볼지")
    ap.add_argument("--limit", type=int, default=0, help="앞 N문항만 (연습용)")
    ap.add_argument("--cutoffs", type=int, nargs="*",
                    default=[8, 10, 12, 15, 20],
                    help="컷오프 자체를 올려 본다 — TOP_K=c 로 돌려 satisfied@c")
    ap.add_argument("--out", default=str(RESULTS))
    args = ap.parse_args()

    raw = json.loads(EVAL_SET.read_text(encoding="utf-8"))
    with open(config.CHUNKS_PATH, encoding="utf-8") as f:
        chunks = [json.loads(line)["page_content"] for line in f]

    cases, skipped = [], 0
    for c in raw:
        sets = c.get("gold_anchor_sets")
        if not sets:
            if c.get("gold_anchors"):
                sets = [[a] for a in c["gold_anchors"]]
            else:
                skipped += 1              # 거부 문항 — gold 가 정의되지 않는다
                continue
        cases.append({
            "question": c["question"], "type": c.get("type", "fact"),
            "names": sets,
            "paths": [[cov.anchor_chunks(a, chunks) for a in p] for p in sets],
        })
    if args.limit:
        cases = cases[:args.limit]
    print(f"{len(cases)}문항 (거부 {skipped}문항 제외) | 청크 {len(chunks)}개")
    print(f"융합 깊이 {args.depth} | 원본 깊이 {args.raw_depth}\n")

    vectorstore, bm25 = _load_indexes()
    cutoff = config.TOP_K                 # 현행 컷오프 — 대조 패스에 쓴다
    rows = []
    for i, c in enumerate(cases, 1):
        q = c["question"]

        config.TOP_K = cutoff             # ① 대조 — 현행 경로 그대로
        ctrl = [d.metadata.get("chunk_index") for d in hybrid_search(q)]

        config.TOP_K = args.depth         # ② 깊이 — 같은 융합, 더 깊게
        deep = [d.metadata.get("chunk_index") for d in hybrid_search(q)]

        # ③ 도달 — 융합 전 원본 목록. 보관본 필터는 현행과 같은 조건으로 건다.
        hide_old = (getattr(__import__("graph"), "_has_superseded")
                    and config.VERSION_FILTER and not wants_history(q))
        vec = vectorstore.similarity_search(q, k=args.raw_depth)
        bm25.k = args.raw_depth
        kw = bm25.invoke(q)
        if hide_old:
            vec = [d for d in vec if not d.metadata.get("superseded")]
            kw = [d for d in kw if not d.metadata.get("superseded")]
        vec_idx = [d.metadata.get("chunk_index") for d in vec]
        kw_idx = [d.metadata.get("chunk_index") for d in kw]

        row = {
            "question": q, "type": c["type"], "n_paths": len(c["paths"]),
            "ctrl_rank": first_satisfied(c["paths"], ctrl),
            "deep_rank": first_satisfied(c["paths"], deep),
            "vector_rank": first_satisfied(c["paths"], vec_idx),
            "bm25_rank": first_satisfied(c["paths"], kw_idx),
            "union_rank": first_satisfied(
                c["paths"], list(dict.fromkeys(vec_idx + kw_idx))),
            "deep_list": deep,
        }
        if row["ctrl_rank"] > cutoff:     # 현행에서 못 올린 문항만 상세히
            row["missing"] = {
                "vector": [missing_anchors(p, n, vec_idx)
                           for p, n in zip(c["paths"], c["names"])],
                "bm25": [missing_anchors(p, n, kw_idx)
                         for p, n in zip(c["paths"], c["names"])],
            }
        rows.append(row)

        mark = "OK  " if row["ctrl_rank"] <= cutoff else "MISS"
        def fmt(v):
            return "  -" if v >= NEVER else f"{v:>3}"
        print(f"[{mark}] 융합{fmt(row['deep_rank'])} 벡터{fmt(row['vector_rank'])}"
              f" BM25{fmt(row['bm25_rank'])} | {q[:40]}")
    config.TOP_K = cutoff

    # ---- 곡선 ----
    ks = sorted({1, 3, 5, 6, 8, 10, 15, 20, 30, 40, args.depth})
    ks = [k for k in ks if k <= args.depth]
    cov.KS = ks
    base = cov.baseline([{"paths": c["paths"]} for c in cases], len(chunks))
    curve = {}
    for k in ks:
        n = sum(1 for r in rows if r["deep_rank"] <= k)
        curve[f"@{k}"] = {
            "satisfied_pct": round(n / len(rows) * 100, 1), "satisfied_n": n,
            "random_pct": base[f"@{k}"]["satisfied"],
        }

    ctrl_ok = sum(1 for r in rows if r["ctrl_rank"] <= cutoff)
    print(f"\n===== ① 대조 (TOP_K={cutoff}, 현행) =====")
    print(f"  satisfied@{cutoff} = {round(ctrl_ok / len(rows) * 100)}% "
          f"({ctrl_ok}/{len(rows)})  ← 기록된 95% 를 재현해야 한다")

    print(f"\n===== ② 깊이 곡선 (TOP_K={args.depth}) =====")
    print(f"  {'k':>4}{'satisfied':>11}{'(문항)':>9}{'무작위':>8}")
    for k in ks:
        c_ = curve[f"@{k}"]
        print(f"  {k:>4}{c_['satisfied_pct']:>10}%{c_['satisfied_n']:>8}"
              f"{c_['random_pct']:>7}%")

    stuck = [r for r in rows if r["ctrl_rank"] > cutoff]
    print(f"\n===== ③ 현행에서 못 올린 {len(stuck)}문항의 도달 =====")
    buckets = Counter()
    for r in stuck:
        if r["deep_rank"] < NEVER:
            b = f"융합 {args.depth}위 안 (컷오프 아래)"
        elif r["union_rank"] < NEVER:
            b = f"원본 {args.raw_depth}위 안, 융합 밖"
        elif r["vector_rank"] < NEVER or r["bm25_rank"] < NEVER:
            b = "한쪽 검색기만 도달"
        else:
            b = f"어느 목록 {args.raw_depth}위 안에도 없음"
        buckets[b] += 1
        r["bucket"] = b
        def f2(v):
            return "없음" if v >= NEVER else str(v)
        print(f"  [{b}] ({r['type']}) 융합={f2(r['deep_rank'])} "
              f"벡터={f2(r['vector_rank'])} BM25={f2(r['bm25_rank'])}")
        print(f"      {r['question'][:60]}")
        if r.get("missing"):
            for j, (mv, mb) in enumerate(zip(r["missing"]["vector"],
                                             r["missing"]["bm25"])):
                if mv or mb:
                    print(f"      경로{j + 1} 못 찾은 앵커 — "
                          f"벡터 {mv or '-'} / BM25 {mb or '-'}")
    print("\n  분류:", dict(buckets))

    # ---- ④ 컷오프를 올리면? ----
    # ②의 곡선은 TOP_K=depth 한 설정 안에서 k를 움직인 것이라 "컷오프를 c로
    # 바꾼 시스템"이 아니다. TOP_K를 키우면 후보 목록이 깊어져 융합 자체가
    # 달라지므로, 실제로 쓸 설정은 **TOP_K=c 로 돌려 satisfied@c** 를 봐야
    # 한다. 둘을 같은 것으로 읽으면 ②가 과대평가가 된다.
    cutoffs = {}
    if args.cutoffs:
        print(f"\n===== ④ 컷오프 자체를 올리면 (TOP_K=c 로 재실행) =====")
        print(f"  {'TOP_K':>6}{'satisfied@TOP_K':>17}{'(문항)':>8}"
              f"{'구제':>6}{'망가짐':>8}")
        base_ok = {r["question"] for r in rows if r["ctrl_rank"] <= cutoff}
        print(f"  {cutoff:>6}{round(ctrl_ok / len(rows) * 100, 1):>16}%"
              f"{ctrl_ok:>7}{0:>6}{0:>8}   ← 현행")
        for c_ in args.cutoffs:
            config.TOP_K = c_
            ok = set()
            for case in cases:
                order = [d.metadata.get("chunk_index")
                         for d in hybrid_search(case["question"])]
                if first_satisfied(case["paths"], order) <= c_:
                    ok.add(case["question"])
            config.TOP_K = cutoff
            resc = sorted(ok - base_ok)
            brok = sorted(base_ok - ok)
            cutoffs[str(c_)] = {
                "satisfied_n": len(ok),
                "satisfied_pct": round(len(ok) / len(rows) * 100, 1),
                "rescued": resc, "broken": brok}
            print(f"  {c_:>6}{cutoffs[str(c_)]['satisfied_pct']:>16}%"
                  f"{len(ok):>7}{len(resc):>6}{len(brok):>8}")
            for q in resc:
                print(f"           + 구제 {q[:52]}")
            for q in brok:
                print(f"           - 망가짐 {q[:52]}")

    by_type = defaultdict(list)
    for r in rows:
        by_type[r["type"]].append(r)

    Path(args.out).write_text(json.dumps({
        "env": run_metadata(),
        "params": {"cutoff": cutoff, "depth": args.depth,
                   "raw_depth": args.raw_depth, "n_cases": len(rows),
                   "n_chunks": len(chunks), "skipped_refusal": skipped},
        "control": {"k": cutoff, "satisfied_n": ctrl_ok,
                    "satisfied_pct": round(ctrl_ok / len(rows) * 100, 1)},
        "curve": curve,
        "cutoffs": cutoffs,
        "buckets": dict(buckets),
        "by_type": {t: {"n": len(s),
                        "ctrl_ok": sum(1 for r in s
                                       if r["ctrl_rank"] <= cutoff)}
                    for t, s in by_type.items()},
        "cases": rows,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n저장: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
