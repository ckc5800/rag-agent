"""융합을 겨룬다 — 벡터가 이미 찾아 둔 근거를 RRF가 떨어뜨리고 있는가.

`probe_coverage_depth.py` 가 §27 의 네 번째 갈래(검색 쪽)를 열어 보니
현행이 못 올리는 6문항 중 **5문항은 벡터 목록 25위 안에, 그중 4문항은
11위 안에** 근거가 있었다. BM25 는 같은 근거를 36, 53, 80위에 두거나
아예 못 찾았다. 즉 이 6문항에서 검색기는 근거에 닿아 있고 **융합이
떨어뜨린다.**

왜 떨어지는지는 RRF 의 산수에 있다. score = Σ 1/(K+rank), K=60 이면

    벡터 6위만            1/66              = 0.0152
    벡터 3위 + BM25 3위   1/63 + 1/63       = 0.0317

한쪽에서만 잡힌 문서는 **양쪽에서 중간 등수로 잡힌 문서를 이길 수 없다.**
TOP_K=6 이면 융합 입력이 12개뿐이라, 양쪽에 걸친 문서가 6개만 있어도
벡터 6위는 밀려난다. 이건 K 를 조절해 풀리는 문제가 아닐 수 있다 —
K 를 줄이면 상위 등수의 가중이 커져 6위는 **더** 불리해지고, K 를 키우면
전부 평평해져 결국 합의 수가 이긴다. 그래서 산수로 끝내지 않고 잰다.

**왜 기존 RRF_K 스윕으로는 이게 안 보였는가.** 그 측정(§ RRF_K 스윕)은
KLUE-RE 120문항과 원 코퍼스 14문항에서 **recall@k** 로 쟀다. recall@k 는
"gold 청크를 하나라도 올렸는가"라서, 지금 막혀 있는 문항들처럼 앵커가
둘 이상 모여야 답이 되는 경우 부분 회수를 성공으로 센다 —
`eval_coverage.py` 가 따로 쓰여진 이유 그 자체다. 같은 손잡이라도
**이 결함을 볼 수 있는 지표 위에서는 한 번도 안 쟀다.**

**계측기를 먼저 고정한다.** 질문마다 검색을 한 번만 돌려 벡터, BM25
원본 목록을 받아 두고, 융합만 오프라인으로 다시 계산한다. 그래야 같은
검색 결과 위에서 융합끼리만 비교된다. 다만 "오프라인으로 다시 계산"이
프로덕션과 어긋나면 이 측정 전체가 무효이므로, K=60 RRF 결과가
`hybrid_search()` 의 출력과 **문서 단위로 같은지** 문항마다 확인하고
하나라도 어긋나면 중단한다.

대조군을 셋 둔다 — 벡터 단독, BM25 단독, 무작위. 융합이 단독보다
나은지부터 확인하지 않으면 "융합을 고쳤다"가 무슨 뜻인지 알 수 없다.

    python eval/sweep_fusion.py
    python eval/sweep_fusion.py --rrf-k 1 5 10 60 200
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import config  # noqa: E402
import eval_coverage as cov  # noqa: E402
import graph  # noqa: E402
from graph import _load_indexes, hybrid_search, rrf_fuse, wants_history  # noqa: E402
from runmeta import run_metadata  # noqa: E402

EVAL_SET = Path(__file__).parent / "eval_set.json"
RESULTS = Path(__file__).parent / "results_fusion.json"


def interleave(lists: list[list], n: int) -> list:
    """목록을 한 칸씩 번갈아 뽑는다 — 각 검색기에 자리를 보장하는 융합.

    RRF 와 정반대 성향이다. RRF 는 '양쪽이 동의한 문서'를 올리고,
    번갈아 뽑기는 '각 검색기의 최상위'를 올린다. 중복은 먼저 나온 쪽을
    남긴다(rrf_fuse 의 by_key.setdefault 와 같은 규칙).
    """
    out, seen = [], set()
    for i in range(max((len(x) for x in lists), default=0)):
        for lst in lists:
            if i < len(lst):
                k = lst[i]
                if k not in seen:
                    seen.add(k)
                    out.append(k)
                    if len(out) == n:
                        return out
    return out


def quota(vec: list, kw: list, n_vec: int, n: int) -> list:
    """벡터에 n_vec자리를 먼저 주고 나머지를 BM25로 채운다."""
    out, seen = [], set()
    for lst, take in ((vec, n_vec), (kw, n)):
        for k in lst:
            if k in seen:
                continue
            seen.add(k)
            out.append(k)
            if len(out) >= take:
                break
        if len(out) >= n:
            break
    return out[:n]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rrf-k", type=int, nargs="+",
                    default=[1, 5, 10, 20, 30, 60, 100, 200, 1000])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=str(RESULTS))
    args = ap.parse_args()

    raw = json.loads(EVAL_SET.read_text(encoding="utf-8"))
    with open(config.CHUNKS_PATH, encoding="utf-8") as f:
        chunks = [json.loads(line)["page_content"] for line in f]

    cases, skipped = [], 0
    for c in raw:
        sets = c.get("gold_anchor_sets") or (
            [[a] for a in c["gold_anchors"]] if c.get("gold_anchors") else None)
        if not sets:
            skipped += 1
            continue
        cases.append({"question": c["question"], "type": c.get("type", "fact"),
                      "paths": [[cov.anchor_chunks(a, chunks) for a in p]
                                for p in sets]})
    if args.limit:
        cases = cases[:args.limit]
    n = config.TOP_K
    print(f"{len(cases)}문항 (거부 {skipped}문항 제외) | 청크 {len(chunks)}개 "
          f"| 컷오프 {n}\n")

    vectorstore, bm25 = _load_indexes()
    rows, mismatch = [], 0
    for i, c in enumerate(cases, 1):
        q = c["question"]
        # 프로덕션과 **같은** 목록 준비. hybrid_search 의 보관본 분기 그대로.
        hide_old = (graph._has_superseded and config.VERSION_FILTER
                    and not wants_history(q))
        k = n * 2 if hide_old else n
        bm25.k = k
        lists = [vectorstore.similarity_search(q, k=k), bm25.invoke(q)]
        if hide_old:
            lists = [[d for d in lst if not d.metadata.get("superseded")][:n]
                     for lst in lists]
        vec, kw = lists

        # ---- 계측기 고정: K=60 재계산 == hybrid_search() ----
        was = config.RRF_K
        config.RRF_K = 60
        mine = [d.metadata.get("chunk_index") for d in rrf_fuse([vec, kw])]
        config.RRF_K = was
        prod = [d.metadata.get("chunk_index") for d in hybrid_search(q)]
        if mine != prod:
            mismatch += 1
            print(f"[불일치] {q[:48]}\n    재계산 {mine}\n    프로덕션 {prod}")

        vi = [d.metadata.get("chunk_index") for d in vec]
        ki = [d.metadata.get("chunk_index") for d in kw]
        orders = {}
        for K in args.rrf_k:
            config.RRF_K = K
            orders[f"rrf@{K}"] = [d.metadata.get("chunk_index")
                                  for d in rrf_fuse([vec, kw])]
        config.RRF_K = was
        orders["벡터 단독"] = vi[:n]
        orders["BM25 단독"] = ki[:n]
        orders["번갈아"] = interleave([vi, ki], n)
        for nv in (3, 4, 5):
            orders[f"벡터{nv}+BM25{n - nv}"] = quota(vi, ki, nv, n)

        rows.append({
            "question": q, "type": c["type"],
            "satisfied": {name: cov.score(c["paths"], set(o))[0]
                          for name, o in orders.items()},
            "best_cov": {name: round(cov.score(c["paths"], set(o))[1], 3)
                         for name, o in orders.items()},
        })
        if i % 20 == 0:
            print(f"  {i}/{len(cases)}", flush=True)

    if mismatch:
        raise SystemExit(f"\n계측기 불일치 {mismatch}문항 — 융합 비교를 중단한다. "
                         "오프라인 재계산이 프로덕션 경로와 다르면 "
                         "아래 표는 전부 무의미하다.")
    print(f"\n계측기 확인: {len(rows)}문항 전부 rrf@60 재계산 == hybrid_search()\n")

    names = list(rows[0]["satisfied"])
    cov.KS = [n]
    rand = cov.baseline([{"paths": c["paths"]} for c in cases],
                        len(chunks))[f"@{n}"]["satisfied"]
    prod_name = "rrf@60"
    base_ok = {r["question"] for r in rows if r["satisfied"][prod_name]}
    base_no = {r["question"] for r in rows if not r["satisfied"][prod_name]}

    print(f"===== satisfied@{n} (무작위 기준선 {rand}%) =====")
    print(f"  {'융합':<18}{'satisfied':>11}{'(문항)':>9}{'구제':>6}{'망가짐':>8}")
    summary = {}
    for name in names:
        ok = {r["question"] for r in rows if r["satisfied"][name]}
        resc, brok = len(ok & base_no), len(base_ok - ok)
        summary[name] = {
            "satisfied_pct": round(len(ok) / len(rows) * 100, 1),
            "satisfied_n": len(ok), "rescued": sorted(ok & base_no),
            "broken": sorted(base_ok - ok),
            "mean_best_cov": round(
                sum(r["best_cov"][name] for r in rows) / len(rows), 3),
        }
        star = "  ← 현행" if name == prod_name else ""
        print(f"  {name:<18}{summary[name]['satisfied_pct']:>10}%"
              f"{len(ok):>8}{resc:>6}{brok:>8}{star}")

    print(f"\n===== 현행이 못 올린 {len(base_no)}문항을 구제한 융합 =====")
    for name in names:
        r_ = summary[name]["rescued"]
        if r_:
            print(f"  {name}: {len(r_)}문항 구제, {len(summary[name]['broken'])}문항 망가짐")
            for q in r_:
                print(f"      + {q[:56]}")

    by_type = Counter(r["type"] for r in rows)
    Path(args.out).write_text(json.dumps({
        "env": run_metadata(),
        "params": {"cutoff": n, "rrf_k_values": args.rrf_k,
                   "n_cases": len(rows), "n_chunks": len(chunks),
                   "skipped_refusal": skipped,
                   "instrument_check": "rrf@60 == hybrid_search() 전 문항"},
        "random_baseline_satisfied_pct": rand,
        "summary": summary, "by_type": dict(by_type), "cases": rows,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n저장: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
