"""노드별 지연 프로파일 — corrective 루프가 비용을 얼마나 쓰는가.

이 저장소는 recall, 정답률, 판정기 정확도를 다 쟀지만 **시간 배분은 안 쟀다.**
그래서 지금까지 못 하던 계산이 하나 있다:

    grade 판정기 정확도 87%, 오탐 20%(= 충분한데 재검색으로 보냄)  ← 이미 측정
    corrective 루프가 구제한 문항 10개 중 1개                      ← 이미 측정
    corrective 루프가 먹는 지연                                    ← 없었다

세 번째가 있어야 "grade를 유지할 값이 있나"를 따질 수 있다. 이 스크립트가
그 숫자를 만든다. graph.timed가 State에 남기는 노드별 시간을 평가셋 전체에
대해 모은다.

**프로덕션 경로(graph.run)로 돈다** — 유형 라우팅까지 포함한 실제 비용을
재야 의미가 있다. 이 저장소는 경로를 바꿨더니 결론의 부호가 뒤집힌 적이
있다(ab_rewrite).

    python eval/profile_nodes.py                # 평가셋 전체 1회
    python eval/profile_nodes.py --limit 10     # 앞 10문항만
    python eval/profile_nodes.py --repeat 3     # 편차를 보려면
    python eval/profile_nodes.py --no-warmup    # 콜드 스타트를 일부러 잴 때

기본으로 질의 하나를 버려서 예열한다 — 인덱스 적재와 **모델 VRAM 적재**를
밀어내지 않으면 첫 질의의 콜드 스타트가 통째로 특정 노드의 지분이 된다.
처음 2문항 스모크에서 `grade 61.6% / 중앙값 24.9s` 가 나왔는데 전체 런의
질의당 지연은 5초대였다. 판정기가 느린 게 아니라 그 시점에 9B 가 올라간
것이고, 예열 없이 그 숫자로 "루프가 비싸다"를 결론 냈으면 틀렸을 것이다.
"""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import config  # noqa: E402
from evaluate import EVAL_SET, is_pass  # noqa: E402
from runmeta import run_metadata  # noqa: E402

RESULTS = Path(__file__).parent / "results_node_profile.json"

# corrective 루프에 속하는 노드. 재작성이 발동하면 retrieve가 한 번 더 도는데,
# timings는 누적이라 2회차 검색 비용이 retrieve 안에 섞여 있다 — 그래서 루프
# 비용은 "재작성이 발동한 질의"와 아닌 질의를 갈라서 봐야 정확하다.
LOOP_NODES = ("grade", "rewrite")


def _retrieve_passes(row: dict) -> int:
    """이 질의에서 retrieve가 몇 번 돌았는가 — 그래프 위상에서 유도한다.

    timings는 노드 이름 단위 누적이라 `retrieve: 9.4s`가 1회인지 2회인지
    구분이 안 된다. 계측기를 고쳐 호출 횟수를 따로 남기는 방법도 있지만
    State 모양이 바뀌고 저장된 결과 파일과 호환이 깨진다. 위상이 횟수를
    결정하므로 유도로 충분하다:

      retrieve → (needs_grading) → grade → (decide_next) → rewrite
               → (after_rewrite) → retrieve

    재작성이 r회면 재검색도 r회 — 단 rewrite가 쓸 만한 질의를 못 만들면
    (`rewrite_failed`) after_rewrite가 재검색을 건너뛰므로 1회에 머문다.
    """
    if row.get("rewrite_failed"):
        return 1
    return 1 + row.get("rewrites", 0)


def summarize(rows: list[dict]) -> dict:
    """질의별 timings 목록 → 노드별 통계와 루프 비용.

    루프 비용은 세 조각이고, 셋을 합쳐야 "MAX_REWRITES=0으로 두면 얼마가
    빠지는가"가 된다:

      ① grade  — **모든 질의가 내는 세금**. 재작성 여부와 무관하게 1회 돈다
                 (2회차 grade는 needs_grading이 이미 잘라냈다).
      ② rewrite — 재작성이 발동한 질의만.
      ③ 2회차 retrieve — ②와 함께 발생하는데 timings에서는 1회차와 같은
                 키에 섞여 있다. 호출 비용이 패스마다 같다고 보고 회차 수로
                 나눠 갈라낸다 — 이게 이 집계의 유일한 근사다.

    ③을 빼면 루프 비용이 과소 집계된다. 이 저장소의 손잡이 판정은 몇 %p
    차이로 갈린 적이 있어서, 과소 집계된 분모로 "유지할 값이 있나"를
    따지면 안 된다.
    """
    nodes = sorted({n for r in rows for n in r["timings"]})
    per_node = {
        n: sorted(r["timings"].get(n, 0.0) for r in rows) for n in nodes}
    total = sum(sum(v) for v in per_node.values())

    stats = {}
    for n, vals in per_node.items():
        s = sum(vals)
        stats[n] = {
            "total_sec": round(s, 2),
            "share_pct": round(s / total * 100, 1) if total else 0.0,
            "median_sec": round(statistics.median(vals), 3),
        }

    rewrote = [r for r in rows if r["rewrites"] > 0]
    plain = [r for r in rows if r["rewrites"] == 0]

    def med_total(rs):
        return round(statistics.median([sum(r["timings"].values()) for r in rs]), 2) \
            if rs else None

    # ③ 2회차 검색 — 질의별 retrieve 누적을 회차 수로 나눠 갈라낸다.
    extra_retrieve = sum(
        r["timings"].get("retrieve", 0.0) * (_retrieve_passes(r) - 1)
        / _retrieve_passes(r) for r in rows)
    loop_sec = sum(stats[n]["total_sec"] for n in LOOP_NODES if n in stats) \
        + extra_retrieve

    def med_off(rs):
        """루프를 끈 경우의 질의 지연 추정 중앙값 (①②③을 뺀 값)."""
        if not rs:
            return None
        vals = []
        for r in rs:
            t = r["timings"]
            passes = _retrieve_passes(r)
            vals.append(sum(t.values())
                        - t.get("grade", 0.0) - t.get("rewrite", 0.0)
                        - t.get("retrieve", 0.0) * (passes - 1) / passes)
        return round(statistics.median(vals), 2)

    return {
        "n_queries": len(rows),
        "nodes": stats,
        # grade+rewrite 만. 2회차 검색은 빠져 있다 — 아래 세 키와 함께 볼 것.
        "loop_share_pct": round(
            sum(stats[n]["share_pct"] for n in LOOP_NODES if n in stats), 1),
        "extra_retrieve_sec": round(extra_retrieve, 2),
        "extra_retrieve_share_pct": round(
            extra_retrieve / total * 100, 1) if total else 0.0,
        "loop_total_share_pct": round(loop_sec / total * 100, 1) if total else 0.0,
        "rewrite_rate_pct": round(len(rewrote) / len(rows) * 100, 1),
        "median_total_sec": med_total(rows),
        "median_total_when_rewrote": med_total(rewrote),
        "median_total_when_not": med_total(plain),
        # 반사실 추정 — 같은 질의를 MAX_REWRITES=0으로 돌렸을 때의 지연.
        # 추정이지 측정이 아니다. 실측은 eval/ab_rewrite.py 가 양쪽을 돌려서 낸다.
        "est_median_total_if_loop_off": med_off(rows),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="노드별 지연 프로파일")
    ap.add_argument("--limit", type=int, default=None, help="앞 N문항만")
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--no-warmup", action="store_true",
                    help="예열을 끈다 (콜드 스타트를 일부러 재고 싶을 때만)")
    args = ap.parse_args()

    from graph import build_graph, run, warmup

    cases = json.loads(EVAL_SET.read_text(encoding="utf-8"))
    if args.limit:
        cases = cases[:args.limit]

    graph = build_graph()

    # 예열 — 안 하면 첫 질의의 콜드 스타트가 통째로 특정 노드 지분이 된다.
    # 2문항 스모크에서 grade 중앙값 24.9s / 지분 61.6% 가 나왔는데, 이건
    # 판정기가 느린 게 아니라 **그 시점에 ollama 가 9B 를 VRAM 에 올린
    # 비용**이다(첫 LLM 호출이 grade 다). graph.warmup() 은 FAISS, BM25 만
    # 적재하므로 모델 적재까지 밀어내려면 질의를 한 번 통째로 버려야 한다.
    if not args.no_warmup:
        print("예열 중 (인덱스 + 모델 적재, 결과는 버림)...", flush=True)
        warmup()
        t0 = time.time()
        run(cases[0]["question"], graph=graph)
        print(f"  예열 {time.time() - t0:.1f}s\n", flush=True)

    rows = []
    print(f"{len(cases)}문항 × {args.repeat}회, 프로덕션 경로(graph.run)\n")
    for i in range(args.repeat):
        for case in cases:
            q = case["question"]
            t0 = time.time()
            state = run(q, graph=graph)
            rows.append({
                "question": q,
                "type": case.get("type", "fact"),
                "timings": state.get("timings") or {},
                "rewrites": state.get("rewrites", 0),
                # 재작성이 실패하면 재검색을 건너뛴다 — 2회차 검색 비용을
                # 갈라낼 때 이 플래그가 없으면 없는 검색을 빼게 된다.
                "rewrite_failed": bool(state.get("rewrite_failed")),
                "pass": is_pass(state["answer"], case),
                "wall_sec": round(time.time() - t0, 2),
            })
        print(f"  {i + 1}/{args.repeat} 완료", flush=True)

    s = summarize(rows)

    print(f"\n===== 노드별 배분 ({s['n_queries']}회 질의) =====")
    for n, st in sorted(s["nodes"].items(), key=lambda kv: -kv[1]["share_pct"]):
        print(f"  {n:16} {st['total_sec']:>8.2f}s  {st['share_pct']:>5.1f}%  "
              f"(중앙값 {st['median_sec']:.3f}s)")

    print(f"\n===== corrective 루프 비용 =====")
    print(f"  grade+rewrite 지분   {s['loop_share_pct']}%")
    print(f"  2회차 검색 지분      {s['extra_retrieve_share_pct']}%"
          f"  ({s['extra_retrieve_sec']}s)")
    print(f"  루프 전체 지분       {s['loop_total_share_pct']}%  "
          f"← MAX_REWRITES=0 이면 빠지는 몫")
    print(f"  재작성 발생률        {s['rewrite_rate_pct']}%")
    print(f"  질의 지연 중앙값     전체 {s['median_total_sec']}s")
    if s["median_total_when_rewrote"] is not None:
        print(f"                       재작성 O {s['median_total_when_rewrote']}s"
              f" / 재작성 X {s['median_total_when_not']}s")
    print(f"  루프 끈 경우 추정    {s['est_median_total_if_loop_off']}s"
          f"  (추정 — 실측은 eval/ab_rewrite.py)")
    print("\n  해석 지침: 비용(여기)과 편익(ab_rewrite)을 같이 놓고 판단할 것 —"
          "\n  MAX_REWRITES=0으로 두면 grade, rewrite, 2회차 검색이 통째로 빠진다."
          "\n  **편익 쪽 숫자의 출처를 먼저 확인할 것** — 저장된"
          "\n  results_ab_rewrite.json 은 qwen2.5:3b, 58청크 때의 것이고,"
          "\n  이 저장소는 '지금 없는 코퍼스의 숫자를 들고 다니다' 한 번"
          "\n  틀린 적이 있다(§25). 코퍼스가 다르면 비율을 만들지 말 것.")

    RESULTS.write_text(json.dumps({"env": run_metadata(), "summary": s,
                                   "rows": rows}, ensure_ascii=False, indent=2),
                       encoding="utf-8")
    print(f"\n저장: {RESULTS}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
