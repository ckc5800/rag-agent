"""전역 손잡이 **조합** A/B — 따로 좋았던 값이 합쳐도 좋은가.

qwen3.5:9b 재스윕(2026-12-27)에서 두 값이 각각 베이스라인보다 5문항 높게
나왔다(eval/results_ab_top_n_9b.json · results_ab_context_order_9b.json):

    GENERATE_TOP_N  5(현행) 121 → 6: 125
    CONTEXT_ORDER   reversed(현행) 120 → ranked: 125

**따로 좋았던 값을 합치면 좋아질 것이라는 가정은 이 저장소에서 이미 깨졌다**
(route.py 주석: "처음엔 W=1만 얹었더니 미측정 조합이 됐다"). 그래서 합친
조합을 직접 잰다. 네 조건을 **한 프로세스 안에서** 돌려, 단일 손잡이 조건이
같은 실행 안의 대조군이 되게 한다 — 스윕끼리 비교하면 실행 간 편차가 섞인다.

    python eval/ab_global_combo.py --repeat 1 --out eval/results_ab_combo_9b.json
"""
import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import config  # noqa: E402
from evaluate import (EVAL_SET, REFUSAL, is_pass,  # noqa: E402
                      normalize_punctuation)
from runmeta import run_metadata  # noqa: E402

DEFAULT_RESULTS = Path(__file__).parent / "results_ab_global_combo.json"

# 조건 이름 → 전역 손잡이 오버라이드. 빈 dict 가 현행 기본값이다.
COMBOS: dict[str, dict] = {
    "current": {},
    "top6": {"GENERATE_TOP_N": 6},
    "ranked": {"CONTEXT_ORDER": "ranked"},
    "top6_ranked": {"GENERATE_TOP_N": 6, "CONTEXT_ORDER": "ranked"},
}


def run_condition(cases: list[dict], name: str, repeat: int) -> dict:
    from graph import build_graph

    # 프로덕션 경로(graph.run)는 TYPE_ROUTING 으로 유형별 오버라이드를 건다.
    # 여기서 재는 것은 **전역 기본값**이므로 그 경로를 우회한다 — 우회를
    # 코드로 명시해 둔다(ab_rewrite 는 경로를 바꾸자 결론의 부호가 뒤집혔다).
    config.TYPE_ROUTING = False
    # 조건마다 네 손잡이를 **전부 다시 세팅**한다. 앞 조건이 남긴 값이
    # 다음 조건에 새는 것을 막는다(이 세션에서 서버 상태가 샌 사례가 둘 있다).
    config.GENERATE_TOP_N = 5
    config.CONTEXT_ORDER = "reversed"
    config.NEIGHBOR_WINDOW = 0
    for knob, value in COMBOS[name].items():
        setattr(config, knob, value)
    graph = build_graph()

    tally, refused, answers, secs = Counter(), Counter(), {}, []
    for i in range(repeat):
        for case in cases:
            q = case["question"]
            t0 = time.time()
            out = graph.invoke({"question": q, "query": q, "rewrites": 0})
            secs.append(time.time() - t0)
            answer = out["answer"]
            tally[q] += is_pass(answer, case)
            refused[q] += bool(REFUSAL.search(normalize_punctuation(answer)))
            answers.setdefault(q, answer)
        print(f"    {name} {i + 1}/{repeat} 완료", flush=True)
    return {"tally": tally, "refused": refused, "answers": answers,
            "median_sec": sorted(secs)[len(secs) // 2]}


def main() -> int:
    # 윈도우에서 stdout 을 파일로 넘기면 cp949 가 된다. 한국어 요약표를
    # 찍으므로 재설정하지 않으면 멀쩡한 측정이 출력 단계에서 죽는다.
    # **parse_args 앞**에 둔다 — argparse 는 --help 를 그 안에서 바로
    # 찍으므로, 뒤에 두면 도움말의 한국어가 그대로 터진다.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")

    ap = argparse.ArgumentParser(description="전역 손잡이 조합 A/B")
    ap.add_argument("--values", nargs="+", default=list(COMBOS))
    ap.add_argument("--repeat", type=int, default=1,
                    help="9b 는 같은 설정 3회 측정에서 140문항 중 1문항만 "
                         "갈렸다. 반복보다 조건을 늘리는 쪽이 낫다")
    ap.add_argument("--out", type=Path, default=DEFAULT_RESULTS)
    args = ap.parse_args()

    cases = json.loads(EVAL_SET.read_text(encoding="utf-8"))
    n = len(cases) * args.repeat
    env = run_metadata()
    print(f"{len(cases)}문항 × {len(args.values)}조건 × {args.repeat}회 "
          f"(model={env['llm_model']})\n")

    def snapshot(done: dict) -> None:
        args.out.write_text(json.dumps(
            {"env": env, "repeat": args.repeat, "complete": list(done),
             # 실행 지문은 조건 루프 **전에** 찍으므로 TYPE_ROUTING 값이
             # 실제 측정 조건과 다르다 — 우회 사실을 따로 적어 둔다.
             "type_routing_bypassed": True,
             "combos": {k: COMBOS[k] for k in done},
             "conditions": {k: {
                 "accuracy": round(sum(done[k]["tally"].values()) / n * 100, 1),
                 "median_sec": round(done[k]["median_sec"], 2),
                 "per_question": dict(done[k]["tally"]),
                 "refused_per_question": dict(done[k]["refused"]),
                 "first_answers": done[k]["answers"]} for k in done}},
            ensure_ascii=False, indent=2), encoding="utf-8")

    out = {}
    for name in args.values:
        print(f"── {name}  {COMBOS[name] or '(현행 기본값)'} ──")
        out[name] = run_condition(cases, name, args.repeat)
        snapshot(out)
        print(f"    중간 저장 ({len(out)}/{len(args.values)} 조건)", flush=True)

    print(f"\n{'유형':<12} " + "".join(f"{k:<14}" for k in args.values))
    for t in sorted({c.get("type", "fact") for c in cases}):
        qs = [c["question"] for c in cases if c.get("type", "fact") == t]
        row = f"{t:<12} "
        for k in args.values:
            hit = sum(out[k]["tally"][q] for q in qs)
            row += f"{hit:>3}/{len(qs) * args.repeat:<10}"
        print(row)

    print()
    want = [c for c in cases if c.get("expect_refusal")]
    dont = [c for c in cases if not c.get("expect_refusal")]
    for k in args.values:
        total = sum(out[k]["tally"].values())
        r_want = sum(out[k]["refused"][c["question"]] for c in want)
        r_dont = sum(out[k]["refused"][c["question"]] for c in dont)
        print(f"{k:<12}: 정답률 {total / n * 100:.0f}% ({total}/{n}) · "
              f"지연 중앙값 {out[k]['median_sec']:.1f}s · "
              f"거부: 거부가정답 {r_want}/{len(want) * args.repeat}, "
              f"나머지 {r_dont}/{len(dont) * args.repeat}")

    # 가산성 — 단일 손잡이 이득의 합과 조합의 이득을 직접 비교한다.
    if {"current", "top6", "ranked", "top6_ranked"} <= set(args.values):
        base = sum(out["current"]["tally"].values())
        a = sum(out["top6"]["tally"].values()) - base
        b = sum(out["ranked"]["tally"].values()) - base
        both = sum(out["top6_ranked"]["tally"].values()) - base
        print(f"\n가산성: top6 {a:+d} · ranked {b:+d} · 단순합 {a + b:+d} "
              f"vs 실제 조합 {both:+d}  → "
              f"{'상쇄' if both < min(a, b) else '가산에 못 미침' if both < a + b else '가산 이상'}")

    print(f"\n저장: {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
