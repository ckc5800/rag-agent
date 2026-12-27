"""NEIGHBOR_WINDOW A/B — 반복 재측정 (config.py에 명시된 미완 TODO).

첫 측정(51문항 × 2회를 두 번, GENERATE_TOP_N=3 조건)은 전체 정답률에서
재현되지 않았다(75%→80%, 74%→75%, 편차 ±6%p 안). 다만 두 실행 모두
같은 방향(aggregation·temporal 개선)이었다 — "반복을 늘려 다시 재는 것이
다음 순서"로 남겨 둔 TODO를 여기서 마무리한다. 지금은 GENERATE_TOP_N=5가
기본이라 그 조건에서 다시 잰다(예전 측정은 TOP_N=3 시절).

    python eval/ab_neighbor_window.py                # 0 vs 1, 각 2회
    python eval/ab_neighbor_window.py --repeat 3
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

DEFAULT_RESULTS = Path(__file__).parent / "results_ab_neighbor_window.json"


def run_condition(cases: list[dict], window: int, repeat: int) -> dict:
    from graph import build_graph

    # TYPE_ROUTING이 기본 켜져 있어(2026-08~) aggregation 질문은 실행 중
    # route.ROUTES가 NEIGHBOR_WINDOW를 1로 강제 오버라이드한다 — 여기서
    # 재는 건 "전역 기본값을 얼마로 할까"이지 라우팅 자체가 아니므로,
    # 오버라이드가 이 전역값 스윕을 덮어쓰지 않도록 끈다.
    config.TYPE_ROUTING = False
    config.NEIGHBOR_WINDOW = window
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
            # 이 손잡이의 기록된 부작용이 "refusal 20/20 → 18/20" 이었다 —
            # 정답률만 세면 거부와 환각을 맞바꾼 것이 안 보인다.
            refused[q] += bool(REFUSAL.search(normalize_punctuation(answer)))
            answers.setdefault(q, answer)
        print(f"    window={window} {i + 1}/{repeat} 완료", flush=True)
    return {"tally": tally, "refused": refused, "answers": answers,
            "median_sec": sorted(secs)[len(secs) // 2]}


def main() -> int:
    # 윈도우에서 stdout 을 파일로 넘기면 cp949 가 된다. 한국어 요약표를
    # 찍으므로 재설정하지 않으면 멀쩡한 측정이 출력 단계에서 죽는다.
    # **parse_args 앞**에 둔다 — argparse 는 --help 를 그 안에서 바로
    # 찍으므로, 뒤에 두면 도움말의 한국어가 그대로 터진다.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")

    ap = argparse.ArgumentParser(description="NEIGHBOR_WINDOW A/B")
    ap.add_argument("--values", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--repeat", type=int, default=2)
    # 기본 경로는 옛 모델 시절의 커밋된 기록이다 — 덮어쓰지 않게 따로 받는다.
    ap.add_argument("--out", type=Path, default=DEFAULT_RESULTS)
    args = ap.parse_args()


    cases = json.loads(EVAL_SET.read_text(encoding="utf-8"))
    n = len(cases) * args.repeat
    # 환경 지문은 **조건 루프가 config를 변형하기 전에** 찍는다 — 나중에
    # 찍으면 마지막 조건의 값이 기록돼 실행 조건을 오해하게 된다.
    env = run_metadata()
    print(f"{len(cases)}문항 × {len(args.values)}조건 × {args.repeat}회 "
          f"(model={env['llm_model']}, GENERATE_TOP_N={config.GENERATE_TOP_N})\n")

    # **조건이 끝날 때마다 저장한다** — 마지막 조건에서 죽으면 앞의 조건들도
    # 같이 날아간다(ab_prompt_variant 가 560회를 다 돌고 요약 print 의
    # 인코딩에서 터져 전량을 잃은 사례).
    def snapshot(done: dict) -> None:
        args.out.write_text(json.dumps(
            {"env": env, "repeat": args.repeat, "complete": list(done),
             "generate_top_n": env["params"]["GENERATE_TOP_N"],
             "conditions": {str(v): {
                 "accuracy": round(
                     sum(done[v]["tally"].values()) / n * 100, 1),
                 "median_sec": round(done[v]["median_sec"], 2),
                 "per_question": dict(done[v]["tally"]),
                 "refused_per_question": dict(done[v]["refused"]),
                 "first_answers": done[v]["answers"]} for v in done}},
            ensure_ascii=False, indent=2), encoding="utf-8")

    out = {}
    for v in args.values:
        print(f"── NEIGHBOR_WINDOW = {v} ──")
        out[v] = run_condition(cases, v, args.repeat)
        snapshot(out)
        print(f"    중간 저장 ({len(out)}/{len(args.values)} 조건)", flush=True)

    print(f"\n{'유형':<12} " + "".join(f"W={v:<8}" for v in args.values))
    types = sorted({c.get("type", "fact") for c in cases})
    for t in types:
        qs = [c["question"] for c in cases if c.get("type", "fact") == t]
        row = f"{t:<12} "
        for v in args.values:
            hit = sum(out[v]["tally"][q] for q in qs)
            row += f"{hit:>3}/{len(qs) * args.repeat:<9}"
        print(row)

    print()
    # 거부가 정답인 문항에서의 거부는 성공, 나머지에서는 전부 실패 — 합쳐
    # 세면 이 손잡이가 어느 쪽을 깎았는지 안 보인다.
    want = [c for c in cases if c.get("expect_refusal")]
    dont = [c for c in cases if not c.get("expect_refusal")]
    for v in args.values:
        total = sum(out[v]["tally"].values())
        r_want = sum(out[v]["refused"][c["question"]] for c in want)
        r_dont = sum(out[v]["refused"][c["question"]] for c in dont)
        print(f"W={v}: 정답률 {total / n * 100:.0f}% ({total}/{n}) · "
              f"지연 중앙값 {out[v]['median_sec']:.1f}s · "
              f"거부: 거부가정답 {r_want}/{len(want) * args.repeat}, "
              f"나머지 {r_dont}/{len(dont) * args.repeat}")

    if len(args.values) == 2:
        a, b = args.values
        print(f"\nW={a} → W={b} 에서 뒤집힌 문항:")
        for c in cases:
            q = c["question"]
            d = out[b]["tally"][q] - out[a]["tally"][q]
            if d:
                print(f"  {'↑' if d > 0 else '↓'} ({c.get('type')}) "
                      f"{out[a]['tally'][q]}/{args.repeat} → "
                      f"{out[b]['tally'][q]}/{args.repeat}  {q[:44]}")

    print(f"\n저장: {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
