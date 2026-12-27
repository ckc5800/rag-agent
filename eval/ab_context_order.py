"""CONTEXT_ORDER A/B — 반복 재측정 (config.py에 명시된 미완 TODO).

첫 측정(51문항 × 2회, 단일 실행)은 역순 74% / 정순 74% / 샌드위치 78%로
샌드위치가 앞섰지만 편차 ±6%p 안이었고 비교 유형이 반토막(comparison
역순 4/4→샌드위치 2/4 악화, enumeration 7/16→12/16 개선)이라 결론을 못
냈다. "반복을 늘려 다시 재는 것이 다음 순서"로 남겨 둔 TODO를 마무리한다.

    python eval/ab_context_order.py                     # reversed vs sandwich, 각 2회
    python eval/ab_context_order.py --values reversed ranked sandwich --repeat 3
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

DEFAULT_RESULTS = Path(__file__).parent / "results_ab_context_order.json"


def run_condition(cases: list[dict], order: str, repeat: int) -> dict:
    from graph import build_graph

    # TYPE_ROUTING이 기본 켜져 있어(2026-08~) enumeration 질문은 실행 중
    # route.ROUTES가 CONTEXT_ORDER를 sandwich로 강제 오버라이드한다 — 여기서
    # 재는 건 "전역 기본값을 뭘로 할까"이지 라우팅 자체가 아니므로,
    # 오버라이드가 이 전역값 스윕을 덮어쓰지 않도록 끈다.
    config.TYPE_ROUTING = False
    config.CONTEXT_ORDER = order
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
        print(f"    order={order} {i + 1}/{repeat} 완료", flush=True)
    return {"tally": tally, "refused": refused, "answers": answers,
            "median_sec": sorted(secs)[len(secs) // 2]}


def main() -> int:
    # 윈도우에서 stdout 을 파일로 넘기면 cp949 가 된다. 한국어 요약표를
    # 찍으므로 재설정하지 않으면 멀쩡한 측정이 출력 단계에서 죽는다.
    # **parse_args 앞**에 둔다 — argparse 는 --help 를 그 안에서 바로
    # 찍으므로, 뒤에 두면 도움말의 한국어가 그대로 터진다.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")

    ap = argparse.ArgumentParser(description="CONTEXT_ORDER A/B")
    ap.add_argument("--values", nargs="+", default=["reversed", "sandwich"])
    ap.add_argument("--repeat", type=int, default=2)
    # 기본 경로는 옛 모델 시절의 커밋된 기록이다 — 덮어쓰지 않게 따로 받는다.
    ap.add_argument("--out", type=Path, default=DEFAULT_RESULTS)
    args = ap.parse_args()


    cases = json.loads(EVAL_SET.read_text(encoding="utf-8"))
    n = len(cases) * args.repeat
    # 환경 지문은 **조건 루프가 config를 변형하기 전에** 찍는다.
    env = run_metadata()
    print(f"{len(cases)}문항 × {len(args.values)}조건 × {args.repeat}회 "
          f"(model={env['llm_model']})\n")

    # **조건이 끝날 때마다 저장한다** — 마지막 조건에서 죽으면 앞의 조건들도
    # 같이 날아간다(ab_prompt_variant 가 560회를 다 돌고 요약 print 의
    # 인코딩에서 터져 전량을 잃은 사례).
    def snapshot(done: dict) -> None:
        args.out.write_text(json.dumps(
            {"env": env, "repeat": args.repeat, "complete": list(done),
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
        print(f"── CONTEXT_ORDER = {v} ──")
        out[v] = run_condition(cases, v, args.repeat)
        snapshot(out)
        print(f"    중간 저장 ({len(out)}/{len(args.values)} 조건)", flush=True)

    print(f"\n{'유형':<12} " + "".join(f"{v:<12}" for v in args.values))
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
        print(f"{v}: 정답률 {total / n * 100:.0f}% ({total}/{n}) · "
              f"지연 중앙값 {out[v]['median_sec']:.1f}s · "
              f"거부: 거부가정답 {r_want}/{len(want) * args.repeat}, "
              f"나머지 {r_dont}/{len(dont) * args.repeat}")

    if len(args.values) == 2:
        a, b = args.values
        print(f"\n{a} → {b} 에서 뒤집힌 문항:")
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
