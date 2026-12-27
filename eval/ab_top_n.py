"""GENERATE_TOP_N A/B — top-3 컷오프가 병목인가.

진단(eval/diagnose.py)에서 나온 사실:

    hybrid recall@3 = 83%,  recall@6 = 95%
    검색 기인 실패 6건의 gold rank = 4, 5, 5, 6, 5, 6  ← **전부 top-6 안**

즉 근거는 검색되는데 generate가 3개만 봐서 못 받는다. 반대로 6개를 넣으면
컨텍스트가 2배가 되어 소형 모델의 lost-in-the-middle에 걸린다(top-3으로
줄인 것이 원래 그 대응이었다). 어느 쪽이 큰지는 재봐야 안다.

**이 스윕은 qwen2.5:3b(CPU) 관측으로 5를 정했다.** 근거가 "긴 컨텍스트를
소형 모델이 못 본다"라서 모델을 키우면 전제가 바뀐다 — config.GENERATE_TOP_N
주석이 "모델을 키우면 3/4/5/6을 다시 스윕해야 한다"고 TODO로 남겨 뒀다.

    python eval/ab_top_n.py                 # 3 vs 6, 각 2회
    python eval/ab_top_n.py --values 3 4 6  # 4까지 포함
    python eval/ab_top_n.py --values 3 4 5 6 --repeat 1 \
        --out eval/results_ab_top_n_9b.json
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

DEFAULT_RESULTS = Path(__file__).parent / "results_ab_top_n.json"


def run_condition(cases: list[dict], top_n: int, repeat: int) -> dict:
    from graph import build_graph

    # 프로덕션 경로(graph.run)는 TYPE_ROUTING으로 질문 유형별 오버라이드를
    # 건다. 여기서는 graph.invoke를 직접 불러 그 경로를 우회하는데, 그게
    # **암묵적이면 위험하다** — 나중에 run()으로 바꾸는 순간 조용히 다른 것을
    # 재게 된다(ab_rewrite는 실제로 경로를 바꾸자 결론의 부호가 뒤집혔다).
    # 우회를 코드로 명시해 둔다.
    config.TYPE_ROUTING = False
    config.GENERATE_TOP_N = top_n     # context_docs가 호출 시점에 읽는다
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
            # top-6 의 알려진 부작용이 "거부 20/20 → 19/20(환각)" 이었다.
            # 정답률만 보면 그 교환이 안 보이므로 거부를 따로 센다.
            refused[q] += bool(REFUSAL.search(normalize_punctuation(answer)))
            answers.setdefault(q, answer)
        print(f"    top-{top_n} {i + 1}/{repeat} 완료", flush=True)
    return {"tally": tally, "refused": refused, "answers": answers,
            "median_sec": sorted(secs)[len(secs) // 2]}


def main() -> int:
    # 윈도우에서 stdout 을 파일로 넘기면 cp949 가 된다. 한국어 요약표를
    # 찍으므로 재설정하지 않으면 멀쩡한 측정이 출력 단계에서 죽는다.
    # **parse_args 앞**에 둔다 — argparse 는 --help 를 그 안에서 바로
    # 찍으므로, 뒤에 두면 도움말의 한국어가 그대로 터진다.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")

    ap = argparse.ArgumentParser(description="GENERATE_TOP_N A/B")
    ap.add_argument("--values", type=int, nargs="+", default=[3, 6])
    ap.add_argument("--repeat", type=int, default=2,
                    # argparse 는 help 문자열에 %-포매팅을 건다 — '%p' 는 잘못된 지정자라
                    # Python 3.14 부터 add_argument 시점에 ValueError 가 난다
                    # (이 스크립트가 통째로 안 돌던 원인). %% 로 이스케이프.
                    help="3B 런 편차가 ±6%%p라 1회로는 결론이 안 난다")
    # 기본 경로는 3b 시절 기록이다 — 덮어쓰지 않게 따로 받는다.
    ap.add_argument("--out", type=Path, default=DEFAULT_RESULTS)
    args = ap.parse_args()


    cases = json.loads(EVAL_SET.read_text(encoding="utf-8"))
    by_q = {c["question"]: c for c in cases}
    n = len(cases) * args.repeat
    # 환경 지문은 **조건 루프가 config.GENERATE_TOP_N을 변형하기 전에** 찍는다.
    env = run_metadata()
    print(f"{len(cases)}문항 × {len(args.values)}조건 × {args.repeat}회 "
          f"(model={env['llm_model']})\n")

    # **조건이 끝날 때마다 저장한다.** 4조건 스윕에서 마지막 조건이 죽으면
    # 앞의 세 조건(약 40분)도 같이 날아간다. 실제로 ab_prompt_variant 는
    # 560회를 다 돌고 요약 print 의 인코딩에서 터져 전량을 잃었다.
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
        print(f"── GENERATE_TOP_N = {v} ──")
        out[v] = run_condition(cases, v, args.repeat)
        snapshot(out)
        print(f"    중간 저장 ({len(out)}/{len(args.values)} 조건)", flush=True)

    print(f"\n{'유형':<12} " + "".join(f"top-{v:<8}" for v in args.values))
    types = sorted({c.get("type", "fact") for c in cases})
    for t in types:
        qs = [c["question"] for c in cases if c.get("type", "fact") == t]
        row = f"{t:<12} "
        for v in args.values:
            hit = sum(out[v]["tally"][q] for q in qs)
            row += f"{hit:>3}/{len(qs) * args.repeat:<9}"
        print(row)

    print()
    # 거부는 두 갈래 — 거부가 정답인 문항에서의 거부는 성공이고, 나머지에서는
    # 전부 실패다. 합쳐 세면 컷오프가 어느 쪽을 깎았는지 안 보인다.
    want = [c for c in cases if c.get("expect_refusal")]
    dont = [c for c in cases if not c.get("expect_refusal")]
    for v in args.values:
        total = sum(out[v]["tally"].values())
        r_want = sum(out[v]["refused"][c["question"]] for c in want)
        r_dont = sum(out[v]["refused"][c["question"]] for c in dont)
        print(f"top-{v}: 정답률 {total / n * 100:.0f}% ({total}/{n}) · "
              f"지연 중앙값 {out[v]['median_sec']:.1f}s · "
              f"거부: 거부가정답 {r_want}/{len(want) * args.repeat}, "
              f"나머지 {r_dont}/{len(dont) * args.repeat}")

    # 어떤 질문이 뒤집혔는지 — 이게 원인 규명의 핵심이다
    if len(args.values) == 2:
        a, b = args.values
        print(f"\ntop-{a} → top-{b} 에서 뒤집힌 문항:")
        for c in cases:
            q = c["question"]
            d = out[b]["tally"][q] - out[a]["tally"][q]
            if d:
                print(f"  {'↑' if d > 0 else '↓'} ({c.get('type')}) "
                      f"{out[a]['tally'][q]}/{args.repeat} → "
                      f"{out[b]['tally'][q]}/{args.repeat}  {q[:44]}")
    else:
        # 값이 셋 이상이면 "어디서 뒤집혔나" 가 쌍이 아니라 궤적이다.
        # 값에 따라 변한 문항만 추려 궤적을 그대로 찍는다 — 단조롭게 좋아지는
        # 문항과 가운데서 꺼지는 문항은 원인이 다르다.
        print("\n값에 따라 판정이 변한 문항 (궤적):")
        shown = 0
        for c in cases:
            q = c["question"]
            traj = [out[v]["tally"][q] for v in args.values]
            if len(set(traj)) > 1:
                shown += 1
                cells = " → ".join(f"{t}/{args.repeat}" for t in traj)
                print(f"  ({c.get('type')}) {cells}  {q[:44]}")
        print(f"  총 {shown}문항")

    print(f"\n저장: {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
