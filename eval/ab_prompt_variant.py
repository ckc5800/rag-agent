"""GENERATE_PROMPT_VARIANT A/B — targeted 프롬프트의 첫 정량 실측.

targeted는 실측된 두 실패 패턴(열거 목록의 첫 항목만 답함, 같은 대상의
숫자가 여러 개일 때 범위 혼동)을 겨냥한 지시 두 줄을 프롬프트에 더한다.
"프롬프트를 늘려 소형 모델이 나빠지는 경우를 이미 겪었으므로 기본은
base로 두고 잰다"고만 남아 있고 실제 전체 평가셋 대조는 없었다.

permissive는 거부 조항 한 줄만 약하게 **교체**한 변형이다(줄을 늘리지 않는다).
qwen3:8b가 같은 조건에서 7b보다 15%p 낮았는데 잃은 문항의 대부분이 거부였고,
"능력이 아니라 거부 문턱" 이라는 가설이 코드에만 남아 있었다. 그 가설을 재려면
정답률만으로는 부족하다 — 거부가 **오답**으로 바뀌어도 정답률은 그대로다.
그래서 거부 여부를 따로 세고 전이 행렬을 찍는다.

    python eval/ab_prompt_variant.py                # base vs targeted, 각 2회
    python eval/ab_prompt_variant.py --repeat 3
    python eval/ab_prompt_variant.py --values base permissive \
        --out eval/results_ab_permissive_8b.json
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

DEFAULT_RESULTS = Path(__file__).parent / "results_ab_prompt_variant.json"


def run_condition(cases: list[dict], variant: str, repeat: int) -> dict:
    from graph import build_graph

    # 프로덕션 경로(graph.run)는 TYPE_ROUTING으로 질문 유형별 오버라이드를
    # 건다. 여기서는 graph.invoke를 직접 불러 그 경로를 우회하는데, 그게
    # **암묵적이면 위험하다** — 나중에 run()으로 바꾸는 순간 조용히 다른 것을
    # 재게 된다(ab_rewrite는 실제로 경로를 바꾸자 결론의 부호가 뒤집혔다).
    # 우회를 코드로 명시해 둔다.
    config.TYPE_ROUTING = False
    config.GENERATE_PROMPT_VARIANT = variant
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
            # 정답률만 세면 **거부가 오답으로 바뀐 것**과 **아무 일도 없는
            # 것**이 같은 숫자로 보인다. permissive가 건드리는 자리가 정확히
            # 거부이므로 거부 여부를 따로 센다 — §14 ③에서 "답변 일치"라는
            # 대리 지표로 라우팅 격리를 재려다 실패한 것과 같은 교훈.
            refused[q] += bool(REFUSAL.search(normalize_punctuation(answer)))
            answers.setdefault(q, answer)
        print(f"    variant={variant} {i + 1}/{repeat} 완료", flush=True)
    return {"tally": tally, "refused": refused, "answers": answers,
            "median_sec": sorted(secs)[len(secs) // 2]}


def main() -> int:
    # 윈도우에서 stdout 을 파일로 넘기면 cp949 가 된다. 한국어 요약표를
    # 찍으므로 재설정하지 않으면 멀쩡한 측정이 출력 단계에서 죽는다.
    # **parse_args 앞**에 둔다 — argparse 는 --help 를 그 안에서 바로
    # 찍으므로, 뒤에 두면 도움말의 한국어가 그대로 터진다.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")

    # 윈도우에서 stdout을 파일로 넘기면 cp949가 된다. 한국어 요약표를 찍는
    # 스크립트라 재설정하지 않으면 멀쩡한 측정이 출력 단계에서 죽는다.
    ap = argparse.ArgumentParser(description="GENERATE_PROMPT_VARIANT A/B")
    ap.add_argument("--values", nargs="+", default=["base", "targeted"])
    ap.add_argument("--repeat", type=int, default=2)
    # 기본 경로를 그대로 쓰면 targeted 실험의 **커밋된 기록**을 덮어쓴다.
    ap.add_argument("--out", type=Path, default=DEFAULT_RESULTS)
    args = ap.parse_args()

    cases = json.loads(EVAL_SET.read_text(encoding="utf-8"))
    n = len(cases) * args.repeat
    # 환경 지문은 **조건 루프가 config를 변형하기 전에** 찍는다.
    env = run_metadata()
    print(f"{len(cases)}문항 × {len(args.values)}조건 × {args.repeat}회 "
          f"(model={env['llm_model']})\n")

    out = {}
    for v in args.values:
        print(f"── GENERATE_PROMPT_VARIANT = {v} ──")
        out[v] = run_condition(cases, v, args.repeat)

    # **측정 결과를 요약 출력보다 먼저 저장한다.**
    # 처음엔 저장이 맨 아래에 있었고, 요약 print 한 줄이 cp949 인코딩으로
    # 터지면서 560회(약 50분) 측정이 통째로 날아갔다(2026-12-27). 리다이렉트된
    # stdout은 UTF-8이 아니다 — 비싼 계산 결과를 출력 코드 뒤에 두면 가장 싼
    # 코드가 가장 비싼 것을 인질로 잡는다.
    args.out.write_text(json.dumps(
        {"env": env, "repeat": args.repeat,
         "conditions": {v: {"accuracy": round(
             sum(out[v]["tally"].values()) / n * 100, 1),
             "median_sec": round(out[v]["median_sec"], 2),
             "per_question": dict(out[v]["tally"]),
             "refused_per_question": dict(out[v]["refused"]),
             # 첫 회차 답변만 남긴다 — 뒤집힌 문항을 눈으로 확인하려면
             # 숫자만으로는 부족하고(거부인지 오답인지), 전 회차를 남기면
             # 파일이 불필요하게 커진다.
             "first_answers": out[v]["answers"]} for v in args.values}},
        ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"저장: {args.out}\n", flush=True)

    print(f"{'유형':<12} " + "".join(f"{v:<12}" for v in args.values))
    types = sorted({c.get("type", "fact") for c in cases})
    for t in types:
        qs = [c["question"] for c in cases if c.get("type", "fact") == t]
        row = f"{t:<12} "
        for v in args.values:
            hit = sum(out[v]["tally"][q] for q in qs)
            row += f"{hit:>3}/{len(qs) * args.repeat:<9}"
        print(row)

    print()
    # 거부는 두 갈래로 나눠 본다 — 거부가 정답인 문항(expect_refusal)에서의
    # 거부는 **성공**이고, 나머지에서의 거부는 전부 실패다. 합쳐 세면 변형이
    # 어느 쪽을 깎았는지 안 보인다.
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

        # 거부 전이 — 가설이 맞으려면 "거부→정답"이 커야 하고, "거부→오답"이
        # 더 크면 문턱이 아니라 근거 자체가 없었다는 뜻이다.
        cell = Counter()
        for c in dont:                      # 거부가 정답인 문항은 제외
            q = c["question"]
            was = out[a]["refused"][q] > 0
            now = out[b]["refused"][q] > 0
            ok = out[b]["tally"][q] > 0
            if was and not now:
                cell["거부→정답" if ok else "거부→오답"] += 1
            elif was and now:
                cell["거부 유지"] += 1
            elif not was and now:
                cell["답변→거부"] += 1
        print(f"\n거부 전이 ({a}→{b}, 거부가 정답인 문항 제외):")
        for k in ("거부→정답", "거부→오답", "거부 유지", "답변→거부"):
            print(f"  {k} {cell[k]}문항")

    return 0


if __name__ == "__main__":
    sys.exit(main())
