"""GRADE_PROMPT_VARIANT A/B — 판정 명세를 바꾸면 답이 살아나는가.

§27 에서 판정기의 미탐을 유형별로 쟀더니, 기본 프롬프트가 묻는 것이
"관련 있나"라서 **주제는 같고 답만 없는 문맥**을 거의 다 통과시켰다.
`answerable` 변형은 같은 노드에 "답할 수 있나"를 묻는다. 거기까지는
판정기 단독 지표다 — 판정이 맞아졌다고 답이 맞아지는 것은 아니다.

    OFF: GRADE_PROMPT_VARIANT=base       (현재 동작)
    ON : GRADE_PROMPT_VARIANT=answerable (명세 교체)

**변수와 대조군을 판정 결과로 가른다.** 두 조건이 같은 판정을 내린 문항은
재작성 여부도 같아서 그래프 경로가 통째로 같다 — 그 열의 흔들림이 이
실행의 노이즈이고, 섞어 합계를 내면 효과를 덮는다(이 저장소에서 세 번
겪었다). 판정이 갈린 문항만이 변수다.

    python eval/ab_grade_prompt.py --set eval/eval_set_retrieval_stress.json \
        --out eval/results_ab_grade_prompt_stress.json
    python eval/ab_grade_prompt.py --repeat 1 --limit 3        # 연기 시험

주의: LLM을 (문항 × 2 × repeat)회 호출한다. 9B, RTX2070 기준 질의당 약 5초.
"""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import config  # noqa: E402
from evaluate import EVAL_SET, is_pass  # noqa: E402
from runmeta import run_metadata  # noqa: E402

RESULTS = Path(__file__).parent / "results_ab_grade_prompt.json"


def parse_condition(value: str) -> dict:
    """조건 이름을 손잡이 설정으로 푼다.

        base                              GRADE_PROMPT_VARIANT=base
        base@qwen2.5:3b                   + GRADE_MODEL=qwen2.5:3b (판정 노드만)
        GRADE_PROMPT_VARIANT=a,REWRITE_MERGE=rrf    적은 그대로

    조건 이름에 설정을 적어 두면 결과 파일만 봐도 무엇과 무엇을 비교했는지
    남는다 — 이 저장소에서 "어느 모델, 어느 코퍼스의 숫자인지" 가 사라져
    결론이 틀렸던 적이 있다(§26).

    값은 현재 config 값의 **타입에 맞춰** 변환한다. 문자열로 넣으면
    `MAX_REWRITES="0"` 같은 것이 조용히 참이 되어 조건이 안 바뀐다.
    """
    if "=" not in value:
        variant, _, model = value.partition("@")
        return {"GRADE_PROMPT_VARIANT": variant, "GRADE_MODEL": model}

    out = {}
    for part in value.split(","):
        k, _, v = part.partition("=")
        k = k.strip()
        if not hasattr(config, k):
            raise SystemExit(f"그런 손잡이가 없다: {k}")
        cur = getattr(config, k)
        out[k] = int(v) if isinstance(cur, bool) is False and \
            isinstance(cur, int) else (v.strip() if isinstance(cur, str)
                                       else type(cur)(v))
    return out


def run_condition(cases: list[dict], value: str, repeat: int) -> list[dict]:
    """판정 조건을 바꿔 평가셋을 repeat회 돌린다.

    graph.invoke 가 아니라 run() 을 쓴다 — 유형별 라우팅까지 포함한
    프로덕션 경로라야 "실사용에서 값을 하는가"에 답이 된다. ab_rewrite 는
    경로를 run() 으로 바꾸자 결론의 부호가 뒤집혔다.
    """
    from graph import build_graph, run

    for k, v in parse_condition(value).items():
        setattr(config, k, v)                # 노드들이 호출 시점에 읽는다
    config.MAX_REWRITES = 1                  # 루프는 모든 조건에서 켜 둔다
    graph = build_graph()

    rows = []
    for i, case in enumerate(cases, 1):
        q = case["question"]
        passes, rewrites, secs, answers = 0, 0, [], []
        for r in range(repeat):
            t0 = time.time()
            out = run(q, graph=graph)
            secs.append(time.time() - t0)
            hit = is_pass(out["answer"], case)
            passes += hit
            rewrites += out["rewrites"] > 0
            answers.append(out["answer"])
            print(f"    [{i}/{len(cases)} {r + 1}/{repeat}] "
                  f"{'PASS' if hit else 'FAIL'} ({secs[-1]:.1f}s, "
                  f"재작성 {out['rewrites']}회)", flush=True)
        rows.append({
            "question": q, "passed": passes, "of": repeat,
            "rewrote": rewrites,
            # 지연 비교는 1회차로만 한다. 같은 질문을 연속 repeat회 돌리므로
            # 2회차부터는 ollama 프롬프트 캐시를 맞는다(§26).
            "first_sec": round(secs[0], 2),
            "secs": [round(x, 2) for x in secs],
            # 전문을 저장한다. 200자로 자르면 rescore.py 로 다시 채점할 수
            # 없다 — 채점 패턴이 맞는 자리가 잘린 뒤쪽에 있을 수 있어서,
            # 라벨을 고친 뒤 재채점하면 멀쩡한 통과가 실패로 뒤집힌다
            # (§29 에서 26문항 기록 중 9문항이 잘려 1문항이 거짓으로
            # 뒤집혔다). 평가셋 기록(results_140q_*.json)은 원래부터
            # 전문을 담는데 이 스크립트만 잘라 두고 있었다.
            "answers": answers,
        })
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description="GRADE_PROMPT_VARIANT A/B")
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--limit", type=int, default=None, help="앞 N문항만")
    ap.add_argument("--values", nargs="+", default=["base", "answerable"],
                    help="조건 목록. `변형` 또는 `변형@판정모델` "
                         "(예: base@qwen2.5:3b — 판정 노드만 3b로)")
    ap.add_argument("--set", dest="eval_set", default=str(EVAL_SET))
    ap.add_argument("--out", default=str(RESULTS))
    args = ap.parse_args()

    # 조건끼리 손잡이가 **새지 않는지** 먼저 본다 — 인덱스, 모델을 적재하기
    # 전에. 어떤 조건이 REWRITE_MERGE 를 켜고 다음 조건이 그 값을 안 적으면
    # 앞 조건의 설정이 그대로 남아 두 조건이 같은 설정으로 돈다. 이 저장소는
    # 그 사고를 이미 겪었다(판정 스키마를 모델명만으로 캐싱해 A/B 두 조건이
    # 같은 스키마를 썼다, §27).
    specs = {v: parse_condition(v) for v in args.values}
    every = set().union(*specs.values())
    for v, spec in specs.items():
        missing = every - set(spec)
        if missing:
            raise SystemExit(
                f"조건 {v!r} 가 {sorted(missing)} 를 안 정한다 — 앞 조건의 "
                f"값이 남는다. 모든 조건에 모든 손잡이를 적어라 "
                f"(끄려면 `REWRITE_MERGE=` 처럼 빈 값).")

    out_path = Path(args.out)
    lo, hi = args.values[0], args.values[-1]

    cases = json.loads(Path(args.eval_set).read_text(encoding="utf-8"))
    if args.limit:
        cases = cases[:args.limit]
    env = run_metadata()          # 조건 루프가 config를 변형하기 전에 찍는다
    print(f"{len(cases)}문항 × {len(args.values)}조건 × {args.repeat}회 = "
          f"RAG 실행 {len(cases) * len(args.values) * args.repeat}회\n")

    from graph import build_graph as _bg, run as _run, warmup as _warm
    print("예열 중 (인덱스 + 모델 적재, 결과는 버림)...", flush=True)
    _warm()
    _run(cases[0]["question"], graph=_bg())
    print()

    out = {}

    for v in args.values:
        print(f"── 판정 조건 = {v} ──")
        out[v] = run_condition(cases, v, args.repeat)

    a, b = out[lo], out[hi]
    rescued = [x["question"] for x, y in zip(a, b) if y["passed"] > x["passed"]]
    broken = [x["question"] for x, y in zip(a, b) if y["passed"] < x["passed"]]

    # 판정이 갈린 문항만이 변수다. 양쪽 다 재작성했거나 양쪽 다 안 했으면
    # 경로가 같다 — 그 열의 차이는 이 실행의 노이즈 크기다.
    var_idx = [i for i, (x, y) in enumerate(zip(a, b))
               if x["rewrote"] != y["rewrote"]]
    ctl_idx = [i for i in range(len(a)) if i not in set(var_idx)]

    def tally(idx, rows):
        return (sum(rows[i]["passed"] for i in idx),
                sum(rows[i]["of"] for i in idx))

    v_lo, v_tot = tally(var_idx, a)
    v_hi, _ = tally(var_idx, b)
    c_lo, c_tot = tally(ctl_idx, a)
    c_hi, _ = tally(ctl_idx, b)

    n = sum(r["of"] for r in a)
    summary = {
        "eval_set": Path(args.eval_set).name, "n_questions": len(cases),
        "repeat": args.repeat, "values": args.values,
        "accuracy": {v: round(sum(r["passed"] for r in out[v]) / n * 100, 1)
                     for v in args.values},
        "rewrite_rate_pct": {
            v: round(sum(r["rewrote"] for r in out[v]) / n * 100, 1)
            for v in args.values},
        "first_repeat_median_sec": {
            v: round(statistics.median([r["first_sec"] for r in out[v]]), 2)
            for v in args.values},
        "verdict_changed": {"questions": len(var_idx), "judgements": v_tot,
                            lo: v_lo, hi: v_hi},
        "control_same_verdict": {"questions": len(ctl_idx),
                                 "judgements": c_tot, lo: c_lo, hi: c_hi},
        "rescued": rescued, "broken": broken,
    }

    # **요약을 찍기 전에 저장한다.** print 한 줄이 인코딩으로 터져 560회
    # 측정을 통째로 날린 적이 있다(ab_prompt_variant.py 주석).
    out_path.write_text(json.dumps(
        {"env": env, "summary": summary,
         "conditions": {v: out[v] for v in args.values}},
        ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n저장: {out_path}\n", flush=True)

    print("===== 질문별 비교 (통과 횟수) =====")
    for x, y in zip(a, b):
        tag = "↑ " if y["passed"] > x["passed"] else (
            "↓ " if y["passed"] < x["passed"] else "  ")
        print(f"  {tag}{lo} {x['passed']}/{x['of']} → {hi} {y['passed']}/{y['of']}"
              f"  (재작성 {x['rewrote']}→{y['rewrote']}) {x['question'][:36]}")
    print(f"\n정답률       " + "  ".join(
        f"{v} {summary['accuracy'][v]}%" for v in args.values))
    print(f"재작성률     " + "  ".join(
        f"{v} {summary['rewrite_rate_pct'][v]}%" for v in args.values))
    print(f"지연(1회차)  " + "  ".join(
        f"{v} {summary['first_repeat_median_sec'][v]}s" for v in args.values))
    print(f"\n변수(판정이 갈린 {len(var_idx)}문항)        : "
          f"{v_lo}/{v_tot} → {v_hi}/{v_tot}  ({v_hi - v_lo:+d}판정)")
    print(f"대조군(판정 같음 {len(ctl_idx)}문항, 경로 동일): "
          f"{c_lo}/{c_tot} → {c_hi}/{c_tot}  ({c_hi - c_lo:+d}판정)  ← 노이즈")
    print(f"\n구제 {len(rescued)}개 / 악화 {len(broken)}개")
    if rescued:
        print("  구제: " + ", ".join(q[:34] for q in rescued))
    if broken:
        print("  악화: " + ", ".join(q[:34] for q in broken))
    return 0


if __name__ == "__main__":
    sys.exit(main())
