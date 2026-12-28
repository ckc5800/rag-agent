"""corrective 루프가 실제로 값을 하는가 — MAX_REWRITES 0 vs 1 A/B.

이 프로젝트의 셀링 포인트는 "검색 품질을 스스로 판정해 부족하면 질문을
재작성한다"인데, **그 루프가 정답을 몇 건 구제했는지는 측정된 적이 없다.**
README의 재작성률 30%는 "3건이 재작성 경로로 갔다"는 뜻일 뿐, 그 3건이
재작성 덕분에 통과했는지 그냥 통과했는지를 말해 주지 않는다.

게다가 청크 크기 스윕에서 recall@3이 300~1600자 전 구간 100%였다. 이
코퍼스에서 검색은 사실상 실패하지 않는다는 뜻이고, 그러면 루프가 개입할
일이 애초에 없을 수도 있다.

    OFF: MAX_REWRITES=0  → grade, rewrite 노드가 통째로 빠진 순수 RAG
    ON : MAX_REWRITES=1  → 현재 동작

같은 질문을 양쪽에서 --repeat회씩 돌려 **질문별 통과 횟수**로 비교한다.
1회씩 비교하면 3B의 런 간 편차(±10%p)에 묻힌다 — 도구 체이닝에서 n=1로
결론을 잘못 뒤집었던 적이 있어서, 여기서는 처음부터 반복이 기본이다.

    python eval/ab_rewrite.py                  # 10문항 × 2조건 × 3회
    python eval/ab_rewrite.py --repeat 1       # 빨리 확인 (결론 내리지 말 것)
    python eval/ab_rewrite.py --limit 3        # 앞 3문항만

주의: LLM을 (문항 × 2 × repeat)회 호출한다. CPU 3B 기준 기본 설정이면
수십 분 걸린다. Ollama가 떠 있어야 한다.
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

RESULTS = Path(__file__).parent / "results_ab_rewrite.json"


def run_condition(cases: list[dict], max_rewrites: int, repeat: int) -> list[dict]:
    """MAX_REWRITES를 바꿔 평가셋을 repeat회 돌린다.

    run()을 쓰는 이유 — graph.invoke를 직접 부르면 유형별 라우팅을 건너뛴다.
    TYPE_ROUTING이 기본 켜진 지금은 그게 **프로덕션과 다른 조건**을 재는
    것이라, corrective 루프의 값을 실사용 기준으로 판단할 수 없다.
    """
    from graph import build_graph, run

    config.MAX_REWRITES = max_rewrites   # needs_grading/decide_next가 호출 시점에 읽는다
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
                  f"{'PASS' if hit else 'FAIL'} ({secs[-1]:.0f}s, "
                  f"재작성 {out['rewrites']}회)")

        rows.append({
            "question": q, "passed": passes, "of": repeat,
            "rewrote": rewrites,
            # **캐시 오염됨 — 조건 간 지연 비교에 쓰지 말 것.** 같은 질문을
            # 연속으로 repeat회 돌리므로 2회차부터는 ollama 프롬프트 캐시를
            # 그대로 맞고, 3회의 중앙값은 그 캐시된 값이 대표값이 된다.
            # 실측(2026-12-27): 1회차 중앙값 OFF 2.00s / ON 4.00s 인데
            # 2, 3회차는 양쪽 다 1.00s 로 수렴해 차이가 사라졌다(§26).
            "median_sec": round(sorted(secs)[len(secs) // 2]),
            # 캐시를 안 맞은 유일한 값. 지연은 이쪽으로 본다.
            "first_sec": round(secs[0], 2),
            "secs": [round(x, 2) for x in secs],
            "answers": [a[:200] for a in answers],
        })
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description="corrective 루프 A/B")
    ap.add_argument("--repeat", type=int, default=3,
                    help="조건별, 질문별 반복 횟수 (3B 편차 때문에 기본 3)")
    ap.add_argument("--limit", type=int, default=None, help="앞 N문항만")
    # 기본 평가셋(140문항)은 공개 정답률의 분모라 **문항을 더하면 그 수치가
    # 무효가 된다.** 검색이 실제로 실패하는 질의로 루프를 시험하려면 별도
    # 파일을 쓴다 — eval/eval_set_retrieval_stress.json (§26).
    ap.add_argument("--set", dest="eval_set", default=str(EVAL_SET),
                    help="평가셋 경로 (기본: eval_set.json)")
    # 기본 경로로 쓰면 3b, 58청크 때의 기록을 덮어쓴다. 그 기록은 "비용은
    # 지금 코퍼스, 편익은 옛 코퍼스"라는 섞임을 보여 주는 증거라 남긴다(§26).
    ap.add_argument("--out", default=str(RESULTS),
                    help="결과 저장 경로 (기본: results_ab_rewrite.json)")
    args = ap.parse_args()
    out_path = Path(args.out)

    cases = json.loads(Path(args.eval_set).read_text(encoding="utf-8"))
    if args.limit:
        cases = cases[:args.limit]

    total_calls = len(cases) * 2 * args.repeat
    print(f"{len(cases)}문항 × 2조건 × {args.repeat}회 = RAG 실행 {total_calls}회\n")

    # 예열 — OFF 조건이 먼저 도는데, 첫 질의가 모델 VRAM 적재를 뒤집어쓰면
    # 그 비용이 OFF 쪽 지연으로 집계된다. 질문별 median_sec 은 repeat 중앙값
    # 이라 1회 콜드는 걸러지지만, 조건 간 지연 비교가 걸려 있으므로 끈다.
    # (profile_nodes 에서 예열 없이 재 보니 첫 질의 52.3s / 정상 4.6s 였다.)
    from graph import build_graph as _bg, run as _run, warmup as _warm
    print("예열 중 (인덱스 + 모델 적재, 결과는 버림)...", flush=True)
    _warm()
    _run(cases[0]["question"], graph=_bg())
    print()

    print("── OFF: MAX_REWRITES=0 (grade, rewrite 없음) ──")
    off = run_condition(cases, 0, args.repeat)
    print("\n── ON: MAX_REWRITES=1 (현재 동작) ──")
    on = run_condition(cases, 1, args.repeat)

    print("\n===== 질문별 비교 (통과 횟수) =====")
    rescued, broken, unchanged = [], [], 0
    for a, b in zip(off, on):
        delta = b["passed"] - a["passed"]
        if delta > 0:
            tag = "↑ "
            rescued.append(a["question"])
        elif delta < 0:
            tag = "↓ "
            broken.append(a["question"])
        else:
            tag = "  "
            unchanged += 1
        print(f"  {tag}OFF {a['passed']}/{a['of']} → ON {b['passed']}/{b['of']}"
              f"  (ON에서 재작성 {b['rewrote']}/{b['of']}회) "
              f"{a['question'][:38]}")

    off_rate = sum(r["passed"] for r in off) / max(sum(r["of"] for r in off), 1)
    on_rate = sum(r["passed"] for r in on) / max(sum(r["of"] for r in on), 1)
    off_med = sorted(r["median_sec"] for r in off)[len(off) // 2]
    on_med = sorted(r["median_sec"] for r in on)[len(on) // 2]
    # 1회차만 모은 중앙값 — 캐시를 안 맞은 값이라 조건 간 비교가 성립한다.
    off_first = statistics.median([r["first_sec"] for r in off])
    on_first = statistics.median([r["first_sec"] for r in on])

    # **재작성이 실제로 일어난 문항만이 변수다.** ON에서 한 번도 재작성되지
    # 않은 문항(rewrote == 0)은 grade가 "충분하다"고 통과시킨 것이라 generate가
    # 받는 문서가 OFF와 같다 — 즉 사실상 같은 경로다. 그 열의 흔들림이 이
    # 실행의 노이즈 크기이고, 섞어서 합계를 내면 그게 효과를 덮는다.
    var_idx = [i for i, b in enumerate(on) if b["rewrote"] > 0]
    ctl_idx = [i for i, b in enumerate(on) if b["rewrote"] == 0]

    def tally(idx, rows):
        return sum(rows[i]["passed"] for i in idx), sum(rows[i]["of"] for i in idx)

    v_off, v_tot = tally(var_idx, off)
    v_on, _ = tally(var_idx, on)
    c_off, c_tot = tally(ctl_idx, off)
    c_on, _ = tally(ctl_idx, on)

    print(f"\n정답률(전체)  OFF {off_rate * 100:.0f}%  →  ON {on_rate * 100:.0f}%")
    print(f"지연(1회차 중앙값) OFF {off_first:.2f}s  →  ON {on_first:.2f}s"
          f"   ← 조건 비교는 이 줄로 한다")
    print(f"지연(전 회차 중앙값) OFF {off_med}s  →  ON {on_med}s"
          f"   ← 2회차부터 프롬프트 캐시를 맞아 양쪽이 수렴한다. 쓰지 말 것")
    print(f"\n변수(ON에서 실제 재작성됨 {len(var_idx)}문항) : "
          f"{v_off}/{v_tot} → {v_on}/{v_tot}  ({v_on - v_off:+d}판정)")
    print(f"대조군(재작성 0회 {len(ctl_idx)}문항, 경로 동일): "
          f"{c_off}/{c_tot} → {c_on}/{c_tot}  ({c_on - c_off:+d}판정)  ← 노이즈")
    print(f"\n구제 {len(rescued)}개 / 악화 {len(broken)}개 / 변화 없음 {unchanged}개 (전체 기준)")
    if rescued:
        print("  구제: " + ", ".join(q[:30] for q in rescued))
    if broken:
        print("  악화: " + ", ".join(q[:30] for q in broken))
    print("\n해석: **변수의 변화가 대조군의 흔들림보다 큰가**로 판단한다."
          "\n      전체 합계만 보면 재작성이 안 일어난 문항의 노이즈가 섞여"
          "\n      결론이 뒤집힐 수 있다(이 저장소에서 세 번 겪었다).")

    out_path.write_text(json.dumps({
        "repeat": args.repeat, "model": config.LLM_MODEL,
        "eval_set": Path(args.eval_set).name, "n_questions": len(cases),
        "env": run_metadata(),
        # 합계는 참고용 — 변수와 대조군이 섞여 있다.
        "off_accuracy": round(off_rate * 100, 1),
        "on_accuracy": round(on_rate * 100, 1),
        # 캐시 오염됨(위 주석) — 남기되 결론에 쓰지 않는다.
        "off_median_sec": off_med, "on_median_sec": on_med,
        "off_first_repeat_median_sec": round(off_first, 2),
        "on_first_repeat_median_sec": round(on_first, 2),
        # 판단은 이 둘로 한다.
        "rewritten": {"off": v_off, "on": v_on, "judgements": v_tot,
                      "questions": len(var_idx)},
        "control_no_rewrite": {"off": c_off, "on": c_on, "judgements": c_tot,
                               "questions": len(ctl_idx)},
        "rescued": rescued, "broken": broken,
        "off": off, "on": on,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n저장: {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
