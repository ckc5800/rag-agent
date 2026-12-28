"""route.ROUTES 조합 A/B — 유형별 오버라이드의 내용 자체를 겨룬다.

ab_type_routing.py는 "라우팅을 켜느냐 마느냐"를 재고, 이 스크립트는
**켠 상태에서 어떤 오버라이드가 최선이냐**를 잰다.

동기: ab_neighbor_window.py 재측정에서 enumeration이 W=0 12/18 →
W=1 18/18(만점)로 가장 큰 신호를 냈는데, 정작 ROUTES는 enumeration에
NEIGHBOR_WINDOW를 안 준다(sandwich만 준다). 그런데 그 18/18은 전역
CONTEXT_ORDER=reversed 조건에서 나온 값이라, sandwich + W=1은 **아직
아무도 안 재본 조합**이다 — route.py 주석이 경고하는 바로 그 함정
("처음엔 W=1만 얹었더니 미측정 조합이 됐고 ... 실측으로 확인")이라
가정하지 않고 직접 잰다.

    python eval/ab_route_variants.py
    python eval/ab_route_variants.py --repeat 3
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import config  # noqa: E402
from evaluate import is_pass  # noqa: E402
from runmeta import run_metadata  # noqa: E402

EVAL_SET = Path(__file__).parent / "eval_set.json"
DEFAULT_RESULTS = Path(__file__).parent / "results_ab_route_variants.json"
TARGET_TYPES = ("aggregation", "enumeration")

# 겨룰 ROUTES 조합들. "current"가 현재 코드값이다.
VARIANTS: dict[str, dict[str, dict]] = {
    # **드리프트했던 자리다.** 이 "current" 는 enumeration 에
    # CONTEXT_ORDER=sandwich 를 주고 있었는데, route.ROUTES 는 그 사이
    # NEIGHBOR_WINDOW=1 로 바뀌어 있었다(2026-12-27 발견). 즉 "현행"
    # 이라고 적힌 조합이 현행이 아니었다 — §12 가 기록한 수작업 목록
    # 드리프트의 네 번째 사례. 이제 테스트가 route.ROUTES 와 같은지
    # 검사한다(test_route_variants_current_matches_live_routes).
    "current": {
        "aggregation": {"NEIGHBOR_WINDOW": 1},
        "enumeration": {"NEIGHBOR_WINDOW": 1},
    },
    # enumeration에도 이웃 확장을 준다(sandwich 유지) — 미측정 조합.
    "enum_w1": {
        "aggregation": {"NEIGHBOR_WINDOW": 1, "GENERATE_TOP_N": 3},
        "enumeration": {"CONTEXT_ORDER": "sandwich", "NEIGHBOR_WINDOW": 1},
    },
    # enumeration을 ab_neighbor_window.py가 18/18을 낸 조건 그대로 —
    # sandwich를 빼고 역순(전역 기본) + W=1.
    "enum_w1_reversed": {
        "aggregation": {"NEIGHBOR_WINDOW": 1, "GENERATE_TOP_N": 3},
        "enumeration": {"NEIGHBOR_WINDOW": 1},
    },
    # 위(채택본)에 targeted 프롬프트를 aggregation에만 얹는다.
    # 근거: ab_prompt_variant.py(55문항 × 4회)에서 targeted는 전역으로는
    # base와 완전 동률(78%, 171/220)이었지만 내역이 상쇄였다 —
    # aggregation 10/24 → 13/24로 오르고 fact 76/88 → 71/88로 내렸다.
    # 특히 "한국자동차공학회에 게재한 논문은 몇 편?"이 0/4 → 4/4로
    # 구제됐는데, 이건 _TARGETED_RULES의 두 번째 규칙(같은 대상의 숫자가
    # 여러 개면 질문이 묻는 범위를 확인하라)이 정확히 겨냥한 실패다.
    # NEIGHBOR_WINDOW와 같은 모양("어떤 유형엔 좋고 어떤 유형엔 나쁘다")이라
    # 같은 해법(유형별 라우팅)이 통하는지 잰다.
    "enum_w1_agg_targeted": {
        "aggregation": {"NEIGHBOR_WINDOW": 1, "GENERATE_TOP_N": 3,
                        "GENERATE_PROMPT_VARIANT": "targeted"},
        "enumeration": {"NEIGHBOR_WINDOW": 1},
    },
    # ── 2026-12-27, qwen3.5:9b 재스윕에서 나온 질문 ──
    # 전역 GENERATE_TOP_N 스윕에서 **top-3 이 전 구간 최악**이었다
    # (113/140, top-6 은 125/140). 그런데 ROUTES 는 aggregation 에
    # GENERATE_TOP_N=3 을 강제한다 — 그 값은 옛 모델에서 "집계는 컨텍스트가
    # 좁아야 센다"로 정한 것이다. 전역을 6으로 올릴 거라면 이 오버라이드가
    # 여전히 제 몫을 하는지, 3이 맞는 값인지 따로 확인해야 한다.
    #
    # 세 조합은 enumeration 설정이 동일하다 — **대조군으로 쓴다.**
    # aggregation 만 달라졌는데 enumeration 이 같이 흔들리면 그 차이는
    # 오버라이드가 아니라 잡음이다(§9 targeted 에서 쓴 바로 그 판별법).
    "agg_top5": {
        "aggregation": {"NEIGHBOR_WINDOW": 1, "GENERATE_TOP_N": 5},
        "enumeration": {"CONTEXT_ORDER": "sandwich"},
    },
    # 오버라이드를 아예 빼서 전역값(실행 시 GENERATE_TOP_N)을 그대로 쓴다.
    "agg_global_topn": {
        "aggregation": {"NEIGHBOR_WINDOW": 1},
        "enumeration": {"CONTEXT_ORDER": "sandwich"},
    },
}


def run_condition(cases: list[dict], variant: str, repeat: int) -> dict:
    import route
    from graph import ask

    config.TYPE_ROUTING = True
    route.ROUTES = VARIANTS[variant]

    tally = Counter()
    for i, case in enumerate(cases, 1):
        q = case["question"]
        for r in range(repeat):
            out = ask(q)
            hit = is_pass(out["answer"], case)
            tally[q] += hit
            print(f"    [{variant}] [{i}/{len(cases)} {r + 1}/{repeat}] "
                  f"{'PASS' if hit else 'FAIL'} ({case.get('type')})", flush=True)
    return tally


def main() -> int:
    # 윈도우에서 stdout 을 파일로 넘기면 cp949 가 된다 — parse_args 앞에 둔다.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")

    ap = argparse.ArgumentParser(description="route.ROUTES 조합 A/B")
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS))
    ap.add_argument("--repeat", type=int, default=2)
    # 기본 경로는 옛 측정의 커밋된 기록이다.
    ap.add_argument("--out", type=Path, default=DEFAULT_RESULTS)
    args = ap.parse_args()

    cases = [c for c in json.loads(EVAL_SET.read_text(encoding="utf-8"))
             if c.get("type") in TARGET_TYPES]
    n = len(cases) * args.repeat
    # 환경 지문은 **조합 루프가 config, route.ROUTES를 변형하기 전에** 찍는다.
    env = run_metadata()
    print(f"{len(cases)}문항(aggregation, enumeration) × {len(args.variants)}조합 "
          f"× {args.repeat}회 (model={env['llm_model']})\n")

    def snapshot(done: dict) -> None:
        args.out.write_text(json.dumps(
            {"env": env, "repeat": args.repeat, "complete": list(done),
             # 전역 GENERATE_TOP_N 은 조합 비교의 전제다 — 같이 적어 둔다.
             "global_generate_top_n": config.GENERATE_TOP_N,
             "variants": {v: VARIANTS[v] for v in done},
             "results": {v: {"accuracy": round(sum(done[v].values()) / n * 100, 1),
                             "per_question": dict(done[v])} for v in done}},
            ensure_ascii=False, indent=2), encoding="utf-8")

    out = {}
    for v in args.variants:
        print(f"── ROUTES = {v} ──")
        out[v] = run_condition(cases, v, args.repeat)
        snapshot(out)

    print(f"\n{'유형':<12} " + "".join(f"{v:<20}" for v in args.variants))
    for t in TARGET_TYPES:
        qs = [c["question"] for c in cases if c.get("type") == t]
        row = f"{t:<12} "
        for v in args.variants:
            hit = sum(out[v][q] for q in qs)
            row += f"{hit:>3}/{len(qs) * args.repeat:<16}"
        print(row)

    print()
    for v in args.variants:
        total = sum(out[v].values())
        print(f"{v}: 정답률 {total / n * 100:.0f}% ({total}/{n})")

    base = args.variants[0]
    for v in args.variants[1:]:
        print(f"\n{base} → {v} 에서 뒤집힌 문항:")
        flipped = False
        for c in cases:
            q = c["question"]
            d = out[v][q] - out[base][q]
            if d:
                flipped = True
                print(f"  {'↑' if d > 0 else '↓'} ({c.get('type')}) "
                      f"{out[base][q]}/{args.repeat} → {out[v][q]}/{args.repeat}"
                      f"  {q[:44]}")
        if not flipped:
            print("  (없음)")

    print(f"\n저장: {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
