"""섭동 질의가 **실제로 검색을 실패시키는가** — A/B 전에 거는 전제 점검.

§26 에서 교정 루프가 140문항 중 0문항을 구제했다. 해석이 둘로 갈린다:

  ① 루프가 값을 못 한다
  ② 평가셋이 루프가 값을 하는 조건(검색이 실제로 실패하는 질의)을 안 담고 있다

②를 시험하려면 검색이 깨지는 질의가 필요한데, **질의를 만들었다고 검색이
깨지는 것은 아니다.** 깨지지 않았으면 루프는 또 개입할 일이 없고, 그러면
같은 0을 다시 재면서 "역시 값을 못 한다"로 읽게 된다 — 이 저장소가
`ab_rewrite` 초기에 "이 코퍼스에서 검색은 사실상 실패하지 않는다"를 먼저
적어 두고도 그 전제를 확인하지 않은 채 결론을 냈던 자리다.

그래서 A/B(LLM 144회, 약 10분)를 돌리기 전에 **LLM 없이 검색만** 돌려
전제를 확인한다. 원문 질의와 섭동 질의 각각에 대해, 상위 `GENERATE_TOP_N`
청크 안에 정답 패턴이 전부 들어 있는지를 본다.

    원문 24/24 · 섭동 17/24  → 7문항에서 근거가 사라짐 (2026-12-27 실측)

`verbose`(수식어로 묻기)는 6문항 전부 안 깨졌다 — 핵심어가 그대로 남아
있기 때문이다. 섭동을 넣었다고 다 깨지는 게 아니라는 **내부 대조군**이라
일부러 남겨 둔다.

    python eval/probe_retrieval_stress.py
"""
import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import config  # noqa: E402
from graph import hybrid_search, warmup  # noqa: E402
from runmeta import run_metadata  # noqa: E402

STRESS_SET = Path(__file__).parent / "eval_set_retrieval_stress.json"
RESULTS = Path(__file__).parent / "results_retrieval_stress_probe.json"


def gold_in_top_k(question: str, patterns: list[str], k: int) -> bool:
    """상위 k청크를 이어 붙인 텍스트에 정답 패턴이 **전부** 있는가.

    generate 가 실제로 받는 것이 상위 k청크이므로, "근거가 들어왔는가"는
    청크별이 아니라 **합친 것** 기준으로 봐야 한다 — 두 패턴이 서로 다른
    청크에 나뉘어 들어와도 모델은 둘 다 볼 수 있다.
    """
    blob = "\n".join(d.page_content for d in hybrid_search(question)[:k])
    return all(re.search(p, blob) for p in patterns)


def main() -> int:
    ap = argparse.ArgumentParser(description="섭동 질의의 검색 실패 여부 점검")
    ap.add_argument("--set", dest="eval_set", default=str(STRESS_SET))
    ap.add_argument("--out", default=str(RESULTS))
    args = ap.parse_args()

    warmup()
    k = config.GENERATE_TOP_N
    cases = json.loads(Path(args.eval_set).read_text(encoding="utf-8"))

    rows = []
    for c in cases:
        pats = c["answer_patterns"]
        rows.append({
            "question": c["question"],
            "original_question": c["original_question"],
            "perturbation": c["perturbation"],
            "type": c.get("type", "fact"),
            "gold_in_top_k_original": gold_in_top_k(
                c["original_question"], pats, k),
            "gold_in_top_k_perturbed": gold_in_top_k(c["question"], pats, k),
        })

    agg = defaultdict(lambda: {"n": 0, "original": 0, "perturbed": 0})
    for r in rows:
        a = agg[r["perturbation"]]
        a["n"] += 1
        a["original"] += r["gold_in_top_k_original"]
        a["perturbed"] += r["gold_in_top_k_perturbed"]

    broken = [r["original_question"] for r in rows
              if r["gold_in_top_k_original"] and not r["gold_in_top_k_perturbed"]]

    print(f"상위 {k}청크 안에 정답 근거가 있는가 (LLM 없이 검색만)\n")
    print(f"{'섭동':12} {'n':>3} {'원문':>6} {'섭동후':>7}")
    for kind, a in agg.items():
        print(f"{kind:12} {a['n']:>3} {a['original']:>6} {a['perturbed']:>7}")
    print(f"{'계':12} {len(rows):>3} "
          f"{sum(r['gold_in_top_k_original'] for r in rows):>6} "
          f"{sum(r['gold_in_top_k_perturbed'] for r in rows):>7}")
    print(f"\n검색이 깨진 문항 {len(broken)}개:")
    for q in broken:
        print(f"  {q}")
    if not broken:
        print("  없음 — **A/B 를 돌리지 말 것.** 섭동이 검색을 깨지 못했으므로"
              "\n  루프는 개입할 일이 없고, 구제 0 이 나와도 아무것도 증명하지 못한다.")

    Path(args.out).write_text(json.dumps(
        {"env": run_metadata(), "top_k": k,
         "summary": {"n": len(rows),
                     "gold_in_top_k_original":
                         sum(r["gold_in_top_k_original"] for r in rows),
                     "gold_in_top_k_perturbed":
                         sum(r["gold_in_top_k_perturbed"] for r in rows),
                     "by_perturbation": dict(agg),
                     "broken_by_perturbation": broken},
         "rows": rows}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n저장: {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
