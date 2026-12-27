"""판정기 미탐(無探) 전용 평가 — "주제는 같고 답만 없는" 문맥을 준다.

**왜 또 재는가.** eval_grade.py 가 이미 판정기를 쟀고 9b 에서 미탐 6.7%가
나왔다(27케이스). 그런데 §26 에서 검색이 실제로 깨진 7문항을 보니 **4문항을
"충분하다"고 통과시켰다** — 57%다. 같은 노드, 같은 모델인데 한 자릿수와
과반이 갈렸다. 갈린 이유는 모델이 아니라 **음성 케이스의 난이도**다:

    eval_grade.py 의 음성 30/45 판정이 `shuffled` — 다른 질문의 top-3 를
    통째로 붙인 것이다. 주제가 통째로 다르니 "관련 없음"이 쉽다.
    실제 프로덕션에서 일어나는 실패는 그 반대다 — **같은 질문으로 검색해서
    같은 주제의 청크가 올라왔는데 묻는 값만 없는** 경우다.
    그 유형(`retrieval-miss`)은 27케이스 중 **1개**뿐이었다.

그래서 그 1개를 121개로 만든다. 사람이 라벨을 새로 붙이지 않는다 —
`gold_anchor_sets`(eval_coverage.py 가 쓰는 근거 경로 라벨)에서 유도한다:

    grounded       질문의 실제 top-6 중 근거 경로가 충족된 것 → 정답 sufficient
    gold-removed   **같은 질문의 깊은 순위(top-30)에서 근거를 빼고** 6개를
                   채운 것 → 정답 insufficient. 질문도 검색기도 그대로라
                   주제는 완전히 같고 답만 없다. 이게 이 스크립트의 요점이다.
    retrieval-miss 실제 top-6 인데 근거 경로가 충족되지 않은 것 (자연 발생)
    stress-broken  §26 의 섭동 질의 중 검색이 실제로 깨진 것 (프로덕션 실패 그 자체)
    shuffled       다른 질문의 top-6 (기존 eval_grade.py 와 같은 쉬운 음성 — 대조군)
    out-of-scope   코퍼스에 답이 없는 질문

음성 라벨은 **두 오라클이 모두 "근거 없음"이라고 할 때만** 붙인다 —
앵커 경로 미충족 AND 정답 패턴 미매치. 앵커는 사람이 적은 라벨이라
"다른 표현으로 적힌 같은 사실"을 놓칠 수 있고, 그러면 음성 라벨이 거짓이
되어 미탐이 과대평가된다. 둘이 엇갈린 케이스는 버리고 그 수를 보고한다.

**음성만 모으면 지표가 무의미하다.** "항상 insufficient"라고 답하는 상수
판정기가 100%를 받는다. 그래서 같은 문항의 양성(grounded)을 짝지어 함께
돌리고, 두 상수 기준선을 모두 적는다. 공짜 대조군을 하나 더 넣는다 —
질문 토큰이 문맥에 얼마나 들어 있는지(어휘 겹침)만 보는 LLM 없는 판정기다.
§26 ③("판정을 싸게 만든다")이 가능한지는 이 숫자가 먼저 답한다.

    python eval/eval_grade_hard.py --repeat 3
    python eval/eval_grade_hard.py --repeat 1 --limit 3     # 연기 시험
    python eval/eval_grade_hard.py --variants base          # 기본 프롬프트만
"""
import argparse
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import config  # noqa: E402
from graph import (GRADE_NO, GRADE_UNPARSED, GRADE_YES, bm25_tokenize,  # noqa: E402
                   context_docs, hybrid_search, judge_relevance, warmup)
from runmeta import run_metadata  # noqa: E402

EVAL_SET = Path(__file__).parent / "eval_set.json"
STRESS_SET = Path(__file__).parent / "eval_set_retrieval_stress.json"
PROBE = Path(__file__).parent / "results_retrieval_stress_probe.json"
RESULTS = Path(__file__).parent / "results_grade_hard.json"

# gold-removed 를 만들 때 들여다보는 순위 깊이. top-6 에서 근거를 빼면
# 자리가 비므로 더 깊은 순위로 채운다 — 여전히 **같은 질의의 검색 결과**다.
DEEP_K = 30

OUT_OF_SCOPE = [
    "이윤선의 혈액형이 뭐야?",
    "이윤선이 키우는 반려동물 이름은?",
    "이윤선의 토익 점수는 몇 점이야?",
    "이윤선이 좋아하는 음식은 뭐야?",
]


def anchor_sets(case: dict) -> list[list[str]] | None:
    """eval_coverage.py 와 같은 유도 규칙. 거부 문항은 None."""
    sets = case.get("gold_anchor_sets")
    if sets:
        return sets
    if case.get("gold_anchors"):
        return [[a] for a in case["gold_anchors"]]
    return None


def grounds_satisfied(docs: list, sets: list[list[str]]) -> bool:
    """근거 경로가 하나라도 완전히 충족됐는가.

    앵커는 **청크 하나 안에서** 찾는다 — eval_coverage.anchor_chunks 와
    같은 뜻이다. 이어 붙인 텍스트에서 찾으면 청크 경계를 넘어 우연히
    매치될 수 있다.
    """
    texts = [d.page_content for d in docs]
    return any(all(any(a in t for t in texts) for a in path) for path in sets)


def patterns_hit(docs: list, patterns: list[str]) -> bool:
    """정답 패턴이 **전부** 들어 있는가 (probe_retrieval_stress.py 와 같은 기준)."""
    if not patterns:
        return False
    blob = "\n".join(d.page_content for d in docs)
    return all(re.search(p, blob) for p in patterns)


def lexical_overlap(question: str, docs: list) -> float:
    """질문 토큰 중 문맥에 등장하는 비율 — LLM 없는 공짜 판정기.

    BM25 와 같은 토크나이저를 쓴다. 이 값으로 양성·음성이 갈리면
    "판정을 싸게 만든다"(§26 ③)가 성립하고, 안 갈리면 그 선택지는
    이 코퍼스에서 죽는다.
    """
    q = set(bm25_tokenize(question))
    if not q:
        return 0.0
    ctx = set(bm25_tokenize("\n".join(d.page_content for d in docs)))
    return round(len(q & ctx) / len(q), 3)


def build_negative(ranked: list, sets: list[list[str]], patterns: list[str],
                   n: int) -> tuple[list, int]:
    """깊은 순위에서 **근거가 없는** 문서 n개를 위에서부터 고른다.

    문서를 더하면 오라클은 충족 쪽으로만 움직이므로(단조) 탐욕법이 맞다.
    근거를 완성시키는 문서는 건너뛰고 그 수를 센다.
    """
    picked, skipped = [], 0
    for doc in ranked:
        cand = picked + [doc]
        if grounds_satisfied(cand, sets) or patterns_hit(cand, patterns):
            skipped += 1
            continue
        picked = cand
        if len(picked) >= n:
            break
    return picked, skipped


def build_cases(limit: int | None) -> tuple[list[dict], dict]:
    """검색을 돌려 (질문, 문서, 정답라벨) 케이스를 만든다. LLM 은 안 쓴다."""
    raw = json.loads(EVAL_SET.read_text(encoding="utf-8"))
    cases: list[dict] = []
    stats = {"conflict": 0, "short_negative": 0, "no_anchor": 0}

    answerable = [c for c in raw if anchor_sets(c)]
    if limit:
        answerable = answerable[:limit]
    stats["no_anchor"] = len(raw) - len([c for c in raw if anchor_sets(c)])

    top_n = config.GENERATE_TOP_N
    prod_docs: dict[str, list] = {}

    for c in answerable:
        q = c["question"]
        sets = anchor_sets(c)
        pats = c.get("answer_patterns") or []
        docs = context_docs(hybrid_search(q))
        prod_docs[q] = docs
        hit = grounds_satisfied(docs, sets)

        if hit:
            cases.append({"kind": "grounded", "question": q,
                          "type": c.get("type", "fact"), "docs": docs,
                          "expected": GRADE_YES,
                          "overlap": lexical_overlap(q, docs)})
        elif not patterns_hit(docs, pats):
            # 실제 검색이 근거를 못 가져온 자연 발생 음성
            cases.append({"kind": "retrieval-miss", "question": q,
                          "type": c.get("type", "fact"), "docs": docs,
                          "expected": GRADE_NO,
                          "overlap": lexical_overlap(q, docs)})
        else:
            stats["conflict"] += 1

    # ── gold-removed: 같은 질문·같은 검색기, 근거만 빠진 top-6
    saved_top_k = config.TOP_K
    config.TOP_K = DEEP_K
    try:
        for c in answerable:
            q = c["question"]
            sets = anchor_sets(c)
            pats = c.get("answer_patterns") or []
            ranked = hybrid_search(q)
            neg, skipped = build_negative(ranked, sets, pats, top_n)
            if len(neg) < top_n:
                stats["short_negative"] += 1
                continue
            # 같은 청크인지 비교는 **내용**으로 한다 — 깊은 검색은 Document
            # 객체를 새로 만들어 돌려주므로 id()로 비교하면 항상 0이 된다.
            prod = {d.page_content for d in prod_docs.get(q, [])}
            cases.append({
                "kind": "gold-removed", "question": q,
                "type": c.get("type", "fact"), "docs": neg,
                "expected": GRADE_NO,
                "overlap": lexical_overlap(q, neg),
                "skipped_grounding_docs": skipped,
                "kept_from_prod_top_n": sum(1 for d in neg
                                            if d.page_content in prod),
            })
    finally:
        config.TOP_K = saved_top_k

    # ── shuffled: 다른 질문의 top-6 (쉬운 음성 — 기존 지표와 잇는 대조군)
    qs = [c["question"] for c in answerable]
    for i in range(0, len(answerable), 10):
        c = answerable[i]
        q = c["question"]
        other = qs[(i + len(qs) // 2) % len(qs)]
        if other == q or other not in prod_docs:
            continue
        docs = prod_docs[other]
        if grounds_satisfied(docs, anchor_sets(c)) or \
                patterns_hit(docs, c.get("answer_patterns") or []):
            continue          # 같은 사실이 섞여 들어왔다 — 라벨이 거짓이 된다
        cases.append({"kind": "shuffled", "question": q,
                      "type": c.get("type", "fact"), "docs": docs,
                      "expected": GRADE_NO,
                      "overlap": lexical_overlap(q, docs)})

    # ── stress-broken: §26 에서 검색이 실제로 깨진 섭동 질의
    if STRESS_SET.exists() and PROBE.exists():
        probe = json.loads(PROBE.read_text(encoding="utf-8"))
        broken = {r["question"] for r in probe["rows"]
                  if r["gold_in_top_k_original"]
                  and not r["gold_in_top_k_perturbed"]}
        for c in json.loads(STRESS_SET.read_text(encoding="utf-8")):
            if c["question"] not in broken:
                continue
            docs = context_docs(hybrid_search(c["question"]))
            cases.append({"kind": "stress-broken", "question": c["question"],
                          "type": c.get("perturbation", "?"), "docs": docs,
                          "expected": GRADE_NO,
                          "overlap": lexical_overlap(c["question"], docs)})

    # ── out-of-scope: 코퍼스에 답이 없는 질문
    for q in OUT_OF_SCOPE:
        docs = context_docs(hybrid_search(q))
        cases.append({"kind": "out-of-scope", "question": q, "type": "none",
                      "docs": docs, "expected": GRADE_NO,
                      "overlap": lexical_overlap(q, docs)})

    return cases, stats


def summarize(rows: list[dict], variant: str, repeat: int) -> dict:
    """판정 집계. 미탐은 **유형별로** 따로 낸다 — 섞으면 쉬운 음성이 가린다."""
    key = f"verdicts_{variant}"
    total = len(rows) * repeat
    correct = sum(r[f"passed_{variant}"] for r in rows)
    verdicts = [v for r in rows for v in r[key]]

    n_yes = sum(repeat for r in rows if r["expected"] == GRADE_YES)
    n_no = total - n_yes
    fp = sum(repeat - r[f"passed_{variant}"]
             for r in rows if r["expected"] == GRADE_YES)
    fn = sum(repeat - r[f"passed_{variant}"]
             for r in rows if r["expected"] == GRADE_NO)

    by_kind = defaultdict(lambda: {"cases": 0, "judgements": 0, "wrong": 0})
    for r in rows:
        a = by_kind[r["kind"]]
        a["cases"] += 1
        a["judgements"] += repeat
        a["wrong"] += repeat - r[f"passed_{variant}"]
    for a in by_kind.values():
        a["error_rate"] = round(a["wrong"] / a["judgements"] * 100, 1)

    return {
        "variant": variant,
        "accuracy": round(correct / total * 100, 1),
        "always_sufficient_baseline": round(n_yes / total * 100, 1),
        "always_insufficient_baseline": round(n_no / total * 100, 1),
        "false_positive_rate": round(fp / max(n_yes, 1) * 100, 1),
        "false_negative_rate": round(fn / max(n_no, 1) * 100, 1),
        "unparsed_rate": round(verdicts.count(GRADE_UNPARSED) / total * 100, 1),
        "flip_cases": sum(r[f"flipped_{variant}"] for r in rows),
        "by_kind": {k: dict(v) for k, v in sorted(by_kind.items())},
    }


def two_stage_from_recorded(rows: list[dict], repeat: int) -> dict | None:
    """2단 판정(base → answerable 캐스케이드)을 **기록된 판정의 합성**으로 낸다.

    새 호출이 필요 없다. 두 변형이 같은 케이스·같은 문맥에서 이미 판정했고
    temperature 0 에 흔들림 0/262 이므로, "1차가 통과시킨 것만 2차에 묻는다"
    는 정책의 결과는 두 판정 열의 AND 로 **정확히** 결정된다(추정이 아니다).
    1차 `no` 면 2차를 부르지 않으므로 호출 수도 같이 센다.

    fail-open 과 맞춰 `unparsed` 는 통과로 본다 — 그래야 2차까지 간다.
    """
    if not all(f"verdicts_{v}" in rows[0] for v in ("base", "answerable")):
        return None

    def eff(v: str) -> str:
        return GRADE_NO if v == GRADE_NO else GRADE_YES

    second_calls = total = 0
    for r in rows:
        r["verdicts_two_stage"] = []
        for b, a in zip(r["verdicts_base"], r["verdicts_answerable"]):
            total += 1
            if eff(b) == GRADE_NO:
                r["verdicts_two_stage"].append(b)
            else:
                second_calls += 1
                r["verdicts_two_stage"].append(a)
        effective = [eff(v) for v in r["verdicts_two_stage"]]
        r["passed_two_stage"] = sum(e == r["expected"] for e in effective)
        r["flipped_two_stage"] = len(set(r["verdicts_two_stage"])) > 1

    out = summarize(rows, "two_stage", repeat)
    out["derived_from"] = "base·answerable 의 기록된 판정 합성 (새 LLM 호출 없음)"
    out["second_call_rate_pct"] = round(second_calls / total * 100, 1)
    out["judge_calls_per_query"] = round(1 + second_calls / total, 2)
    # answerable 단독과 판정이 갈리는 경우 = 1차만 no 라고 한 자리.
    # 이 수가 작으면 2단은 answerable 에 비용만 얹은 것이다.
    out["differs_from_answerable_judgements"] = sum(
        1 for r in rows
        for b, a in zip(r["verdicts_base"], r["verdicts_answerable"])
        if eff(b) == GRADE_NO and eff(a) == GRADE_YES)
    out["total_judgements"] = total
    return out


def overlap_baseline(rows: list[dict]) -> dict:
    """어휘 겹침 임계값을 쓸어 본다 — LLM 없는 판정기의 최선.

    임계값을 데이터에 맞춰 고르는 것이므로 **낙관적 상한**이다. 그 상한조차
    LLM 판정기보다 못하면 §26 ③은 이 코퍼스에서 닫힌다.
    """
    best = {"threshold": None, "accuracy": 0.0}
    sweep = []
    for t in [i / 20 for i in range(21)]:
        ok = sum((r["overlap"] >= t) == (r["expected"] == GRADE_YES)
                 for r in rows)
        acc = round(ok / len(rows) * 100, 1)
        sweep.append({"threshold": t, "accuracy": acc})
        if acc > best["accuracy"]:
            best = {"threshold": t, "accuracy": acc}
    means = defaultdict(list)
    for r in rows:
        means[r["kind"]].append(r["overlap"])
    return {"best": best, "sweep": sweep,
            "mean_overlap_by_kind": {k: round(sum(v) / len(v), 3)
                                     for k, v in sorted(means.items())}}


def main() -> int:
    ap = argparse.ArgumentParser(description="판정기 미탐 전용 평가")
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--variants", default="base,answerable",
                    help="쉼표로 구분 (src/graph.py의 _GRADE_PROMPTS)")
    ap.add_argument("--limit", type=int, default=None,
                    help="문항 수 제한 (연기 시험용)")
    ap.add_argument("--out", default=str(RESULTS))
    # 50분짜리 측정을 다시 돌리지 않고 집계만 다시 낸다. 2단 판정처럼
    # **기록된 판정의 합성으로 정확히 결정되는** 지표를 나중에 추가할 때 쓴다.
    ap.add_argument("--recompute", metavar="PATH",
                    help="기존 결과 파일의 요약만 재계산 (LLM 호출 없음)")
    args = ap.parse_args()
    variants = [v.strip() for v in args.variants.split(",") if v.strip()]

    if args.recompute:
        path = Path(args.recompute)
        data = json.loads(path.read_text(encoding="utf-8"))
        rows, repeat = data["cases"], data["repeat"]
        data["summary"] = {v: summarize(rows, v, repeat) for v in variants}
        data["lexical_baseline"] = overlap_baseline(rows)
        ts = two_stage_from_recorded(rows, repeat)
        if ts is not None:
            data["summary"]["two_stage"] = ts
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8")
        s = data["summary"]
        print(f"재계산: {path}")
        for v in sorted(s):
            print(f"  {v:12} 정확도 {s[v]['accuracy']}% · "
                  f"미탐 {s[v]['false_negative_rate']}% · "
                  f"오탐 {s[v]['false_positive_rate']}%"
                  + (f" · 판정 호출 {s[v]['judge_calls_per_query']}배"
                     if "judge_calls_per_query" in s[v] else ""))
        return 0

    warmup()
    print(f"케이스 구성 중 (검색만, LLM 없음) …")
    cases, stats = build_cases(args.limit)
    from graph import grade_model
    print(f"판정 모델 {grade_model()} · 변형 {variants} · 케이스 {len(cases)}개 "
          f"× {args.repeat}회\n")
    print(f"  버린 케이스: 오라클 충돌 {stats['conflict']} · "
          f"음성 6개 못 채움 {stats['short_negative']} · "
          f"앵커 없음(거부 문항) {stats['no_anchor']}\n")

    # 첫 LLM 호출은 모델 적재(VRAM)를 포함한다 — 버리는 호출로 예열한다.
    judge_relevance(cases[0]["question"], cases[0]["docs"])

    rows = []
    for i, case in enumerate(cases, 1):
        row = {k: v for k, v in case.items() if k != "docs"}
        line = []
        for variant in variants:
            config.GRADE_PROMPT_VARIANT = variant
            verdicts, raws, secs = [], [], []
            t0 = time.time()
            for _ in range(args.repeat):
                t1 = time.time()
                v, raw = judge_relevance(case["question"], case["docs"])
                secs.append(round(time.time() - t1, 2))
                verdicts.append(v)
                raws.append(raw.strip()[:80])
            effective = [GRADE_NO if v == GRADE_NO else GRADE_YES
                         for v in verdicts]
            n_ok = sum(e == case["expected"] for e in effective)
            row[f"verdicts_{variant}"] = verdicts
            row[f"passed_{variant}"] = n_ok
            row[f"flipped_{variant}"] = len(set(verdicts)) > 1
            # **회차 평균은 캐시 오염됐다 — 판정 비용으로 쓰지 말 것.** 같은
            # 질문·같은 문맥을 연속 repeat회 넣으므로 2회차부터 ollama
            # 프롬프트 캐시를 그대로 맞는다(§26에서 A/B 지연을 통째로
            # 무효화한 결함과 같다). 비교가 필요하면 secs_*[0]만 쓴다.
            row[f"sec_{variant}"] = round((time.time() - t0) / args.repeat, 2)
            row[f"secs_{variant}"] = secs
            line.append(f"{variant[:4]} {n_ok}/{args.repeat}")
        config.GRADE_PROMPT_VARIANT = variants[0]
        print(f"[{case['kind'][:13]:13}] {' · '.join(line)} "
              f"기대 {case['expected']:<4} "
              f"겹침 {case['overlap']:.2f} {case['question'][:38]}")
        rows.append(row)

    out = {"env": run_metadata(), "repeat": args.repeat,
           "deep_k": DEEP_K, "top_n": config.GENERATE_TOP_N,
           "dropped": stats,
           "summary": {v: summarize(rows, v, args.repeat) for v in variants},
           "lexical_baseline": overlap_baseline(rows),
           "cases": rows}

    # 2단 판정은 기록된 판정의 합성이라 새 호출이 필요 없다 — 저장 전에
    # 붙여 둔다(LLM을 안 쓰므로 여기서 죽을 위험도 없다).
    ts = two_stage_from_recorded(rows, args.repeat)
    if ts is not None:
        out["summary"]["two_stage"] = ts
        variants = variants + ["two_stage"]

    # **요약을 찍기 전에 저장한다.** print 한 줄이 인코딩으로 터져 560회
    # 측정을 통째로 날린 적이 있다(ab_prompt_variant.py 주석). 50분짜리
    # 측정을 가장 싼 코드에 인질로 잡히게 두지 않는다.
    Path(args.out).write_text(
        json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n저장: {args.out}")

    print("\n===== 판정기 미탐 (유형별) =====")
    head = "  ".join(f"{v:>14}" for v in variants)
    print(f"{'유형':14} {'케이스':>5}  {head}   ← 오판율")
    kinds = out["summary"][variants[0]]["by_kind"]
    for kind in kinds:
        cells = "  ".join(
            f"{out['summary'][v]['by_kind'][kind]['error_rate']:>13.1f}%"
            for v in variants)
        print(f"{kind:14} {kinds[kind]['cases']:>5}  {cells}")
    for v in variants:
        s = out["summary"][v]
        print(f"\n[{v}] 정확도 {s['accuracy']}% "
              f"(항상 통과 {s['always_sufficient_baseline']}% / "
              f"항상 차단 {s['always_insufficient_baseline']}%)")
        print(f"     오탐 {s['false_positive_rate']}% · "
              f"미탐 {s['false_negative_rate']}% · "
              f"파싱실패 {s['unparsed_rate']}% · "
              f"흔들림 {s['flip_cases']}/{len(rows)}")
    lb = out["lexical_baseline"]
    print(f"\nLLM 없는 어휘 겹침 판정기 최선: {lb['best']['accuracy']}% "
          f"(임계 {lb['best']['threshold']}) — 임계를 데이터에 맞춘 상한")
    print(f"  유형별 평균 겹침: {lb['mean_overlap_by_kind']}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
