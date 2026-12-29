"""컷오프를 올리면 커버리지가 오르는가, 그리고 그게 이 하드웨어에 들어가는가.

`probe_coverage_depth.py` 와 `sweep_fusion.py` 가 §27 의 네 번째 갈래를
여기까지 좁혔다 — 현행이 못 올리는 6문항에서 근거는 벡터 목록 25위 안에
있고(1문항만 어느 목록에도 없음), 융합 규칙은 범인이 아니다(RRF_K 1~1000
전 구간이 **같은 115문항**, 번갈아 뽑기도 같은 115, 각 검색기 단독은 더
나쁨). 남은 손잡이는 **컷오프**뿐이다.

그런데 컷오프는 공짜가 아니다. 두 손잡이가 따로 논다:

    TOP_K           융합에 넣을 후보를 몇 개 뽑는가
    GENERATE_TOP_N  그중 몇 개를 grade, generate 에 넘기는가

TOP_K 만 올리면 **손해**다 — 후보가 깊어지면 RRF 가 '양쪽이 동의한 문서'를
위로 올려 한쪽에서만 잡힌 근거를 더 밀어낸다(실측: 생성 6개 고정일 때
satisfied@6 이 TOP_K 6,8 에서 95.0%, 10,12 에서 94.2%, 20 에서 88.4%).
그러니 이득을 보려면 GENERATE_TOP_N 도 같이 올려야 하고, 그 순간 프롬프트가
길어져 `NUM_CTX` 에 부딪힌다.

**ollama 는 긴 프롬프트를 자르지 않는다 — 400 으로 거절한다.** 그래서
"넘치면 품질이 조금 나빠진다"가 아니라 **그 문항은 아예 안 돌아간다.**
한도를 추정으로 두면 안 되는 이유다. 그래서 글자→토큰 비율을 가정하지 않고
설정마다 **가장 긴 프롬프트를 실제로 ollama 에 보내** 토큰 수를 받는다
(초기 추정 2.05자/토큰은 틀렸고 실측은 1.83자/토큰이었다 — 그 차이가
(8,8), (10,8) 의 통과 여부를 뒤집는다).

프롬프트는 노드가 쓰는 것과 **같은 경로**로 만든다 —
`context_docs → order_for_prompt → context_text → generate_prompt()`.
문맥 글자수만 세면 템플릿과 질문이 빠져 한도를 낮게 잡는다.

**generate 프롬프트만 재면 한도를 낮게 잡는다.** 처음엔 그렇게 재서
(10,9) 의 최장 프롬프트를 7,256 토큰으로 보고 `NUM_CTX=8192` 면 된다고
판단했는데, 140문항 A/B 의 두 번째 조건이 26번째 문항에서 **grade 노드**의
400 으로 죽었다. `grade` 는 `context_docs(...)` 를 그대로 받아
`judge_relevance` 로 넘기므로 **generate 와 같은 문맥**을 보고, `verify` 도
같은 문맥에 생성된 답변까지 얹는다. 즉 한도를 정하는 것은 generate 가 아니라
**세 노드 중 가장 긴 프롬프트**다. 그래서 셋을 다 잰다.

토큰 세기는 공짜가 아니라(프롬프트마다 ollama 호출 1회) 설정마다 전 문항을
다 세지는 않는다. 글자수는 공짜이므로 전 문항 × 세 노드를 글자수로 재고
상위 몇 개만 실제로 토큰을 센다 — 같은 코퍼스 안에서 글자수 1위가 토큰 1위가
아닐 수는 있어도, 상위 몇 개 안에는 반드시 들어간다.

    python eval/sweep_cutoff_budget.py
    python eval/sweep_cutoff_budget.py --top-k 6 10 --gen-n 6 9
"""
import argparse
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import config  # noqa: E402
import eval_coverage as cov  # noqa: E402
from graph import (VERIFY_PROMPT, context_docs, context_text,  # noqa: E402
                   generate_prompt, grade_prompt, hybrid_search,
                   order_for_prompt)
from route import ROUTES, classify_question_type  # noqa: E402
from runmeta import run_metadata  # noqa: E402

EVAL_SET = Path(__file__).parent / "eval_set.json"
RESULTS = Path(__file__).parent / "results_cutoff_budget.json"


# verify 프롬프트에는 생성된 답변이 들어간다. 길이를 보수적으로 잡으려고
# 기록에서 가장 긴 답변을 쓴다 — 짧은 답을 끼우면 한도를 낮게 잡는다.
def _longest_recorded_answer() -> str:
    best = ""
    for name in sorted(Path(__file__).parent.glob("results_140q_*.json")):
        try:
            rows = json.loads(name.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        for r in (rows.get("results") if isinstance(rows, dict) else rows) or []:
            a = (r or {}).get("answer") or ""
            if len(a) > len(best):
                best = a
    return best or ("답변 " * 200)


def node_prompts(question: str, docs: list, answer: str) -> dict[str, str]:
    """grade, generate, verify 세 노드의 프롬프트 전문을 실제 경로로 만든다.

    셋 다 같은 `context_docs(...)` 를 본다. generate 만 `order_for_prompt`
    를 거치는데 순서만 바뀌고 길이는 같다.
    """
    st = (ROUTES.get(classify_question_type(question), {})
          if config.TYPE_ROUTING else {})
    docs = context_docs(docs, st)
    ctx = context_text(docs)
    ctx_gen = context_text(order_for_prompt(docs))
    join = lambda msgs: "\n".join(m.content for m in msgs)  # noqa: E731
    return {
        "grade": join(grade_prompt().format_messages(
            question=question, context=ctx)),
        "generate": join(generate_prompt().format_messages(
            question=question, context=ctx_gen)),
        "verify": join(VERIFY_PROMPT.format_messages(
            context=ctx, answer=answer)),
    }


def count_tokens(prompt: str) -> int | None:
    """ollama 에 보내 prompt_eval_count 를 받는다 — 추정하지 않는다.

    num_ctx 를 크게 줘서 이 호출 자체가 한도에 걸리지 않게 한다. 토큰을
    세는 것이 목적이므로 num_predict 는 1.
    """
    body = json.dumps({"model": config.LLM_MODEL, "prompt": prompt,
                       "stream": False,
                       "options": {"num_predict": 1, "num_ctx": 32768}}
                      ).encode()
    req = urllib.request.Request("http://localhost:11434/api/generate", body,
                                 {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=900) as r:
            return json.load(r).get("prompt_eval_count")
    except (urllib.error.URLError, OSError, json.JSONDecodeError) as e:
        print(f"  [warn] 토큰 수를 못 받음: {e}")
        return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--top-k", type=int, nargs="+", default=[6, 8, 10, 12])
    ap.add_argument("--gen-n", type=int, nargs="+", default=[6, 7, 8, 9, 10])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--probe", type=int, default=4,
                    help="설정마다 실제로 토큰을 셀 최장 후보 수")
    ap.add_argument("--out", default=str(RESULTS))
    args = ap.parse_args()

    raw = json.loads(EVAL_SET.read_text(encoding="utf-8"))
    with open(config.CHUNKS_PATH, encoding="utf-8") as f:
        chunks = [json.loads(line)["page_content"] for line in f]
    qs = [c["question"] for c in raw]
    if args.limit:
        qs = qs[:args.limit]
        raw = raw[:args.limit]
    paths = {}
    for c in raw:
        s = c.get("gold_anchor_sets") or (
            [[a] for a in c["gold_anchors"]] if c.get("gold_anchors") else None)
        if s:
            paths[c["question"]] = [[cov.anchor_chunks(a, chunks) for a in p]
                                    for p in s]
    print(f"{len(qs)}문항 (커버리지 라벨 {len(paths)}문항) | 청크 {len(chunks)}개 "
          f"| NUM_CTX {config.NUM_CTX}\n")

    answer = _longest_recorded_answer()
    print(f"  verify 프롬프트에 끼울 답변: 기록 최장 {len(answer)}자\n")

    cut0, gen0 = config.TOP_K, config.GENERATE_TOP_N
    base_ok, out = None, {}
    print(f"  {'TOP_K':>6}{'생성N':>6}{'satisfied@N':>13}{'(문항)':>8}"
          f"{'구제':>5}{'망가짐':>7}{'최장프롬프트':>14}{'토큰':>8}{'한도내':>8}")
    for tk in args.top_k:
        for gn in args.gen_n:
            if gn > tk:
                continue
            config.TOP_K, config.GENERATE_TOP_N = tk, gn
            ok, cands = set(), []
            for q in qs:
                docs = hybrid_search(q)
                for node, p in node_prompts(q, docs, answer).items():
                    cands.append((len(p), node, q, p))
                if q in paths:
                    got = {d.metadata.get("chunk_index") for d in docs[:gn]}
                    if cov.score(paths[q], got)[0]:
                        ok.add(q)
            # 글자수 상위 후보만 실제로 토큰을 센다 (위 docstring 참고).
            cands.sort(key=lambda t: -t[0])
            n_tok, worst = None, None
            for n_ch, node, q, p in cands[:args.probe]:
                t = count_tokens(p)
                if t is not None and (n_tok is None or t > n_tok):
                    n_tok, worst = t, (node, q, n_ch)
            longest = (worst, cands[0][0] if cands else 0)
            if base_ok is None:
                base_ok = ok
            fits = None if n_tok is None else n_tok < config.NUM_CTX
            out[f"{tk}/{gn}"] = {
                "top_k": tk, "generate_top_n": gn,
                "satisfied_n": len(ok),
                "satisfied_pct": round(len(ok) / len(paths) * 100, 1),
                "rescued": sorted(ok - base_ok),
                "broken": sorted(base_ok - ok),
                "longest_prompt_chars": longest[1],
                "longest_prompt_tokens": n_tok,
                "longest_prompt_node": worst[0] if worst else None,
                "longest_prompt_question": worst[1] if worst else None,
                "fits_num_ctx": fits,
            }
            print(f"  {tk:>6}{gn:>6}{out[f'{tk}/{gn}']['satisfied_pct']:>12}%"
                  f"{len(ok):>8}{len(ok - base_ok):>5}{len(base_ok - ok):>7}"
                  f"{longest[1]:>14}{str(n_tok):>8}"
                  f"{(worst[0] if worst else '?'):>10}"
                  f"{('예' if fits else '아니오' if fits is not None else '?'):>8}"
                  + ("   <- 현행" if (tk, gn) == (cut0, gen0) else ""))
    config.TOP_K, config.GENERATE_TOP_N = cut0, gen0

    gain = {k: v for k, v in out.items() if v["rescued"]}
    inside = {k: v for k, v in gain.items() if v["fits_num_ctx"]}
    print(f"\n구제가 있는 설정 {len(gain)}개, 그중 NUM_CTX {config.NUM_CTX} "
          f"안에 드는 것 {len(inside)}개")
    for k, v in sorted(gain.items(), key=lambda kv: kv[1]["longest_prompt_tokens"] or 0):
        print(f"  {k}: 구제 {len(v['rescued'])} 망가짐 {len(v['broken'])} "
              f"| 최장 {v['longest_prompt_tokens']}토큰 "
              f"| 한도내 {'예' if v['fits_num_ctx'] else '아니오'}")
        for q in v["rescued"]:
            print(f"      + {q[:54]}")
    if not inside:
        print("\n  ** 커버리지를 올리는 설정은 전부 한도 밖이다 — 이 갈래의 이득은 "
              "NUM_CTX 를 올려야만 닿는다.")

    Path(args.out).write_text(json.dumps({
        "env": run_metadata(),
        "params": {"top_k": args.top_k, "gen_n": args.gen_n,
                   "num_ctx": config.NUM_CTX, "n_questions": len(qs),
                   "n_coverage_labelled": len(paths), "n_chunks": len(chunks),
                   "token_count": "ollama prompt_eval_count — 추정 아님"},
        "baseline": f"{cut0}/{gen0}",
        "grid": out,
        "gain_inside_budget": sorted(inside),
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n저장: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
