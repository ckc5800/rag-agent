"""채점 패턴 감사 — 정답을 오답으로 세고 있지 않은가.

실제로 겪은 일: 팝 노이즈 질문의 패턴이 `Residual Buffer`만 허용했는데
문서에는 `잉여 버퍼`라는 표기도 있었다. 모델이 후자로 답하자 **근거에
충실한 정답이 오답으로 집계**됐다. 웹소켓 질문도 같은 이유로
(`password_changed_at` vs `pwd_changed_at`) 깎이고 있었다. 두 건이면
10문항 평가에서 20%p다 — 채점기가 모델보다 더 틀리고 있었던 셈이다.

기계가 대신 판단할 수 없는 문제라(동의어인지 다른 개념인지는 사람이
정한다) `audit_gold.py`와 같은 방침을 따른다: **후보만 제시하고 판단은
사람이 한다.** 다만 기계가 확정할 수 있는 것 하나는 실패로 처리한다 —
**코퍼스의 어떤 청크와도 매치되지 않는 패턴**은 정답이 존재할 수 없으므로
그 케이스는 영원히 실패한다. 그건 명백한 버그다.

**2026-12-29 확장 — "매치 0" 만으로는 안 잡히는 세 가지가 있었다(§29).**

검색 쪽 갈래를 재다 막힌 문항을 하나씩 열어 보니, 코퍼스와 매치되는데도
정답을 떨구는 패턴이 둘 나왔다. 기존 검사는 둘 다 통과시킨다:

  ① 근거 밖에서만 매치 — `음성\\s*복제|ICL` 은 코퍼스와 매치된다(TTS
     가이드 문서에 '음성복제' 가 있다). 그런데 이 문항의 **근거 청크**는
     resume.md 의 기능 확장 줄이고 거기엔 "화자 목소리를 복제하는 기능"
     이라고 적혀 있다. 코퍼스도 정답도 쓰지 않는 표기를 요구한 셈이라,
     근거에 충실한 답이 오답으로 집계됐다(실측 확인).
  ② 라벨이 옛 수치를 들고 있음 — TTFB 문항의 패턴은 `2292`, `334` 인데
     코퍼스는 "양쪽 다 완주시킨 비교 기준 TTFB 1,943ms → 985ms
     (49% 단축). 아래 로그의 2,292ms → 334ms" 로 **두 기준을 구분**해
     적어 둔다. 모델은 코퍼스가 비교 기준이라고 명시한 쪽을 답했다.
     같은 평가셋의 다른 문항은 `49\\s*%` 를 정답으로 요구해 내부적으로도
     어긋나 있었다.
  ③ 숫자 경계 없음 — `50\\s*ms` 가 "250ms" 에도 걸리는 유형(§10 에서 5건
     막았다). 반대 방향, 즉 오답을 통과시키는 결함이다. 왼쪽에 숫자가
     붙는 경우만 신고한다 — 오른쪽 인접은 소수 반올림 허용이나 긴 번호의
     접두 일치로 **의도된 것일 때가 많아서**, 같이 신고했더니 정작 봐야 할
     왼쪽 경고가 묻혔다.

그래서 세 검사를 더한다. ①②는 **근거 청크와 대조**해야 보이므로
gold 앵커가 가리키는 청크를 따로 모아 패턴과 맞춰 본다. 그리고
`--answers` 로 실제 실행 기록을 받아, 떨궈진 답변을 거부인지 아닌지로
갈라 본다 — 거부가 아닌데 일부 패턴만 어긋난 문항이 ①의 모양이다.

판단은 여전히 사람이 한다. 새 검사는 전부 **후보 제시**이고, exit 1 은
기존대로 "매치 0" 에만 건다 — 후보를 CI 실패로 만들면 평가셋을 못 건드린다.

    python eval/audit_patterns.py            # 리포트
    python eval/audit_patterns.py --strict   # 매치 0인 패턴이 있으면 exit 1 (CI용)
    python eval/audit_patterns.py --answers eval/results_140q_9b_corpus_db8b5ae0_run1.json
"""
import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import config  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import REFUSAL  # noqa: E402

EVAL_SET = Path(__file__).parent / "eval_set.json"

# 추론형은 **답이 원문에 없는 게 정상**이다. "2023년 논문 몇 편?"의 답 '3편'은
# 표의 행을 세야 나오는 값이라 코퍼스 어디에도 그 문자열이 없다. 이 유형에
# 패턴-코퍼스 매치를 요구하면 정상 문항을 버그로 신고하게 된다.
# 대신 gold_anchors(정답 근거가 있는 청크를 가리키는 문자열)로 검증한다.
DERIVED_TYPES = {"aggregation", "comparison"}

# 같은 개념이 코퍼스에서 두 표기로 쓰이는지 보려고, 패턴에서 뽑은 핵심
# 토큰 주변을 사람이 눈으로 볼 수 있게 찍는다.
_TOKEN = re.compile(r"[0-9A-Za-z_가-힣]{3,}")

# 수치 패턴이 단위 여러 개를 한꺼번에 허용하면(예: `9\s*(개|건|편)`),
# 모델이 **다른 슬롯의 수치를 잘못 말한 것**이 우연히 매치될 수 있다.
# 실제 사례: "합치면 몇 개?"(정답 9개)에 모델이 "논문 수는 9편이고 …
# 총 11개"라고 답했는데 — 최종 결론은 11로 오답인데 — 잘못 센 "9편"이
# `9\s*(개|건|편)`의 편 분기에 걸려 PASS로 집계됐다. 질문이 묻는 단위
# 하나로 좁히면(`9\s*개`) 이 오매치가 구조적으로 막힌다.
_MULTI_UNIT = re.compile(r"\d[^|()]*\((?:개|건|편|번|회|명|대|배)"
                         r"(?:\|(?:개|건|편|번|회|명|대|배))+\)")


# 리터럴 숫자를 담은 패턴 — 경계가 없으면 더 긴 숫자 안에도 걸린다.
_HAS_DIGITS = re.compile(r"\d{2,}")   # 패턴 안의 리터럴 숫자 2자리 이상

# 답변에서 뽑을 수치 토큰. 천단위 콤마를 허용해 '1,943' 을 하나로 본다.
_NUM_IN_ANSWER = re.compile(r"\d[\d,]{1,}")

# 거부 문구 자체를 패턴에 적어 둔 경우를 가려내려고
_REFUSAL_PHRASE = re.compile(r"찾을 수 없|정보가 없|포함되어 있지 않|"
                             r"확인할 수 없|없습니다")


def evidence_chunks(case: dict, chunks: list[dict]) -> set[int]:
    """gold 앵커가 가리키는 청크 — 즉 **이 문항의 근거**.

    패턴은 코퍼스 어딘가가 아니라 근거 청크와 맞아야 한다. 근거 밖에서만
    매치되는 패턴은 모델에게 "답과 상관없는 문서의 표기로 답하라"고
    요구하는 것과 같다.
    """
    sets = case.get("gold_anchor_sets") or (
        [[a] for a in case["gold_anchors"]] if case.get("gold_anchors") else [])
    out: set[int] = set()
    for path in sets:
        for anchor in path:
            out |= {i for i, c in enumerate(chunks)
                    if anchor in c["page_content"]}
    return out


def digit_boundary_risk(pattern: str,
                        chunks: list[dict]) -> tuple[str, str] | None:
    """패턴의 숫자 매치가 더 긴 숫자 안에 들어앉는 자리가 있는가.

    좌우를 **구분해서** 돌려준다. 둘은 뜻이 다르다:

      왼쪽에 숫자  `11\\s*개` 가 "511개" 에 걸리는 유형. 거의 언제나 버그다
      오른쪽에 숫자 `0[.]27` 이 "0.2739" 에 걸리는 유형. 소수 자리를 일부러
                   잘라 반올림을 허용한 패턴이라 **의도된 것일 때가 많다**

    처음에는 둘을 같이 신고했더니 의도된 자리까지 경고가 떠서, 정작 봐야 할
    왼쪽 경고가 묻혔다. 경고가 늑대 소년이 되면 아무도 안 본다.
    """
    if not _HAS_DIGITS.search(pattern):
        return None
    right = None
    for c in chunks:
        t = c["page_content"]
        for m in re.finditer(pattern, t):
            snip = t[max(0, m.start() - 20):m.end() + 20].replace("\n", " ")
            if m.start() and t[m.start() - 1].isdigit():
                return ("왼쪽", snip)          # 더 긴 숫자의 꼬리에 걸렸다
            if m.end() < len(t) and t[m.end()].isdigit():
                right = right or ("오른쪽", snip)
    return right


def load_chunks() -> list[dict]:
    with open(config.CHUNKS_PATH, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def audit_answers(path: Path, cases: list[dict],
                  chunks: list[dict]) -> None:
    """실행 기록의 **떨궈진 답변**을 본다 — 모델이 틀린 건지 패턴이 틀린 건지.

    셋으로 가른다:

      거부 답변            모델이 근거를 못 찾았거나 안 믿었다. 패턴 문제 아님
      비거부, 일부만 미스   근거는 찾았는데 한 항목의 표기가 다르다 ← ①의 모양
      비거부, 전부 미스     다른 사실을 말했다. 그 값이 **근거 청크 안에**
                          있으면 라벨이 옛 값을 들고 있는 것일 수 있다 ← ②

    마지막 갈래가 TTFB 문항에서 실제로 일어났다. 모델이 답한 1,943 / 985 는
    근거 청크에 있고, 패턴이 요구한 2292 / 334 는 다른 청크(로그)에 있었다.
    """
    from evaluate import is_pass, normalize_punctuation

    rec = json.loads(path.read_text(encoding="utf-8"))
    rows = {c["question"]: c for c in rec.get("cases", [])}
    r_ctx = {c["question"]: c.get("contexts") or [] for c in rec.get("cases", [])}
    byq = {c["question"]: c for c in cases}
    fp = rec.get("env", {}).get("index_chunks_md5", "?")
    print(f"\n===== 실행 기록 대조: {path.name} (코퍼스 {str(fp)[:8]}) =====")
    buckets = {"거부": [], "일부 미스": [], "전부 미스": []}
    for q, r in rows.items():
        if r.get("pass") or q not in byq:
            continue
        case, ans = byq[q], r["answer"]
        pats = case.get("answer_patterns") or case.get("expected_keywords") or []
        norm = normalize_punctuation(ans)
        refused = bool(REFUSAL.search(norm))
        miss = [p for p in pats if not re.search(p, norm)]
        if case.get("expect_refusal"):
            # 채점기는 expect_refusal 에서 바로 돌아간다 — answer_patterns 를
            # 아예 읽지 않는다. 미스로 적으면 없는 결함을 신고하게 된다.
            buckets["전부 미스" if not refused else "거부"].append(
                (q, case, ans, []))
            continue
        if refused:
            buckets["거부"].append((q, case, ans, miss))
        elif len(miss) < len(pats):
            buckets["일부 미스"].append((q, case, ans, miss))
        else:
            buckets["전부 미스"].append((q, case, ans, miss))

    for name in ("일부 미스", "전부 미스", "거부"):
        items = buckets[name]
        head = {"일부 미스": "?? 패턴 후보 1순위 — 근거는 찾고 표기만 다름",
                "전부 미스": "?? 다른 사실을 말함 — 근거 청크와 대조할 것",
                "거부": "   거부 — 패턴 문제 아님"}[name]
        print(f"\n  [{name}] {len(items)}문항  {head}")
        for q, case, ans, miss in items:
            print(f"    - ({case.get('type')}) {q[:52]}")
            ctx = "\n".join(r_ctx.get(q, []))
            for p in miss:
                where = "회수된 문맥에 있음" if (ctx and re.search(p, ctx)) \
                    else "회수된 문맥 어디에도 없음"
                print(f"        미스 {p!r} — {where}")
            if ctx and all(not re.search(p, ctx) for p in miss):
                # 패턴이 요구하는 표기가 모델이 **본 적 없는** 문자열이다.
                # 검색이 실패했거나, 라벨이 근거와 다른 문서의 표기를
                # 들고 있거나 둘 중 하나다. 어느 쪽인지는 앵커를 보면 갈린다.
                ev = evidence_chunks(case, chunks)
                seen_ev = [i for i in ev
                           if chunks[i]["page_content"][:60] in ctx]
                print(f"        ** 요구 표기가 회수 문맥에 없음 | 근거 청크 "
                      f"{sorted(ev)[:5]} 중 회수된 것 {seen_ev[:5]}")
            if name == "전부 미스":
                ev = evidence_chunks(case, chunks)
                nums = {n.replace(",", "") for n in _NUM_IN_ANSWER.findall(ans)}
                in_ev = sorted({n for n in nums if any(
                    n in chunks[i]["page_content"].replace(",", "")
                    for i in ev)})
                if in_ev:
                    print(f"        답변의 수치 중 근거 청크에 있는 것: "
                          f"{in_ev[:8]} — 라벨이 옛 값일 수 있다")
            print(f"        답: {ans[:120]}")

    # 채점기를 그대로 다시 돌려 기록과 일치하는지 — 계측기 확인
    mismatch = [q for q, r in rows.items() if q in byq
                and is_pass(r["answer"], byq[q]) != bool(r.get("pass"))]
    print(f"\n  채점기 재적용: 기록과 불일치 {len(mismatch)}문항"
          + (f" {mismatch[:3]}" if mismatch else " (일치)"))


def main() -> int:
    ap = argparse.ArgumentParser(description="채점 패턴 감사")
    ap.add_argument("--strict", action="store_true",
                    help="코퍼스와 매치되지 않는 패턴이 있으면 exit 1")
    ap.add_argument("--answers", default=None,
                    help="실행 기록(results*.json)과 대조 — 떨궈진 답변을 본다")
    args = ap.parse_args()

    chunks = load_chunks()
    corpus = "\n".join(c["page_content"] for c in chunks)
    cases = json.loads(EVAL_SET.read_text(encoding="utf-8"))

    dead: list[tuple[str, str]] = []
    no_leak_check: list[str] = []
    print(f"평가셋 {len(cases)}문항, 코퍼스 {len(chunks)}청크\n")

    for case in cases:
        q = case["question"]
        if case.get("expect_refusal"):
            # 거부가 정답인 케이스는 코퍼스에 답이 **없어야** 정상이다.
            pats = case.get("answer_patterns", [])
            # 여기 들어가야 할 것은 **코퍼스에 있으면 안 되는 답** 이다.
            # 거부 문구("찾을 수 없")를 넣어 두면 채점기는 그것을 읽지 않고
            # (expect_refusal 에서 먼저 돌아간다), 아래 누출 검사도 영원히
            # 통과한다 — 검사가 있는 척하면서 아무것도 안 보는 상태다.
            if pats and all(_REFUSAL_PHRASE.search(x) for x in pats):
                print(f"[?? 죽은 거부 라벨    ] {q[:44]}")
                print(f"      {pats} — 채점기가 읽지 않는 거부 문구다. "
                      f"누출 검사도 무력화된다")
                continue
            if not pats:
                # 19문항 전부에 같은 문구를 찍으면 진짜 경고가 묻힌다.
                # 모아서 한 줄로 낸다. 애초에 코퍼스에 답이 없는 질문
                # (혈액형, MBTI)은 금지 문자열을 적을 수가 없으므로
                # 결함이 아니라 **감지 불가** 가 맞는 상태다.
                no_leak_check.append(q)
                continue
            leaked = [p for p in pats if re.search(p, corpus)]
            state = "!! 코퍼스에 답이 있다" if leaked else "OK(거부 기대)"
            print(f"[{state:<16}] {q[:44]}")
            continue

        derived = case.get("type") in DERIVED_TYPES

        # 추론형은 앵커로 검증한다 — 근거 청크가 코퍼스에 실재해야 한다
        for a in case.get("gold_anchors", []):
            if not any(a in c["page_content"] for c in chunks):
                dead.append((q, f"anchor:{a}"))
                print(f"[!! 앵커 매치 0       ] {q[:40]}")
                print(f"      앵커 {a!r} 를 담은 청크가 없다 — 근거가 사라졌다")

        patterns = case.get("answer_patterns") or case.get("expected_keywords", [])
        for p in patterns:
            if _MULTI_UNIT.search(p):
                print(f"[?? 다단위 수치 패턴  ] {q[:40]}")
                print(f"      {p!r} — 단위 여러 개를 허용하면 다른 슬롯의"
                      " 오답 수치가 우연히 매치될 수 있다. 질문이 묻는"
                      " 단위 하나로 좁힐 것")
            risk = digit_boundary_risk(p, chunks)
            if risk:
                side, snip = risk
                tag = "숫자 경계 없음" if side == "왼쪽" else "오른쪽 숫자 인접"
                print(f"[?? {tag:<16}] {q[:40]}")
                print(f"      {p!r} 이 {side}에 숫자가 붙은 자리에서도"
                      f" 매치된다  …{snip}…")
                print("      왼쪽이면 오답이 통과한다(§10). 오른쪽은 의도된"
                      " 것일 때가 많다 — 소수 반올림 허용(0.27 로 0.2739 를"
                      " 받음)이나 긴 번호의 접두 일치(102538225 로"
                      " 1025382250000 을 받음)")

            hits_idx = [i for i, c in enumerate(chunks)
                        if re.search(p, c["page_content"])]
            hits = [chunks[i] for i in hits_idx]
            if not hits:
                if derived:
                    # 세거나 비교해야 나오는 답이라 원문에 없는 게 맞다
                    print(f"[추론형(매치 0 정상) ] {q[:40]}")
                    print(f"      {p!r} — 답이 원문에 없다. 앵커로 검증됨")
                    continue
                dead.append((q, p))
                print(f"[!! 매치 0            ] {q[:40]}")
                print(f"      패턴 {p!r} 이 어떤 청크에도 없다 — 이 케이스는"
                      " 영원히 실패한다")
                continue

            if all(c["metadata"].get("superseded") for c in hits):
                print(f"[?? 보관본에서만 매치 ] {q[:40]}")
                print(f"      {p!r} 이 현행본 청크와는 안 맞는다 — 라벨이"
                      " 옛 판의 값을 들고 있을 수 있다")

            # ① 근거 청크와 대조. 추론형은 답이 원문에 없는 게 정상이라 빼고,
            # 덫(trap)도 뺀다 — 올바른 답이 "없다" 라는 **부정** 이라서 그것을
            # 증언하는 근거 청크가 있을 수 없다. 넣어 두면 정상 문항이
            # 매번 후보로 올라와 진짜 신호를 가린다.
            ev = evidence_chunks(case, chunks)
            if ev and not derived and case.get("type") != "trap":
                if not (set(hits_idx) & ev):
                    print(f"[?? 근거 밖에서만 매치] {q[:40]}")
                    print(f"      {p!r} 이 코퍼스와는 맞지만 이 문항의 근거"
                          f" 청크 {sorted(ev)[:6]} 와는 안 맞는다")
                    print(f"      매치된 곳: "
                          f"{sorted({c['metadata'].get('source') for c in hits})}")
                    print("      근거에 충실한 답이 오답으로 집계될 수 있다")

            # 사람이 동의 표기를 눈으로 찾을 수 있게, 매치 주변을 보여준다
            m = re.search(p, hits[0]["page_content"])
            s = max(0, m.start() - 30)
            snip = hits[0]["page_content"][s:m.end() + 30].replace("\n", " ")
            print(f"[{len(hits):>2}청크 매치         ] {q[:40]}")
            print(f"      {p!r}  …{snip}…")

    if no_leak_check:
        print(f"\n[   누출 검사 없음     ] 거부 문항 {len(no_leak_check)}개 — "
              f"코퍼스에 있으면 안 되는 답을 적어 둘 수 없는 질문들")
        print(f"      {', '.join(q[:16] for q in no_leak_check[:6])} 외 "
              f"{max(0, len(no_leak_check) - 6)}개")

    if args.answers:
        audit_answers(Path(args.answers), cases, chunks)

    print("\n※ 이 스크립트는 '동의 표기가 있는지'를 대신 판단하지 않는다."
          "\n   위 스니펫을 보고, 같은 사실을 문서가 다른 말로도 쓰고 있다면"
          "\n   그 표기를 패턴에 추가할 것 (예: 'Residual Buffer|잉여 버퍼')."
          "\n   채점 기준을 바꾸면 이전 버전과의 비교가 끊기므로 README에"
          "\n   변경 시점을 남길 것.")

    if dead:
        print(f"\n[FAIL] 코퍼스와 매치되지 않는 패턴 {len(dead)}건")
        return 1 if args.strict else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
