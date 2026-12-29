"""손잡이 지문이 다시 드리프트하지 않는지 고정한다.

cache.py와 runmeta.py가 각자 손으로 적은 목록을 들고 있다가 둘 다 새 손잡이를
놓쳤다(17개 중 10개, 5개). 그래서 HYDE=1로 띄우면 HYDE=0 시절 캐시 답이 그대로
나왔다 — 캐시 모듈이 막겠다고 선언한 사고다. config._env 통로 하나로 모았으니,
그 통로를 우회하는 순간 실패하게 만든다.
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import cache  # noqa: E402
import config  # noqa: E402


def test_every_env_knob_goes_through_the_helper():
    src = (ROOT / "src" / "config.py").read_text(encoding="utf-8")
    # _env 정의 본문 한 줄만 예외
    strays = [ln.strip() for ln in src.splitlines()
              if "os.environ.get" in ln and "def _env" not in ln
              and "cast(os.environ.get" not in ln]
    assert not strays, f"_env를 우회한 손잡이: {strays}"


def test_knobs_covers_all_uppercase_env_settings():
    src = (ROOT / "src" / "config.py").read_text(encoding="utf-8")
    declared = set(re.findall(r'_env\("(\w+)"', src))
    assert declared == set(config.knobs()), (
        f"선언 {declared - set(config.knobs())} / "
        f"등록 {set(config.knobs()) - declared}")
    assert len(declared) >= 17


def test_cache_key_changes_when_any_knob_changes(monkeypatch):
    """어떤 손잡이를 바꿔도 캐시 키가 달라져야 한다 — 이게 깨진 게 원래 버그."""
    base = cache._cache_key("질문")
    for name, value in config.knobs().items():
        # float 도 받는다 — REWRITE_TEMPERATURE(§28)가 첫 실수 손잡이다
        flipped = (not value) if isinstance(value, bool) else \
                  (value + 1) if isinstance(value, (int, float)) else \
                  value + "_x"
        # 모듈 속성을 바꾼다 — A/B 스크립트가 실제로 하는 방식이다.
        # _KNOBS를 직접 건드리면 런타임 반영 여부를 못 잡는다.
        monkeypatch.setattr(config, name, flipped)
        assert cache._cache_key("질문") != base, f"{name}이 캐시 키에 없다"
        monkeypatch.undo()


def test_runmeta_params_include_every_knob():
    import runmeta

    params = runmeta.run_metadata()["params"]
    missing = set(config.knobs()) - set(params)
    assert not missing, f"실행 지문에 빠진 손잡이: {missing}"


def test_bm25_k_follows_runtime_top_k(monkeypatch):
    """TOP_K를 런타임에 바꾸면 BM25도 같은 k로 뽑아야 한다.

    예전엔 인덱스 빌드 시점에 bm25.k를 한 번만 넣어서, TOP_K를 바꾸면
    벡터는 새 k로 BM25는 옛 k로 뽑아 RRF가 비대칭이 됐다. sweep_top_k.py가
    직접 bm25.k를 갱신하는 우회 코드를 갖고 있던 이유다 — 증상 없이 순위만
    틀어지는 종류라 우회를 잊으면 조용히 틀린 수치가 나온다.
    """
    import graph
    from langchain_core.documents import Document

    class FakeStore:
        def similarity_search(self, q, k):
            return [Document(page_content=f"v{i}", metadata={}) for i in range(k)]

    class FakeBM25:
        k = 99

        def invoke(self, q):
            return [Document(page_content=f"b{i}", metadata={})
                    for i in range(self.k)]

    fake = FakeBM25()
    monkeypatch.setattr(graph, "_vectorstore", FakeStore())
    monkeypatch.setattr(graph, "_bm25", fake)
    for k in (6, 15):
        monkeypatch.setattr(config, "TOP_K", k)
        graph.hybrid_search("질의")
        assert fake.k == k, f"TOP_K={k}인데 bm25.k={fake.k}"


def test_team_workers_run_concurrently_and_keep_order(monkeypatch):
    """멀티에이전트 worker가 동시에 돌고, 순서는 planner 순서를 지키는가.

    순차 실행이면 sub-질문 3개에 지연이 3배다. 답이 바뀌지 않는 변경이라
    품질 A/B 없이 넣었지만, "정말 동시에 도는가"와 "순서가 섞이지 않는가"는
    코드로 고정해야 한다 — 둘 중 하나만 깨져도 조용히 손해다.
    """
    import time

    import team

    class SlowGraph:
        def invoke(self, state):
            time.sleep(0.15)
            return {"answer": f"A:{state['question']}", "sources": ["s.md"]}

    monkeypatch.setattr(team, "build_graph", lambda: SlowGraph())
    monkeypatch.setattr(team, "get_llm", lambda *a, **k: None)

    built = team.build_team()
    node = built.nodes["workers"]
    subs = ["q1", "q2", "q3"]

    t0 = time.perf_counter()
    out = node.invoke({"question": "원 질문", "sub_questions": subs})
    elapsed = time.perf_counter() - t0

    assert [r["question"] for r in out["sub_answers"]] == subs   # 순서 보존
    assert [r["answer"] for r in out["sub_answers"]] == [f"A:{q}" for q in subs]
    assert elapsed < 0.3, f"순차 실행으로 보인다 ({elapsed:.2f}s, 순차면 0.45s)"


def test_node_timings_accumulate_on_revisit():
    """노드별 시간이 State에 쌓이고, 재방문 노드는 누적되는가.

    리듀서가 없으면 LangGraph가 같은 키를 덮어써서 **마지막 노드 기록만**
    남는다. 그리고 retrieve는 재작성 후 다시 도므로 누적돼야 "재작성이
    발동하면 검색에 시간을 두 배 쓴다"가 보인다.
    """
    from graph import _merge_timings, timed

    assert _merge_timings({}, {"retrieve": 1.0}) == {"retrieve": 1.0}
    assert _merge_timings({"retrieve": 1.0}, {"grade": 0.5}) == {
        "retrieve": 1.0, "grade": 0.5}                     # 덮어쓰지 않는다
    assert _merge_timings({"retrieve": 1.0}, {"retrieve": 2.0}) == {
        "retrieve": 3.0}                                   # 재방문은 누적
    assert _merge_timings(None, None) == {}


def test_timed_records_node_name_and_keeps_output():
    """감싼 노드가 원래 반환값을 그대로 돌려주고 timings만 얹는가."""
    import time

    from graph import timed

    def slow_node(state):
        time.sleep(0.05)
        return {"answer": "A"}

    out = timed(slow_node)({"question": "q"})
    assert out["answer"] == "A"                            # 원래 출력 보존
    assert set(out["timings"]) == {"slow_node"}            # 함수 이름으로 기록
    assert out["timings"]["slow_node"] >= 0.05


def test_graph_nodes_are_instrumented():
    """배선이 실제로 감싸져 있는가 — 노드 함수 자체는 안 건드린다."""
    import graph

    g = graph.build_graph()
    assert {"route_strategy", "retrieve", "grade", "rewrite", "generate",
            "verify"} <= set(g.nodes)
    # 노드 함수를 직접 부르면 timings가 안 붙는다(eval 스크립트, 단위 테스트가
    # 직접 호출하므로 그래야 한다)
    assert "timings" not in graph.route_strategy({"question": "q"})


def test_node_profile_summary_math():
    """프로파일 집계가 지분, 루프 비용, 재작성 분리를 맞게 계산하는가.

    30분짜리 실행 끝에 집계에서 죽거나 틀린 숫자를 내면 그 시간을 버린다.
    LLM 없이 고정한다.
    """
    sys.path.insert(0, str(ROOT / "eval"))
    from profile_nodes import summarize

    rows = [
        {"timings": {"retrieve": 1.0, "generate": 3.0}, "rewrites": 0},
        {"timings": {"retrieve": 2.0, "grade": 1.0, "rewrite": 1.0,
                     "generate": 2.0}, "rewrites": 1},
    ]
    s = summarize(rows)

    assert s["n_queries"] == 2
    assert s["nodes"]["retrieve"]["total_sec"] == 3.0
    assert s["nodes"]["generate"]["share_pct"] == 50.0     # 5/10
    assert s["loop_share_pct"] == 20.0                     # (1+1)/10
    assert s["rewrite_rate_pct"] == 50.0
    # 재작성이 발동한 질의가 더 비싸다는 것이 분리돼 보여야 한다
    assert s["median_total_when_rewrote"] == 6.0
    assert s["median_total_when_not"] == 4.0
    # 2회차 검색은 retrieve 키에 섞여 있다. 2회 돌았으므로 2.0s 의 절반이
    # 루프 몫 — 이걸 빼먹으면 루프 비용이 과소 집계된다(20% vs 30%).
    assert s["extra_retrieve_sec"] == 1.0
    assert s["extra_retrieve_share_pct"] == 10.0
    assert s["loop_total_share_pct"] == 30.0
    # 루프를 끈 반사실: 4.0(재작성 X 그대로) 과 2.0(2+3 중 grade, rewrite, 
    # 2회차검색을 뺀 generate 2.0 + retrieve 1.0 = 3.0) 의 중앙값
    assert s["est_median_total_if_loop_off"] == 3.5


def test_node_profile_counts_one_search_when_rewrite_failed():
    """재작성이 실패하면 재검색이 안 도는데, 그걸 뺀 비용을 세면 안 된다.

    after_rewrite 가 rewrite_failed 면 retrieve 를 건너뛰고 generate 로
    간다. 그런데 rewrites 는 그 경우에도 증가한다 — 횟수만 보고 2회차
    검색을 빼면 **없는 검색의 비용을 루프에 청구**하게 된다.
    """
    sys.path.insert(0, str(ROOT / "eval"))
    from profile_nodes import summarize

    rows = [{"timings": {"retrieve": 2.0, "grade": 1.0, "rewrite": 1.0,
                         "generate": 2.0},
             "rewrites": 1, "rewrite_failed": True}]
    s = summarize(rows)
    assert s["extra_retrieve_sec"] == 0.0
    assert s["loop_total_share_pct"] == round(2 / 6 * 100, 1)
    assert s["est_median_total_if_loop_off"] == 4.0        # retrieve + generate


def test_node_profile_handles_no_rewrites():
    """재작성이 한 번도 안 났을 때 통계가 죽지 않는가."""
    sys.path.insert(0, str(ROOT / "eval"))
    from profile_nodes import summarize

    s = summarize([{"timings": {"retrieve": 1.0}, "rewrites": 0}])
    assert s["median_total_when_rewrote"] is None
    assert s["rewrite_rate_pct"] == 0.0


def test_version_filter_hides_archives_unless_asked(monkeypatch):
    """기본 검색은 현행본만 본다. 시점 질문일 때만 보관본이 열린다.

    보관본을 그냥 쌓으면 같은 사실의 사본이 RRF에서 top-5를 잡아먹는다 —
    resume-original.docx로 이미 겪은 근중복 손해다. 그래서 보관은 하되
    기본은 거른다. 거를 때는 후보를 두 배로 뽑아 TOP_K를 채운다.
    """
    import config
    import graph
    from langchain_core.documents import Document

    def pair(prefix, k):
        """현행본, 보관본을 번갈아 k개 — 거르지 않으면 절반이 보관본이다."""
        out = []
        for i in range(k):
            old = i % 2 == 1
            out.append(Document(
                page_content=f"{prefix}{i}",
                metadata={"source": "d.md", "superseded": old,
                          "version": "2024-06" if old else "current"}))
        return out

    class FakeStore:
        def similarity_search(self, q, k):
            return pair("v", k)

    class FakeBM25:
        k = 99

        def invoke(self, q):
            return pair("b", self.k)

    monkeypatch.setattr(graph, "_vectorstore", FakeStore())
    monkeypatch.setattr(graph, "_bm25", FakeBM25())
    monkeypatch.setattr(graph, "_has_superseded", True)
    monkeypatch.setattr(config, "TOP_K", 6)

    normal = graph.hybrid_search("논문은 몇 편인가요?")
    assert normal and not any(d.metadata["superseded"] for d in normal)

    historical = graph.hybrid_search("이전 버전에서는 몇 편이었나요?")
    assert any(d.metadata["superseded"] for d in historical)

    # 보관본이 없는 코퍼스에서는 필터 경로 자체를 안 탄다 (예전과 동일 동작)
    monkeypatch.setattr(graph, "_has_superseded", False)
    assert any(d.metadata["superseded"] for d in graph.hybrid_search("몇 편?"))


def test_grade_prompt_variant_switches_prompt_and_schema(monkeypatch):
    """판정 프롬프트 손잡이가 프롬프트와 **스키마를 함께** 바꾸는가.

    구조화 출력에서는 필드 설명문도 프롬프트의 일부다. 템플릿만 바꾸고
    설명문("관련된 정보가 일부라도 포함되어 있으면 true")을 그대로 두면
    모델은 설명문 쪽을 따라 같은 판정을 내린다 — 조건을 바꿨는데 효과가
    0으로 나오는, 증상 없는 종류의 A/B 사고다.
    """
    import config
    import graph

    assert set(graph._GRADE_PROMPTS) == set(graph._GRADE_SCHEMAS)

    monkeypatch.setattr(config, "GRADE_PROMPT_VARIANT", "base")
    base = graph.grade_prompt().format(question="Q", context="C")
    monkeypatch.setattr(config, "GRADE_PROMPT_VARIANT", "answerable")
    answ = graph.grade_prompt().format(question="Q", context="C")
    assert base != answ
    assert "답할 수 있는지" in answ and "답할 수 있는지" not in base

    def desc(model):
        return model.model_fields["relevant"].description

    assert desc(graph.GradeVerdict) != desc(graph.AnswerableVerdict)
    assert "관련" in desc(graph.GradeVerdict)
    assert "답할 수" in desc(graph.AnswerableVerdict)


def test_structured_grade_llm_is_cached_per_variant(monkeypatch):
    """변형별로 다른 스키마를 쥐는가 — 모델 이름만 키로 쓰면 안 된다.

    A/B 스크립트는 config를 런타임에 갈아끼운다. 캐시 키가 모델 이름뿐이면
    먼저 만든 조건의 스키마가 양쪽 조건에 그대로 쓰인다.
    """
    import config
    import graph

    graph._structured_grade_cache.clear()
    monkeypatch.setattr(config, "GRADE_PROMPT_VARIANT", "base")
    first = graph._structured_grade_llm()
    monkeypatch.setattr(config, "GRADE_PROMPT_VARIANT", "answerable")
    second = graph._structured_grade_llm()

    assert first is not second
    # 키 앞 두 자리(모델, 변형)만 본다. 튜플 전체를 박아 두면 키에 판별자를
    # 더할 때마다 이 게이트가 터지는데, 여기서 지키려는 것은 "변형마다 다른
    # 항목"이지 키의 길이가 아니다 — 실제로 NUM_CTX 를 키에 더하다 터졌고,
    # 그건 고쳐야 할 결함이 아니라 더 좁아진 키였다.
    assert {k[:2] for k in graph._structured_grade_cache} == {
        (config.LLM_MODEL, "base"), (config.LLM_MODEL, "answerable")}
    graph._structured_grade_cache.clear()


def _doc(text):
    from langchain_core.documents import Document
    return Document(page_content=text, metadata={})


def test_hard_negative_skips_docs_that_carry_the_grounds():
    """근거를 완성시키는 문서는 빼고 **같은 질의의 다음 순위**로 채우는가.

    이 셋의 음성 라벨은 "근거가 없다"는 주장이다. 근거를 하나라도 들고 있는
    문서가 섞이면 라벨이 거짓이 되고, 미탐이 과대평가된다.
    """
    sys.path.insert(0, str(ROOT / "eval"))
    from eval_grade_hard import build_negative

    ranked = [_doc("TTFB 2292ms에서 334ms로"), _doc("TTS 아키텍처 개요"),
              _doc("스트리밍 버퍼 구조"), _doc("배포 파이프라인")]
    neg, skipped = build_negative(ranked, [["2292"]], ["2292", "334"], 2)

    assert skipped == 1
    assert [d.page_content for d in neg] == ["TTS 아키텍처 개요", "스트리밍 버퍼 구조"]


def test_hard_negative_requires_both_oracles():
    """앵커가 비어도 정답 패턴이 걸리면 음성으로 쓰지 않는다.

    앵커는 사람이 적은 라벨이라 '다른 표현으로 적힌 같은 사실'을 놓친다.
    오라클 하나만 믿으면 그 놓침이 그대로 미탐 수치가 된다.
    """
    sys.path.insert(0, str(ROOT / "eval"))
    from eval_grade_hard import build_negative

    # 앵커('잉여 버퍼')는 없지만 패턴은 'Residual Buffer'도 인정한다
    ranked = [_doc("Residual Buffer 로 해결"), _doc("무관한 문단")]
    neg, skipped = build_negative(
        ranked, [["잉여 버퍼"]], [r"[Rr]esidual\s*[Bb]uffer|잉여\s*버퍼"], 1)

    assert skipped == 1
    assert [d.page_content for d in neg] == ["무관한 문단"]


def test_grade_hard_summary_splits_error_by_negative_difficulty():
    """쉬운 음성과 어려운 음성을 **섞지 않고** 따로 내는가.

    전체 미탐률 하나로 합치면 shuffled(다른 주제) 같은 쉬운 음성이
    gold-removed(같은 주제, 답만 없음)의 실패를 가린다 — 6.7%와 57%가
    갈렸던 원인이 정확히 그 혼합이다.
    """
    sys.path.insert(0, str(ROOT / "eval"))
    from eval_grade_hard import summarize

    rows = [
        {"kind": "grounded", "expected": "yes",
         "verdicts_base": ["yes", "yes"], "passed_base": 2,
         "flipped_base": False},
        {"kind": "shuffled", "expected": "no",
         "verdicts_base": ["no", "no"], "passed_base": 2,
         "flipped_base": False},
        {"kind": "gold-removed", "expected": "no",
         "verdicts_base": ["yes", "yes"], "passed_base": 0,
         "flipped_base": False},
    ]
    s = summarize(rows, "base", 2)

    assert s["by_kind"]["shuffled"]["error_rate"] == 0.0
    assert s["by_kind"]["gold-removed"]["error_rate"] == 100.0
    assert s["false_negative_rate"] == 50.0        # 어려운 음성만 틀렸다
    assert s["false_positive_rate"] == 0.0
    # 음성이 다수인 셋이므로 '항상 차단' 기준선이 더 높다 — 이걸 안 적으면
    # 미탐만 줄이고 정확도가 올랐다고 쓰게 된다
    assert s["always_insufficient_baseline"] == 66.7
    assert s["always_sufficient_baseline"] == 33.3
def test_two_stage_asks_the_second_question_only_when_the_first_passes(monkeypatch):
    """2단 판정이 캐스케이드로 동작하는가 — 1차가 거르면 2차를 부르지 않는다.

    비용이 요점이다. 2차를 항상 부르면 판정 호출이 2배가 되는데, §26 이 잰
    대로 판정은 이미 지연의 42%다. 1차 `no` 에서 멈춰야 1 + (1차 통과율) 배로
    끝난다.
    """
    import config
    import graph

    calls = []
    verdicts = {}

    def fake(variant, question, docs):
        calls.append(variant)
        return verdicts[variant], ""

    monkeypatch.setattr(graph, "_judge_once", fake)
    monkeypatch.setattr(config, "GRADE_PROMPT_VARIANT", "two_stage")

    # 1차가 no → 2차는 부르지 않고 그대로 no
    verdicts.update(base=graph.GRADE_NO, answerable=graph.GRADE_YES)
    assert graph.judge_relevance("q", [])[0] == graph.GRADE_NO
    assert calls == ["base"]

    # 1차가 통과시키면 2차의 판정이 최종 판정이 된다
    calls.clear()
    verdicts.update(base=graph.GRADE_YES, answerable=graph.GRADE_NO)
    assert graph.judge_relevance("q", [])[0] == graph.GRADE_NO
    assert calls == ["base", "answerable"]


def test_two_stage_passes_unparsed_to_the_second_stage(monkeypatch):
    """1차 파싱 실패는 fail-open 이므로 2차까지 간다.

    거기서 멈추고 통과시키면 **애매한 것을 거르는 2차의 역할이 사라진다** —
    파싱 실패율이 0%인 지금은 보이지 않지만, 모델을 바꾸면 되살아나는
    종류의 결함이라 정책을 테스트로 고정해 둔다.
    """
    import config
    import graph

    seen = []

    def fake(variant, question, docs):
        seen.append(variant)
        return ({"base": graph.GRADE_UNPARSED,
                 "answerable": graph.GRADE_NO}[variant], "raw")

    monkeypatch.setattr(graph, "_judge_once", fake)
    monkeypatch.setattr(config, "GRADE_PROMPT_VARIANT", "two_stage")

    assert graph.judge_relevance("q", [])[0] == graph.GRADE_NO
    assert seen == ["base", "answerable"]


def test_two_stage_summary_is_composed_not_re_measured():
    """2단 지표가 **기록된 판정의 합성**으로 계산되는가 (§27).

    두 변형이 같은 케이스, 같은 문맥에서 이미 판정했고 temperature 0 이라,
    캐스케이드의 결과는 AND 로 정확히 결정된다 — 새로 돌릴 필요가 없다.
    여기서 고정하는 것은 그 합성 규칙이다: 1차 no 면 그대로 no, 1차가
    통과시키면 2차의 판정을 따르고, 2차를 부른 횟수를 센다.
    """
    sys.path.insert(0, str(ROOT / "eval"))
    from eval_grade_hard import two_stage_from_recorded

    rows = [
        # 1차가 거른다 → 2차 호출 없음, 음성 정답
        {"kind": "gold-removed", "expected": "no", "overlap": 0.5,
         "verdicts_base": ["no", "no"], "verdicts_answerable": ["yes", "yes"],
         "passed_base": 2, "flipped_base": False,
         "passed_answerable": 0, "flipped_answerable": False},
        # 1차가 통과시킨다 → 2차가 잡는다 (미탐 구제)
        {"kind": "gold-removed", "expected": "no", "overlap": 0.5,
         "verdicts_base": ["yes", "yes"], "verdicts_answerable": ["no", "no"],
         "passed_base": 0, "flipped_base": False,
         "passed_answerable": 2, "flipped_answerable": False},
        # 양성인데 2차가 막는다 → 오탐은 2차를 따라 올라간다
        {"kind": "grounded", "expected": "yes", "overlap": 0.9,
         "verdicts_base": ["yes", "yes"], "verdicts_answerable": ["no", "no"],
         "passed_base": 2, "flipped_base": False,
         "passed_answerable": 0, "flipped_answerable": False},
    ]
    ts = two_stage_from_recorded(rows, 2)

    assert [r["verdicts_two_stage"] for r in rows] == [
        ["no", "no"], ["no", "no"], ["no", "no"]]
    assert ts["false_negative_rate"] == 0.0        # 음성 둘 다 잡았다
    assert ts["false_positive_rate"] == 100.0      # 양성은 2차가 막았다
    # 2차는 1차가 통과시킨 4판정에서만 돌았다 → 6판정 중 4회
    assert ts["second_call_rate_pct"] == round(4 / 6 * 100, 1)
    assert ts["judge_calls_per_query"] == round(1 + 4 / 6, 2)
    # answerable 단독과 갈리는 자리는 '1차만 no' 뿐이다
    assert ts["differs_from_answerable_judgements"] == 2


def test_two_stage_cannot_have_fewer_false_positives_than_the_second_stage():
    """구조적 상한을 실측 파일에 걸어 둔다 (§27).

    캐스케이드는 **둘 중 하나라도 no 면 no** 이므로 오탐은 두 변형의
    합집합이다 — 2차 단독보다 적을 수 없다. 미탐은 교집합이라 2차 단독보다
    많을 수 없다. 이 부등식이 깨지면 합성 규칙이 잘못된 것이다(혹은 판정이
    흔들려 두 열이 같은 조건의 기록이 아니게 된 것).
    """
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    s = json.loads((root / "eval/results_grade_hard.json")
                   .read_text(encoding="utf-8"))["summary"]

    assert s["two_stage"]["false_positive_rate"] >= \
        s["answerable"]["false_positive_rate"]
    assert s["two_stage"]["false_negative_rate"] <= \
        s["answerable"]["false_negative_rate"]
    assert s["two_stage"]["judge_calls_per_query"] > 1.0, (
        "2차가 한 번도 안 돌았다면 캐스케이드가 연결되지 않은 것이다")


def test_rewrite_merge_keeps_the_context_the_first_search_found(monkeypatch):
    """REWRITE_MERGE="rrf" 면 재검색이 이전 문맥을 버리지 않는지 (§28).

    §27 이 잰 판정 오탐의 손해는 "쓸데없이 재작성했고 새 검색이 더 나빴다"
    는 경로로 들어온다. 교체(기본값)면 멀쩡하던 근거가 사라지고, 융합이면
    양쪽에서 잡힌 청크가 위로 올라와 **판정이 틀려도 근거를 안 잃는다.**
    """
    import config
    import graph as g

    old = [_doc("원래 찾은 근거 A"), _doc("원래 찾은 근거 B")]
    new = [_doc("재검색이 찾은 C"), _doc("재검색이 찾은 D")]
    monkeypatch.setattr(g, "hybrid_search", lambda q: list(new))
    monkeypatch.setattr(config, "RERANK", False)
    monkeypatch.setattr(config, "TOP_K", 4)

    state = {"question": "질문", "query": "재작성된 질의", "documents": old}

    monkeypatch.setattr(config, "REWRITE_MERGE", "")
    replaced = [d.page_content for d in g.retrieve(state)["documents"]]
    assert replaced == ["재검색이 찾은 C", "재검색이 찾은 D"], (
        "기본값은 교체여야 한다 — 바뀌면 지금까지의 모든 측정과 비교가 깨진다")

    monkeypatch.setattr(config, "REWRITE_MERGE", "rrf")
    merged = [d.page_content for d in g.retrieve(state)["documents"]]
    assert set(replaced) <= set(merged)
    assert "원래 찾은 근거 A" in merged, "이전 문맥이 사라졌다"


def test_rewrite_merge_does_nothing_on_the_first_search(monkeypatch):
    """첫 검색에는 융합할 이전 문맥이 없다 — 켜도 순위가 그대로인지.

    켜는 것만으로 1회차 검색 결과가 달라지면, A/B 가 재는 것이 "재작성 뒤
    문맥 보존" 이 아니라 "검색 자체" 가 된다.
    """
    import config
    import graph as g

    found = [_doc("첫 검색 A"), _doc("첫 검색 B")]
    monkeypatch.setattr(g, "hybrid_search", lambda q: list(found))
    monkeypatch.setattr(config, "RERANK", False)
    monkeypatch.setattr(config, "REWRITE_MERGE", "rrf")

    for state in ({"question": "q", "query": "q"},
                  {"question": "q", "query": "q", "documents": []}):
        got = [d.page_content for d in g.retrieve(state)["documents"]]
        assert got == ["첫 검색 A", "첫 검색 B"]


def test_ab_conditions_must_set_every_knob_they_compare():
    """A/B 조건끼리 손잡이가 새지 않게 막는지 (eval/ab_grade_prompt.py).

    조건 A 가 REWRITE_MERGE 를 켜고 조건 B 가 그 값을 안 적으면, B 는 A 의
    설정을 물려받아 **두 조건이 같은 설정으로 돈다.** 이 저장소는 판정
    스키마를 모델명만으로 캐싱해 같은 사고를 겪었다(§27). 가드는 인덱스, 
    모델 적재 **전에** 터져야 의미가 있다 — 40분 뒤에 알면 늦다.
    """
    import re
    from pathlib import Path

    src = (Path(__file__).resolve().parent.parent / "eval/ab_grade_prompt.py"
           ).read_text(encoding="utf-8")
    guard = src.index("안 정한다")
    warm = src.index("_warm()")
    assert guard < warm, "가드가 예열보다 뒤에 있다 — 모델을 올린 뒤에 터진다"
    assert re.search(r"every\s*=\s*set\(\)\.union\(\*specs\.values\(\)\)", src)
