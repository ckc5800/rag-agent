"""결정적 로직 단위 테스트 — LLM/인덱스 없이 CI에서 돈다."""
import json
import sys
import threading
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "eval"))

from evaluate import is_pass, normalize_punctuation  # noqa: E402
from team import _parse_sub_questions  # noqa: E402


# ── 채점기 v2 ──

CASE_PAPERS = {"expected_keywords": ["7"], "answer_patterns": ["7\\s*편"]}


def test_refusal_always_fails():
    case = {"expected_keywords": ["2292"], "answer_patterns": ["2292"]}
    assert not is_pass("문서에서 찾을 수 없습니다. 2292라는 값은...", case)


def test_bare_number_no_longer_passes():
    # v1 키워드 채점의 허위 통과 사례: '7'이 다른 숫자에 우연히 포함
    assert not is_pass("2017년부터 연구를 시작했습니다.", CASE_PAPERS)


def test_number_with_unit_passes():
    assert is_pass("제1저자 논문은 총 7편입니다.", CASE_PAPERS)
    assert is_pass("논문 7 편을 게재했습니다.", CASE_PAPERS)


def test_fullwidth_punctuation_normalized_before_grading():
    # qwen이 한국어로 답하면서도 중국어 학습 데이터 흔적으로 전각 마침표(。)를
    # 섞어 낼 때가 있다 — 정규화 없이는 "\\.$" 같은 반각 패턴이 못 잡는다.
    case = {"answer_patterns": ["7\\s*편\\."]}
    assert is_pass("제1저자 논문은 총 7편。", case)


def test_normalize_punctuation_maps_common_cjk_fullwidth():
    assert normalize_punctuation("완료。확인：필요？") == "완료.확인:필요?"
    assert normalize_punctuation("이미 반각.") == "이미 반각."  # 이미 반각이면 그대로


def test_normalize_strips_space_between_number_and_unit():
    """qwen3.5:9b 는 단위 앞을 띄워 쓴다 — 정답을 오답으로 세던 자리.

    같은 조건 비교에서 이 모델의 temporal 이 14/14 → 7/14 로 무너졌는데, 실패를
    열어 보니 "2023 년 11 월", "2 년 9 개월" 처럼 **정답을 다른 서식으로** 쓴
    것이었다(2026-11-22). 패턴은 단위 **뒤**의 공백만 허용하고 있었다.
    정규화 후 그 모델만 112 → 123/140 이 되고 다른 모델 런은 변화 0 이다.
    """
    assert normalize_punctuation("2023 년 11 월에 수상") == "2023년 11월에 수상"
    assert normalize_punctuation("2 년 9 개월입니다") == "2년 9개월입니다"
    assert normalize_punctuation("5 월 25 일 등록") == "5월 25일 등록"
    assert normalize_punctuation("TTFB 334 ms") == "TTFB 334ms"


def test_normalize_keeps_space_when_unit_char_is_part_of_another_word():
    """단위 글자가 다른 낱말의 첫 글자면 건드리지 않는다.

    한국어는 단위에 조사가 바로 붙으므로(`11 월에`) `\\b` 로 경계를 요구하면
    정작 흔한 형태를 놓친다 — 첫 구현이 그래서 9건 중 4건만 잡았다. 조사, 어미만
    허용하도록 좁힌 결과, 아래는 공백이 남아야 한다.
    """
    assert normalize_punctuation("5 개별 항목") == "5 개별 항목"
    assert normalize_punctuation("약 5 분석 결과") == "약 5 분석 결과"


def test_all_patterns_required():
    case = {"expected_keywords": ["Jenkins", "ArgoCD"],
            "answer_patterns": ["Jenkins", "ArgoCD"]}
    assert not is_pass("Jenkins를 사용했습니다.", case)
    assert is_pass("Jenkins와 ArgoCD를 사용했습니다.", case)


def test_keyword_fallback_when_no_patterns():
    case = {"expected_keywords": ["Pyannote"]}
    assert is_pass("pyannote 모델을 파인튜닝했습니다.", case)


# ── planner 출력 파싱 ──

def test_parse_valid_json_array():
    out = _parse_sub_questions(
        '생각해보면... ["A는 언제 시작했어?", "B는 언제 시작했어?"]', "원 질문")
    assert out == ["A는 언제 시작했어?", "B는 언제 시작했어?"]


def test_parse_caps_at_three():
    out = _parse_sub_questions('["q1", "q2", "q3", "q4"]', "원 질문")
    assert len(out) == 3


def test_parse_garbage_falls_back():
    assert _parse_sub_questions("JSON이 아닌 텍스트", "원 질문") == ["원 질문"]
    assert _parse_sub_questions("[1, 2, 3]", "원 질문") == ["원 질문"]


def test_parse_broken_json_falls_back():
    assert _parse_sub_questions('["미완성 배열', "원 질문") == ["원 질문"]


# ── 인제스트 전처리 ──

def test_clean_markdown_color_macro():
    from ingest import clean_markdown
    src = "### $\\color{3399ff}{About}$ $\\color{3399ff}{Me}$\n\n경력 요약"
    assert clean_markdown(src) == "### About Me\n\n경력 요약"


def test_clean_markdown_strips_images():
    from ingest import clean_markdown
    assert clean_markdown("앞 ![img](a%20b.png) 뒤") == "앞  뒤"


# ── 검수(inspect_data.py)로 뒤늦게 찾은 노이즈들 ──

def test_notion_internal_link_keeps_text_drops_encoded_path():
    """노션 내부 링크는 텍스트만 남는다 — 코퍼스의 9.4%를 먹던 노이즈."""
    from ingest import clean_markdown
    src = "①   [Experience](%EC%9D%B4%EC%9C%A4%EC%84%A0%20%ED%8F%AC.md)"
    assert clean_markdown(src) == "①   Experience"


def test_external_url_is_preserved():
    """실제 URL은 남긴다 — '깃허브 주소' 같은 질문에 답해야 한다."""
    from ingest import clean_markdown
    src = "[git](https://github.com/ckc5800)"
    assert clean_markdown(src) == src


def test_external_url_with_encoding_is_preserved():
    """논문 링크처럼 http URL 안의 퍼센트 인코딩은 정상이므로 건드리지 않는다."""
    from ingest import clean_markdown
    src = "[논문](https://kiss.kstudy.com/?articleTitle=GAN%EC%9D%84+%ED%99%9C)"
    assert clean_markdown(src) == src


def test_nested_link_leftover_is_removed():
    """[[A](url)(kisti) ](내부경로) 같은 중첩 링크의 잔여 경로까지 지운다."""
    from ingest import clean_markdown
    src = "[[한국](https://namu.wiki/w/%ED%95%9C)(kisti) ](%ED%95%9C%EA%B5%AD%2020a.md)"
    out = clean_markdown(src)
    assert "%ED%95%9C%EA%B5%AD%2020a.md" not in out   # 내부 경로는 사라지고
    assert "https://namu.wiki/w/%ED%95%9C" in out     # 외부 URL은 남는다


def test_html_tags_are_stripped():
    from ingest import clean_markdown
    src = '<aside>\n<img src="notion.png" alt="notion.png" width="40px" /> notion'
    out = clean_markdown(src)
    assert "<aside>" not in out and "<img" not in out
    assert "notion" in out


# ── grade/generate 청크 수 불일치 회귀 테스트 ──
#
# grade가 6개를 보고 generate가 3개만 보면, 정답이 4~6등일 때 grade는
# "충분하다"고 통과시키지만 generate는 그 근거를 못 받아 거부한다
# ("근무한 회사들" 질문이 실제로 이 상태였다 — README v6). context_docs()로
# 둘이 같은 개수를 보도록 묶었으니, 그 계약이 깨지지 않는지 고정한다.

def test_context_docs_caps_at_generate_top_n():
    import config
    from graph import context_docs

    docs = [f"doc{i}" for i in range(6)]
    assert len(context_docs(docs)) == config.GENERATE_TOP_N


def test_context_docs_keeps_top_ranked_first():
    import config
    from graph import context_docs

    docs = [f"rank{i}" for i in range(1, 7)]
    n = config.GENERATE_TOP_N
    # 상수값이 아니라 계약을 고정한다 — N은 실측으로 바뀔 수 있다(3 → 5).
    # grade는 이 순서 그대로 판정(순위 유지). generate만 별도로 뒤집는다.
    assert context_docs(docs) == [f"rank{i}" for i in range(1, n + 1)]


def test_context_docs_shorter_than_top_n_passes_through():
    from graph import context_docs

    assert context_docs(["only"]) == ["only"]


# ── 다이어그램 분리 회귀 테스트 ──
#
# 청크 평균이 594자로 산문(545자)보다 커 보이는 원인을 추적하니 ASCII
# 아키텍처 다이어그램(```markdown 펜스 안의 박스 그림)이었다 — 800자 상한이
# 도중에 그어져 박스가 반토막 나는 청크가 나왔다. 다이어그램은 문장 단위가
# 없어 문자 기준 분할이 애초에 안 맞으므로 통짜로 뗀다.

def test_diagram_fence_is_extracted():
    from ingest import extract_diagrams

    fence = "```markdown\n" + "┌─┐\n" * 20 + "```"     # 박스문자 밀도 高
    text = f"앞 문단\n\n{fence}\n\n뒷 문단"
    body, diagrams = extract_diagrams(text)

    assert len(diagrams) == 1
    assert diagrams[0].page_content == fence
    assert fence not in body
    assert "[다이어그램: 1]" in body


def test_non_diagram_fence_is_kept_inline():
    """API 예시처럼 박스문자가 없는 짧은 펜스는 본문에 남는다."""
    from ingest import extract_diagrams

    text = "앞 문단\n\n```\nPOST /api/v2/tts-engine/synthesize/sse\n```\n\n뒷 문단"
    body, diagrams = extract_diagrams(text)

    assert diagrams == []
    assert "POST /api/v2/tts-engine/synthesize/sse" in body


def test_diagram_extraction_does_not_leave_extra_blank_lines():
    from ingest import extract_diagrams

    fence = "```markdown\n" + "┌─┐\n" * 20 + "```"
    text = f"앞 문단\n\n{fence}\n\n뒷 문단"
    body, _ = extract_diagrams(text)

    assert "\n\n\n" not in body


# ── Parent-Child 청킹 ──
#
# child로 검색, 판정하고 generate 직전에만 parent로 확장한다. 같은 parent에
# 속한 child가 여러 개 뽑히면 parent 원문이 프롬프트에 중복으로 안 들어가야
# 한다 — 확장 로직의 핵심은 사실상 이 중복 제거뿐이라 여기를 고정한다.

def test_build_parent_child_links_children_to_correct_parent():
    from ingest_parent_child import build_parent_child
    from langchain_core.documents import Document

    long_text = ("## 섹션\n\n" + "문장입니다. " * 200)  # parent_size(2000) 넘게
    doc = Document(page_content=long_text, metadata={"source": "test.md"})
    parents, children = build_parent_child([doc])

    assert len(parents) >= 1
    assert len(children) >= len(parents)  # parent당 child 1개 이상
    parent_ids = {p.metadata["parent_id"] for p in parents}
    for child in children:
        assert child.metadata["parent_id"] in parent_ids


def test_expand_to_parents_dedupes_same_parent():
    import graph_parent_child as gpc
    from langchain_core.documents import Document

    gpc._parent_by_id = {"p1": "parent 원문 A", "p2": "parent 원문 B"}
    children = [
        Document(page_content="child1", metadata={"parent_id": "p1"}),
        Document(page_content="child2", metadata={"parent_id": "p1"}),  # 같은 parent
        Document(page_content="child3", metadata={"parent_id": "p2"}),
    ]
    parents = gpc.expand_to_parents(children)

    assert len(parents) == 2  # p1은 한 번만
    assert [p.page_content for p in parents] == ["parent 원문 A", "parent 원문 B"]


def test_expand_to_parents_preserves_rank_order():
    """중복 제거 후에도 첫 등장 순서(=검색 순위)를 유지해야 한다."""
    import graph_parent_child as gpc
    from langchain_core.documents import Document

    gpc._parent_by_id = {"p1": "A", "p2": "B", "p3": "C"}
    children = [
        Document(page_content="c", metadata={"parent_id": "p3"}),
        Document(page_content="c", metadata={"parent_id": "p1"}),
        Document(page_content="c", metadata={"parent_id": "p2"}),
    ]
    parents = gpc.expand_to_parents(children)

    assert [p.page_content for p in parents] == ["C", "A", "B"]


# ── BM25 한국어 형태소 분석 토크나이저(Kiwi) ──

def test_bm25_bigram_overlap_with_josa():
    from graph import bm25_tokenize
    # '회사들'(질의)과 '회사'(문서)가 어간 '회사'로 겹친다 — 예전엔 문자
    # bigram으로 근사했지만, Kiwi는 '들'(XSN 접미사)을 실제로 인식해 뗀다.
    assert "회사" in bm25_tokenize("회사들")
    assert "회사" in bm25_tokenize("회사")


def test_bm25_keeps_full_tokens_and_ascii():
    from graph import bm25_tokenize
    tokens = bm25_tokenize("Jenkins 파이프라인")
    assert "jenkins" in tokens          # 영문은 소문자 어절 그대로
    assert "파이프라인" in tokens        # 복합명사를 노이즈 없이 통째로 인식
    assert "파이" not in tokens         # bigram 노이즈가 더는 안 생긴다


def test_bm25_strips_thousands_comma():
    # "2,292"(코퍼스 표기)와 "2292"(질의)가 콤마 때문에 겹치는 토큰이
    # 0개였던 결함 — 천단위 콤마는 구두점이 아니라 삭제 대상이다.
    from graph import bm25_tokenize
    assert set(bm25_tokenize("2,292")) & set(bm25_tokenize("2292"))
    assert set(bm25_tokenize("12,345,678")) & set(bm25_tokenize("12345678"))


def test_bm25_keeps_spaced_enumeration_comma_separate():
    # 공백이 있는 열거 콤마("Jenkins, ArgoCD")는 천단위가 아니므로 그대로
    # 별개 토큰이어야 한다 — 위 콤마 삭제가 여기까지 지우면 안 된다.
    from graph import bm25_tokenize
    tokens = bm25_tokenize("Jenkins, ArgoCD")
    assert "jenkins" in tokens and "argocd" in tokens


def test_bm25_normalizes_math_italic_unicode():
    # PDF 수식 추출(pypdf)이 만드는 수학 이탤릭 유니코드("𝐼𝑜𝑈")는
    # [0-9A-Za-z]에 안 걸려 _RUNS가 통째로 건너뛰었다 — "IoU"와 겹치는
    # 토큰이 0개였던 결함.
    from graph import bm25_tokenize
    assert set(bm25_tokenize("IoU")) & set(bm25_tokenize("𝐼𝑜𝑈"))
    assert set(bm25_tokenize("Lfocal")) & set(bm25_tokenize("𝐿𝑓𝑜𝑐𝑎𝑙"))


def test_bm25_normalizes_circled_digits_and_superscripts():
    # 원문자 글머리("①②③"), 위첨자("N²")도 같은 이유로 ASCII 숫자와
    # 겹치는 토큰이 0개였다 — NFKC 정규화로 표준형(ASCII)에 맞춘다.
    from graph import bm25_tokenize
    assert set(bm25_tokenize("1 Navigator")) & set(bm25_tokenize("① Navigator"))
    assert set(bm25_tokenize("N2")) & set(bm25_tokenize("O(N²)"))


def test_bm25_hangul_syllables_unaffected_by_nfkc():
    # 완성형 한글 음절은 NFKC에서도 NFC와 동일해야 한다(정준 분해 후
    # 재조합 결과가 같음) — 정규화 도입이 Kiwi 형태소 분석을 깨면 안 된다.
    # '알려주세요'는 어간 '알리'+'주'로, 조사/어미 없이 정확히 분해된다.
    from graph import bm25_tokenize
    tokens = bm25_tokenize("회사들을 알려주세요")
    assert "회사" in tokens and "알리" in tokens and "주" in tokens


def test_bm25_decomposes_korean_compound_noun_regardless_of_spacing():
    # "화자분할"(붙여쓰기)과 "화자 분할"(띄어쓰기)이 Kiwi 형태소 경계
    # 인식으로 동일하게 분해된다 — bigram으로는 못 하던 정확한 복합명사
    # 분해(한국어 전처리 재점검, 2026-08).
    from graph import bm25_tokenize
    assert set(bm25_tokenize("화자분할")) == set(bm25_tokenize("화자 분할")) == {"화자", "분할"}


def test_bm25_keeps_serial_number_as_single_token():
    # "10-2538225-0000" 같은 일련번호는 Kiwi가 W_SERIAL 태그로 통째로
    # 인식한다 — 예전 런(run) 방식이 하던 걸 형태소 분석기가 대신한다.
    from graph import bm25_tokenize
    assert "10-2538225-0000" in bm25_tokenize("특허 번호 10-2538225-0000 입니다")


def test_bm25_josa_particle_does_not_break_ascii_token_match():
    # "Throughput은"(SL+JX 조사)과 "Throughput:"(SL+SP 기호)이 조사, 기호를
    # 버리고 둘 다 'throughput' 하나로 겹친다 — 원래 런 기반 수정의 동기가
    # 됐던 결함(README "BM25 토크나이저 결함")을 Kiwi로도 재확인.
    from graph import bm25_tokenize
    assert "throughput" in bm25_tokenize("Throughput은 얼마인가요")
    assert "throughput" in bm25_tokenize("Throughput:")


# ── grade/generate 컨텍스트 '길이' 불일치 회귀 테스트 ──
#
# 개수(GENERATE_TOP_N)는 context_docs로 맞췄지만 길이는 안 맞아 있었다:
# grade만 page_content[:500]으로 잘라 봤다. 청크 중앙값이 711자, 다이어그램
# 청크는 4천 자가 넘어서 grade가 근거의 상당 부분을 못 보는 상태였다.

def test_grade_and_generate_see_the_same_text():
    from langchain_core.documents import Document

    from graph import context_docs, context_text

    docs = [Document(page_content="가" * 900, metadata={"source": "a.md"}),
            Document(page_content="나" * 900, metadata={"source": "b.md"})]
    text = context_text(context_docs(docs))
    for d in docs:
        assert d.page_content in text     # 잘리지 않는다


def test_context_text_joins_with_separator():
    from langchain_core.documents import Document

    from graph import context_text

    docs = [Document(page_content="A", metadata={}),
            Document(page_content="B", metadata={})]
    assert context_text(docs) == "A\n---\nB"


# ── 출처 과대보고 회귀 테스트 ──
#
# generate는 top-3만 프롬프트에 넣는데 sources는 검색된 TOP_K(6개) 전부에서
# 뽑고 있었다 — 답변 근거가 아닌 문서가 출처로 나갔다.

def test_sources_come_only_from_the_docs_in_the_prompt(monkeypatch):
    from types import SimpleNamespace

    from langchain_core.documents import Document
    from langchain_core.runnables import RunnableLambda

    import graph

    seen = {}

    def fake_llm(prompt_value):
        seen["context"] = prompt_value.to_string()
        return SimpleNamespace(content="답변")

    monkeypatch.setattr(graph, "get_llm",
                        lambda *a, **k: RunnableLambda(fake_llm))

    import config

    n = config.GENERATE_TOP_N
    docs = [Document(page_content=f"본문{i}", metadata={"source": f"{i}.md"})
            for i in range(n + 2)]                 # 항상 N보다 2개 많게
    out = graph.generate({"question": "질문", "documents": docs})

    # 계약: 출처도 프롬프트도 상위 N개까지만. N 값 자체는 실측으로 바뀐다.
    assert out["sources"] == sorted(f"{i}.md" for i in range(n))
    assert f"본문{n}" not in seen["context"]        # N+1번째는 들어가지 않는다
    assert out["contexts"] == [f"본문{i}" for i in range(n)]


# ── 인덱스 지연 초기화 레이스 회귀 테스트 ──
#
# _vectorstore를 먼저 대입하고 그 뒤에 BM25를 만들면, 그 사이에 들어온
# 스레드가 "준비됐다"고 보고 아직 None인 _bm25를 받아 간다. FastAPI의 동기
# 핸들러는 스레드풀에서 돌기 때문에 동시 요청 2건이면 재현된다.

def test_load_indexes_is_thread_safe(monkeypatch):
    from langchain_community import retrievers

    import graph
    import vectorstore

    class SlowBM25:
        k = 0

        @classmethod
        def from_documents(cls, chunks, preprocess_func=None):
            time.sleep(0.2)          # 인덱스 구축이 오래 걸리는 상황
            return cls()

    def slow_load(*a, **k):
        time.sleep(0.05)
        return "STORE"

    monkeypatch.setattr(vectorstore, "load", slow_load)
    monkeypatch.setattr(retrievers, "BM25Retriever", SlowBM25)

    graph._vectorstore = graph._bm25 = None
    try:
        errors, results = [], []

        def worker():
            try:
                results.append(graph._load_indexes())
            except Exception as e:                        # noqa: BLE001
                errors.append(e)

        # 첫 요청을 먼저 띄우고, **BM25를 만드는 중간에** 나머지를 들여보낸다.
        # 동시에 출발시키면 전부 초기화 전에 통과해 버려서 레이스가 안 난다 —
        # 위험 구간은 '_vectorstore는 세팅됐고 _bm25는 아직'인 그 사이다.
        first = threading.Thread(target=worker)
        first.start()
        time.sleep(0.1)                  # load(0.05s) 끝, BM25(0.2s) 진행 중

        rest = [threading.Thread(target=worker) for _ in range(7)]
        for t in rest:
            t.start()
        for t in [first, *rest]:
            t.join(timeout=10)

        assert not errors
        assert len(results) == 8
        for store, bm25 in results:
            assert store == "STORE"
            assert bm25 is not None      # 옛 코드는 여기서 None을 받았다
    finally:
        graph._vectorstore = graph._bm25 = None


# ── RRF 중복 제거: 출처가 검색 순서에 따라 흔들리지 않는다 ──

def test_rrf_dedup_keeps_first_seen_source(monkeypatch):
    from langchain_core.documents import Document

    import graph

    same = "같은 사실이 두 문서에 중복돼 있다"
    vec = [Document(page_content=same, metadata={"source": "resume.md"})]
    kw = [Document(page_content=same, metadata={"source": "portfolio.md"})]

    monkeypatch.setattr(graph, "_load_indexes", lambda: (
        SimpleStore(vec), SimpleRetriever(kw)))

    docs = graph.hybrid_search("질의")
    assert len(docs) == 1
    assert docs[0].metadata["source"] == "resume.md"   # 벡터 검색 결과가 먼저


class SimpleStore:
    def __init__(self, docs):
        self.docs = docs

    def similarity_search(self, query, k):
        return self.docs[:k]


class SimpleRetriever:
    def __init__(self, docs):
        self.docs = docs

    def invoke(self, query):
        return self.docs


# ── vectorstore.search: kind 인자가 전역 config를 이긴다 ──

def test_search_kind_argument_wins_over_global_config(monkeypatch):
    import config
    import vectorstore

    monkeypatch.setattr(config, "VECTOR_STORE", "qdrant")   # 전역은 qdrant

    calls = {}

    class Store:
        def similarity_search(self, query, k, **kw):
            calls["k"], calls["kw"] = k, kw
            return [FakeDoc("a.md"), FakeDoc("b.md"), FakeDoc("a.md")]

    out = vectorstore.search(Store(), "질의", k=2, source="a.md", kind="faiss")

    # faiss 경로 = 넉넉히 뽑아 사후 필터링. 필터를 검색에 주입하지 않는다.
    assert calls["k"] == 20 and "filter" not in calls["kw"]
    assert [d.metadata["source"] for d in out] == ["a.md", "a.md"]


class FakeDoc:
    def __init__(self, source):
        self.metadata = {"source": source}
        self.page_content = source


# ── calculate: AST 화이트리스트가 막지 못하는 자원 고갈 ──

def test_calculate_rejects_huge_exponent():
    from tools import calculate

    out = calculate.invoke({"expression": "9**9**9**9"})
    assert "오류" in out          # 계산을 시도하지 않고 거부


def test_calculate_still_does_normal_math():
    from tools import calculate

    assert calculate.invoke({"expression": "(2292-334)/2292*100"}) == "85.4276"
    assert calculate.invoke({"expression": "2**10"}) == "1024"


# ── 채점 기준이 없는 케이스를 조용히 통과시키지 않는다 ──

def test_case_without_any_criterion_raises():
    with pytest.raises(ValueError):
        is_pass("아무 답변", {"question": "기준 없는 케이스"})


# ── 거부가 정답인 케이스 (환각 측정) ──
#
# 예전 채점기는 거부를 **무조건 오답**으로 셌다. 그래서 "코퍼스에 답이 없는
# 질문"을 평가셋에 넣는 것 자체가 불가능했고, 환각을 재는 지표가 없었다.

def test_expect_refusal_passes_when_model_refuses():
    case = {"question": "이윤선의 혈액형은?", "expect_refusal": True}
    assert is_pass("문서에서 찾을 수 없습니다.", case)
    assert is_pass("해당 정보가 없습니다.", case)


def test_expect_refusal_fails_when_model_makes_something_up():
    case = {"question": "이윤선의 혈액형은?", "expect_refusal": True}
    assert not is_pass("이윤선의 혈액형은 A형입니다.", case)


def test_expect_refusal_needs_no_answer_patterns():
    """거부 케이스는 정답 패턴이 없어도 기준 누락 오류를 내지 않는다."""
    assert is_pass("문서에서 찾을 수 없습니다.",
                   {"question": "q", "expect_refusal": True})


def test_normal_case_still_fails_on_refusal():
    case = {"expected_keywords": ["2292"], "answer_patterns": ["2292"]}
    assert not is_pass("문서에서 찾을 수 없습니다. 2292…", case)


# ── 채점 패턴이 코퍼스와 매치되는가 ──
#
# 팝 노이즈 패턴이 'Residual Buffer'만 허용했는데 문서엔 '잉여 버퍼'도 있어서,
# 근거에 충실한 정답이 오답으로 집계되고 있었다. 어떤 청크와도 매치되지 않는
# 패턴은 그 케이스가 **영원히 실패**한다는 뜻이라 명백한 버그다.

def _corpus_and_cases():
    import json

    chunks = [json.loads(line) for line
              in (ROOT / "data" / "chunks.jsonl").read_text(
                  encoding="utf-8").splitlines() if line.strip()]
    cases = json.loads((ROOT / "eval" / "eval_set.json").read_text(
        encoding="utf-8"))
    return chunks, "\n".join(c["page_content"] for c in chunks), cases


def test_extractive_answer_patterns_match_the_corpus():
    """원문에서 그대로 뽑아 답하는 유형은 패턴이 코퍼스에 있어야 한다.

    집계, 비교는 제외한다 — "2023년 논문 몇 편?"의 답 '3편'은 표의 행을
    세야 나오는 값이라 원문에 없는 게 정상이다. 이 유형은 앵커로 검증한다.
    """
    import re

    import graph  # noqa: F401  (src 경로가 잡혔는지 확인용)

    _, corpus, cases = _corpus_and_cases()
    derived = {"aggregation", "comparison"}
    for case in cases:
        if case.get("expect_refusal") or case.get("type") in derived:
            continue
        for p in case.get("answer_patterns", []):
            assert re.search(p, corpus), \
                f"패턴 {p!r}이 코퍼스에 없다 — {case['question']}는 영원히 실패한다"


def test_gold_anchors_exist_in_the_corpus():
    """앵커는 정답 근거 청크를 가리킨다 — 사라졌으면 문항이 죽은 것이다."""
    chunks, _, cases = _corpus_and_cases()
    for case in cases:
        for a in case.get("gold_anchors", []):
            assert any(a in c["page_content"] for c in chunks), \
                f"앵커 {a!r}를 담은 청크가 없다 — {case['question']}"


def test_refusal_cases_have_no_answer_in_the_corpus():
    """거부가 정답인 문항에 답이 생기면 그 문항은 더 이상 거부 케이스가 아니다."""
    _, corpus, cases = _corpus_and_cases()
    import re
    for case in cases:
        if not case.get("expect_refusal"):
            continue
        for p in case.get("answer_patterns", []):
            assert not re.search(p, corpus), \
                f"거부 문항인데 코퍼스에 답이 있다 — {case['question']}"


# ── 위치 메타데이터 & 이웃 확장 ──
#
# 근거를 더 주려고 하위 랭크 청크를 **추가**하면 generate가 랭크 역순 배치라
# 프롬프트 맨 앞(모델의 주의가 가장 약한 자리)에 놓여 소용이 없다는 것을
# 두 번 확인했다(top-6, TOP_K=15). 이웃 확장은 순위 자리를 유지한 채 각
# 청크의 문맥만 넓히는 방식이라 성격이 다르다.

def test_chunks_have_position_metadata():
    chunks, _, _ = _corpus_and_cases()
    for c in chunks:
        for key in ("source", "chunk_index", "doc_index", "doc_total"):
            assert key in c["metadata"], f"{key} 누락: {c['metadata']}"
    idx = [c["metadata"]["chunk_index"] for c in chunks]
    assert idx == list(range(len(chunks))), "chunk_index가 연속이 아니다"


def test_neighbor_expansion_off_by_default(monkeypatch):
    import config
    import graph
    from langchain_core.documents import Document

    monkeypatch.setattr(config, "NEIGHBOR_WINDOW", 0)
    docs = [Document(page_content="a", metadata={"chunk_index": 1,
                                                 "source": "x.md"})]
    assert graph.expand_with_neighbors(docs) is docs      # 손대지 않는다


def test_neighbor_expansion_keeps_count_and_order(monkeypatch):
    """개수와 순위는 그대로, 각 청크의 내용만 넓어진다."""
    import config
    import graph
    from langchain_core.documents import Document

    table = {i: Document(page_content=f"c{i}",
                         metadata={"chunk_index": i, "source": "x.md"})
             for i in range(5)}
    monkeypatch.setattr(config, "NEIGHBOR_WINDOW", 1)
    monkeypatch.setattr(graph, "_load_indexes", lambda: (None, None))
    monkeypatch.setattr(graph, "_chunks_by_index", lambda: table)

    out = graph.expand_with_neighbors([table[2], table[0]])
    assert len(out) == 2                        # 개수 유지
    assert out[0].page_content == "c1\nc2\nc3"   # 앞뒤가 붙는다
    assert out[1].page_content == "c0\nc1"       # 경계에서 잘림


def test_neighbor_expansion_stops_at_document_boundary(monkeypatch):
    """다른 문서의 텍스트를 붙이면 노이즈다."""
    import config
    import graph
    from langchain_core.documents import Document

    table = {
        0: Document(page_content="a0", metadata={"chunk_index": 0, "source": "a.md"}),
        1: Document(page_content="b0", metadata={"chunk_index": 1, "source": "b.md"}),
        2: Document(page_content="b1", metadata={"chunk_index": 2, "source": "b.md"}),
    }
    monkeypatch.setattr(config, "NEIGHBOR_WINDOW", 1)
    monkeypatch.setattr(graph, "_load_indexes", lambda: (None, None))
    monkeypatch.setattr(graph, "_chunks_by_index", lambda: table)

    out = graph.expand_with_neighbors([table[1]])
    assert out[0].page_content == "b0\nb1"       # a.md 는 안 붙는다


def test_diagram_chunks_are_not_expanded(monkeypatch):
    """다이어그램은 이미 통짜(산문의 6.4배)라 더 넓힐 이유가 없다."""
    import config
    import graph
    from langchain_core.documents import Document

    d = Document(page_content="box", metadata={"chunk_index": 1,
                                               "source": "x.md",
                                               "kind": "diagram"})
    monkeypatch.setattr(config, "NEIGHBOR_WINDOW", 1)
    monkeypatch.setattr(graph, "_load_indexes", lambda: (None, None))
    monkeypatch.setattr(graph, "_chunks_by_index", lambda: {1: d})
    assert graph.expand_with_neighbors([d])[0].page_content == "box"


# ── 인덱스-청크 결속 ──
#
# 벡터 검색은 인덱스를, BM25는 chunks.jsonl을 각각 읽는다. 둘이 어긋나면
# 서로 다른 청킹을 RRF로 섞게 되는데 **증상이 없다**. 매니페스트로 대조한다.

def test_index_manifest_matches_chunks():
    """로컬에 매니페스트가 있으면 chunks.jsonl과 맞는지 본다.

    **이 테스트는 CI에서 돈 적이 없다** — `data/index_manifest.json`은
    gitignore인데 `data/chunks.jsonl`은 커밋돼 있어서, 신선한 클론에는
    매니페스트가 아예 없고 skip으로 조용히 넘어갔다(로더 픽스처가 사라졌을
    때와 같은 구조의 구멍). 그래서 **로직 검증은 아래
    test_chunk_fingerprint_detects_drift 가 맡고**, 이 테스트는 "지금 이
    개발 머신의 인덱스가 최신인가"라는 환경 점검으로 역할을 좁힌다.
    실제로 이 점검이 값을 했다 — 표 청킹이 들어온 뒤 로컬 인덱스가
    낡은 채로 남아 검색이 통째로 막힌 것을 이걸로 잡았다(2026-08).
    """
    import json

    import config
    import ingest

    manifest_path = ROOT / "data" / "index_manifest.json"
    if not manifest_path.exists():
        pytest.skip("인덱스 매니페스트 없음 — 환경 점검이라 CI(신선한 클론)에선 정상 skip")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["chunks_md5"] == ingest.chunk_fingerprint(config.CHUNKS_PATH), (
        "로컬 인덱스가 chunks.jsonl과 어긋났다 — `python src/ingest.py`로 재구축할 것")


def test_chunk_fingerprint_detects_drift(tmp_path):
    """지문 로직 자체를 CI에서 검증한다 — 위 테스트가 CI에서 skip되므로
    여기가 실제로 도는 유일한 검증이다.

    커밋된 chunks.jsonl을 그대로 쓰되 한 글자만 바꿔, 지문이 (1) 같은
    내용에 안정적이고 (2) 내용이 바뀌면 반드시 달라지는지 고정한다.
    """
    import config
    import ingest

    # **바이트 그대로** 복사한다. read_text/write_text 로 왕복하면 줄바꿈이
    # 번역돼(윈도우는 \n → \r\n, 리눅스는 그대로) 같은 내용인데 지문이
    # 달라진다. chunks.jsonl 을 .gitattributes 로 CRLF 고정한 뒤 이 테스트가
    # 리눅스 CI 에서만 깨지며 드러났다(2026-12-27). 지문은 바이트 해시이므로
    # 그것을 검증하는 테스트도 바이트로 다뤄야 한다.
    src = Path(config.CHUNKS_PATH).read_bytes()
    same = tmp_path / "same.jsonl"
    same.write_bytes(src)
    assert ingest.chunk_fingerprint(same) == ingest.chunk_fingerprint(config.CHUNKS_PATH)

    drifted = tmp_path / "drifted.jsonl"
    drifted.write_bytes(src.replace(b"page_content", b"page_content ", 1))
    assert ingest.chunk_fingerprint(drifted) != ingest.chunk_fingerprint(config.CHUNKS_PATH)


def test_consistency_check_raises_on_mismatch(tmp_path, monkeypatch):
    import json

    import config
    import graph

    chunks = tmp_path / "chunks.jsonl"
    chunks.write_text('{"page_content":"a","metadata":{}}\n', encoding="utf-8")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"chunks_md5": "다른값", "n_chunks": 1}),
                        encoding="utf-8")
    monkeypatch.setattr(config, "CHUNKS_PATH", str(chunks))
    monkeypatch.setattr(config, "INDEX_MANIFEST", str(manifest))

    with pytest.raises(graph.IndexError_):
        graph.check_index_consistency()


def test_run_metadata_records_what_makes_results_comparable():
    """결과 비교 가능성을 판단하는 데 필요한 항목이 빠지지 않았는지."""
    from runmeta import run_metadata

    meta = run_metadata()
    for key in ("llm_model", "embed_model", "ollama_version",
                "index_chunks_md5", "params", "host"):
        assert key in meta
    for key in ("TOP_K", "GENERATE_TOP_N", "MAX_REWRITES", "CHUNK_SIZE"):
        assert key in meta["params"]


def test_eval_set_composition():
    """유형 구성이 무너지지 않았는지 — 특히 거부 문항이 사라지면
    환각을 재는 지표가 통째로 없어진다."""
    from collections import Counter

    _, _, cases = _corpus_and_cases()
    kinds = Counter(c.get("type", "fact") for c in cases)
    assert len(cases) >= 50
    assert kinds["refusal"] >= 10          # 환각 측정
    assert kinds["aggregation"] >= 5       # 집계 — 현재 알려진 약점
    assert kinds["enumeration"] >= 5       # 열거 — 현재 알려진 약점
    assert all(c.get("type") for c in cases), "type 없는 문항이 있다"


# ── grade 판정 (구조화 출력) ──
#
# 예전엔 "yes/no만 출력하라"고 지시하고 자유 문장을 정규식(앵커+서술문 2단)
# 으로 역파싱했다. eval_grade.py로 그 파서를 직접 재보니 오탐(충분한데
# 재검색 보냄) 20%가 나왔고, corrective 루프 A/B 재검증(51문항 층화 표본)
# 에서 그 오탐이 실제로 정답률을 깎는 것까지 확인됐다 — grade가 이미
# 충분한 근거를 "부족"으로 오판해 불필요한 재작성을 걸고, 재작성된 질의가
# 원래보다 검색을 흐렸다.
#
# ChatOllama.with_structured_output()으로 모델 출력 자체를 GradeVerdict
# 스키마에 강제해 이 파싱 버그 클래스를 없앴다("아닙니다"가 음절 분해상
# "아니"와 매치 안 되는 것 같은 문제가 구조적으로 발생할 수 없다). 파싱
# 관련 회귀 테스트(아닙니다, 아니면, 사족 등)는 그 파서와 함께 사라졌다 —
# 스키마가 boolean이라 애초에 그런 모호성이 없다.
#
# LCEL 체인(GRADE_PROMPT | 구조화 LLM)의 실제 동작은 LLM 호출이 필요해
# 여기서(LLM 없이 도는 스위트) 재현하지 않는다 — 직접 호출로 검증했다:
# 관련 있는 컨텍스트 → relevant=True(17.5s), 무관한 컨텍스트 →
# relevant=False(88.2s). 여기서는 grade() 노드가 judge_relevance의 3값
# 반환을 올바르게 라우팅하는지만 확인한다(judge_relevance는 통째로 목).

def test_grade_verdict_schema():
    from graph import GradeVerdict
    assert GradeVerdict(relevant=True).relevant is True
    assert GradeVerdict(relevant=False).relevant is False


def test_grade_node_fails_open_on_unparsed(monkeypatch):
    """파싱 실패는 sufficient로 통과시킨다 (정책 유지) — 단 조용히는 아니다."""
    import graph

    monkeypatch.setattr(graph, "judge_relevance",
                        lambda q, d: (graph.GRADE_UNPARSED, "음..."))
    out = graph.grade({"question": "q", "documents": []})
    assert out["grade"] == "sufficient"


def test_grade_node_routes_explicit_negative(monkeypatch):
    import graph

    monkeypatch.setattr(graph, "judge_relevance",
                        lambda q, d: (graph.GRADE_NO, "no"))
    out = graph.grade({"question": "q", "documents": []})
    assert out["grade"] == "insufficient"


# ── rewrite 출력 가드 ──
#
# 예전에는 LLM 출력 전체가 그대로 검색 질의가 됐다 — 접두어, 설명까지
# BM25 토큰으로 들어갔고, 빈 출력에 대한 가드도 없었다.

def test_clean_rewrite_strips_prefix_and_quotes():
    from graph import clean_rewrite
    assert clean_rewrite('재작성된 질문: "TTS TTFB 개선 수치"', "원 질문") \
        == "TTS TTFB 개선 수치"
    assert clean_rewrite("질문: ArgoCD CI/CD 도구", "원 질문") == "ArgoCD CI/CD 도구"


def test_clean_rewrite_takes_first_line_only():
    from graph import clean_rewrite
    raw = "TTFB 개선 수치\n\n설명: 이 질문은 검색이 잘 되도록..."
    assert clean_rewrite(raw, "원 질문") == "TTFB 개선 수치"


def test_clean_rewrite_skips_preamble_line():
    """3B가 실제로 뱉은 형태 — 안내문 뒤에 진짜 질문이 온다.

    첫 줄만 취하면 질문을 통째로 잃는다(가드가 오히려 손해가 되는 경우).
    """
    from graph import clean_rewrite
    raw = ("화자 분할 모델을 설명하는 문장을 만드는 데 도움이 되겠습니다. "
           "재작성된 질문은 다음과 같습니다:\n"
           "화자 분할에 사용한 모델은 무엇인가?")
    assert clean_rewrite(raw, "원 질문") == "화자 분할에 사용한 모델은 무엇인가?"


def test_clean_rewrite_rejects_preamble_only():
    from graph import clean_rewrite
    assert clean_rewrite("재작성된 질문은 다음과 같습니다:", "원 질문") is None


def test_clean_rewrite_rejects_empty_and_identical():
    from graph import clean_rewrite
    assert clean_rewrite("", "원 질문") is None
    assert clean_rewrite("   \n  ", "원 질문") is None
    assert clean_rewrite("원 질문", "원 질문") is None      # 같은 질의 = 같은 결과


def test_clean_rewrite_caps_length():
    from graph import clean_rewrite
    out = clean_rewrite("가" * 500, "원 질문")
    assert len(out) == 200


def test_rewrite_marks_failure_and_skips_retrieval(monkeypatch):
    from types import SimpleNamespace

    from langchain_core.runnables import RunnableLambda

    import graph

    monkeypatch.setattr(graph, "get_llm", lambda *a, **k: RunnableLambda(
        lambda _: SimpleNamespace(content="   ")))     # 빈 재작성
    out = graph.rewrite({"question": "원 질문", "rewrites": 0})

    assert out["rewrite_failed"] is True
    assert "query" not in out                  # 질의를 갈아끼우지 않는다
    assert out["rewrites"] == 1
    assert graph.after_rewrite(out) == "generate"      # 재검색 생략


def test_after_rewrite_retries_on_success():
    from graph import after_rewrite
    assert after_rewrite({"rewrite_failed": False}) == "retrieve"
    assert after_rewrite({}) == "retrieve"             # 키가 없으면 정상 경로


# ── 무의미한 grade 호출 제거 ──

def test_needs_grading_skips_when_no_rewrite_budget(monkeypatch):
    import config
    from graph import needs_grading

    monkeypatch.setattr(config, "MAX_REWRITES", 1)
    assert needs_grading({"rewrites": 0}) == "grade"
    # 재작성 여력이 없으면 판정이 라우팅을 바꿀 수 없다 → 묻지 않는다
    assert needs_grading({"rewrites": 1}) == "generate"

    # team.py의 worker는 rewrites=MAX_REWRITES로 시작한다 (재작성 끔)
    monkeypatch.setattr(config, "MAX_REWRITES", 0)
    assert needs_grading({"rewrites": 0}) == "generate"


def test_graph_compiles_with_the_new_edges():
    from graph import build_graph
    build_graph()          # 조건부 엣지 3개가 유효한지 (컴파일 시 검증된다)


# ── LangGraph가 조용히 버리는 키 방지 ──
#
# 이 프로젝트 첫 버그: grade가 반환하는 키가 AgentState에 선언돼 있지 않아
# LangGraph가 값을 조용히 버렸고, 재작성률이 100%로 나왔다. 원인 추적에
# 며칠이 걸렸다 — 노드가 반환하는 키는 전부 선언돼 있어야 한다.

def test_every_node_output_key_is_declared_in_state():
    from graph import AgentState

    declared = set(AgentState.__annotations__)
    for key in ("question", "query", "documents", "rewrites", "grade",
                "rewrite_failed", "answer", "sources"):
        assert key in declared, f"AgentState에 {key} 선언 누락"


# ── 유형별 라우팅 (route.py) ──
#
# fact, temporal, refusal에서 오탐이 나면 원래 좋던 기본 설정을 나쁜 설정으로
# 바꿔버리므로(README의 NEIGHBOR_WINDOW, CONTEXT_ORDER 실측 참고), 그 세
# 유형에서 오탐 0건인 것을 회귀 테스트로 고정한다. enumeration은 리콜이
# 낮아도(안전하게 fact로 폴백) 손해가 없어 여기서는 안 다룬다.

def test_classify_type_no_false_positive_on_fact_temporal_refusal():
    from route import classify_question_type

    safe_questions = [
        "TTS 시스템의 동시 처리 채널은 몇 개로 확장했나요?",   # fact, "몇 개"
        "TTS 서비스는 몇 개 언어를 지원하나요?",              # fact, "몇 개"
        "STT 엔진은 어떤 모델을 기반으로 만들었나요?",         # fact, "어떤"
        "석사 학위는 어느 대학교에서 받았나요?",               # temporal 아님이지만 "어느" 포함 확인
        "등록된 특허 번호를 알려주세요.",                      # fact, "알려주세요"(들 없음)
    ]
    for q in safe_questions:
        assert classify_question_type(q) == "fact", q


def test_classify_type_catches_aggregation_and_comparison():
    from route import classify_question_type

    assert classify_question_type("이윤선의 제1저자 논문은 몇 편인가요?") == "aggregation"
    assert classify_question_type("등록된 특허는 총 몇 건인가요?") == "aggregation"
    assert classify_question_type(
        "인피닉과 이든티앤에스 중 더 오래 근무한 회사의 근무 기간은 얼마인가요?"
    ) == "comparison"


def test_classify_type_catches_some_enumeration_safely():
    from route import classify_question_type

    assert classify_question_type("이윤선이 근무한 회사들을 알려주세요.") == "enumeration"
    # 신호가 약한 열거형은 fact로 안전하게 폴백한다(오분류보다 미분류가 낫다)
    assert classify_question_type("TTS 관리자 대시보드의 프론트엔드 기술 스택은 무엇인가요?") == "fact"


def test_route_strategy_node_returns_overrides(monkeypatch):
    """route_strategy 노드가 유형에 맞는 전략을 State로 돌려주는가."""
    import config
    from graph import route_strategy

    monkeypatch.setattr(config, "TYPE_ROUTING", False)
    assert route_strategy({"question": "이윤선의 제1저자 논문은 몇 편인가요?"}) \
        == {"strategy": {}}                       # 꺼져 있으면 전략 없음

    monkeypatch.setattr(config, "TYPE_ROUTING", True)
    # aggregation → 이웃 확장만. 예전에는 top-3 으로 함께 좁혔다 — "W=1 을
    # top-5 위에 얹으면 컨텍스트 7.7k자(미측정 조합)가 되어 base 가 맞히던
    # 질문을 깨뜨린다"가 근거였다. 2026-12-27 재측정에서 그 근거가 9b 에서는
    # 성립하지 않았다(오버라이드만 격리: 집계 16/18 → 17/18, 대조군
    # enumeration 13/15 고정). 전역이 6 으로 오른 것과 함께 제거했다 — §25.
    out = route_strategy({"question": "이윤선의 제1저자 논문은 몇 편인가요?"})
    assert out["strategy"] == {"NEIGHBOR_WINDOW": 1}

    out = route_strategy({"question": "TTS 프로젝트에서 TTFB를 얼마나 개선했나요?"})
    assert out["strategy"] == {}                  # fact는 오버라이드 없음


def test_route_strategy_never_mutates_global_config(monkeypatch):
    """전역을 안 건드리는 것이 이 설계의 요점이다.

    예전엔 run()이 컨텍스트 매니저로 config를 잠깐 바꿨다 되돌렸다. FastAPI가
    동기 핸들러를 스레드풀에서 돌리므로, 동시 요청 두 건이 서로의 전역을
    덮어썼다(코드 주석에 "알려진 한계"로 적혀 있던 자리). 전략을 State로
    나르면 그 경합이 구조적으로 사라진다.
    """
    import config
    from graph import route_strategy

    monkeypatch.setattr(config, "TYPE_ROUTING", True)
    before = {k: getattr(config, k) for k in ("NEIGHBOR_WINDOW", "GENERATE_TOP_N")}
    route_strategy({"question": "이윤선의 제1저자 논문은 몇 편인가요?"})
    after = {k: getattr(config, k) for k in ("NEIGHBOR_WINDOW", "GENERATE_TOP_N")}
    assert before == after


def test_context_docs_uses_strategy_over_global(monkeypatch):
    """State의 전략이 전역 기본값을 이긴다 (없으면 전역을 쓴다)."""
    import config
    from graph import context_docs

    monkeypatch.setattr(config, "GENERATE_TOP_N", 5)
    monkeypatch.setattr(config, "NEIGHBOR_WINDOW", 0)
    docs = [f"d{i}" for i in range(6)]

    assert len(context_docs(docs)) == 5                       # 전역
    assert len(context_docs(docs, {"GENERATE_TOP_N": 3})) == 3  # 전략이 우선
    assert len(context_docs(docs, {})) == 5                   # 빈 전략이면 전역


# ── 리랭커 (graph.rerank) ──
#
# LLM 호출을 재현하지 않고 LCEL 체인만 목으로 대체해 후처리 로직(순서
# 재배열, 실패 시 원 순서 유지)을 검증한다. RunnableLambda로 감싸면
# `RERANK_PROMPT | fake`가 실제 LCEL 파이프처럼 동작해 실제 코드 경로를
# 그대로 통과한다.

def _fake_rerank_llm(result, monkeypatch):
    from langchain_core.runnables import RunnableLambda
    import graph
    monkeypatch.setattr(graph, "_structured_rerank_llm",
                        lambda: RunnableLambda(lambda _: result))


def test_rerank_reorders_by_parsed_indices(monkeypatch):
    import graph
    from langchain_core.documents import Document

    docs = [Document(page_content=f"doc{i}") for i in range(3)]
    _fake_rerank_llm(
        {"parsed": graph.RerankOrder(ranked_indices=[2, 0, 1]), "raw": None},
        monkeypatch)
    out = graph.rerank("q", docs)
    assert [d.page_content for d in out] == ["doc2", "doc0", "doc1"]


def test_rerank_falls_back_on_incomplete_permutation(monkeypatch):
    """인덱스 누락(2개만 반환 등) — 원 순서를 그대로 유지한다."""
    import graph
    from langchain_core.documents import Document

    docs = [Document(page_content=f"doc{i}") for i in range(3)]
    _fake_rerank_llm(
        {"parsed": graph.RerankOrder(ranked_indices=[0, 1]), "raw": None},
        monkeypatch)
    out = graph.rerank("q", docs)
    assert [d.page_content for d in out] == ["doc0", "doc1", "doc2"]


def test_rerank_falls_back_on_unparsed(monkeypatch):
    import graph
    from langchain_core.documents import Document

    docs = [Document(page_content=f"doc{i}") for i in range(3)]
    _fake_rerank_llm({"parsed": None, "raw": "", "parsing_error": "x"}, monkeypatch)
    out = graph.rerank("q", docs)
    assert [d.page_content for d in out] == ["doc0", "doc1", "doc2"]


def test_rerank_skips_single_doc():
    """문서가 0~1개면 재정렬할 게 없어 LLM을 부르지 않는다."""
    from graph import rerank
    assert rerank("q", []) == []


def test_retrieve_reranks_only_when_config_enabled(monkeypatch):
    import config
    import graph

    calls = []
    monkeypatch.setattr(graph, "hybrid_search", lambda q: ["d1", "d2"])
    monkeypatch.setattr(graph, "rerank", lambda q, d: calls.append(1) or d)

    monkeypatch.setattr(config, "RERANK", False)
    graph.retrieve({"query": "q", "question": "q"})
    assert calls == []          # 꺼져 있으면 rerank 호출 안 함

    monkeypatch.setattr(config, "RERANK", True)
    graph.retrieve({"query": "q", "question": "q"})
    assert calls == [1]


# ── 응답 캐시 (cache.py) ──
#
# api.py의 서빙 경계에만 건다 — graph.ask()에는 안 건다. eval 스크립트가
# 같은 질문을 설정만 바꿔(MAX_REWRITES 등) 반복 호출하는 게 이 프로젝트의
# 기본 측정 방식이라, graph 안에 캐시가 있으면 A/B가 조용히 오염된다.
# 그래서 캐시 키에 설정 지문을 넣어 설정이 다르면 자동으로 다른 항목이
# 되게 만들었다 — 여기서는 그 지문 분리가 실제로 동작하는지만 확인한다.

@pytest.fixture
def isolated_cache(tmp_path, monkeypatch):
    import cache
    monkeypatch.setattr(cache, "CACHE_PATH", tmp_path / "answer_cache.json")
    monkeypatch.setattr(cache, "_cache", None)
    return cache


def test_cache_miss_then_hit(isolated_cache):
    cache = isolated_cache
    assert cache.get("질문") is None
    cache.put("질문", {"answer": "답", "sources": [], "rewrites": 0})
    assert cache.get("질문") == {"answer": "답", "sources": [], "rewrites": 0}


def test_cache_key_changes_with_config(isolated_cache, monkeypatch):
    """같은 질문이라도 설정이 다르면 다른 캐시 항목이어야 한다 — 아니면
    eval 스크립트의 A/B 비교가 옛 설정의 캐시된 답을 그대로 받는다."""
    import config
    cache = isolated_cache

    monkeypatch.setattr(config, "MAX_REWRITES", 0)
    cache.put("질문", {"answer": "OFF일 때 답"})

    monkeypatch.setattr(config, "MAX_REWRITES", 1)
    assert cache.get("질문") is None            # 설정이 바뀌어 미스여야 함
    cache.put("질문", {"answer": "ON일 때 답"})

    monkeypatch.setattr(config, "MAX_REWRITES", 0)
    assert cache.get("질문")["answer"] == "OFF일 때 답"   # 원래 설정으로 돌아오면 그때 캐시


def test_cache_persists_to_disk(isolated_cache):
    cache = isolated_cache
    cache.put("질문", {"answer": "답"})
    assert cache.CACHE_PATH.exists()

    # 프로세스 재시작을 흉내: 메모리 캐시를 비우고 디스크에서 다시 읽기
    cache._cache = None
    assert cache.get("질문") == {"answer": "답"}


# ── 질의 트레이스 로그 (tracelog.py) ──

def test_tracelog_appends_jsonl(tmp_path, monkeypatch):
    import tracelog
    monkeypatch.setattr(tracelog, "TRACE_PATH", tmp_path / "query_trace.jsonl")

    tracelog.log("질문1", {"answer": "답1", "sources": ["a.md"], "rewrites": 0},
                1.23, cached=False)
    tracelog.log("질문2", {"answer": "답2", "sources": [], "rewrites": 1},
                0.5, cached=True)

    lines = tracelog.TRACE_PATH.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    row1 = json.loads(lines[0])
    assert row1["question"] == "질문1"
    assert row1["answer"] == "답1"
    assert row1["cached"] is False
    assert row1["elapsed_sec"] == 1.2          # round(…, 1)
    assert "ts" in row1


def test_tracelog_truncates_long_answers(tmp_path, monkeypatch):
    """트레이스는 디버깅용이지 원문 저장소가 아니다 — 너무 길면 자른다."""
    import tracelog
    monkeypatch.setattr(tracelog, "TRACE_PATH", tmp_path / "t.jsonl")
    tracelog.log("q", {"answer": "가" * 1000, "sources": [], "rewrites": 0}, 1.0)
    row = json.loads(tracelog.TRACE_PATH.read_text(encoding="utf-8"))
    assert len(row["answer"]) <= 500


# ── /health 강화 ──

def test_health_reflects_preflight_problems(monkeypatch):
    """예전엔 무조건 ok였다 — 이제 preflight 점검 결과를 그대로 반영해야 한다."""
    import api

    monkeypatch.setattr(api, "check_all", lambda strict: ["Ollama 연결 실패"])
    out = api.health()
    assert out["status"] == "degraded"
    assert out["problems"] == ["Ollama 연결 실패"]

    monkeypatch.setattr(api, "check_all", lambda strict: [])
    out = api.health()
    assert out["status"] == "ok"
    assert out["problems"] == []


# ── groundedness 검증 (graph.verify) ──
#
# generate 직후 답변이 근거에 실제로 기반하는지 사후 확인하는 관측
# 노드다. grade, rerank와 같은 원칙(fail-open, 조용히 흡수하지 않음)을
# 따르는지, 그리고 꺼져 있으면 LLM을 아예 안 부르는지를 확인한다.

def test_verify_skips_llm_call_when_disabled(monkeypatch):
    """기본은 꺼짐 — LLM을 부르지 않고 즉시 None을 반환해야 한다."""
    import config
    import graph

    monkeypatch.setattr(config, "VERIFY_GROUNDING", False)
    called = []
    monkeypatch.setattr(graph, "_structured_verify_llm",
                        lambda: called.append(1))
    out = graph.verify({"question": "q", "documents": [], "answer": "a"})
    assert out == {"grounded": None, "unsupported_claim": None}
    assert called == []          # LLM 캐시 함수 자체를 호출하지 않았다


def test_verify_returns_parsed_verdict(monkeypatch):
    import config
    import graph
    from langchain_core.runnables import RunnableLambda

    monkeypatch.setattr(config, "VERIFY_GROUNDING", True)
    verdict = graph.GroundednessVerdict(grounded=False, unsupported_claim="근거 없는 날짜 주장")
    monkeypatch.setattr(graph, "_structured_verify_llm",
                        lambda: RunnableLambda(lambda _: {"parsed": verdict, "raw": None}))
    out = graph.verify({"question": "q", "documents": [], "answer": "a"})
    assert out == {"grounded": False, "unsupported_claim": "근거 없는 날짜 주장"}


def test_verify_fails_open_on_unparsed(monkeypatch):
    """파싱 실패는 답변을 바꾸지 않고 grounded=None으로 조용히 기록만."""
    import config
    import graph
    from langchain_core.runnables import RunnableLambda

    monkeypatch.setattr(config, "VERIFY_GROUNDING", True)
    monkeypatch.setattr(
        graph, "_structured_verify_llm",
        lambda: RunnableLambda(lambda _: {"parsed": None, "raw": None}))
    out = graph.verify({"question": "q", "documents": [], "answer": "a"})
    assert out == {"grounded": None, "unsupported_claim": None}


def test_graph_compiles_with_verify_node():
    from graph import build_graph
    build_graph()   # verify 노드 추가 후에도 그래프가 컴파일되는지


# ── 시맨틱 청킹 (semantic_chunk.py) ──
#
# 핵심 로직은 임베딩을 인자로 받는 순수 함수라 Ollama 없이 재현 가능하다.
# 클러스터 둘(코사인 유사도가 뚜렷이 갈리는 벡터 두 묶음)을 만들어
# breakpoint가 정확히 그 경계에서 잡히는지 확인한다.

def test_split_sentences_basic():
    from semantic_chunk import split_sentences
    out = split_sentences("이것은 문장입니다. 이것도 문장입니다.\n\n다른 문단입니다.")
    assert out == ["이것은 문장입니다.", "이것도 문장입니다.", "다른 문단입니다."]


def test_find_breakpoints_detects_cluster_transition():
    from semantic_chunk import find_breakpoints
    embeddings = [
        [1.0, 0.0, 0.0], [0.95, 0.05, 0.0], [0.9, 0.1, 0.0],   # 클러스터 A
        [0.0, 0.0, 1.0], [0.05, 0.0, 0.95], [0.0, 0.05, 0.9],  # 클러스터 B
    ]
    bp = find_breakpoints(embeddings, percentile=80)
    assert 2 in bp   # 인덱스 2(세 번째 문장) 뒤에서 끊겨야 한다


def test_find_breakpoints_empty_on_uniform_embeddings():
    """전부 비슷하면 튀는 지점이 없어 breakpoint도 없어야 한다."""
    from semantic_chunk import find_breakpoints
    embeddings = [[1.0, 0.0, 0.0]] * 5
    assert find_breakpoints(embeddings, percentile=95) == set()


def test_merge_into_chunks_respects_breakpoints():
    from semantic_chunk import merge_into_chunks
    sents = [f"문장{i}" for i in range(6)]
    chunks = merge_into_chunks(sents, breakpoints={2}, max_chars=1000, min_chars=1)
    assert chunks == ["문장0 문장1 문장2", "문장3 문장4 문장5"]


def test_merge_into_chunks_enforces_max_chars_even_without_breakpoint():
    """breakpoint가 없어도(주제 전환이 없는 긴 구간) 상한을 넘기지 않는다."""
    from semantic_chunk import merge_into_chunks
    sents = ["가" * 300, "나" * 300, "다" * 300]
    chunks = merge_into_chunks(sents, breakpoints=set(), max_chars=500, min_chars=1)
    assert all(len(c) <= 700 for c in chunks)   # 문장 하나가 최대 300+공백이라 여유
    assert len(chunks) >= 2                      # 상한 때문에 최소 한 번은 갈렸다


def test_merge_into_chunks_absorbs_short_fragments():
    from semantic_chunk import merge_into_chunks
    sents = ["첫 문장" * 20, "짧음", "그다음 문장" * 20]
    chunks = merge_into_chunks(sents, breakpoints={0, 1}, max_chars=1000, min_chars=10)
    assert not any(len(c) < 10 for c in chunks)   # 짧은 조각이 단독으로 안 남는다


def test_chunk_semantically_uses_injected_embed_fn():
    """embed_fn을 주입받아 쓴다 — 실제 Ollama 호출 없이 파이프라인 전체 검증."""
    from semantic_chunk import chunk_semantically

    def fake_embed(sentences):
        # 앞 절반은 벡터 A, 뒤 절반은 벡터 B — 문장 개수와 무관하게 동작해야 함
        half = len(sentences) // 2
        return [[1.0, 0.0]] * half + [[0.0, 1.0]] * (len(sentences) - half)

    text = "가나다. 라마바. 사아자.\n\n차카타. 파하거. 너더러."
    chunks = chunk_semantically(text, fake_embed, percentile=50, max_chars=1000, min_chars=1)
    assert len(chunks) >= 2   # 클러스터 전환이 최소 한 번은 잡혀야 한다


# ── 라우팅 배선 회귀 테스트 ──
#
# 유형별 라우팅은 오래 `graph.ask()` 안에서만 걸려 있었고, 정작 실사용, 평가
# 경로(api.py, cli.py, eval/evaluate.py)는 `graph.invoke()`를 직접 불러 **라우팅을
# 통째로 건너뛰고 있었다**. 그래서 TYPE_ROUTING=1을 켜도 서빙에 반영되지 않았고,
# evaluate.py로 잰 "켠 전후" 수치는 같은 코드 경로를 두 번 잰 것이었다.
# 진입점을 graph.run()으로 모아 고쳤으니, 그 계약이 깨지지 않는지 고정한다.

def test_strategy_flows_from_node_to_context_docs(monkeypatch):
    """route_strategy가 실은 전략이 grade, generate까지 전달되는가.

    라우팅이 그래프 밖(run의 컨텍스트 매니저)에 있던 시절, 실사용 경로가
    graph.invoke를 직접 불러 라우팅을 통째로 건너뛴 적이 있다. 이제는
    노드라서 그래프를 도는 한 반드시 거치지만, 전략이 실제로 context_docs
    까지 닿는지는 별도로 고정한다.
    """
    import config
    import graph as g
    import route

    from types import SimpleNamespace

    from langchain_core.runnables import RunnableLambda

    seen = []
    monkeypatch.setattr(g, "context_docs",
                        lambda docs, strategy=None: seen.append(strategy) or [])
    monkeypatch.setattr(g, "get_llm", lambda *a, **k: RunnableLambda(
        lambda _: SimpleNamespace(content="답변")))
    monkeypatch.setattr(config, "TYPE_ROUTING", True)

    state = g.route_strategy({"question": "등록된 특허는 총 몇 건인가요?"})
    g.generate({"question": "q", "documents": [], **state})

    assert seen == [route.ROUTES["aggregation"]], f"전략 미전달: {seen}"



def test_uses_team_is_gated_by_config_flag():
    """TEAM_ROUTING이 꺼져 있으면 멀티홉 질문도 팀으로 안 보낸다."""
    import config
    import graph as g

    multihop = "인피닉과 이든티앤에스 중 더 오래 근무한 회사의 근무 기간은 얼마인가요?"
    prev = config.TEAM_ROUTING
    try:
        config.TEAM_ROUTING = False
        assert g.uses_team(multihop) is False
        config.TEAM_ROUTING = True
        assert g.uses_team(multihop) is True          # comparison → 팀
        assert g.uses_team("영어 OPIc 등급은 무엇인가요?") is False   # fact → 단일
    finally:
        config.TEAM_ROUTING = prev


def test_enumeration_catches_numeral_plus_gaji():
    """'센서 두 가지는 무엇인가요' — 수사+가지는 답이 목록임을 질문이 못박는다.
    '몇 가지'만 보다가 놓쳤던 형태."""
    from route import classify_question_type
    assert classify_question_type(
        "3D 시맨틱 세그멘테이션 연구에서 융합한 센서 두 가지는 무엇인가요?") == "enumeration"
    assert classify_question_type("몇 가지 방법이 있나요?") == "enumeration"


def test_classifier_keeps_precision_on_lookalike_fact_questions():
    """리콜을 넓힐 때 정밀도가 깨지지 않는지 고정한다.

    'X는 무엇인가요', '어떤 X를 사용'은 표면형이 같아도 대부분 fact/refusal이라
    (75문항 실측: 무엇인가요 16건 중 enumeration은 3건뿐) 잡으면 손해다.
    이 문항들이 fact로 남아 있어야 한다.
    """
    from route import classify_question_type
    for q in ["영어 OPIc 등급은 무엇인가요?",
              "화자 분할에는 어떤 모델을 사용했나요?",
              "3D 시맨틱 세그멘테이션 연구에서 사용한 GPU는 무엇인가요?",
              "이윤선의 혈액형은 무엇인가요?"]:
        assert classify_question_type(q) == "fact", q


# ── HyDE (가상 답변 단락 검색) ──

def test_clean_hypothetical_strips_preamble_and_joins_lines():
    from graph import clean_hypothetical
    raw = ("재작성된 질문은 다음과 같습니다:\n"
           "딥러닝 프레임워크로는 TensorFlow를 사용했습니다.\n"
           "버전은 2.8.0입니다.")
    # 안내문 줄은 버리고, 남은 줄은 첫 줄만이 아니라 전부 합친다 —
    # 단락 전체가 검색 신호라 clean_rewrite와 달리 정보를 버리면 손해다.
    assert clean_hypothetical(raw) == (
        "딥러닝 프레임워크로는 TensorFlow를 사용했습니다. 버전은 2.8.0입니다.")


def test_clean_hypothetical_returns_none_when_unusable():
    from graph import clean_hypothetical
    assert clean_hypothetical("") is None
    assert clean_hypothetical("다음과 같습니다:") is None   # 안내문뿐


def test_clean_hypothetical_caps_length():
    from graph import _MAX_HYDE_CHARS, clean_hypothetical
    out = clean_hypothetical("가" * 2000)
    assert out is not None and len(out) == _MAX_HYDE_CHARS


def _doc(text: str, source: str = "a.md"):
    from langchain_core.documents import Document
    return Document(page_content=text, metadata={"source": source})


def test_rrf_fuse_dedups_by_content_and_keeps_first_seen():
    from graph import rrf_fuse
    # 내용이 같으면 하나로 합쳐지고, 먼저 본 것(앞 목록 상위 랭크)의
    # 메타데이터가 유지된다 — 출처가 검색 순서에 따라 바뀌면 안 된다.
    fused = rrf_fuse([[_doc("같은 내용", "resume.md")],
                      [_doc("같은 내용", "portfolio.md")]])
    assert len(fused) == 1
    assert fused[0].metadata["source"] == "resume.md"


def test_rrf_fuse_doc_in_more_lists_ranks_higher():
    from graph import rrf_fuse
    # 같은 랭크라면 더 많은 목록에 등장한 문서가 위로 온다 — HyDE 목록을
    # "추가"하는 설계의 근거: 질의, 가상 단락 양쪽에서 잡히면 표가 겹친다.
    both = _doc("질의와 가상 단락 양쪽에서 잡힌 청크")
    only = _doc("한쪽에서만 잡힌 청크")
    fused = rrf_fuse([[only, both], [both], [both]])
    assert fused[0].page_content == both.page_content


def test_hyde_term_query_keeps_only_novel_ascii_terms():
    from graph import hyde_term_query
    q = "세그멘테이션 모델 구현에 사용한 딥러닝 프레임워크는 무엇인가요?"
    hypo = ("딥러닝 프레임워크 중 하나로 사용된 것은 TensorFlow입니다. "
            "이 프레임워크는 세그멘테이션 모델 구현에 유용하게 활용되었습니다.")
    out = hyde_term_query(q, hypo)
    # 다리가 되는 영숫자 용어만 남는다 — 질의 중복(세그멘테이션, 모델)과
    # 한국어 일반 어휘(유용, 활용)는 1차 실측에서 확인된 희석 요인이라 버린다.
    assert out == "tensorflow"


def test_hyde_term_query_none_when_no_novel_terms():
    from graph import hyde_term_query
    # 가상 단락이 질의를 되풀이하기만 하면(회사 목록 문항의 실측 사례)
    # 추가할 신호가 없다 — 빈 질의로 BM25를 부르지 않도록 None.
    assert hyde_term_query("근무한 회사들을 알려주세요",
                           "근무한 회사들을 알려주세요.") is None


# ── 표를 통짜 청크로 (다이어그램과 같은 처리) ──
#
# publications.md의 표가 청크 3개로 쪼개져 있었다. 평가셋 집계 7문항 중
# 4문항이 그 표를 세야 답이 나오는데, 잘린 표로는 **원리적으로** 셀 수 없다.
# 3B의 산술 문제로 보이던 것이 실은 근거가 잘린 문제였다.

def test_table_is_extracted_whole():
    from ingest import extract_tables

    text = ("앞 문단\n\n"
            "| 게재 일자 | 논문명 | 기타 |\n"
            "| --- | --- | --- |\n"
            "| 2023.08 | A | 1저자 |\n"
            "| 2022.11 | B | 1저자 |\n\n"
            "뒷 문단")
    body, tables = extract_tables(text)

    assert len(tables) == 1
    assert tables[0].metadata["kind"] == "table"
    assert "2023.08" in tables[0].page_content and "2022.11" in tables[0].page_content
    assert "|" not in body and "[표: 1]" in body


def test_table_row_wrapped_across_lines_stays_in_one_block():
    r"""셀 안에 줄바꿈이 있으면 이어지는 줄이 들여쓰기된 채 '|'로 시작한다.

    '^\|'로 잡으면 한 표가 두 조각으로 끊긴다 — publications.md의
    2021.03, 2018.04 행이 실제로 그렇다.
    """
    from ingest import extract_tables

    text = ("| 일자 | 제목 | 기타 |\n"
            "| --- | --- | --- |\n"
            "| 2021.03 | [아주 긴 제목](http://x)\n"
            " | 스마트미디어학회 | 1저자 |\n"
            "| 2018.06 | C | 2저자 |\n")
    _, tables = extract_tables(text)

    assert len(tables) == 1, "줄바꿈된 행에서 표가 끊겼다"
    assert "스마트미디어학회" in tables[0].page_content
    assert "2018.06" in tables[0].page_content


def test_pipe_lines_without_separator_are_not_a_table():
    """구분선 없는 파이프 나열을 표로 오인하지 않는다."""
    from ingest import extract_tables

    text = "| 이건 표가 아니다\n| 그냥 파이프로 시작하는 줄\n| 세 줄이지만 구분선이 없다\n"
    body, tables = extract_tables(text)
    assert tables == [] and body.strip() == text.strip()


def test_publications_table_supports_counting():
    """실제 코퍼스의 표가 온전하면 필터별 행 세기로 집계 정답이 나온다."""
    import ingest

    _, blocks = ingest.load_documents()
    pub = [b for b in blocks
           if b.metadata.get("kind") == "table"
           and b.metadata["source"] == "publications.md"]
    assert len(pub) == 1, "publications 표가 통짜가 아니다"

    lines = pub[0].page_content.splitlines()
    for term, expected in [("1저자", 7), ("3저자", 1),
                           ("한국자동차공학회", 2), ("한국항공우주학회", 1)]:
        assert sum(1 for ln in lines if term in ln) == expected, term


def test_retrieval_set_labels_all_resolve():
    """retrieval_set.json 의 gold md5 가 전부 현재 청크에 존재하는가.

    md5 라벨은 청킹이 바뀌면 무효화된다 — 그게 설계 의도다(옛 라벨로 새 인덱스를
    채점하는 사고를 막는다). 그런데 **끊긴 라벨은 아무 신호도 내지 않는다**:
    해당 문항이 그냥 영구 MISS 가 되어 recall 이 조용히 낮아진다.

    실제로 그 일이 일어났다(2026-11-22 발견). 이력서가 10월까지 여러 번 개정되며
    `resume.md` 에서 뽑은 gold 13개의 근거 문장이 사라졌고, 거부 문항으로 전환된
    질문 1개가 retrieval_set 에 그대로 남아 있었다. 14문항 중 6문항의 gold 가
    전멸해 recall@6 가 **92% → 50%** 로 떨어진 것을 "검색이 나빠졌다"로 읽을 수
    있는 상태였다. 라벨을 고치자 그대로 돌아왔다.

    코퍼스를 갱신하면 이 테스트가 먼저 깨지므로, 다음부터는 재부착을 빠뜨릴 수 없다.
    """
    import hashlib
    import json

    import config

    alive = {
        hashlib.md5(json.loads(line)["page_content"].encode("utf-8")).hexdigest()
        for line in Path(config.CHUNKS_PATH).read_text(
            encoding="utf-8").splitlines() if line.strip()}
    cases = json.loads((Path(__file__).resolve().parent.parent
                        / "eval" / "retrieval_set.json").read_text(encoding="utf-8"))
    dangling = [(c["question"], g["md5"][:8])
                for c in cases for g in c["gold"] if g["md5"] not in alive]
    assert not dangling, (
        f"끊긴 gold 라벨 {len(dangling)}개 — 그 문항은 어떤 검색기도 통과할 수 없고 "
        f"recall 이 조용히 낮아진다. `eval/relabel_retrieval.py` 로 재부착할 것: "
        f"{dangling[:4]}")


def test_retrieval_set_has_no_refusal_questions():
    """거부 문항은 gold 가 정의되지 않으므로 retrieval_set 에 있으면 안 된다.

    `동시 처리 채널 12→24` 는 출처가 없어 포트폴리오에서 철회되며 거부 문항으로
    전환됐는데(2026-09-22), retrieval_set 에는 남아 영구 MISS 로 집계되고 있었다.
    """
    import json

    root = Path(__file__).resolve().parent.parent
    ev = {c["question"]: c for c in json.loads(
        (root / "eval" / "eval_set.json").read_text(encoding="utf-8"))}
    rs = json.loads((root / "eval" / "retrieval_set.json").read_text(encoding="utf-8"))
    bad = [c["question"] for c in rs
           if ev.get(c["question"], {}).get("expect_refusal")]
    assert not bad, f"거부 문항이 retrieval_set 에 있다: {bad}"


def test_whole_chunks_are_never_neighbor_expanded(monkeypatch):
    """통짜 청크(다이어그램, 표)에는 이웃을 붙이지 않는다.

    표를 추가하기 전엔 `kind == "diagram"`만 걸렀다. 표도 이미 완결된
    블록이라, 앞뒤를 붙이면 문서의 다른 부분이 딸려 들어가 오염된다.
    """
    import config
    import graph
    from langchain_core.documents import Document

    table = Document(page_content="| a | b |",
                     metadata={"chunk_index": 1, "source": "x.md", "kind": "table"})
    prose = Document(page_content="p1",
                     metadata={"chunk_index": 1, "source": "x.md"})
    lookup = {0: Document(page_content="p0", metadata={"chunk_index": 0, "source": "x.md"}),
              1: prose,
              2: Document(page_content="p2", metadata={"chunk_index": 2, "source": "x.md"})}

    monkeypatch.setattr(config, "NEIGHBOR_WINDOW", 1)
    monkeypatch.setattr(graph, "_chunks_by_index", lambda: lookup)

    assert graph.expand_with_neighbors([table])[0].page_content == "| a | b |"
    assert graph.expand_with_neighbors([prose])[0].page_content == "p0\np1\np2"


def test_inspect_data_excludes_whole_chunks_from_prose_stats():
    """1,773자 표가 산문 길이 분포에 섞이면 '상한 초과'가 결함처럼 보고된다."""
    import ingest

    _, blocks = ingest.load_documents()
    kinds = {b.metadata.get("kind") for b in blocks}
    assert kinds == {"diagram", "table"}
    # 통짜 청크는 전부 kind가 붙어 있어야 산문 통계에서 걸러진다
    assert all(b.metadata.get("kind") for b in blocks)


def test_table_chunk_keeps_its_heading():
    """표를 떼면 자기 이름을 잃는다 — 직전 헤딩을 붙여야 한다.

    patents.md의 표는 열 이름이 "등록번 | 논문명"이라 '특허'가 없고, 그
    단어가 있던 본문("# 특허" + 플레이스홀더)은 30자 미만이라 인덱싱에서
    빠진다. 헤딩을 안 붙이면 **'특허'가 코퍼스에서 사라진다.**
    """
    from ingest import extract_tables

    text = ("# 특허\n\n"
            "| 등록번 | 논문명 |\n"
            "| --- | --- |\n"
            "| 1025382250000 | 센서 퓨전 |\n")
    _, tables = extract_tables(text)

    assert tables[0].page_content.startswith("# 특허")
    assert "특허" in tables[0].page_content


def test_keywords_survive_table_extraction():
    """실제 코퍼스에서 표를 뗀 뒤에도 문서 제목 키워드가 남아 있는가."""
    import ingest

    docs, blocks = ingest.load_documents()
    corpus = "\n".join(d.page_content for d in docs + blocks)
    for word in ("특허", "연구 수행 실적"):
        assert word in corpus, f"표 추출로 '{word}'가 코퍼스에서 사라졌다"


def test_warns_when_a_file_contributes_no_chunks():
    """스캔 PDF는 pypdf가 빈 문자열을 돌려주고 조용히 사라진다.

    파일을 넣었는데 검색이 안 될 때 원인을 찾을 단서가 없었다 —
    inspect_data의 출처별 집계에서 그냥 안 보일 뿐이다.
    """
    from langchain_core.documents import Document

    from ingest import warn_empty_sources

    docs = [Document(page_content="본문", metadata={"source": "ok.md"}),
            Document(page_content="", metadata={"source": "scanned.pdf"})]
    chunks = [Document(page_content="본문", metadata={"source": "ok.md"})]

    assert warn_empty_sources(docs, chunks) == ["scanned.pdf"]


def test_no_warning_when_only_tables_carry_a_file():
    """본문이 짧아도 표가 청크를 내면 정상이다 (patents.md가 그렇다)."""
    from langchain_core.documents import Document

    from ingest import warn_empty_sources

    docs = [Document(page_content="# 특허\n\n[표: 1]",
                     metadata={"source": "patents.md"})]
    chunks = [Document(page_content="| a |",
                       metadata={"source": "patents.md", "kind": "table"})]

    assert warn_empty_sources(docs, chunks) == []


def test_both_endpoints_write_the_same_cache_payload_shape():
    """/ask 와 /ask/stream 은 같은 캐시를 공유한다 — payload 키가 다르면
    어느 엔드포인트가 먼저 채웠느냐에 따라 응답 필드가 달라진다.

    실제로 timings를 /ask 에만 넣었다가 스트리밍 질의만 배분이 비어
    보이는 상태가 됐다.
    """
    import inspect
    import re

    import api

    src = inspect.getsource(api)
    shapes = {}
    for name in ("ask", "ask_stream"):
        block = src.split(f"def {name}(")[1].split("cache.put")[0]
        shapes[name] = set(re.findall(r'^\s+"(\w+)":', block, re.M))

    assert shapes["ask"] == shapes["ask_stream"], (
        f"불일치: {shapes['ask'] ^ shapes['ask_stream']}")


def test_search_tool_sees_whole_chunks(monkeypatch):
    """도구 레이어가 본 파이프라인과 같은 청크를 본다.

    예전엔 상위 4개를 600자로 잘라 넘겼다 — 800자 산문은 25%가 날아가고,
    표(1,773자), 다이어그램(5,079자)은 뭉개져 "몇 편인가" 같은 질문이
    원리적으로 불가능해진다.
    """
    import config
    import graph
    import tools
    from langchain_core.documents import Document

    table = Document(page_content="| 1저자 |\n" * 200,   # 1,600자짜리 표
                     metadata={"source": "publications.md", "kind": "table"})
    monkeypatch.setattr(graph, "hybrid_search", lambda q: [table])
    monkeypatch.setattr(config, "NEIGHBOR_WINDOW", 0)

    out = tools.search_portfolio.invoke({"query": "논문 몇 편"})
    assert out.count("1저자") == 200, "표가 잘렸다"
    assert "[publications.md]" in out


def test_planner_prompt_and_parser_share_one_cap(monkeypatch):
    """프롬프트에 적힌 상한과 파서가 실제로 자르는 개수가 같아야 한다.

    예전엔 "최대 3개"가 프롬프트, 파서, 독스트링 세 곳에 따로 적혀 있었다.
    프롬프트만 고치면 파서가 조용히 잘라내는 상태가 된다 — planner가 5개를
    내도 2개가 소리 없이 버려진다.
    """
    import team

    rendered = team.PLANNER_PROMPT.format(question="Q")
    assert f"최대 {team.MAX_SUB_QUESTIONS}개" in rendered

    many = json.dumps([f"q{i}" for i in range(team.MAX_SUB_QUESTIONS + 3)])
    assert len(team._parse_sub_questions(many, "원 질문")) == team.MAX_SUB_QUESTIONS


def test_hanja_answer_is_repaired_from_the_answer_itself(monkeypatch):
    """한자가 섞이면 **망가진 답변을 입력으로** 고쳐 쓴다.

    실측 근거: 같은 문맥으로 다시 생성하면 온도를 1.0까지 올려도 매번 같은
    자리로 이탈한다(0/5). 고쳐쓰기는 t0.0에서 3/3 깨끗했다. 그래서 교정
    호출에는 문맥이 아니라 답변이 들어가야 한다 — 그 계약을 잠근다.
    """
    from types import SimpleNamespace

    from langchain_core.documents import Document
    from langchain_core.runnables import RunnableLambda

    import graph

    seen = []

    def fake_llm(prompt_value):
        text = prompt_value.to_string()
        seen.append(text)
        # 첫 호출은 생성(이탈), 두 번째는 교정 호출
        return SimpleNamespace(
            content="특허는 2건입니다" if "고쳐 쓴" in text else "특許是文档中")

    monkeypatch.setattr(graph, "get_llm",
                        lambda *a, **k: RunnableLambda(fake_llm))
    docs = [Document(page_content="본문", metadata={"source": "a.md"})]

    out = graph.generate({"question": "질문", "documents": docs})
    assert out["answer"] == "특허는 2건입니다"
    # 교정 호출은 이탈한 답변을 담고, 문맥을 다시 넣지 않는다
    assert "특許是文档中" in seen[1] and "본문" not in seen[1]

    # 고친 것도 한자면 원본 유지 (코퍼스의 정당한 한자 인용을 지우지 않는다)
    monkeypatch.setattr(
        graph, "get_llm",
        lambda *a, **k: RunnableLambda(
            lambda _p: SimpleNamespace(content="古語 인용")))
    out = graph.generate({"question": "질문", "documents": docs})
    assert out["answer"] == "古語 인용"


def test_korean_sentences_only_drops_the_derailed_sentence():
    """교정까지 이탈한 답변에서 중국어 문장만 버린다 (LLM 호출 없는 마지막 겹).

    실측 근거: '데이터를清理和预处理…'처럼 교정 출력이 같은 자리에서 또
    넘어가는 답변이 있다. 세 겹 중 이 겹만 결정적이다.
    """
    import graph

    derailed = ("KISTI에서 수행한 업무는 한국어 고어 데이터 전처리였습니다. "
                "工作内容是处理韩语古语数据的预处理，时间是2017年10月부터입니다.")
    kept = graph._korean_sentences_only(derailed)
    assert kept == "KISTI에서 수행한 업무는 한국어 고어 데이터 전처리였습니다."

    # 첫 문장 중간에서 새면 건질 한국어 문장이 없다 → 빈 문자열(원본 유지)
    assert graph._korean_sentences_only("TTS는 32개 언语不在文档中提及的具体数字") == ""

    # 코퍼스의 정당한 한자 인용(古語)은 한두 자라 살아남는다
    quote = "이윤선은 KISTI에서 한국어 古語 데이터를 정제하는 업무를 맡았습니다."
    assert graph._korean_sentences_only(quote + " 中文句子在这里出现了很多汉字。") == quote


def test_committed_chunks_match_current_ingest_code():
    """커밋된 chunks.jsonl이 **지금 코드가 만드는 것**과 같은가 (CI에서 돈다).

    매니페스트는 chunks.jsonl↔지문만 대조한다. 그래서 인제스트 코드를 고치고
    재인제스트를 안 하면 아무도 모른다 — 실제로 표 통짜 청킹이 들어온 뒤
    저장소의 chunks.jsonl이 표 분리 이전(58청크)인 채로 남아, 그 사이 낸 7b
    측정이 전부 옛 청킹 숫자였다(2026-08-12).

    임베딩이 필요 없어 CI에서 돌 수 있다(청킹만, 약 2.6초).
    """
    import json

    import config
    import ingest

    docs, whole = ingest.load_documents()
    chunks, _ = ingest.build_chunks(docs, whole)

    on_disk = [json.loads(line)["page_content"]
               for line in Path(config.CHUNKS_PATH).read_text(
                   encoding="utf-8").splitlines() if line.strip()]
    assert [c.page_content for c in chunks] == on_disk, (
        "커밋된 chunks.jsonl이 현재 인제스트 코드의 산출물과 다르다 — "
        "`python src/ingest.py`로 재인제스트하고 gold 라벨을 재부착할 것"
        "(eval/relabel_retrieval.py)")


def test_whole_chunks_sit_next_to_their_placeholder():
    """통짜 청크는 자기 플레이스홀더 바로 뒤에 온다.

    끝에 몰아 두면 이웃 확장(chunk_index ± w)이 본문에서 표에 도달하지
    못한다 — aggregation, enumeration은 라우팅으로 이웃 확장이 켜져 있어
    조용히 손해를 본다.
    """
    from langchain_core.documents import Document

    import ingest

    prose = [Document(page_content="앞 문단", metadata={"source": "a.md"}),
             Document(page_content="표 설명 [표: 1] 끝", metadata={"source": "a.md"}),
             Document(page_content="뒤 문단", metadata={"source": "a.md"})]
    table = Document(page_content="| 헤더 |",
                     metadata={"source": "a.md", "kind": "table",
                               "marker": "[표: 1]"})
    out = ingest.place_whole_chunks(prose, [table])
    assert [c.page_content for c in out][2] == "| 헤더 |"

    # 짝이 없으면(플레이스홀더 청크가 잘려 나간 경우) 끝에 붙인다 — 유실 금지
    orphan = Document(page_content="| 고아 |",
                      metadata={"source": "b.md", "kind": "table",
                                "marker": "[표: 9]"})
    assert ingest.place_whole_chunks(prose, [orphan])[-1] is orphan


def test_neighbor_expansion_does_not_pull_whole_chunks(monkeypatch):
    """이웃 확장은 통짜 청크(다이어그램, 표)를 끌어오지 않는다.

    출발점에서만 빼고 이웃 유입을 안 막으면, 통짜 청크를 문서 위치에 맞게
    배치한 뒤 5,079자짜리 다이어그램이 옆 청크에 통째로 붙는다(실측: 한
    문항의 컨텍스트가 5,871 → 10,182자, 두 실행 모두 오답).
    """
    from langchain_core.documents import Document

    import graph

    table = {
        0: Document(page_content="앞 문단",
                    metadata={"source": "a.md", "chunk_index": 0}),
        1: Document(page_content="가운데",
                    metadata={"source": "a.md", "chunk_index": 1}),
        2: Document(page_content="[다이어그램 본문]",
                    metadata={"source": "a.md", "chunk_index": 2,
                              "kind": "diagram"}),
    }
    monkeypatch.setattr(graph, "_chunks_by_index", lambda: table)
    out = graph.expand_with_neighbors([table[1]], window=1)
    assert out[0].page_content == "앞 문단\n가운데"


def test_cache_key_changes_with_the_corpus(tmp_path, monkeypatch):
    """청킹을 바꿔 재인제스트하면 캐시 키도 달라진다.

    CHUNK_SIZE, MIN_CHUNK_CHARS는 환경변수 손잡이가 아니라 일반 상수라
    knobs()에 없고, 표 분리 같은 코드 변경이나 data/docs 편집은 애초에
    손잡이가 아니다. 인덱스 지문을 키에 넣어 그 범주 구멍을 막는다.
    """
    import json

    import cache
    import config

    manifest = tmp_path / "index_manifest.json"
    monkeypatch.setattr(config, "INDEX_MANIFEST", manifest)

    manifest.write_text(json.dumps({"chunks_md5": "aaa"}), encoding="utf-8")
    before = cache._cache_key("질문")
    manifest.write_text(json.dumps({"chunks_md5": "bbb"}), encoding="utf-8")
    assert cache._cache_key("질문") != before

    # 매니페스트가 없어도 키 계산 자체는 죽지 않는다(경고는 다른 곳 몫)
    manifest.unlink()
    assert cache._cache_key("질문")


def test_unsupported_extension_is_reported(tmp_path, monkeypatch, capsys):
    """지원하지 않는 확장자는 조용히 빠지지 않는다.

    warn_empty_sources는 **로드된** 문서만 본다. 확장자가 아예 안 걸리는
    파일(.txt, .pptx)은 그 그물에 안 잡혀, 넣었는데 검색이 안 될 때 단서가
    없었다 — 스캔 PDF 때 만든 경고와 같은 상황이다.
    """
    import config
    import ingest

    (tmp_path / "메모.txt").write_text("무시될 내용", encoding="utf-8")
    (tmp_path / "이력.md").write_text("# 제목\n\n본문이다." * 5, encoding="utf-8")
    monkeypatch.setattr(config, "DOCS_DIR", tmp_path)

    docs, _ = ingest.load_documents()
    out = capsys.readouterr().out
    assert [d.metadata["source"] for d in docs] == ["이력.md"]
    assert "메모.txt" in out and ".txt" in out


def test_archive_folder_marks_the_version(tmp_path, monkeypatch):
    """보관 위치가 곧 버전 표시 — archive/<판>/파일 은 superseded 로 실린다."""
    import config
    import ingest

    (tmp_path / "resume.md").write_text("현행 이력서 본문이다." * 3, encoding="utf-8")
    old = tmp_path / "archive" / "2024-06"
    old.mkdir(parents=True)
    (old / "resume.md").write_text("옛 이력서 본문이다." * 3, encoding="utf-8")
    monkeypatch.setattr(config, "DOCS_DIR", tmp_path)

    docs, _ = ingest.load_documents()
    by_source = {d.metadata["source"]: d.metadata for d in docs}
    assert by_source["resume.md"]["superseded"] is False
    # 출처 이름이 달라야 인용이 판을 가리고, 이웃 확장이 둘을 한 문서로 안 본다
    assert by_source["resume.md@2024-06"]["superseded"] is True
    assert by_source["resume.md@2024-06"]["version"] == "2024-06"


def test_history_intent_is_detected_conservatively():
    """시점 질문만 보관본을 연다 — 오탐의 대가가 크므로 확실한 신호만."""
    import graph

    for q in ["이전 버전에서는 몇 편이었나요?", "예전 이력서에는 뭐라고 적혀 있었나요?",
              "2024년 기준으로는 어땠나요?", "수정 전에는 어떤 값이었나요?"]:
        assert graph.wants_history(q), q
    for q in ["이윤선의 제1저자 논문은 몇 편인가요?", "2023년에 게재한 논문은 몇 편인가요?",
              "TTS 프로젝트에서 TTFB를 얼마나 개선했나요?"]:
        assert not graph.wants_history(q), q


def test_superseded_chunks_are_labelled_in_the_context():
    """보관본이 컨텍스트에 들어가면 어느 판인지 표시된다 (현행본은 그대로)."""
    from langchain_core.documents import Document

    import graph

    cur = Document(page_content="현행 내용",
                   metadata={"source": "resume.md", "superseded": False})
    old = Document(page_content="옛 내용",
                   metadata={"source": "resume.md@2024-06",
                             "version": "2024-06", "superseded": True})
    text = graph.context_text([cur, old])
    assert text == "현행 내용\n---\n[2024-06판 보관본] 옛 내용"
def test_num_ctx_is_passed_to_the_model():
    """num_ctx 를 안 넘기면 Ollama 가 VRAM 보고 제멋대로 정한다 (§22).

    8GB 환경에서 그 기본값이 4096 이었고, 878청크에서 프롬프트 4,199토큰이
    103토큰 차로 안 들어가 평가가 83/140 에서 죽었다. 인자가 조용히 빠지면
    같은 사고가 그대로 돌아오므로 여기서 막는다.
    """
    import config
    import graph

    llm = graph.get_llm()
    assert llm.num_ctx == config.NUM_CTX, (
        f"ChatOllama 에 num_ctx 가 안 넘어갔다 "
        f"(모델 {llm.num_ctx!r} vs 설정 {config.NUM_CTX!r})")


def test_num_ctx_is_part_of_the_llm_cache_key():
    """num_ctx 가 캐시 키에 없으면 A/B 가 옛 인스턴스를 재사용한다.

    실제로 이 키 덕분에 A/B 스크립트가 값을 바꿀 때마다 런너가 새로 떠서,
    "한 프로세스 안에서 두 값을 번갈아 재면 안 된다"는 것이 드러났다.
    """
    import config
    import graph

    before = config.NUM_CTX
    try:
        config.NUM_CTX = before
        a = graph.get_llm()
        config.NUM_CTX = before + 1024
        b = graph.get_llm()
        assert a is not b, "num_ctx 를 바꿨는데 같은 인스턴스가 돌아왔다"
        assert b.num_ctx == before + 1024
    finally:
        config.NUM_CTX = before


def test_num_ctx_covers_the_longest_measured_prompt():
    """기본값이 실측 최대 프롬프트를 덮는지 (§22 — 4,345토큰).

    코퍼스가 자라면 이 여유가 먼저 닳는다. 토큰 수를 테스트에서 직접
    잴 수는 없으므로(Ollama 필요) 실측치를 상수로 박아 두고 기본값이
    그 아래로 내려가는 것만 막는다.
    """
    import config

    # 2026-12-27 재측정: GENERATE_TOP_N 을 6 으로 올리고 aggregation 라우트의
    # top-3 오버라이드를 빼자(§25) 최장 프롬프트가 4,345 → 4,696 토큰이 됐다
    # (8,949자, "제2저자로 참여한 논문은 몇 편인가요?"). Ollama 의
    # prompt_eval_count 로 실측한 값이지 추정이 아니다. 여유 1,448토큰(24%).
    MEASURED_MAX_TOKENS = 4696          # 2026-12-27, 878청크, top-6 실측
    assert config.NUM_CTX >= MEASURED_MAX_TOKENS, (
        f"NUM_CTX={config.NUM_CTX} 가 실측 최대 프롬프트 "
        f"{MEASURED_MAX_TOKENS}토큰보다 작다 — 긴 문항이 400 으로 죽는다")


def test_comparison_date_labels_point_at_the_right_side():
    """"먼저/나중" 비교 문항의 정답 패턴이 **반대쪽 날짜**를 가리키지 않는지.

    permissive 측정(§24)에서 걸린 실제 버그 — `STT 배포와 Kubernetes 기반 AI
    인프라 중 나중에 시작한 쪽의 시작 시점` 의 정답 패턴이 `2024.08`(=먼저
    시작한 쪽)이었다. 증상이 조용했던 이유가 중요하다. 두 날짜를 **모두
    나열하는** 장황한 답변은 어느 쪽 패턴이든 통과하므로, 틀린 라벨이
    위양성으로 가려졌다. 간결하게 정답만 쓴 답변이 들어오고 나서야 드러났다.

    그래서 사람의 눈이 아니라 앵커로 검증한다 — 앵커에 날짜가 둘 이상 있고
    정답 패턴이 연도를 담고 있으면, 질문의 방향(먼저/나중)에 맞는 쪽의
    날짜가 패턴에 맞아야 한다.
    """
    import json
    import re

    cases = json.loads((ROOT / "eval" / "eval_set.json").read_text(encoding="utf-8"))
    DATE = re.compile(r"(20\d\d)[.\s]*(\d\d)")
    LATER = ("나중에", "더 늦게", "늦게")
    EARLIER = ("먼저", "더 이른", "더 일찍")

    checked = 0
    for case in cases:
        q = case["question"]
        pats = case.get("answer_patterns") or []
        # 정답이 날짜인 문항만 — "먼저 입사한 회사는 어디인가요?"처럼 답이
        # 회사명이면 이 검사가 할 말이 없다.
        if not any(re.search(r"20\d\d", p) for p in pats):
            continue
        later = any(k in q for k in LATER)
        earlier = any(k in q for k in EARLIER)
        if later == earlier:                      # 둘 다거나 둘 다 아니면 방향 불명
            continue
        dates = []
        for anchor in case.get("gold_anchors", []):
            dates += [(int(y), int(m)) for y, m in DATE.findall(anchor)]
        if len(set(dates)) < 2:                   # 비교할 날짜가 둘은 있어야 한다
            continue

        want = max(set(dates)) if later else min(set(dates))
        wrong = min(set(dates)) if later else max(set(dates))
        as_text = f"{want[0]}.{want[1]:02d}"
        wrong_text = f"{wrong[0]}.{wrong[1]:02d}"
        hit = any(re.search(p, as_text) for p in pats)
        bad = any(re.search(p, wrong_text) for p in pats)
        checked += 1
        assert hit and not bad, (
            f"비교 문항의 정답 날짜가 반대쪽을 가리킨다: {q!r}\n"
            f"  앵커 날짜 {sorted(set(dates))} - 방향 "
            f"{'나중' if later else '먼저'} → 정답이어야 할 날짜 {as_text}\n"
            f"  패턴 {pats} (정답쪽 일치={hit}, 반대쪽 일치={bad})")

    assert checked >= 4, f"검사된 비교 문항이 {checked}개뿐 — 추출 규칙을 확인할 것"


def test_permissive_variant_only_swaps_the_refusal_clause():
    """permissive 가 base 보다 **길어지지 않았는지**.

    이 저장소는 프롬프트에 줄을 더해 다른 곳이 깨지는 것을 세 번 겪었다
    (§9 targeted, §15 한자 가드, §17 집계 주입). permissive 를 "조금 더
    보강" 하는 순간 그 실험이 재현되므로, 교체 한 곳 말고는 같아야 한다는
    것을 게이트로 둔다.
    """
    import config
    import graph

    before = config.GENERATE_PROMPT_VARIANT
    try:
        rendered = {}
        for variant in ("base", "permissive"):
            config.GENERATE_PROMPT_VARIANT = variant
            rendered[variant] = graph.generate_prompt().messages[0].prompt.template
    finally:
        config.GENERATE_PROMPT_VARIANT = before

    base_lines = rendered["base"].split("\n")
    perm_lines = rendered["permissive"].split("\n")
    assert len(base_lines) == len(perm_lines), (
        f"줄 수가 달라졌다 (base {len(base_lines)} vs "
        f"permissive {len(perm_lines)}) — permissive 는 교체지 추가가 아니다")
    differing = [i for i, (a, b) in enumerate(zip(base_lines, perm_lines)) if a != b]
    assert len(differing) == 1, (
        f"달라진 줄이 {len(differing)}개 — 거부 조항 한 줄만 바뀌어야 한다")
    assert "찾을 수 없습니다" in perm_lines[differing[0]], (
        "바뀐 줄이 거부 조항이 아니다")


def test_route_variants_current_matches_live_routes():
    """ab_route_variants 의 "current" 조합이 실제 route.ROUTES 와 같은가.

    2026-12-27 에 어긋나 있었다 — 하네스는 enumeration 에
    `CONTEXT_ORDER=sandwich` 를 주는데 route.ROUTES 는 그 사이
    `NEIGHBOR_WINDOW=1` 로 바뀌어 있었다. "현행" 이라고 적힌 기준선이
    현행이 아니면, 그 기준선과의 모든 비교가 조용히 다른 것을 잰다.
    §12 가 기록한 수작업 목록 드리프트와 같은 가족이라 같은 처방을 쓴다:
    규칙(주석) 대신 게이트.
    """
    import route
    from ab_route_variants import VARIANTS

    assert VARIANTS["current"] == route.ROUTES, (
        f"하네스의 기준선이 현행 코드와 다르다\n"
        f"  ab_route_variants.VARIANTS['current'] = {VARIANTS['current']}\n"
        f"  route.ROUTES                          = {route.ROUTES}")


def test_aggregation_route_no_longer_narrows_top_n():
    """집계 라우트가 GENERATE_TOP_N 을 **좁히지** 않는지 (§25).

    옛 모델에서 aggregation 에 top-3 을 주던 것을 2026-12-27 제거했다.
    9b 전역 스윕에서 top-3 이 전 구간 최악(113/140)이었고, 오버라이드만
    격리해 재니 집계가 16/18 → 17/18 로 올랐기 때문이다. 되돌리려면
    그 측정을 다시 해야 한다는 뜻으로 게이트를 둔다.
    """
    import config
    import route

    narrowed = {t: r["GENERATE_TOP_N"] for t, r in route.ROUTES.items()
                if "GENERATE_TOP_N" in r
                and r["GENERATE_TOP_N"] < config.GENERATE_TOP_N}
    assert not narrowed, (
        f"전역 {config.GENERATE_TOP_N} 보다 좁은 라우트 오버라이드가 있다: "
        f"{narrowed} — §25 측정을 다시 하지 않았다면 되돌릴 근거가 없다")


def test_published_accuracy_comes_from_the_current_corpus():
    """공개 수치의 근거 파일이 **현재 코퍼스**의 것인지 (§25).

    이력서, 포트폴리오에 올려 둔 수치가 872 청크 시절 (§21 표) 것인 채로
    남아 있었다. 코퍼스가 878 청크로 바뀐 뒤에도 그 절대값을 "현재
    시스템의 정확도" 로 들고 다닌 것이다. 코퍼스가 또 바뀌면 같은 일이
    조용히 반복되므로, 근거 파일의 지문을 인덱스 매니페스트와 대조한다.

    README 와 결과 파일을 함께 보는 이유: 둘 중 하나만 갱신하는 것이
    이 저장소에서 실제로 일어난 사고다.
    """
    import json
    import re
    from pathlib import Path

    import config
    from ingest import chunk_fingerprint

    root = Path(__file__).resolve().parent.parent
    # index_manifest.json 은 gitignore 라 CI 에 없다. 지문은 추적되는
    # chunks.jsonl 에서 직접 계산한다 (ingest 가 쓰는 것과 같은 함수).
    # 이 지문은 **줄바꿈을 포함한 바이트 해시**다. 그래서 .gitattributes 에
    # `data/chunks.jsonl -text` 를 두어 CRLF↔LF 변환을 막는다. 없으면 같은
    # 코퍼스가 윈도우(CRLF)와 CI(LF)에서 다른 md5 를 내고 이 게이트가
    # 리눅스에서만 터진다 (2026-12-27 실제로 겪음).
    live_md5 = chunk_fingerprint(config.CHUNKS_PATH)
    n_chunks = sum(1 for _ in Path(config.CHUNKS_PATH).open(encoding="utf-8"))

    runs = ["eval/results_140q_9b_corpus_395b9c49_run1.json",
            "eval/results_140q_9b_corpus_395b9c49_run2.json"]
    accs = []
    for rel in runs:
        data = json.loads((root / rel).read_text(encoding="utf-8"))
        env = data["env"]
        assert env["index_chunks_md5"] == live_md5, (
            f"{rel} 은 다른 코퍼스의 측정이다 — 공개 수치의 근거로 쓸 수 없다\n"
            f"  결과 파일: {env['index_chunks_md5']} ({env['n_chunks']} 청크)\n"
            f"  현재 코퍼스: {live_md5} ({n_chunks} 청크)\n"
            f"  → 채택 설정을 현재 코퍼스에서 2 회 다시 재고 README 와 함께 갱신할 것")
        assert env["params"]["GENERATE_TOP_N"] == config.GENERATE_TOP_N
        assert env["params"]["TYPE_ROUTING"] is True
        accs.append(round(data["accuracy"], 1))

    readme = (root / "README.md").read_text(encoding="utf-8")
    published = re.search(r"공개 수치는 그쪽을 씀", readme)
    assert published, "§21 표의 코퍼스 단서가 사라졌다"
    for acc in accs:
        assert f"{acc:.1f}%" in readme, (
            f"근거 파일의 정답률 {acc:.1f}% 가 README 에 없다 — "
            f"측정만 하고 문서를 갱신하지 않았거나 그 반대다")


def test_corpus_does_not_state_its_own_accuracy():
    """색인 대상 코퍼스가 **이 시스템의 정답률**을 담지 않는지 (§25).

    `data/docs/resume.md` 는 코퍼스이자 이력서 사본이라, 그 안에
    "140문항 88.6, 89.3%" 가 적혀 있었다. 숫자를 고치면 코퍼스가 바뀌고 →
    색인 md5 가 바뀌고 → 그 숫자를 만든 측정이 무효가 되고 → 다시 재면
    숫자가 또 달라진다. 고정점이 보장되지 않는 자기참조라 갱신이
    종결되지 않는다. 종결되는 형태는 코퍼스에서 숫자를 빼는 것뿐이므로,
    되돌아오지 않도록 게이트로 막는다.

    다른 프로젝트의 수치(rag-preprocess-bench 85.3% 등)는 자기참조가
    아니므로 건드리지 않는다 — "140문항"(이 저장소의 평가셋 크기)과
    백분율이 같은 괄호 안에 함께 있는 경우만 잡는다.
    """
    import re
    from pathlib import Path

    import config

    pat = re.compile(r"140\s*문항[^)\n]*?\d+(?:\.\d+)?\s*%")
    offenders = []
    for md in sorted(Path(config.DOCS_DIR).rglob("*.md")):
        for n, line in enumerate(md.read_text(encoding="utf-8").splitlines(), 1):
            if pat.search(line):
                offenders.append(f"{md.name}:{n}  {line.strip()[:120]}")

    assert not offenders, (
        "코퍼스가 자기 정답률을 담고 있다 — 갱신이 수렴하지 않는다\n  "
        + "\n  ".join(offenders)
        + "\n  → 숫자를 빼고 README 를 가리킬 것 (§25)")


def test_loop_cost_and_benefit_were_measured_on_the_same_corpus():
    """교정 루프의 비용, 편익 근거가 **같은 지문** 위에 있는지 (§26).

    §14 ② 는 "비용만 없다" 고 적어 뒀지만, 그 자리에 쓰여 있던 편익 수치
    (grade 정확도 87%, 오탐 20%, 루프가 구제한 문항 수) 는 전부 qwen2.5:3b , 
    58 청크 때의 것이었다. 비용을 현재 코퍼스에서 재고 그 숫자들과 비율을
    만들었으면, §25 에서 막 고친 것과 같은 종류의 오류가 된다 — 분자와
    분모가 다른 시스템의 것이 된다.

    그래서 셋을 전부 현재 설정에서 다시 쟀고, 여기서 그 지문을 묶는다.
    코퍼스나 모델이 바뀌면 이 게이트가 터지고, 그때는 셋을 같이 다시
    재야 한다 (하나만 갱신하면 또 섞인다).
    """
    import json
    from pathlib import Path

    import config
    from ingest import chunk_fingerprint

    root = Path(__file__).resolve().parent.parent
    live_md5 = chunk_fingerprint(config.CHUNKS_PATH)

    evidence = {
        "eval/results_node_profile.json": "비용 (노드별 지연 배분)",
        "eval/results_ab_rewrite_9b_395b9c49.json": "편익 (루프 A/B)",
        "eval/results_grade_9b.json": "판정기 정확도, 오탐",
    }
    for rel, role in evidence.items():
        env = json.loads((root / rel).read_text(encoding="utf-8"))["env"]
        assert env["index_chunks_md5"] == live_md5, (
            f"{rel} ({role}) 은 다른 코퍼스의 측정이다\n"
            f"  결과 파일: {env['index_chunks_md5']} ({env['n_chunks']} 청크)\n"
            f"  현재 코퍼스: {live_md5}\n"
            f"  → 비용, 편익은 같은 지문 위에서만 비교할 수 있다 (§26)")
        assert env["llm_model"] == config.LLM_MODEL, (
            f"{rel} ({role}) 은 {env['llm_model']} 측정인데 현재 모델은 "
            f"{config.LLM_MODEL} 이다 — 오탐 20% 가 3b 의 속성이었던 것처럼, "
            f"판정기 지표는 모델을 따라 바뀐다 (§26)")


def test_loop_ab_latency_is_not_read_from_the_cached_repeats():
    """A/B 의 지연 비교가 프롬프트 캐시에 오염된 값을 쓰지 않는지 (§26).

    `run_condition` 은 같은 질문을 연속으로 repeat 회 돌린다. 2 회차부터는
    ollama 프롬프트 캐시를 맞아 절대 지연이 절반 아래로 떨어지고,
    `median_sec` 은 3 회의 중앙값을 **정수로 반올림**한 값이라 그 캐시된
    값이 대표값이 된다 — 실제로 2 배 차이가 `1s → 1s` 로 사라져 "루프는
    지연을 거의 안 쓴다" 는 반대 결론이 출력됐다.

    처음에는 "캐시가 양쪽을 같은 값으로 수렴시킨다" 고 적었는데, 회차별
    지연을 소수점까지 저장한 재측정(§28, `395b9c49`)에서 2 회차는 OFF
    0.56s, ON 1.23s 로 배율이 남아 있었다. 차이를 지운 것은 캐시가 아니라
    정수 반올림이다. 캐시는 절대값을 깎을 뿐이다.

    그래서 1 회차를 따로 저장하고, 회차별 지연은 `secs` 에서 직접 계산한다.
    그 키가 사라지면 같은 함정으로 돌아간다.
    """
    import json
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(root / "eval"))
    src = (root / "eval" / "ab_rewrite.py").read_text(encoding="utf-8")
    assert '"first_sec"' in src, (
        "ab_rewrite 가 1 회차 지연을 저장하지 않는다 — 캐시된 중앙값만 "
        "남으면 조건 간 지연 비교가 성립하지 않는다 (§26)")

    data = json.loads(
        (root / "eval/results_ab_rewrite_9b_395b9c49.json").read_text(
            encoding="utf-8"))
    import statistics

    def by_repeat(rows):
        return [statistics.median(r["secs"][i] for r in rows)
                for i in range(data["repeat"])]

    off_r, on_r = by_repeat(data["off"]), by_repeat(data["on"])
    # 함정의 증거 자체를 고정한다. 이 관계가 깨지면 (예: ollama 가 캐시를
    # 안 쓰게 되면) 위 경고의 근거가 사라진 것이므로 다시 재고 §26 을
    # 고쳐야 한다.
    assert on_r[0] > off_r[0], (
        "1 회차에서 ON 이 OFF 보다 느려야 한다 — 루프는 LLM 호출을 더 한다")
    assert off_r[1] < off_r[0] / 2 and on_r[1] < on_r[0] / 2, (
        "2 회차가 1 회차의 절반 아래라는 것이 '2 회차는 캐시를 맞은 값' 의 근거다")
    assert data["off_median_sec"] == data["on_median_sec"], (
        "반올림된 전 회차 중앙값이 양쪽 같다는 것이 '요약 필드는 차이를 "
        "지운다' 의 근거다 — 조건 비교는 1 회차로만 한다")
    # 구제 0 문항 — 이 결론이 바뀌면 README §26 의 세 갈래가 통째로 바뀐다.
    assert data["rescued"] == [], (
        f"루프가 구제한 문항이 생겼다: {data['rescued']} — §26 을 다시 쓸 것")


def test_stress_set_labels_are_copied_from_the_main_eval_set():
    """스트레스셋의 정답 라벨이 **원문 문항에서 그대로 온 것**인지 (§26).

    이 셋의 설계는 짝지음이다 — 질의만 흐트러뜨리고 정답은 그대로 둔다.
    라벨을 손대면 떨어진 몫이 질의 탓인지 채점 탓인지 갈 수 없게 되고,
    그러면 "루프가 구제했다" 는 주장의 근거가 사라진다.

    기존 140문항 자체를 늘리지 않는 것도 여기서 함께 지킨다 — 그 수가
    공개 수치 125/140 의 분모이므로, 문항을 더하면 그 수치가 그 자리에서
    무효가 된다(§25 의 자기참조가 분모 쪽으로 난 것).
    """
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    base = {c["question"]: c for c in json.loads(
        (root / "eval/eval_set.json").read_text(encoding="utf-8"))}
    stress = json.loads((root / "eval/eval_set_retrieval_stress.json")
                        .read_text(encoding="utf-8"))

    assert len(base) == 140, (
        f"기본 평가셋이 {len(base)}문항이다 — 공개 수치 125/140 의 분모가 "
        f"바뀌었으면 그 수치부터 다시 재야 한다 (§25, §26)")

    for c in stress:
        src = base.get(c["original_question"])
        assert src is not None, (
            f"원문 문항이 평가셋에 없다: {c['original_question']!r} — "
            f"짝지음이 깨지면 정답이 같다는 보장이 사라진다")
        assert c["answer_patterns"] == src["answer_patterns"], (
            f"라벨이 원문과 다르다: {c['original_question']!r}\n"
            f"  스트레스셋: {c['answer_patterns']}\n"
            f"  원문:       {src['answer_patterns']}\n"
            f"  → 섭동은 질의만 바꾼다. 채점 기준을 바꾸면 비교가 성립하지 않는다")
        assert c["question"] != c["original_question"], (
            f"섭동이 안 들어간 문항이 있다: {c['question']!r}")


def test_stress_ab_has_a_retrieval_failure_precondition():
    """스트레스 A/B 의 전제 — 섭동이 **실제로 검색을 깨뜨렸는지** (§26).

    질의를 흐트러뜨렸다고 검색이 깨지는 것은 아니다. 안 깨졌으면 루프는
    개입할 일이 없고, 그 상태의 "구제 0" 은 루프에 대해 아무것도 말해 주지
    않는다 — 140문항에서 실제로 그렇게 읽을 뻔했다.

    그래서 A/B 결과 파일 옆에 검색 점검 결과를 함께 두고, 깨진 문항이
    하나도 없으면 터뜨린다. 이 게이트가 지키는 것은 수치가 아니라
    **그 수치를 해석할 자격**이다.
    """
    import json
    from pathlib import Path

    import config
    from ingest import chunk_fingerprint

    root = Path(__file__).resolve().parent.parent
    live_md5 = chunk_fingerprint(config.CHUNKS_PATH)

    probe = json.loads((root / "eval/results_retrieval_stress_probe.json")
                       .read_text(encoding="utf-8"))
    ab = json.loads((root / "eval/results_ab_rewrite_stress_9b.json")
                    .read_text(encoding="utf-8"))
    for name, data in (("probe", probe), ("ab", ab)):
        assert data["env"]["index_chunks_md5"] == live_md5, (
            f"{name} 은 다른 코퍼스의 측정이다 — 전제와 결과는 같은 지문 "
            f"위에서만 짝이 된다 (§26)")

    assert probe["top_k"] == config.GENERATE_TOP_N, (
        f"점검은 상위 {probe['top_k']}청크 기준인데 현재 설정은 "
        f"{config.GENERATE_TOP_N} 이다 — generate 가 받는 것과 다른 범위를 "
        f"보고 '근거가 들어왔다' 고 판정하게 된다")

    broken = probe["summary"]["broken_by_perturbation"]
    assert broken, (
        "섭동이 검색을 하나도 깨뜨리지 못했다 — 이 A/B 의 '구제 N' 은 "
        "루프에 대해 아무것도 말해 주지 않는다 (§26)")

    # 루프가 구제한다는 §26 의 결론 자체를 고정한다. 재작성된 문항의
    # 통과 판정이 OFF 보다 많아야 한다 — 뒤집히면 §26 을 다시 써야 한다.
    v = ab["rewritten"]
    assert v["on"] > v["off"], (
        f"재작성된 문항에서 ON 이 OFF 보다 낫지 않다: {v} — "
        f"§26 의 '루프는 값을 함' 이 무너졌다")


def test_grade_false_negative_is_measured_on_same_topic_negatives():
    """미탐 수치가 **어려운 음성** 위에서 나왔는지 (§27).

    같은 노드, 같은 모델인데 6.7%(§6)와 57%(§26)가 갈렸다. 갈린 것은 음성
    케이스의 난이도였다 — 기존 셋의 음성은 대부분 다른 질문의 문서를 통째로
    붙인 것이고, 프로덕션의 실패("같은 주제인데 묻는 값만 없음")는 1케이스
    뿐이었다. 쉬운 음성만 모으면 미탐은 얼마든지 낮게 나온다.

    그래서 이 게이트는 세 가지를 건다.
      (1) 같은 주제 음성(gold-removed)이 충분히 있는가
      (2) **쉬운 음성 대조군**(shuffled)이 같은 파일에 남아 있는가 —
          없으면 "어려운 음성에서 재고 있다"를 증명할 수 없다
      (3) 양성이 섞여 있는가 — 음성만 모으면 "항상 차단" 상수 판정기가
          100% 를 받아 지표 자체가 무의미해진다
    """
    import json
    from pathlib import Path

    import config
    from ingest import chunk_fingerprint

    root = Path(__file__).resolve().parent.parent
    data = json.loads((root / "eval/results_grade_hard.json")
                      .read_text(encoding="utf-8"))

    assert data["env"]["index_chunks_md5"] == chunk_fingerprint(
        config.CHUNKS_PATH), "다른 코퍼스의 측정이다 (§27)"
    assert data["env"]["llm_model"] == config.LLM_MODEL

    kinds = data["summary"]["base"]["by_kind"]
    assert kinds["gold-removed"]["cases"] >= 100, (
        "같은 주제 음성이 너무 적다 — 그 조건을 1케이스로 재던 것이 "
        "6.7% 와 57% 가 갈린 원인이다 (§27)")
    assert kinds["shuffled"]["cases"] > 0, (
        "쉬운 음성 대조군이 사라졌다 — 두 난이도의 차이가 이 측정의 결론이다")
    assert kinds["grounded"]["cases"] > 0, (
        "양성이 없으면 '항상 차단' 상수 판정기가 100% 를 받는다")

    # 결론: 쉬운 음성은 멀쩡히 거르고, 같은 주제 음성에서 과반을 놓친다.
    assert kinds["shuffled"]["error_rate"] == 0.0
    assert kinds["gold-removed"]["error_rate"] > 40.0
    assert data["summary"]["base"]["always_insufficient_baseline"] > 0


def test_grade_prompt_default_follows_the_end_to_end_measurement():
    """판정기만 좋아진 변형을 기본값으로 올리지 않았는지 (§27).

    answerable 은 판정기 단독으로는 미탐을 절반으로 줄인다. 거기서 멈추고
    채택했으면 **정답률이 내려간 설정을 기본으로 올리는 것**이었다 — 잘못
    건 재작성이 답을 깎는 것은 3b 시절에 이미 실측된 실패다(§6).

    그래서 기본값을 종단 측정에 묶는다. 종단에서 이기지 못하는 한 기본값은
    base 여야 하고, 이기는 측정이 생기면 이 게이트가 터져서 기본값을 같이
    옮기게 한다.
    """
    import json
    from pathlib import Path

    import config
    import graph

    root = Path(__file__).resolve().parent.parent
    ab = json.loads((root / "eval/results_ab_grade_prompt_stress.json")
                    .read_text(encoding="utf-8"))["summary"]

    acc = ab["accuracy"]
    assert set(acc) == set(graph.GRADE_VARIANTS), (
        "변형 목록과 측정된 조건이 어긋난다 — 재지 않은 변형이 손잡이에 있다")

    if max(acc["answerable"], acc["two_stage"]) <= acc["base"]:
        assert config.GRADE_PROMPT_VARIANT == "base", (
            f"종단 정답률이 base {acc['base']}% 인데 어느 변형도 그것을 넘지 "
            f"못했다(answerable {acc['answerable']}%, two_stage "
            f"{acc['two_stage']}%) — 그런데 기본값이 "
            f"{config.GRADE_PROMPT_VARIANT} 다 (§27)")

    # 변수, 대조군이 갈라져 있어야 한다. 합계만 보면 재작성 여부가 같아
    # 경로가 동일한 문항의 흔들림이 효과를 덮는다.
    assert ab["verdict_changed"]["questions"] > 0
    assert ab["control_same_verdict"]["questions"] > 0
    assert ab["rewrite_rate_pct"]["answerable"] > ab["rewrite_rate_pct"]["base"], (
        "미탐을 줄였다면 재작성이 늘어야 한다 — 안 늘었으면 조건이 실제로 "
        "바뀌지 않은 것이다(스키마 설명문을 안 바꾸면 그렇게 된다)")


def test_cheap_verdict_baseline_was_measured_before_being_proposed():
    """§26 ③("판정을 싸게 만든다")에 공짜 대조군을 붙였는지.

    LLM 없는 어휘 겹침 판정기를 같은 케이스에 돌려 봤다. 임계를 데이터에
    맞춰 고른 **상한**조차 상수 판정기를 거의 못 넘는다 — 같은 질의로 검색해
    올라온 청크라 질문의 어휘는 이미 다 들어 있고, 빠진 것은 답이지 어휘가
    아니기 때문이다. 이 숫자가 없으면 "검색 점수로 대체하면 된다"가 측정
    없이 계속 후보로 남는다.
    """
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    data = json.loads((root / "eval/results_grade_hard.json")
                      .read_text(encoding="utf-8"))

    lb = data["lexical_baseline"]
    const = data["summary"]["base"]["always_insufficient_baseline"]
    llm = data["summary"]["base"]["accuracy"]

    assert lb["best"]["accuracy"] < llm, (
        "어휘 겹침이 LLM 판정기를 이겼다면 §27 의 결론이 뒤집힌다 — "
        "그때는 판정 노드를 들어내는 것이 맞다")
    assert lb["best"]["accuracy"] - const < 10.0, (
        f"어휘 겹침 {lb['best']['accuracy']}% 가 상수 판정기 {const}% 를 "
        "10%p 넘게 이겼다 — 싼 사전 필터의 근거가 생겼다는 뜻이므로 "
        "§27 의 '닫혔다'를 고쳐야 한다")
    # 양성과 '같은 주제 음성'의 겹침이 실제로 안 갈린다는 것이 이유다
    means = lb["mean_overlap_by_kind"]
    assert means["grounded"] - means["gold-removed"] < 0.1
def test_the_two_stress_runs_agree_on_every_rewrite_decision():
    """같은 조건을 두 번 돌렸을 때 **판정은 재현됐고 생성이 흔들렸다** (§27).

    2차 실행에 answerable 을 다시 넣은 것은 결정론을 보려는 것이었는데,
    정답률이 재현되지 않았다(base 49 → 48, answerable 46 → 45 / 72). 그런데
    **재작성 횟수는 모든 문항에서 같았다** — 판정기는 같은 판정을 내렸고,
    흔들린 것은 generate 가 내놓은 답변 텍스트다.

    이 구분이 결론을 좌우한다. 판정이 흔들렸다면 §27 의 2단 합성(기록된
    판정의 AND)이 성립하지 않고, 판정기 단독 수치도 조건 비교에 쓸 수 없다.
    그래서 두 실행이 재작성 결정에서 일치한다는 것을 게이트로 고정한다.
    """
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    run1 = json.loads((root / "eval/results_ab_grade_prompt_stress_run1.json")
                      .read_text(encoding="utf-8"))
    run2 = json.loads((root / "eval/results_ab_grade_prompt_stress.json")
                      .read_text(encoding="utf-8"))
    assert run1["env"]["index_chunks_md5"] == run2["env"]["index_chunks_md5"]

    for variant in ("base", "answerable"):
        a = {r["question"]: r for r in run1["conditions"][variant]}
        b = {r["question"]: r for r in run2["conditions"][variant]}
        assert set(a) == set(b)
        mismatched = [q for q in a if a[q]["rewrote"] != b[q]["rewrote"]]
        assert not mismatched, (
            f"{variant}: 두 실행의 재작성 결정이 다르다 — 판정기가 재현되지 "
            f"않는다는 뜻이고, 그러면 2단 판정을 '기록된 판정의 합성'으로 "
            f"계산한 §27 의 수치가 성립하지 않는다\n  {mismatched}")

    # 정답률 쪽은 재현되지 않았다 — 그 크기가 이 셋의 잡음 바닥이다.
    # 여기서 재는 효과(base − answerable = 3판정)보다 작아야 논의가 성립한다.
    def total(run, v):
        return sum(r["passed"] for r in run["conditions"][v])

    noise = max(abs(total(run1, v) - total(run2, v))
                for v in ("base", "answerable"))
    effect = total(run2, "base") - total(run2, "answerable")
    assert noise <= effect, (
        f"실행 간 흔들림({noise}판정)이 조건 간 차이({effect}판정) 이상이다 "
        "— 이 표본으로는 결론을 낼 수 없다")
def test_small_judge_model_is_compared_on_the_identical_case_set():
    """소형 판정기 비교가 **같은 케이스** 위에서 이뤄졌는지 (§27).

    케이스 구성은 검색만으로 하므로(LLM 불필요) 판정 모델을 바꿔도 같은
    262케이스가 나와야 한다. 하나라도 어긋나면 모델 차이가 아니라 **셋
    차이**를 재고 있는 것이고, 이 저장소는 그 사고를 이미 겪었다(§26 —
    비용은 현재 코퍼스, 편익은 옛 코퍼스).
    """
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    big = json.loads((root / "eval/results_grade_hard.json")
                     .read_text(encoding="utf-8"))
    small = json.loads((root / "eval/results_grade_hard_3b.json")
                       .read_text(encoding="utf-8"))

    assert big["env"]["index_chunks_md5"] == small["env"]["index_chunks_md5"]
    assert small["env"]["params"]["GRADE_MODEL"], (
        "판정 모델이 기록돼 있지 않다 — 어느 모델의 숫자인지 사라지면 "
        "비교가 무의미해진다")
    assert small["env"]["llm_model"] == big["env"]["llm_model"], (
        "생성 모델까지 바뀌었다 — 그러면 판정 모델의 효과가 아니다")

    key = lambda d: [(c["kind"], c["question"]) for c in d["cases"]]
    assert key(big) == key(small), "두 실행의 케이스가 다르다"


def test_small_judge_default_stays_off_while_it_loses_to_the_constant():
    """상수 판정기에 진 설정이 기본값으로 올라가지 않는지 (§27).

    3b 는 `answerable` 에서 미탐 0.7% 를 내는데, 그것은 **전부 거부**하기
    때문이다 — 정확도 55.7% 로 "항상 부족" 상수 판정기(56.1%)보다 낮다.
    미탐만 보면 소형 모델이 이긴 것처럼 보이는 자리라, 기준선과의 대소를
    기본값에 묶어 둔다.
    """
    import json
    from pathlib import Path

    import config

    root = Path(__file__).resolve().parent.parent
    s = json.loads((root / "eval/results_grade_hard_3b.json")
                   .read_text(encoding="utf-8"))["summary"]

    const = s["answerable"]["always_insufficient_baseline"]
    if s["answerable"]["accuracy"] <= const or \
            s["base"]["false_positive_rate"] > 20.0:
        assert not config.GRADE_MODEL, (
            f"판정 전용 모델이 상수 판정기({const}%)를 못 넘거나 오탐이 "
            f"20%를 넘는데 기본값이 {config.GRADE_MODEL!r} 이다 (§27)")

    # 미탐만 낮은 것이 능력의 증거가 아니라는 것 — 거부 편향의 부작용이다
    assert s["answerable"]["false_negative_rate"] < 5.0
    assert s["answerable"]["false_positive_rate"] > 90.0


def test_rewrite_temperature_is_a_knob_not_a_literal():
    """재작성 노드의 temperature 가 손잡이로 나와 있는지 (§28).

    이 노드만 0 이 아니었고(판정과 생성은 0), 그래서 재작성이 잦은 조건에서
    A/B 가 재현되지 않았다. 기본값은 0.3 그대로여야 한다 — 지금까지의 모든
    측정이 그 위에 있어서, 바꾸면 비교 대상이 통째로 사라진다.
    """
    from pathlib import Path

    import config

    assert config.REWRITE_TEMPERATURE == 0.3
    src = (Path(__file__).resolve().parent.parent / "src/graph.py"
           ).read_text(encoding="utf-8")
    body = src[src.index("def rewrite(state"):src.index("HYDE_PROMPT")]
    assert "get_llm(temperature=config.REWRITE_TEMPERATURE)" in body
    assert "temperature=0.3" not in body, "리터럴이 남아 있다"


def test_every_unstable_question_in_the_recorded_runs_rewrote():
    """흔들림의 원인을 파일이 실제로 뒷받침하는지 (§28).

    §27 은 두 실행이 달라진 원인을 GPU/CPU 배치로 **의심**했다. 세 번째
    실행까지 쌓고 보니 흔들린 문항이 전부 재작성한 문항이었다 — 재작성
    노드의 temperature 0.3 이 원인이다. base 는 24문항 중 3문항만
    재작성하는데 흔들린 1문항이 그 안에 있었다.

    이 게이트는 그 근거가 결과 파일에서 사라지지 않게 한다. 흔들렸는데
    재작성하지 않은 문항이 하나라도 생기면, 설명이 부족하다는 뜻이므로
    다시 들여다봐야 한다.
    """
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    load = lambda n: json.loads((root / "eval" / n).read_text(encoding="utf-8"))
    r1 = load("results_ab_grade_prompt_stress_run1.json")
    r2 = load("results_ab_grade_prompt_stress.json")
    r3 = load("results_ab_rewrite_merge.json")

    pairs = [(r1, "base", r2, "base"),
             (r1, "answerable", r2, "answerable"),
             (r2, "answerable", r3,
              "GRADE_PROMPT_VARIANT=answerable,REWRITE_MERGE=")]
    unstable = 0
    for da, va, db, vb in pairs:
        a = {x["question"]: (x["passed"], x["rewrote"])
             for x in da["conditions"][va]}
        b = {x["question"]: (x["passed"], x["rewrote"])
             for x in db["conditions"][vb]}
        for q, (pa, wa) in a.items():
            pb, wb = b[q]
            if pa != pb:
                unstable += 1
                assert wa and wb, (
                    f"재작성하지 않았는데 흔들린 문항이 있다: {q!r} "
                    f"({pa}→{pb}, 재작성 {wa}/{wb}) — temperature 0.3 "
                    f"만으로 설명되지 않으므로 §28 의 진단을 다시 봐야 한다")
    assert unstable >= 5, f"흔들린 문항이 {unstable}개뿐 — 비교가 제대로 안 됐다"


def test_judge_variants_tie_end_to_end_once_rewrite_is_deterministic():
    """재작성을 결정적으로 만들면 판정 변형의 종단 차이가 사라지는지 (§28).

    §27 은 answerable 과 2단 판정이 종단에서 각각 4.2, 5.6 포인트 낮다고
    적었다. 그 측정은 전부 REWRITE_TEMPERATURE=0.3 위에 있었고, 재작성률이
    base 12.5% 대 나머지 62.5% 라 **검증 대상 조건이 더 시끄러웠다.**
    0 으로 고정하면 전부 같은 값이다.

    이 게이트는 그 교정이 결과 파일에서 사라지지 않게 한다. 어느 변형이
    실제로 종단에서 이긴다면 기본값을 다시 따져야 하므로, 그때는 이 게이트가
    먼저 터져야 한다.
    """
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    load = lambda n: json.loads((root / "eval" / n).read_text(encoding="utf-8"))
    merge = load("results_ab_rewrite_merge_temp0.json")["summary"]
    two = load("results_ab_two_stage_temp0.json")["summary"]

    accs = list(merge["accuracy"].values()) + list(two["accuracy"].values())
    assert len(set(accs)) == 1, (
        f"temperature 0 에서 조건별 정답률이 갈렸다: {accs} — §28 의 결론과 "
        f"기본값을 다시 따져야 한다")

    for s in (merge, two):
        for v, spec in s["accuracy"].items():
            assert "REWRITE_TEMPERATURE=0" in v, (
                f"조건 {v!r} 에 재작성 temperature 가 안 적혀 있다 — "
                f"무엇 위에서 잰 숫자인지 사라진다")

    # 비용 차이는 살아남아야 한다. 같은 정답률을 더 비싸게 사는 것이 기각 사유다
    rw = merge["rewrite_rate_pct"]
    base = [v for k, v in rw.items() if "VARIANT=base" in k]
    rest = [v for k, v in rw.items() if "VARIANT=base" not in k]
    assert max(base) < min(rest), "재작성률 차이까지 사라지면 기각 사유가 없다"


def test_rewrite_changes_the_context_so_the_null_result_means_something():
    """융합이 0문항을 바꾼 것이 "문맥이 그대로라서" 가 아닌지 (§28).

    재작성 질의가 같은 청크를 물어 왔다면 융합할 것이 없어 당연히 0문항이다.
    그 경우 측정은 아무것도 말해 주지 않는다. 실제로는 상위 6청크 중 절반쯤이
    갈리는데도 답이 안 바뀌었고, 그래야 "결정적인 청크가 양쪽에 다 있다" 는
    해석이 성립한다.
    """
    import json
    import statistics as st
    from pathlib import Path

    d = json.loads((Path(__file__).resolve().parent.parent
                    / "eval/results_rewrite_overlap.json")
                   .read_text(encoding="utf-8"))
    n = d["generate_top_n"]
    same = [r["top_n_same"] for r in d["rows"]]

    assert len(same) >= 20
    assert st.median(same) <= n * 0.6, (
        f"재작성 전후 문맥이 거의 같다(중앙값 {st.median(same)}/{n}) — "
        f"그러면 융합의 0문항은 의미가 없다")
    assert not any(x == n for x in same), "전후가 완전히 같은 문항이 있다"
    keeps = st.mean([r["merged_keeps_before"] for r in d["rows"]])
    assert keeps > st.median(same), (
        "융합이 원래 문맥을 재검색보다 더 많이 들고 있어야 "
        "'문맥을 지켰는데도 답이 같다' 가 성립한다")


def test_dots_that_are_not_prose_are_left_alone():
    """가운뎃점을 글에서 걷어낼 때 **기능하는 자리**는 남겨 둬야 한다.

    2026-12-28 에 README 와 주석의 가운뎃점을 쉼표로 바꿨다. 아래 자리는
    바꾸지 않았다. 바꾸면 **측정 조건 자체가 바뀌기** 때문이다.

      - 모델에게 가는 글 (판정 스키마 설명, 프롬프트) — §27 의 262케이스
        측정이 이 문구 위에 있다
      - 평가셋 질문 템플릿 — 질문이 바뀌면 기록된 결과와 비교가 안 된다
      - 채점기 경계 정규식 — 가운뎃점이 "답 뒤에 올 수 있는 구두점" 목록에
        들어 있다(§7 의 한국어 경계 문제)
      - `eval/eval_set.json` 의 앵커, `eval/retrieval_set.json` 의 gold —
        코퍼스 본문과 대조하는 문자열이다
      - `eval/results_*.json`, `data/docs/` — 기록과 코퍼스

    이 게이트는 나중에 "아직 남은 가운뎃점" 으로 보고 지우는 것을 막는다.
    """
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    must_keep = {
        "src/graph.py": 4,       # AnswerableVerdict 설명 2곳 + 프롬프트 2곳
        "src/kg.py": 4,          # 트리플 추출 프롬프트
        "src/klue_re.py": 1,     # KLUE-RE 질문 템플릿
        "src/team.py": 1,        # 팀 합성 프롬프트
        "eval/evaluate.py": 1,   # 채점기 경계 정규식
    }
    for rel, n in must_keep.items():
        got = (root / rel).read_text(encoding="utf-8").count("·")
        assert got == n, (
            f"{rel} 의 가운뎃점이 {n}개에서 {got}개로 바뀌었다 — 이 자리는 "
            f"모델에게 가는 글이거나 매칭에 쓰이므로 글 정리 대상이 아니다")

    # 글 쪽은 반대로 하나도 없어야 한다
    for rel in ("README.md", "src/config.py", "tests/test_knobs.py"):
        t = (root / rel).read_text(encoding="utf-8")
        assert "·" not in t, f"{rel} 에 가운뎃점이 남아 있다"


def _load_140q_regression():
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    return json.loads((root / "eval" / "results_ab_grade_prompt_140q_temp0.json")
                      .read_text(encoding="utf-8"))


def test_judge_variants_tie_on_the_full_eval_set():
    """140문항에서도 판정 변형이 정답률을 안 바꾸는지 (§28).

    §27 은 "140문항에서도 answerable 은 잃기만 할 것" 이라고 적었다. 그건
    24문항 관측 위의 추론이었고 그 관측이 측정 산물이었다. 140문항을 실제로
    돌리니 두 변형이 같은 값이고 **틀린 문항 집합까지 같다.**

    어느 변형이 정답률에서 실제로 이긴다면 기본값을 다시 따져야 하므로,
    그때는 이 게이트가 먼저 터져야 한다.
    """
    s = _load_140q_regression()["summary"]

    assert s["n_questions"] == 140, s["n_questions"]
    accs = list(s["accuracy"].values())
    assert len(set(accs)) == 1, (
        f"140문항에서 조건별 정답률이 갈렸다: {s['accuracy']} — §28 의 결론과 "
        f"기본값을 다시 따져야 한다")
    assert not s["rescued"] and not s["broken"], (
        f"구제 {s['rescued']} / 악화 {s['broken']} — 24문항에서는 2문항이 반대 "
        f"방향으로 상쇄됐지만 140문항에서는 뒤집힘 자체가 0이었다")

    for v in s["accuracy"]:
        assert "REWRITE_TEMPERATURE=0" in v, (
            f"조건 {v!r} 에 재작성 temperature 가 안 적혀 있다 — 무엇 위에서 "
            f"잰 숫자인지 사라진다(§28)")


def test_rewrite_temperature_zero_is_deterministic_on_the_full_set():
    """온도를 고정하면 140문항 규모에서도 흔들림이 없는지 (§28).

    §28 앞부분은 24문항에서 흔들림이 사라진 것까지만 봤다. 분모를 6배로
    늘려도(560회) 같은 조건 2회가 갈린 문항이 0개여야 한다. 흔들리기
    시작하면 이 저장소의 A/B 결론이 다시 측정 산물이 된다.
    """
    d = _load_140q_regression()

    for v, rows in d["conditions"].items():
        split = [r["question"] for r in rows if 0 < r["passed"] < r["of"]]
        assert not split, (
            f"{v}: 같은 조건 2회가 갈린 문항 {len(split)}개 {split[:3]} — "
            f"temperature 0 이 더 이상 결정적이지 않다")
        drifted = [r["question"] for r in rows
                   if len(set(r["answers"])) > 1]
        assert not drifted, (
            f"{v}: 회차별 답변이 다른 문항 {len(drifted)}개 {drifted[:3]} — "
            f"채점이 같아도 생성이 흔들리면 다음 A/B 가 오염된다")


def test_answerable_only_adds_insufficient_verdicts():
    """판정이 갈린 문항이 전부 한 방향인지 (§28).

    base 의 "부족" 판정이 answerable 의 진부분집합이라는 것이 판정기 단독
    수치(미탐 44.2% → 22.4%, 오탐 4.3% → 18.3%)가 종단 경로에서 나타나는
    모양이다. base 만 재작성하는 문항이 생기면 그 해석이 깨진다.
    """
    d = _load_140q_regression()
    base, ans = (d["conditions"][v] for v in d["summary"]["values"])

    base_only = [x["question"] for x, y in zip(base, ans)
                 if x["rewrote"] > y["rewrote"]]
    assert not base_only, (
        f"base 만 재작성한 문항 {len(base_only)}개 {base_only[:3]} — "
        f"'answerable 은 조이기만 한다' 가 더 이상 성립하지 않는다")

    bw = {x["question"] for x in base if x["rewrote"]}
    aw = {y["question"] for y in ans if y["rewrote"]}
    assert bw < aw, f"base 재작성 {len(bw)}문항이 answerable {len(aw)}문항의 " \
                    f"진부분집합이 아니다"


def test_the_140q_regression_is_pinned_to_the_corpus_it_was_measured_on():
    """이 실행을 다른 코퍼스의 기록과 비교하지 못하게 막는다 (§28).

    측정 도중 다른 세션이 코퍼스를 재인제스트했다(`db8b5ae0` → `395b9c49`).
    내 프로세스는 `_load_indexes()` 가 전역에 한 번만 적재하므로 예열 때
    올린 쪽을 끝까지 썼고, 그 증거가 **재작성 24문항** 이다 — `db8b5ae0`
    기록과 같고 `395b9c49` 기록(23문항)과 다르다.

    지문을 안 박아 두면 나중에 다른 코퍼스의 125/140 과 나란히 놓고 "같다"
    고 읽게 된다. 이 저장소는 사라진 코퍼스의 숫자를 공개한 적이 있다(§26).
    """
    import json
    from pathlib import Path

    d = _load_140q_regression()
    root = Path(__file__).resolve().parent.parent
    base_rows = d["conditions"][d["summary"]["values"][0]]

    fp = d["env"]["index_chunks_md5"]
    record = json.loads(
        (root / "eval" / f"results_140q_9b_corpus_{fp[:8]}_run1.json")
        .read_text(encoding="utf-8"))
    assert record["env"]["index_chunks_md5"] == fp, (
        f"기준선 기록의 지문이 {fp} 가 아니다 — 비교 대상이 다른 코퍼스다")

    mine_fail = {x["question"] for x in base_rows if x["passed"] == 0}
    rec_fail = {c["question"] for c in record["cases"] if not c["pass"]}
    assert mine_fail == rec_fail, (
        f"base, 온도 0 의 실패 문항이 기록과 다르다 "
        f"(차집합 {len(mine_fail ^ rec_fail)}문항) — 온도 0.3 에서 잰 기록과 "
        f"같다는 것이 '재작성 온도는 이 평가셋을 안 움직인다' 의 근거다")

    mine_rw = {x["question"] for x in base_rows if x["rewrote"]}
    rec_rw = {c["question"] for c in record["cases"] if c["rewrites"] > 0}
    assert mine_rw == rec_rw, (
        f"base, 온도 0 의 재작성 문항이 기록과 다르다 "
        f"(차집합 {len(mine_rw ^ rec_rw)}문항)")


def _load_depth_probe():
    import json
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent
    return json.loads((root / "eval" / "results_coverage_depth.json")
                      .read_text(encoding="utf-8"))


def _load_fusion_sweep():
    import json
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent
    return json.loads((root / "eval" / "results_fusion.json")
                      .read_text(encoding="utf-8"))


def test_depth_probe_reproduces_the_published_coverage():
    """깊이 탐침의 대조 패스가 공개된 satisfied@6 을 재현하는가 (§29).

    탐침은 `hybrid_search()` 를 TOP_K 를 바꿔 가며 부른다. 그 조작이
    현행 경로까지 건드렸으면 아래 깊이, 컷오프 수치는 전부 무의미하다.
    그래서 탐침은 컷오프를 원래 값으로 되돌린 패스를 하나 더 돌리고,
    이 게이트가 그 값을 `results_coverage.json` 의 기록과 맞춘다.

    계측기를 먼저 고정하라는 이 저장소의 수칙(§23)이 여기서는
    "대조 패스를 결과 파일에 남겨라" 로 나타난다.
    """
    import json
    from pathlib import Path

    d = _load_depth_probe()
    root = Path(__file__).resolve().parent.parent
    published = json.loads((root / "eval" / "results_coverage.json")
                           .read_text(encoding="utf-8"))

    assert d["control"]["k"] == d["params"]["cutoff"]
    assert round(d["control"]["satisfied_pct"]) == \
        published["overall"]["@6"]["satisfied"], (
        f"대조 패스 {d['control']['satisfied_pct']}% 가 공개된 "
        f"{published['overall']['@6']['satisfied']}% 와 다르다 — "
        f"TOP_K 를 바꾸는 조작이 현행 경로를 오염시켰다는 뜻이고, "
        f"깊이 곡선과 컷오프 표를 쓸 수 없다")
    assert d["control"]["satisfied_n"] + len(
        [r for r in d["cases"] if r["ctrl_rank"] > d["params"]["cutoff"]]
    ) == d["params"]["n_cases"]


def _load_cutoff_ab():
    """컷오프 A/B 기록 — 대조 조건이 현행 설정의 140문항 실행이다."""
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    return json.loads((root / "eval" / "results_ab_cutoff_140q.json")
                      .read_text(encoding="utf-8"))


def test_retrieval_branch_ceiling_is_five_questions():
    """검색 쪽 갈래의 상한이 몇 문항인지 (§29).

    §27 은 "satisfied@6 95% 라 여지가 작음" 이라고만 적었다. 몇 문항인지,
    그 문항들이 종단에서 실제로 틀리는지는 안 적혀 있었다. 조인해 보니
    **근거를 못 올린 5문항은 5문항 전부 종단에서 틀리고**(satisfied@6 이
    실패를 100% 예측한다), 반대로 틀린 14문항 중 8문항은 근거가 멀쩡히
    올라와 있다 — 그 8문항은 검색을 아무리 고쳐도 안 고쳐진다.

    이 비율이 바뀌면 README 의 "상한 5문항, 3.6%p" 가 틀린 값이 된다.

    처음 쟀을 때는 6문항이었는데 그중 하나가 **검색 실패가 아니라 라벨
    결함** 이었다. 두 사실을 다 담은 청크(resume.md 의 기능 확장 줄)가
    1위에 올라와 있는데 gold 앵커가 엉뚱한 청크를 가리켰다. 앵커를 고치자
    5가 됐다 — 이 게이트의 앞 판은 그걸 물라고 6으로 박아 둔 것이었다.

    두 기록은 같은 코퍼스다. 앞 판은 깊이 탐침(395b9c49)과 종단
    기록(db8b5ae0)의 지문이 달라 "실패 문항이 두 코퍼스에서 같다" 를
    근거로 조인했는데, 지금은 컷오프 A/B 의 대조 조건이 탐침과 같은
    코퍼스의 140문항 기록이라 조인이 필요 없다. 지문이 어긋나면 터진다.
    """
    d = _load_depth_probe()
    ab = _load_cutoff_ab()

    assert d["env"]["index_chunks_md5"] == ab["env"]["index_chunks_md5"], (
        f"깊이 탐침({d['env']['index_chunks_md5'][:8]})과 종단 기록"
        f"({ab['env']['index_chunks_md5'][:8]})의 코퍼스가 다르다 — "
        f"두 기록을 조인한 상한 계산이 무효다")

    cut = d["params"]["cutoff"]
    base_rows = ab["conditions"][ab["summary"]["values"][0]]
    fail = {r["question"] for r in base_rows if r["passed"] == 0}
    blocked = {r["question"] for r in d["cases"] if r["ctrl_rank"] > cut}
    covered = {r["question"] for r in d["cases"] if r["ctrl_rank"] <= cut}

    assert len(blocked) == 5, f"근거를 못 올린 문항이 {len(blocked)}개다 (5 아님)"
    assert blocked <= fail, (
        f"근거를 못 올리고도 종단에서 통과한 문항 {sorted(blocked - fail)} — "
        f"'satisfied@6 실패가 종단 실패를 100% 예측한다' 가 깨졌다")
    assert len(fail & covered) == 8, (
        f"근거는 올라왔는데 틀린 문항이 {len(fail & covered)}개다 (8 아님) — "
        f"검색으로 못 고치는 몫의 크기가 바뀌었다")


def test_cutoff_gains_cost_nothing_on_the_retrieval_metric():
    """컷오프를 올리면 구제만 있고 망가짐이 없는가 (§29).

    README 는 "TOP_K=20 에서 119/121, 망가진 문항 0" 이라고 적는다.
    검색 지표에서 손해가 없다는 뜻이고, 그래서 이 갈래의 비용이 검색이
    아니라 **문맥 예산** 이라는 결론으로 이어진다. 망가짐이 생기면 그
    결론의 전제가 바뀐다.
    """
    d = _load_depth_probe()
    cuts = d["cutoffs"]
    assert cuts, "컷오프 표가 비었다 — --cutoffs 없이 돌린 기록이다"

    prev = d["control"]["satisfied_n"]
    for k in sorted(cuts, key=int):
        row = cuts[k]
        assert not row["broken"], (
            f"컷오프 {k} 에서 망가진 문항 {row['broken']} — "
            f"'검색 지표에서는 손해가 없다' 가 깨졌다")
        assert row["satisfied_n"] >= prev, (
            f"컷오프 {k} 에서 커버리지가 {prev} → {row['satisfied_n']} 로 "
            f"내려갔다 — 단조가 아니면 '올릴수록 좋아진다' 를 못 쓴다")
        prev = row["satisfied_n"]
    assert cuts["20"]["satisfied_n"] - d["control"]["satisfied_n"] == 4


def test_the_fusion_rule_is_not_what_blocks_those_six():
    """RRF_K 를 1~1000 으로 흔들어도 같은 115문항인가 (§29).

    §'RRF_K 스윕' 은 KLUE-RE 120문항에서 **recall@k** 로 재고 "K=5~200
    평평" 이라고 적었다. recall@k 는 앵커를 하나라도 맞히면 성공이라
    앵커가 둘 이상 모여야 답이 되는 문항의 실패를 못 본다 —
    `eval_coverage.py` 가 따로 쓰여진 이유다. 그 결함을 보는 지표
    (satisfied@6) 위에서 다시 재니 평평한 정도가 아니라 **문항 집합까지
    동일** 했다.

    이게 "융합을 손봐도 소용없다" 의 근거이므로, 한 값이라도 다른
    문항을 내면 README 의 결론을 다시 써야 한다.
    """
    d = _load_fusion_sweep()
    s = d["summary"]
    rrf = {k: v for k, v in s.items() if k.startswith("rrf@")}
    assert len(rrf) >= 5, f"RRF_K 값이 {len(rrf)}개뿐이다"

    ns = {v["satisfied_n"] for v in rrf.values()}
    assert len(ns) == 1, f"RRF_K 값마다 satisfied 가 다르다: {sorted(ns)}"
    for name, v in rrf.items():
        assert not v["rescued"] and not v["broken"], (
            f"{name} 이 현행과 다른 문항 집합을 낸다 "
            f"(구제 {v['rescued']}, 망가짐 {v['broken']}) — "
            f"'융합 상수는 이 코퍼스에서 작동하지 않는다' 가 깨졌다")

    # 대조군 — 융합이 각 검색기 단독보다 나은가. 이게 아니면 융합을
    # 고치고 말고를 따질 일이 아니라 융합을 걷어낼 일이다.
    hybrid = s["rrf@60"]["satisfied_n"]
    assert hybrid > s["벡터 단독"]["satisfied_n"] > s["BM25 단독"]["satisfied_n"], (
        f"융합 {hybrid} / 벡터 {s['벡터 단독']['satisfied_n']} / "
        f"BM25 {s['BM25 단독']['satisfied_n']} — 융합이 단독을 못 이긴다")
    assert hybrid > d["random_baseline_satisfied_pct"]


def test_the_fusion_sweep_recomputation_matched_production():
    """오프라인 재계산이 프로덕션 경로와 같았다는 확인이 기록에 남는가 (§29).

    융합 비교는 검색을 한 번만 돌리고 융합만 다시 계산한다. 그 재계산이
    `hybrid_search()` 와 어긋나면 표 전체가 무의미하므로, 스윕은 문항마다
    rrf@60 재계산을 프로덕션 출력과 대조하고 하나라도 어긋나면 중단한다.
    기록에 그 사실이 남아 있어야 나중에 이 표를 믿을 수 있다.
    """
    d = _load_fusion_sweep()
    assert "instrument_check" in d["params"]
    assert d["params"]["n_cases"] == len(d["cases"])
    names = set(d["summary"])
    assert "rrf@60" in names and "번갈아" in names, (
        f"대안 융합이 빠졌다: {sorted(names)}")
    # 완전히 다른 규칙(번갈아 뽑기)이 같은 집합을 낸다는 것이
    # "융합 규칙이 구속조건이 아니다" 의 가장 강한 형태다
    assert not d["summary"]["번갈아"]["rescued"]
    assert not d["summary"]["번갈아"]["broken"]


def _eval_set_and_corpus():
    import json
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent
    cases = json.loads((root / "eval" / "eval_set.json")
                       .read_text(encoding="utf-8"))
    chunks = [json.loads(line)["page_content"]
              for line in (root / "data" / "chunks.jsonl")
              .read_text(encoding="utf-8").splitlines() if line.strip()]
    return cases, chunks


def test_no_pattern_matches_with_a_digit_on_its_left():
    """숫자 패턴이 더 긴 숫자의 꼬리에 걸리지 않는가 (§29).

    `11\\s*개` 가 "511개" 에, `3\\.09` 가 "2023.09" 에 걸리는 유형이다.
    §10 에서 `50\\s*ms` 가 "250ms" 에 걸리는 것을 5건 막았는데, 그때는
    손으로 찾았고 다시 들어오는 것을 막는 장치가 없었다. 감사를 돌려 보니
    7문항에 9건이 쌓여 있었다 — 전부 **그 실행에서는** 올바른 값에
    걸려서 정답률을 부풀리지는 않았지만, 다음 실행에서 오답을 통과시킬
    자리였다.

    오른쪽 인접은 막지 않는다. 소수 반올림 허용(`0[.]27` 로 0.2739 를
    받음)이나 긴 번호의 접두 일치(`102538225` 로 1025382250000 을 받음)로
    의도된 것이라, 같이 막으면 멀쩡한 패턴을 못 쓴다.
    """
    import re

    cases, chunks = _eval_set_and_corpus()
    bad = []
    for case in cases:
        for p in case.get("answer_patterns") or []:
            if not re.search(r"\d{2,}", p):
                continue
            for t in chunks:
                for m in re.finditer(p, t):
                    if m.start() and t[m.start() - 1].isdigit():
                        bad.append((case["question"][:40], p,
                                    t[max(0, m.start() - 14):m.end() + 6]))
                        break
                if bad and bad[-1][1] == p:
                    break
    assert not bad, (
        "더 긴 숫자 안에서도 매치되는 패턴 "
        + "; ".join(f"{q}: {p!r} …{s}…" for q, p, s in bad[:4])
        + " — 경계를 붙이지 않으면 오답이 통과한다. "
          "eval/audit_patterns.py 가 후보를 찍어 준다")


def test_refusal_cases_do_not_carry_patterns_the_scorer_never_reads():
    """거부 문항에 죽은 라벨이 다시 들어오지 않는가 (§29).

    `is_pass` 는 `expect_refusal` 에서 먼저 돌아가 `answer_patterns` 를
    읽지 않는다. 거기에 거부 문구("찾을 수 없")를 적어 두면 두 가지가
    동시에 일어난다 — 채점에는 아무 영향이 없고, `audit_patterns.py` 의
    누출 검사(코퍼스에 답이 생겼는지 보는 검사)가 그 문구를 코퍼스에서
    찾다가 당연히 못 찾고 **영원히 통과** 한다. 검사가 있는 척하면서
    아무것도 안 보는 상태다. 4문항에서 그랬다.
    """
    import re

    cases, _ = _eval_set_and_corpus()
    phrase = re.compile(r"찾을 수 없|정보가 없|포함되어 있지 않|"
                        r"확인할 수 없|없습니다")
    dead = [c["question"][:44] for c in cases
            if c.get("expect_refusal") and (c.get("answer_patterns") or [])
            and all(phrase.search(p) for p in c["answer_patterns"])]
    assert not dead, (
        f"거부 문항 {len(dead)}개가 채점기가 읽지 않는 거부 문구를 "
        f"answer_patterns 에 들고 있다: {dead} — 누출 검사가 무력화된다")

    # expected_keywords 쪽에도 같은 일이 있었다 — 원래 일반 문항이던 것을
    # expect_refusal 로 바꾸면서 옛 정답 라벨('24')을 두고 간 자리다.
    # 채점기는 안 읽고, 누출 검사로 쓰자니 '24' 가 "24000 Hz" 에도 걸린다.
    stale = [c["question"][:44] for c in cases
             if c.get("expect_refusal") and c.get("expected_keywords")]
    assert not stale, (
        f"거부 문항 {len(stale)}개가 옛 정답 라벨을 expected_keywords 에 "
        f"들고 있다: {stale} — 채점기가 읽지 않는 라벨이다")


def test_the_two_corrected_labels_now_accept_the_recorded_answers():
    """고친 라벨 둘이 실제 기록된 답변을 받는가 (§29).

    둘 다 **정답을 오답으로 세고 있던** 자리다:

      기능 확장   패턴이 `음성\\s*복제|ICL` 만 받았는데 코퍼스는
                 "화자 목소리를 복제하는 기능", 모델은 "목소리 톤과 억양을
                 실시간 복제 (In-Context Learning)" 라고 적는다. 코퍼스도
                 정답도 쓰지 않는 표기를 요구하고 있었다
      TTFB 개선   패턴이 `2292`, `334` 를 요구했는데 코퍼스는 "비교 기준
                 TTFB 1,943ms → 985ms (49% 단축). 아래 로그의 2,292ms →
                 334ms" 로 두 기준을 구분해 적어 둔다. 모델은 코퍼스가
                 비교 기준이라고 명시한 쪽을 답했다. 같은 평가셋의
                 "몇 배 빨라졌나" 문항은 `49\\s*%` 를 정답으로 받고 있어
                 내부적으로도 어긋나 있었다

    기록된 답변으로 고정해 둬야, 나중에 패턴을 다시 좁혔을 때 바로 문다.
    """
    import json
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(root / "src"))
    sys.path.insert(0, str(root / "eval"))
    from evaluate import is_pass

    cases, _ = _eval_set_and_corpus()
    byq = {c["question"]: c for c in cases}
    rec = json.loads(
        (root / "eval" / "results_140q_9b_corpus_db8b5ae0_run1.json")
        .read_text(encoding="utf-8"))
    rows = {c["question"]: c for c in rec["cases"]}

    for q in ("TTS 프로젝트의 기능 확장으로 구현한 기능들을 알려주세요.",
              "TTS 프로젝트에서 TTFB를 얼마나 개선했나요?"):
        assert is_pass(rows[q]["answer"], byq[q]), (
            f"{q[:30]} 의 기록된 답변이 다시 떨궈진다 — 패턴을 좁혔다면 "
            f"그 답변이 왜 오답인지 README 에 적을 것")
        assert not rows[q]["pass"], (
            f"{q[:30]} 가 기록 시점에는 통과로 적혀 있다 — 이 게이트의 "
            f"전제(당시 오답으로 세고 있었다)가 사라졌다")


def test_the_trap_question_still_rejects_the_wrong_answer():
    """덫 문항을 고치다 오답을 통과시키지 않았는가 (§29).

    `3저자` 에 공백 허용(`3\\s*저자`)을 붙였더니 **오답이 통과했다.**
    모델은 "제 2 저자로 참여한 논문은 1 편입니다" 라고 틀리게 단언하고
    근거로 3저자 논문을 댔는데, 그 인용문의 "3 저자" 가 패턴에 걸렸다.
    부분문자열 채점기는 "주장"과 "인용"을 구분하지 못한다.

    그래서 긍정형으로 좁혔다 — 이 덫의 정답은 **없다고 말하는 것** 이다.
    고치려다 반대 방향으로 깨뜨린 자리라 게이트로 남긴다.
    """
    import json
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(root / "src"))
    sys.path.insert(0, str(root / "eval"))
    from evaluate import is_pass

    cases, _ = _eval_set_and_corpus()
    byq = {c["question"]: c for c in cases}
    q = "제2저자로 참여한 논문은 몇 편인가요?"
    rec = json.loads(
        (root / "eval" / "results_140q_9b_corpus_db8b5ae0_run1.json")
        .read_text(encoding="utf-8"))
    ans = next(c["answer"] for c in rec["cases"] if c["question"] == q)

    assert "1 편입니다" in ans or "1편입니다" in ans, \
        "기록된 답변이 더 이상 '1편' 이라고 단언하지 않는다 — 이 게이트의 전제가 바뀌었다"
    assert not is_pass(ans, byq[q]), (
        f"덫 문항의 오답이 통과한다. 패턴 {byq[q]['answer_patterns']!r} 이 "
        f"답변의 주장이 아니라 근거 인용에 걸린 것인지 확인할 것")


def test_structured_output_caches_key_on_every_knob_they_read():
    """grade, verify 의 구조화 출력 래퍼가 NUM_CTX 변경을 반영하는가.

    `get_llm()` 의 캐시 키에는 NUM_CTX 가 들어 있지만, 그 위를 덮는
    `_structured_grade_cache` / `_structured_verify_cache` 가 먼저 맞으면
    `get_llm()` 은 호출조차 되지 않는다. 그래서 NUM_CTX 를 바꿔 A/B 하면
    두 번째 조건이 첫 조건의 래퍼를 그대로 써서 **증상 없이 효과만 0으로**
    나온다. §29 에서 컷오프 A/B 가 NUM_CTX 를 손잡이로 쓰므로 실제로 물
    수 있는 자리였다. 같은 저장소에서 판정 변형 캐시로 한 번 겪은 버그다.
    """
    import config
    import graph

    before = (config.NUM_CTX, config.LLM_REASONING)
    try:
        graph._structured_grade_cache.clear()
        graph._structured_verify_cache.clear()
        config.NUM_CTX = 4096
        g1, v1 = graph._structured_grade_llm(), graph._structured_verify_llm()
        config.NUM_CTX = 8192
        g2, v2 = graph._structured_grade_llm(), graph._structured_verify_llm()
        assert g1 is not g2, (
            "NUM_CTX 를 바꿨는데 grade 가 같은 래퍼를 돌려줬다 — "
            "NUM_CTX 를 손잡이로 쓰는 A/B 가 조용히 무효가 된다")
        assert v1 is not v2, (
            "NUM_CTX 를 바꿨는데 verify 가 같은 래퍼를 돌려줬다")

        # HyDE 는 결과 캐시라 래퍼보다 티가 안 나지만 검색 앞단이어서
        # 새면 영향이 전 노드로 간다. 사고 모드를 바꾸면 키가 갈려야 한다.
        graph._hyde_cache.clear()
        graph._hyde_cache[(config.LLM_MODEL, config.LLM_REASONING, "q")] = "x"
        config.LLM_REASONING = not config.LLM_REASONING
        assert (config.LLM_MODEL, config.LLM_REASONING,
                "q") not in graph._hyde_cache, (
            "LLM_REASONING 을 바꿨는데 HyDE 캐시가 그대로 맞는다 — "
            "사고 모드 A/B 에서 첫 조건의 가상 문서가 두 번째로 샌다")
    finally:
        config.NUM_CTX, config.LLM_REASONING = before
        graph._structured_grade_cache.clear()
        graph._structured_verify_cache.clear()
        graph._hyde_cache.clear()   # 가짜 항목을 다른 테스트로 흘리지 않는다


def test_the_cutoff_gain_does_not_survive_end_to_end():
    """검색 지표가 오른 설정이 종단에서는 더 나빴는가 (§29).

    컷오프를 올리면 검색 지표는 **망가짐 0 으로** 오른다(satisfied@6
    95.9% → 97.5%, 구제 2). 그 이득이 종단으로 넘어오는지가 이 갈래의
    채택 여부를 정하는 유일한 질문이고, 답은 아니오였다 — 구제 3문항을
    받는 대신 9문항이 망가져 정답률이 90.0% → 85.7% 로 내려갔다.

    README §29 의 미채택 결론이 이 숫자 위에 서 있다. 뒤집히면(종단에서도
    이득이면) 결론을 바꿔야 하므로 여기서 물게 한다. 같은 저장소가 Kiwi,
    HyDE 에서 이미 두 번 본 모양 — 검색 지표의 이득은 종단으로 안 넘어온다.
    """
    ab = _load_cutoff_ab()
    ctrl_name, treat_name = ab["summary"]["values"][:2]
    ctrl = ab["conditions"][ctrl_name]
    treat = ab["conditions"][treat_name]

    assert "GENERATE_TOP_N=6" in ctrl_name and "GENERATE_TOP_N=9" in treat_name, (
        f"조건 순서가 바뀌었다: {ctrl_name!r} / {treat_name!r}")

    by_q = {r["question"]: r["passed"] for r in ctrl}
    rescued = [r["question"] for r in treat
               if r["passed"] and not by_q.get(r["question"])]
    broken = [r["question"] for r in treat
              if not r["passed"] and by_q.get(r["question"])]

    assert sum(r["passed"] for r in treat) < sum(r["passed"] for r in ctrl), (
        "컷오프를 올린 조건이 종단에서 더 좋거나 같다 — §29 의 미채택 "
        "결론('검색 지표의 이득이 종단에서 뒤집힌다')을 다시 써야 한다")
    assert len(broken) > len(rescued), (
        f"망가진 문항({len(broken)})이 구제({len(rescued)})보다 많지 않다")


def test_ab_records_store_full_answers_so_they_can_be_rescored():
    """A/B 기록을 현행 채점기로 다시 채점하면 기록과 일치하는가 (§29).

    `ab_grade_prompt.py` 는 답변을 200자로 **잘라서** 저장하고 있었다.
    그러면 라벨을 고친 뒤 재채점할 때 패턴이 맞는 자리가 잘린 뒤쪽에 있는
    문항이 까닭 없이 실패로 뒤집힌다 — 실제로 26문항 기록에서 9문항이
    잘렸고 1문항이 거짓으로 뒤집혔다. 다른 결과 파일은 원래부터 전문을
    담는데 이 스크립트만 잘랐다.

    자름이 돌아오거나 라벨이 기록과 어긋나면 여기서 터진다.
    """
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    sys.path[:0] = [str(root / "src"), str(root / "eval")]
    from evaluate import is_pass

    cases, _ = _eval_set_and_corpus()
    spec = {c["question"]: c for c in cases}
    ab = _load_cutoff_ab()

    mismatch = []
    for name, rows in ab["conditions"].items():
        for r in rows:
            answer = r["answers"][0]
            assert len(answer) != 200, (
                f"답변이 정확히 200자다 — 자름이 돌아왔을 수 있다: "
                f"{r['question'][:40]}")
            if bool(is_pass(answer, spec[r["question"]])) != bool(r["passed"]):
                mismatch.append((name.split(",")[1], r["question"][:40]))
    assert not mismatch, (
        f"현행 채점기가 기록과 다른 판정을 내는 문항 {len(mismatch)}개: "
        f"{mismatch[:4]} — 라벨이 기록 이후 바뀌었거나 답변이 잘렸다")
