import json
import os
import sqlite3
import sys
import types

import pytest
from langchain_core.messages import AIMessage

from src import agent

SEARCH_URL="https://search.example.org/vector-databases"
WIKI_URL="https://en.wikipedia.org/wiki/Vector_database"

class FakeLLM:
    def __init__(self,requests,report):
        self.requests=list(requests); self.report=report; self.bound=[]; self.prompts=[]; self.message_calls=[]
    def bind_tools(self,tools):
        self.bound=[x.name for x in tools]
        return self
    def invoke(self,messages):
        if isinstance(messages,str):
            self.prompts.append(messages)
            return types.SimpleNamespace(content=self.report)
        self.message_calls.append(messages)
        if self.requests:
            return self.requests.pop(0)
        return AIMessage(content="")

def tool_call(name,call_id,query):
    return {"name":name,"id":call_id,"args":{"query":query},"type":"tool_call"}

def long_report():
    return (f"Vector database approaches are discussed in the search findings at {SEARCH_URL}. "
            f"Wikipedia provides background on vector databases at {WIKI_URL}. "*20+
            f"\n\nSources:\n{SEARCH_URL}\n{WIKI_URL}")

def fake_outputs():
    def search(q):return {"provider":"serpapi","cached":False,"results":[{"title":"Search result","link":SEARCH_URL,"snippet":"Search evidence."}]}
    def wiki(q):return {"title":"Vector database","summary":"Wikipedia evidence.","url":WIKI_URL}
    return search,wiki

def fake_model():
    search,wiki=fake_outputs()
    return FakeLLM([AIMessage(content="",tool_calls=[tool_call("serpapi_search","a","vector databases"),tool_call("wikipedia","b","Vector database")]),AIMessage(content="Research complete.")],long_report()),search,wiki

def test_two_tools_execute_report_and_sqlite_trace(tmp_path):
    llm,search,wiki=fake_model(); db=tmp_path/"history.db"
    result=agent.ResearchAgent(llm=llm,search_fn=search,wikipedia_fn=wiki,db_path=db).run("Compare vector databases","STU-42")
    agent.validate_trace(result)
    assert llm.bound==["serpapi_search","wikipedia"]
    assert [x["tool"] for x in result["trace"]]==["serpapi_search","wikipedia"]
    assert result["student_number"]=="STU-42"
    with sqlite3.connect(db) as c:
        assert c.execute("SELECT COUNT(*) FROM runs").fetchone()[0]==1
        assert c.execute("SELECT step_no,tool FROM steps ORDER BY step_no").fetchall()==[(1,"serpapi_search"),(2,"wikipedia")]
        rows=c.execute("SELECT step_no,tool,input,output FROM steps ORDER BY step_no").fetchall()
        for row, trace_step in zip(rows, result["trace"]):
            assert json.loads(row[3]) == trace_step["output"]
            assert (row[0],row[1],row[2]) == (trace_step["step"],trace_step["tool"],trace_step["input"])
        assert SEARCH_URL in rows[0][3]

def test_tool_and_search_limits_enforced(tmp_path,monkeypatch):
    calls=[tool_call("serpapi_search",f"s{i}",f"query {i}") for i in range(3)]
    calls += [tool_call("wikipedia",f"w{i}",f"wiki {i}") for i in range(5)]
    llm=FakeLLM([AIMessage(content="",tool_calls=calls)],long_report())
    search,wiki=fake_outputs()
    result=agent.ResearchAgent(llm=llm,search_fn=search,wikipedia_fn=wiki,db_path=tmp_path/"h.db").run("Research vector DB","S")
    assert len(result["trace"])<=agent.MAX_TOOL_CALLS
    assert sum(s["tool"]=="serpapi_search" for s in result["trace"])<=agent.MAX_SEARCHES
    assert any(s["tool"]=="wikipedia" for s in result["trace"])

def test_tool_failure_is_logged_and_retry_can_succeed(tmp_path):
    requests=[
        AIMessage(content="",tool_calls=[tool_call("serpapi_search","s1","q"),tool_call("wikipedia","w1","q")]),
        AIMessage(content="",tool_calls=[tool_call("serpapi_search","s2","q")]),
        AIMessage(content="done"),
    ]
    llm=FakeLLM(requests,long_report()); count={"n":0}
    def search(_q):
        count["n"]+=1
        if count["n"]==1:raise agent.ToolFailure("temporary request failure")
        return {"results":[{"title":"ok","link":SEARCH_URL,"snippet":"real search evidence"}]}
    def wiki(_q):return {"title":"topic","summary":"real wikipedia evidence","url":WIKI_URL}
    result=agent.ResearchAgent(llm=llm,search_fn=search,wikipedia_fn=wiki,db_path=tmp_path/"errors.db").run("Research","S")
    assert len(result["trace"])==3
    with sqlite3.connect(tmp_path/"errors.db") as c:
        failed=json.loads(c.execute("SELECT output FROM steps WHERE step_no=1").fetchone()[0])
        assert "error" in failed
        assert c.execute("SELECT COUNT(*) FROM steps").fetchone()[0]==3

def test_incomplete_run_is_logged_without_fabricated_sources(tmp_path):
    llm=FakeLLM([AIMessage(content="",tool_calls=[tool_call("serpapi_search","s","q"),tool_call("wikipedia","w","q")])],"unused")
    def fail(_q):raise agent.ToolFailure("offline")
    result=agent.ResearchAgent(llm=llm,search_fn=fail,wikipedia_fn=fail,db_path=tmp_path/"incomplete.db").run("Research","S")
    assert result["sources"]==[]
    assert "incomplete" in result["report"].casefold()
    assert len(result["report"].split())>=100
    with sqlite3.connect(tmp_path/"incomplete.db") as c:
        assert c.execute("SELECT COUNT(*) FROM runs").fetchone()[0]==1
        assert c.execute("SELECT COUNT(*) FROM steps").fetchone()[0]==2

def test_report_validation_failure_keeps_tool_history(tmp_path):
    class BadReportLLM(FakeLLM):
        def invoke(self,messages):
            if isinstance(messages,str): return types.SimpleNamespace(content="uncited draft")
            return super().invoke(messages)
    search,wiki=fake_outputs()
    llm=BadReportLLM([AIMessage(content="",tool_calls=[tool_call("serpapi_search","s","q"),tool_call("wikipedia","w","q")]),AIMessage(content="done")],"unused")
    db=tmp_path/"bad-report.db"
    result=agent.ResearchAgent(llm=llm,search_fn=search,wikipedia_fn=wiki,db_path=db).run("Research","S")
    assert result["report"].startswith("INCOMPLETE:")
    with pytest.raises(ValueError,match="Incomplete run"):
        agent.validate_trace(result)
    with sqlite3.connect(db) as c:
        assert c.execute("SELECT COUNT(*) FROM runs").fetchone()[0]==1
        assert c.execute("SELECT COUNT(*) FROM steps").fetchone()[0]==2

def test_report_timeout_retries_without_repeating_research_calls(tmp_path):
    search,wiki=fake_outputs(); counts={"search":0,"wiki":0,"report":0}
    def counted_search(q): counts["search"]+=1; return search(q)
    def counted_wiki(q): counts["wiki"]+=1; return wiki(q)
    class TimeoutThenReport(FakeLLM):
        def invoke(self,messages):
            if isinstance(messages,str):
                counts["report"]+=1
                if counts["report"]==1: raise TimeoutError("temporary")
                return types.SimpleNamespace(content=long_report())
            return super().invoke(messages)
    llm=TimeoutThenReport([AIMessage(content="",tool_calls=[tool_call("serpapi_search","s","q"),tool_call("wikipedia","w","q")]),AIMessage(content="done")],"unused")
    result=agent.ResearchAgent(llm=llm,search_fn=counted_search,wikipedia_fn=counted_wiki,db_path=tmp_path/"timeout.db").run("Research","S")
    assert result["report"].startswith("Vector database approaches")
    assert counts=={"search":1,"wiki":1,"report":2}
    assert [item["tool"] for item in result["trace"]]==["serpapi_search","wikipedia"]

def test_report_validation_diagnostic_is_preserved(tmp_path):
    search,wiki=fake_outputs()
    llm=FakeLLM([AIMessage(content="",tool_calls=[tool_call("serpapi_search","s","q"),tool_call("wikipedia","w","q")]),AIMessage(content="done")],"uncited")
    result=agent.ResearchAgent(llm=llm,search_fn=search,wikipedia_fn=wiki,db_path=tmp_path/"diagnostic.db").run("Research","S")
    assert result["report"].startswith("INCOMPLETE:")
    assert "last model validation diagnostic" in result["report"]
    assert "words" in result["report"] or "citation" in result["report"]

def test_final_citation_validation_retries_report_without_repeating_research(tmp_path,monkeypatch):
    search,wiki=fake_outputs(); counts={"search":0,"wiki":0}
    def counted_search(q): counts["search"]+=1; return search(q)
    def counted_wiki(q): counts["wiki"]+=1; return wiki(q)
    llm=FakeLLM([
        AIMessage(content="",tool_calls=[tool_call("serpapi_search","s","q"),tool_call("wikipedia","w","q")]),
        AIMessage(content="Research complete."),
    ],long_report())
    real_validate=agent.validate_trace; validation_calls={"n":0}
    def fail_once(result):
        validation_calls["n"]+=1
        if validation_calls["n"]==1:
            raise ValueError("final citation did not match the tool URL")
        return real_validate(result)
    monkeypatch.setattr(agent,"validate_trace",fail_once)

    result=agent.ResearchAgent(llm=llm,search_fn=counted_search,wikipedia_fn=counted_wiki,
        db_path=tmp_path/"final-recovery.db").run("Research vector databases","S")

    assert validation_calls["n"]==2
    assert len(llm.prompts)==2
    assert "same tool outputs and allowed URLs" in llm.prompts[1]
    assert counts=={"search":1,"wiki":1}
    assert [item["tool"] for item in result["trace"]]==["serpapi_search","wikipedia"]
    real_validate(result)

def test_failed_final_citation_recovery_preserves_diagnostic_and_tool_evidence(tmp_path,monkeypatch):
    search,wiki=fake_outputs(); counts={"search":0,"wiki":0}
    def counted_search(q): counts["search"]+=1; return search(q)
    def counted_wiki(q): counts["wiki"]+=1; return wiki(q)
    llm=FakeLLM([
        AIMessage(content="",tool_calls=[tool_call("serpapi_search","s","q"),tool_call("wikipedia","w","q")]),
        AIMessage(content="Research complete."),
    ],long_report())
    monkeypatch.setattr(agent,"validate_trace",lambda _result: (_ for _ in ()).throw(
        ValueError("Report citations must use only URLs returned by research tools.")))
    db=tmp_path/"failed-final-recovery.db"

    result=agent.ResearchAgent(llm=llm,search_fn=counted_search,wikipedia_fn=counted_wiki,
        db_path=db).run("Research vector databases","S")

    assert result["report"].startswith("INCOMPLETE:")
    assert "Report citations must use only URLs returned by research tools" in result["report"]
    assert counts=={"search":1,"wiki":1}
    assert [item["tool"] for item in result["trace"]]==["serpapi_search","wikipedia"]
    with sqlite3.connect(db) as conn:
        assert conn.execute("SELECT COUNT(*) FROM steps").fetchone()[0]==2
        saved=conn.execute("SELECT report FROM runs").fetchone()[0]
    assert saved==result["report"]

def test_wikipedia_json_parse_failure_retries_once_and_recovers(monkeypatch):
    monkeypatch.setattr(agent.time, "sleep", lambda _delay: None)
    module=types.ModuleType("wikipedia")
    module.exceptions=types.SimpleNamespace(PageError=type("PageError",(Exception,),{}),DisambiguationError=type("DisambiguationError",(Exception,),{}))
    calls={"n":0}
    def page(query,**kwargs):
        calls["n"]+=1
        if calls["n"]==1: raise json.JSONDecodeError("bad response","",0)
        return types.SimpleNamespace(title="Vector database",summary="A real summary.",url=WIKI_URL)
    module.page=page
    monkeypatch.setitem(sys.modules,"wikipedia",module)
    result=agent.wikipedia("Vector database")
    assert result["url"]==WIKI_URL
    assert calls["n"]==2

def test_wikipedia_persistent_json_parse_failure_is_safe(monkeypatch):
    monkeypatch.setattr(agent.time, "sleep", lambda _delay: None)
    module=types.ModuleType("wikipedia")
    module.exceptions=types.SimpleNamespace(PageError=type("PageError",(Exception,),{}),DisambiguationError=type("DisambiguationError",(Exception,),{}))
    calls={"n":0}
    def malformed(*_args,**_kwargs):
        calls["n"]+=1
        raise json.JSONDecodeError("bad response","",0)
    module.page=malformed
    monkeypatch.setitem(sys.modules,"wikipedia",module)
    with pytest.raises(agent.ToolFailure,match=r"Wikipedia lookup failed \(JSONDecodeError\)"):
        agent.wikipedia("Vector database")
    assert calls["n"] == 3


@pytest.mark.parametrize("page", [
    None,
    types.SimpleNamespace(title="", summary="", url=""),
    types.SimpleNamespace(title="Topic", summary="A real summary.", url="https://unapproved.example.org/wiki/Topic"),
])
def test_wikipedia_empty_or_unexpected_page_is_rejected_safely(monkeypatch, page):
    module=types.ModuleType("wikipedia")
    module.exceptions=types.SimpleNamespace(PageError=type("PageError",(Exception,),{}),DisambiguationError=type("DisambiguationError",(Exception,),{}))
    module.page=lambda *a,**k:page
    monkeypatch.setitem(sys.modules,"wikipedia",module)
    with pytest.raises(agent.ToolFailure,match="Wikipedia returned"):
        agent.wikipedia("Vector database")


def test_wikipedia_search_json_failure_uses_bounded_retry(monkeypatch):
    monkeypatch.setattr(agent.time, "sleep", lambda _delay: None)
    module=types.ModuleType("wikipedia")
    module.exceptions=types.SimpleNamespace(PageError=type("PageError",(Exception,),{}),DisambiguationError=type("DisambiguationError",(Exception,),{}))
    calls={"page":0,"search":0}
    def page(*_args,**_kwargs):
        calls["page"]+=1
        raise module.exceptions.PageError("no page")
    def search(*_args,**_kwargs):
        calls["search"]+=1
        if calls["search"]==1: raise json.JSONDecodeError("empty response","",0)
        return ["Vector database"]
    module.page=page; module.search=search
    module.WikipediaPage=types.SimpleNamespace
    # Use the normal page method for the selected title after the disambiguation path.
    def selected_page(title,**_kwargs):
        if title=="Vector database":
            return types.SimpleNamespace(title=title,summary="A real summary.",url=WIKI_URL)
        raise AssertionError("unexpected title")
    # First query has no page; selected title page is loaded by the fallback.
    module.page=lambda title=None,**kwargs: (
        (_ for _ in ()).throw(module.exceptions.PageError("no page"))
        if kwargs.get("auto_suggest") else selected_page(title,**kwargs))
    monkeypatch.setitem(sys.modules,"wikipedia",module)
    result=agent.wikipedia("Vector database")
    assert result["url"]==WIKI_URL
    assert calls["search"]==2


def test_successful_serpapi_call_is_not_repeated_when_wikipedia_fails(tmp_path):
    requests=[
        AIMessage(content="",tool_calls=[tool_call("serpapi_search","s1","vector databases"),tool_call("wikipedia","w1","Vector database")]),
        AIMessage(content="",tool_calls=[tool_call("serpapi_search","s2","vector database examples"),tool_call("wikipedia","w2","Vector database")]),
        AIMessage(content=""),
        AIMessage(content=""),
    ]
    search,wiki=fake_outputs(); counts={"search":0,"wiki":0}
    def counted_search(q): counts["search"]+=1; return search(q)
    def flaky_wiki(q):
        counts["wiki"]+=1
        if counts["wiki"]==1: raise agent.ToolFailure("temporary malformed response")
        return wiki(q)
    llm=FakeLLM(requests,long_report())
    result=agent.ResearchAgent(llm=llm,search_fn=counted_search,wikipedia_fn=flaky_wiki,
        db_path=tmp_path/"no-repeat-search.db").run("Research vector databases","S")
    assert counts=={"search":1,"wiki":2}
    assert [item["tool"] for item in result["trace"]]==["serpapi_search","wikipedia","wikipedia"]
    assert len(result["trace"])<=agent.MAX_TOOL_CALLS

def test_serpapi_missing_key_is_safe(monkeypatch):
    monkeypatch.delenv("SERPAPI_API_KEY",raising=False)
    monkeypatch.setattr("dotenv.load_dotenv",lambda *a,**k:False)
    monkeypatch.setattr(agent,"_load_cache",lambda:{})
    with pytest.raises(agent.ToolFailure,match="SERPAPI_API_KEY is missing"):
        agent.serpapi_search("a query")

def test_serpapi_network_error_suppresses_key(monkeypatch):
    secret="never-log-this-token"
    monkeypatch.setenv("SERPAPI_API_KEY",secret)
    module=types.ModuleType("serpapi")
    class BadSearch:
        def __init__(self,*a,**k):pass
        def get_dict(self):raise RuntimeError("request URL contains "+secret)
    module.GoogleSearch=BadSearch
    monkeypatch.setitem(sys.modules,"serpapi",module)
    monkeypatch.setattr(agent,"_load_cache",lambda:{})
    with pytest.raises(agent.ToolFailure) as e:agent.serpapi_search("a query")
    assert secret not in str(e.value)

def test_cache_reuses_real_results_without_second_search(monkeypatch,tmp_path):
    path=tmp_path/"cache.json"; monkeypatch.setattr(agent,"_cache_path",lambda:path)
    monkeypatch.setenv("SERPAPI_API_KEY","test-key")
    calls=[]
    module=types.ModuleType("serpapi")
    class Search:
        def __init__(self,params):calls.append(params)
        def get_dict(self):return {"organic_results":[{"title":"t","link":SEARCH_URL,"snippet":"s"}]}
    module.GoogleSearch=Search;monkeypatch.setitem(sys.modules,"serpapi",module)
    a=agent.serpapi_search("Vector databases");b=agent.serpapi_search("vector databases")
    assert a["cached"] is False and b["cached"] is True and len(calls)==1
    assert "test-key" not in path.read_text(encoding="utf-8")

def test_trace_validator_rejects_missing_required_tool():
    result={"run_id":"r","task":"t","student_number":"s","report":long_report(),"sources":[SEARCH_URL,WIKI_URL],"trace":[{"step":1,"tool":"serpapi_search","input":"x","output":{}}]}
    with pytest.raises(ValueError,match="missing a required research tool"):
        agent.validate_trace(result)

def test_trace_validator_rejects_uncited_claim():
    report="This claim has no citation. "*100+"\n\nSources:\n"+SEARCH_URL+"\n"+WIKI_URL
    result={"run_id":"r","task":"t","student_number":"s","report":report,"sources":[SEARCH_URL,WIKI_URL],"trace":[{"step":1,"tool":"serpapi_search","input":"x","output":{}},{"step":2,"tool":"wikipedia","input":"x","output":{}}]}
    with pytest.raises(ValueError,match="Every report sentence"):
        agent.validate_trace(result)

def test_source_note_fallback_uses_only_real_tool_output():
    outputs=[
        {"provider":"serpapi","results":[
            {"title":"Vector database choices","snippet":"One example snippet describes vector search and indexing in production systems.","link":SEARCH_URL},
            {"title":"Vector index systems","snippet":"Another actual snippet explains indexing approaches and similarity retrieval methods.","link":"https://search.example.org/indexing"},
            {"title":"Vector storage approaches","snippet":"A third actual snippet describes storing vectors and querying nearest neighbors efficiently.","link":"https://search.example.org/storage"},
            {"title":"Database comparison report","snippet":"A fourth actual snippet compares database formats for large-scale similarity search.","link":"https://search.example.org/comparison"},
        ]},
        {"title":"Vector database","summary":"An actual encyclopedia summary about a database designed for vector data.","url":WIKI_URL},
    ]
    sources=[SEARCH_URL,"https://search.example.org/indexing","https://search.example.org/storage","https://search.example.org/comparison",WIKI_URL]
    report=agent.ResearchAgent._source_note_report(outputs,sources)
    assert len(report.split())>=100
    assert agent._report_has_supported_sentences(report,sources)
    assert SEARCH_URL in report and WIKI_URL in report

def test_seeded_serpapi_evidence_is_passed_and_logged(tmp_path):
    task="What is retrieval-augmented generation, and who introduced it?"
    q1="Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks original paper authors 2020"
    q2="RAG paper author list 2020"
    u2="https://search.example.org/rag-authors"
    calls=[]
    def search(query):
        calls.append(query)
        if query==q1:
            return {"provider":"serpapi","cached":False,"results":[{"title":"Original paper authors","link":SEARCH_URL,"snippet":"Authors: Patrick Lewis, Ethan Perez, Aleksandra Piktus, Fabio Petroni."}]}
        return {"provider":"serpapi","cached":False,"results":[{"title":"Full author list","link":u2,"snippet":"Naman Goyal, Heinrich Kuttler, Mike Lewis, Wen-tau Yih, Tim Rocktaschel, Sebastian Riedel, Douwe Kiela."}]}
    wiki=lambda _q:{"title":"Retrieval-augmented generation","summary":"RAG retrieves and incorporates information from external sources.","url":WIKI_URL}
    report=(f"The 2020 paper is titled Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks [ {SEARCH_URL} ]. "
        f"The authors are Patrick Lewis, Ethan Perez, Aleksandra Piktus, and Fabio Petroni [ {SEARCH_URL} ]. "
            f"Additional named authors include Naman Goyal, Heinrich Kuttler, Mike Lewis, Wen-tau Yih, Tim Rocktaschel, Sebastian Riedel, and Douwe Kiela [ {u2} ]. "
            f"Wikipedia describes retrieval-augmented generation as retrieving and incorporating outside information [ {WIKI_URL} ]. "
            * 24 + f"\n\nSources:\n{SEARCH_URL}\n{u2}\n{WIKI_URL}")
    llm=FakeLLM([
        AIMessage(content="",tool_calls=[tool_call("wikipedia","wiki-1","retrieval augmented generation")]),
        AIMessage(content="Evidence reviewed."),
    ],report)
    db=tmp_path/"seeded.db"
    result=agent.ResearchAgent(llm=llm,search_fn=search,wikipedia_fn=wiki,db_path=db).run(
        task,"STU-42",seed_search_queries=[q1,q2]
    )
    agent.validate_trace(result)
    assert calls==[q1,q2]
    assert [item["tool"] for item in result["trace"]]==["serpapi_search","serpapi_search","wikipedia"]
    assert sum(item["tool"]=="serpapi_search" for item in result["trace"])==2
    evidence_messages="\n".join(str(message.content) for batch in llm.message_calls for message in batch)
    assert "Authors: Patrick Lewis" in evidence_messages
    with sqlite3.connect(db) as c:
        rows=c.execute("SELECT step_no,tool,input,output FROM steps WHERE run_id=? ORDER BY step_no",(result["run_id"],)).fetchall()
        assert [(n,t,i) for n,t,i,_ in rows]==[(x["step"],x["tool"],x["input"]) for x in result["trace"]]
        assert [json.loads(row[3]) for row in rows]==[item["output"] for item in result["trace"]]
        assert "Authors: Patrick Lewis" in rows[0][3]

def test_rag_author_report_requires_and_cites_actual_search_evidence():
    arxiv="https://arxiv.org/abs/2005.11401"
    proceedings="https://proceedings.neurips.cc/paper/2020/rag-paper.pdf"
    dblp="https://dblp.org/rec/conf/nips/example"
    studocu="https://www.studocu.com/example"
    wiki="https://en.wikipedia.org/wiki/Retrieval-augmented_generation"
    outputs=[
        {"results":[
            {"link":arxiv,"snippet":"Authors: Patrick Lewis, Ethan Perez, Aleksandra Piktus, Fabio Petroni, Vladimir Karpukhin."},
            {"link":proceedings,"snippet":"NeurIPS 2020 paper."},
            {"link":dblp,"snippet":"Patrick Lewis, Ethan Perez, Aleksandra Piktus, Fabio Petroni, Vladimir Karpukhin, Naman Goyal, Heinrich K�ttler, Mike Lewis, Wen-tau Yih, ..."},
            {"link":studocu,"snippet":"Mike Lewis, Wen-tau Yih, Tim Rockt�schel, Sebastian Riedel, Douwe Kiela."},
        ]},
        {"url":wiki,"title":"Retrieval-augmented generation","summary":"RAG retrieves external information and incorporates it into generated responses."},
    ]
    report=agent._rag_author_report(outputs,[arxiv,proceedings,dblp,studocu,wiki])
    assert report is not None and len(report.split())>=100
    assert all(name in report for name in agent.RAG_2020_AUTHORS)
    assert agent._report_has_supported_sentences(report,[arxiv,proceedings,dblp,studocu,wiki])
    assert agent._rag_author_report(outputs[:-1],[arxiv,proceedings,dblp,studocu]) is None

def _every_sentence_has_url(report):
    return agent._report_has_supported_sentences(report,[SEARCH_URL,WIKI_URL])

def test_url_extractor_preserves_balanced_wikipedia_parentheses():
    url="https://en.wikipedia.org/wiki/Python_(programming_language)"
    assert agent._extract_urls(f"See [{url}].")==[url]

def test_url_extractor_removes_sentence_punctuation_and_unmatched_delimiters():
    assert agent._extract_urls("See https://example.org/path.")==["https://example.org/path"]
    assert agent._extract_urls("See (https://example.org/path).")==["https://example.org/path"]

def test_unapproved_domain_remains_rejected():
    report="A factual claim [https://unapproved.example.org/page]."
    assert not agent._report_has_supported_sentences(report,[SEARCH_URL,WIKI_URL])

def test_valid_parenthesized_citations_produce_validated_trace():
    wiki="https://en.wikipedia.org/wiki/Python_(programming_language)"
    body=(f"Python is a high-level language [{wiki}]. "
          f"The project began under Guido van Rossum [{wiki}]. "*25)
    report=body+f"\n\nSources:\n{SEARCH_URL}\n{wiki}"
    result={"run_id":"r","task":"Describe Python.","student_number":"S",
        "report":report,"sources":[SEARCH_URL,wiki],"trace":[
            {"step":1,"tool":"serpapi_search","input":"python","output":{"results":[{"link":SEARCH_URL}]}},
            {"step":2,"tool":"wikipedia","input":"Python","output":{"url":wiki}},
        ]}
    agent.validate_trace(result)

def test_returned_url_terminal_punctuation_is_compared_consistently():
    returned_url=SEARCH_URL+"."
    report=long_report()
    sources=[returned_url,WIKI_URL]
    result={"run_id":"r","task":"Describe vector databases.","student_number":"S",
        "report":report+f"\n\nSources:\n{returned_url}\n{WIKI_URL}","sources":sources,"trace":[
            {"step":1,"tool":"serpapi_search","input":"vector databases","output":{"results":[{"link":returned_url}]}},
            {"step":2,"tool":"wikipedia","input":"Vector database","output":{"url":WIKI_URL}},
        ]}
    agent.validate_trace(result)
