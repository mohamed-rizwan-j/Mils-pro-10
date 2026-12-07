"""Read-only SQL conversation chain; query/schema answers always come from the DB."""
from __future__ import annotations
import json, re
from pathlib import Path
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.pool import StaticPool
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory
from src.config import DATABASE_URL, ROOT, chat_model

def _engine():
    if DATABASE_URL.startswith("sqlite:///") and DATABASE_URL != "sqlite:///:memory:":
        db = Path(DATABASE_URL.removeprefix("sqlite:///"))
        if not db.is_absolute(): db = ROOT / db
        if not db.is_file(): raise FileNotFoundError(f"Sales database not found: {db}. Copy your Midstone 2/5 sales data and build the DB.")
        return create_engine(f"sqlite:///{db.as_posix()}", connect_args={"check_same_thread": False})
    return create_engine(DATABASE_URL)

def check_sql(sql: str) -> None:
    # Parse statement shape while ignoring semicolons inside quoted literals.
    s=sql.strip(); tokens=re.findall(r"'(?:''|[^'])*'|\"(?:\"\"|[^\"])*\"|--[^\n]*|/\*.*?\*/|;|[A-Za-z_][\w$]*|.",s,re.S)
    scrub="".join(" " if x.startswith(("'",'"',"--","/*")) else x for x in tokens).strip()
    if not re.match(r"(?is)^SELECT\b",scrub): raise ValueError("Only SELECT queries are allowed.")
    if scrub.count(";") > 1 or (";" in scrub and not scrub.endswith(";")): raise ValueError("Multiple statements are not allowed.")
    body=scrub.rstrip(";")
    if ";" in body: raise ValueError("Multiple statements are not allowed.")
    if re.search(r"(?i)\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|ATTACH|DETACH|PRAGMA|REPLACE|VACUUM|REINDEX|TRUNCATE)\b",body): raise ValueError("Unsafe SQL operation rejected.")

def _expected_year(question: str, history: list[dict]) -> str | None:
    years=re.findall(r"\b(?:19|20)\d{2}\b",question)
    if years:return years[-1]
    # Context such as "that year" inherits the latest year in the prior conversation.
    for turn in reversed(history):
        years=re.findall(r"\b(?:19|20)\d{2}\b",turn.get("question",""))
        if years:return years[-1]
        start=re.search(r"\border_date\s*>=\s*'(\d{4})-01-01'",turn.get("sql",""),re.I)
        if start:return start.group(1)
    return None

def _expected_country(history: list[dict]) -> str | None:
    for turn in reversed(history):
        match=re.search(r"\bcountry\s*=\s*'([^']+)'",turn.get("sql",""),re.I)
        if match:return match.group(1)
    return None

def _validate_assignment_sql(question: str, sql: str, history: list[dict]) -> None:
    """Enforce the question's inherited filters and data dictionary semantics."""
    year=_expected_year(question,history); country=_expected_country(history)
    if not country:
        match=re.search(r"\bcountry\s*=\s*'([^']+)'",sql,re.I)
        country=match.group(1) if match else None
    lowered=sql.casefold()
    if country and not re.search(r"\bcountry\s*=\s*'"+re.escape(country.casefold())+r"'",lowered):
        raise ValueError(f"SQL must preserve the {country} customer filter from conversation history.")
    if year:
        if not re.search(r"\border_date\s*>=\s*'"+year+r"-01-01'",lowered):
            raise ValueError(f"SQL must start the requested year {year} at {year}-01-01.")
        next_year=str(int(year)+1)
        if not re.search(r"\border_date\s*<\s*'"+next_year+r"-01-01'",lowered):
            raise ValueError(f"SQL must end the requested year before {next_year}-01-01.")
    product=bool(re.search(r"\b(product|products)\b",question,re.I))
    if product:
        if not all(t in lowered for t in ("order_items","products","orders","customers")):
            raise ValueError("Top-product SQL must join order_items, products, orders, and customers.")
        if not re.search(r"\bsum\s*\(\s*(?:\w+\.)?line_total\s*\)",lowered):
            raise ValueError("Product revenue must use SUM(order_items.line_total).")
        if not re.search(r"\bproduct_name\b",lowered):
            raise ValueError("Top-product SQL must return the product name.")
        if not re.search(r"\bstatus\s*(?:<>|!=)\s*'cancelled'",lowered):
            raise ValueError("Product revenue must exclude cancelled orders.")
    elif re.search(r"\brevenue\b",question,re.I) and not re.search(r"\bsum\s*\(\s*(?:\w+\.)?total_amount\s*\)",lowered):
        raise ValueError("Order revenue must use SUM(orders.total_amount).")

class SqlChain:
    def __init__(self,llm=None,database_engine=None):
        self.engine=database_engine or _engine(); self.llm=llm or chat_model(); self.history=[]
        # LangChain message history is the model-facing conversation memory. The
        # structured ``history`` list below remains useful for deterministic SQL
        # checks that inherit filters from previous turns.
        self.memory=InMemoryChatMessageHistory()
        prompt=ChatPromptTemplate.from_messages([
            ("system","{prompt}"),
            MessagesPlaceholder(variable_name="chat_history"),
            ("human","{question}"),
        ])
        self.chain=RunnableWithMessageHistory(
            prompt | self.llm,
            lambda _session_id:self.memory,
            input_messages_key="question",
            history_messages_key="chat_history",
        )

    def _invoke_model(self,prompt:str,question:str):
        """Invoke the LangChain prompt/model chain with this chat's memory."""
        return self.chain.invoke(
            {"prompt":prompt,"question":question},
            config={"configurable":{"session_id":"midstone-sql-chat"}},
        )

    def ask(self,question:str)->dict:
        available=set(inspect(self.engine).get_table_names())
        # Use assignment schema relationships and prior turns to expose only relevant tables.
        q=question.casefold(); tables=set()
        if any(w in q for w in ("germany","country","customer","revenue","orders","order")): tables|={"customers","orders"}
        if any(w in q for w in ("product","category","item")): tables|={"products","order_items"}
        if "region" in q: tables.add("regions")
        for turn in self.history:
            tables.update(turn.get("tables",[]))
        tables=sorted(t for t in tables if t in available)
        if not tables: tables=sorted(available)
        if not tables: raise RuntimeError("Configured sales database contains no tables.")
        schema="\n".join(f"{t}: "+", ".join(f"{c['name']} {c['type']}" for c in inspect(self.engine).get_columns(t)) for t in tables)
        prompt=("Generate one JSON object {\"sql\":\"SELECT...\"}. Use only listed schema. "
          "Revenue is SUM(orders.total_amount); product revenue is SUM(order_items.line_total), excluding cancelled orders. "
          "Use orders.customer_id -> customers.customer_id and order_items.order_id -> orders.order_id. "
          "For a calendar year ALWAYS use order_date >= 'YYYY-01-01' AND order_date < 'NEXTYEAR-01-01'. "
          "Do not filter orders.status for total order revenue because cancelled totals are already zero. "
          "For a top-product question return products.product_name and SUM(order_items.line_total), filter orders.status != 'cancelled', GROUP BY product, ORDER BY revenue DESC LIMIT 1. "
          "Follow-up questions inherit prior filters unless changed. SELECT only; no writes.\nSCHEMA:\n"+schema+"\nHISTORY:\n"+json.dumps(self.history,default=str)+"\nQUESTION:\n"+question)
        sql=""
        for attempt in range(3):
            if not attempt: request=prompt
            else:
                year=_expected_year(question,self.history); country=_expected_country(self.history)
                constraints=[]
                if country: constraints.append(f"Include customers.country = '{country}' exactly.")
                if year: constraints.append(f"Include orders.order_date >= '{year}-01-01' and orders.order_date < '{int(year)+1}-01-01'.")
                request=prompt+f"\n\nPrevious SQL was rejected: {failure}. " + " ".join(constraints) + " Return a corrected JSON object containing only one SELECT statement."
            reply=self._invoke_model(request,question).content
            match=re.search(r"\{.*\}",str(reply),re.S)
            if not match: failure="Model did not return JSON containing SQL."; continue
            sql=json.loads(match.group()).get("sql","").strip()
            try: check_sql(sql); _validate_assignment_sql(question,sql,self.history); break
            except ValueError as exc: failure=str(exc)
        else: raise ValueError(f"Model failed to produce safe, context-correct SQL after 3 attempts: {failure}")
        # SQLite read-only transaction; other SQLAlchemy drivers execute SELECT only.
        with self.engine.connect() as conn:
            if self.engine.dialect.name=="sqlite": conn.exec_driver_sql("PRAGMA query_only=ON")
            rows=[list(r) for r in conn.execute(text(sql)).fetchall()]
        val=rows[0][0] if len(rows)==1 and (len(rows[0])==1 or re.search(r"\bproduct\b",question,re.I)) else rows
        if isinstance(val,float): val=round(val,2)
        # Build the short answer from the executed result so prose cannot contradict SQL.
        if len(rows)==1 and len(rows[0])==1:
            answer=f"The result is {val:.2f}." if isinstance(val,(float,int)) else f"The result is {val}."
        elif rows and re.search(r"\bproduct\b",question,re.I):
            answer=f"{rows[0][0]} was the highest-revenue product, with revenue {rows[0][1]:.2f}."
        else:
            answer=f"The query returned {len(rows)} rows."
        # RunnableWithMessageHistory stores the question and generated SQL
        # response. Append the real database outcome so later turns can use it.
        self.memory.add_ai_message(
            "Executed SQL: "+sql+"\nDatabase result: "+json.dumps(rows,default=str)+
            "\nAnswer: "+answer
        )
        self.history.extend([{"question":question,"sql":sql,"answer":answer,"answer_value":val,"tables":tables}])
        return {"question":question,"sql":sql,"tables":tables,"answer_value":val,"answer":answer}

def run_three_turn_conversation(output_path=ROOT/"g07_sql_chat.json"):
    chain=SqlChain(); qs=["What was the total revenue from customers in Germany in 2024?","And in 2023?","Which product earned the most from them that year?"]
    turns=[]
    for i,q in enumerate(qs,1):
        x=chain.ask(q); turns.append({"id":f"t{i}",**x})
    Path(output_path).write_text(json.dumps({"turns":turns},indent=2,default=str),encoding="utf-8"); return turns

if __name__=="__main__":
    print(json.dumps(run_three_turn_conversation(),indent=2,default=str))
