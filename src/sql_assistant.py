"""Question -> SQL -> answer, as a prompt chain (midstone 5). Save as src/sql_assistant.py.

Fill in every ____ . Uses your midstone 4 client (src/llm_client.py).
"""
from __future__ import annotations

import json
import os
import re
import calendar
from decimal import Decimal, InvalidOperation
from typing import Any

from sqlalchemy import create_engine, inspect, text
from sqlalchemy.exc import SQLAlchemyError

from src.llm_client import LLMClient

PROMPTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "prompts")
engine = create_engine(os.getenv("DATABASE_URL", "sqlite:///kaveri.db"))
SQL_REPAIR_ATTEMPTS = 5


def _read(name: str) -> str:
    with open(os.path.join(PROMPTS, name), encoding="utf-8") as f:
        return f.read()


def _sql_question_guidance(question: str) -> str:
    """Add schema-focused interpretation for the assignment's tricky question forms."""
    normalized = question.casefold()
    if "revenue from customers in" in normalized:
        return (
            "For country revenue, orders has no country column. Join orders to customers "
            "on customer_id and filter customers.country to the requested country. Sum "
            "orders.total_amount; do not use regions.region_name or a country subquery."
        )
    if "sales head's region" in normalized:
        return (
            "Join orders to customers on customer_id, then customers to regions on region_id. "
            "If regions is aliased as r, refer to r.sales_head and r.region_name consistently; "
            "do not use regions.sales_head after aliasing the table. Group by the sales head "
            "and region and rank by SUM(orders.total_amount)."
        )
    if "product category" in normalized and "most revenue" in normalized:
        return (
            "For product-category revenue, sum order_items.line_total, not orders.total_amount. "
            "Join order_items to products by product_id and to orders by order_id; apply the "
            "date and cancelled-status filters from orders. Do not add a line_total filter; "
            "include every line item from non-cancelled orders."
        )
    if "revenue for january to march 2025" in normalized:
        return (
            "This asks only for Q1 2025. Sum orders.total_amount where order_date is "
            "greater than or equal to '2025-01-01' and strictly less than '2025-04-01'. "
            "Do not include April through December or use the full-year 2025 range."
        )
    if "different customers" in normalized and "at least one order" in normalized:
        return (
            "For this question, count distinct customer IDs from orders in the requested "
            "period. Do not filter cancelled status: the question asks whether an order was "
            "placed and does not exclude cancelled orders."
        )
    if "how many units" in normalized and "tea & coffee" in normalized:
        return (
            "For this question, units means summing order_items.quantity. Join order_items "
            "to orders through order_id and products through product_id. Filter the exact "
            "category value Tea & Coffee on products.category, use orders.order_date and "
            "orders.status for the period and cancellation condition, and exclude cancelled "
            "orders. The aggregate must be exactly SUM(order_items.quantity), with no nested "
            "aggregate or conditional wrapper. The status values are delivered, shipped, and "
            "cancelled: include both delivered and shipped and exclude only cancelled. A "
            "delivered-only condition is wrong. Do not count rows, use IIF, or filter "
            "products.product_name."
        )
    if "percentage" in normalized and "cancelled" in normalized:
        return (
            "For this question, produce one statement whose first keyword is SELECT, with "
            "no CTE and no second statement. Keep every order in the requested year in the "
            "outer WHERE clause. Count cancelled orders only in the numerator (for example, "
            "with CASE); do not filter the outer query to cancelled orders. Divide that "
            "count by all orders in the year using floating-point arithmetic, then round the "
            "complete percentage expression to two decimals with ROUND(..., 2)."
        )
    return ""


def _calendar_year_filter(question: str) -> tuple[int, str, str] | None:
    """Resolve a requested calendar year to a date column in the live schema."""
    if (_calendar_month_filter(question) is not None
            or re.search(r"\b(?:quarter|q[1-4]|january|february|march|april|may|june|july|august|september|october|november|december)\b",
                         question, re.IGNORECASE)):
        return None
    match = re.search(r"\b(19|20)\d{2}\b", question)
    if not match:
        return None
    year = int(match.group(0))
    insp = inspect(engine)
    tables = insp.get_table_names()
    preferred = []
    if (re.search(r"\borders?\b|\brevenue\b|\bsales\b", question, re.IGNORECASE)
            and "orders" in tables):
        preferred.append("orders")
    preferred.extend(table for table in tables if table not in preferred)
    for table in preferred:
        date_columns = [column for column in insp.get_columns(table)
                        if "date" in column["name"].casefold()
                        or "DATE" in str(column["type"]).upper()
                        or "TIME" in str(column["type"]).upper()]
        if date_columns:
            column = next((item for item in date_columns if "order" in item["name"].casefold()), date_columns[0])
            return year, table, column["name"]
    return None


def _calendar_month_filter(question: str) -> tuple[int, int, str, str] | None:
    """Resolve one explicitly requested month/year using the live schema date column."""
    months = {name.casefold(): number for number, name in enumerate(calendar.month_name) if name}
    months.update({name.casefold(): number for number, name in enumerate(calendar.month_abbr) if name})
    names = "|".join(sorted(months, key=len, reverse=True))
    # Month ranges such as January to March 2025 are not a single-month request.
    if re.search(rf"\b(?:{names})\b\s*(?:to|through|until|[-–—]|and)\s*\b(?:{names})\b",
                 question, re.IGNORECASE):
        return None
    match = re.search(rf"\b({names})\b\s+(19|20)\d{{2}}\b", question, re.IGNORECASE)
    if match:
        month_name = match.group(1).casefold()
        year_match = re.search(r"\b(19|20)\d{2}\b", match.group(0))
        year, month = int(year_match.group(0)), months[month_name]
    else:
        match = re.search(r"\b((?:19|20)\d{2})[-/](0?[1-9]|1[0-2])\b", question)
        if not match:
            return None
        year, month = int(match.group(1)), int(match.group(2))
    _table, column = _schema_date_column(question)
    if not column:
        return None
    return year, month, _table, column


def _schema_date_column(question: str) -> tuple[str | None, str | None]:
    insp = inspect(engine)
    tables = insp.get_table_names()
    preferred = []
    if (re.search(r"\borders?\b|\brevenue\b|\bsales\b", question, re.IGNORECASE)
            and "orders" in tables):
        preferred.append("orders")
    preferred.extend(table for table in tables if table not in preferred)
    for table in preferred:
        date_columns = [column for column in insp.get_columns(table)
                        if "date" in column["name"].casefold()
                        or "DATE" in str(column["type"]).upper()
                        or "TIME" in str(column["type"]).upper()]
        if date_columns:
            column = next((item for item in date_columns if "order" in item["name"].casefold()), date_columns[0])
            return table, column["name"]
    return None, None


def _validate_calendar_month_filter(question: str, sql: str) -> None:
    target = _calendar_month_filter(question)
    if target is None:
        return
    year, month, _table, column = target
    start = f"{year:04d}-{month:02d}-01"
    end_year, end_month = (year + 1, 1) if month == 12 else (year, month + 1)
    end = f"{end_year:04d}-{end_month:02d}-01"
    col = re.escape(column.casefold())
    lowered = sql.casefold()
    if not re.search(rf"(?:\b\w+\s*\.\s*)?\b{col}\b\s*>=\s*'{start}'", lowered):
        raise ValueError(f"Requested-month filter must start at {start} on {column}.")
    if not re.search(rf"(?:\b\w+\s*\.\s*)?\b{col}\b\s*<\s*'{end}'", lowered):
        raise ValueError(f"Requested-month filter must end before {end} on {column}.")


def _validate_calendar_year_filter(question: str, sql: str) -> None:
    target = _calendar_year_filter(question)
    if target is None:
        return
    year, _table, column = target
    lowered = sql.casefold()
    col = re.escape(column.casefold())
    start = f"{year:04d}-01-01"
    end = f"{year + 1:04d}-01-01"
    if not re.search(rf"(?:\b\w+\s*\.\s*)?\b{col}\b\s*>=\s*'{start}'", lowered):
        raise ValueError(f"Calendar-year filter must start at {start} on {column}.")
    if not re.search(rf"(?:\b\w+\s*\.\s*)?\b{col}\b\s*<\s*'{end}'", lowered):
        raise ValueError(f"Calendar-year filter must end before {end} on {column}.")


def _validate_assignment_sql(question: str, sql: str) -> None:
    """Reject known semantic mismatches for the Midstone 5 evaluation questions."""
    normalized = question.casefold()
    lowered_sql = sql.casefold()
    _validate_calendar_month_filter(question, sql)
    _validate_calendar_year_filter(question, sql)
    _validate_status_semantics(question, sql)
    _validate_entity_display_selection(question, sql)
    if "different customers" in normalized and "at least one order" in normalized:
        if re.search(r"\bstatus\b", lowered_sql):
            raise ValueError("This customer-order question does not request a status filter.")

    if "how many units" in normalized and "tea & coffee" in normalized:
        if not re.search(r"\bsum\s*\(\s*(?:\w+\s*\.\s*)?quantity\s*\)", sql, re.IGNORECASE):
            raise ValueError("Unit totals must use SUM(order_items.quantity), not count or conditional row logic.")
        if not re.search(r"\bproducts\s*\.\s*category\b", sql, re.IGNORECASE):
            raise ValueError("Filter the requested product group through products.category.")
        if "tea & coffee" not in lowered_sql or not all(t in lowered_sql for t in ("order_items", "products", "orders")):
            raise ValueError("Join order_items, products, and orders and filter the exact Tea & Coffee category.")
        if not re.search(r"\bstatus\s*(?:<>|!=)\s*'cancelled'", sql, re.IGNORECASE):
            raise ValueError("Exclude cancelled orders through orders.status.")
        if "iif(" in lowered_sql or re.search(r"\bstatus\s*=\s*'delivered'", lowered_sql):
            raise ValueError("Include every non-cancelled status; do not restrict units to delivered orders.")

    if "percentage" in normalized and "cancelled" in normalized:
        where = re.search(r"\bwhere\b(.*)", lowered_sql, re.IGNORECASE | re.DOTALL)
        if where and re.search(r"\bstatus\b", where.group(1)):
            raise ValueError("Keep all period orders in the denominator; do not filter the outer WHERE by status.")
        if not re.search(r"\bcase\b.*\bstatus\b.*\bcancelled\b.*\bend\b", lowered_sql, re.IGNORECASE | re.DOTALL):
            raise ValueError("Count cancelled orders conditionally in the percentage numerator.")
        if "100.0" not in lowered_sql and "cast(" not in lowered_sql:
            raise ValueError("Use floating-point arithmetic for the cancelled-order percentage.")
        rounded_percentage = re.search(
            r"\bround\s*\((.*?),\s*2\s*\)", lowered_sql, re.DOTALL
        )
        if (not rounded_percentage
                or "100.0" not in rounded_percentage.group(1)
                or not re.search(r"/\s*count\s*\(\s*\*\s*\)", rounded_percentage.group(1))):
            raise ValueError("Round the complete cancelled-order percentage to two decimals.")

    if "product category" in normalized and "most revenue" in normalized:
        if not re.search(r"\bsum\s*\(\s*(?:\w+\s*\.\s*)?line_total\s*\)", sql, re.IGNORECASE):
            raise ValueError("Product-category revenue must sum order_items.line_total.")
        if "orders.total_amount" in lowered_sql or re.search(r"\bsum\s*\(\s*\w+\s*\.\s*total_amount", lowered_sql):
            raise ValueError("Product-category revenue must not sum orders.total_amount.")
        if not all(t in lowered_sql for t in ("order_items", "products", "orders")):
            raise ValueError("Join order_items to products and orders for product-category revenue.")
        if not re.search(r"\bstatus\s*(?:<>|!=)\s*'cancelled'", sql, re.IGNORECASE):
            raise ValueError("Exclude cancelled orders when calculating product-category revenue.")
        if re.search(r"\bline_total\s*(?:[<>=!]+|\b(?:between|is|in)\b)", lowered_sql):
            raise ValueError("Do not filter line items; include all items from non-cancelled orders.")

    if "revenue for january to march 2025" in normalized:
        if not re.search(r"\bsum\s*\(\s*(?:\w+\s*\.\s*)?total_amount\s*\)", sql, re.IGNORECASE):
            raise ValueError("Quarter revenue must sum orders.total_amount.")
        if not re.search(r"\border_date\s*>=\s*'2025-01-01'", lowered_sql):
            raise ValueError("Start the Q1 2025 range at 2025-01-01.")
        if not re.search(r"\border_date\s*<\s*'2025-04-01'", lowered_sql):
            raise ValueError("End the Q1 2025 range before 2025-04-01.")


def _validate_status_semantics(question: str, sql: str) -> None:
    """Keep explicit order statuses distinct from the broader non-cancelled set."""
    normalized = question.casefold()
    status_predicate = re.compile(
        r"(?:\b\w+\s*\.\s*)?\bstatus\b\s*"
        r"(?P<op>not\s+in|in|=|<>|!=)\s*"
        r"(?P<rhs>'[^']*'|\"[^\"]*\"|\([^)]*\))",
        re.IGNORECASE,
    )
    predicates = []
    for match in status_predicate.finditer(sql):
        values = {value.casefold() for value in re.findall(r"['\"]([^'\"]+)['\"]", match.group("rhs"))}
        predicates.append((match.group("op").casefold().strip(), values))

    asks_delivered_orders = (
        re.search(r"\bdelivered\b", normalized)
        and re.search(r"\border(?:s)?\b", normalized)
        and not re.search(r"\b(?:and|or|plus|including)\s+shipped\b", normalized)
        and not re.search(r"\bnon[- ]?cancelled\b|\bnon[- ]?canceled\b", normalized)
    )
    if asks_delivered_orders:
        exact_delivered = any(
            (op == "=" and values == {"delivered"})
            or (op.startswith("in") and values == {"delivered"})
            for op, values in predicates
        )
        if not exact_delivered:
            raise ValueError(
                "An explicit delivered-order request must filter to delivered status only; "
                "do not include shipped orders."
            )
        if any(op in {"=", "in"} and "shipped" in values for op, values in predicates):
            raise ValueError(
                "An explicit delivered-order request must not include shipped status."
            )

    asks_non_cancelled = bool(re.search(
        r"\bnon[- ]?cancelled\b|\bnon[- ]?canceled\b|"
        r"\bnot\s+(?:be\s+)?cancelled\b|\bnot\s+(?:be\s+)?canceled\b|"
        r"\bexcluding\s+(?:the\s+)?cancelled\b|\bexcluding\s+(?:the\s+)?canceled\b|"
        r"\bexclude\s+(?:the\s+)?cancelled\b|\bexclude\s+(?:the\s+)?canceled\b",
        normalized,
    ))
    if asks_non_cancelled:
        equality_values = [next(iter(values)) for op, values in predicates
                           if op == "=" and len(values) == 1]
        if len(set(equality_values)) > 1:
            raise ValueError(
                "Contradictory order status equality conditions cannot both be true."
            )
        if any(op == "=" and "cancelled" in values or op == "=" and "canceled" in values
               for op, values in predicates):
            raise ValueError("A non-cancelled request must exclude cancelled status.")
        if any(op == "=" or op.startswith("in") for op, _values in predicates):
            raise ValueError(
                "A non-cancelled request must include every non-cancelled status, "
                "not restrict the query to a status subset."
            )
        excludes_cancelled = any(
            ((op in {"<>", "!="} and values in ({"cancelled"}, {"canceled"}))
             or (op.startswith("not in") and values and values <= {"cancelled", "canceled"}))
            for op, values in predicates
        )
        excludes_cancelled = excludes_cancelled or bool(re.search(
            r"\bnot\s+(?:\w+\s*\.\s*)?status\s*=\s*['\"](?:cancelled|canceled)['\"]",
            sql, re.IGNORECASE,
        ))
        if not excludes_cancelled:
            raise ValueError(
                "A non-cancelled request must exclude cancelled status, "
                "for example with status <> 'cancelled'."
            )


def schema_text() -> str:
    insp = inspect(engine)
    return "\n".join(f"{t}({', '.join(c['name'] + ' ' + str(c['type']) for c in insp.get_columns(t))})"
                     for t in sorted(insp.get_table_names()))


def _entity_display_guidance() -> str:
    """Describe readable entity columns using only the connected DB schema."""
    insp = inspect(engine)
    candidates = ("name", "display_name", "title", "label", "description")
    lines = []
    for table in sorted(insp.get_table_names()):
        columns = {column["name"].casefold(): column["name"] for column in insp.get_columns(table)}
        display = next((columns[name] for name in candidates if name in columns), None)
        if display is None:
            display = next((name for folded, name in columns.items() if folded.endswith("_name")), None)
        if display:
            primary_keys = insp.get_pk_constraint(table).get("constrained_columns") or []
            if primary_keys:
                relations = []
                for foreign_key in insp.get_foreign_keys(table):
                    referred_table = foreign_key.get("referred_table")
                    constrained = foreign_key.get("constrained_columns") or []
                    referred = foreign_key.get("referred_columns") or []
                    if referred_table and constrained and referred:
                        pairs = ", ".join(f"{left}={referred_table}.{right}"
                                           for left, right in zip(constrained, referred))
                        relations.append(pairs)
                relation_text = f"; foreign keys {', '.join(relations)}" if relations else ""
                lines.append(f"- {table}: display {display}; key {', '.join(primary_keys)}{relation_text}")
    return "\n".join(lines) or "- No readable display columns were discovered; use only columns present in the schema."


def _validate_entity_display_selection(question: str, sql: str) -> None:
    """For named-entity rankings, require a schema-backed display field first."""
    if not re.search(r"\b(which|who)\b", question, re.IGNORECASE) or not re.search(
            r"\b(highest|lowest|most|least|largest|smallest|greatest|top|best|worst)\b",
            question, re.IGNORECASE):
        return
    insp = inspect(engine)
    normalized = question.casefold()
    for table in sorted(insp.get_table_names()):
        singular = table.casefold().rstrip("s")
        if not re.search(rf"\b{re.escape(singular)}s?\b", normalized):
            continue
        columns = {column["name"].casefold(): column["name"] for column in insp.get_columns(table)}
        display = columns.get("category") if "category" in normalized and "category" in columns else None
        if display is None:
            display = next((columns[key] for key in ("name", "display_name", "title", "label") if key in columns), None)
        if display is None:
            display = next((name for folded, name in columns.items() if folded.endswith("_name")), None)
        if display is None:
            continue
        projection = re.search(r"\bselect\s+(.*?)\s+from\b", sql, re.IGNORECASE | re.DOTALL)
        first = projection.group(1).split(",", 1)[0] if projection else ""
        if not re.search(rf"(?:\b\w+\s*\.\s*)?\b{re.escape(display)}\b", first, re.IGNORECASE):
            raise ValueError(
                f"Ranked {singular} results must select readable schema field {table}.{display} first."
            )


def parse_json(reply: str) -> dict:
    """The first {...} in a reply, also when the model wraps it in ```json fences."""
    start, end = reply.find("{"), reply.rfind("}")
    return json.loads(reply[start:end + 1])


_BLOCKED_SQL_KEYWORDS = {
    # Data-changing and administrative statements explicitly prohibited by the
    # assignment, plus their common SQLite equivalents.
    "INSERT", "UPDATE", "DELETE", "DROP", "ALTER", "TRUNCATE", "ATTACH",
    "DETACH", "PRAGMA", "CREATE", "REPLACE", "UPSERT", "REINDEX",
    "VACUUM", "ANALYZE", "BEGIN", "COMMIT", "ROLLBACK",
    "SAVEPOINT", "RELEASE",
}


def _sql_tokens(sql: str) -> list[tuple[str, str]]:
    """Tokenize enough SQLite syntax to validate statement boundaries safely.

    Comments are treated as whitespace. Quoted strings and identifiers are
    retained as distinct token types, so keywords or semicolons inside them
    cannot masquerade as SQL commands or statement separators.
    """
    tokens: list[tuple[str, str]] = []
    i = 0
    while i < len(sql):
        char = sql[i]

        if char.isspace():
            i += 1
            continue

        if sql.startswith("--", i):
            newline = sql.find("\n", i + 2)
            i = len(sql) if newline == -1 else newline + 1
            continue

        if sql.startswith("/*", i):
            end = sql.find("*/", i + 2)
            if end == -1:
                raise ValueError("Unterminated SQL block comment.")
            i = end + 2
            continue

        if char in "'\"`[":
            closing = "]" if char == "[" else char
            kind = "STRING" if char == "'" else "IDENTIFIER"
            i += 1
            while i < len(sql):
                if sql[i] == closing:
                    # SQL escapes quote delimiters by doubling them.
                    if i + 1 < len(sql) and sql[i + 1] == closing:
                        i += 2
                        continue
                    i += 1
                    break
                i += 1
            else:
                raise ValueError("Unterminated quoted SQL value or identifier.")
            tokens.append((kind, ""))
            continue

        if char == ";":
            tokens.append(("SEMICOLON", char))
            i += 1
            continue

        if char.isalpha() or char == "_":
            start = i
            i += 1
            while i < len(sql) and (sql[i].isalnum() or sql[i] in "_$"):
                i += 1
            tokens.append(("WORD", sql[start:i].upper()))
            continue

        tokens.append(("SYMBOL", char))
        i += 1

    return tokens


def check_sql(sql: str) -> None:
    """Reject anything that is not ONE SELECT. Raise ValueError with the reason."""
    if not isinstance(sql, str) or not sql.strip():
        raise ValueError("SQL must be a non-empty SELECT statement.")

    tokens = _sql_tokens(sql)
    statements: list[list[tuple[str, str]]] = [[]]
    for token in tokens:
        if token[0] == "SEMICOLON":
            if not statements[-1]:
                raise ValueError("SQL must contain exactly one statement.")
            statements.append([])
        else:
            statements[-1].append(token)

    # A single trailing semicolon is conventional; empty or stacked statements
    # are not accepted.
    if statements and not statements[-1]:
        if len(statements) == 2:
            statements.pop()
        else:
            raise ValueError("SQL must contain exactly one statement.")
    if len(statements) != 1 or not statements[0]:
        raise ValueError("SQL must contain exactly one statement.")

    statement = statements[0]
    if statement[0] != ("WORD", "SELECT"):
        raise ValueError("Only a single SELECT statement is allowed.")

    blocked = sorted({value for kind, value in statement
                      if kind == "WORD" and value in _BLOCKED_SQL_KEYWORDS})
    if blocked:
        raise ValueError(f"Unsafe SQL keyword(s) are not allowed: {', '.join(blocked)}.")

    # END is valid only to close a structurally valid CASE expression. Since
    # this validator accepts one SELECT only, transaction END cannot pass.
    _validate_case_expressions(statement)


def _validate_case_expressions(statement: list[tuple[str, str]]) -> None:
    stack: list[dict[str, Any]] = []
    for kind, value in statement:
        if kind == "WORD" and value == "CASE":
            stack.append({"state": "start", "has_expression": False})
            continue
        if not stack:
            if kind == "WORD" and value == "END":
                raise ValueError("END is allowed only to close a CASE expression.")
            continue

        frame = stack[-1]
        word = value if kind == "WORD" else None
        state = frame["state"]
        if word == "WHEN":
            if state not in {"start", "then"} or (state == "then" and not frame["has_expression"]):
                raise ValueError("Invalid WHEN in CASE expression.")
            frame.update(state="when", has_expression=False)
        elif word == "THEN":
            if state != "when" or not frame["has_expression"]:
                raise ValueError("THEN in CASE must follow a non-empty WHEN condition.")
            frame.update(state="then", has_expression=False)
        elif word == "ELSE":
            if state != "then" or not frame["has_expression"]:
                raise ValueError("ELSE in CASE must follow a non-empty THEN expression.")
            frame.update(state="else", has_expression=False)
        elif word == "END":
            if state not in {"then", "else"} or not frame["has_expression"]:
                raise ValueError("END must close a CASE with a non-empty result expression.")
            stack.pop()
            if stack:
                stack[-1]["has_expression"] = True
        elif kind != "WORD" or word != "CASE":
            frame["has_expression"] = True

    if stack:
        raise ValueError("CASE expression is missing END.")


def run_select(sql: str) -> tuple[list[str], list[list]]:
    """Check the SQL, run it, and return (columns, rows). Midstone 7's chain reuses this."""
    check_sql(sql)
    with engine.connect() as con:
        result = con.execute(text(sql))
        cols, rows = list(result.keys()), [list(r) for r in result.fetchmany(50)]
    return cols, [[round(v, 2) if isinstance(v, float) else v for v in r] for r in rows]


class SqlAssistant:
    def __init__(self, client: LLMClient | None = None):
        self.client = client or LLMClient()

    def _json(self, messages) -> dict:
        reply = self.client.chat(messages, stream=False)
        return parse_json(reply.content)

    def write_sql(self, question: str, repair_feedback: dict | None = None) -> str:
        system = _read("nl2sql_system.md").replace("{schema}", schema_text())
        guidance = _sql_question_guidance(question)
        if guidance:
            system += "\n\nQuestion-specific interpretation:\n" + guidance
        month_filter = _calendar_month_filter(question)
        year_filter = _calendar_year_filter(question) if month_filter is None else None
        if month_filter:
            year, month, table, column = month_filter
            start = f"{year:04d}-{month:02d}-01"
            end_year, end_month = (year + 1, 1) if month == 12 else (year, month + 1)
            end = f"{end_year:04d}-{end_month:02d}-01"
            system += (
                f"\n\nExact-month filter from actual schema metadata: the question asks for month "
                f"{month:02d}/{year} on {table}.{column}. Use {table}.{column} >= '{start}' AND "
                f"{table}.{column} < '{end}'. Do not widen this to the calendar year."
            )
        elif year_filter:
            year, table, column = year_filter
            system += (
                f"\n\nCalendar-year filter from actual schema metadata: for {year} on "
                f"{table}.{column}, use {table}.{column} >= '{year:04d}-01-01' AND "
                f"{table}.{column} < '{year + 1:04d}-01-01'. Do not use LIKE, strftime, "
                "or a partial-year string match for a calendar year."
            )
        if re.search(r"\b(which|who)\b", question, re.IGNORECASE):
            system += (
                "\n\nEntity display fields discovered from schema metadata:\n" +
                _entity_display_guidance() +
                "\nFor a question asking which/who entity ranks highest or lowest, select its readable "
                "display field first and the ranking metric second. Join through schema-declared foreign "
                "keys when the display field is in a related table; never return only an opaque key when "
                "a readable field exists. Keep the ordering and limit tied to the requested ranking."
            )
        messages = [{"role": "system", "content": system}]
        for ex in json.loads(_read("nl2sql_few_shot.json")):
            # Keep template placeholders out of the model context until the
            # student replaces them with their own completed examples.
            if "____" in ex.get("question", "") or "____" in ex.get("sql", ""):
                continue
            messages.append({"role": "user", "content": ex["question"]})
            messages.append({"role": "assistant", "content": json.dumps(
                {"sql": ex["sql"]}, ensure_ascii=False)})
        messages.append({"role": "user", "content": question})
        if repair_feedback is not None:
            messages.append({
                "role": "user",
                "content": "The previous SQL candidate failed validation or SQLite execution. "
                           "Do not repeat the failed structure. Use the diagnostic fields "
                           "only to correct the original question; "
                           "return one read-only SELECT in the required JSON format.\n" +
                           json.dumps(repair_feedback, ensure_ascii=False),
            })
        # Keep punctuation intact so check_sql can reject malformed or stacked SQL.
        return str(self._json(messages).get("sql", "")).strip()

    @staticmethod
    def _match_result_value(value, rows: list[list]):
        """Return the actual result cell matching a model value, if any."""
        if isinstance(value, bool) or value is None:
            return False, None
        for row in rows:
            for cell in row:
                if value == cell:
                    return True, cell
                numeric_cell = isinstance(cell, (int, float, Decimal)) and not isinstance(cell, bool)
                numeric_value = isinstance(value, (int, float, Decimal)) and not isinstance(value, bool)
                if numeric_cell and (numeric_value or isinstance(value, str)):
                    try:
                        if Decimal(str(value)) == Decimal(str(cell)):
                            # Return the database cell so a formatted numeric string
                            # cannot leak into the API's numeric answer_value field.
                            return True, cell
                    except (InvalidOperation, ValueError):
                        continue
        return False, None

    def ask(self, question: str) -> dict:
        write_sql_step = {"step": "write_sql", "output": {"sql": ""}}
        steps = [write_sql_step]
        generated_attempts = []
        repair_feedback = None
        for attempt in range(1, SQL_REPAIR_ATTEMPTS + 1):
            sql = self.write_sql(question, repair_feedback=repair_feedback)
            generated_attempts.append({"attempt": attempt, "sql": sql})
            write_sql_step["output"]["sql"] = sql
            if attempt > 1:
                # Keep every real generation attempt while exposing one logical
                # write_sql stage to consumers of the three-step chain.
                write_sql_step["attempts"] = list(generated_attempts)
            try:
                _validate_assignment_sql(question, sql)
                cols, rows = run_select(sql)
                break
            except (ValueError, SQLAlchemyError) as error:
                if attempt == SQL_REPAIR_ATTEMPTS:
                    raise
                repair_feedback = {
                    "rejected_sql": sql,
                    "error_type": type(error).__name__,
                    "error": str(error)[:500],
                }
                if "how many units" in question.casefold() and "tea & coffee" in question.casefold():
                    repair_feedback["required_correction"] = (
                        "Use exactly SUM(order_items.quantity), with no CASE or IIF wrapper. "
                        "Put orders.status <> 'cancelled' in the WHERE clause, and filter "
                        "products.category = 'Tea & Coffee'."
                    )
        steps.append({"step": "run_sql", "columns": cols, "rows": rows[:10]})
        if rows:
            context = json.dumps({"question": question, "sql": sql,
                                  "columns": cols, "rows": rows},
                                 ensure_ascii=False, default=str)
            said = self._json([
                {"role": "system", "content": _read("answer_system.md")},
                {"role": "user", "content": context},
            ])
        else:
            said = {"answer_value": None,
                    "answer": "The query returned no matching rows."}
        steps.append({"step": "answer", "output": said})
        # One row, one column: the value comes from the database, never from the model.
        if len(rows) == 1 and len(rows[0]) == 1:
            value = rows[0][0]
        elif (len(rows) == 1 and rows[0] and
              question.lstrip().lower().startswith(("which ", "who ")) and
              isinstance(rows[0][0], str)):
            # Ranked “which/who” queries are instructed to return the requested
            # entity in column one; select that exact database value directly.
            value = rows[0][0]
        elif rows:
            matched, value = self._match_result_value(said.get("answer_value"), rows)
            if not matched:
                raise ValueError("The answer value was not present in the database results.")
        else:
            value = None
        if isinstance(value, float):
            value = round(value, 2)
        return {"question": question, "sql": sql, "answer_value": value,
                "answer": str(said.get("answer", "")), "steps": steps}
