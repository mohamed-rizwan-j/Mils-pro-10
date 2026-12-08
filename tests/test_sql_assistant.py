import json
import pytest

from sqlalchemy import create_engine, text

from src import sql_assistant


class FakeClient:
    def __init__(self, replies):
        self.replies = list(replies)
        self.messages = []

    def chat(self, messages, stream=False):
        self.messages.append(messages)
        return type("Reply", (), {"content": json.dumps(self.replies.pop(0))})()


def _database(monkeypatch, tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'synthetic.db'}")
    with engine.begin() as con:
        con.execute(text("CREATE TABLE customers (customer_id TEXT PRIMARY KEY, customer_name TEXT NOT NULL)"))
        con.execute(text("CREATE TABLE orders (order_id INTEGER PRIMARY KEY, customer_id TEXT, order_date TEXT, total_amount REAL, status TEXT, FOREIGN KEY(customer_id) REFERENCES customers(customer_id))"))
        con.execute(text("INSERT INTO customers VALUES ('C-1','Aster Foods'),('C-2','Birch Traders')"))
        con.execute(text("INSERT INTO orders VALUES (1,'C-1','2024-02-01',40,'delivered'),(2,'C-2','2024-05-12',90,'delivered'),(3,'C-2','2023-12-31',20,'delivered')"))
    monkeypatch.setattr(sql_assistant, "engine", engine)
    return engine


def test_entity_ranking_guidance_uses_actual_schema_and_returns_display_value(monkeypatch, tmp_path):
    _database(monkeypatch, tmp_path)
    client = FakeClient([
        {"sql": "SELECT c.customer_name, SUM(o.total_amount) AS total FROM customers c JOIN orders o ON o.customer_id=c.customer_id GROUP BY c.customer_id, c.customer_name ORDER BY total DESC LIMIT 1"},
        {"answer_value": "Birch Traders", "answer": "Birch Traders has the highest total."},
    ])

    result = sql_assistant.SqlAssistant(client).ask("Which customer has the highest total order value?")

    guidance = client.messages[0][0]["content"]
    assert "customer_name" in guidance
    assert "customer_id" in guidance
    assert result["answer_value"] == "Birch Traders"
    assert result["sql"].lstrip().upper().startswith("SELECT")


def test_entity_ranking_id_only_projection_is_repaired_from_schema(monkeypatch, tmp_path):
    _database(monkeypatch, tmp_path)
    client = FakeClient([
        {"sql": "SELECT c.customer_id, SUM(o.total_amount) FROM customers c JOIN orders o "
                "ON o.customer_id=c.customer_id GROUP BY c.customer_id ORDER BY SUM(o.total_amount) DESC LIMIT 1"},
        {"sql": "SELECT c.customer_name, SUM(o.total_amount) FROM customers c JOIN orders o "
                "ON o.customer_id=c.customer_id GROUP BY c.customer_id, c.customer_name "
                "ORDER BY SUM(o.total_amount) DESC LIMIT 1"},
        {"answer_value": "Birch Traders", "answer": "Birch Traders ranks highest."},
    ])
    result = sql_assistant.SqlAssistant(client).ask("Who is the customer with the highest order value?")
    assert result["answer_value"] == "Birch Traders"
    assert "customer_name" in result["sql"]
    assert "readable schema field customers.customer_name" in client.messages[1][-1]["content"]


@pytest.mark.parametrize(("question", "start", "end"), [
    ("What was total revenue in February 2024?", "2024-02-01", "2024-03-01"),
    ("What was total revenue in Nov 2024?", "2024-11-01", "2024-12-01"),
    ("What was total revenue in December 2024?", "2024-12-01", "2025-01-01"),
])
def test_month_and_year_uses_exact_month_bounds(monkeypatch, tmp_path, question, start, end):
    _database(monkeypatch, tmp_path)
    client = FakeClient([
        {"sql": f"SELECT SUM(total_amount) FROM orders WHERE order_date >= '{start}' AND order_date < '{end}'"},
        {"answer_value": 40, "answer": "The monthly total is 40."},
    ])
    result = sql_assistant.SqlAssistant(client).ask(question)
    assert start in result["sql"] and end in result["sql"]
    assert result["answer_value"] in (None, 40, 40.0)
    sql_assistant.check_sql(result["sql"])


def test_month_filter_rejects_full_year_and_repairs_without_weakening_read_only(monkeypatch, tmp_path):
    _database(monkeypatch, tmp_path)
    client = FakeClient([
        {"sql": "SELECT SUM(total_amount) FROM orders WHERE order_date >= '2024-01-01' AND order_date < '2025-01-01'"},
        {"sql": "SELECT SUM(total_amount) FROM orders WHERE order_date >= '2024-01-01' AND order_date < '2024-02-01'"},
        {"answer_value": 40, "answer": "January total is 40."},
    ])
    result = sql_assistant.SqlAssistant(client).ask("What was total revenue in January 2024?")
    assert "2024-02-01" in result["sql"]
    assert len(result["steps"][0]["attempts"]) == 2
    assert "Requested-month filter" in client.messages[1][-1]["content"]
    sql_assistant.check_sql(result["sql"])


def test_ordinary_aggregate_question_still_works(monkeypatch, tmp_path):
    _database(monkeypatch, tmp_path)
    client = FakeClient([
        {"sql": "SELECT SUM(total_amount) FROM orders WHERE status <> 'cancelled'"},
        {"answer_value": 150, "answer": "Total sales are 150."},
    ])

    result = sql_assistant.SqlAssistant(client).ask("What are total sales?")
    assert result["answer_value"] == 150
    assert "GROUP BY" not in client.messages[0][0]["content"]


def test_calendar_year_uses_bounded_date_range_and_rejects_like(monkeypatch, tmp_path):
    _database(monkeypatch, tmp_path)
    client = FakeClient([
        {"sql": "SELECT SUM(total_amount) FROM orders WHERE order_date LIKE '2024-%'"},
        {"sql": "SELECT SUM(total_amount) FROM orders WHERE order_date >= '2024-01-01' AND order_date < '2025-01-01'"},
        {"answer_value": 130, "answer": "Total revenue was 130."},
    ])

    result = sql_assistant.SqlAssistant(client).ask("What was total revenue from orders placed in 2024?")

    assert result["answer_value"] == 130
    assert "order_date >= '2024-01-01'" in result["sql"]
    assert "order_date < '2025-01-01'" in result["sql"]
    assert "LIKE" not in result["sql"].upper()
    sql_assistant.check_sql(result["sql"])
    assert len(result["steps"][0]["attempts"]) == 2


def test_delivered_order_count_does_not_include_shipped_orders(monkeypatch, tmp_path):
    engine = _database(monkeypatch, tmp_path)
    with engine.begin() as con:
        con.execute(text("INSERT INTO orders VALUES (4,'C-1','2024-06-01',25,'shipped')"))
    client = FakeClient([
        {"sql": "SELECT COUNT(*) FROM orders WHERE status IN ('delivered', 'shipped')"},
        {"sql": "SELECT COUNT(*) FROM orders WHERE status = 'delivered'"},
        {"answer_value": 3, "answer": "There are 3 delivered orders."},
    ])

    result = sql_assistant.SqlAssistant(client).ask("How many orders have been delivered?")

    assert result["answer_value"] == 3
    assert result["sql"] == "SELECT COUNT(*) FROM orders WHERE status = 'delivered'"
    assert len(result["steps"][0]["attempts"]) == 2
    assert "do not include shipped orders" in client.messages[1][-1]["content"]


def test_non_cancelled_ranking_repairs_contradictory_status_filters(monkeypatch, tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'status-ranking.sqlite'}")
    with engine.begin() as con:
        con.execute(text("CREATE TABLE products (product_id INTEGER PRIMARY KEY, category TEXT NOT NULL)"))
        con.execute(text("CREATE TABLE orders (order_id INTEGER PRIMARY KEY, status TEXT NOT NULL)"))
        con.execute(text("CREATE TABLE order_items (order_id INTEGER, product_id INTEGER, quantity INTEGER)"))
        con.execute(text("INSERT INTO products VALUES (1,'Spices'),(2,'Tea')"))
        con.execute(text("INSERT INTO orders VALUES (1,'delivered'),(2,'shipped'),(3,'cancelled')"))
        con.execute(text("INSERT INTO order_items VALUES (1,1,3),(2,2,2),(3,2,100)"))
    monkeypatch.setattr(sql_assistant, "engine", engine)
    client = FakeClient([
        {"sql": "SELECT p.category FROM products p JOIN order_items i ON i.product_id=p.product_id "
                "JOIN orders o ON o.order_id=i.order_id WHERE o.status='delivered' AND "
                "o.status='shipped' GROUP BY p.category ORDER BY SUM(i.quantity) DESC LIMIT 1"},
        {"sql": "SELECT p.category FROM products p JOIN order_items i ON i.product_id=p.product_id "
                "JOIN orders o ON o.order_id=i.order_id WHERE o.status <> 'cancelled' "
                "GROUP BY p.category ORDER BY SUM(i.quantity) DESC LIMIT 1"},
        {"answer_value": "Spices", "answer": "Spices sold the most units."},
    ])

    result = sql_assistant.SqlAssistant(client).ask(
        "Which product category sold the most units in non-cancelled orders?"
    )

    assert result["answer_value"] == "Spices"
    assert "status <> 'cancelled'" in result["sql"]
    assert len(result["steps"][0]["attempts"]) == 2
    assert "Contradictory order status" in client.messages[1][-1]["content"]
