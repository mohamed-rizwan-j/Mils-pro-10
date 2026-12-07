import json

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
