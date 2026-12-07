import json
from sqlalchemy import create_engine, inspect, text
from src.build_database import DB

def test_database_tables_and_foreign_keys():
    assert DB.is_file()
    engine=create_engine(f"sqlite:///{DB.as_posix()}")
    assert set(inspect(engine).get_table_names()) >= {"regions","customers","products","orders","order_items"}
    with engine.connect() as c:
        assert c.exec_driver_sql("PRAGMA foreign_key_check").fetchall()==[]
        assert c.execute(text("SELECT COUNT(*) FROM customers")).scalar_one()==128

def test_direct_revenue_results_are_real_database_rows():
    engine=create_engine(f"sqlite:///{DB.as_posix()}")
    with engine.connect() as c:
        row=c.execute(text("SELECT SUM(o.total_amount) FROM orders o JOIN customers c USING(customer_id) WHERE c.country='Germany' AND o.order_date >= '2024-01-01' AND o.order_date < '2025-01-01'")).scalar_one()
        assert row is not None
        row=c.execute(text("SELECT SUM(o.total_amount) FROM orders o JOIN customers c USING(customer_id) WHERE c.country='Germany' AND o.order_date >= '2023-01-01' AND o.order_date < '2024-01-01'")).scalar_one()
        assert row is not None

def test_sql_chat_output_is_json_when_present():
    path=DB.parent.parent/"g07_sql_chat.json"
    assert path.exists()
    turns=json.loads(path.read_text(encoding="utf8"))["turns"]
    assert [x["id"] for x in turns]==["t1","t2","t3"]
    assert "germany" in turns[1]["sql"].casefold()
    assert "germany" in turns[2]["sql"].casefold()
    assert "2023-01-01" in turns[2]["sql"] and "2024-01-01" in turns[2]["sql"]
    engine=create_engine(f"sqlite:///{DB.as_posix()}")
    with engine.connect() as c:
        for i,start,end in ((0,"2024-01-01","2025-01-01"),(1,"2023-01-01","2024-01-01")):
            expected=c.execute(text("SELECT ROUND(SUM(o.total_amount),2) FROM orders o JOIN customers c USING(customer_id) WHERE c.country='Germany' AND o.order_date >= :start AND o.order_date < :end"),{"start":start,"end":end}).scalar_one()
            assert turns[i]["answer_value"]==expected
        top=c.execute(text("SELECT p.product_name FROM order_items oi JOIN products p USING(product_id) JOIN orders o USING(order_id) JOIN customers c USING(customer_id) WHERE c.country='Germany' AND o.order_date >= '2023-01-01' AND o.order_date < '2024-01-01' AND o.status <> 'cancelled' GROUP BY p.product_name ORDER BY SUM(oi.line_total) DESC LIMIT 1")).scalar_one()
        assert turns[2]["answer_value"]==top
