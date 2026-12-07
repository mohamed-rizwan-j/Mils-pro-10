"""Print direct SQL verification results from the integrated database."""
from sqlalchemy import create_engine, text
from src.config import ROOT

engine=create_engine(f"sqlite:///{(ROOT/'data'/'midstone2.db').as_posix()}")
QUERIES={
 "Germany 2024 revenue":"""SELECT ROUND(COALESCE(SUM(o.total_amount),0),2) FROM orders o JOIN customers c ON c.customer_id=o.customer_id WHERE TRIM(c.country)='Germany' AND o.order_date >= '2024-01-01' AND o.order_date < '2025-01-01'""",
 "Germany 2023 revenue":"""SELECT ROUND(COALESCE(SUM(o.total_amount),0),2) FROM orders o JOIN customers c ON c.customer_id=o.customer_id WHERE TRIM(c.country)='Germany' AND o.order_date >= '2023-01-01' AND o.order_date < '2024-01-01'""",
 "Top product Germany 2023":"""SELECT p.product_name,ROUND(SUM(oi.line_total),2) AS revenue FROM order_items oi JOIN orders o ON o.order_id=oi.order_id JOIN customers c ON c.customer_id=o.customer_id JOIN products p ON p.product_id=oi.product_id WHERE TRIM(c.country)='Germany' AND o.order_date >= '2023-01-01' AND o.order_date < '2024-01-01' AND o.status <> 'cancelled' GROUP BY p.product_id,p.product_name ORDER BY revenue DESC LIMIT 1""",
}
with engine.connect() as c:
 print("counts:",{t:c.execute(text(f"SELECT COUNT(*) FROM {t}")).scalar_one() for t in ("regions","customers","products","orders","order_items")})
 print("foreign_key_check:",c.exec_driver_sql("PRAGMA foreign_key_check").fetchall())
 for label,sql in QUERIES.items(): print(label+":",c.execute(text(sql)).fetchone())
