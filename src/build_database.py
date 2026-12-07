"""Validate the original Midstone 2 CSVs and build data/midstone2.db safely."""
from __future__ import annotations
import csv, hashlib, json, re
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from sqlalchemy import (Boolean, Column, Date, ForeignKey, Integer, MetaData,
                        Numeric, String, Table, create_engine, inspect, text)
from sqlalchemy.engine import URL
from src.config import ROOT

RAW=ROOT/"data"/"raw"; DB=ROOT/"data"/"midstone2.db"
SPECS={
 "regions":("regions.csv",{"region_id":String(8),"region_name":String(80),"sales_head":String(120),"target_2024":Numeric(12,2)},["region_id"]),
 "customers":("customers.csv",{"customer_id":String(12),"company_name":String(180),"country":String(80),"city":String(100),"region_id":String(8),"segment":String(40),"joined_on":Date()},["customer_id"]),
 "products":("products.csv",{"product_id":String(12),"product_name":String(150),"category":String(80),"list_price":Numeric(12,2)},["product_id"]),
 "orders":("orders.csv",{"order_id":String(16),"customer_id":String(12),"order_date":Date(),"status":String(24),"sales_channel":String(40),"total_amount":Numeric(12,2)},["order_id"]),
 "order_items":("order_items.csv",{"order_item_id":Integer(),"order_id":String(16),"product_id":String(12),"quantity":Integer(),"unit_price":Numeric(12,2),"line_total":Numeric(12,2)},["order_item_id"]),
}
EXPECTED={"regions":["region_id","region_name","sales_head","target_2024"],"customers":["customer_id","company_name","country","city","region_id","segment","joined_on"],"products":["product_id","product_name","category","list_price"],"orders":["order_id","customer_id","order_date","status","sales_channel","total_amount"],"order_items":["order_item_id","order_id","product_id","quantity","unit_price","line_total"]}

def _read(name):
 p=RAW/name
 if not p.is_file(): raise FileNotFoundError(f"Required original dataset file missing: {p}")
 with p.open(encoding="utf-8-sig",newline="") as f:
  reader=csv.DictReader(f)
  if reader.fieldnames != EXPECTED[Path(name).stem]: raise ValueError(f"Unexpected columns in {p}: {reader.fieldnames}")
  rows=[]
  for row in reader:
   rows.append({k:(v.strip() if isinstance(v,str) else v) for k,v in row.items()})
 return rows

def _date(s):
 for fmt in ("%Y-%m-%d","%d/%m/%Y"):
  try:return datetime.strptime(s,fmt).date()
  except ValueError:pass
 raise ValueError(f"Unrecognized date: {s!r}")

def load_clean_data():
 report={}; data={}
 for table,(filename,_,_) in SPECS.items():
  raw=_read(filename); seen=set(); clean=[]; duplicates=0; missing=0
  for row in raw:
   if any(v is None or v=="" for v in row.values()):missing+=1
   key=tuple(row.values())
   if key in seen:duplicates+=1; continue
   seen.add(key); clean.append(row)
  report[table]={"source_rows":len(raw),"exact_duplicates":duplicates,"missing_value_rows":missing,"loaded_rows":len(clean)}
  data[table]=clean
 for table,field in (("customers","joined_on"),("orders","order_date")):
  for r in data[table]:r[field]=_date(r[field])
 for table,fields in {"regions":["target_2024"],"products":["list_price"],"orders":["total_amount"],"order_items":["unit_price","line_total"],"customers":[],"regions":[],"order_items":["quantity"]}.items():
  for row in data[table]:
   for field in fields: row[field]=Decimal(row[field]) if field in {"target_2024","list_price","total_amount","unit_price","line_total"} else int(row[field])
 return data,report

def _validate(data):
 ids={t:{r[SPECS[t][2][0]] for r in rows} for t,rows in data.items()}
 checks=[("customers.region_id",[r["region_id"] for r in data["customers"]],ids["regions"]),("orders.customer_id",[r["customer_id"] for r in data["orders"]],ids["customers"]),("order_items.order_id",[r["order_id"] for r in data["order_items"]],ids["orders"]),("order_items.product_id",[r["product_id"] for r in data["order_items"]],ids["products"])]
 bad={name:sorted(set(vals)-parent) for name,vals,parent in checks if set(vals)-parent}
 if bad: raise ValueError(f"Foreign key violations: {bad}")
 if len(ids["customers"])!=len(data["customers"]):raise ValueError("Duplicate customer primary keys remain after exact-row deduplication.")
 if len(data["customers"])!=128:raise ValueError(f"Expected 128 cleaned customers per data dictionary; got {len(data['customers'])}.")

def build():
 data,report=load_clean_data();_validate(data)
 if DB.exists():
  with DB.open("rb") as f: header=f.read(16)
  if header.startswith(b"SQLite format 3"):
   check=create_engine(URL.create("sqlite",database=str(DB)))
   with check.connect() as c: tables=inspect(c).get_table_names()
   if all(t in tables for t in SPECS): raise FileExistsError(f"Valid database already exists; refusing to overwrite: {DB}")
  raise FileExistsError(f"Database path already exists; refusing to overwrite: {DB}")
 md=MetaData(); tables={}
 for name,(_,cols,pk) in SPECS.items():
  columns=[Column(col,typ,primary_key=(col in pk),nullable=False) for col,typ in cols.items()]
  # attach explicit FK constraints to proper local columns
  if name=="customers": columns[4].append_foreign_key(ForeignKey("regions.region_id"))
  if name=="orders": columns[1].append_foreign_key(ForeignKey("customers.customer_id"))
  if name=="order_items":
   columns[1].append_foreign_key(ForeignKey("orders.order_id"));columns[2].append_foreign_key(ForeignKey("products.product_id"))
  tables[name]=Table(name,md,*columns)
 engine=create_engine(URL.create("sqlite",database=str(DB)))
 try:
  with engine.begin() as conn:
   conn.exec_driver_sql("PRAGMA foreign_keys=ON");md.create_all(conn)
   for name,rows in data.items(): conn.execute(tables[name].insert(),rows)
   if conn.exec_driver_sql("PRAGMA foreign_key_check").fetchall():raise ValueError("SQLite foreign_key_check reported violations")
 except Exception:
  if DB.exists(): DB.unlink()
  raise
 print(json.dumps({"database":str(DB),"row_counts":report},indent=2));return report

if __name__=="__main__":build()
