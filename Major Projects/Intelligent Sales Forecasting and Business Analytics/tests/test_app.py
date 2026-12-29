"""Automated Flask smoke test for Intelligent Sales Forecasting and Business Analytics."""
import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import app as app_mod

def run():
    client = app_mod.app.test_client()
    assert client.get("/").status_code == 200
    h = client.get("/api/health"); assert h.status_code == 200 and h.get_json()["status"] == "ok"
    s = client.get("/api/summary"); assert s.status_code == 200 and "primary_metric" in s.get_json()
    d = client.get("/api/data?limit=5"); assert d.status_code == 200 and len(d.get_json()["rows"]) == 5
    pr = client.post("/api/predict", json={}); assert pr.status_code == 200 and "display" in pr.get_json()
    ex = client.get("/api/export"); assert ex.status_code == 200 and "text/csv" in ex.content_type
    print("PASS: Intelligent Sales Forecasting and Business Analytics (port 7011)")

if __name__ == "__main__":
    run()
