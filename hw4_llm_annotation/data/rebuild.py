import json
import shutil
from pathlib import Path

runs = {14: "pilot_run", 16: "collect_reviews", 18: "repeat_time"}
rows = []
for run, name in runs.items():
    for line in Path(f"{name}.jsonl").read_text().splitlines():
        row = json.loads(line)
        row.pop("reserve", None)
        rows.append(dict(row, run=run))

assert len({(r["run"], r["tag"]) for r in rows}) == len(rows)
assert all(r["status"] == 200 and "cost" in r["usage"] for r in rows)
for name in ("tuning", "prices"):
    shutil.copyfile(f"collect_reviews_{name}.json", f"{name}.json")
Path("measurements.json").write_text(json.dumps(rows, ensure_ascii=False))
