"""Exit successfully only when large-sample V3 validation clears the gate."""
import argparse,json

p=argparse.ArgumentParser();p.add_argument("path");p.add_argument("--minimum",type=float,default=.20)
a=p.parse_args()
with open(a.path) as f:report=json.load(f)
score=float(report["score"])
print(f"validation_score={score:.6f} minimum={a.minimum:.6f}",flush=True)
raise SystemExit(0 if score>=a.minimum else 1)
