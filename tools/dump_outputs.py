"""Print text outputs of an executed notebook (for verification and report writing)."""
import sys, re, nbformat
nb = nbformat.read(sys.argv[1], as_version=4)
errors = 0
for i, c in enumerate(nb.cells):
    if c.cell_type != "code":
        continue
    for o in c.get("outputs", []):
        if o.output_type == "error":
            errors += 1
            print(f"[cell {i}] ERROR {o.ename}: {o.evalue}")
        elif o.output_type == "stream":
            print(f"[cell {i}] {o.text.strip()[:3000]}")
        elif "text/plain" in o.get("data", {}) and "image/png" not in o.get("data", {}):
            print(f"[cell {i}] {o['data']['text/plain'][:3000]}")
print("ERRORS:", errors)
