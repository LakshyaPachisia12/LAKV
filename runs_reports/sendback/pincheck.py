import re, sys, importlib.metadata as md
bad = 0
for line in open("requirements.txt", encoding="utf-8"):
    m = re.match(r"^([A-Za-z0-9_.\-]+)==([^\s#]+)", line.strip())
    if not m: continue
    name, want = m.groups()
    try: have = md.version(name)
    except md.PackageNotFoundError: have = None
    ok = have is not None and have.split("+")[0] == want
    bad += not ok
    print(f"{'OK  ' if ok else 'FAIL'} {name}: pinned {want}, installed {have}")
import torch
print("torch build:", torch.__version__, "| CUDA runtime:", torch.version.cuda, "| cuda available:", torch.cuda.is_available())
if torch.cuda.is_available(): print("GPU:", torch.cuda.get_device_name(0), "| memory GB:", round(torch.cuda.get_device_properties(0).total_memory/2**30, 1))
if "cu128" not in torch.__version__: print("NOTE: the recorded runs used the +cu128 build; this is", torch.__version__)
sys.exit(1 if bad or not torch.cuda.is_available() else 0)
