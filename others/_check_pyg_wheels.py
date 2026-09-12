import re
import urllib.request

for torch_ver in ["2.13.0+cu126", "2.12.0+cu126", "2.11.0+cu126", "2.6.0+cu126"]:
    url = f"https://data.pyg.org/whl/torch-{torch_ver}.html"
    try:
        html = urllib.request.urlopen(url, timeout=30).read().decode("utf-8", "ignore")
        scatter = [w for w in re.findall(r'torch_scatter[^"]+\.whl', html) if "cp313" in w and "win_amd64" in w]
        sparse = [w for w in re.findall(r'torch_sparse[^"]+\.whl', html) if "cp313" in w and "win_amd64" in w]
        print(f"{torch_ver}: scatter={len(scatter)} sparse={len(sparse)}")
        if scatter:
            print(f"  scatter example: {scatter[0]}")
        if sparse:
            print(f"  sparse example: {sparse[0]}")
    except Exception as exc:
        print(f"{torch_ver}: ERR {exc}")
