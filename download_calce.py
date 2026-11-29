"""Download CALCE CS2_35..CS2_38 (1C cycling) into ./calce_data
Run on your own computer:  python download_calce.py
Data source: CALCE Battery Group, University of Maryland
https://web.calce.umd.edu/batteries/data/
When publishing, cite the CALCE database and the CALCE articles it lists.
"""
import os
import urllib.request

BASE = "https://web.calce.umd.edu/batteries/data/"
CELLS = ["CS2_35", "CS2_36", "CS2_37", "CS2_38"]
os.makedirs("calce_data", exist_ok=True)

for c in CELLS:
    dst = os.path.join("calce_data", c + ".zip")
    if os.path.exists(dst):
        print("skip", dst)
        continue
    print("downloading", c, "...")
    urllib.request.urlretrieve(BASE + c + ".zip", dst)
    print("saved", dst, os.path.getsize(dst) // 1024, "KB")
print("done")
