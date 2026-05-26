#!/usr/bin/env python3
"""Download Real Public Datasets for CanonExportBench."""
import csv, json, os, sys, time, urllib.request
from pathlib import Path

ROOT = Path(__file__).parent.parent
RAW = ROOT / "raw_data"

def dl(url, path, desc=""):
    print(f"  DL: {desc}")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=60) as r:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "wb") as f:
                f.write(r.read())
        print(f"    OK ({os.path.getsize(path)//1024}KB)")
        return True
    except Exception as e:
        print(f"    FAIL: {e}")
        return False

def world_bank():
    print("\n[1/4] World Bank")
    d = str(RAW / "worldbank")
    os.makedirs(d, exist_ok=True)
    inds = {"NY.GDP.MKTP.CD":"GDP","SP.POP.TOTL":"Pop","SL.UEM.TOTL.ZS":"Unemp",
            "FP.CPI.TOTL.ZG":"CPI","NY.GDP.PCAP.CD":"GDPpc","SP.URB.TOTL.IN.ZS":"Urban"}
    cs = "CHN;USA;JPN;DEU;GBR;FRA;IND;BRA;KOR;AUS"
    recs = []
    for code, nm in inds.items():
        url = f"http://api.worldbank.org/v2/country/{cs}/indicator/{code}?date=2015:2023&format=json&per_page=500"
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent":"M/5"}), timeout=30) as r:
                data = json.loads(r.read())
            if isinstance(data, list) and len(data) > 1:
                for x in data[1]:
                    if x.get("value") is not None:
                        recs.append({"country":x["country"]["value"],"code":x.get("countryiso3code",""),
                                     "indicator":nm,"year":int(x["date"]),"value":x["value"]})
                print(f"    {nm}: OK")
            time.sleep(0.3)
        except Exception as e:
            print(f"    {nm}: {e}")
    if recs:
        with open(f"{d}/indicators.json","w",encoding="utf-8") as f:
            json.dump(recs, f, ensure_ascii=False, indent=2)
        with open(f"{d}/indicators.csv","w",encoding="utf-8",newline="") as f:
            w = csv.DictWriter(f, fieldnames=recs[0].keys())
            w.writeheader()
            w.writerows(recs)
        with open(f"{d}/meta.json","w") as f:
            json.dump({"source":"WorldBank","license":"CC-BY-4.0","n":len(recs)}, f, indent=2)
    print(f"  Total: {len(recs)}")
    return len(recs)

def nyc():
    print("\n[2/4] NYC Open Data")
    d = str(RAW / "nyc_open_data")
    os.makedirs(d, exist_ok=True)
    apis = [("311","https://data.cityofnewyork.us/resource/erm2-nwe9.json?$limit=500"),
            ("collisions","https://data.cityofnewyork.us/resource/h9gi-nx95.json?$limit=500"),
            ("restaurants","https://data.cityofnewyork.us/resource/43nn-pn8j.json?$limit=500")]
    tot = 0
    for nm, url in apis:
        try:
            with urllib.request.urlopen(urllib.request.Request(url,headers={"User-Agent":"M/5"}),timeout=30) as r:
                data = json.loads(r.read())
            with open(f"{d}/{nm}.json","w",encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            if data and isinstance(data, list):
                with open(f"{d}/{nm}.csv","w",encoding="utf-8",newline="") as f:
                    w = csv.DictWriter(f, fieldnames=data[0].keys(), extrasaction="ignore")
                    w.writeheader()
                    w.writerows(data)
            print(f"    {nm}: {len(data)}")
            tot += len(data)
            time.sleep(1)
        except Exception as e:
            print(f"    {nm}: {e}")
    with open(f"{d}/meta.json","w") as f:
        json.dump({"source":"NYC","license":"PD","n":tot}, f, indent=2)
    return tot

def rein():
    print("\n[3/4] REIN")
    d = str(RAW / "rein")
    os.makedirs(d, exist_ok=True)
    base = "https://raw.githubusercontent.com/mohamedyd/rein-benchmark/master/datasets"
    n = 0
    for ds in ["beers","flights","hospital","rayyan"]:
        for v in ["dirty","clean"]:
            if dl(f"{base}/{ds}/{v}.csv", f"{d}/{ds}_{v}.csv", f"{ds}/{v}"):
                n += 1
            time.sleep(0.3)
    with open(f"{d}/meta.json","w") as f:
        json.dump({"source":"REIN","license":"MIT","files":n}, f, indent=2)
    return n

def wdc():
    print("\n[4/4] WDC SOTAB")
    d = str(RAW / "wdc_smb")
    os.makedirs(d, exist_ok=True)
    ok = dl("https://pages.cs.uni-paderborn.de/eis/SOTAB/CTA_Training.zip", f"{d}/CTA.zip", "SOTAB CTA")
    if ok:
        import zipfile
        try:
            with zipfile.ZipFile(f"{d}/CTA.zip") as z:
                z.extractall(f"{d}/CTA")
            print("    Extracted")
        except Exception as e:
            print(f"    Extract fail: {e}")
    with open(f"{d}/meta.json","w") as f:
        json.dump({"source":"WDC","license":"Academic"}, f, indent=2)
    return 1 if ok else 0

if __name__ == "__main__":
    print("="*60)
    print("  Downloading Real Datasets")
    print("="*60)
    r = {"world_bank": world_bank(), "nyc": nyc(), "rein": rein(), "wdc": wdc()}
    print("\nSummary:", r)
