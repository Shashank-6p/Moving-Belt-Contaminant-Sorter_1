"""Summarise efficiency_log.csv -> numbers for TEST_REPORT.md.   Usage: python analyze_log.py [efficiency_log.csv]"""
import csv, sys, statistics as st
rows = list(csv.DictReader(open(sys.argv[1] if len(sys.argv) > 1 else "efficiency_log.csv")))
f = lambda k: [float(r[k]) for r in rows]
inf = sorted(f("InferenceMs")); n = len(inf)
print(f"Frames: {n}")
print(f"Inference ms  mean {st.mean(inf):.2f} | median {st.median(inf):.2f} | p95 {inf[int(n*.95)-1]:.2f} | max {inf[-1]:.2f}")
print(f"Loop FPS      mean {st.mean(f('LoopFps')):.1f}")
belt = [b for b in f("BeltSpeedPxPerSec") if b > 0]
if belt: print(f"Belt speed    mean {st.mean(belt):.0f} px/s")
print(f"Suction fires {sum(r['SuctionFired']=='True' for r in rows)} | missed ejections {rows[-1]['MissedTotal']}")
print(f"Frames with >=1 contaminant: {sum(int(r['Contaminants'])>0 for r in rows)}")
