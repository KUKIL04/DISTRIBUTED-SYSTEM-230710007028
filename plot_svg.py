import csv

procs, speedups, efficiencies = [], [], []
with open("results.csv", newline="") as f:
    for row in csv.DictReader(f):
        procs.append(int(row["Processes"]))
        speedups.append(float(row["Speedup"]))
        efficiencies.append(float(row["Efficiency_pct"]))

max_p = max(procs)
max_s = max(max_p, max(speedups))
w, h = 1000, 440

def sx1(p): return 75 + (p / max_p) * 375
def sy1(s): return 370 - (s / max_s) * 300
def sx2(p): return 565 + (p / max_p) * 375
def sy2(e): return 370 - (e / 110.0) * 300

lines = [
    f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" style="background:#fff;font-family:sans-serif">',
    '<text x="500" y="28" text-anchor="middle" font-size="18" font-weight="bold" fill="#222">MPI Matrix Multiplication Scaling Report</text>',
]

# Panel titles & axes
for tx, title, ylab in [(262, "Speedup vs. Ideal", "Speedup (x)"), (752, "Parallel Efficiency (%)", "Efficiency (%)")]:
    lines.append(f'<text x="{tx}" y="52" text-anchor="middle" font-size="14" font-weight="bold" fill="#333">{title}</text>')
    lines.append(f'<text x="{tx}" y="420" text-anchor="middle" font-size="12" fill="#444">MPI Processes</text>')
    lx = 75 if tx < 500 else 565
    lines.append(f'<line x1="{lx}" y1="70" x2="{lx}" y2="370" stroke="#444" stroke-width="1.5"/>')
    lines.append(f'<line x1="{lx}" y1="370" x2="{lx+375}" y2="370" stroke="#444" stroke-width="1.5"/>')
    lines.append(f'<text x="{lx-45}" y="220" text-anchor="middle" font-size="12" fill="#444" transform="rotate(-90 {lx-45},220)">{ylab}</text>')

# Gridlines & ticks
for v in range(0, int(max_s) + 1, max(1, int(max_s // 4))):
    y = sy1(v)
    lines.append(f'<line x1="75" y1="{y:.1f}" x2="450" y2="{y:.1f}" stroke="#e5e5e5" stroke-dasharray="3,3"/>')
    lines.append(f'<text x="67" y="{y+4:.1f}" text-anchor="end" font-size="11" fill="#555">{v}x</text>')

for v in [0, 25, 50, 75, 100]:
    y = sy2(v)
    lines.append(f'<line x1="565" y1="{y:.1f}" x2="940" y2="{y:.1f}" stroke="#e5e5e5" stroke-dasharray="3,3"/>')
    lines.append(f'<text x="557" y="{y+4:.1f}" text-anchor="end" font-size="11" fill="#555">{v}%</text>')

for p in procs:
    for x in (sx1(p), sx2(p)):
        lines.append(f'<line x1="{x:.1f}" y1="370" x2="{x:.1f}" y2="375" stroke="#444"/>')
        lines.append(f'<text x="{x:.1f}" y="392" text-anchor="middle" font-size="11" fill="#555">{p}</text>')

# Ideal speedup dashed line
lines.append(f'<line x1="{sx1(0):.1f}" y1="{sy1(0):.1f}" x2="{sx1(max_p):.1f}" y2="{sy1(max_p):.1f}" stroke="#999" stroke-width="1.5" stroke-dasharray="6,4"/>')

# Measured speedup polyline + points
pts1 = " ".join(f"{sx1(p):.1f},{sy1(s):.1f}" for p, s in zip(procs, speedups))
lines.append(f'<polyline fill="none" stroke="#1f77b4" stroke-width="2.5" points="{pts1}"/>')
for p, s in zip(procs, speedups):
    x, y = sx1(p), sy1(s)
    lines.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="#1f77b4"/>')
    lines.append(f'<text x="{x:.1f}" y="{y-10:.1f}" text-anchor="middle" font-size="11" fill="#1f77b4" font-weight="bold">{s:.2f}x</text>')

# Efficiency polyline + points
pts2 = " ".join(f"{sx2(p):.1f},{sy2(e):.1f}" for p, e in zip(procs, efficiencies))
lines.append(f'<polyline fill="none" stroke="#2ca02c" stroke-width="2.5" points="{pts2}"/>')
for p, e in zip(procs, efficiencies):
    x, y = sx2(p), sy2(e)
    lines.append(f'<rect x="{x-4:.1f}" y="{y-4:.1f}" width="8" height="8" fill="#2ca02c"/>')
    lines.append(f'<text x="{x:.1f}" y="{y-10:.1f}" text-anchor="middle" font-size="11" fill="#2ca02c" font-weight="bold">{e:.1f}%</text>')

# Legend for left panel
lines.append('<line x1="95" y1="85" x2="120" y2="85" stroke="#1f77b4" stroke-width="2.5"/><text x="126" y="89" font-size="11" fill="#333">Measured Speedup</text>')
lines.append('<line x1="95" y1="103" x2="120" y2="103" stroke="#999" stroke-width="1.5" stroke-dasharray="6,4"/><text x="126" y="107" font-size="11" fill="#333">Ideal Linear</text>')
lines.append('</svg>')

with open("scaling_report.svg", "w") as f:
    f.write("\n".join(lines))
print("Saved scaling_report.svg")
