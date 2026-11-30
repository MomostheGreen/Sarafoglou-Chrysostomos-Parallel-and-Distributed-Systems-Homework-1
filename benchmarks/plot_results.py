import csv
import matplotlib.pyplot as plt

# 1. Leaf capacity sweep plot
with open("benchmarks/leaf_sweep.csv", newline="") as f:
    leaf = list(csv.DictReader(f))

m_vals = [int(r["leaf_cap"]) for r in leaf]
t_tot  = [float(r["t_total"]) for r in leaf]
t_bh   = [float(r["t_bh"]) for r in leaf]
t_tree = [float(r["t_build"]) + float(r["t_com"]) for r in leaf]

fig, ax = plt.subplots(figsize=(6.5, 4))
ax.plot(m_vals, t_tot, "o-", color="#1f77b4", label="Total Time (s)")
ax.plot(m_vals, t_bh, "s--", color="#ff7f0e", label="Barnes-Hut Walk (s)")
ax.plot(m_vals, t_tree, "^:", color="#2ca02c", label="Build + COM (s)")
ax.set_xscale("log", base=2)
ax.set_xticks(m_vals)
ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
ax.set_xlabel("Leaf Capacity (m)")
ax.set_ylabel("Runtime (seconds)")
ax.set_title("coPapersDBLP: Runtime vs. Leaf Capacity m (12 Threads)")
ax.grid(True, alpha=0.3)
ax.legend()
plt.tight_layout()
plt.savefig("benchmarks/fig_leaf_sweep.png", dpi=300)
plt.close()

# 2. Thread scaling speedup across graphs and models
with open("benchmarks/scaling.csv", newline="") as f:
    rows = list(csv.DictReader(f))

graphs = ["k49_norm_10NN", "com-Amazon", "coPapersDBLP"]
models = [("omp", "OpenMP", "o-"), ("cilk", "OpenCilk", "s--"), ("pthread", "Pthreads", "^:")]

fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=False)
for ax, g in zip(axes, graphs):
    t_seq = [float(r["t_total"]) for r in rows if r["graph"] == g and r["model"] == "seq"][0]
    for m_key, m_label, style in models:
        msub = sorted([r for r in rows if r["graph"] == g and r["model"] == m_key],
                      key=lambda r: int(r["threads"]))
        threads = [int(r["threads"]) for r in msub]
        speedup = [t_seq / float(r["t_total"]) for r in msub]
        ax.plot(threads, speedup, style, label=m_label)
    ax.plot([1, 2, 4, 6], [1, 2, 4, 6], "k:", alpha=0.4, label="Ideal (1-6 cores)")
    ax.set_title(g)
    ax.set_xlabel("Threads / Workers (p)")
    ax.set_xticks([1, 2, 4, 6, 8, 12])
    ax.grid(True, alpha=0.3)
axes[0].set_ylabel("Speedup vs. Sequential")
axes[2].legend()
plt.tight_layout()
plt.savefig("benchmarks/fig_scaling.png", dpi=300)
plt.close()

# 3. Phase breakdown at 1 vs 12 threads on coPapersDBLP
dblp = [r for r in rows if r["graph"] == "coPapersDBLP" and int(r["threads"]) in (1, 12)]
labels = [f"{r['model']}\n(p={r['threads']})" for r in dblp]
phases = ["t_P", "t_Fattr", "t_build", "t_com", "t_bh"]
phase_names = ["1. Compute P", "2. Fattr", "3. Tree Build", "4. Centers of Mass", "5. Barnes-Hut Walk"]

fig, ax = plt.subplots(figsize=(7.5, 4.2))
bottom = [0.0] * len(dblp)
for col, name in zip(phases, phase_names):
    vals = [float(r[col]) for r in dblp]
    ax.bar(labels, vals, bottom=bottom, label=name)
    bottom = [b + v for b, v in zip(bottom, vals)]
ax.set_ylabel("Time (seconds)")
ax.set_title("coPapersDBLP: Phase Breakdown (1 Thread vs. 12 Threads)")
ax.legend()
ax.grid(True, axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig("benchmarks/fig_phases.png", dpi=300)
plt.close()
print("Saved benchmarks/fig_leaf_sweep.png, fig_scaling.png, and fig_phases.png")
