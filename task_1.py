"""
Task 1 – Elevation Graphs + Data Tables for All Trial Profiles
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
import matplotlib.ticker as ticker
import os

# ── Output directory = same folder as this script ────────────────────────────
OUT_DIR = os.path.dirname(os.path.abspath(__file__))
def out(fname):
    return os.path.join(OUT_DIR, fname)

# ── Problem data ─────────────────────────────────────────────────────────────
N          = 15
DIST       = np.arange(N) * 100
SECTION_LEN = 100
WIDTH      = 20
ORIG_ELEV  = np.array([51, 67, 61, 55, 40, 45, 20, 22, 20,
                        42, 60, 42, 25, 28, 22], dtype=float)

MAX_GRADE        = 0.05
MAX_GRADE_CHANGE = 0.06
GRADE_BEFORE_1   = +0.04
GRADE_AFTER_15   = -0.03

C_CUT, C_FILL, C_DUMP, C_BORROW = 150, 100, 70, 120

# ── Trial elevations ─────────────────────────────────────────────────────────
TRIALS = {
    "Original Terrain":                  ORIG_ELEV.tolist(),
    "Trial 1 – Naïve Flatten":           [51,56,56,52,47,44,39,34,29,34,39,37,30,26,22],
    "Trial 2 – Gradual Descent":         [51,55,55,53,48,44,39,35,31,36,41,38,31,26,22],
    "Trial 3 – Targeted Correction":     [51,56,57,54,49,44,39,34,31,36,41,38,31,26,22],
    "Trial 4 – Cut-Biased Profile":      [51,54,54,51,46,43,38,33,30,35,40,37,30,26,22],
    "Trial 5 – Fill-Biased Profile":     [51,56,56,53,48,45,40,36,32,37,42,39,32,27,22],
    "Trial 6 – Feasible (Analytical)":   [51,49,45,41,38,35,32,29,26,25,24,23,20,22,22],
}

# ── Core functions ────────────────────────────────────────────────────────────
def compute_grades(elev):
    return np.diff(elev) / SECTION_LEN

def check_constraints(elev):
    violations, ok_grade, ok_delta = [], [], []
    grades = compute_grades(elev)
    ext    = np.concatenate(([GRADE_BEFORE_1], grades, [GRADE_AFTER_15]))
    for i, g in enumerate(grades):
        flag = abs(g) <= MAX_GRADE + 1e-9
        ok_grade.append(flag)
        if not flag:
            violations.append(f"Sec {i+1}→{i+2}: grade={g*100:+.2f}%")
    for i in range(1, N + 1):
        dg   = abs(ext[i] - ext[i-1])
        flag = dg <= MAX_GRADE_CHANGE + 1e-9
        ok_delta.append(flag)
        if not flag:
            violations.append(f"Stn {i}: Δgrade={dg*100:.2f}%")
    return len(violations) == 0, violations, ok_grade, ok_delta

def avg_end_area(elev):
    diff = elev - ORIG_ELEV
    areas = np.abs(diff) * WIDTH
    V_cut = V_fill = 0.0
    for i in range(N - 1):
        d1, d2 = diff[i], diff[i+1]
        A1, A2 = areas[i], areas[i+1]
        L = SECTION_LEN
        if d1 * d2 >= 0:
            vol = (A1 + A2) / 2 * L
            if d1 <= 0: V_cut  += vol
            else:        V_fill += vol
        else:
            x = abs(d1) / (abs(d1) + abs(d2)) * L
            v1, v2 = A1/2*x, A2/2*(L-x)
            if d1 < 0: V_cut += v1; V_fill += v2
            else:       V_fill += v1; V_cut  += v2
    return V_cut, V_fill

def total_cost(Vc, Vf):
    c = C_CUT*Vc + C_FILL*Vf
    c += C_DUMP*(Vc-Vf) if Vc > Vf else C_BORROW*(Vf-Vc)
    return c

# ── Colour palette ────────────────────────────────────────────────────────────
# Original = grey, infeasible trials = warm reds/oranges, feasible = green
COLORS = {
    "Original Terrain":                "#888888",
    "Trial 1 – Naïve Flatten":         "#E05C5C",
    "Trial 2 – Gradual Descent":       "#E07A2F",
    "Trial 3 – Targeted Correction":   "#D4A017",
    "Trial 4 – Cut-Biased Profile":    "#9B59B6",
    "Trial 5 – Fill-Biased Profile":   "#2E86C1",
    "Trial 6 – Feasible (Analytical)": "#27AE60",
}
MARKERS = {k: ("o" if k == "Original Terrain" else "s") for k in TRIALS}

# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 1 – Combined elevation overlay
# ─────────────────────────────────────────────────────────────────────────────
fig1, ax1 = plt.subplots(figsize=(14, 6))
fig1.patch.set_facecolor("#F7F9FC")
ax1.set_facecolor("#F7F9FC")

for name, elev in TRIALS.items():
    e = np.array(elev)
    lw = 2.8 if name == "Original Terrain" else 1.8
    ls = "--" if name == "Original Terrain" else "-"
    zord = 10 if name == "Original Terrain" else 5
    ax1.plot(DIST, e, color=COLORS[name], lw=lw, ls=ls, marker="o",
             markersize=5, label=name, zorder=zord)

ax1.fill_between(DIST, ORIG_ELEV, alpha=0.08, color="#888888")
ax1.set_xlabel("Distance along pipeline (m)", fontsize=12)
ax1.set_ylabel("Elevation (m)", fontsize=12)
ax1.set_title("Elevation Profiles – All Trials vs Original Terrain", fontsize=14, fontweight="bold")
ax1.set_xticks(DIST)
ax1.set_xticklabels([f"Stn {i+1}\n({int(d)}m)" for i, d in enumerate(DIST)], fontsize=7.5)
ax1.yaxis.set_minor_locator(ticker.MultipleLocator(2))
ax1.grid(True, which="major", linestyle="--", alpha=0.4)
ax1.grid(True, which="minor", linestyle=":", alpha=0.2)
ax1.legend(loc="upper right", fontsize=8.5, framealpha=0.9)
plt.tight_layout()
fig1.savefig(out("fig1_overlay.png"), dpi=150, bbox_inches="tight")
plt.close(fig1)
print("Saved fig1_overlay.png")

# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 2 – Individual subplot per trial (3×2 + extra row for Trial 6)
# ─────────────────────────────────────────────────────────────────────────────
trial_items = [(k, v) for k, v in TRIALS.items() if k != "Original Terrain"]

fig2, axes = plt.subplots(3, 2, figsize=(16, 15), sharey=False)
fig2.patch.set_facecolor("#F7F9FC")
axes_flat = axes.flatten()

for idx, (name, elev_list) in enumerate(trial_items):
    ax = axes_flat[idx]
    ax.set_facecolor("#FAFBFD")
    e  = np.array(elev_list, dtype=float)
    feasible, violations, ok_g, ok_dg = check_constraints(e)
    Vc, Vf = avg_end_area(e)
    cost   = total_cost(Vc, Vf)
    diff   = e - ORIG_ELEV

    # Fill between original and trial
    ax.fill_between(DIST, ORIG_ELEV, e,
                    where=(e < ORIG_ELEV), interpolate=True,
                    color="#E74C3C", alpha=0.25, label="Cut")
    ax.fill_between(DIST, ORIG_ELEV, e,
                    where=(e >= ORIG_ELEV), interpolate=True,
                    color="#2ECC71", alpha=0.25, label="Fill")

    # Plot lines
    ax.plot(DIST, ORIG_ELEV, color="#888888", lw=1.8, ls="--",
            marker="o", ms=5, label="Original")
    ax.plot(DIST, e, color=COLORS[name], lw=2.2,
            marker="s", ms=6, label=name.split("–")[0].strip(), zorder=5)

    # Annotate station elevation values
    for i in range(N):
        ax.annotate(f"{e[i]:.0f}", xy=(DIST[i], e[i]),
                    xytext=(0, 7), textcoords="offset points",
                    ha="center", fontsize=6.5, color=COLORS[name])

    # Feasibility badge
    badge_col  = "#27AE60" if feasible else "#E74C3C"
    badge_text = "✓ FEASIBLE" if feasible else f"✗ INFEASIBLE  ({len(violations)} violations)"
    ax.text(0.02, 0.97, badge_text, transform=ax.transAxes,
            fontsize=8, color="white", fontweight="bold",
            va="top", ha="left",
            bbox=dict(boxstyle="round,pad=0.3", facecolor=badge_col, alpha=0.9))

    # Cost annotation
    ax.text(0.98, 0.97, f"₹{cost/1e6:.2f} Cr", transform=ax.transAxes,
            fontsize=8.5, color="#1A252F", fontweight="bold",
            va="top", ha="right",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.85,
                      edgecolor="#BDC3C7"))

    ax.set_title(name, fontsize=10, fontweight="bold", color=COLORS[name])
    ax.set_xlabel("Distance (m)", fontsize=8)
    ax.set_ylabel("Elevation (m)", fontsize=8)
    ax.set_xticks(DIST)
    ax.set_xticklabels([f"{int(d)}" for d in DIST], fontsize=6.5)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(fontsize=7, loc="lower left")

# Remove unused subplot slot if odd
if len(trial_items) % 2 == 1:
    axes_flat[-1].set_visible(False)

fig2.suptitle("Individual Trial Elevation Profiles\n(Red shading = Cut | Green shading = Fill)",
              fontsize=13, fontweight="bold", y=1.01)
plt.tight_layout()
fig2.savefig(out("fig2_individual.png"), dpi=150, bbox_inches="tight")
plt.close(fig2)
print("Saved fig2_individual.png")

# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 3 – Data tables for each trial (full detail)
# ─────────────────────────────────────────────────────────────────────────────
def build_table_data(name, elev_list):
    e = np.array(elev_list, dtype=float)
    feasible, violations, ok_g, ok_dg = check_constraints(e)
    grades = compute_grades(e)
    ext    = np.concatenate(([GRADE_BEFORE_1], grades, [GRADE_AFTER_15]))
    Vc, Vf = avg_end_area(e)
    cost   = total_cost(Vc, Vf)
    diff   = e - ORIG_ELEV

    rows = []
    for i in range(N):
        stn   = str(i + 1)
        dist  = str(int(DIST[i]))
        orig  = f"{ORIG_ELEV[i]:.1f}"
        new_e = f"{e[i]:.1f}"
        d     = diff[i]
        chg   = f"{d:+.1f}"
        op    = "FILL" if d > 1e-6 else ("CUT" if d < -1e-6 else "–")

        # Section grade (1→2, 2→3, …, 14→15) — N-1 = 14 sections
        if i < N - 1:
            g       = grades[i]
            g_str   = f"{g*100:+.2f}%"
            g_ok    = "✓" if ok_g[i] else "✗"
        else:
            g_str, g_ok = "–", "–"

        # Δgrade at this station (stations 1–15)
        dg     = abs(ext[i+1] - ext[i])
        dg_str = f"{dg*100:.2f}%"
        dg_ok  = "✓" if ok_dg[i] else "✗"

        rows.append([stn, dist, orig, new_e, chg, op,
                     g_str, g_ok, dg_str, dg_ok])
    return rows, feasible, violations, Vc, Vf, cost

COL_LABELS = ["Stn", "Dist\n(m)", "Orig\nElev (m)", "New\nElev (m)",
              "Diff\n(m)", "Op",
              "Section\nGrade", "G\nOK?",
              "ΔGrade\nat Stn", "ΔG\nOK?"]

COL_WIDTHS = [0.04, 0.06, 0.08, 0.08, 0.07, 0.06, 0.10, 0.06, 0.10, 0.06]

for t_name, t_elev in [(k,v) for k,v in TRIALS.items() if k != "Original Terrain"]:
    rows, feasible, violations, Vc, Vf, cost = build_table_data(t_name, t_elev)

    fig_t = plt.figure(figsize=(16, 9))
    fig_t.patch.set_facecolor("#F7F9FC")

    # ── Title bar ────────────────────────────────────────────────────────
    badge_col  = "#27AE60" if feasible else "#C0392B"
    badge_text = "FEASIBLE ✓" if feasible else "INFEASIBLE ✗"
    fig_t.text(0.5, 0.97,
               f"{t_name}   [{badge_text}]",
               ha="center", va="top", fontsize=14, fontweight="bold",
               color=COLORS[t_name])

    # ── Cost summary bar ─────────────────────────────────────────────────
    bal_v   = abs(Vc - Vf)
    bal_lbl = f"Dump {bal_v:,.0f} m³" if Vc >= Vf else f"Borrow {bal_v:,.0f} m³"
    summary = (f"Cut: {Vc:,.0f} m³   |   Fill: {Vf:,.0f} m³   |   "
               f"{bal_lbl}   |   Total Cost: ₹{cost:,.0f}  (₹{cost/1e6:.2f} Cr)")
    fig_t.text(0.5, 0.92, summary, ha="center", va="top", fontsize=10,
               color="#2C3E50",
               bbox=dict(boxstyle="round,pad=0.4", facecolor="white",
                         edgecolor="#BDC3C7", alpha=0.9))

    # ── Violations (if any) ──────────────────────────────────────────────
    if violations:
        viol_str = "Violations:  " + "   |   ".join(violations)
        fig_t.text(0.5, 0.87, viol_str, ha="center", va="top", fontsize=8.5,
                   color="white",
                   bbox=dict(boxstyle="round,pad=0.3", facecolor="#C0392B", alpha=0.85))

    # ── Table ────────────────────────────────────────────────────────────
    ax_t = fig_t.add_axes([0.02, 0.05, 0.96, 0.77])
    ax_t.axis("off")

    tbl = ax_t.table(
        cellText=rows,
        colLabels=COL_LABELS,
        cellLoc="center",
        loc="center",
        colWidths=COL_WIDTHS,
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)
    tbl.scale(1, 1.55)

    # Style header
    for j in range(len(COL_LABELS)):
        cell = tbl[0, j]
        cell.set_facecolor(COLORS[t_name])
        cell.set_text_props(color="white", fontweight="bold", fontsize=8.5)
        cell.set_edgecolor("#AAAAAA")

    # Style data rows
    for i, row in enumerate(rows):
        row_idx = i + 1
        # Alternating row background
        bg = "#EAF2FB" if i % 2 == 0 else "#FDFEFE"
        for j in range(len(COL_LABELS)):
            cell = tbl[row_idx, j]
            cell.set_facecolor(bg)
            cell.set_edgecolor("#CCCCCC")
            cell.set_text_props(fontsize=9)

        # Colour-code Op column
        op_cell = tbl[row_idx, 5]
        op      = row[5]
        if op == "CUT":
            op_cell.set_facecolor("#FADBD8"); op_cell.set_text_props(color="#C0392B", fontweight="bold")
        elif op == "FILL":
            op_cell.set_facecolor("#D5F5E3"); op_cell.set_text_props(color="#1E8449", fontweight="bold")

        # Colour-code Grade OK column
        tbl[row_idx, 7].set_text_props(
            color="#27AE60" if row[7] == "✓" else "#E74C3C", fontweight="bold")

        # Colour-code ΔGrade OK column
        tbl[row_idx, 9].set_text_props(
            color="#27AE60" if row[9] == "✓" else "#E74C3C", fontweight="bold")

        # Highlight diff cell
        diff_cell = tbl[row_idx, 4]
        d_val = float(row[4])
        if d_val < 0:
            diff_cell.set_facecolor("#FADBD8")
        elif d_val > 0:
            diff_cell.set_facecolor("#D5F5E3")

    safe_name = t_name.replace(" ", "_").replace("–", "-").replace("/","")
    fig_t.savefig(out(f"table_{safe_name}.png"), dpi=150, bbox_inches="tight")
    plt.close(fig_t)
    print(f"Saved table_{safe_name}.png")

# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 4 – Summary comparison bar chart (cost) + feasibility
# ─────────────────────────────────────────────────────────────────────────────
fig4, ax4 = plt.subplots(figsize=(12, 5.5))
fig4.patch.set_facecolor("#F7F9FC")
ax4.set_facecolor("#FAFBFD")

trial_names = [k for k in TRIALS if k != "Original Terrain"]
costs_cr    = []
feasibles   = []
for n in trial_names:
    e = np.array(TRIALS[n], dtype=float)
    ok, *_ = check_constraints(e)
    Vc, Vf = avg_end_area(e)
    costs_cr.append(total_cost(Vc, Vf) / 1e6)
    feasibles.append(ok)

bar_colors = [("#27AE60" if f else "#E74C3C") for f in feasibles]
short_names = [n.split("–")[-1].strip() for n in trial_names]

bars = ax4.bar(short_names, costs_cr, color=bar_colors, edgecolor="white",
               linewidth=1.5, width=0.55, zorder=3)
ax4.grid(axis="y", linestyle="--", alpha=0.45, zorder=0)

for bar, cost, feas in zip(bars, costs_cr, feasibles):
    label = f"₹{cost:.2f} Cr\n({'Feasible' if feas else 'Infeasible'})"
    ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.4,
             label, ha="center", va="bottom", fontsize=8.5, fontweight="bold",
             color="#1A252F")

green_patch = mpatches.Patch(color="#27AE60", label="Feasible")
red_patch   = mpatches.Patch(color="#E74C3C", label="Infeasible")
ax4.legend(handles=[green_patch, red_patch], fontsize=9)
ax4.set_xlabel("Trial", fontsize=11)
ax4.set_ylabel("Total Cost (₹ Crore)", fontsize=11)
ax4.set_title("Cost Comparison Across All Trial Profiles", fontsize=13, fontweight="bold")
ax4.tick_params(axis="x", labelsize=8)
plt.tight_layout()
fig4.savefig(out("fig4_cost_comparison.png"), dpi=150, bbox_inches="tight")
plt.close(fig4)
print("Saved fig4_cost_comparison.png")

print("\nAll figures saved.")