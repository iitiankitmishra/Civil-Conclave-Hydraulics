"""
Pipeline Levelling – LP Model + Sensitivity Analysis  (Task 3)
Ministry of Jal Shakti / ConCreate Project

LP Variables
------------
  e[i]   : design elevation at station i  (i = 2..14;  e[1]=51, e[15]=22 fixed)
  g[i]   : grade in section i→i+1        (i = 1..14),  in decimal (e.g. 0.05 = 5 %)
  c[i]   : cut depth (m) at station i    (i = 2..14)
  f[i]   : fill depth (m) at station i   (i = 2..14)
  S      : surplus cut volume (m³) – dumped
  B      : borrowed fill volume (m³)

Volume convention
-----------------
  Each interior station i covers a 100-m corridor × 20-m width → 2 000 m² plan area.
  Volume_i = depth_i × 2 000  m³

Cost rates  (₹/m³)
------------------
  Cutting  : 150   Filling : 100   Dumping surplus : 70   Borrowing : 120
"""

import pulp
from pulp import LpVariable, LpProblem, LpMinimize, lpSum, value, LpStatus, PULP_CBC_CMD

# ─────────────────────────────────────────────
#  Problem data
# ─────────────────────────────────────────────
N_STATIONS  = 15
SECTION_LEN = 100          # m between stations
WIDTH       = 20           # m corridor width
UNIT_AREA   = SECTION_LEN * WIDTH   # 2 000 m²

orig_elev = {
    1:51, 2:67, 3:61, 4:55, 5:40, 6:45,
    7:20, 8:22, 9:20, 10:42, 11:60, 12:42,
    13:25, 14:28, 15:22
}

CUT_RATE    = 150   # ₹/m³
FILL_RATE   = 100   # ₹/m³
DUMP_RATE   = 70    # ₹/m³
BORROW_RATE = 120   # ₹/m³

MAX_GRADE        = 0.05   # 5 %
MAX_GRADE_CHANGE = 0.06   # 6 %
G_BEFORE_1       = 0.04   # grade just before station 1
G_AFTER_15       = -0.03  # grade just after station 15


# ─────────────────────────────────────────────
#  Helper: build and solve the LP
#  grade_relaxed_section : if not None, the section index (1-14) whose
#                          upper grade limit is relaxed by `relax_amount`
# ─────────────────────────────────────────────
def build_and_solve(grade_relaxed_section=None, relax_amount=0.005, msg=False):
    prob = LpProblem("Pipeline_Levelling", LpMinimize)

    # --- Decision variables ---
    e = {i: LpVariable(f"e_{i}") for i in range(2, 15)}
    g = {i: LpVariable(f"g_{i}") for i in range(1, 15)}
    c = {i: LpVariable(f"c_{i}", lowBound=0) for i in range(2, 15)}
    f = {i: LpVariable(f"f_{i}", lowBound=0) for i in range(2, 15)}
    S = LpVariable("S", lowBound=0)
    B = LpVariable("B", lowBound=0)

    # Fixed elevations as expressions
    elev = {1: orig_elev[1], 15: orig_elev[15]}
    elev.update(e)

    # --- Objective ---
    cut_vol  = lpSum(c[i] * UNIT_AREA for i in range(2, 15))
    fill_vol = lpSum(f[i] * UNIT_AREA for i in range(2, 15))
    prob += (CUT_RATE * cut_vol + FILL_RATE * fill_vol
             + DUMP_RATE * S + BORROW_RATE * B), "Total_Cost"

    # --- Grade definition:  g[i] = (e[i+1] - e[i]) / 100 ---
    for i in range(1, 15):
        prob += (g[i] * SECTION_LEN == elev[i+1] - elev[i],
                 f"grade_def_{i}")

    # --- Cut/fill link:  e[i] = orig[i] + f[i] - c[i] ---
    for i in range(2, 15):
        prob += (e[i] == orig_elev[i] + f[i] - c[i],
                 f"cut_fill_{i}")

    # --- Max grade constraints (explicit, so we get shadow prices) ---
    for i in range(1, 15):
        ub = MAX_GRADE + (relax_amount if i == grade_relaxed_section else 0)
        prob += (g[i] <=  ub, f"grade_ub_{i}")
        prob += (g[i] >= -ub, f"grade_lb_{i}")

    # --- Max grade-change constraints ---
    # Station 1: between G_BEFORE_1 and g[1]
    prob += (g[1] - G_BEFORE_1 <=  MAX_GRADE_CHANGE, "dgchg_ub_1")
    prob += (G_BEFORE_1 - g[1] <=  MAX_GRADE_CHANGE, "dgchg_lb_1")
    # Stations 2–14: between g[i-1] and g[i]
    for i in range(2, 15):
        prob += (g[i] - g[i-1] <=  MAX_GRADE_CHANGE, f"dgchg_ub_{i}")
        prob += (g[i-1] - g[i] <=  MAX_GRADE_CHANGE, f"dgchg_lb_{i}")
    # Station 15: between g[14] and G_AFTER_15
    prob += (G_AFTER_15 - g[14] <=  MAX_GRADE_CHANGE, "dgchg_ub_15")
    prob += (g[14] - G_AFTER_15 <=  MAX_GRADE_CHANGE, "dgchg_lb_15")

    # --- Material balance: cut + borrow = fill + surplus ---
    prob += (cut_vol + B == fill_vol + S, "material_balance")

    # --- Solve ---
    prob.solve(PULP_CBC_CMD(msg=msg))
    return prob, e, g, c, f, S, B


# ══════════════════════════════════════════════════════════════════
#  SOLVE BASE LP
# ══════════════════════════════════════════════════════════════════
print("=" * 65)
print("  PIPELINE LEVELLING – LP SOLUTION + SENSITIVITY ANALYSIS")
print("=" * 65)

prob, e_vars, g_vars, c_vars, f_vars, S_var, B_var = build_and_solve()

status = LpStatus[prob.status]
opt_cost = value(prob.objective)

print(f"\nSolver Status : {status}")
print(f"Optimal Cost  : ₹{opt_cost:,.2f}\n")

# ── Resolved elevations ──────────────────────────────────────────
design_elev = {i: (orig_elev[i] if i in [1, 15] else value(e_vars[i]))
               for i in range(1, 16)}

# ── Grades ───────────────────────────────────────────────────────
grades = {i: value(g_vars[i]) for i in range(1, 15)}

# ── Grade changes ────────────────────────────────────────────────
def grade_change(i):
    if   i == 1:  return grades[1]  - G_BEFORE_1
    elif i == 15: return G_AFTER_15 - grades[14]
    else:         return grades[i]  - grades[i-1]

# ── Cut / Fill volumes ───────────────────────────────────────────
cut_depths  = {i: value(c_vars[i]) for i in range(2, 15)}
fill_depths = {i: value(f_vars[i]) for i in range(2, 15)}
cut_vols    = {i: cut_depths[i]  * UNIT_AREA for i in range(2, 15)}
fill_vols   = {i: fill_depths[i] * UNIT_AREA for i in range(2, 15)}
surplus     = value(S_var)
borrow      = value(B_var)

total_cut  = sum(cut_vols.values())
total_fill = sum(fill_vols.values())

# ── Summary table ────────────────────────────────────────────────
print("-" * 65)
print(f"{'Stn':>4} {'Orig(m)':>8} {'Design(m)':>10} {'Cut(m)':>8} "
      f"{'Fill(m)':>8} {'Grade%':>8} {'ΔGrade%':>9}")
print("-" * 65)

for i in range(1, 16):
    orig  = orig_elev[i]
    des   = design_elev[i]
    cd    = cut_depths.get(i,  0.0)
    fd    = fill_depths.get(i, 0.0)
    gr    = f"{grades[i]*100:.3f}" if i <= 14 else "  —  "
    dg    = f"{grade_change(i)*100:+.3f}"
    print(f"{i:>4} {orig:>8.2f} {des:>10.4f} {cd:>8.4f} "
          f"{fd:>8.4f} {gr:>8} {dg:>9}")

print("-" * 65)
print(f"\nTotal cut volume  : {total_cut:>12,.2f} m³")
print(f"Total fill volume : {total_fill:>12,.2f} m³")
print(f"Surplus (dumped)  : {surplus:>12,.2f} m³")
print(f"Borrowed material : {borrow:>12,.2f} m³")
print(f"\nCost breakdown:")
print(f"  Cutting  : ₹{CUT_RATE}  × {total_cut:,.2f}  = ₹{CUT_RATE*total_cut:>12,.2f}")
print(f"  Filling  : ₹{FILL_RATE}  × {total_fill:,.2f}  = ₹{FILL_RATE*total_fill:>12,.2f}")
print(f"  Dumping  : ₹{DUMP_RATE}   × {surplus:,.2f}  = ₹{DUMP_RATE*surplus:>12,.2f}")
print(f"  Borrowing: ₹{BORROW_RATE}  × {borrow:,.2f}  = ₹{BORROW_RATE*borrow:>12,.2f}")
print(f"  {'TOTAL':.<40} ₹{opt_cost:>12,.2f}")


# ══════════════════════════════════════════════════════════════════
#  SENSITIVITY ANALYSIS (SCALED FOR 1% CHANGE)
# ══════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("  SENSITIVITY ANALYSIS – SCALED FOR 1% CONSTRAINT CHANGE")
print("=" * 70)

scale_factor = 0.01  # 1% change is 0.01 in the model's math
slack_scale = 100.0  # Convert decimal slack to percentage points

print("\n[A] Grade-bound constraints (Section steepness limits)")
print("    Shadow price = ₹ saved if the 5% limit is relaxed to 6% (a 1% change).")
print(f"\n{'Constraint':<24} {'Shadow Price (₹/1%)':>22} {'Slack (%)':>12}")
print("-" * 60)

active_grade_ubs = {}
for i in range(1, 15):
    name_ub = f"grade_ub_{i}"
    name_lb = f"grade_lb_{i}"
    con_ub  = prob.constraints[name_ub]
    con_lb  = prob.constraints[name_lb]
    
    # Extract and scale shadow prices (pi) and slack
    pi_ub  = (con_ub.pi if con_ub.pi is not None else 0.0) * scale_factor
    pi_lb  = (con_lb.pi if con_lb.pi is not None else 0.0) * scale_factor
    slk_ub = (-con_ub.slack if con_ub.slack is not None else 0.0) * slack_scale
    slk_lb = (-con_lb.slack if con_lb.slack is not None else 0.0) * slack_scale
    
    active_grade_ubs[i] = pi_ub

    if abs(pi_ub) > 1e-4 or abs(slk_ub) < 1e-4:
        print(f"  grade_ub_{i} (sec {i}→{i+1}): {pi_ub:>16,.2f}      slack={slk_ub:>6.2f}%")
    if abs(pi_lb) > 1e-4 or abs(slk_lb) < 1e-4:
        print(f"  grade_lb_{i} (sec {i}→{i+1}): {pi_lb:>16,.2f}      slack={slk_lb:>6.2f}%")

print("\n[B] Grade-change constraints (Station bending limits)")
print("    Shadow price = ₹ saved if the 6% bend limit is relaxed to 7% (a 1% change).")
print(f"\n{'Constraint':<24} {'Shadow Price (₹/1%)':>22} {'Slack (%)':>12}")
print("-" * 60)

active_dgchg = {}
for name in sorted(prob.constraints):
    if name.startswith("dgchg"):
        con = prob.constraints[name]
        pi  = (con.pi if con.pi is not None else 0.0) * scale_factor
        slk = (con.slack if con.slack is not None else 0.0) * slack_scale
        active_dgchg[name] = pi
        if abs(pi) > 1e-4 or abs(slk) < 1e-4:
            print(f"  {name:<24} {pi:>16,.2f}      slack={slk:>6.2f}%")

print("\n[C] Reduced costs for Decision Variables")
print("    (= ₹ cost impact if this variable is forced to increase by 1 meter or 1 m³)")
print("    (= 0.00 for basic variables used in the optimal design)")
print(f"\n{'Variable':<12} {'Optimal Value':>15} {'Reduced Cost (₹/unit)':>25}")
print("-" * 55)
for var in sorted(prob.variables(), key=lambda v: v.name):
    rc = var.dj if var.dj is not None else 0.0
    val = value(var) if value(var) is not None else 0.0
    if abs(rc) > 1e-4 or abs(val) > 1e-4:
        # Keep reduced costs as-is, since variables are in meters, not percentages
        print(f"  {var.name:<12} {val:>15.4f} {rc:>25.4f}")

# ══════════════════════════════════════════════════════════════════
#  CLIENT QUESTION 1
#  Is there an alternative optimal solution (same cost)?
# ══════════════════════════════════════════════════════════════════
print("\n" + "=" * 65)
print("  CLIENT QUESTION 1 – Alternative Optimal Solutions?")
print("=" * 65)

# Check reduced costs of non-basic variables
non_zero_rc = []
for var in prob.variables():
    rc = var.dj if var.dj is not None else 0.0
    v  = value(var) if value(var) is not None else 0.0
    if abs(rc) < 1e-6 and abs(v) < 1e-6:   # non-basic with RC = 0
        non_zero_rc.append(var.name)

print(f"""
Answer:
-------
For an alternative optimal solution to exist at the SAME cost, at least
one non-basic variable must have a reduced cost of exactly zero
(degenerate case).

Non-basic variables with zero reduced cost: {non_zero_rc if non_zero_rc else 'None detected'}

Additionally, a degenerate primal solution (basic variable at its bound
with value ≈ 0) can also admit alternative optima.

Interpretation:
  • If any non-basic variable has RC = 0 → entering that variable into
    the basis keeps the objective unchanged → alternative optimal exists.
  • If all non-basic RCs are strictly positive → current BFS is the
    unique optimal solution.

Practical implication: even if mathematically equivalent solutions exist,
the contractor may prefer one profile over another for constructability
reasons (e.g., minimising the number of stations that are cut vs. filled).
""")


# ══════════════════════════════════════════════════════════════════
#  CLIENT QUESTION 2
#  Which 100-m section should have its 5% grade limit relaxed by 0.5%?
# ══════════════════════════════════════════════════════════════════
print("=" * 65)
print("  CLIENT QUESTION 2 – Best Section to Relax Grade Limit")
print("=" * 65)

print("\nSolving 14 sub-problems (one per section) with grade limit = 5.5% …\n")

section_costs = {}
for sec in range(1, 15):
    p2, *_ = build_and_solve(grade_relaxed_section=sec, relax_amount=0.005)
    section_costs[sec] = value(p2.objective)

print(f"{'Section':>9} {'New Cost (₹)':>14} {'Saving (₹)':>12} {'Saving (%)':>11}")
print("-" * 50)
best_sec, best_saving = None, 0
for sec in range(1, 15):
    saving = opt_cost - section_costs[sec]
    pct    = saving / opt_cost * 100 if opt_cost else 0
    marker = " ◄ BEST" if saving == max(opt_cost - section_costs[s] for s in range(1, 15)) else ""
    print(f"  {sec:>2}→{sec+1:<2}   {section_costs[sec]:>14,.2f} {saving:>12,.2f} {pct:>10.4f}%{marker}")
    if saving > best_saving:
        best_saving = saving
        best_sec    = sec

print(f"""
Answer:
-------
Relaxing the grade limit on section {best_sec}→{best_sec+1} by 0.5 percentage points
(from 5.00 % to 5.50 %) yields the greatest cost saving of ₹{best_saving:,.2f}.

Rationale:
  The section whose grade_ub shadow price is most negative (largest
  magnitude) is the binding constraint whose relaxation gives the
  greatest marginal benefit.  Running the 14 sub-problems confirms this.
""")

# Also print shadow-price-based ranking for comparison
print("Shadow-price ranking of grade upper-bound constraints:")
ranked = sorted(active_grade_ubs.items(), key=lambda x: x[1])
for sec, pi in ranked[:5]:
    print(f"  Section {sec}→{sec+1}: shadow price = {pi:,.2f}  "
          f"(more negative → more binding)")


# ══════════════════════════════════════════════════════════════════
#  CLIENT QUESTION 3
#  Value of extending the alignment beyond stations 1 and 15?
# ══════════════════════════════════════════════════════════════════
print("\n" + "=" * 65)
print("  CLIENT QUESTION 3 – Extending the Alignment Problem")
print("=" * 65)

# Shadow price at the grade-change constraints at station 1 and 15
# tells us whether those boundary conditions are binding.
pi_dgchg_1_ub  = prob.constraints["dgchg_ub_1"].pi  or 0.0
pi_dgchg_1_lb  = prob.constraints["dgchg_lb_1"].pi  or 0.0
pi_dgchg_15_ub = prob.constraints["dgchg_ub_15"].pi or 0.0
pi_dgchg_15_lb = prob.constraints["dgchg_lb_15"].pi or 0.0

slk_dgchg_1_ub  = prob.constraints["dgchg_ub_1"].slack  or 0.0
slk_dgchg_1_lb  = prob.constraints["dgchg_lb_1"].slack  or 0.0
slk_dgchg_15_ub = prob.constraints["dgchg_ub_15"].slack or 0.0
slk_dgchg_15_lb = prob.constraints["dgchg_lb_15"].slack or 0.0

print(f"""
Answer:
-------
The boundary grade assumptions are:
  g_before_station_1  = {G_BEFORE_1*100:.1f}%   (fixed assumption)
  g_after_station_15  = {G_AFTER_15*100:.1f}%   (fixed assumption)

Shadow prices of the grade-change constraints at the boundaries:
  dgchg_ub_1  (Δg at stn 1, upper): π = {pi_dgchg_1_ub:>10.4f},  slack = {slk_dgchg_1_ub:.4f}
  dgchg_lb_1  (Δg at stn 1, lower): π = {pi_dgchg_1_lb:>10.4f},  slack = {slk_dgchg_1_lb:.4f}
  dgchg_ub_15 (Δg at stn 15, upper): π = {pi_dgchg_15_ub:>10.4f},  slack = {slk_dgchg_15_lb:.4f}
  dgchg_lb_15 (Δg at stn 15, lower): π = {pi_dgchg_15_lb:>10.4f},  slack = {slk_dgchg_15_ub:.4f}

ARGUMENTS FOR extending the alignment:
  1. Non-zero shadow prices at boundary grade-change constraints signal
     that the assumed external grades (4% before stn 1, -3% after stn 15)
     are actively forcing the design elevations at stations 2 and 14 away
     from their unconstrained optimum.  Relaxing those fixed grades (by
     modelling sections beyond stn 1 or stn 15) could reduce total cost.
  2. In practice the pipeline continues beyond stations 1 and 15; the
     grades at those junctions must match the adjacent pipeline segments,
     which themselves have their own optimisation trade-offs.
  3. Extending the model provides a more globally optimal solution;
     fixing boundary grades arbitrarily can produce locally optimal but
     globally sub-optimal designs.

ARGUMENTS AGAINST extending the alignment:
  1. If shadow prices at the boundary constraints are zero (slack > 0),
     the external grades are NOT actively constraining the current design,
     and extending the model would give no cost benefit.
  2. Additional stations require additional survey data, increasing
     modelling effort without guaranteed reward.
  3. Contractual or physical end-points (e.g., a reservoir or pump
     station) may genuinely fix the grades at stations 1 and 15, making
     extension infeasible.

CAVEATS:
  • Shadow prices are valid only within their ranging intervals.
  • The 1% linearity assumption of LP may break down for very large
    changes in boundary grades.
  • Earthwork costs beyond the 1 400-m corridor are the responsibility
    of a different contract; cost sharing must be negotiated.
""")

print("=" * 65)
print("  END OF SENSITIVITY ANALYSIS REPORT")
print("=" * 65)