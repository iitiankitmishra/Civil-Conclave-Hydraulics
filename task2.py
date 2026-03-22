import pulp

# Initialize the LP Problem
prob = pulp.LpProblem("Pipeline_Levelling_Optimization", pulp.LpMinimize)

# Data
stations = list(range(1, 16))
original_elevations = {
    1: 51, 2: 67, 3: 61, 4: 55, 5: 40,
    6: 45, 7: 20, 8: 22, 9: 20, 10: 42,
    11: 60, 12: 42, 13: 25, 14: 28, 15: 22
}

# Costs (Adjusted for likely OCR typos in the document)
cost_cut = 150
cost_fill = 100
cost_dump = 70
cost_borrow = 120

# Decision Variables
E = pulp.LpVariable.dicts("Elevation", stations, cat=pulp.LpContinuous)
c = pulp.LpVariable.dicts("Cut", stations, lowBound=0, cat=pulp.LpContinuous)
f = pulp.LpVariable.dicts("Fill", stations, lowBound=0, cat=pulp.LpContinuous)

V_dump = pulp.LpVariable("V_dump", lowBound=0, cat=pulp.LpContinuous)
V_borrow = pulp.LpVariable("V_borrow", lowBound=0, cat=pulp.LpContinuous)

# --- Constraints ---

# 1. New Elevations based on cut/fill
for i in stations:
    prob += E[i] == original_elevations[i] - c[i] + f[i], f"Elev_Eq_{i}"

# 2. Fixed start and end elevations
prob += E[1] == 51, "Fixed_Start"
prob += E[15] == 22, "Fixed_End"

# 3. Grade constraints (Max 5% per 100m section)
for i in range(1, 15):
    prob += E[i+1] - E[i] <= 5, f"Max_Grade_Pos_{i}"
    prob += E[i+1] - E[i] >= -5, f"Max_Grade_Neg_{i}"

# 4. Change in grade constraints (Max 6% at each interior station)
for i in range(2, 15):
    prob += (E[i+1] - E[i]) - (E[i] - E[i-1]) <= 6, f"Max_Grade_Change_Pos_{i}"
    prob += (E[i+1] - E[i]) - (E[i] - E[i-1]) >= -6, f"Max_Grade_Change_Neg_{i}"

# 5. Boundary change in grade constraints
prob += (E[2] - E[1]) - 4 <= 6, "Boundary_Grade_Change_Start_Pos"
prob += (E[2] - E[1]) - 4 >= -6, "Boundary_Grade_Change_Start_Neg"

prob += -3 - (E[15] - E[14]) <= 6, "Boundary_Grade_Change_End_Pos"
prob += -3 - (E[15] - E[14]) >= -6, "Boundary_Grade_Change_End_Neg"

# 6. Volume calculations (Average End Area Method for total volumes)
V_C = 1000 * c[1] + pulp.lpSum([2000 * c[i] for i in range(2, 15)]) + 1000 * c[15]
V_F = 1000 * f[1] + pulp.lpSum([2000 * f[i] for i in range(2, 15)]) + 1000 * f[15]

# Balance equation for dump/borrow
prob += V_C - V_F == V_dump - V_borrow, "Volume_Balance"

# --- Objective Function ---
prob += cost_cut * V_C + cost_fill * V_F + cost_dump * V_dump + cost_borrow * V_borrow, "Total_Cost"

# Solve the model
prob.solve()

# --- Output Results ---
print(f"Status: {pulp.LpStatus[prob.status]}")
print(f"Total Minimum Cost: ${pulp.value(prob.objective):,.2f}\n")

print("--- Station Elevations and Depths ---")
print(f"{'Station':<10} | {'Orig Elev':<10} | {'Opt Elev':<10} | {'Cut (m)':<10} | {'Fill (m)':<10}")
print("-" * 65)
for i in stations:
    print(f"{i:<10} | {original_elevations[i]:<10.2f} | {E[i].varValue:<10.2f} | {c[i].varValue:<10.2f} | {f[i].varValue:<10.2f}")

print("\n--- Individual Section Volumes ---")
print(f"{'Section':<15} | {'Cut Vol (m³)':<15} | {'Fill Vol (m³)':<15}")
print("-" * 50)
for i in range(1, 15):
    # Calculate volume for the 100m section between station i and i+1
    section_cut = 1000 * (c[i].varValue + c[i+1].varValue)
    section_fill = 1000 * (f[i].varValue + f[i+1].varValue)
    print(f"{i} to {i+1:<10} | {section_cut:<15.2f} | {section_fill:<15.2f}")

print("\n--- Volume Summary ---")
print(f"Total Cut Volume: {pulp.value(V_C):,.2f} m³")
print(f"Total Fill Volume: {pulp.value(V_F):,.2f} m³")
print(f"Volume Dumped: {V_dump.varValue:,.2f} m³")
print(f"Volume Borrowed: {V_borrow.varValue:,.2f} m³")