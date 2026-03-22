import pulp

# 1. Initialize the Optimization Problem
# We want to minimize the total cost of leveling the pipeline.
prob = pulp.LpProblem("Pipeline_Leveling_Cost_Minimization", pulp.LpMinimize)

# 2. Provided Data
stations = list(range(1, 16))

# Existing elevations at stations 1 to 15 (in meters) [cite: 21]
E = {
    1: 51, 2: 67, 3: 61, 4: 55, 5: 40,
    6: 45, 7: 20, 8: 22, 9: 20, 10: 42,
    11: 60, 12: 42, 13: 25, 14: 28, 15: 22
}

# Costs per cubic meter [cite: 26, 27, 28]
COST_CUT = 150
COST_FILL = 100
COST_DUMP = 70
COST_BORROW = 120 

# 3. Decision Variables
# y_i: Proposed elevation at station i (Continuous)
y = pulp.LpVariable.dicts("y", stations, cat='Continuous')

# c_i: Depth of cut at station i (must be >= 0)
c = pulp.LpVariable.dicts("cut", stations, lowBound=0, cat='Continuous')

# f_i: Depth of fill at station i (must be >= 0)
f = pulp.LpVariable.dicts("fill", stations, lowBound=0, cat='Continuous')

# Total volume and balance variables
V_cut = pulp.LpVariable("Total_Cut_Volume", lowBound=0, cat='Continuous')
V_fill = pulp.LpVariable("Total_Fill_Volume", lowBound=0, cat='Continuous')
V_excess = pulp.LpVariable("Excess_Volume", lowBound=0, cat='Continuous')
V_borrow = pulp.LpVariable("Borrow_Volume", lowBound=0, cat='Continuous')

# 4. Objective Function: Minimize Total Cost
prob += (COST_CUT * V_cut + 
         COST_FILL * V_fill + 
         COST_DUMP * V_excess + 
         COST_BORROW * V_borrow), "Total_Cost"

# 5. Constraints

# A. Elevation Balance: Proposed Elevation - Existing Elevation = Fill - Cut
for i in stations:
    prob += y[i] - E[i] == f[i] - c[i], f"Depth_Balance_{i}"

# B. Boundary Constraints: Elevations at station 1 and 15 are assumed to remain unchanged [cite: 24]
prob += y[1] == E[1], "Fixed_Start_Elevation"
prob += y[15] == E[15], "Fixed_End_Elevation"

# C. Max Grade Constraint: Maximum allowable grade is 5% [cite: 22]
# Since stations are 100m apart, a 5% grade means a max elevation change of 5m.
for i in range(1, 15):
    prob += y[i+1] - y[i] <= 5, f"Max_Grade_Positive_{i}"
    prob += y[i+1] - y[i] >= -5, f"Max_Grade_Negative_{i}"

# D. Max Change in Grade Constraint: Maximum allowable change is 6% at each station [cite: 23]
for i in range(2, 15):
    # Grade ahead (y[i+1] - y[i]) minus Grade behind (y[i] - y[i-1]) <= 6
    prob += (y[i+1] - y[i]) - (y[i] - y[i-1]) <= 6, f"Max_Grade_Change_Positive_{i}"
    prob += (y[i+1] - y[i]) - (y[i] - y[i-1]) >= -6, f"Max_Grade_Change_Negative_{i}"

# E. Boundary Grade Change Constraints
# Grade just before station 1 is 4% [cite: 24]
prob += (y[2] - y[1]) - 4 <= 6, "Start_Boundary_Grade_Change_Pos"
prob += (y[2] - y[1]) - 4 >= -6, "Start_Boundary_Grade_Change_Neg"

# Grade just after station 15 is -3% [cite: 24]
prob += -3 - (y[15] - y[14]) <= 6, "End_Boundary_Grade_Change_Pos"
prob += -3 - (y[15] - y[14]) >= -6, "End_Boundary_Grade_Change_Neg"

# F. Volume Calculations (Prismoidal Method: 3 points covering 50m behind and 50m ahead)
# Formula derivation for internal stations: (100/6) * [20*(ci-1 + ci)/2 + 4*20*ci + 20*(ci + ci+1)/2]
# Simplifying gives: 500/3 * (c[i-1] + 10*c[i] + c[i+1])
# Station 1 (0 to 50m) and Station 15 (-50m to 0) use half segments.

prob += V_cut == (250 * (3*c[1] + c[2]) + 
                  pulp.lpSum((500/3) * (c[i-1] + 10*c[i] + c[i+1]) for i in range(2, 15)) + 
                  250 * (c[14] + 3*c[15])), "Total_Cut_Volume_Eq"

prob += V_fill == (250 * (3*f[1] + f[2]) + 
                   pulp.lpSum((500/3) * (f[i-1] + 10*f[i] + f[i+1]) for i in range(2, 15)) + 
                   250 * (f[14] + 3*f[15])), "Total_Fill_Volume_Eq"

# G. Excess and Borrow Volume Balance
# If Cut > Fill, Excess > 0 and Borrow = 0. If Fill > Cut, Borrow > 0 and Excess = 0.
prob += V_cut - V_fill == V_excess - V_borrow, "Excess_Borrow_Balance"

# 6. Solve the Model
prob.solve()

# 7. Output Results
print(f"Solver Status: {pulp.LpStatus[prob.status]}")
print(f"Optimal Total Cost: ${pulp.value(prob.objective):,.2f}\n")

print(f"{'Station':<8} | {'Existing':<8} | {'Proposed':<8} | {'Cut Depth':<9} | {'Fill Depth':<10}")
print("-" * 55)
for i in stations:
    print(f"{i:<8} | {E[i]:<8} | {y[i].varValue:<8.2f} | {c[i].varValue:<9.2f} | {f[i].varValue:<10.2f}")

print("-" * 55)
print(f"Total Cut Volume:    {V_cut.varValue:,.2f} m^3")
print(f"Total Fill Volume:   {V_fill.varValue:,.2f} m^3")
print(f"Excess Dumped Vol:   {V_excess.varValue:,.2f} m^3")
print(f"Borrow Material Vol: {V_borrow.varValue:,.2f} m^3")