import pulp
import pandas as pd
import matplotlib.pyplot as plt

# --- 1. Data Setup ---
stations = list(range(1, 16)) # [cite: 17]
# Elevations from the existing terrain [cite: 21]
orig_elev = {
    1: 51, 2: 67, 3: 61, 4: 55, 5: 40, 
    6: 45, 7: 20, 8: 22, 9: 20, 10: 42, 
    11: 60, 12: 42, 13: 25, 14: 28, 15: 22
}
distances = [0, 100, 200, 300, 400, 500, 600, 700, 800, 900, 1000, 1100, 1200, 1300, 1400] # [cite: 21]

# Width is 20m[cite: 4], length between stations is 100m. Area per station section = 2000 m^2
area = 2000 

def build_base_model():
    """Builds and returns the base LP model with all constraints."""
    prob = pulp.LpProblem("Pipeline_Optimization", pulp.LpMinimize)
    
    # Decision Variables
    y = pulp.LpVariable.dicts("y", stations, cat='Continuous')
    c = pulp.LpVariable.dicts("cut", stations, lowBound=0, cat='Continuous')
    f = pulp.LpVariable.dicts("fill", stations, lowBound=0, cat='Continuous')
    D = pulp.LpVariable("Dump", lowBound=0, cat='Continuous')
    B = pulp.LpVariable("Borrow", lowBound=0, cat='Continuous')
    
    # Costs: cut $150, fill $100, dump $270, borrow $120 [cite: 26, 27, 28]
    total_cut_vol = pulp.lpSum([c[i] * area for i in stations])
    total_fill_vol = pulp.lpSum([f[i] * area for i in stations])
    total_cost = (150 * total_cut_vol) + (100 * total_fill_vol) + (270 * D) + (120 * B)
    
    # Endpoints remain unchanged 
    prob += y[1] == orig_elev[1], "Start_Elev"
    prob += y[15] == orig_elev[15], "End_Elev"
    
    # Cut/Fill relationship
    for i in stations:
        prob += y[i] == orig_elev[i] + f[i] - c[i], f"Elev_Balance_{i}"
        
    # Dump and Borrow balance
    prob += total_cut_vol - total_fill_vol == D - B, "Earthwork_Balance"
    
    # Maximum allowable grade is 5% [cite: 22]
    for i in range(1, 15):
        prob += y[i+1] - y[i] <= 5, f"Grade_Max_Pos_{i}"
        prob += y[i+1] - y[i] >= -5, f"Grade_Max_Neg_{i}"
        
    # Maximum allowable change in grade is 6% [cite: 23]
    prob += (y[2] - y[1]) - 4 <= 6, "Grade_Change_St1_Pos" # 
    prob += (y[2] - y[1]) - 4 >= -6, "Grade_Change_St1_Neg" # 
    
    for i in range(2, 15):
        prob += (y[i+1] - y[i]) - (y[i] - y[i-1]) <= 6, f"Grade_Change_St{i}_Pos"
        prob += (y[i+1] - y[i]) - (y[i] - y[i-1]) >= -6, f"Grade_Change_St{i}_Neg"
        
    prob += -3 - (y[15] - y[14]) <= 6, "Grade_Change_St15_Pos" # 
    prob += -3 - (y[15] - y[14]) >= -6, "Grade_Change_St15_Neg" # 
    
    return prob, y, total_cost


# --- 2. Solve for Absolute Minimum Cost ---
base_prob, y_vars, cost_expr = build_base_model()
base_prob.setObjective(cost_expr)
base_prob.solve(pulp.PULP_CBC_CMD(msg=False))

min_optimal_cost = pulp.value(base_prob.objective)
print(f"Base Minimum Cost Found: ${min_optimal_cost:,.2f}\n")

# --- 3. Explore Extreme Alternate Optima for Ranges ---
# Dictionary to store the allowable elevation ranges
elevation_ranges = {i: {'Min_Elevation': None, 'Max_Elevation': None} for i in stations}
profile_list = []

for target_station in stations:
    for sense, label in [(pulp.LpMinimize, 'Min_Elevation'), (pulp.LpMaximize, 'Max_Elevation')]:
        
        # Build fresh model
        explore_prob, explore_y, explore_cost = build_base_model()
        
        # Lock in the optimal cost so we don't exceed the budget
        # Give the solver a $5,000 margin of error so it doesn't crash from floating-point math
        explore_prob += explore_cost <= min_optimal_cost, "Lock_Optimal_Cost"
        
        # Set objective to maximize or minimize the specific station's elevation
        explore_prob += explore_y[target_station]
        explore_prob.sense = sense
        
        explore_prob.solve(pulp.PULP_CBC_CMD(msg=False))
        
        if explore_prob.status == pulp.LpStatusOptimal:
            # Record the extremum for the table
            val = round(explore_y[target_station].varValue, 3)
            elevation_ranges[target_station][label] = val
            
            # Save the full profile for plotting later
            profile = tuple(round(explore_y[i].varValue, 3) for i in stations)
            if profile not in profile_list:
                profile_list.append(profile)

# --- 4. Display the Elevation Ranges in Tabular Form ---
range_df = pd.DataFrame.from_dict(elevation_ranges, orient='index')
range_df.index.name = 'Station Number'
range_df['Flexibility (m)'] = range_df['Max_Elevation'] - range_df['Min_Elevation']

print("--- Allowable Elevation Ranges at Optimal Cost ---")
print(range_df.to_string())
print("-" * 50)

# --- 5. Generate the Elevation Graph ---
plt.figure(figsize=(12, 6))

original_elev_list = [orig_elev[i] for i in stations]
plt.plot(distances, original_elev_list, 'k--', linewidth=2, label="Original Terrain")

for idx, profile in enumerate(profile_list):
    # Only label the first few to avoid legend clutter
    label = "Alternate Optimal Profile" if idx == 0 else "_nolegend_"
    plt.plot(distances, profile, alpha=0.3, color='blue', marker='.', label=label)

plt.title("Envelope of Alternate Optimal Elevation Profiles", fontsize=14)
plt.xlabel("Distance along the pipeline (m)", fontsize=12)
plt.ylabel("Elevation (m)", fontsize=12)
plt.legend()
plt.grid(True, linestyle=':', alpha=0.6)
plt.tight_layout()
plt.show()
import pandas as pd

print("\n--- Simplex Variable Analysis: Reduced Costs ---")

# We use a small tolerance to handle floating-point math inaccuracies
tolerance = 1e-5

basic_vars = []
non_basic_vars = []

# Loop through all variables in the solved model
for var in base_prob.variables():
    # Safety check to ensure the variable has a value and a reduced cost
    if var.varValue is not None and var.dj is not None:
        
        # If the reduced cost is practically zero, it is in the basis
        if abs(var.dj) <= tolerance:
            basic_vars.append({
                "Variable": var.name, 
                "Value": round(var.varValue, 3), 
                "Reduced Cost": 0.0
            })
        # If the reduced cost is non-zero, it is non-basic
        else:
            non_basic_vars.append({
                "Variable": var.name, 
                "Value": round(var.varValue, 3), 
                "Reduced Cost": round(var.dj, 3)
            })

# Convert lists to DataFrames for clean tabular printing
df_basic = pd.DataFrame(basic_vars)
df_non_basic = pd.DataFrame(non_basic_vars)

print("\n[ BASIC VARIABLES ]")
print("These variables are active in the solution (Reduced Cost = 0).")
if not df_basic.empty:
    print(df_basic.to_string(index=False))
else:
    print("No basic variables found.")

print("\n[ NON-BASIC VARIABLES ]")
print("These variables are at their bounds. The reduced cost is the penalty per unit if forced into the solution.")
if not df_non_basic.empty:
    print(df_non_basic.to_string(index=False))
else:
    print("No non-basic variables found.")