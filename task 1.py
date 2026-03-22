import pulp
import pandas as pd
import random
import matplotlib.pyplot as plt
import os

def generate_11_trials_with_graphs():
    # --- 1. Define the Data ---
    stations = list(range(1, 16))
    
    # Original elevations from Table 1
    orig_elev = {
        1: 51, 2: 67, 3: 61, 4: 55, 5: 40, 
        6: 45, 7: 20, 8: 22, 9: 20, 10: 42, 
        11: 60, 12: 42, 13: 25, 14: 28, 15: 22
    } # [cite: 20, 21]
    
    # Cost Parameters and Area calculations
    # 20m clearing width * 100m station distance = 2000 m^2 per station
    AREA = 20 * 100     # [cite: 4, 21]
    COST_CUT = 150      # $/m^3 [cite: 26]
    COST_FILL = 100     # $/m^3 [cite: 27]
    COST_DUMP = 70      # $/m^3 [cite: 27]
    COST_DRAW = 120     # $/m^3 [cite: 28]
    
    trials_found = 0
    attempts = 0
    
    # Setting a random seed ensures you get the exact same 11 trials every time
    random.seed(42) 
    
    # Create a directory to save the plots if it doesn't exist
    output_dir = "Pipeline_Trial_Graphs"
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        
    print(f"Searching for 11 feasible trial profiles...")
    print(f"Graphs will be saved to the '{output_dir}' folder.\n")
    
    # --- 2. Loop until 11 feasible trials are found ---
    while trials_found < 11:
        attempts += 1
        model = pulp.LpProblem(f"Trial_{trials_found+1}", pulp.LpMinimize)
        
        # Variables
        E = pulp.LpVariable.dicts("Elev", stations, cat='Continuous')
        C = pulp.LpVariable.dicts("Cut", stations, lowBound=0, cat='Continuous')
        F = pulp.LpVariable.dicts("Fill", stations, lowBound=0, cat='Continuous')
        
        Total_Cut_Vol = pulp.LpVariable("Total_Cut_Vol", lowBound=0)
        Total_Fill_Vol = pulp.LpVariable("Total_Fill_Vol", lowBound=0)
        Excess = pulp.LpVariable("Excess_Cut", lowBound=0)   
        Borrow = pulp.LpVariable("Borrow_Fill", lowBound=0)  
        
        # Constraints: Volume calculations
        model += Total_Cut_Vol == pulp.lpSum([C[i] * AREA for i in stations])
        model += Total_Fill_Vol == pulp.lpSum([F[i] * AREA for i in stations])
        model += Excess >= Total_Cut_Vol - Total_Fill_Vol
        model += Borrow >= Total_Fill_Vol - Total_Cut_Vol
        
        # Constraints: Endpoints (Stations 1 and 15 remain unchanged)
        model += E[1] == orig_elev[1] # [cite: 24]
        model += E[15] == orig_elev[15] # [cite: 24]
        
        # Constraints: Cut/Fill relationship
        for i in stations:
            model += E[i] == orig_elev[i] - C[i] + F[i] # [cite: 25]
            
        # Constraints: Max 5% grade per section (5m over 100m)
        for i in range(1, 15):
            model += E[i+1] - E[i] <= 5 # [cite: 22]
            model += E[i+1] - E[i] >= -5 # [cite: 22]
            
        # Constraints: Max 6% change in grade at each station
        model += (E[2] - E[1]) - 4 <= 6 # [cite: 23, 24]
        model += (E[2] - E[1]) - 4 >= -6 # [cite: 23, 24]
        
        for i in range(2, 15):
            grade_out = E[i+1] - E[i]
            grade_in = E[i] - E[i-1]
            model += grade_out - grade_in <= 6 # [cite: 23]
            model += grade_out - grade_in >= -6 # [cite: 23]
            
        model += -3 - (E[15] - E[14]) <= 6 # [cite: 23, 24]
        model += -3 - (E[15] - E[14]) >= -6 # [cite: 23, 24]

        # --- FORCE A UNIQUE TRIAL ---
        forced_station = random.randint(4, 12)
        forced_elev = random.randint(30, 55)
        model += E[forced_station] == forced_elev

        # Objective: Always minimize cost for the resulting profile
        total_cost_expr = (COST_CUT * Total_Cut_Vol) + (COST_FILL * Total_Fill_Vol) + \
                          (COST_DUMP * Excess) + (COST_DRAW * Borrow) # [cite: 26, 27, 28]
        model += total_cost_expr
        
        # Solve quietly
        model.solve(pulp.PULP_CBC_CMD(msg=0))
        
        # Process and output if feasible
        if pulp.LpStatus[model.status] == 'Optimal':
            trials_found += 1
            print(f"{'='*65}")
            print(f"TRIAL {trials_found} (Automated Guess: Station {forced_station} pinned at {forced_elev}m)")
            print(f"{'='*65}")
            
            # 1. Collect Table Data
            results = []
            orig_plot_data = []
            new_plot_data = []
            
            for i in stations:
                o_elev = orig_elev[i]
                n_elev = round(E[i].varValue, 2)
                
                results.append({
                    "Station": i,
                    "Orig Elev": o_elev,
                    "New Elev": n_elev,
                    "Cut (m)": round(C[i].varValue, 2),
                    "Fill (m)": round(F[i].varValue, 2)
                })
                
                orig_plot_data.append(o_elev)
                new_plot_data.append(n_elev)
                
            # Print the Table
            df = pd.DataFrame(results)
            print(df.to_string(index=False))
            print("-" * 65)
            print(f"Total Cut:     {Total_Cut_Vol.varValue:,.2f} m^3")
            print(f"Total Fill:    {Total_Fill_Vol.varValue:,.2f} m^3")
            print(f"Dump (Excess): {Excess.varValue:,.2f} m^3")
            print(f"Draw (Borrow): {Borrow.varValue:,.2f} m^3")
            print(f"TRIAL COST:    ${pulp.value(total_cost_expr):,.2f}")
            print("=" * 65 + "\n")
            
            # 2. Generate and Save the Graph
            plt.figure(figsize=(10, 5))
            plt.plot(stations, orig_plot_data, label='Existing Terrain', color='red', marker='o', linestyle='--')
            plt.plot(stations, new_plot_data, label=f'Trial {trials_found} Pipeline Profile', color='blue', marker='x', linewidth=2)
            
            plt.title(f"Vertical Profile: Trial {trials_found}")
            plt.xlabel("Station Number")
            plt.ylabel("Elevation (m)")
            plt.xticks(stations)
            plt.legend()
            plt.grid(True, linestyle=':', alpha=0.7)
            
            # Save the plot
            filepath = os.path.join(output_dir, f"Trial_{trials_found}_Profile.png")
            plt.savefig(filepath, dpi=300, bbox_inches='tight')
            plt.close() # Close the figure to free up memory

    print(f"Completed! Found 11 feasible trials and saved graphs to '{output_dir}'.")

if __name__ == "__main__":
    generate_11_trials_with_graphs()