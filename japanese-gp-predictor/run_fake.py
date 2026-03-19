import predictor

# ==============================================================================
# FAKE DATA INPUTS FOR TESTING
# ==============================================================================
# Plausible 2024/2025 driver lineup and teams for FastF1 compatability.

drivers = [
    ("VER", "Red Bull Racing"), ("PER", "Red Bull Racing"),
    ("NOR", "McLaren"), ("PIA", "McLaren"),
    ("LEC", "Ferrari"), ("SAI", "Ferrari"),
    ("HAM", "Mercedes"), ("RUS", "Mercedes"),
    ("ALO", "Aston Martin"), ("STR", "Aston Martin"),
    ("TSU", "Racing Bulls"), ("RIC", "Racing Bulls"),
    ("HUL", "Haas F1 Team"), ("MAG", "Haas F1 Team"),
    ("ALB", "Williams"), ("SAR", "Williams"),
    ("GAS", "Alpine"), ("OCO", "Alpine"),
    ("BOT", "Kick Sauber"), ("ZHO", "Kick Sauber")
]

fp1 = []
fp2 = []
sprint = []
points = []

for i, (driver, team) in enumerate(drivers):
    # Simulate a realistic speed gradient
    base_time = 90.0
    if team in ["Red Bull Racing", "McLaren", "Ferrari"]:
        base_time -= 0.5
    elif team == "Mercedes":
        # Boost Mercedes to reflect recent strong performance
        base_time -= 0.65
        
    fp1.append({
        "driver": driver,
        "team": team,
        "lap_time": base_time + (i * 0.1),
        "position": i + 1
    })
    
    fp2.append({
        "driver": driver,
        "team": team,
        "lap_time": base_time - 0.2 + (i * 0.11), # Slight improvement in FP2
        "position": i + 1
    })
    
    sprint.append({
        "driver": driver,
        "team": team,
        "position": i + 1 if team != "Mercedes" else max(1, i - 5),
        "gap": i * 2.5
    })
    
    # Assign Season Points (Give Mercedes strong points)
    driver_pts = max(0, 150 - (i * 10))
    if team == "Mercedes":
        driver_pts += 80
        
    points.append({
        "driver": driver,
        "points": driver_pts
    })

# Overwrite the inputs in the main script
predictor.FP1_INPUT = fp1
predictor.FP2_INPUT = fp2
predictor.SPRINT_INPUT = sprint
predictor.POINTS_INPUT = points

if __name__ == "__main__":
    print("===========================================================================")
    print("RUNNING WITH FAKE PLACEHOLDER DATA")
    print("===========================================================================\n")
    predictor.main()
