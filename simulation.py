"""
Improved SUMO Simulation with PSO-CNN Integration
===================================================
Features:
  1. Two-pass evaluation: Traditional vs PSO (Reset between runs)
  2. Real TraCI vehicle counts and positions
  3. CNN inference for traffic density classification
  4. Multi-objective PSO fitness function
  5. JSON/CSV logging for dashboard
"""

import os
import sys
import csv
import json
import numpy as np
from pyswarm import pso as pso_optimize

# --- SUMO Setup ---
if 'SUMO_HOME' in os.environ:
    tools = os.path.join(os.environ['SUMO_HOME'], 'tools')
    sys.path.append(tools)
import traci

# --- Configuration ---
BASE_DIR = os.path.dirname(__file__)
SUMO_CONFIG = os.path.join(BASE_DIR, "network", "testt2.sumocfg")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

SIM_STEPS = 500
PSO_REOPTIMIZE_INTERVAL = 50

TLS_ID = "J4"
APPROACH_EDGES = ["E0", "E4"]
DEPARTURE_EDGES = ["E0.136", "-E4"]

PSO_LOWER_BOUND = [10, 10]
PSO_UPPER_BOUND = [45, 45]
TRADITIONAL_GREEN_TIMES = [30, 30]

# --- Utility Functions ---

def get_metrics():
    """Collect various metrics from the current simulation step."""
    try:
        vids = traci.vehicle.getIDList()
        counts = [traci.edge.getLastStepVehicleNumber(e) for e in APPROACH_EDGES]
        queues = [traci.edge.getLastStepHaltingNumber(e) for e in APPROACH_EDGES]
        
        wait = sum(traci.vehicle.getAccumulatedWaitingTime(v) for v in vids) / len(vids) if vids else 0
        max_w = max(traci.vehicle.getAccumulatedWaitingTime(v) for v in vids) if vids else 0
        speed = sum(traci.vehicle.getSpeed(v) for v in vids) / len(vids) if vids else 0
        
        co2 = sum(traci.edge.getCO2Emission(e) for e in APPROACH_EDGES + DEPARTURE_EDGES)
        fuel = sum(traci.edge.getFuelConsumption(e) for e in APPROACH_EDGES + DEPARTURE_EDGES)
        
        arrived = traci.simulation.getArrivedNumber()
        
        return {
            'counts': counts, 'queues': queues, 'wait': wait, 'max_wait': max_w,
            'speed': speed, 'co2': co2, 'fuel': fuel, 'arrived': arrived
        }
    except:
        return None

def get_positions():
    """Get vehicle positions for CNN."""
    pos_list = []
    for edge in APPROACH_EDGES:
        try:
            vids = traci.edge.getLastStepVehicleIDs(edge)
            direction = "horizontal" if edge == "E0" else "vertical"
            for vid in vids:
                p = traci.vehicle.getLanePosition(vid)
                pos_list.append((p, direction))
        except: pass
    return pos_list

def apply_timings(green_times):
    try:
        programs = traci.trafficlight.getCompleteRedYellowGreenDefinition(TLS_ID)
        if programs:
            p = programs[0]
            idx = 0
            for phase in p.phases:
                if 'G' in phase.state and 'y' not in phase.state.lower():
                    if idx < len(green_times):
                        phase.duration = int(green_times[idx])
                        idx += 1
            traci.trafficlight.setCompleteRedYellowGreenDefinition(TLS_ID, p)
    except: pass

# --- PSO ---

_curr_counts = [0, 0]
_curr_queues = [0, 0]
_curr_waits = [0, 0]
_curr_green = [30, 30]

def fitness(t):
    """Predictive Multi-objective Traffic Fitness function:
    Estimates cycle-end queue sizes and vehicle delay using green durations 't'.
    """
    global _curr_counts, _curr_queues, _curr_waits, _curr_green
    t0, t1 = t[0], t[1]
    cycle_len = t0 + t1 + 6
    
    prev_cycle_len = sum(_curr_green) + 6
    # Estimate arrival rates (vehicles/second) based on current counts and previous cycle duration
    arrival_rates = [max(0.01, count / prev_cycle_len) for count in _curr_counts]
    
    # Discharge rate: 0.45 vehicles per second of green
    S = 0.45
    
    # Estimate queue length at the end of the next cycle
    # Approach 0
    red_time_0 = t1 + 6
    q_build_0 = _curr_queues[0] + arrival_rates[0] * red_time_0
    q_end_0 = max(0.0, q_build_0 - S * t0)
    
    # Approach 1
    red_time_1 = t0 + 6
    q_build_1 = _curr_queues[1] + arrival_rates[1] * red_time_1
    q_end_1 = max(0.0, q_build_1 - S * t1)
    
    # Estimate delay per vehicle (Webster delay formula uniform term)
    delay_0 = (red_time_0 ** 2) / (2 * cycle_len)
    delay_1 = (red_time_1 ** 2) / (2 * cycle_len)
    
    # Multi-objective cost: queue clearance is priority, delay is secondary
    cost = (q_end_0 + q_end_1) * 15.0 + (delay_0 + delay_1) * 2.0
    
    # Starvation penalty: keep phases above 12 seconds
    cost += sum(max(0, 12 - t[i]) ** 2 for i in range(2)) * 10.0
    
    return cost

# --- Run Loop ---

def run_pass(mode, cnn):
    print(f"\n[*] Running {mode.upper()} Phase...")
    traci.start(["sumo-gui", "-c", SUMO_CONFIG, "--no-warnings", "--no-step-log", "--waiting-time-memory", "100"])
    
    if mode == "traditional":
        apply_timings(TRADITIONAL_GREEN_TIMES)
        curr_green = TRADITIONAL_GREEN_TIMES
    else:
        curr_green = [30, 30]
        apply_timings(curr_green)

    data = []
    global _curr_counts, _curr_queues, _curr_waits

    prev_phase = None
    cycle_counts = []
    cycle_queues = []

    for step in range(SIM_STEPS):
        traci.simulationStep()
        m = get_metrics()
        if not m: continue

        cnn_p, cnn_c, cnn_a = "", 0.0, 0.0
        cnn_counts = [0, 0]
        if cnn:
            # E0 prediction
            try:
                vids_e0 = traci.edge.getLastStepVehicleIDs("E0")
                data_e0 = [(traci.vehicle.getLanePosition(v), traci.vehicle.getLaneIndex(v)) for v in vids_e0]
                res_e0 = cnn.predict_edge_density("E0", data_e0, 117.31)
            except Exception as e:
                res_e0 = {'predicted_class': 'empty', 'confidence': 1.0, 'estimated_count': 0, 'correct': True}
                
            # E4 prediction
            try:
                vids_e4 = traci.edge.getLastStepVehicleIDs("E4")
                data_e4 = [(traci.vehicle.getLanePosition(v), traci.vehicle.getLaneIndex(v)) for v in vids_e4]
                res_e4 = cnn.predict_edge_density("E4", data_e4, 54.16)
            except Exception as e:
                res_e4 = {'predicted_class': 'empty', 'confidence': 1.0, 'estimated_count': 0, 'correct': True}

            cnn_counts = [res_e0['estimated_count'], res_e4['estimated_count']]
            cnn_p = f"E0:{res_e0['predicted_class']}|E4:{res_e4['predicted_class']}"
            cnn_c = (res_e0['confidence'] + res_e4['confidence']) / 2.0
            cnn_a = cnn.get_accuracy_stats()['accuracy']

        # Track traffic data during the cycle
        cycle_counts.append(cnn_counts if cnn else m['counts'])
        cycle_queues.append(m['queues'])

        curr_phase = traci.trafficlight.getPhase(TLS_ID)

        if mode == "pso" and prev_phase == 3 and curr_phase == 0:
            if cycle_counts:
                _curr_counts = np.mean(cycle_counts, axis=0).tolist()
                _curr_queues = np.max(cycle_queues, axis=0).tolist()
            else:
                _curr_counts = cnn_counts
                _curr_queues = m['queues']
            
            _curr_waits = [m['wait'], m['wait']]
            global _curr_green
            _curr_green = curr_green
            
            curr_green, _ = pso_optimize(fitness, PSO_LOWER_BOUND, PSO_UPPER_BOUND, swarmsize=25, maxiter=30)
            curr_green = [int(x) for x in curr_green]
            apply_timings(curr_green)
            print(f"    Step {step:4d} | Cycle Transition -> New Timings: {curr_green} | Avg Counts: {[round(c, 1) for c in _curr_counts]} | Max Queues: {_curr_queues} | CNN: {cnn_p}")
            
            # Reset accumulators for next cycle
            cycle_counts = []
            cycle_queues = []

        prev_phase = curr_phase

        m.update({'step': step, 'mode': mode, 'green': curr_green, 'cnn_p': cnn_p, 'cnn_c': cnn_c, 'cnn_a': cnn_a})
        data.append(m)

        if step % 200 == 0:
            print(f"    Step {step:4d} | Wait: {m['wait']:5.1f}s | Queue: {sum(m['queues']):2d}")

    traci.close()
    return data

def main():
    print("=" * 70)
    print("  PSO-CNN Traffic Signal Control  Simulation Pass")
    print("=" * 70)

    cnn = None
    try:
        from inference import TrafficDensityClassifier
        cnn = TrafficDensityClassifier()
    except: pass

    # Run two passes
    trad_data = run_pass("traditional", cnn)
    pso_data = run_pass("pso", cnn)

    # Save CSV
    results_path = os.path.join(RESULTS_DIR, "simulation_results.csv")
    with open(results_path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['step', 'phase', 'avg_wait_time', 'max_wait_time', 'total_queue_length', 
                    'vehicles_passed', 'avg_speed', 'co2_emissions', 'fuel_consumption',
                    'vehicle_count_e0', 'vehicle_count_e4', 'green_time_1', 'green_time_2',
                    'cnn_prediction', 'cnn_confidence', 'cnn_accuracy'])
        
        # Combine data for plotting
        for i, d in enumerate(trad_data):
            w.writerow([i, 'traditional', d['wait'], d['max_wait'], sum(d['queues']), d['arrived'], d['speed'],
                        d['co2'], d['fuel'], d['counts'][0], d['counts'][1], d['green'][0], d['green'][1],
                        d['cnn_p'], d['cnn_c'], d['cnn_a']])
        
        for i, d in enumerate(pso_data):
            w.writerow([i + SIM_STEPS, 'pso', d['wait'], d['max_wait'], sum(d['queues']), d['arrived'], d['speed'],
                        d['co2'], d['fuel'], d['counts'][0], d['counts'][1], d['green'][0], d['green'][1],
                        d['cnn_p'], d['cnn_c'], d['cnn_a']])

    # Summary
    s = {
        'traditional': {
            'avg_wait_time': np.mean([d['wait'] for d in trad_data]),
            'avg_queue_length': np.mean([sum(d['queues']) for d in trad_data]),
            'avg_co2': np.mean([d['co2'] for d in trad_data]),
            'avg_fuel': np.mean([d['fuel'] for d in trad_data]),
            'avg_speed': np.mean([d['speed'] for d in trad_data]),
            'max_wait_time': max([d['max_wait'] for d in trad_data])
        },
        'pso_cnn': {
            'avg_wait_time': np.mean([d['wait'] for d in pso_data]),
            'avg_queue_length': np.mean([sum(d['queues']) for d in pso_data]),
            'avg_co2': np.mean([d['co2'] for d in pso_data]),
            'avg_fuel': np.mean([d['fuel'] for d in pso_data]),
            'avg_speed': np.mean([d['speed'] for d in pso_data]),
            'max_wait_time': max([d['max_wait'] for d in pso_data])
        }
    }
    
    t, p = s['traditional'], s['pso_cnn']
    s['improvements'] = {
        'wait_time': (t['avg_wait_time'] - p['avg_wait_time']) / t['avg_wait_time'] * 100,
        'queue_length': (t['avg_queue_length'] - p['avg_queue_length']) / t['avg_queue_length'] * 100,
        'co2_emissions': (t['avg_co2'] - p['avg_co2']) / t['avg_co2'] * 100,
        'fuel_consumption': (t['avg_fuel'] - p['avg_fuel']) / t['avg_fuel'] * 100,
    }
    
    if cnn: s['cnn_inference'] = cnn.get_accuracy_stats()
    
    with open(os.path.join(RESULTS_DIR, "simulation_summary.json"), 'w') as f:
        json.dump(s, f, indent=2)

    print("\n[DONE] Simulation Complete.")
    print(f"   Wait Time Improvement: {s['improvements']['wait_time']:.1f}%")

if __name__ == "__main__":
    main()
