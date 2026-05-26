import traci
import random
import time
from pyswarm import pso


def get_mock_vehicle_counts():
    return [random.randint(5, 30) for _ in range(3)]


# --- PSO Part: Optimize green light timings based on traffic ---
def fitness_function(green_times):
    traffic = get_mock_vehicle_counts()
    wait_score = 0

    for i in range(len(traffic)):
        ideal_time = traffic[i] / sum(traffic) * 100
        wait_score += abs(green_times[i] - ideal_time)

    return wait_score


def optimize_timings():
    lb = [10, 10, 10]
    ub = [60, 60, 60]

    best_timing, _ = pso(
        fitness_function,
        lb,
        ub,
        swarmsize=10,
        maxiter=10
    )

    return best_timing


# --- TraCI Control Part: Connect to SUMO and control lights ---
def run_simulation():

    step = 0

    sumo_cmd = [
        "sumo-gui",
        "-c",
        r"C:\Users\swath\Desktop\ICIOT\simulation\pythonProject10\network\testt2.sumocfg"
    ]

    traci.start(sumo_cmd)
    print("SUMO simulation started...")

    traditional_timings = [30, 30, 30]

    while step < 500:

        traci.simulationStep()

        time.sleep(0.1)

        if step == 1:
            print("\n--- Traditional Phase ---")
            print(f"Traditional Timings applied: {traditional_timings}")
            apply_signal_timings(traditional_timings)

        if step % 100 == 0 and step != 0:
            print(f"\n--- PSO Phase at Step {step} ---")
            print(f"Previous Traditional Timings: {traditional_timings}")

            new_timings = optimize_timings()
            print(f"New PSO Optimized Timings: {new_timings}")

            apply_signal_timings(new_timings)

        step += 1

    traci.close()
    print("SUMO simulation ended.")


def apply_signal_timings(green_times):

    traffic_lights = ["J4"]

    for tls_id in traffic_lights:
        programs = traci.trafficlight.getCompleteRedYellowGreenDefinition(tls_id)

        if programs:
            program = programs[0]

            for i in range(len(green_times)):
                if i < len(program.phases):
                    program.phases[i].duration = int(green_times[i])

            traci.trafficlight.setCompleteRedYellowGreenDefinition(tls_id, program)


if __name__ == "__main__":
    run_simulation()
