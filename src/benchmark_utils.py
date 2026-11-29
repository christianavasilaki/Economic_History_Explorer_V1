import gc
import statistics
import time
import tracemalloc

import pandas as pd
from IPython.display import display


def compare_implementations(
    original_func,
    experimental_func,
    data,
    indicators=None,
    scenarios=None,
    repetitions=8,
    number=5,
    practical_threshold_pct=5.0,
    original_name="Original",
    experimental_name="Experimental",
):
    """
    Compare two implementations using:

    1. Output equivalence
    2. Execution time
    3. CPU processing time
    4. Peak tracked memory

    Parameters
    ----------
    original_func : callable
        Reference implementation.

    experimental_func : callable
        Implementation being evaluated.

    data : pd.DataFrame
        Dataset used for benchmarking.

    indicators : list or None
        Indicators passed to both implementations.

    scenarios : dict or None
        Mapping of scenario names to function arguments.

    repetitions : int
        Number of benchmark rounds.

    number : int
        Number of executions per timing measurement.

    practical_threshold_pct : float
        Minimum percentage difference considered meaningful.

    original_name : str
        Display name for the original implementation.

    experimental_name : str
        Display name for the experimental implementation.

    Returns
    -------
    tuple
        performance_details, performance_summary
    """

    # ========================================================
    # STEP 1: VALIDATE PARAMETERS
    # ========================================================

    if repetitions < 2 or number < 1:
        raise ValueError(
            "repetitions must be at least 2 and number at least 1"
        )

    if original_name == experimental_name:
        raise ValueError(
            "Implementation names must be different."
        )

    if scenarios is None:
        scenarios = {
            "Aggregate": {"by_country": False},
            "By country": {"by_country": True},
        }

    variants = {
        original_name: original_func,
        experimental_name: experimental_func,
    }

    details = []
    recommendations = []

    # ========================================================
    # STEP 2: RUN EACH SCENARIO
    # ========================================================

    for scenario_name, kwargs in scenarios.items():

        print(
            f"\nStarting experiment: {scenario_name}",
            flush=True
        )

        # Prepare arguments for both implementations.

        call_kwargs = dict(kwargs)

        if indicators is not None:
            call_kwargs["indicators"] = indicators

        # ----------------------------------------------------
        # CHECK OUTPUT EQUIVALENCE
        # ----------------------------------------------------

        outputs = {
            name: fn(data, **call_kwargs)
            for name, fn in variants.items()
        }

        pd.testing.assert_frame_equal(
            outputs[original_name],
            outputs[experimental_name]
        )

        print("Output equivalence: PASSED", flush=True)

        del outputs

        # ----------------------------------------------------
        # WARM UP
        # ----------------------------------------------------

        for fn in variants.values():
            fn(data, **call_kwargs)

        # ----------------------------------------------------
        # INITIALIZE MEASUREMENTS
        # ----------------------------------------------------

        measures = {
            name: {
                "Execution time (ms)": [],
                "CPU time (ms)": [],
                "Peak traced memory (MiB)": []
            }
            for name in variants
        }

        # ====================================================
        # STEP 3: REPEAT PERFORMANCE MEASUREMENTS
        # ====================================================

        for round_index in range(repetitions):

            print(
                f"Round {round_index + 1}/{repetitions}",
                flush=True
            )

            names = list(variants)

            if round_index % 2:
                names.reverse()

            for name in names:

                fn = variants[name]

                # --------------------------------------------
                # EXECUTION TIME AND CPU TIME
                # --------------------------------------------

                gc.collect()

                start_wall = time.perf_counter()
                start_cpu = time.process_time()

                for _ in range(number):
                    output = fn(
                        data,
                        **call_kwargs
                    )

                cpu_ms = (
                    (time.process_time() - start_cpu)
                    * 1000 / number
                )

                wall_ms = (
                    (time.perf_counter() - start_wall)
                    * 1000 / number
                )

                del output

                measures[name]["Execution time (ms)"].append(
                    wall_ms
                )

                measures[name]["CPU time (ms)"].append(
                    cpu_ms
                )

                # --------------------------------------------
                # MEMORY CONSUMPTION
                # --------------------------------------------

                gc.collect()

                tracemalloc.start()

                try:
                    output = fn(
                        data,
                        **call_kwargs
                    )

                    peak_mib = (
                        tracemalloc.get_traced_memory()[1]
                        / (1024 ** 2)
                    )

                finally:
                    tracemalloc.stop()

                del output

                measures[name]["Peak traced memory (MiB)"].append(
                    peak_mib
                )

        # ====================================================
        # STEP 4: CALCULATE PERFORMANCE STATISTICS
        # ====================================================

        differences = {}

        metrics = [
            "Execution time (ms)",
            "CPU time (ms)",
            "Peak traced memory (MiB)"
        ]

        for metric in metrics:

            original_values = measures[original_name][metric]
            experimental_values = measures[experimental_name][metric]

            original_median = statistics.median(original_values)
            experimental_median = statistics.median(
                experimental_values
            )

            difference = (
                100 * (
                    experimental_median / original_median - 1
                )
                if original_median
                else float("nan")
            )

            differences[metric] = difference

            details.append({
                "Scenario": scenario_name,
                "Metric": metric,

                original_name: original_median,
                experimental_name: experimental_median,

                "Difference (%)": difference,

                f"{original_name} std dev":
                    statistics.stdev(original_values),

                f"{experimental_name} std dev":
                    statistics.stdev(experimental_values),

                f"{original_name} min": min(original_values),
                f"{experimental_name} min": min(experimental_values),

                f"{original_name} max": max(original_values),
                f"{experimental_name} max": max(experimental_values)
            })

        # ====================================================
        # STEP 5: EVALUATE RESULTS
        # ====================================================

        wall_change = differences["Execution time (ms)"]
        cpu_change = differences["CPU time (ms)"]
        memory_change = differences["Peak traced memory (MiB)"]

        if (
            wall_change > practical_threshold_pct
            and cpu_change > 0
        ):
            decision = f"Prefer {original_name}"

        elif (
            wall_change < -practical_threshold_pct
            and cpu_change < 0
        ):
            decision = f"Prefer {experimental_name}"

        else:
            decision = "No clear performance advantage"

        recommendations.append({
            "Scenario": scenario_name,
            "Outputs identical": True,
            "Execution difference (%)": wall_change,
            "CPU difference (%)": cpu_change,
            "Memory difference (%)": memory_change,
            "Tentative decision": decision
        })

        print(
            f"Completed experiment: {scenario_name}",
            flush=True
        )

    # ========================================================
    # STEP 6: CREATE FINAL DATAFRAMES
    # ========================================================

    performance_details = pd.DataFrame(details)
    performance_summary = pd.DataFrame(recommendations)

    # ========================================================
    # STEP 7: DISPLAY DETAILED RESULTS
    # ========================================================

    print("\n" + "=" * 65)
    print("DETAILED PERFORMANCE COMPARISON")
    print("=" * 65)

    display(performance_details.round(3))

    # ========================================================
    # STEP 8: DISPLAY SUMMARY
    # ========================================================

    print("\n" + "=" * 65)
    print("PERFORMANCE SUMMARY")
    print("=" * 65)

    display(performance_summary.round(3))

    # ========================================================
    # STEP 9: INTERPRETATION
    # ========================================================

    print("\n" + "=" * 65)
    print("INTERPRETATION")
    print("=" * 65)

    print(
        f"Positive differences indicate that {experimental_name} "
        f"uses more resources than {original_name}."
    )

    print(
        f"Negative differences indicate that {experimental_name} "
        f"uses fewer resources than {original_name}."
    )

    print(
        "\nRecommendations use a practical threshold of "
        f"{practical_threshold_pct}%."
    )

    print(
        "These recommendations are preliminary and do not "
        "establish statistical significance."
    )

    print(
        "\nCPU time measures processing time, not CPU utilization."
    )

    print(
        "Peak traced memory does not include every allocation "
        "made internally by Pandas or NumPy."
    )

    print("\nBenchmark completed successfully!")

    # ========================================================
    # STEP 10: RETURN RESULTS
    # ========================================================

    return performance_details, performance_summary