# VM Load Balancing: GPC, GA, and TLBO

A runnable research demo based on Emad Alizadeh's original MATLAB thesis files and conference paper. It compares three population-based optimizers on a common virtual-machine scheduling instance. The **GPC scheduling adaptation is a reconstruction**. This demo does **not** reproduce the published experiment.

## Run in MATLAB

1. Extract the ZIP and open the `thesis-demo` folder in MATLAB.
2. Run:

   ```matlab
   run_demo
   ```

This needs base MATLAB only; it uses no external MATLAB toolboxes and does not change the original thesis files. Results go into `results_matlab/`. For a quick, plot-free check:

```matlab
run_demo('results_quick', 300, [11 29], false)
```

The optional arguments are output directory, total objective evaluations **per run**, seed vector, and whether to render the convergence plot. Choose a fresh output directory to keep previous CSVs. The optimizer returns a struct with the methods, seeds, traces and best random keys if you assign the result to a variable.

**Verification status:** The MATLAB source was reviewed but not executed here; no MATLAB or Octave runtime was available. The included Python reference was executed and checked. MATLAB uses a different random-number generator from this Python implementation, so results should be compared within a runtime; the included Python CSVs are not MATLAB outputs.

## Run the tested Python reference

Python 3.10+ and NumPy are required; Matplotlib is only needed for plots.

```sh
python -m pip install -r requirements.txt
python run_reference.py
python -m unittest -v test_reference
```

Use `python run_reference.py --no-plots` if you have NumPy but not Matplotlib. The default destination is `results_python/`; `--out`, `--budget` and `--seeds` override defaults. `reference_results/` already contains the full, tested default Python run.

## Experiment

- **Fixture:** 60 tasks on 6 heterogeneous VMs. The processing and setup-time matrices are exact numeric exports of the `createproblem.m` supplied with the thesis scheduling GA and TLBO. The original fixture identifies these as time values in milliseconds via its experiment scripts. No synthetic measurements are presented as thesis results.
- **Model:** Random keys order the tasks and the five delimiter tokens that divide them into VM lists. Ties are resolved by token index. Each VM processes its list sequentially; after the first task, a sequence-dependent setup time separates consecutive tasks. Makespan is the finish time of the last task across all VMs.
- **Controls:** 50 starting candidates; seeds 11, 29, 47, 71 and 101; identical initial population for all three methods within each seed. Each run gets 3,000 objective evaluations, including the 50 starts and every local-search attempt. A run can stop mid-generation. This deliberately compares evaluation budgets, not generation counts or wall-clock time.
- **Methods:** GA and TLBO are function-based adaptations of the supplied scheduling scripts. GA uses their tournament-selection option (size 5) and the original three-way crossover, mutation and local moves. TLBO retains the teaching, learning and local moves. GPC uses the displacement/substitution rule and constants from the original Sphere script, but switches to scheduling random keys in [0,1] and tests swap and reversal as described in the paper. For each worker, it keeps the best of the incumbent, displacement, swap and reversal; the two local candidates both start at the better of the displacement and incumbent. This search sequence and clipping rule are reconstruction choices, not a claim about missing original source code. Every routine shares the same score and fixture; no toolboxes or GUI selection prompts are used by the demo.
- **Interpretation:** Endpoint medians in the included Python campaign were 660 ms (reconstructed GPC), 562 ms (GA) and 592 ms (TLBO). In this demo, GA had the lowest median. This is a descriptive result from one fixture, five seeds and one implementation, not a statistical claim or a ranking of the published methods. The paper instead reported 40 tasks on 4 or 5 VMs and a different stopping rule. Do not compare the absolute numbers across the two studies.

## Outputs

| File | What it contains |
| --- | --- |
| `summary.csv` | Median, minimum and maximum final makespan by method |
| `trials.csv` | Final makespan and evaluation count for every run |
| `traces.csv` | Best-so-far makespan at every objective evaluation |
| `example_schedules.csv` | Task, VM, start and finish times for the best example schedule of each method at the first seed |
| `convergence.png` | Median convergence by evaluations; Python includes the interquartile band |
| `example_schedules.png` | Python chart of example schedules |

The default Python experiment validates equal budgets, matched initial traces, monotonic best-so-far values, single assignment of every task, exact processing and setup times, and agreement between the exported schedules and objective. The three dedicated tests also check delimiter decoding, empty VMs, tied keys, repeatability, and a budget that cuts through partial generations.

## Source and provenance

- Source code supplied for this demo: `GPC.zip` (original continuous Sphere version), `GA(1).zip` (VM-scheduling GA) and `TLBO.zip` (VM-scheduling TLBO; identical to `TLBO(1).zip`). Originals were not edited or included in this package.
- Optional fixture exporter: `python build_fixture.py "path/to/GA(1).zip" --out new_fixture`. It checks the source archive hash before reading the original numeric arrays. Compare its outputs with `data/` if you want to audit the export.
- Alizadeh, E., Rafiei Nazari, R., & Farazkish, R. (2023). *Improving Load Balancing in Cloud Computing Using the Giza Pyramids Construction Algorithm* [Persian paper; English title translated]. First National Conference on Internet of Things, Ahvaz, Iran. [Civilica proceedings entry](https://civilica.com/doc/1905129/).
- Private review copy. No public repository or redistribution license has been created.
