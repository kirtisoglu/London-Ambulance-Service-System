# FalCom local reruns

Extract this folder on the computer that will run the experiments. The launcher runs Python processes on that computer. Setup downloads the pinned repositories and Python packages. The experiment commands do not submit jobs to a remote service. No historical numerical outputs are bundled as new results.

## Start on macOS or Linux

Install Git and Python 3.12 first. From the extracted FalCom-local directory run

    bash run.sh setup
    bash run.sh test
    bash run.sh plan

Setup creates a .venv here and downloads the London input repository at revision 15e76ea2781cc32f20016d91d9d14b055e88c829 and FalcomChain at af811ee8bb1a691bb666f312201c54b3887e776c. Existing checkouts elsewhere are untouched. If setup reports a Parquet error, check that the London data files have downloaded in full, including Git LFS objects if applicable. The test runs 20 London proposals. The plan command prints 143 scheduled sampler commands without launching them.

## Choose the scope

- bash run.sh pilot runs four short London chains of 2,500 proposals and checks their saved plans.
- bash run.sh london runs four baseline chains, one Group initialization, four uniform-demand chains and four wider-tolerance chains. It independently checks the baseline snapshots. The eight London annealing runs are in the separate anneal family.
- bash run.sh exact runs the 3 by 4 transition calculation, small-instance enumeration and seven formulation checks.
- bash run.sh all runs the exact stage and all nine sampler families in sequence. It includes the pilot and london batches. It does not run licensed MIP solves.
- bash run.sh solver runs only the three intersection MIPs. A working Gurobi license and gurobipy inside .venv are needed. Install the Python interface with .venv/bin/python -m pip install gurobipy if needed.
- bash run.sh full combines all and solver. If you have already completed all, use solver alone to avoid repeating the sampler runs.

Individual sampler family names are pilot, small, scale, multistart, benchmark, london, sensitivity, components and anneal. For example, bash run.sh small runs the four enumeration simulation series and checks the mixed series. Use one family at a time if you need shorter jobs. Keep the computer awake. The complete schedule can take days and the larger small-grid chains can use substantial RAM. There is no automatic resume. A failed initialization remains a failure. No constraint is weakened on retry.

## What to retain

Each invocation creates a fresh timestamped directory under runs. Keep its environment.json, status.json, stages.jsonl, SHA256SUMS, logs and the individual family folders. Each family manifest lists the requested settings, return codes and wall times. Inspect status.json for failed stages and retained logs for solver bounds. Missing status.json indicates the job did not finish cleanly. Log files can include paths from the executing machine. Review them before public release.

Each sampler archive contains the initial assignment, node IDs, assignments sampled at the configured stride, best recorded plan, per-step scores, acceptance indicators and timings. A site's identity in the assignment array is its node ID. The columns give the lower-level facility, upper-level facility and the district capacity. Steps and seeds are stored in the metadata. Timings include validation and computing both facility assignments. Historical timing tables used a different procedure.

## Reporting

Only describe a result as run locally after its job finishes on the stated computer and the corresponding statistic is recomputed from the new outputs. Merely checking an old plan on that machine does not change its origin. The new schedule enforces both nominal and effective feasibility. The solver stage benchmarks the intersection. It does not reproduce the historical outer-only or relaxed controls. The schedule does not generate every historical figure or rewrite the paper. Keep previous numbers labeled as archived until their replacements have been calculated and checked. Record the actual operating system, CPU, Python version and solver settings for each experiment series. Do not infer physical location or single-core affinity from thread limits alone.
