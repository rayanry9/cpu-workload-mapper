#set page(
  paper: "a4",
  margin: (x: 2.25cm, y: 2.35cm),
  numbering: "1",
)
#set text(size: 10.3pt, lang: "en")
#set par(justify: true, leading: 0.62em)
#set heading(numbering: "1.1")
#set math.equation(numbering: "(1)")

#let data = json("../results/summary.json")
#let summary = data.summary
#let rows = data.rows
#let meta = data.metadata

#let fmt(x, d: 2) = {
  let v = calc.round(float(x), digits: d)
  let s = str(v)
  if d <= 0 { return s }
  if not s.contains(".") {
    s = s + "." + "0" * d
  } else {
    let frac = s.split(".").at(1)
    if frac.len() < d { s = s + "0" * (d - frac.len()) }
  }
  s
}
#let signed(x, d: 2) = {
  let v = float(x)
  if v >= 0 { "+" + fmt(v, d: d) } else { fmt(v, d: d) }
}
#let mean-of(rs, key) = {
  if rs.len() == 0 { return 0.0 }
  rs.fold(0.0, (acc, r) => acc + float(r.at(key))) / rs.len()
}
#let wins-of(rs, key) = rs.filter(r => float(r.at(key)) > 0).len()

#let heldout = rows.filter(r =>
  r.flp.starts-with("Style_4/fp_0") and int(r.flp.slice(11, 14)) >= 6
)
#let seen = rows.filter(r => not (
  r.flp.starts-with("Style_4/fp_0") and int(r.flp.slice(11, 14)) >= 6
))

#let unique-floorplans = {
  let out = ()
  for r in rows {
    if not out.contains(r.flp) { out.push(r.flp) }
  }
  out
}

#align(center)[
  #text(size: 19pt, weight: "bold")[
    Thermal-Aware Workload Mapping on Heterogeneous CPU Cores
  ]
  #v(0.25em)
  #text(size: 12.5pt)[
    A Set-Transformer Pointer Policy Trained with Masked PPO and Verified in HotSpot 7.0
  ]
  #v(1.1em)
  #text(size: 11pt)[CS2323 Course Project — Final Report]
  #v(0.2em)
  #text(size: 10pt)[#datetime.today().display("[month repr:long] [day], [year]")]
]

#v(0.7em)

#block(
  fill: luma(245),
  stroke: 0.5pt + luma(200),
  inset: 11pt,
  radius: 4pt,
  width: 100%,
)[
  *Abstract.* We study the problem of placing $N$ heterogeneous workloads
  1-to-1 onto the $N$ cores of a chip floorplan so that the peak steady-state
  temperature $T_max$ is minimised. Cores are modelled as either Performance
  (P) or Efficiency (E) cores with different power draws, and every candidate
  mapping is scored by the HotSpot 7.0 grid model. Placement is formulated as
  a sequential assignment Markov decision process with action masking, which
  reduces the $N!$ permutation space to $N$ valid decisions per episode. A
  permutation-equivariant set-transformer pointer policy is trained with
  masked Proximal Policy Optimisation (PPO) and Generalised Advantage
  Estimation, using a per-floorplan random-mapping baseline to normalise the
  reward across layouts. The final verification covers 23 sample floorplans
  and four workload suites (#summary.rows benchmark rows): the policy reduces
  mean $T_max$ by #fmt(summary.gain_vs_rand) K relative to random valid
  mappings and wins #summary.wins_vs_rand of #summary.rows rows; it is within
  #fmt(-summary.gain_vs_greedy) K of a strong greedy thermal heuristic on
  average (winning #summary.wins_vs_greedy of #summary.rows rows) while
  remaining layout-agnostic and taking #fmt(summary.infer_ms / 1000, d: 2) s
  per mapping, including the final HotSpot verification. Five floorplans were
  never used during training and are reported separately: the policy still
  beats random on #wins-of(heldout, "gain_vs_rand") of #heldout.len() held-out
  rows.
]

= Executive Summary

This project builds an end-to-end system for *thermal-aware workload
placement*: given a set of workloads and a chip floorplan, choose which
workload runs on which core so that the peak temperature is as low as
possible. The work spans data preparation, HotSpot integration, reinforcement
learning, training, verification, command-line tooling, and a reproducible
benchmark.

#figure(
  table(
    columns: (auto, 1fr),
    align: (left, left),
    stroke: none,
    [*Task*], [Assign $N$ workloads 1-to-1 to $N$ heterogeneous P/E cores.],
    [*Thermal oracle*], [HotSpot 7.0, steady-state grid mode (`.flp`, `.lcf`,
      `.ptrace`).],
    [*Method*], [Sequential assignment MDP with action masking; masked PPO +
      set-transformer pointer policy.],
    [*Data*], [23 sample 2D floorplans (2 P + 6 E cores each) and a 24-profile
      synthetic $[E_"power", P_"power"]$ workload bank.],
    [*Verification*], [64 automated tests plus a 92-row benchmark against random
      and greedy baselines; five floorplans are held out.],
    [*Outcome*], [Beats random on #summary.wins_vs_rand/#summary.rows rows by
      #fmt(summary.gain_vs_rand) K on average; within
      #fmt(-summary.gain_vs_greedy) K of greedy on average; beats random on all
      held-out rows.],
  ),
  caption: [Project at a glance.],
)

The remainder of the report is organised as follows. Section 2 places the
final submission in the context of the project stages. Sections 3–5 cover the
background, the formal formulation, and the implementation. Section 6
describes the verification approach, Section 7 the experimental setup, and
Section 8 the results. Section 9 lists the changes made after the status
presentation. Section 10 clearly separates the items that were planned but
are *not* part of this submission, and Section 11 lists possible extensions.
Section 12 contains the LLM-usage disclosure and sources.

= Project Evolution and Scope

The work was carried out in four stages. The final submission is the result of
consolidating all of them into one package and one verified report.

#figure(
  table(
    columns: (auto, 1fr, 1fr),
    align: (left, left, left),
    stroke: none,
    table.header([Stage], [Main work], [Output]),
    [1. Data and baseline],
    [Floorplan parsing, HotSpot 7.0 grid-mode runner, sample-dataset
      integration, random-mapping baseline.],
    [Working 2D dataset and thermal evaluation path.],
    [2. RL pipeline],
    [Sequential assignment environment, set-transformer pointer policy,
      masked PPO + GAE training loop, checkpointing.],
    [Trained policy checkpoint and training script.],
    [3. Training and status presentation],
    [Training run, inference script, status report describing the implemented
      components and open verification work.],
    [Checkpoint, inference path, and status presentation.],
    [4. Verification and consolidation],
    [Full test suite, refactor into an importable package, command-line tools,
      expanded 23-floorplan benchmark, held-out analysis, documentation,
      final report, submission packaging.],
    [This report, `results/`, `tests/`, CLIs, and the submission zip.],
  ),
  caption: [Project stages and their outputs.],
)

*Scope of the final evaluation.* The quantitative study uses the 2D sample
floorplans, each with eight cores (two P-cores and six E-cores). The
implementation is core-count agnostic through padding masks, but only this
2D/8-core setting is measured in this report. The workload model is a
synthetic bank of $[E_"power", P_"power"]$ pairs; it is not derived from
instruction-level profiling.

= Background

== Thermal modelling with HotSpot

HotSpot solves the thermal RC network of a chip stack. In grid mode, a
floorplan is rasterised into a regular grid and the steady-state temperature
of every cell is obtained from the power trace. A floorplan file (`.flp`)
describes rectangular blocks by name, width, height, and lower-left
coordinate; a layer configuration file (`.lcf`) lists the layers of the stack,
their material properties, and which layers dissipate power. A power trace
(`.ptrace`) gives the power of each block.

Our runner writes a one-row `.ptrace` for the current mapping, invokes
HotSpot with `-model_type grid`, `-grid_layer_file`, and
`-grid_steady_file`, and takes the maximum temperature over all grid cells as
$T_max$.

== Heterogeneous P/E cores

The sample floorplans contain two large P-cores (`Core_0`, `Core_1`) and six
smaller E-cores (`Core_2` … `Core_7`). Each workload is summarised by two
powers: $E_"power"$ on an E-core and $P_"power"$ on a P-core. The effective
power assigned to a core therefore depends on both the workload and the core
type. The final workload bank contains 24 profiles, from
$[0.35, 0.90]$ W (idle/memory-bound) to $[5.35, 23.50]$ W (heavy
floating-point/SIMD load).

== Masked PPO and pointer policies

PPO is an on-policy actor-critic algorithm that clips the probability ratio
between the old and the new policy. When only some actions are valid, invalid
actions are assigned a very negative logit before the softmax, so the
categorical distribution has zero probability on occupied cores. A pointer
head scores each candidate core with a query-key dot product derived from the
current workload state and the core embedding. The action space stays at $N$
and the policy is indifferent to the arbitrary order in which cores appear in
the floorplan file.

= Problem Formulation

== State and action

At step $t$ the observation contains:

- per-core features $x_i in R^6$ = (normalised centre $x$, normalised centre
  $y$, normalised area, P/E tag, currently assigned power, occupancy flag);
- global features $g in R^6$ = (current $E_"power"$, current $P_"power"$, mean
  of remaining $P_"power"$, maximum of remaining $P_"power"$, fraction of free
  E-cores, fraction of free P-cores).

The action $a_t in {0, ..., N-1}$ selects a free core for workload $t$. A
boolean mask $m_t$ marks free cores; occupied cores receive logit $-10^8$.
The transition marks the chosen core occupied, assigns
$p = [E_("power", t), P_("power", t)]["type"(a_t)]$, and advances $t$. The
episode ends after exactly $N$ steps, so every episode is a complete 1-to-1
mapping.

== Reward

The terminal reward is the negative temperature rise over a reference value:
$ r = -(T_max - t_"baseline") $
Here $t_"baseline"$ is the mean $T_max$ of random valid mappings on the same
floorplan. This normalisation keeps the reward scale comparable across
layouts; intermediate rewards are zero. The reference is estimated once per
floorplan with ten parallel HotSpot solves. Because the reward arrives only at
the end, the discount factor is $gamma = 1$ and advantages use GAE with
$lambda = 0.95$.

== Baselines

Two baselines are evaluated on the same workloads and floorplan:

- *Random*: mean $T_max$ over 20 random valid permutations.
- *Greedy*: sort workloads by $P_"power" - E_"power"$ descending and place
  them on E-cores first, then on P-cores. Intuitively, workloads that would
  become much hotter on a P-core are placed where they draw less power.

The comparison against random measures whether learning helps at all. The
greedy comparison is the stronger test: it encodes the dominant thermal
effect in the P/E model and is difficult to beat on these layouts.

= Implementation Details

The final code is a Python package under `src/workload_mapper/` plus thin
command-line scripts under `scripts/`. The two earlier monolithic scripts
(`src/main.py` and `src/inference.py`) are retained only in the git history;
they are not used by the final submission.

#figure(
  table(
    columns: (auto, 1fr),
    align: (left, left),
    stroke: none,
    table.header([Module], [Responsibility]),
    [`config.py`], [Paths, P/E prefixes, ambient temperature, 24-profile
      workload bank, training defaults.],
    [`floorplan.py`], [`.flp` parsing, normalisation, core typing, catalog
      discovery, floorplan resolution.],
    [`thermal.py`], [HotSpot steady-state runner, dependency-injected solver
      interface, error handling and validation.],
    [`env.py`], [Sequential assignment environment, action masks, reward,
      scenario sampling, result cache.],
    [`model.py`], [Set-transformer pointer actor-critic, checkpoint loading and
      architecture inference.],
    [`ppo.py`], [Masked PPO, GAE, rollout collection, checkpointing.],
    [`evaluate.py`], [Deterministic inference, baselines, benchmark suites,
      aggregation, CSV/JSON I/O.],
    [`cli.py`], [Shared argument parsing and console helpers for the scripts.],
  ),
  caption: [Final package layout.],
)

== Floorplan parser

`parse_flp` reads a `.flp` file, ignores comments, computes the chip bounding
box, normalises every core centre to $[0,1]^2$, and normalises core areas by
the largest core. P-core prefixes are checked before E-core prefixes because
`Core_0_` and `Core_1_` also match the generic E-core prefix `Core_`.
Non-core blocks (fillers, TIM) become fixed zero-power blocks. A catalog
builder discovers all 23 sample floorplans, infers the matching `.lcf`, and
exposes keys such as `Style_3/fp_001`. A resolver accepts a catalog key, a
bare folder name (when unambiguous), or a path to a custom `.flp`; when
pointing at a file without an explicit layer file, the corresponding `.lcf`
is inferred.

== Workload model

The workload bank is a 24-row table of $[E_"power", P_"power"]$ pairs in W.
It is sampled with replacement to create one workload set per floorplan for
training or evaluation. The bank is deliberately synthetic: it spans idle and
memory-bound profiles through integer, encryption, and heavy FP/SIMD kernels.
This gives a controlled spread of P/E power gaps without requiring hardware
counters. The limitation is discussed in Section 10.

== Thermal runner and caching

`run_hotspot_steady` writes a one-row `.ptrace` into a temporary directory on
`/dev/shm` (falling back to the system temporary directory), runs HotSpot
inside the layer folder, validates the exit status and output file, and
returns the peak temperature in Kelvin. Invalid powers, a missing binary, a
missing `.lcf`, a timeout, or an empty result raise a descriptive
`ThermalError`. The environment caches results by
`(floorplan, rounded per-core powers)`, which removes duplicate solves during
training and baseline evaluation. The solver is injected into the
environment, so tests replace HotSpot with a deterministic function and run
in milliseconds.

== Environment

`CoreMappingEnv` implements `reset`, `step`, and `action_masks` for one or
more scenarios. Each episode assigns workloads in order; the per-core
observation includes geometry, type, assigned power, and occupancy, while the
global observation summarises the current and remaining workloads and the
fraction of free P/E cores. The environment is deliberately framework-free;
PPO only needs arrays and a solver. Scenario sampling is seeded and
repeatable, and the complete assignment is returned in the terminal `info`
dictionary for inspection.

== Policy network

The actor-critic embeds each core with a two-layer MLP, applies two
transformer encoder layers (four heads, $d_"model" = 128$, feed-forward width
256) and uses masked mean pooling for the critic. The actor projects the
global features into a query and the encoded cores into keys; logits are the
dot product $q dot k_j$ divided by $sqrt(d)$, masked before the categorical
distribution. Core padding masks support mixed core-count batches. The
released checkpoint has 349,185 parameters.

== PPO training

Rollouts collect 512 environment steps, with padding to the largest core
count in the batch. Advantages are computed with GAE and PPO performs four
epochs of minibatch updates. The checkpoint with the lowest mean episode
$T_max$ per update is saved as
`checkpoints/best_hotspot_mapper.pt`. Training settings are listed below.

#figure(
  table(
    columns: (auto, auto),
    align: (left, left),
    stroke: none,
    table.header([Hyperparameter], [Value]),
    [Updates], [200],
    [Steps per rollout], [512],
    [PPO epochs], [4],
    [Minibatch size], [64],
    [Learning rate], [3e-4 (Adam, eps 1e-5)],
    [Discount $gamma$], [1.0],
    [GAE $lambda$], [0.95],
    [Clip $epsilon$], [0.2],
    [Value coefficient], [0.5],
    [Entropy coefficient], [0.01],
    [Gradient clipping], [0.5],
    [Reward reference], [random-mapping $t_"baseline"$ per floorplan],
  ),
  caption: [Training configuration used for the released checkpoint.],
)

== Benchmark suites

Four suites stress different aspects of the workload distribution:

- *Mixed*: uniform samples from the workload bank.
- *Skewed*: one quarter of the workloads from the hottest quartile and the
  rest from the cooler half.
- *Heavy stress*: every workload sampled from the top half of the bank.
- *Order invariance*: the same workload multiset presented in five different
  arrival orders.

Each suite contributes five workload sets per floorplan. The four suites and
23 floorplans give #summary.rows benchmark rows.

== Command-line and reproducibility tooling

Three command-line tools expose the implementation:

- `scripts/predict.py --floorplan ... --checkpoint ...` maps workloads on one
  chosen floorplan and verifies the result with HotSpot.
- `scripts/evaluate.py --floorplan ... --checkpoint ...` (or `--all`, or
  `--quick`) runs the benchmark against the baselines and writes CSV/JSON.
- `scripts/train.py` trains a new checkpoint, optionally resuming from an
  existing one.

`scripts/summarize_results.py` rebuilds the JSON summary from a CSV, and
`scripts/package_submission.sh` builds and validates the submission archive.
Floorplans can be selected by catalog key, bare name, or path; checkpoints can
be selected by path. The result JSON records the checkpoint SHA-256, seed,
library versions, and floorplan list.

= Verification Approach

Verification combines automated tests with a full benchmark reproduction. The
goal is to check correctness of the individual components, the interface
between them, and the final quantitative claims.

== Automated tests

The final suite contains 64 tests. Tests that need the real HotSpot binary
skip automatically when it is absent; the rest run without a thermal
simulator.

#figure(
  table(
    columns: (auto, auto, 1fr),
    align: (left, center, left),
    stroke: none,
    table.header([Test file], [Tests], [Focus]),
    [`test_floorplan.py`], [13], [All 23 floorplans parse; 2 P + 6 E
      cores; normalisation; LCF inference; catalog resolution; malformed
      files.],
    [`test_env.py`], [9], [Action masks, invalid actions, P/E power selection,
      terminal reward, observation shapes, caching, scenario validation.],
    [`test_model.py`], [7], [Forward shapes, masking, padding, variable core
      counts, save/load determinism, released checkpoint.],
    [`test_ppo.py`], [5], [GAE hand calculation, padding, tiny end-to-end
      training and checkpoint.],
    [`test_evaluate.py`], [14], [Valid permutations, baselines, suite
      construction, inference, summary/CSV/JSON, workload files.],
    [`test_thermal_integration.py`], [5], [Real HotSpot solves,
      reproducibility, temperature monotonicity, error handling.],
    [`test_cli_end_to_end.py`], [7], [List commands, `predict`, `evaluate
      --quick`, JSON output, released checkpoint.],
    [`test_results.py`], [4], [Committed CSV/JSON completeness and internal
      consistency.],
  ),
  caption: [Automated test inventory (64 tests).],
)

== Correctness checks

The key checks are:

- *Constraint validity*: every episode fills every core exactly once; the
  assignment is a permutation by construction. Tests assert sorted workload
  indices and core names, and that the selected power matches the workload's
  E/P power for the chosen core type.
- *Masking*: occupied cores are excluded from `action_masks()`; invalid
  actions raise; the policy assigns zero probability to masked cores.
- *Reward and cache*: the terminal reward equals
  $-(T_max - t_"baseline")$; repeated identical mappings reuse the cache and
  do not invoke the solver again.
- *Model and checkpoint*: forward shapes, padding invariants, save/load
  determinism, and the released checkpoint all pass.
- *Thermal sanity*: real HotSpot results are reproducible; raising P-core
  power raises $T_max$; a normal 8-core mapping lies in a sane temperature
  range.
- *CLI behaviour*: unknown floorplans are rejected with a clear message;
  `--list-floorplans` returns all 23 entries; `predict` emits a valid
  permutation and JSON; `evaluate --quick` writes a consistent row.
- *Results consistency*: the committed CSV has one row per floorplan and
  suite (92 rows), all values are finite, gains are consistent with the
  means, and the JSON summary matches the CSV. The policy beats random on
  every committed row.

== Benchmark protocol

The full benchmark uses 23 floorplans, four suites, five workload sets per
suite, and 20 random mappings per workload set. For every workload set the
protocol runs the deterministic policy once (including one final HotSpot
solve), 20 random mappings, and one greedy mapping. This is 460 workload sets
and about 10,120 HotSpot solves in total. The run reported here took about
29.5 minutes on the 16-core CPU, with random baselines parallelised across up
to 16 HotSpot processes.

== Zero-shot protocol

The released checkpoint was trained on 18 floorplans: `Style_1`–`Style_3` and
`Style_4/fp_001` … `fp_005`. The five `Style_4` floorplans `fp_006` …
`fp_010` were not used for training. They are included in the final benchmark
without retraining, so their rows are a direct zero-shot test of layout
transfer.

= Experimental Setup

#figure(
  table(
    columns: (auto, 1fr),
    align: (left, left),
    stroke: none,
    table.header([Item], [Setting]),
    [Floorplans], [23 2D sample floorplans (3 `Style_1`, 5 `Style_2`,
      5 `Style_3`, 10 `Style_4`); 8 cores each (2 P, 6 E).],
    [Training split], [18 floorplans (`Style_4/fp_001` … `fp_005`).],
    [Held-out split], [5 floorplans (`Style_4/fp_006` … `fp_010`).],
    [Workload bank], [24 synthetic $[E_"power", P_"power"]$ profiles,
      0.35–5.35 W / 0.90–23.50 W.],
    [Suites], [mixed, skewed, heavy stress, order invariance.],
    [Samples], [5 workload sets per suite; 20 random mappings per set.],
    [Thermal model], [HotSpot 7.0, steady-state grid mode.],
    [Hardware], [16-core CPU, no GPU required.],
    [Software], [Python #meta.python, PyTorch #meta.torch, NumPy #meta.numpy.],
  ),
  caption: [Experimental configuration.],
)

The checkpoint metadata in `results/summary.json` records the checkpoint
SHA-256, RNG seed, sample counts, and library versions. The benchmark CSV has
one row per floorplan × suite with random, greedy, and RL mean temperatures,
standard deviations, gains, inference time, and the number of seeds.

= Results

== Overall comparison

#figure(
  table(
    columns: 5,
    align: center,
    stroke: none,
    table.header(
      [Metric], [Random], [Greedy], [RL policy], [RL vs greedy],
    ),
    [Mean $T_max$ (K)],
    [#fmt(summary.rand_mean)],
    [#fmt(summary.greedy)],
    [#fmt(summary.rl_mean)],
    [#signed(summary.gain_vs_greedy)],
    [Gain vs random (K)], [—], [—], [#signed(summary.gain_vs_rand)], [—],
    [Rows won], [—], [—],
    [#summary.wins_vs_rand / #summary.rows],
    [#summary.wins_vs_greedy / #summary.rows],
    [Mean inference time (s)], [—], [—],
    [#fmt(summary.infer_ms / 1000)], [—],
  ),
  caption: [Overall benchmark results across #summary.floorplans floorplans.],
)

Across #summary.rows rows the policy is consistently cooler than random
placement: it wins #summary.wins_vs_rand of #summary.rows comparisons, with a
mean gain of #fmt(summary.gain_vs_rand) K. This confirms that the policy uses
floorplan geometry and core type rather than reproducing a random schedule.
Against greedy, the mean difference is #signed(summary.gain_vs_greedy) K and
the policy wins #summary.wins_vs_greedy of #summary.rows rows. The greedy rule
is a strong thermal baseline on these layouts, so matching it within
#fmt(-summary.gain_vs_greedy) K is a meaningful result. The policy's advantage
is that it is layout-agnostic, needs no per-layout heuristic tuning, and
produces a complete mapping in #fmt(summary.infer_ms) ms including the final
HotSpot verification; the neural forward pass itself is a small fraction of
that time.

== Per-suite behaviour

#figure(
  table(
    columns: 7,
    align: center,
    stroke: none,
    table.header(
      [Suite], [Random], [Greedy], [RL], [Gain vs random], [Gain vs greedy], [Wins vs greedy],
    ),
    ..summary.by_suite.pairs().map(pair => {
      let name = pair.at(0)
      let s = pair.at(1)
      (
        [#name],
        [#fmt(s.rand_mean)],
        [#fmt(s.greedy)],
        [#fmt(s.rl_mean)],
        [#signed(s.gain_vs_rand)],
        [#signed(s.gain_vs_greedy)],
        [#s.wins_vs_greedy / #s.rows],
      )
    }).flatten(),
  ),
  caption: [Mean peak temperature (K) by workload suite.],
)

The largest gain over random appears in the mixed, skewed, and order-invariance
suites, where the workload mix offers room for a smart assignment. The heavy
stress suite is dominated by intense workloads, so all mappings are hot and
the relative differences shrink; this is also where the policy trails greedy
most clearly. The order-invariance suite shows that the policy remains
competitive when the same workloads arrive in different orders, although the
sequential formulation does not make the policy exactly invariant to arrival
order.

== Held-out floorplans

#figure(
  table(
    columns: 5,
    align: center,
    stroke: none,
    table.header([Subset], [Rows], [Random], [Greedy], [RL]),
    [Seen during training], [#seen.len()], [#fmt(mean-of(seen, "rand_mean"))],
    [#fmt(mean-of(seen, "greedy"))], [#fmt(mean-of(seen, "rl_mean"))],
    [Held-out, Style_4/fp_006–010], [#heldout.len()],
    [#fmt(mean-of(heldout, "rand_mean"))], [#fmt(mean-of(heldout, "greedy"))],
    [#fmt(mean-of(heldout, "rl_mean"))],
  ),
  caption: [Zero-shot comparison on floorplans unseen during training.],
)

The held-out floorplans are handled without retraining. The policy beats
random on #wins-of(heldout, "gain_vs_rand") of #heldout.len() held-out rows
(mean gain #fmt(mean-of(heldout, "gain_vs_rand")) K) and trails greedy by
#fmt(-mean-of(heldout, "gain_vs_greedy")) K. Their absolute temperatures are
close to the seen subset, which indicates that the policy relies on learned
spatial features rather than memorising particular layouts. The
per-floorplan breakdown in Appendix A shows the same pattern at finer
granularity.

== Discussion

Three observations stand out.

- *Random placement is a weak reference.* Random permutations often put
  high-power workloads on adjacent P-cores, producing clustered hotspots. The
  policy avoids this by spreading heat sources and using E-cores for
  workloads with a large P/E power gap.
- *Greedy is strong.* Sorting by $P_"power" - E_"power"$ directly targets the
  quantity that drives P-core heating. The learned policy matches it on
  average and wins some rows, but does not dominate it. This is a fair and
  demanding baseline, and the result is reported without overclaiming.
- *The mapping cost is dominated by verification.* The policy forward pass is
  cheap, but every mapping is verified by a HotSpot solve, which is why the
  reported end-to-end time is sub-second rather than milliseconds.

= Changes After the Status Presentation

The status report presented an implemented RL pipeline but left verification
open and used the original two-script structure. The final submission changed
the following.

#figure(
  table(
    columns: (auto, 1fr, 1fr),
    align: (left, left, left),
    stroke: none,
    table.header([Area], [At the status presentation], [Final submission]),
    [Verification],
    [“Proper verification remains”; no full benchmark table.],
    [64 automated tests, 92-row benchmark, held-out analysis, committed
      CSV/JSON with metadata.],
    [Code structure],
    [Two large scripts with duplicated parser/model/runner code and import-time
      side effects.],
    [Importable package with one implementation per component and thin
      command-line entry points.],
    [Command line],
    [Example code at module import; no selectable checkpoint/floorplan CLI.],
    [`predict`, `evaluate`, `train`, and `summarize_results` tools with
      explicit `--floorplan` and `--checkpoint` options.],
    [Evaluation coverage],
    [18 training floorplans; no unseen-layout test.],
    [All 23 floorplans, including five held-out floorplans, four suites, and
      five seeds per suite.],
    [Robustness],
    [Hardcoded paths, silent subprocess failures, limited error reporting.],
    [Path resolution from the project root, validated HotSpot I/O, clear
      errors, cache keys, and checkpoint architecture inference.],
    [Documentation and packaging],
    [Empty README; status report only.],
    [Full root/package/report README set, final report, results and test
      documentation, Makefile, and validated submission zip.],
    [Repository cleanup],
    [Unused C/CMake demo alongside the Python pipeline.],
    [C/CMake demo removed; the Python package is the single maintained
      implementation.],
  ),
  caption: [Consolidated changes made after the status presentation.],
)

= Planned but Not Completed

The following items were part of the earlier plan but are *not implemented or
not evaluated* in this submission. They are listed separately so that the
final report does not imply otherwise.

- *Instruction-level workload estimator.* The intended estimator would derive
  $[E_"power", P_"power"]$ from instruction mixes, CPU specifications, and
  workload analysis. It was not built; the final system uses the 24-profile
  synthetic workload bank described in Section 5.3.
- *Dynamic, time-aware scheduling.* The current system produces one static
  1-to-1 mapping and evaluates it in steady state. Transient HotSpot runs,
  workload durations, thread migration, and runtime scheduling were not
  implemented.
- *Thermal–performance co-optimisation.* The reward contains only temperature.
  No IPC/throughput term or P-core utilisation objective was added, so the
  system does not trade temperature against performance.
- *Quantitative spatial-sanity metric.* The earlier plan mentioned checking
  that hot workloads are placed away from adjacent central P-cores. The final
  verification checks constraints and actual temperatures, but does not
  implement a separate spatial-distance metric.
- *Broader layout and core-count coverage.* Only 2D eight-core floorplans were
  evaluated. The architecture supports other core counts through padding, but
  3D stacks, larger core counts, and heterogeneous core counts were not
  benchmarked.

= Future Extensions

- *Workload power estimation.* Replace the synthetic bank with measurements
  from Intel RAPL/turbostat or an instruction-mix model, and calibrate P/E
  power for the target microarchitecture.
- *Transient and dynamic scheduling.* Use HotSpot transient mode with
  time-varying `.ptrace` workloads, include workload durations and migration
  cost, and evaluate scheduling policies over time rather than one static
  assignment.
- *Thermal–performance co-optimisation.* Add throughput or IPC to the reward
  and study the Pareto frontier between peak temperature and P-core use.
- *Larger and 3D layouts.* Extend the benchmark to the 3D sample stacks and to
  floorplans with more cores, and test zero-shot transfer across core counts.
- *Stronger policy optimisation.* Train longer, add a greedy/heuristic prior
  or rollout-time search over the top-$k$ pointer actions, and compare against
  additional heuristics.
- *Hardware validation.* Run the selected mappings on real P/E hardware and
  compare the predicted temperatures and power with on-chip sensors.

= LLM Usage, Sources, and Attribution

== LLM usage

An LLM coding assistant (OpenCode) was used as a productivity aid during the
project, mainly for:

- drafting and refactoring parts of the Python package, command-line tools,
  and test scaffolding;
- explaining PPO, GAE, transformer, and pointer-network concepts;
- editorial help with report structure and wording.

The author defined the problem and the MDP, chose the policy architecture and
baselines, integrated HotSpot and the sample dataset, defined the workload
bank, ran training and evaluation, verified the reported numbers, and made the
final technical decisions. No experimental result in this report was produced
by the LLM; all numbers come from the committed benchmark and test runs.

== Sources used

The report and implementation draw on the following sources.

#set enum(numbering: "[1]")

1. W. Huang, S. Ghosh, S. Velusamy, K. Sankaranarayanan, K. Skadron, and
   M. R. Stan. HotSpot: A compact thermal modeling methodology for
   early-stage VLSI design. _IEEE Transactions on VLSI Systems_, 14(5), 2006.
2. HotSpot 7.0 source repository, `https://github.com/uvahotspot/HotSpot`;
   the benchmark uses submodule commit `f18831e`.
3. J. Schulman, F. Wolski, P. Dhariwal, A. Radford, and O. Klimov. Proximal
   Policy Optimization Algorithms. _arXiv:1707.06347_, 2017.
4. J. Schulman, P. Moritz, S. Levine, M. Jordan, and P. Abbeel. High-Dimensional
   Continuous Control Using Generalized Advantage Estimation. _ICLR_, 2016.
5. O. Vinyals, M. Fortunato, and N. Jaitly. Pointer Networks. _NeurIPS_, 2015.
6. A. Vaswani et al. Attention Is All You Need. _NeurIPS_, 2017.
7. The `Sample_dataset` floorplans, layer configurations, power traces, and
   preview images were provided as course material for this project.

Software used: Python 3.11, PyTorch, NumPy, pytest, Typst, `uv`, and the
HotSpot 7.0 binaries built from the repository above.

= Conclusion

The final submission is a complete thermal-aware workload mapper: it parses
HotSpot floorplans, evaluates mappings with HotSpot 7.0, trains a
set-transformer pointer policy with masked PPO, verifies the result with an
automated test suite, and compares the policy against random and greedy
baselines on 23 floorplans. The policy produces valid mappings, reduces peak
temperature relative to random placement on every benchmark row, matches a
strong greedy heuristic within #fmt(-summary.gain_vs_greedy) K on average, and
transfers zero-shot to five unseen floorplans. The submission also includes
the command-line tools, documentation, test suite, benchmark artifacts, and
this consolidated report.

#pagebreak()

#heading(numbering: none)[Appendix A: Per-floorplan results]

#let fp-table = table(
  columns: 6,
  align: center,
  stroke: none,
  table.header(
    [Floorplan], [Random], [Greedy], [RL], [Gain vs greedy], [Split],
  ),
  ..unique-floorplans.map(name => {
    let subset = rows.filter(r => r.flp == name)
    let is-held = name.starts-with("Style_4/fp_0") and int(name.slice(11, 14)) >= 6
    (
      [#name],
      [#fmt(mean-of(subset, "rand_mean"))],
      [#fmt(mean-of(subset, "greedy"))],
      [#fmt(mean-of(subset, "rl_mean"))],
      [#signed(mean-of(subset, "gain_vs_greedy"))],
      if is-held { [held-out] } else { [train] },
    )
  }).flatten(),
)
#figure(
  fp-table,
  caption: [Mean peak temperature (K) over the four suites for every floorplan.],
)

The table confirms that the overall averages are not driven by a single easy
layout. The policy's per-floorplan result tracks greedy closely, and the five
held-out floorplans behave like the training layouts.
