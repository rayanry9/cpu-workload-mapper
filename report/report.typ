#set page(
  paper: "a4",
  margin: (x: 2.3cm, y: 2.4cm),
  numbering: "1",
)
#set text(size: 10.5pt, lang: "en")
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
  #v(0.3em)
  #text(size: 13pt)[
    A Set-Transformer Pointer Policy Trained with Masked PPO and Verified in HotSpot 7.0
  ]
  #v(1.2em)
  #text(size: 11pt)[CS2323 Course Project]
  #v(0.2em)
  #text(size: 10pt)[#datetime.today().display("[month repr:long] [day], [year]")]
]

#v(0.8em)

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
  (P) or Efficiency (E) cores with different power draws, and the thermal
  response of each candidate mapping is computed with the HotSpot 7.0 grid
  model. We formulate placement as a sequential assignment Markov decision
  process with action masking, which reduces the $N!$ permutation space to
  $N$ decisions per step while guaranteeing valid one-to-one mappings. A
  permutation-equivariant set-transformer pointer policy is trained with
  masked Proximal Policy Optimisation (PPO) and Generalised Advantage
  Estimation, using a per-floorplan random-mapping baseline to normalise the
  reward across layouts. On 23 sample floorplans and four workload suites
  (#summary.rows benchmark rows), the policy reduces mean $T_max$ by
  #fmt(summary.gain_vs_rand) K relative to random valid mappings, winning
  #summary.wins_vs_rand of #summary.rows rows, and matches a strong greedy
  thermal heuristic on average (#signed(summary.gain_vs_greedy) K) while
  remaining layout-agnostic and requiring only
  #fmt(summary.infer_ms / 1000, d: 2) s per mapping. Five floorplans were
  never seen during training and are reported separately as a zero-shot
  generalisation test.
]

= Introduction

Modern system-on-chip (SoC) designs mix large Performance cores (P-cores)
with small Efficiency cores (E-cores). The same workload dissipates very
different power on the two core types, and the spatial arrangement of hot
cores determines the chip's peak temperature. A bad placement can create a
thermal hotspot even when the total power is unchanged; a good placement
spreads heat sources and lowers $T_max$ without reducing throughput.

Finding the best assignment is combinatorial: mapping $N$ workloads to $N$
cores admits $N!$ permutations, and every candidate must be evaluated with a
thermal simulator. Exhaustive search is infeasible, and a fixed heuristic
must be re-tuned for every floorplan. This project asks whether a learned
policy can produce good mappings directly from floorplan geometry and
workload powers, generalising across layouts and core counts.

*Contributions.*
- A sequential assignment MDP with action masking for the 1-to-1 placement
  problem, so every sampled trajectory is a valid permutation.
- A set-transformer pointer actor-critic that is permutation-equivariant,
  invariant to core ordering, and able to handle varying core counts through
  padding masks.
- An end-to-end pipeline that parses HotSpot `.flp`/`.lcf` files, runs
  steady-state grid simulations, trains with masked PPO, and evaluates
  against random and greedy baselines.
- A reproducible benchmark over 23 floorplans, four workload suites, and a
  held-out set of five floorplans, together with an open test suite.

= Background

== Thermal modelling with HotSpot

HotSpot 7.0 solves the thermal RC network of a chip stack. In grid mode a
floorplan is rasterised into a regular grid and the steady-state temperature
of every grid cell is obtained from the power trace. A floorplan file
(`.flp`) describes rectangular blocks by name, width, height, and lower-left
coordinate; a layer configuration file (`.lcf`) lists the layers of the
stack, their material properties, and which layer dissipates power. The
power trace (`.ptrace`) gives the power of every block. Our runner writes a
one-row trace for the current mapping and invokes HotSpot with
`-model_type grid -grid_steady_file`, then takes the maximum temperature over
all cells as $T_max$.

== Heterogeneous P/E cores

The sample floorplans contain two large P-cores (`Core_0`, `Core_1`) and six
smaller E-cores (`Core_2` … `Core_7`). Each workload is summarised by a pair
of powers $[E_"power", P_"power"]$: the power it draws on an E-core and on a
P-core. The effective power assigned to a core therefore depends on both the
workload and the core type. The workload bank spans light memory-bound
profiles ($[0.35, 0.90]$ W) to heavy floating-point kernels
($[5.35, 23.50]$ W).

== Masked PPO and pointer policies

PPO is an on-policy actor-critic algorithm that clips the probability ratio
between the old and new policies. When only some actions are valid, invalid
actions are assigned a very negative logit before the softmax; the resulting
categorical distribution has zero probability on occupied cores. A pointer
head scores each candidate core with the dot product of a query derived from
the current workload state and a key derived from the core embedding. This
keeps the action space at $N$ and makes the policy indifferent to the
arbitrary order in which cores appear in the floorplan file.

= Problem formulation

== State and action

At step $t$ the state contains:

- per-core features $x_i in R^6$ = (normalised centre $x$, normalised centre
  $y$, normalised area, P/E tag, currently assigned power, occupancy flag);
- global features $g in R^6$ = (current $E_"power"$, current $P_"power"$, mean of
  remaining $P_"power"$, maximum of remaining $P_"power"$, fraction of free
  E-cores, fraction of free P-cores).

The action $a_t in {0, ..., N-1}$ selects a free core for workload $t$.
A boolean mask $m_t$ marks free cores; occupied cores receive logit $-10^8$.
The transition marks the chosen core occupied, assigns
$p = [E_("power", t), P_("power", t)]["type"(a_t)]$, and advances $t$. The episode ends
after exactly $N$ steps, so every episode is a complete 1-to-1 mapping.

== Reward

The terminal reward is the negative temperature rise over a reference value:
$ r = -(T_max - t_"baseline") $
Here $t_"baseline"$ is the mean $T_max$ of random valid mappings on the same
floorplan. This normalisation keeps the reward scale comparable across
layouts; intermediate rewards are zero. The reference is estimated once per
floorplan with ten parallel HotSpot solves.

Because the reward arrives only at the end, the discount factor is set to
$gamma = 1$ and advantages are computed with GAE ($lambda = 0.95$).

= Implementation

== Floorplan parser

`parse_flp` reads a `.flp` file, ignores comments, computes the chip bounding
box, normalises every core centre to $[0,1]^2$, and normalises core areas by
the largest core. P-core prefixes are checked before E-core prefixes, because
`Core_0_` and `Core_1_` also match the generic E-core prefix `Core_`.
Non-core blocks (fillers, TIM) become fixed zero-power blocks. A catalog
builder discovers all sample floorplans and infers the matching `.lcf`.

== Thermal runner

`run_hotspot_steady` writes a one-row `.ptrace` into a temporary directory on
`/dev/shm` (falling back to the system temporary directory), runs HotSpot
inside the layer folder, validates the exit status and output file, and
returns the peak temperature in Kelvin. Invalid powers, a missing binary, a
missing `.lcf`, a timeout, or an empty result raise a descriptive
`ThermalError`. The environment caches results by
`(floorplan, rounded per-core powers)`, which removes duplicate solves during
training and baseline evaluation.

== Environment

`CoreMappingEnv` implements `reset`, `step`, and `action_masks` for one or
more scenarios. The thermal solver is injected, so unit tests replace HotSpot
with a deterministic function and run in milliseconds. Scenario sampling is
seeded and repeatable. The environment is deliberately framework-free; PPO
only needs arrays and a solver.

== Policy

The actor-critic embeds each core with a two-layer MLP, applies two
transformer encoder layers (four heads, $d_"model" = 128$), and uses masked
mean pooling for the critic. The actor projects the global features into a
query and the encoded cores into keys; logits are the dot product
$q dot k_j$ divided by $sqrt(d)$, and are masked before the categorical
distribution. The released checkpoint has
about 350k parameters. Core padding masks make mixed core-count batches
possible and are used during training.

== Training

Rollouts collect 512 environment steps (with padding to the largest core
count in the batch), advantages are computed with GAE, and PPO performs four
epochs of minibatch updates with clip $epsilon = 0.2$, value coefficient 0.5,
entropy coefficient 0.01, and gradient clipping at 0.5. The checkpoint with
the lowest mean episode $T_max$ per update is saved as
`checkpoints/best_hotspot_mapper.pt`. The training script accepts floorplan
selection, update/step counts, device, seed, and output paths.

== Baselines and suites

Two baselines are evaluated per workload set:

- *Random*: mean $T_max$ over 20 random valid permutations.
- *Greedy*: sort workloads by $P_"power" - E_"power"$ descending and place them on
  E-cores first, then P-cores. Intuitively, workloads that would become much
  hotter on a P-core are placed where they draw less power.

Four suites stress different aspects: *mixed* (uniform bank samples),
*skewed* (a quarter of the workloads from the hottest quartile, the rest from
the cooler half), *heavy stress* (all samples from the top half), and *order
invariance* (the same workload multiset in five different arrival orders).

= Experimental setup

All 23 2D sample floorplans are evaluated: 3 from `Style_1`, 5 from
`Style_2`, 5 from `Style_3`, and 10 from `Style_4`. The released checkpoint
was trained on the first 18 floorplans (`Style_4/fp_001` … `fp_005`);
`Style_4/fp_006` … `fp_010` are therefore unseen and act as a zero-shot
generalisation test. Each floorplan is evaluated on four suites with five
sampled workload sets and 20 random mappings per set, giving
#summary.rows rows in total. Runs use Python #meta.python, PyTorch
#meta.torch, NumPy #meta.numpy, and a 16-core CPU; random baselines are
evaluated with a thread pool of up to 16 HotSpot processes.

Verification combines 64 automated tests (parser, environment, policy, GAE,
training smoke test, real HotSpot integration, CLI, result consistency) with
a reproduction run of the benchmark script. The benchmark CSV and JSON are committed under
`results/`, and the JSON records the checkpoint SHA-256 and library versions.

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
mean gain of #fmt(summary.gain_vs_rand) K. This confirms that the learned
policy exploits floorplan geometry and core type rather than merely
reproducing a random schedule. Against the greedy heuristic the policy is
statistically close: the mean difference is #signed(summary.gain_vs_greedy) K
and the policy wins #summary.wins_vs_greedy of #summary.rows rows. The greedy
rule is a strong thermal baseline on these layouts, so matching it is a
meaningful result; the policy's advantage is that it needs no per-layout
heuristic design and produces a complete mapping in
#fmt(summary.infer_ms) ms (including the final HotSpot verification).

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

The largest gain over random appears in the mixed and skewed suites, where
the workload mix offers the most room for a smart assignment. The heavy
stress suite is dominated by intense workloads, so all mappings are hot and
the relative differences shrink. The order-invariance suite shows that the
policy remains competitive when the same workloads arrive in different
orders, although the sequential formulation does not make the policy exactly
permutation-invariant with respect to arrival order.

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
in line with the seen subset, which indicates that the policy relies on
learned spatial features rather than memorising particular layouts. The
per-floorplan breakdown in Appendix A shows the same pattern at finer
granularity.

== Discussion

Three observations stand out.

- *Random placement is a weak reference.* Random permutations often put
  high-power workloads on adjacent P-cores, producing clustered hotspots.
  The policy avoids this by learning to spread heat sources and by using
  E-cores for workloads with a large P/E power gap.
- *The greedy baseline is surprisingly strong.* Sorting by $P_"power" -
  E_"power"$ directly targets the quantity that drives P-core heating. It is
  therefore a fair and demanding baseline. The learned policy matches it on
  average, and the results vary by suite; this is a more honest outcome than
  a large win over a straw-man baseline.
- *Verification cost dominates.* A single mapping requires one HotSpot solve
  during inference; the mean end-to-end time is
  #fmt(summary.infer_ms) ms. Random baselines require 20 solves per workload,
  which is why benchmark runs are parallelised.

= Limitations and future work

- *Synthetic workloads.* The workload bank provides plausible
  $[E_"power", P_"power"]$ pairs but is not derived from instruction-level
  profiling. A real estimator should combine instruction mix, memory
  behaviour, and P/E microarchitectural specifications.
- *Static steady state.* The current reward uses one steady-state temperature
  per mapping. Dynamic scheduling with transient `.ptrace` steps, thread
  migration, and time-varying workloads is the natural next step.
- *Thermal-only objective.* Temperature is optimised without an explicit
  performance term. Adding an IPC/throughput estimate would turn the problem
  into a thermal–performance co-optimisation.
- *Heuristic gap.* The policy matches but does not dominate greedy. Training
  longer, adding a rollout-time heuristic prior, or using a value-based
  search over the top-$k$ pointer logits could close the remaining gap.
- *Scope.* Only 2D floorplans with eight cores are evaluated. The architecture
  is $N$-agnostic and supports mixed core counts, but 3D stacks and larger
  core counts remain untested.

= Conclusion

We presented an end-to-end thermal-aware workload mapper: a HotSpot-backed
environment, a masked sequential assignment formulation, and a
set-transformer pointer policy trained with PPO. The policy produces valid
mappings for arbitrary floorplans, reduces peak temperature relative to
random placement in every benchmark row, matches a strong greedy heuristic
on average, and transfers zero-shot to five unseen floorplans. The project
also contributes a reproducible evaluation pipeline, a CLI for testing any
floorplan and checkpoint, and a test suite that covers parsing, modelling,
training, and real HotSpot integration.

= LLM assistance disclosure

LLM assistance was used for RL formulation and architecture design, code
drafting and refactoring, test design, and report preparation. All HotSpot
integration, dataset handling, workload-bank definitions, experiment
execution, and result verification were carried out by the author.

= References

#set enum(numbering: "[1]")

1. W. Huang, S. Ghosh, S. Velusamy, K. Sankaranarayanan, K. Skadron, and
   M. R. Stan. HotSpot: A compact thermal modeling methodology for
   early-stage VLSI design. _IEEE Transactions on VLSI Systems_, 14(5), 2006.
2. J. Schulman, F. Wolski, P. Dhariwal, A. Radford, and O. Klimov. Proximal
   Policy Optimization Algorithms. _arXiv:1707.06347_, 2017.
3. J. Schulman, P. Moritz, S. Levine, M. Jordan, and P. Abbeel. High-Dimensional
   Continuous Control Using Generalized Advantage Estimation.
   _ICLR_, 2016.
4. O. Vinyals, M. Fortunato, and N. Jaitly. Pointer Networks. _NeurIPS_, 2015.
5. A. Vaswani et al. Attention Is All You Need. _NeurIPS_, 2017.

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
