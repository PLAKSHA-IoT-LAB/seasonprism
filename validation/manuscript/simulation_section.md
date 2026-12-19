# Simulation experiment: text, bullets, table, figure and AI disclosure

Draft material for the rewritten manuscript (pipeline → simulation → two case studies).
Every number below comes from `validation/results/synthetic_recovery.csv` (yearly; `--stage synthetic`,
`synthetic_site`, `SYN_CASES`) and `synthetic_cycle_recovery.csv` (non-yearly; `--stage cycle_synthetic`,
`synthetic_cycle_site`, `CYCLE_CASES`), produced by `run_validation.py`.
The figure is made by `validation/make_schematic.py`.

Suggested place: a new Methods subsection after 2.5 (core-season assignment), with its results
as the first Results subsection, before the pan-India and Chandigarh case studies.

---

## Methods paragraph

**2.x Simulation experiment with planted seasons**

The case studies cannot prove that the pipeline finds the right number of seasons, because the
true seasons of a real place are unknown. We therefore built 360 artificial places whose number,
dates and character of seasons were fixed in advance, and asked whether the pipeline recovers them
without being told (Figure 1). Each place was made in two layers: a seasonal signal that carries
the planted seasons, and daily weather noise added on top.

*Planting the seasons.* The number of seasons was set to 3, 4, 5 or 6, equally often in every
scenario. That many boundaries were drawn at random days of a 365-day year, redrawing until every
season lasted at least 40 days. Each season was given its own mean in two or three variables,
pointing in a random direction at a distance of 0.7–1.3 Δ from the origin. The contrast Δ is
expressed in units of the standard deviation of the daily noise. Seasons that follow one another,
including the last and the first across the year end, were required to differ by more than 0.8 Δ.
Non-adjacent seasons could share a similar state, as pre- and post-monsoon conditions do. In every
simulated year, each boundary was shifted independently by a random whole number of days between
−3 and +3. The resulting step function of season means was smoothed with a 10-day circular moving
average, so each change of season became a 10-day linear transition.

*Generating the daily data.* Day-to-day weather was added to every variable as first-order
autoregressive noise, x(t) = 0.6 x(t−1) + 0.8 ε(t) with ε ~ N(0, 1). This has unit stationary
variance and restarts from zero at the start of each simulated year. Forty-five years of daily
values were generated in this way, and 3% of days were then deleted at random (all variables of a
deleted day together).

*Scoring.* The pipeline (Sections 2.1 and 2.4) was run unchanged on each place and was never given
the number of seasons. Recovery was scored in two ways. The first was whether the number of
chronological segments equalled the number of planted seasons. The second was the distance in
days, on the 365-day circle, from each planted (unshifted) boundary to the nearest detected one.

*Scenarios.* There were nine. The baseline used the settings above with Δ = 2. Each of the other
eight changed one setting:
- weaker contrast, with Δ = 0.5, 0.25 or 0.15;
- 30-day transitions;
- ±10-day yearly boundary shifts;
- 40% of days missing;
- a 3-year record;
- one season only 15–25 days long.

Each scenario contained 40 places: 3, 4, 5 or 6 seasons × 2 or 3 variables × 5 random seeds.
Because each season count appears equally often, a method that always reported four seasons would
be right at only 10 of 40 places.

## Step-by-step bullets

**A. Plant the seasons (the answer key)**

1. **Choose how many.** Set the number of seasons to 3, 4, 5 or 6. Each value is used for 10 of
   the 40 places in every scenario.
2. **Choose when.** Draw that many boundaries at random days of a 365-day year. Redraw until
   every season lasts at least 40 days. The one-short-season scenario instead requires exactly one
   season of 15–25 days, with all the others at least 40 days.
3. **Choose what each season is like.** Each season gets a mean vector in 2 or 3 variables. It
   points in a random direction, with length 0.7–1.3 Δ. The contrast Δ is measured in
   daily-noise standard deviations.
   - Seasons that follow each other, including across the year end, differ by more than 0.8 Δ.
   - Non-neighbouring seasons may look alike, so one weather type can return later in the year.
4. **Let every year differ.** Shift each boundary independently by a random whole number of days
   in [−3, +3] every year.
5. **Make transitions gradual.** Smooth the step function of season means with a 10-day circular
   moving average, so each change is a 10-day linear ramp.

**B. Generate the daily data**

6. **Add weather.** Add AR(1) noise to every variable: x(t) = 0.6 x(t−1) + 0.8 ε(t), with
   ε ~ N(0, 1).
   - The stationary standard deviation is 1, with realistic persistence from one day to the next.
   - The noise restarts from zero each year.
7. **Build the record.** Generate 45 years of 365-day years, then delete 3% of days at random.
   All variables of a deleted day are removed together.

**C. Test the pipeline**

8. **Run it blind.** Run the 365-day climatology, 7-day circular smoothing, standardisation,
   K-means with k = 2–8 chosen by the inertia knee, and volatility-adaptive merging of runs no
   longer than W days. Settings are as in Section 2.4. The pipeline is never told how many
   seasons exist.
9. **Score against the answer key.**
   - Exact count: the number of found chronological segments equals the number planted.
   - Boundary error: the circular distance in days from each planted boundary to the nearest
     found boundary.
   - The share of planted boundaries found within 7 days.
10. **Stress-test.** Run 9 scenarios, each changing one baseline setting, with 40 places each
    (4 season counts × 2 variable counts × 5 seeds). That makes 360 places in total.

## Results table

**Table 1.** Recovery of planted seasons. *Exact count* is the number of places, out of 40, where
the number of found seasons equals the number planted. *Median error* is the median, across
places, of each place's median boundary error.

| Scenario | Change from baseline | Exact count (of 40) | Median error (days) | Boundaries within 7 d (%) |
|---|---|---|---|---|
| Clear seasons (baseline) | none (Δ = 2 SD) | 38 | 0.5 | 98.6 |
| Weak contrast | Δ = 0.5 SD | 34 | 1.5 | 95.4 |
| Very weak contrast | Δ = 0.25 SD | 22 | 3.5 | 73.4 |
| Near-invisible contrast | Δ = 0.15 SD | 17 | 6.0 | 61.6 |
| Slow transitions | 30-day ramps | 34 | 2.0 | 95.3 |
| Wandering boundaries | ±10 d per year | 36 | 1.0 | 98.0 |
| Gappy record | 40% of days missing | 36 | 0.5 | 98.1 |
| Short record | 3 years | 38 | 2.0 | 97.8 |
| One short season | one season of 15–25 d | 0 | 1.0 | 72.6 |

**Table 2.** Does the pipeline favour four seasons? The table shows planted against found
numbers of seasons. It pools the eight scenarios without the short season, so there are 80 places
per row; the bold cells are correct answers.

| Planted \ Found | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|
| 3 | **68** | 8 | 1 | 3 | 0 | 0 |
| 4 | 5 | **69** | 2 | 2 | 1 | 1 |
| 5 | 3 | 7 | **67** | 1 | 1 | 1 |
| 6 | 1 | 3 | 20 | **51** | 4 | 1 |

In the baseline, the answers were 10/10, 10/10, 9/10 and 9/10 for 3, 4, 5 and 6 planted seasons.
The count found follows the count planted, and there is no pull towards four. The commonest error
is reading six seasons as five, when two of the six are hard to tell apart.

The same holds for real data. Across the 1,163 pan-India places, the pooled 45-year fits gave
three seasons at 493 places, four at 515, five at 119 and six at 36. Four seasons is common, but
it is not built in.

## Results paragraph (optional)

In the baseline scenario, the pipeline recovered the exact number of seasons at 38 of 40 places.
The median boundary error was 0.5 days, and 98.6% of planted boundaries were found within 7 days.
Recovery stayed high in the following scenarios:

- transitions lasting 30 days (34/40);
- boundaries wandering ±10 days a year (36/40);
- 40% of days missing (36/40);
- only three years of data (38/40);
- a contrast of half the daily-noise standard deviation (34/40).

Performance fell as the contrast approached the noise level: 22/40 places at 0.25 SD and 17/40
at 0.15 SD. At 0.15 SD most failures were spurious extra segments.

A season of only 15–25 days was never resolved as a separate segment. It was always absorbed into
a neighbouring season, which is what the minimum-duration rule implies: any run no longer than
W days (W ≥ 15) is merged. The remaining boundaries were still placed with a median error of
1 day.

Places with six seasons were harder than places with three to five. Across the eight scenarios
without the short season, six-season places had the exact count 64% of the time, against 84–86%
for three to five seasons.

## Non-yearly cycles: methods text

**2.x.1 Planted seasons inside non-yearly cycles**

The same test was repeated inside cycles other than the calendar year, using the package's cycle
route. Positions within each cycle were expressed on the pipeline's 365 slots, where
slot = 1 + ⌊365 × fraction of the cycle elapsed⌋. The planting rules were therefore unchanged:

- 3–6 seasons, equally often;
- every season at least 40 slots long;
- boundaries shifted by up to ±3 slots in every cycle;
- 10-slot linear transitions;
- Δ = 2.

There were seven scenarios:

- a day sampled hourly, over 730 cycles, with the period either supplied or found by FFT;
- a week sampled hourly, over 156 cycles;
- a lunar month of 29.53 days sampled daily, over 124 cycles;
- a half year of 182.6 days sampled daily, over 90 cycles;
- an irregular cycle sampled monthly over 22 cycles, run twice: once with the boundaries supplied
  and once with them detected. Its individual lengths varied uniformly by ±20% around 11 years
  (8.8–13.2 years).

The first cycle started at a random phase relative to the sampling grid, and the record began and
ended with part-cycles of noise only. AR(1) noise (φ = 0.6, unit variance) ran continuously across
samples, and 3% of samples were deleted.

The cycle was found as follows. For the regular cycles, the period was estimated by FFT, refined
to the peak of the continuous spectrum, and the record was cut every period starting from the
typical detected boundary. For the irregular cycle, the boundaries were either the true cycle
starts or the minima of the smoothed first variable.

The pipeline's cut can start anywhere in the cycle, so before scoring, the planted boundaries were
rotated by the mean phase of the cut points. A boundary counted as found if it lay within 7 slots
or one sampling step of the planted one, whichever was larger. Each scenario contained 40 places:
3, 4, 5 or 6 seasons × 2 or 3 variables × 5 seeds, giving 280 places in total.

**Table 3.** Recovery of planted seasons inside non-yearly cycles (40 places per row). The
boundary error is the median across places of each place's median error, in real time.

| Cycle | Sampling (samples per cycle) | Cycle given by | Period found (of 40) | Exact count (of 40) | Median boundary error | Boundaries found (%) |
|---|---|---|---|---|---|---|
| Day (1 d) | hourly (24) | user's period | given | 33 | 6 min | 95.7 |
| Day (1 d) | hourly (24) | FFT | 39 | 34 | 7 min | 95.9 |
| Week (7 d) | hourly (168) | FFT | 39 | 34 | 14 min | 95.9 |
| Lunar month (29.53 d) | daily (29.5) | FFT | 40 | 37 | 1.0 h | 98.7 |
| Half year (182.6 d) | daily (183) | FFT | 37 | 34 | 6.4 h | 91.5 |
| Irregular, ~11 yr (8.8–13.2 yr) | monthly (~132) | user's boundaries | given | 39 | 11 d | 100.0 |
| Irregular, ~11 yr (8.8–13.2 yr) | monthly (~132) | detected minima | – | 13 | 107 d | 36.2 |

**Results paragraph (non-yearly).** With regular cycles, the pipeline recovered the exact number of
seasons at 33–37 of 40 places. That is similar to the weak-contrast level of the yearly
experiment.

Boundary errors were well below one sampling step:

| Cycle | Median boundary error | One sampling step |
|---|---|---|
| Day | 6–7 min | 1 h |
| Week | 14 min | 1 h |
| Lunar month | 1 h | 1 day |
| Half year | 6 h | 1 day |

The FFT found the period at 155 of 160 places. In the other five, a harmonic (P/2 or P/3) was much
stronger than the fundamental.

Errors in the count were almost always merges of two neighbouring seasons (28 of 29). A
three-season cycle was never over-counted. Merges were most frequent with six seasons in an hourly
day, where a season can be only two to three samples long (5 of 10 correct).

With the boundaries supplied, the irregular 11-year cycle was recovered at 39 of 40 places, with a
median boundary error of 11 days.

With boundaries taken from the minima of one variable, recovery fell to 13 of 40. A season with a
flat bottom has no sharp minimum, so the detected cycle starts wander within it from cycle to
cycle. For irregular cycles, we therefore recommend supplying the boundaries, or detecting them on
a variable with a sharp turning point, as with sunspot minima. In the sunspot case study, the
detected minima matched the officially reported ones.

**Planted against found, non-yearly** (the six scenarios with known or regular cycles, 60 places
per row; bold cells are correct answers):

| Planted \ Found | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|
| 3 | **60** | 0 | 0 | 0 | 0 |
| 4 | 5 | **55** | 0 | 0 | 0 |
| 5 | 0 | 7 | **53** | 0 | 0 |
| 6 | 1 | 5 | 10 | **43** | 1 |

### Problems this simulation found in the package (now fixed, for the team, not the manuscript)

1. **The FFT locked onto a harmonic.** A cycle with several seasons can put more power at P/2 or
   P/3 than at P. The package now prefers the fundamental: the strongest clear line at 2–4× the
   period, if it has at least 20% of the main line's amplitude.
   - Before: the day cycle came out as 12 h, and the half year as 91 days.
   - Sunspots are unchanged at 4060 d (11.1 yr).
2. **The FFT period was too coarse for a fixed cut.** Over 156 weeks it gave 7.011 d instead of
   7 d, and the cut drifted 1.7 days. The period is now refined at the peak of the continuous
   spectrum.
3. **Records longer than 292 years crashed,** because of a pandas Timedelta limit. Fixed.

All real-data results were re-run and are identical:

- the sunspot period and minima;
- the Mohali daily cycle (4 states in 5 parts);
- the routing table.

There are two new regression tests, so 81 tests now pass. The wheel must be rebuilt before
publishing.

## Figure caption

**Figure 1.** Design of the planted-season simulation.

- **(1)** An artificial place is generated with known season boundaries (S1–S4, shaded). It has
  season-specific means, yearly boundary jitter, linear transitions, autoregressive daily noise
  and random gaps. One simulated year of one variable is shown.
- **(2)** The unchanged pipeline is run without being given the number of seasons. Here it finds
  four chronological seasons from k = 3 weather types, because type A occurs in two non-adjacent
  seasons (S2 and S4).
- **(3)** Each planted boundary is matched to the nearest detected boundary on the 365-day circle;
  the errors are 1, 0, 0 and 0 days.
- **(4)** Nine scenarios each change one baseline setting, and each contains 40 places.

The example is place 2 of the baseline scenario. It was taken in run order, not selected for
success. Results are given in Table 1.

## AI-use disclosure (for Methods or Acknowledgements)

> **Use of AI tools.** Claude models (Anthropic), including Claude Opus 5.5 accessed through
> Claude Code, were used to help write and test the seasonprism software and the simulation code.
> They also generated Figure 1 through plotting code (matplotlib) run on the simulation outputs,
> and drafted parts of the text, which the authors revised. No figure was produced by a generative
> image model; every plotted value comes from the published code and data. The authors designed
> the study, checked all code and results, and take full responsibility for the content.

Before submission:
- Check the *International Journal of Climatology* Guide for Authors (Wiley / Royal Meteorological
  Society) for where the disclosure goes and for any figure rules. Wiley restricts generative-AI
  creation of research-data visualisations. This figure is a design schematic drawn by code from
  simulation outputs, which is why the disclosure says so explicitly.
- If anyone on the team used other AI tools, add them to the disclosure, for example for drafting
  manuscript text or the Chandigarh analysis.

## Reproduce

```
cd seasonprism/validation
python run_validation.py --stage synthetic     # writes results/synthetic_recovery.csv
python run_validation.py --stage cycle_synthetic   # writes results/synthetic_cycle_recovery.csv
python make_schematic.py                       # writes manuscript/fig_simulation_schematic.{pdf,svg,png}
```
