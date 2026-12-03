# Two-stage plan: results

The results of `docs/two_stage_plan.md`'s steps, kept apart from the plan (the owner, 2026-12-03). The plan says what
each step does and what its result changes; this file says what came out. Status stays in `docs/state.md`.

Labels: **run** (measured), **cited** (file and section), **mine** (reasoning), **decision** (a choice made during
the work, with its reason; the owner may overrule it). Every number below is run unless labelled otherwise.

## Night of 2026-12-03

The night brief (`scratch/night_brief_stage2.md`, local) ran the plan as rungs. Its rungs map onto the plan's steps:

| rung | plan step | done |
|---|---|---|
| 1 | step 0: the exact stereo solve on the GPU | run, every check passes |
| 2 | step 0: the gradients, U5, U14 | run, every check passes; the whole-piece readings not done |
| 3 | step 0: the onset search (D21) | run, passes on a known answer; not solved on music |
| 4 | step 0: the curvature for the prior widths | run, passes |
| 5 | the rows of 2 (dampers, pedals, noises, attack, open strings, contact, halo, admittance, coupling) | run; one gradient at its precision floor; the release takes missed |
| 6 | step 1a | run, 30 min of training; the path did not move from its start |
| 7 | step 1b | built, not run |
| 8 | step 1c | not run |
| 9 | step 2, as a check run | run, 30 min of training |
| 10 | step 1d | not run |

Code: `pianonn/stage2.py` (the solve, the objective, the onset searches), `pianonn/stage2_ctx.py` (dampers, pedals,
noises, the attack residual), `pianonn/stage2_rows.py` (open strings, contact, halo, admittance);
`scripts/stage2_*.py`. Runs: `runs/two_stage/` (rows in `runs/README.md`).

### Step 0: the solve on the GPU

**Rung 1, the solve** (`runs/two_stage/rung1/log.txt`; a 4 s case of 30 strikes and 1,973 columns, not the CPU
solve's test passage the plan names):

| check | criterion | result | |
|---|---|---|---|
| the operator's adjoint; the MDCT's orthogonality | - | 1.4e-12; 6.9e-14 | pass |
| the GPU solve against a dense solve | 1e-6 | 4.0e-10 | pass |

Readings:
- The probed blocks against the dense H's: 1.5e-13.
- float32 reaches 1e-4 in 71 iterations and lands 2.2e-3 from float64 (H's condition 5.0e11).
- The Occam term per sample: -0.0285 bits by the blocks against -0.0272 dense, on the 4 s case only.
- Whole pieces, float32: one H apply 18-23 ms per minute of music; the blocks 7-11 s per minute; about 1 GiB of GPU
  memory per minute; a cold solve 93 iterations to 8.9e-5 (142 s), the cap of 200 at 6.8e-4 (702 s).

**Rung 2, the gradients** (`runs/two_stage/rung2/log.txt`; the 4 s case, float64, central differences):

| kind | criterion | result | |
|---|---|---|---|
| shift, decay, h, gain, log noise, log kappa | 1e-4 | 2.2e-8 to 8.3e-5 (h the worst) | pass |
| tuning, inharmonicity | 1e-4 | within 2.0e-6 at steps in their linear range (tuning 1e-4, inharmonicity 1e-6) | pass |

- Tuning and inharmonicity first missed (1.1e-4 and 0.6) at the default step of 1e-3, outside their linear range
  (`scripts/stage2_rung2_eps.py`): inharmonicity at key 45, whose highest partial is number 52, goes 1.5, 2.6e-3,
  2.5e-5, 2.8e-7 from step 1e-3 down to 1e-6; tuning's 1.1e-4 was the Occam blocks' part at 1e-3, 1.4e-6 at 1e-4.
  The criterion was not moved; the steps were, and rung 4 uses the same ones.

Readings:
- **U5** (the Occam blocks' term in the gradient), by kind: |g_occam| / |g| from 0.7 % (h) to 14 % (the gains),
  cosine of the gradient with it against without it 0.9985 (decay) to 0.99999. It costs 60 s per minute of music
  against 0.8 s for the gradient without it.
- **U14** (the gradient after k warm iterations against a full solve), after every tuning moved 1 cent and every
  rate 5 %: k = 20 gives 4e-4 to 4e-2 by kind, k = 50 gives 2e-6 to 1.8e-4. After 0.1 cent and 0.5 %: k = 20 gives
  2e-6 to 2.1e-4, k = 50 below 3e-9.
- The same readings on a 142 s piece in float32 did not finish (out of GPU memory); not rerun.

**Rung 3, the onset search** (`runs/two_stage/rung3/log.txt`; the 4 s case, the model's own sound, true offsets
within ±15 ms):

| check | criterion | result | |
|---|---|---|---|
| the exact conditional search (each strike's block probed again at each candidate) | every strike over 20 dB within 0.5 ms | 29 of 29, max 0.08 ms, after 2 rounds | pass |

- A first search (one block per strike, the coordinate-wise profile) missed: 28 of 29, max 22.2 ms.
- The exact search costs 8.1 s per strike (77 probes).

On music (`runs/two_stage/rung3/music/`, scripts and outputs; the first 25 s of rung 6's first piece, the scaffold's
true numbers, the cheap search unless marked):

| setting | |error| median | within 0.5 ms |
|---|---|---|
| no attack residual, the path a unit impulse | 10.9 ms (signed +10.7) | 0 % |
| no attack residual, the planted register-mean path | 9.9 ms (signed +9.1) | 3 % |
| the attack only in the variance, planted path | 11.5 ms | 0 % |
| the attack waveforms taken out of the data at the true onsets, planted path | 0.00 ms | 62 % |
| the same, the path a unit impulse | 9.9 ms | 28 % |
| the attack residual as a column moving with its strike, planted path | 4.4 ms (signed +1.3) | 15 % |
| the same, the exact search on 6 strikes | -11.5 to +7.8 ms | - |

On the model's own sound with the attack (the same 25 s, planted path, n 74 strikes):
- Started from the scattered MIDI: the cheap search |error| median 0.17 ms, 51 % within 0.5 ms; the exact one on 6
  strikes -2.3 to +4.5 ms in one build and up to 11.8 ms in another (`onset_att_known*.txt`).
- Rounds of the cheap search (no pedal): the error went from 3.48 ms to 5.75 ms in the median, max 25.6 ms.
- Started at the truth (no pedal): the exact search stays at 0.00 ms on 3 of 3 strikes; the cheap one moves them,
  51 % within 0.5 ms, max 15.0 ms (n 74).

Read (mine): the attack residual is a missing part of the model that the search needs (with its waveforms taken out,
the search finds the onsets); the cheap search's single block per strike fails where the weights change at the
onsets; the exact one costs about 8 s per strike, hours for a whole round over thousands of strikes. **Not solved.**
The training runs keep the MIDI times (decision).

**Rung 4, the curvature for the prior widths' EM** (`runs/two_stage/rung4/log.txt`; the 4 s case, float64):

| check | criterion | result | |
|---|---|---|---|
| each number's second derivative against a dense Hessian by differences of the envelope gradient | 1e-3 | 1.4e-7 to 3.2e-7 | pass |

- A first pass missed on inharmonicity (1.2) at a difference step outside the linear range; with rung 2's steps it
  passes.
- 1.5-3.5 s per number. The blocks' shortcut for g H⁻¹ g against the exact one: 1.03 in the median (+2 % to +197 %).
- 9 of the 30 shifts and decay factors have no positive curvature on the 4 s case and are left out of the EM.

### The rows of 2 (rung 5)

`runs/two_stage/rung5/log.txt`, `recheck_log.txt`, `rows_log.txt`; small cases, float64.

| check | criterion | result | |
|---|---|---|---|
| dampers, no pedal: columns against `modal_render` | 1e-4 (the cut tails' bound) | 2.5e-5 | pass |
| adjoint with pedal, half pedal, sostenuto latch, delay and φ | - | 8.9e-16 | pass |
| half pedal held, against the closed form | - | 2.0e-12 | pass |
| the generic pedal factor against a row-wise build | - | 3.4e-12 | pass |
| the sostenuto latch against a row-wise build | - | 2.0e-12 | pass |
| noise events: adjoint; their gains against a dense solve | - | 6.6e-16; 2.6e-13 | pass |
| the attack signal against a numpy build | - | 6.9e-17 | pass |
| the coupling's normal modes against the two-string closed form (detuning 1-3 Hz) | - | 1.7e-16 to 4.9e-16; both decays positive | pass |
| the spreading kernel against a sinusoid's MDCT energy | - | holds 0.999983-1.0 of a frame's energy; from 300 Hz up, summed error 2.9e-5 | pass |
| gradients: log damp, c0, damp_logw, delay, level, log φ, ev_w, soft γ, power offsets, open/contact/halo laws, admittance, attack gains | 1e-4 | 1.9e-8 to 3.3e-5 | pass |
| the gradient of the noise events' log variance | 1e-4 | 7.7e-2 at the default step; 3.0e-4 at its best | **miss** |
| one damper rate per key against Pianoteq's release takes (one key per register, 6 takes each; the largest model-over-take gap over 0-150 ms) | 1 dB (mine) | 1.2-4.4 dB (n 8 keys) | **miss** |
| a damper factor per partial (ψ), fitted on key 48 (30 Adam steps) | 1 dB (mine) | 3.7 dB, against 3.5 without it | **miss** |

- Faults found and fixed on the way: the pedal factor against its row-wise build (0.43, then 3.4e-12), the latch
  (damping began at 0.10 s, not at the latch's end at 1.0 s), the delay's gradient (1.9, then 1.3e-5).
- The log variance's miss: that entry's gradient is 2.5e-5 against an objective near 8, so its differences sit at
  the precision floor (mine). Reported, the criterion not moved.
- The release takes: the takes' added decay differs by partial within a key, so one rate per key cannot hold them.
  ψ was built for that (decision, a form fix). Fitted on key 48 it lowered the objective (by 432 nats) but the
  takes' gap went from 3.5 to 3.7 dB; its factors span 0.36-1.78 over 37 partials. Whether the fit or the form is
  at fault is not settled (mine).

### Step 1a (rung 6)

`runs/two_stage/rung6/` (`log.txt` the known answer, `train_log.txt`, `read_log.txt`). Three 2018 pieces from the
per-key stems (`runs/two_stage/stems/`): `Recital17-19 ..._19_R1_2018_wav--5` (243 s, 1787 strikes),
`Recital9-11 ..._10_R1_2018_wav--3` (300 s, 1429), `Recital1-3 ..._03_R1_2018_wav--4` (260 s, 1122); 13.4 min,
4338 strikes. The MIDI scattered with sd 4.9-5.0 ms; 59 of 88 keys' numbers changed. Planted per-key stereo
responses (`responses.npy`). The expected movement of the unchanged keys, set before the run: strike powers by each
key's direct part against its register's mean, median 1.96 dB, 90 % 4.60, max 9.71 (n 707 partials of 29 keys);
tuning, inharmonicity, shifts and decay factors 0.

Training: 60 steps in 1810 s, the objective +8.21 to +10.49 bits per sample; every piece's solve at the cap of 40
iterations at the last step; the onset search off, so the 5 ms scatter stays.

| check | criterion | result | |
|---|---|---|---|
| changed tuning (59 keys), median | 1 cent | 1.74 to 0.91 cents, still falling | pass |
| changed decay factors, median | 10 % | 5.0 to 2.7 % (90 % at 23 %) | pass |
| changed strike powers, median | 1 dB | 0.49 to 0.25 dB | pass |
| unchanged keys (29), tuning | 0 | 0.07 cents (max 0.99) | pass |
| unchanged keys, inharmonicity | 0 | 0.016 e-4 (max 0.457) | pass |
| unchanged keys, shifts | 0 | 0.11 cents (n 707, max 2.81) | pass |
| unchanged keys, strike powers about each register's level | the expected colour | 0.04 dB (90 % 0.46, max 15.8); 38 of 3653 cells beyond the expected + 1 dB | pass |
| unchanged keys, decay factors | 0 | 3.8 % (max 48 %) | **miss** |
| the path's direct part against the register's mean planted one | - | the fitted direct part is the start's unit impulse: its energy outside sample 0 is 175-207 dB below sample 0 (the planted keys' reflections carry 2-6 dB less than the impulse, their register means 11.5 dB less). The night's reading, octave-band energies within 1.4 dB of the planted mean's, cannot see this: a comb of reflections is flat per octave band (the planted means are within 1.9 dB of flat), and so is a unit impulse (corrected 2026-12-03) | **miss** |
| the path's tail against the planted | - | 135-235 dB below (the planted tail is 9 dB below the direct part) | **miss** |
| halo and generic open strings | near zero | fell 2.4 and 2.6 nats from the noise's median, still falling | not reached |
| the generic pedal factor | 1 | median abs(log φ) 0.026, max 0.39 (n 2225; φ 0.68-1.48) | near |
| the damper rate against the release takes | - | median abs(log ratio) to the bank's 0.20 | reading |
| each strike's partial energies against the takes at the same velocity | about 1 dB | 6.4 dB about each register's level (n 5456 key-partials per piece; the levels -3.5 to -8.5 dB) | **miss** |

- Other changed numbers: inharmonicity 0.25 to 0.08 e-4 (90 % 0.43); partial shifts 0.66 to 0.23 cents (n 1518,
  90 % 1.37); tuning's 90 % 1.66 cents.
- **The path** is the night's main fault: direct part and tail, it is the start's unit impulse in both channels of
  every register (corrected 2026-12-03; the night's note read "the tail"). The path's conjugate gradients stall; a
  preconditioner, float64 and a closed-form prior level for the tail (from the direct-to-reverberant ratio and T60,
  `log s0` about -10.9 to -8.7; cited, the plan's 4.0) did not make it learn. The 2×2 weights span about 1e13 on
  this known answer (run); that they cause the stall is a guess (mine). Two other candidates (mine, 2026-12-03): the
  path's linear solve itself (5 conjugate-gradient iterations per step under a scalar preconditioner per channel and
  register, then the gauge), and absorption (the amplitudes, re-solved per strike before each path step, take a
  per-register path's effect on a steady mode as one complex gain per mode, leaving the path identified by the
  transients and the strike prior's pull alone). The checks that separate them are below (the path checks).
- With the path missing, the hall can go only to the amplitudes, the decays and the rows; the unchanged decays'
  3.8 % is read with that (mine).
- **The path checks** (2026-12-03, after the night; `runs/two_stage/path_check/`, on rung 6's first piece with the
  fit's weights, gain and tail prior). Two faults of the path solve, both run:
  - the tail prior's circular transform wrapped the tail's first hop into its last frame: against the planted tail
    that frame read 3e6 to 4e14 times the prior variance, every other frame 0.84 to 1.3, and it held the whole prior
    gradient, 1e11 times the data's. Fixed with one hop of zeros before the tail (`pianonn/stage2.py`,
    `tests/test_stage2_path.py`; decision, in the working tree);
  - the preconditioner's scalar, the mean weight times the signal's energy, was 1e6 above the curvature measured
    along the path's directions (1.8e11 against 2.9e5): the weights are large only in the empty coefficients. Fixed
    as the weighted energy (`stage2_rung6.path_precond`; decision, in the working tree).
  - Before the fixes, 100 iterations of the solve with the TRUE register signals left the reflections 45 to 70 dB
    under sample 0 (planted 7 to 10) and the tail 38 to 52 dB under the direct part (planted 9). After them: 6 to
    10 dB and 11 to 15 dB. On a mix with one response per register, which the solve can reach exactly, the objective
    falls monotonically (the data term 1.39e6 to 8.0e3 nats above the answer's in 300 iterations of 0.15 s), the
    reflections come within 1 to 5 dB, and the tail stays 4 to 11 dB low only in the bands where the register's signal
    has no energy (the low bands of the high registers, the top band of the lowest), where the prior's zero mean
    rules (mine). The direct part's relative error, 0.19 to 0.34, is blind the same way, so it is not a criterion.
  - Absorption is not the cause: the path's gradient at the fit is 0.58 of its right-hand side, against 0.77 with
    the true signals at the impulse. The registers' signals are uncorrelated at lag 0 (max 0.04).
  - Not done: training rerun with the fixes; the solve on all three pieces; the iterations a training step needs.
- The rows (open strings, contact, halo) fell 2.6, 3.2 and 2.4 nats; Adam's limit over the run is about 3 nats, so
  they could not reach zero in 60 steps (mine).
- The partial energies' reading is mine (the posterior means' energy, summed per key and partial) and was not
  checked on a known answer.
- Context numbers: c0 per register 46.8-67.6; the dampers' delay -0.2 to 36 ms; soft pedal γ about 3.7-4.0. The damper
  rates against the bank's, per register's key: 26: 6.7 against 8.5 per s, 37: 11.0/9.8, 48: 10.1/12.7, 59:
  10.8/20.5, 70: 15.5/11.6, 81: 8.6/13.9, 90: 6.4/8.3, 95: 8.3/8.2.
- Failed attempts (out of memory, NaN, the prior holding the tail at zero) are in `train_log_failed_attempts.txt`.

### Steps 1b, 1c, 1d (rungs 7, 8, 10)

- **1b**: built (`scripts/stage2_rung6.py train --inner neighbour`), not run: no time, and its comparison with 1a needs
  a path that learns its tail.
- **1c**: not run. The coupling's normal modes are built and checked (rung 5) but do not yet enter the strikes'
  columns in the solve.
- **1d**: not run. The steps before it did not finish.

### Step 2, as a check run (rung 9)

`runs/two_stage/rung9/` (`train_log.txt`, `read_log.txt`, `fit.pt`; the first attempt's crash in
`train_log_crashed.txt`). Training: four whole round 1 pieces, `Recital16 ..._16_R1_2018_wav--3` (252 s, 366
strikes), `Recital9-11 ..._09_R1_2018_wav--2` (207 s, 2644), `Recital13-15 ..._15_R1_2018_wav--2` (249 s, 1094),
`Recital9-11 ..._09_R1_2018_wav--5` (217 s, 1095); 15.4 min, 5199 strikes. Held out:
`Recital9-11 ..._09_R1_2018_wav--4`, its first 150 s (2694 strikes). From the scaffold, 53 steps in 1830 s; the
onset search off; 1a's path fault unfixed.

| reading | value |
|---|---|
| the objective on the training pieces | +7.61 to +8.73 bits per sample, still rising |
| each piece's solve per step | at the cap of 40 iterations from step 16 on |
| held-out bits per sample, attacks | +3.720 (2815 frames) |
| held-out, between strikes, pedal up | +3.860 (90 frames) |
| held-out, between strikes, pedal down | +3.850 (611 frames) |
| held-out, the amplitudes' prior; the Occam blocks | -0.0001; -0.0010 |
| held-out, all | +3.746 |
| the path's T60 per band and register | undefined everywhere: the tail is empty (the hall on 2018: 1.2-2.65 s, cited `tone_measures.md` 10). Registers 0-6 are the start's unit impulse (energy outside sample 0 at 75-105 dB below it); register 7, the top octave with the least signal energy, ran to a path with 12 dB more energy in its reflections than in its first sample and the bands up to 2 kHz 11.6 dB down, its channels unlike each other (2026-12-03) |
| per-key tuning against the scaffold | median abs 0.25 cents, 90 % 0.76, max 1.75; mean +0.14 (round 1 +0.8 overall against Pianoteq, cited plan 4.0) |
| shifts; decay factors | median 0.08 cents; 0.7 % (90 % at 26 %) |
| damper rate, log ratio to the bank's; abs(log φ) | median 0.28; 0.003 |
| strike powers, the EM's offsets | median -0.00 dB, 10-90 % -0.27 to +0.64 (n 6970 cells) |
| rows: open strings, contact, halo | moved -2.0, -2.8, -2.4 nats from the noise's median (as in 1a) |
| board modes below 330 Hz | 34 of 64, the starting layout, not moved (the record: 8 on one grand) |
| free-run alarm, the player (29 segments of 5 s) | median -1.3 dB against the recording, 10-90 % -2.2 to +0.2 |
| free-run alarm, the modal player through the same path | median -3.1 dB, 10-90 % -3.8 to -1.8 |

- **The held-out bits** use the held-out piece's noise from its first residual and its gains at 1: the per-piece
  fit (Adam on its noise and gains) ran out of GPU memory, so the plan's reading with only its per-piece numbers
  fitted (U1) is not done. The read of a training piece the same way died in the same crash, so these bits are not
  set against the training pieces' (decision: not against +8.73, which has each piece's noise fitted).
- **The path's T60** is 1a's fault again, not a reading of MAESTRO.
- **Tuning** is within round 1's 0.9 cents (cited, plan 4.0); the per-piece pitch was not read.
- **Not read**: the residual by key within a register (U2); which rows the evidence keeps (the rows fitted one at a
  time).
- **The free-run alarm** is at gains 1 (unfitted), so it says levels only.
- **Listening** (local): `samples/night_stage2/passage[1-3]_[ABC].wav`, three 20 s passages of the held-out piece
  (at 26, 65 and 104 s), each as the player, the modal player through the same path and the recording, in a
  shuffled order; one common gain (+2.4 dB, the loudest clip's peak at -1 dBFS), no added floor, 24 kHz float WAV.
  The key is `key.txt` in the same folder. The player and the modal clips are mono in effect (their channels differ
  by at most 0.04 of a 0.6 peak), since the path they share is the start's unit impulse in both channels; the
  recording's channels correlate 0.4-0.5. The set is therefore not a blind test of the piano: the recording is told
  by its width (2026-12-03). Against the recording's balance, both synthetic clips have 3-8 dB more in the 125 Hz
  band and 6-7.5 dB less at 4 kHz, peaks 1.6-5 dB lower at a level 0.2-2.9 dB lower, and their envelope falls 1-2 dB
  further in the 300 ms after a peak (run, `scratch/night_listen_analysis.py`; descriptive numbers, not a measure).
  **Ranked by the owner** (2026-12-03): the player and the modal are almost the same; the player is better, having
  less of the weird hiss on the attack that the modal has a lot of. The hiss is the attack residual (the mean of
  Pianoteq's takes less the modal sum), which the modal clip carries at the takes' level and the player with the
  learned band gains, down 4 to 7 dB with the top bands cut most (`fit.pt`, `att_logg` medians -0.44 to -0.79 in log
  gain; run). The owner: the hiss is an artifact, not a wrong attack. What the residual holds
  (`runs/two_stage/attack_resid/`, six keys, 36 takes each; run): the takes are digital silence before the onset
  (-300 dBFS) and the residual is 93-96 % coherent across the three takes, so it is not recorded noise. It is large,
  -2 to -12 dB of the take over the 150 ms, and on keys 69-93 it holds at -4 to -14 dB of the take for the whole
  150 ms, 82-88 % of its energy between the bank's modes: the take's content below the fundamental (125-500 Hz,
  which a string-mode bank has nowhere to put; it peaks at the same frequencies for every struck key from 69 to 93,
  about 96, 126, 155, 212, 275, 320, 360 and 405 Hz, none at a string's pitch, and falls 10-16 dB in 110 ms: a fixed
  body resonance, Pianoteq's soundboard, not the damped strings' sympathetic ring and not a hammer burst; it holds 7
  to 41 % of the residual's energy from key 69 to 93; `low_log.txt`) and, at 4-8 kHz, the negative of the modal sum's own
  excess: the modal sum has 5-19 dB more energy there than the take (key 93: 19 dB at 8 kHz), the splatter of some
  fifty damped sinusoids switched on at one sample. Read (mine): the stored residual cancels that splatter only under
  the table's own amplitudes; the player's differ (the velocity interpolation, the EM powers, the adapted numbers),
  so the splatter and its negative no longer cancel and a broadband burst rides every attack. Turning the residual's
  top bands down, as the fit did, removes half of the pair, which is what was heard.
- The first attempt crashed at step 10: the onset search met tensors parked on the CPU (a device mismatch). The
  search is now off by default there, and the run saves every 5 steps.

### Decisions taken during the night

- The MIDI times kept, the onset search off in rungs 6 and 9: the search is not solved on music (rung 3).
- The Occam blocks' gradient (U5) left out of training: 60 s per minute of music against 0.8 s. By step 0's own
  rule ("if the log-determinant's term moves a kind of parameter's gradient, the training keeps the blocks'
  estimate") this is open: it moves the gains' gradient by 14 %.
- Each piece's solve capped at 40 warm iterations per step, for time. Rung 9 hit the cap throughout; its effect on
  the gradient there is not measured.
- Whole pieces in float32 (rung 1 gives its error: 2.2e-3 from float64).
- The noise started from the first solve's residual per channel and band, then the blocks probed again; the rows'
  laws started at that noise's median. Started from its prior, the objective was -608 bits per sample.
- The 2×2 variance's determinant in a form that cannot go negative (nₗnᵣ + nₗSᵣᵣ + nᵣSₗₗ + max(SₗₗSᵣᵣ - Vₗᵣ², 0)),
  and log det Λ taken from it: the plain form gave NaN and -inf.
- The path tail's prior level in closed form from the direct-to-reverberant ratio and T60 (cited, plan 4.0), in
  place of -20, which held the tail at zero. It did not make the tail learn.
- The attack residual as the plan has it: per strike, the mean of the three takes at the nearest velocity, seven
  octave bands with learned gains; placed 48 samples before the onset (decision).
- The damper factor per partial (ψ), a form fix for the release takes; unsettled.
- Memory: checkpoints on the rows, the variance and the path; other pieces' tensors and the blocks parked on the
  CPU. They removed the out-of-memory faults (13.9 GB peaks) and do not change the numbers.
- Rung 9 on four training pieces and a 150 s held-out cut, not the brief's five pieces and about 25 min: memory.
- The held-out gains at 1 in the player and its alarm: their fit ran out of memory.

### Left open

- The path (the main fault; above: it did not move from the unit impulse). Two faults of its solve found and fixed
  in the working tree on 2026-12-03 (the path checks); training not yet rerun with them. Every hall reading and every
  comparison that needs the path waits on that.
- The onset search on music.
- The release takes: ψ misses by 3.7 dB on key 48.
- The partial energies' reading: a 6.4 dB miss, by a measure not checked on a known answer.
- Rung 2's whole-piece readings (out of memory).
- Rung 9: the held-out piece with its per-piece numbers fitted (U1), a training piece read the same way, U2, the
  per-piece pitch, the rows one at a time.
- Steps 1b, 1c, 1d.
