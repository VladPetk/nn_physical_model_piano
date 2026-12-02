# A synth grown by the likelihood (idea 2026-11-30; built and tested the same night, sections 6-14)

The owner's question: can an oscillator bank or synth, physics-inspired or not, be trained by the per-sample
likelihood, without fixing a finite set of components in advance: a base sound is given, and the training adds
components on top or modifies them?

Short answer (mine): yes in principle, in one form only: the synth is the **predictor** of each sample from the
real past. That structure is the modal predictor of `likelihood.md` 16.3. What is new is that the likelihood both
corrects and extends it, so the engine no longer has to be nearly right before the network starts. That precondition
is why Phase A was withdrawn (16, "Under revision"). Labels: read / cited / mine / run, as elsewhere.

**Status (2026-12-01; section 13 has the long version, 14 what came after the steps).** Sections 1-5 are the idea as
first written. In one night the filter, the fits, five test steps and a first look at the phase after were built
and run (CPU; two small networks on the GPU). By ear so far (the owner, two passages, blind, on pages without the
tests' noise floor): the modal notes win clearly, and the two innovation-driven versions carry a noise of their own.
The table's was mine: its takes carried the tests' floor, and their innovations were shifted by a few samples
against the filter's gains, which makes a broadband burst at every strike. Fixed, its floor reads level with
Pianoteq's, and heard again: "the modal and the table versions sound very good", the table with a bit of onset hiss
at times (excerpt 7). The network's noise is larger and not traced by a run (14.6). **Next: the modal version on
MAESTRO, fitted from the music with a hall after it; section 15 is the plan and the spec of its first stage. Steps
A-C of it are built and run (15.8, reviewed in 15.9): the fit is exact and fast enough (90 s for 141 s of music),
and read on each partial's energy both known answers pass, with a flat prior as well (within about 1 dB of the
isolated takes; u* 0.15). Step C fails: the spec's source rule leaves 105 sources in 67 min, two thirds of the
passages' notes are fallbacks, and those passages put +1 to +9 dB of sound between the peaks. Page 1 was not made
public. Open: how a note table and the attack residual are to come from the fits. The route after that, talked
through with the owner the same day: nothing cut out of the music, each key's pattern from quantities that add up
across notes; the plan is `docs/from_music.md` (proposed, not agreed; 15.10 has the lab reading it starts from).
It was reviewed and first run the same evening (`scripts/grown_stats.py`, `runs/grown/stats/`; its sections 2.2, 5
and 6): a partial's energy over time comes out of the music by key, velocity and pedal, and so does what the open
strings do under the pedal, which changes a struck note's own partials by whole dB in both directions and is not an
added sound; the modes inside a partial and the spread between strikes do not come out.**
- **The form holds.** A modal bank as the predictor, with gains set by the MIDI alone, has an exact likelihood and
  costs 10 ns per mode and sample (section 7).
- **On Pianoteq it reaches the noise between strikes.** Grown banks for all 88 keys leave 0.04-0.28 bits per sample
  over a -54 dBFS floor (median 0.09); in sparse music 0.02-0.17, in a dense passage 1.47 of 3.29 (9, 10).
- **The likelihood did not find the structure.** A subspace search, a strike prior fitted by EM and an attack noise
  profile did. The likelihood chose between candidates, and its gradient recovered a hidden tuning per key from
  music (8-10).
- **Teacher-forced bits do not show what the bank is for.** A 32nd-order backward predictor alone does as well
  except between strikes; on top of it the bank adds 0.05-0.2 bits (11).
- **Played through an innovation the notes go wrong; with the amplitudes set at the strike they do not.** White
  noise, a table, the take's own innovation for 0.5 s and a network's samples all leave the later level off, by up
  to 26 dB. None of these sees the modes' states, and a source that does was not tried. With each strike's
  amplitudes set at the note-on the same modes follow a take to 0.1-0.6 dB over the fitted 3 s, and notes at
  held-out velocities come as close to the takes as two takes are to each other (4.3 against 4.2 dB by the envelope
  reading, median of 13 keys). Passages summed from such notes are 0.9 dB under Pianoteq's level in the median
  (-3.8 to +0.4 dB over 12 excerpts) once the soft pedal, which lowers Pianoteq's notes by 2.5-3.9 dB, is in the
  renderer. Against Pianoteq's own notes rendered one at a time and summed they are within 1 dB over every excerpt
  (within 1 dB in 82 % of single seconds; quiet tails past the fitted 3 s are up to 9 dB under);
  the rest is what a passage has over the sum of its notes, in Pianoteq too: 0.6 dB in the median, 1.9 and 2.9 dB
  on two excerpts. What in Pianoteq does it was not found: a controlled pair of keys shows no excess once its
  random states are averaged (9, 12, 14).
- **A network on the innovation predicts well and plays badly.** A small GRU takes 72 % of the bits the bank leaves
  in a note's first second; its free runs read 7.3 dB and are 2.7 dB too loud (14.4).
- **MAESTRO**: reached with a plain bank only, which takes 1.0 of 6.2 bits where the backward predictor takes 3.9.
  Two of my readings of the rest are withdrawn: "broadband", and then "more than eight modes per partial". On truly
  isolated notes the power is at the partials (98-99 % within 12 Hz), and eight modes of the note's own leave
  -24 dB (Pianoteq's -42 to -44). That leftover is made by the strike, does not carry on, and differs between the
  two channels. A stand-in room with the hall's decay time (about 2 s) does the same to Pianoteq's notes, at -27 to
  -31 dB depending on a direct-to-reverberant ratio that is not measured. No grown bank exists for MAESTRO; one
  would need a room after it (11).
- **To hear** (without the test's noise floor, which the owner found too loud to judge through; one gain per
  comparison): `samples/grown_passages_clean/index.html` (passages from the MIDI alone against Pianoteq),
  `samples/grown_notes_clean/index.html` (single notes: another take, the modal note, a sampler's layer) and
  `samples/grown_step4d/` (isolated MAESTRO notes, their modal part and the rest). The first pages, with the
  -54 dBFS floor: `samples/grown_passages/`, `samples/grown_step2/blind_n54/`.

## 1. The form it has to take

- **The synth is the predictor.** y_t = p_t + e_t. The synth's states follow y's own past (teacher forced: the real
  past; free running: its own output). Its parameters (frequencies, decays, gains) come from the MIDI and the time
  since the onset, never from the output. The network models e_t.
- **The likelihood stays exact** (mine, as 16.3): e = y - p with p a causal function of the past is a monic causal
  map, unit Jacobian. Every component's parameters get a gradient, so components can be added or modified under the
  same loss.
- **A base waveform cannot be added on top.** MAESTRO fixes when a note starts sounding only to ~4.2 ms sd
  (`likelihood.md` 8, read from our measurement, n 2 061). So a partial's phase cannot be predicted from the MIDI, and
  the likelihood's best gain for an out-of-phase partial is zero (mine): a base added open-loop is trained away. As
  an *input* (NSF style) the network would still have to make the partials, lined up with the real past (16.3).
- **What the base can do is seed the structure:** our engine's tables, Pianoteq's mined tables
  (`runs/pianoteq/measure/mined.json`), MAESTRO's mined notes (`runs/measurements/mined_2018.json`), or modes measured
  from a render.
- **Physics or not:** any component of this form can be added: damped modes, combs, phantom-partial lines at
  f_i + f_j, broad soundboard modes. The rule is the form, not the physics.

## 2. Why the training could work (mine, untested)

- **The tracking regime has a clean landscape.** A mode that re-reads the last two samples, x_t - 2 cos(w) x_{t-1} +
  x_{t-2}, leaves (2 cos w0 - 2 cos w) x_{t-1} of a partial at w0: the squared error is proportional to
  (cos w0 - cos w)^2, one minimum, no wrapping (with damping, the same shape). Spectral losses had no such shape:
  Piano-SSM's learned frequencies came out detuned (`pianoteq.md` 11). The idea is the adaptive notch filter's
  (cited, known).
- **Growth.** New components go where the teacher-forced innovation still shows narrow peaks; a component stays if the
  held-out bits fall. Held-out likelihood is a valid model-selection criterion (known): a component that only overfits
  does not lower them.

## 3. The hard parts (all open)

1. **Lower bits can mean worse sound.** The teacher-forced likelihood pays for wrong modes with tracking gain, and in
   free running that gain re-injects e into the modes as hiss: white noise through a 5 s mode gains ~39 dB in power
   (16.3). So the gains must be bounded. The regime with the good gradient (tracking) is not the regime the free run
   uses (small gains), where the error accumulates as phase and the loss wraps (16.4 B2). Whether parameters learned
   in tracking hold at small gains is untested.
2. **The gradient cannot find new components.** A mode far from any line gets no gradient, so additions need a search
   step (e.g. peak picking in the innovation's spectrum). The loss only accepts or rejects them.
3. **Parameters must not follow the output.** A component whose parameters depend on the output brings back the
   runaway loop of section 13 (backward refit: no level anchor, +-20 dB wander). Rule: parameters from the MIDI and
   time; only linear states follow the past.
4. **Attribution.** In dense music 77-99 % of partials lie within 3 Hz of another note's (`pianoteq.md` 16, read). The
   teacher-forced loss does not care whose partial a mode is; the free run does: each note's attack must excite its
   own modes.
5. **The timbre stays with the network.** In free running the modes ring with whatever the attack burst put into them,
   and the burst is the network's. A component that generates the hammer stroke from the MIDI alone has the same
   ~4 ms problem as a base waveform.
6. **MAESTRO's leftover may not be lines.** After the partials, a non-causal projection leaves -2.2 dB below 0.5 kHz
   with the pedal up (against -26.8 dB on Pianoteq; `pianoteq.md` 16, read). If that is lines (unison beats,
   sympathetic strings), growth absorbs it; if broadband, the network has to make it as noise. Which, is unknown.
7. **Bits judge components only within the rules above.** Sound is still ranked by the owner's blind A/B
   (`likelihood.md` 15, "Who judges what").

## 4. A check that does not assume the hard part solved

The known-answer stage of the owner's loss screen (`likelihood.md` 16.5, stage 3), on Pianoteq:
- Start from a deliberately poor base: harmonic partials only, or our engine's tables.
- Train and grow by likelihood on Pianoteq renders (exact cue timing, 0.3 ms; fixed tuning; no room).
- Compare what it finds with Pianoteq's clean tables (`runs/pianoteq/measure/mined.json`), then listen to the render
  with the real bursts and white noise elsewhere (16.4 A2(a)) against Pianoteq.

**What it covers:** the hard part, getting the synth right from a wrong start, where the answer is known.
**What it leaves out:** MAESTRO's room and microphones, the ~4 ms MIDI scatter, unknown unison detunings, and the
network's bursts. **What each result means:** if it cannot recover the frequencies even there, the idea fails
cheaply; if it does, MAESTRO is next (with hard parts 4 and 6 as its first readings).

## 5. Related

- `likelihood.md` 13 (why a predictor fitted to its own output fails), 15 (T3: the split hands the partials to the
  network), 16.3 (the modal predictor, innovation form, cost ~8 MAC per mode per sample), 16.4 (Phase A, B2), 16.5
  (the loss screen).
- `pianoteq.md` 11 (Piano-SSM detuned), 12 (oscillators at measured partials sound "pretty good" on single notes),
  16 (music coverage, coincident partials, the leftover).

## 6. The review and the plan (2026-11-30, /reason)

What the review corrected in sections 2-4 (`scratch/grown_synth/landscape.py`, `steps_check.py`; run, on Pianoteq's
C4 table unless said):
- **Section 2's single minimum holds for one mode only.** The two-sample annihilator's white-noise gain is 7.8 dB for
  one partial, 117 dB for C4's 36 partials and 1 061 dB for A0's 190, so a bank cannot track fully. In the usable form
  (bounded gains) a line Δf off its mode leaks Δf / sqrt(Δf² + (Bw/2)²): the capture range is about the tracking
  bandwidth Bw.
- **A harmonic start is far away.** C4's partial 10 lies 43 Hz from its harmonic and partial 20 lies 333 Hz (the
  spacing is 262 Hz). Tied to one B per key, the loss has 3 (Bw 100 Hz) to 40 (Bw 3 Hz) local minima.
- **Tracking costs hiss in free running.** A white innovation through the bank comes out 0.0 / +2.9 / +16.7 dB louder
  at Bw 1 / 10 / 100 Hz (36 modes, T60 5 s).
- **`pianoteq.md` 12 is not evidence for the free run**: its oscillators had free 4 Hz envelopes.
- **T3's bits cannot rank predictors** (mu-law indices of a gain-normalised excitation). The readings below are
  Gaussian bits over a known noise floor.
- **Pianoteq is noise-free**, so every check adds white noise at a stated level: -54 dBFS, which is MAESTRO's
  signal-to-floor ratio on Pianoteq's scale (MAESTRO 2018's level before the first note is -49.9 dBFS median, n 81
  pieces, 23 dB under its excerpts' median level; after whitening the ratio is larger, section 11), and -74 dBFS.

The plan was five steps on the CPU: 0 the filter, 1 a known answer on the bank's own class, 2 Pianoteq's single notes,
3 Pianoteq's music, 4 MAESTRO. Sections 7-11 are what they gave; 12 is a first look at the burst; 13 the reading;
14 what came after.

## 7. Step 0: the filter as built

`pianonn/grown.py`, `pianonn/csrc/grown.c` (plain C, double precision, built by MSVC on first use),
`tests/test_grown.py` (13 tests), `scripts/grown_step0.py`, `runs/grown/step0/`.

**The form.** Each mode keeps a rotating complex state and follows the innovation with a gain. The gains are a Kalman
filter's, and its covariance never reads the audio: it is driven by process noise that the schedule sets (a burst at
each strike, a floor after it) and by the measurement noise. So the gains depend on the MIDI and the time alone
(hard part 3, by construction), and the filter also predicts its innovation's variance F_t. The floor is given as a
tracking bandwidth in Hz: this is the gain that hard part 1 asks to bound.

**What my first plan had wrong** (run; a synthetic C4 of 16 partials, noise 60 dB under the note):
- **Gains per mode alone lock slowly.** With every mode's covariance kept separately, the innovation needs 40 ms to
  come within 3 dB of the noise, against 5 ms with the key's modes in one covariance at the strike (a 4 ms burst
  window). The exact filter (one covariance over all modes, always) reads the same by window and costs the square
  of the modes.
- **The key's modes are coupled only at the strike.** All of a key's modes share one covariance for 4 periods of its
  fundamental after the strike window opens, then only close modes do. This matches the exact filter (innovation
  0.3 dB over the noise in 20-100 ms for both) at the cost of the separate one.
- **Close modes must share a covariance.** Two modes 0.4 Hz apart with exact frequencies leave the innovation 34 dB
  over the noise at 100-500 ms and 26 dB at 0.5-2 s when kept separate, and 0.1 and 0.0 dB in one block.
- **So must close partials of different keys.** A chord (C3 E3 G3 C5 E5, exact tables; 17 % of its partials within
  3 Hz of another) leaves 38.7 dB over the noise 0.5-1 s after its strike with separate modes, 4.7 dB with modes
  within 10 Hz in one block, 0.1 dB with the exact filter (which takes 57 times longer).

**Checks** (run):
- **Known answer.** With the exact table the innovation is the planted noise from 100 ms on (0.0 dB at floors 0 and
  1 Hz, +0.1 at 10 Hz, +0.8 at 100 Hz).
- **Exactness.** The free run from the teacher-forced innovation returns the input to 6e-17, also with every later
  addition in place (priors, attack profile; 3e-17 on Pianoteq strikes).
- **Gradient.** The adjoint matches central differences in frequency, decay and damper rate (tests). It is exact
  for a frozen gain schedule; the gains' own dependence on the modes is not differentiated (see section 9).
- **The kernel equals a slow numpy definition** to 1e-10 in every configuration tested.
- **Stability.** In four dense banks (36 to 511 modes) and floors of 1 to 1 000 Hz nothing diverged: the real gains
  sum to at most 0.99 (at 100 Hz), and white noise passes with +0.0 to +2.9 dB. Not a proof, and not true in general: a
  music bank diverges at floors a single key carries (section 10).
- **Free-run hiss by floor** (white innovation in, output power over it): +0.0 to +0.5 dB at 1 Hz, +2.6 to +7.5 dB
  at 10 Hz, +10 to +16 dB at 100 Hz.

**Speed** (run, one thread per clip): 10 ns per mode and sample. Loss and gradient for 36 strikes of 72 modes over
3 s take 0.7 s.

## 8. Step 1: the known answer on the bank's own class

`scripts/grown_step1.py`, `pianonn/grown_fit.py`, `runs/grown/step1/snr60/` and `snr40/`.

**The set.** One synthetic key on Pianoteq's C4 partials (36 to 11.5 kHz). 24 partials are pairs of modes with a
hidden split of 0.15-0.6 Hz (the companion 5 dB weaker, decaying half as fast); 12 are single. Every strike draws all
60 amplitudes afresh, starts within ±4 ms (sd) of its MIDI time, and gets white noise 60 or 40 dB under the notes'
first 100 ms. 16 strikes to fit, 8 held out. One seed.

**The fit.** Frequencies and decays by the likelihood's gradient, with the floor bandwidth lowered in stages
(100, 30, 10, 3, 1 Hz). Two things changed against my plan (run):
- **The loss is band-wise.** The white, frame-profiled likelihood lets the strongest leak hide the weaker partials
  (log of a sum), and its fit stalled 15 Hz off at the top. The fit now scores the innovation's short-time spectrum
  band by band, which is what a density with a short-term spectral envelope pays (`grown.band_loss`).
- **The optimiser steps per parameter** (iRprop-): the modes barely interact and their gradients differ by orders of
  magnitude.

**Results** (run; n = 36 partials, 8 held-out strikes):

| reading | noise 60 dB under | 40 dB under |
|---|---|---|
| the truth: held-out bits over the floor at a 1 Hz floor | 0.034 | 0.011 |
| the truth: tracking gap (bits at 1 Hz minus bits at 100 Hz) | -0.28 | -0.28 |
| one mode per partial, started 1 / 3 / 10 cents off: frequency error after the fit, median (max) | 0.006 (0.20) cents | 0.014 (0.32) cents |
| started 30 cents off (up to 193 Hz) | the same fit | 35 of 36 modes; one stays 25 cents off |
| one mode per partial after the fit: tracking gap | +2.64 | +0.67 |
| companions proposed from the innovation's spectrum | 20, all on paired partials | 12, all on paired partials |
| real companions kept by held-out bits | 23 of 24 | 24 and 22 of 24 (two fits) |
| planted fakes kept | 0 of 12 | 2 and 0 of 12 |
| after growth: held-out bits; tracking gap | 0.183; -0.19 | 0.025 and 0.079; -0.27 |
| after growth: frequency error, median (max) | 0.002 (0.03) cents | 0.005 (0.07) cents; from the 30-cent fit the stuck mode stays (23.7) |

- **Capture holds on the own class** up to 30 cents: every start ends in the same fit, each mode on a member of its
  pair.
- **The tracking gap tells a missing mode from a right bank**: negative for the truth, positive with one mode on a
  pair. Section 9 uses this reading; in music it is not available (section 10).
- **Held-out bits select**: 69 of 72 real companions kept, 2 of 36 fakes (over three growth runs).
- **A pass here is necessary only.** The class is the bank's own, with one seed.

## 9. Step 2: Pianoteq's single notes

`scripts/grown_step2.py` (`fit`, `render`), `scripts/grown_lines.py`, `scripts/grown_listen.py`,
`runs/grown/step2/key<k>_<seed>_n<noise>/`.

**The set.** Pianoteq's Steinway D, dry, left channel: per key 12 velocities x 3 takes, the first 3 s of a held
note. Velocities 50 and 90 are held out (6 strikes); the other 10 train (30 strikes). White noise is added at -54 or
-74 dBFS. Keys 21, 36, 60 and 84 went through the whole of this section; all 88 keys through the bank builder of
section 10.

**What the plan had wrong** (run, C4 at -54 dBFS unless said):
- **A partial is a cluster of modes, not a line and a companion.** One mode per partial leaves 0.29 bits. Fitting the
  strikes' shared modes inside one partial's band, the residual on a validation take falls 3-6 dB with every mode up
  to eight (partial 1: -16.5 dB with one, -49.6 dB with eight). Step 1's growth (a companion at the strongest peak
  left, kept if the held-out bits fall) gained nothing here.
- **So a search step does the growing.** Per partial: the band's complex baseband of every training strike, one
  signal subspace shared by all of them (ESPRIT), up to 8 damped modes; the third take of each velocity chooses how
  many (one more mode must lower its residual by 0.5 dB).
- **The gradient does not beat the table where the table is good.** One mode per partial, started on the table:
  0.45 cents (median) from the spectral peaks before the fit and 0.60 after it on C4. On C2 and A0 it moves towards
  the peaks (1.61 -> 0.56 and 2.53 -> 1.50 cents). From a harmonic start (16.5 cents median off, each mode held within
  0.45 f0) it leaves 5.1 cents median, 46.8 max: capture from a poor start did not carry over from step 1.
- **The poor start did not matter for the result.** The search step re-seeds every partial that stands over the
  noise, and the grown bank ends at the same 0.048 bits from either start.
- **The gradient cannot polish a grown bank.** The gains are frozen during a step. On clusters of close modes the
  fit moved the modes to where the frozen gains happened to cancel: the training loss fell 0.209 -> 0.090, and was
  0.206 once the gains were recomputed (held-out worse). So in this build the gradient corrects one or two modes per
  partial, and the dense clusters come from the search step alone.
- **Low bits did not give a note.** With the first priors the free runs were 18 dB off in level. Three causes, each
  fixed by something fitted (none by the likelihood's gradient):
  - the strike's burst variances were read from filter states that are not settled at 29 ms;
  - a cluster's modes are excited together: their amplitudes at the strike are now fitted as one complex Gaussian
    per cluster (EM in the baseband), scaled per velocity. The largest eigenvalue holds 0.89 of a cluster's
    covariance (median; 0.95 weighted by power): the pattern is nearly fixed up to one complex factor;
  - the attack is partly not modal. It is given to the measurement noise as a profile over the time since the
    note-on, per velocity: 20-32 dB over the -54 dBFS floor at 6-16 ms for velocities 70-127.

**Results on the held-out velocities** (run; bits per sample over the floor, floor bandwidth 1 Hz; 6 strikes):

| key, noise | modes: one per partial / grown | bits: one / grown | grown, by window 0-20 ms / 20-100 / 100-500 / 0.5-3 s | tracking gap: one / grown | e^2 / F of the grown bank, same windows (dB) |
|---|---|---|---|---|---|
| A0 (21), -54 | 176 / 492 | 0.315 / 0.156 | 0.57 / 2.21 / 0.47 / 0.04 | -0.02 / -0.33 | -1.0 / +0.1 / -0.0 / -0.1 |
| C2 (36), -54 | 117 / 277 | 0.454 / 0.149 | 1.23 / 2.28 / 0.32 / 0.05 | +0.13 / -0.25 | +0.1 / +0.4 / -0.2 / +0.1 |
| C4 (60), -54 | 32 / 87 | 0.293 / 0.048 | 2.69 / 0.98 / 0.07 / -0.00 | +0.04 / -0.21 | -0.6 / +0.3 / +0.0 / -0.0 |
| C6 (84), -54 | 8 / 20 | 0.292 / 0.110 | 3.49 / 2.80 / 0.16 / -0.01 | +0.16 / -0.06 | +0.3 / +0.2 / -0.2 / +0.0 |
| A0, -74 | 176 / 697 | 1.992 / 0.953 | 1.43 / 5.32 / 2.36 / 0.62 | +0.85 / -0.18 | -9.6 / +0.1 / +0.2 / +4.1 |
| C2, -74 | 117 / 383 | 2.580 / 1.103 | 3.22 / 4.86 / 1.77 / 0.90 | +1.54 / +0.31 | +0.3 / +0.9 / +0.1 / +5.1 |
| C4, -74 | 32 / 130 | 1.789 / 0.296 | 5.40 / 3.86 / 0.85 / 0.06 | +1.02 / -0.21 | -0.1 / -0.1 / +0.1 / +0.3 |
| C6, -74 | 8 / 38 | 2.077 / 0.388 | 6.54 / 6.09 / 1.02 / 0.07 | +1.50 / -0.06 | +0.2 / +0.2 / -1.0 / +0.5 |

- **At -54 dBFS the grown banks leave 0.05-0.16 bits**, nearly all of it in the first 100 ms; after 0.5 s the
  innovation is the noise (-0.01 to 0.05 bits). The tracking gap is negative on every key. (On A0 and C2 the 100 Hz
  floor is wider than the partials' spacing, where the decoupled filter itself degrades (section 10), so the gap
  reads too negative there.)
- **The filter knows its own error**: e^2 / F within 1 dB in every window at -54.
- **The bank's own Gaussian code length** on C4: 0.062 bits over the floor's entropy at -54, 0.328 at -74.
- **The bass fails at the lower floor** (0.95 and 1.10 bits; e^2 / F +4 to +5 dB after 0.5 s). What is left there
  (run; the innovation's spectrum after 100 ms over the 30 training strikes; `scratch/grown_synth/left36.py`,
  `glide36.py`, `esprit36.py`):
  - **A0: lines between the partials.** 85 % of the excess lies 5-15 Hz from the nearest mode, at 0.5-2 kHz, in a
    series spaced by twice the fundamental (577.0, 632.6, 688.4, 744.9 Hz). Each lies within 0.3 Hz of a sum of
    two partials' frequencies and 9-20 Hz under the partial of the summed number (run), as phantom partials do
    (mine; sums of that number lie within 1 Hz of each other, so the match alone proves little). The strongest
    stands 51 dB over the floor per bin (as a steady line, 7 dB over the noise's power). `fit` had proposed them
    and rejected them: it accepts or rejects all proposals at once, before the priors are fitted.
    `grown_lines.py` searches each line on its own and judges after the priors: 15 lines are kept (77 modes) and
    the held-out bits fall 0.953 -> 0.693; at -54 dBFS, 7 lines, 0.156 -> 0.112. (The same pass drops the clusters
    with nothing over the noise.) So a component of a new kind was added by the procedure and paid for in held-out
    bits, as section 1 says it can be.
  - **C2: lines 0.5-5 Hz from the modes** (96 % of the excess, 83 % within 2 Hz; 97 % of it at 0.5-4 kHz). The
    partials glide with velocity (run, two takes each): 0.1 s after a strike at velocity 127, partial 22 (1 454 Hz)
    sits 3.2 Hz above where it settles within about 1 s, partial 13 (852 Hz) 1.5 Hz; at velocity 20 neither moves
    by more than 0.4 Hz. Modes shared by all velocities cannot follow that: on partials 37 and 40 one shared mode
    explains under 1 dB of the validation takes, and 22 partials reach the cap of 8 modes. That the glide is what
    the leftover lines are is my reading. The line search gains nothing here (1.103 -> 1.099 with 15 lines).
  - At -54 dBFS both cost little: 0.04-0.05 bits after 0.5 s.

**Free runs against the take** (run). The reading is the RMS difference between the envelopes of the first 10 clear
partials over 0.1-2.95 s, where the take's partial is 10 dB over the noise in its band; 6 velocities per key, one
draw each (a second draw moves a single number by up to 3 dB). The free run is the filter's own sample: white noise
at the level the filter predicts, with the take's own innovation for the first 0 / 20 / 100 ms.

| key, noise | two takes of one velocity | grown: 0 / 20 / 100 ms of the take's innovation | one mode per partial: 0 / 20 / 100 ms |
|---|---|---|---|
| A0, -54 | 0.9 | 5.7 / 5.4 / 5.3 | 4.9 / 7.2 / 4.1 |
| C2, -54 | 2.8 | 5.6 / 8.8 / 6.3 | 7.3 / 9.3 / 7.8 |
| C4, -54 | 4.0 | 5.8 / 7.8 / 6.1 | 10.5 / 12.0 / 10.9 |
| C6, -54 | 5.5 | 6.8 / 7.7 / 10.1 | 18.8 / 20.0 / 18.2 |
| A0, -74 | 0.5 | 5.9 / 5.9 / 5.8 | 5.1 / 7.1 / 5.4 |
| C2, -74 | 2.9 | 5.5 / 7.7 / 5.1 | 7.6 / 9.6 / 9.2 |
| C4, -74 | 5.2 | 6.8 / 7.4 / 6.6 | 12.0 / 13.9 / 14.6 |
| C6, -74 | 5.4 | 7.0 / 7.8 / 9.5 | 24.0 / 26.1 / 24.0 |

- **Growth is what makes the free run a note** on C4 and C6 (10-24 dB -> 6-7 dB). On A0 and C2 the one-mode bank is
  as close by this reading.
- **No free run reaches what two takes differ by**, and on A0 the gap is 5 dB.
- **A draw from the prior is the wrong kind of sample** (run; 4 draws x 6 velocities, by time segment;
  `scratch/grown_synth/burst84.py`). With none of the take's innovation every partial's amplitude is a Gaussian
  draw: its level scatters by 5.6 dB and lies 2.5 dB low on average (Rayleigh). The free runs read 2-3.6 dB low
  with an RMS of 6-8 dB on C2 and C4 from the first 100 ms on, where two takes differ by 1.0-1.5 dB. The strike is
  nearly the same every time; a zero-mean Gaussian prior cannot say so.
- **A short piece of the take's innovation does not pin the note.** With 20 ms of it the free run is 4-7 dB low at
  first: the innovation is still charging the modes after 20 ms. With 100 ms it starts right (RMS 1.3-4.0 dB over
  the next 100 ms) and then drifts: 9-11 dB loud at 0.8-1.6 s on C6 (also with 300 ms), 2-4 dB loud on C2, right
  on C4. With 1 s of it the three keys read 2.8-3.3 dB over the 3 s.
- **The drift is in the state the burst leaves, not in the noise after it**: with nothing after the burst it is
  the same (sections 12 and 14.1).
- **By ear: not yet heard.** `samples/grown_step2/blind_n54/index.html` and `blind_n74/` (16 notes each: the take,
  and under shuffled letters another take and the free runs; the key is `runs/grown/step2/blind_key_n54.html`).

## 10. Step 3: Pianoteq's music

`pianonn/grown_music.py`, `scripts/grown_step3.py` (`bank`, `music`, `tune`), `runs/grown/step3/`.

**The banks.** Per key, section 9's pipeline without the gradient fit: the table's partials, the search step, the
strike's prior, clusters with nothing over the noise dropped, the attack profile; the damper's rate from the release
set. All 88 keys at -54 dBFS, 38 min on the CPU (run):
- 9 142 modes in all; 1 (key 103) to 363 (key 23) per key, median 53.
- Held-out bits 0.038-0.281, median 0.088; by register 0.160 (keys 21-44), 0.101 (45-68), 0.076 (69-92), 0.062
  (93-108). After 0.5 s: -0.01 to 0.20, median 0.00.
- Damper rates 7.7-20.5 /s up to key 91 (median 13.6); 0-8 /s from key 92 up, where a piano has no dampers
  (known). What the estimator reads up there I did not look at.

**The music.** The instrument's excerpts (`data/pianoteq/bench`: Pianoteq's render of MAESTRO 2018's MIDI, 4 s of
context + 8 s, left channel, the same noise): four sparse ones and a dense one. One filter holds every key's modes;
its schedule comes from the MIDI alone (a burst at each note-on scaled by the velocity, the damper once the key and
the pedal are up, the attack profile). Modes share a covariance within a cluster, within a key for 4 periods after
its strike, and across keys where they lie within 3 Hz.

**What the plan had wrong** (run; `scratch/grown_synth/cap_check.py`, `cap_check2.py`):
- **The decoupled filter is not stable at every floor.** On excerpt 2 (1 242 modes, 509 sounding) with cross-key
  chains of 3 Hz: 0.02 bits at a 1 Hz floor, 0.52 at 3 Hz, and at 10 Hz the innovation grows to 420 times full
  scale. Each key alone is stable. The floor has to stay well under the span within which modes share a
  covariance: with chains of 10 Hz a 3 Hz floor is fine (0.05 bits) and a 10 Hz floor is not (1.16); chains of
  30 Hz carry 10 Hz badly (0.17, with spikes).
- **The guard in use**: the floor's gain is capped per frame at 0.25 / (active modes), about 955 Hz / modes, so
  1.9 Hz with 500 modes sounding. It is blunt: the loud dense excerpt would have carried 10 Hz and read 1.35 bits
  there instead of 1.47.
- **So there is no cheap wide tracking in music.** Wider floors need wider blocks, and the cost goes with the
  square of a block. "Fit in the tracking regime first" (section 2) is not available as planned.

**Readings** (run; bits per sample over the floor, innovation of signal; floor 1 Hz):

| excerpt (level, dBFS) | notes (struck) on keys | modes | all | onset | sustain, pedal down | e^2 / F, all (dB) |
|---|---|---|---|---|---|---|
| 2 (-50.1) | 15 (7) on 11 | 1 242 | 0.02 of 0.47 | 0.24 of 0.56 | 0.03 of 0.17 | -0.3 |
| 5 (-44.9) | 10 (10) on 8 | 360 | 0.17 of 0.35 | 2.11 of 2.86 | - | -2.5 |
| 10 (-54.4) | 9 (4) on 9 | 580 | 0.04 of 0.29 | 0.87 of 1.15 | 0.02 of 0.27 | -0.5 |
| 11 (-45.0) | 23 (20) on 9 | 1 011 | 0.06 of 1.03 | 0.83 of 2.15 | 0.04 of 1.02 | -0.8 |
| 0 (-30.8), dense | 115 (94) on 21 | 1 527 | 1.47 of 3.29 | 2.58 of 3.61 | 0.80 of 3.28 | -0.5 |

- **Banks grown on single notes carry over to sparse music**: 0.02-0.17 bits are left where 0.29-1.03 came in.
  Held notes are at the noise with the pedal down (0.02-0.04 bits), so whatever the other strings add there is
  under this floor.
- **What is left is at the strikes** (0.2-2.6 bits in the onset frames), and the filter expects it: e^2 / F is within
  1 dB except on excerpt 5 (-2.5 dB: it expects more than comes; the soft pedal goes down within it, section 14.3).
- **The dense excerpt keeps 1.47 of 3.29 bits**, 0.80 between strikes with the pedal down. Checks on why (run;
  `scratch/grown_synth/music_exact.py`, `music_own.py`):
  - **Not the decoupling.** One covariance over all sounding modes (the exact filter of the same model, 70 times
    slower) gives 1.44 (0.78 between strikes). On excerpts 10 and 11 it gives 0.042 and 0.055 against 0.042 and
    0.058; its one clear gain is at excerpt 11's onsets (0.74 against 0.83).
  - **Cross-key blocks are needed, 3 Hz is enough**: without them 1.54 (0.98 between strikes, e^2 / F +1.5 dB);
    with chains of 10 Hz 1.46.
  - **The filter expects it** (e^2 / F -0.5 dB). Its own Gaussian code length there is 1.59 bits. Within this
    model the rest is what a strike adds that a Gaussian burst and a noise profile cannot say.
- **The attack profile is what keeps the model honest in dense music.** Without it the frame-level bits read lower
  (1.31), but e^2 / F is +11 dB and the bank's own code length is 8.98 bits (23.8 with neither the profile nor the
  prior). The modes then swallow the attacks: hard part 1 in a number.
- **The strike's prior, fitted on single notes, does not help the likelihood in music**: own code length 1.59 with
  it and 1.48 without on the dense excerpt, within 0.02 on the others. Its worth is the free run's level (section 9).

**A hidden tuning recovered from the music** (`tune`; run). Every key's bank is scaled by +-3 cents (a hidden sign per
key; the 30 keys of excerpts 2, 5, 10, 11), then one scale per key is fitted by the band-wise likelihood's gradient
on those four excerpts, teacher forced:
- The 23 keys struck at least once in the 12 s end 0.21 cents off (median); 20 within 1 cent, the worst 2.0. The 7
  keys struck three times are all within 0.65.
- The 7 keys that only ring on from before: 4 stay more than 1 cent off. No strike, no evidence.
- 86 min on the CPU for 39 evaluations: each step is a filter pass and an adjoint pass over every excerpt.
- So the likelihood's gradient does correct a parameter of the right kind (one per key) from music alone. It is
  the one place this night where the gradient, not a search, did the work.

## 11. Step 4: MAESTRO

`scripts/grown_step4.py`, `grown_lp.py`, `grown_step4b.py`, `grown_step4c.py`; `runs/grown/step4/`, `step4b/`,
`step4c/`.

**The set.** The instrument's 12 excerpts in MAESTRO's recording and in Pianoteq's render of the same MIDI, left
channel. MAESTRO is whitened by a monic 16th-order filter fitted to the 0.7-0.8 s before the piece's first note;
the floor R is that noise's variance after the filter (-75 to -81 dBFS; before it -38 to -51). Excerpt 4 has no
such stretch and is left out (n 11). Pianoteq gets white noise at -54 dBFS. Both go through the same plain bank:
one mode per partial of each piano's mined table to 8 kHz, rough decays, no fitted priors, a burst window of 24 ms
from 12 ms before the MIDI time.

**The scales differ.** MAESTRO's signal stands 6.17 bits (37 dB) over its whitened floor, Pianoteq's 3.93 bits over
the -54 dBFS noise on the same 12 excerpts, and 0.47 on the five of section 10. So the two columns below are not at
one signal-to-floor ratio, and section 6's "-54 dBFS is MAESTRO's ratio" holds before the whitening only.

**Readings** (run; medians over the excerpts, bits per sample over the floor, teacher forced). "Backward predictor":
`armodel.backward_lp`, least squares over the past with an exponential memory, refitted every 5 ms; orders 32 / 256 /
1 024 with memories 0.05 / 0.2 / 0.5 s. Its coefficients follow the audio, which a bank's must not; it is here as a
yardstick for what the past predicts linearly.

| | MAESTRO, plain bank (n 11) | Pianoteq, plain bank (n 12) | Pianoteq, grown banks (n 5) |
|---|---|---|---|
| the signal | 6.17 | 3.93 | 0.47 |
| the bank's innovation, floor 1 Hz | 5.18 | 2.34 | 0.06 |
| backward predictor on the signal, order 32 / 256 / 1 024 | 2.31 / 2.13 / 2.10 | 0.73 / 0.64 / 0.53 | 0.08 / 0.06 / 0.06 |
| the same on the bank's innovation | 2.74 / 2.44 / 2.48 | 0.74 / 0.70 / 0.67 | 0.03 / 0.04 / 0.06 |
| sustain, pedal down: signal; bank; predictor 32 / 1 024; both, 32 | 5.48; 4.36; 1.78 / 1.02; 1.70 | 3.64; 1.92; 0.70 / 0.39; 0.51 | 0.65; 0.03; 0.10 / 0.05; 0.04 |
| onset: signal; bank; predictor 32; both, 32 | 6.29; 5.21; 2.32; 2.86 | 4.05; 2.70; 0.82; 0.98 | 2.15; 0.87; 0.30; 0.34 |
| band-wise: signal; bank; predictor 1 024 | 2.15; 2.36; 1.85 | 0.61; 0.56; 0.38 | -0.01; -0.07; -0.04 |

- **The plain bank is a weak predictor on both pianos**: on MAESTRO it takes 1.0 of 6.17 bits where a 32nd-order
  backward predictor with 50 ms of memory takes 3.9; on Pianoteq 1.6 of 3.93 where the predictor takes 3.2.
- **What the plain bank leaves is not mostly unpredictable.** A 32nd-order predictor run on its innovation takes
  2.4 more bits (5.18 -> 2.74), and that is more than is left by the same predictor on the signal itself (2.31):
  the plain bank makes the signal harder for a short predictor, not easier, except between strikes (1.70 against
  1.78).
- **My first reading is withdrawn.** I had read the innovation's spectrum as "mostly broadband" (line-like power
  34 % near the partials and 29 % away, against 96 % and 56 % in the signal; equal levels near and away). Two
  things were wrong: the rows labelled 10 and 100 Hz ran at a median of 3.5 Hz (1.3-8 across the excerpts) because
  of section 10's cap, so they were not a wide tracker; and "not in lines" does not mean "not predictable".
- **Long memory is worth little on top of a short predictor, by this yardstick**: 0.2 bits overall on MAESTRO
  (2.31 -> 2.10), 0.76 between strikes with the pedal down (1.78 -> 1.02).
- **What no predictor here reaches on MAESTRO**: 2.1 bits overall and 1.0 between strikes with the pedal down
  (n 9); 0.02 with the pedal up (n 3, the quiet excerpts).
- **That is no evidence of noise in MAESTRO.** The same yardstick falls short on Pianoteq, where there is nothing
  but modes and white noise: over the 12 excerpts the 1 024th-order predictor leaves 0.53 bits, 0.39 between
  strikes with the pedal down (0.05 on the five sparse ones). That is a residual about 23 dB under the signal,
  and at MAESTRO's signal-to-floor ratio a residual that far down would read about 1.7 bits (mine, rough).
  MAESTRO's 1.0 is under it. So what a right bank could reach on MAESTRO is still open.
- **The zero of MAESTRO's scale is uncertain by about 0.3 bits**: on the quiet excerpt 2 the predictors go 0.1-0.3
  bits under the "floor", so 0.8 s of noise before the piece does not pin the unpredictable level.
- **On Pianoteq the grown bank beats the short predictor only between strikes.** Over the five excerpts the
  32nd-order predictor alone leaves 0.08 bits (the grown bank 0.06); at the onsets 0.30 (the bank 0.87); on the
  dense excerpt 0.64 (the bank 1.47). On top of that predictor the bank adds 0.05 bits (0.08 -> 0.03), 0.19 on the
  dense excerpt (0.64 -> 0.45), 0.06 between strikes (0.10 -> 0.04).
- **So teacher-forced bits do not show what the bank is for.** The route's network already sits on this backward
  predictor (`likelihood.md` 10). Next to it the bank has 0.05-0.2 bits to give here. The case for the bank is the
  free run, where a predictor fitted to its own output wanders (`likelihood.md` 13) and a bank set by the MIDI
  cannot. The teacher-forced likelihood does not measure that.

**A MAESTRO key grown from its mined notes** (`scripts/grown_step4b.py`; run). It did not work, and not for lack of
strikes:
- Key 67, 12 isolated strikes from 7 pieces: one shared mode explains 1-5 dB of a partial; the grown bank leaves
  1.41 bits (tracking gap +0.41; innovation after 100 ms +9.2 dB over the floor), and 0.91 bits are there before
  the note starts: other notes are still sounding under the "isolated" ones.
- The same procedure on 12 Pianoteq strikes of 1.2 s: 0.068 bits, gap -0.13. So the short windows and the few
  strikes are not the cause.
- Key 61 within two pieces of one recital (10 strikes; 7 of them with 7 other notes held): 2.93 bits, 3.23 before
  the note, innovation after 100 ms +11.9 dB (+11.1 dB away from the modes).
- Pooling mined notes mixes pieces, tunings and whatever else is sounding. A MAESTRO bank would have to be grown
  per piece from the music in context. That is not built, and nothing here says how well it would do.

**Is a real note a few decaying modes per partial?** (`scripts/grown_step4c.py`, `runs/grown/step4c/`; run). The
mined MAESTRO notes that are truly alone: nothing held at the note-on, 0.5 s of quiet before, no new strike for 1 s
(33 notes on 19 keys, 13 pieces) or for 2 s (9 notes on 5 keys, 4 pieces); whitened as above. Per note and per
partial's band (25 Hz either side at most), damped modes of the note's own are fitted from 60 ms on. It is an
oracle: found with hindsight, and scored on the strike they were fitted to. Each note has a Pianoteq twin through
the same procedure: the same key, the nearest velocity, the same length, white noise set so that it stands as far
over its floor as the MAESTRO note does.

| | power over the floor within 12 Hz of a table partial | left inside the partials' bands by 1 / 2 / 4 / 8 modes | the bands' noise |
|---|---|---|---|
| MAESTRO, 1 s (n 33) | 99 % | -9.1 / -12.7 / -20.7 dB / - | -43.9 dB |
| Pianoteq twins | 100 % | -21.7 / -27.0 / -39.1 dB / - | -45.6 dB |
| MAESTRO, 2 s (n 9) | 98 % | -6.5 / -12.6 / -17.5 / -24.0 dB | -53.6 dB |
| Pianoteq twins | 100 % | -15.8 / -22.0 / -32.1 / -41.7 dB | -55.3 dB |

(Medians over the notes; the bins within 12 Hz of a partial are 2-4 % of the band.)

- **A real note's power is at its partials**, as Pianoteq's is. This is the answer the "broadband" reading got
  wrong.
- **But a recorded partial is not a few modes.** One mode of the note's own leaves -9 dB where Pianoteq's leaves
  -22: that is the plain bank's failure, with the best possible single mode. Eight leave -24 dB, 28 dB over the
  band's noise. On Pianoteq eight leave -41.7 dB: 0.8 dB over the noise in the median note, up to 17 dB over it
  (key 77).
- **So hard part 6 has a first answer on isolated notes: the leftover is at the partials, and a few modes do not
  take it.** What it is, step 4d below looks into.
- **The first stand-in rooms were too short and too dry** (run, `--reverb`; the 2 s set). The twins through
  decaying white noise of RT60 0.4-1.5 s at a direct-to-reverberant ratio of 0-10 dB (1.5 s only at +5 dB) left
  -14 to -16 dB with one mode and -32 to -48 dB with eight (dry -15.8 and -41.7; MAESTRO -6.5 and -24.0). I read
  that as "not the room, so the strings". The hall decays more slowly than any of them (T60 2.3 s at 250 Hz, 1.75 s
  at 1 kHz, 1.5 s at 4 kHz; `docs/tone_measures.md` 10, read), and with such a room the reading turns (step 4d).
- **Not the pedal** (n 5): 25 of the 33 notes sound with the pedal down at some point, their Pianoteq twins without
  it. The five with the pedal up throughout read the same: -11.1 / -16.1 / -21.0 dB with 1 / 2 / 4 modes (their
  twins -20.8 / -25.6 / -39.2).
- Limits: 33 and 9 notes (six of the nine are on two keys); windows of 1-2 s resolve 1-0.5 Hz; an oracle gives
  the best case, not what a bank shared between strikes would reach.

**What is it that the modes leave?** (`scripts/grown_step4d.py`, `runs/grown/step4d/`; run.) The 2 s notes again
(n 9, a lead of 0.5 s before the note-on, up to eight modes per partial), with four readings of the leftover. Each
has known answers next to it: the Pianoteq twin dry, through stand-in rooms (decaying white noise from 5 ms on;
RT60 and direct-to-reverberant ratio), and with a pitch glide (every frequency starts so many cents high and
settles with a time constant of 0.3 s).

| | left by the modes | carries on: modes fitted on the first 65 %, their error over the rest | another strike's modes on this strike (its own) | left and right channel: coherence of the leftovers / of the bands |
|---|---|---|---|---|
| MAESTRO | -23.9 dB | +0.8 dB | -20.9 (-24.9) dB | 0.12 / 0.51 |
| twin, dry | -44.1 | -13.9 | -29.7 (-45.0) | 0.24 / 0.99 |
| twin, room 0.8 s at 0 dB | -33.1 | -4.3 | -24.4 (-41.5) | |
| twin, room 1.5 s at 0 dB | -31.1 | -0.3 | -25.9 (-37.6) | |
| twin, room 1.75 s at +3 dB | -31.5 | -0.3 | -24.9 (-35.8) | |
| twin, room 2 s at +3 dB | -30.2 | -0.6 | -21.3 (-31.7) | |
| twin, room 2 s at 0 dB | -28.4 | -0.6 | -20.5 (-30.2) | 0.03 / 0.81 |
| twin, room 2 s at -5 dB | -26.8 | +0.2 | -21.5 (-28.3) | 0.05 / 0.73 |
| twin, room 3 s at -5 dB | -22.2 | +0.6 | -17.7 (-22.2) | 0.03 / 0.66 |
| twin, glide 1 cent | -41.9 | -13.7 | -28.2 (-42.1) | |
| twin, glide 3 cents | -33.8 | -12.2 | -24.8 (-37.1) | 0.37 / 0.99 |
| twin, glide 10 cents | -35.6 | -7.6 | -24.4 (-39.4) | 0.11 / 0.99 |
| twin, glide 30 cents | -25.7 | -1.0 | -22.4 (-29.5) | 0.70 / 0.99 |

(dB re the bands' power, medians over the 9 notes. "Another strike": the 4 ordered pairs of strikes of one key in
one piece; the twins from different takes. A twin's second microphone goes through a room of its own. Coherence:
how much of one channel's signal is the other's times one complex number per partial.)

- **The strike makes it.** Before the note-on the bands hold the noise (3.7 dB over its expectation, and the twins
  read 3.7 too), so the leftover stands 24 dB over what was there. It is not earlier notes ringing on.
- **It is not the pedal.** The 1 s notes with up to 4 modes: -21.1 dB with the pedal up throughout (n 5), -20.9
  with it down at some point (n 25).
- **It does not carry on.** Modes fitted on the first 65 % of a MAESTRO note predict nothing of the rest (+0.8 dB);
  the dry twin's reach -13.9 dB there. So it is not more modes of the kind the fit finds.
- **Not a glide.** A glide of 1-10 cents still carries on (-7.6 to -13.7 dB). One of 30 cents does not and leaves
  -25.7 dB, but no piano note bends by a third of a semitone, and its leftovers are alike in the two channels
  (0.70; MAESTRO 0.12).
- **A room does all of it.** From RT60 1.5 s on the twins stop carrying on (-0.6 to +0.6 dB). At 2 s another
  strike's modes leave what they leave on MAESTRO (-20.5 to -21.5 dB; -20.9). The leftovers of the two channels
  have little in common (0.03-0.05; MAESTRO 0.12). Any dense set of slowly decaying resonances would read like
  this; only the channels' reading speaks for the room over something inside the piano, and weakly (9 notes, the
  ranges overlap).
- **How much of it is the hall depends on a ratio nobody measured on these notes.** With a T60 of 2 s (the hall's
  is 1.5-2.3 s by frequency; at 1.75 s and +3 dB the stand-in leaves -31.5 dB) the stand-in leaves on the 2 s notes
  -30.2 dB at a direct-to-reverberant ratio of +3 dB, -28.4 at 0 dB and
  -26.8 at -5 dB (MAESTRO -23.9); on the 1 s notes with 4 modes -24.5 at +3 dB and -23.2 at 0 dB (MAESTRO -20.9).
  The step when the dampers fall (4.6 dB; N10, `docs/tone_measures.md` 10, another register) puts the ratio at
  +3 dB or more (mine: what stays after the dampers is at most 35 % of the level before, and whatever rings on
  inside the piano is in it too). At +3 dB a room like the hall leaves 4-8 dB less than MAESTRO has: about a fifth
  to under a half of the leftover's power, if the hall acts as this stand-in does (one white-noise tail, no early
  reflections). For all of it the stand-in needs RT60 3 s at -5 dB.
- **So a hall explains the kind of leftover and a good part of its size.** Something else that acts like a room is
  likely there too (the soundboard and case, the strings' lengths beyond the bridge: not looked into). MAESTRO's
  leftovers are also a little more alike between the channels (0.12) than two independent tails make them
  (0.03-0.05).
- **Not the strings without dampers.** Their fundamentals start at about 1.5 kHz (known of pianos in general, not
  checked on this one). The leftover is as large below that: on the 1 s notes -21.9 dB for partials under 0.8 kHz,
  -19.1 at 0.8-1.6 kHz, -19.5 at 1.6-3.2 kHz, -13.5 above (medians over 84-122 partials each). The room at 0 dB
  reads -22.8, -19.0, -16.9, -11.5, the dry twins -35.3, -31.2, -24.1, -18.9.
- **Why a room does this** (mine): it answers a partial's onset with its own modes near that frequency, thousands of
  them, each ringing for the room's T60; after that it follows the partial. So the leftover sits at the partial,
  lasts a second or two, and is different at every microphone. `docs/likelihood.md` 16.3 said as much of the
  innovation; step 4c lost sight of it.
- **Two readings saw nothing**: the leftover's level by quarter of the note is flat in every row (a least-squares
  fit spreads its error over the note), and 62-73 % of it lies within 3 Hz of the partial's peak in every row.
- **The bands themselves are less alike between MAESTRO's channels (0.51) than any stand-in makes them** (0.66-0.81;
  dry 0.99). Real microphones may hear each mode of a partial with gains of its own, which Pianoteq's pair
  evidently does not, so this one is not the room alone.
- The 1 s notes (n 33, up to 4 modes, 20 pairs) read the same way: left -20.9 dB, carries on -2.1, another
  strike's modes -15.2 (own -23.1); dry twins -39.3, -14.7, -29.6 (-43.5); room 0.8 s at 0 dB -32.6, -10.6, -24.7
  (-34.2).
- Limits: 9 notes and 4 pairs; one kind of stand-in (a white-noise tail, no early reflections); the ratio above.
- To hear: `samples/grown_step4d/`. Each of the nine notes (`maestro_*_note.wav`), its modal part (the first 60 ms
  the note's own, then only the fitted modes) and the rest; the dry twins the same.

## 12. The burst: notes and passages from the MIDI alone

`scripts/grown_burst.py`, `scripts/grown_play.py` (`burst`, `check`, `play`), `samples/grown_from_midi/`.

No network yet. This section asks how much of the strike's innovation the key and the velocity fix, and what a
free run driven by that much sounds like.

**How much of the innovation the takes share** (run; the innovation over the level the filter predicts, takes
aligned within 8 samples; held-out velocities 50 / 90, each predicted by the mean of the six strikes at the two
neighbouring velocities; -54 dBFS):

| key | -2..5 ms | 5..20 ms | 20..50 ms | 50..100 ms | 100..500 ms |
|---|---|---|---|---|---|
| A0 | -5 / -11 % | -3 / 15 % | 70 / 87 % | 51 / 85 % | -4 / 32 % |
| C2 | 2 / 1 % | 33 / 54 % | 91 / 95 % | 63 / 85 % | 2 / 21 % |
| C4 | 28 / 37 % | 85 / 93 % | 63 / 84 % | 11 / 67 % | -13 / -0 % |
| C6 | 36 / 51 % | 98 / 99 % | 97 / 99 % | 84 / 96 % | -7 / 4 % |

- **The strike is largely the same every time** in a window that moves later towards the bass (5-50 ms on C6,
  20-100 ms on A0), and after 100 ms the takes share little. (A mean of six unrelated strikes reads -17 %.)
- **The first milliseconds are not shared at this alignment**: under 51 % before 5 ms on every key.
- **The strike arrives later at lower velocities**: the tables of neighbouring velocities correlate at 0.85-0.97
  once shifted by up to 2 samples above velocity 50, by 4-7 samples between 40 and 50, and by 11-24 below 40
  (keys 36, 60, 72). `burst_for` shifts before it mixes.

**Notes from the key and the velocity** (`grown_play.py check`; run). The burst is each key's mean innovation per
velocity (the "table"), interpolated to the held-out velocity from its neighbours; the note is rendered alone and
compared with the three takes by section 9's envelope reading.

| key | two takes | a neighbouring velocity's take, level-matched | the table for 500 ms, nothing after: error / level | the table for 100 ms: error / level |
|---|---|---|---|---|
| 24 | 0.8 | 0.9 | 2.7 / -0.7 | 6.6 / -0.4 |
| 30 | 3.8 | 3.7 | 2.9 / -0.6 | 5.3 / +0.9 |
| 36 | 2.9 | 3.0 | 4.5 / -0.6 | 6.4 / +2.0 |
| 42 | 3.9 | 3.5 | 4.7 / -0.6 | 6.1 / +1.0 |
| 48 | 3.8 | 4.3 | 5.5 / -1.2 | 5.3 / +0.1 |
| 54 | 4.4 | 4.9 | 6.2 / -0.6 | 7.8 / +1.7 |
| 60 | 4.2 | 4.8 | 6.0 / -0.9 | 7.1 / -0.3 |
| 66 | 5.3 | 5.4 | 7.8 / -0.2 | 10.7 / +2.4 |
| 72 | 7.3 | 5.7 | 10.8 / +0.4 | 10.3 / +1.6 |
| 78 | 5.7 | 6.3 | 6.1 / -0.3 | 6.7 / -0.5 |
| 84 | 5.8 | 5.5 | 6.9 / -0.1 | 10.8 / +3.0 |
| 90 | 5.5 | 5.3 | 6.3 / -0.5 | 7.4 / -0.2 |
| 96 | 3.0 | 3.3 | 3.0 / -0.2 | 5.9 / +0.1 |
| median | 4.2 | 4.8 | 6.0 / -0.6 | 6.7 / +0.9 |

(dB; velocities 50 and 90, each against its three takes; one draw. "A neighbouring velocity's take" is what a
sampler with these velocity layers would play.)

- **With 500 ms of the table the notes are 1.2 dB (median) further from the takes than a sampler's layer is**, and
  within 1.2 dB of the takes' level on every key. Worst: key 72 (5 dB further), 66 (2.4), 24 (1.9).
- **100 ms is not enough**: 6.7 dB, and up to 3 dB loud.
- **White noise at the predicted level after the 500 ms changes nothing in the median** (5.7 against 6.0).

**What the path taught** (run, C4, `scratch/grown_synth/path_check.py`, `path_check2.py`):
- **An innovation means a sound only under the gains that produced it.** The take's exact innovation, played
  through a filter whose schedule differed slightly (its predicted level within 1 dB at the strike), came back
  2.2-4.2 dB off. The tables are now measured and played through one single-note filter (`note_bank`).
- **The free run is linear in the innovation, so a mean of innovations is a mean of notes.** The mean of two other
  takes' innovations gave 7.0 dB at velocity 50 where one other take's gave 3.1 (5.2 against 5.7 at velocity 90).
- **Cutting the innovation costs as much as averaging it.** The take's own innovation for 0.5 s and nothing after:
  4.0 / 6.6 dB (velocities 50 / 90); for 1 s: 4.2 / 4.7; for all 2.9 s: 0.7 / 0.9. Two takes differ by 3.1 / 5.5.
  So the innovation after the strike, which costs under 0.1 bits per sample, still decides the partials' later
  course. Section 14.1 follows this out to 6 s, where the cut costs up to 26 dB in level.

**Passages** (`grown_play.py play`): every note of an excerpt rendered alone from its key's table (500 ms), the
notes summed, the floor's noise added once. No sympathetic strings, no interaction on a re-strike. All 12 excerpts
(9 to 355 notes): the level over the 8 s is within 1.5 dB of Pianoteq's on 11 of them (-1.4 to +1.5 dB) and 3.6 dB
loud on excerpt 2 (section 14.3 looks at why). `samples/grown_from_midi/excerptNN_grown_from_midi.wav` against
`..._pianoteq.wav`.

## 13. The reading

**The idea's hard parts (section 3), after the runs:**
1. **Lower bits can mean worse sound: confirmed, in three forms.** Modes that swallow the attack lower the frame
   bits and wreck the model's own likelihood (section 10). A bank at 0.05 bits gave free runs 18 dB off until its
   prior was fitted (section 9). And the bits a bank takes in teacher forcing are mostly ones a short backward
   predictor takes too (section 11).
2. **The gradient cannot find new components: confirmed, and more.** It also cannot place the modes inside a
   partial. A subspace search does both; the likelihood's part is to choose (validation takes, held-out bits).
3. **Parameters from the MIDI and time only: built so.** The price is a prior for the strike that has to be
   fitted, and a filter that is stable only while its floor is narrow against its blocks.
4. **Attribution**: in sparse Pianoteq music each key's own bank holds (section 10). In dense music 1.5 bits stay,
   at the strikes. Playing the notes back one by one (section 12) sidesteps the question and loses the strings'
   interaction; how much that costs is for the ear.
5. **The timbre stays with whatever sets the modes at the strike**: yes, but that need not be an innovation. On
   Pianoteq 63-99 % of the strike's innovation is fixed by the key and the velocity in a window of some tens of ms,
   and a table of strike amplitudes with a short attack residual gives notes as close to the takes as the takes are
   to each other (section 14). MAESTRO's ~4 ms scatter matters to a predictor, which has to find the strike in the
   past samples; a generator can strike when the MIDI says. Neither was tested on MAESTRO.
6. **MAESTRO's leftover: at the partials, and of the kind a hall leaves** (section 11). An isolated
   note's power is 98-99 % within 12 Hz of its partials, and eight modes of its own per partial leave -24 dB. What
   they leave does not carry on and differs between strikes and between channels; a stand-in room with the hall's
   T60 gives the same picture at -27 to -31 dB: about a fifth to under a half of the leftover's power at the
   direct-to-reverberant ratio the damper step suggests (+3 dB), all of it only with a longer decay at -5 dB. So a
   bank for a recording needs a room after it before it needs more modes, and something else room-like may be
   there too. No grown bank exists for MAESTRO.
7. **Bits judge within the rules only**: stands. Nothing here has been heard.

**What I would now say about the idea** (mine):
- **Its form holds**: a synth as the predictor, exact likelihood, parameters from the MIDI. It can be built, it is
  cheap, and on Pianoteq at -54 dBFS it reaches the noise between strikes.
- **"Trained by the likelihood" is the part that did not hold as written.** What made the banks right was a search
  step, a prior fitted by EM and a noise profile. The likelihood chose between candidates and recovered a hidden
  tuning (section 10); it did not find the structure.
- **Joint training with a network would give the bank little.** Next to a short backward predictor the bank adds
  0.05-0.2 bits in teacher forcing. A network of that reach leaves the bank almost no gradient to grow by. So the
  bank is fitted on its own against the noise, as here.
- **The innovation is the analysis side; on this evidence it should not be what plays** (section 14). White noise
  at the filter's level, a table of mean innovations, the take's own innovation cut at 0.5 s and a network's
  samples all leave the modes in a state whose later level is wrong. The same modes with their amplitudes set at
  the strike follow the takes. So the free run that the idea asked of the predictor is better had from the bank
  directly. A source of innovations that sees the states was not tried; it would have to steer the modes to the
  amplitudes that a table sets in one step.
- **For a recording the bank is not the whole model.** Eight modes per partial leave -42 to -44 dB on Pianoteq and
  -24 dB on a MAESTRO note, and what they leave there behaves like the hall's answer to the onset (section 11). The
  modes need a room after them, as the physical model has one.

**Limits of the night's evidence:**
- One instrument model (Pianoteq, dry), one seed per fit, 4 keys in full, 5 music excerpts with grown banks.
- The envelope reading is one draw per number in section 9's table.
- The pitch glide and the phantom lines are outside or at the edge of the model class and matter from about
  -74 dBFS down.
- The decoupled filter's stability rule is empirical (two excerpts).
- MAESTRO: the plain bank only; the floor from 0.8 s of noise; step 4d on 9 notes with one kind of stand-in room.
- Sound: the envelope and level readings only. The envelope reading cannot rank below what two takes differ by.

**Things to look into next** (not agreed; the owner's call):
- **Listen first.** `samples/grown_passages_clean/index.html`: passages from the MIDI alone without the noise
  floor, Pianoteq as the reference and the versions under shuffled letters (the key:
  `runs/grown/passages/key_clean.html`). `samples/grown_notes_clean/index.html`: single notes, another take, the
  modal note and a sampler's neighbouring layer (the key: `runs/grown/modal/table_n54/notes_clean_key.html`). The
  first pages carry the -54 dBFS floor (`samples/grown_passages/`, `samples/grown_step2/blind_n54/`: there also the
  innovation-driven free runs). If the modal passages do not sound like a piano, what follows waits.
- **What a model would be for now**: the strike's amplitudes and the attack residual as a function of the key,
  the velocity and what is already sounding (a re-strike, the pedal). On Pianoteq a table does it for single
  notes.
- **The hall on MAESTRO** (section 11): measure the direct-to-reverberant ratio on the registers of these notes
  (the step when the dampers fall, or a free decay's level against the note before it), then run the stand-in with
  the measured T60 and that ratio. What it leaves short of -24 dB is the piano's own share (the soundboard and
  case, the strings' lengths beyond the bridge are the suspects; the leftover's behaviour rules out a few more
  modes, a glide, the pedal and the strings without dampers). Either way a bank's fit on a recording has to go
  through a room. `samples/grown_step4d/` lets the ear judge what the modes leave.
- **Amplitudes from music**: on a recording there are no isolated strikes at chosen velocities. The filter run
  both ways over a piece (a smoother) gives every strike's amplitudes given the modes. Not built.
- **Smaller**: a glide term (a frequency schedule from the velocity and the time since the strike) for the bass at
  low floors; phantom lines through `grown_lines.py`; the soft pedal in the filter's schedule (the renderer has it,
  14.3); the level beyond the fitted 3 s.

## 14. After the steps: where the free run goes wrong, the bank as a generator, a network on the innovation

The steps ended before the morning, so the next phase was started. It began with a check that changed its aim.

### 14.1 The state a burst leaves is not the note's

`scratch/grown_synth/late_level.py` (run). Keys 36, 48, 60, 72 at velocities 30, 60, 100: the take's own innovation
through its own single-note filter for a while, then nothing; the level against the three takes' mean, by segment
(the takes themselves differ by up to about 3 dB after 1 s).

| the take's own innovation for | 0-1 s | 1-3 s | 3-4.5 s | 4.5-5.9 s |
|---|---|---|---|---|
| 0.5 s, then nothing | -0.2 to +0.3 | -3.5 to +15.7 | -8.0 to +25.2 | -7.5 to +21.8 |
| 3 s, then nothing | -0.2 to +0.2 | -1.1 to +2.8 | -2.3 to +1.8 | -4.6 to +2.1 |
| the mean-innovation table for 0.5 s (section 12) | -0.7 to +0.6 | -4.3 to +16.0 | -7.4 to +25.8 | -7.3 to +22.5 |

(dB; 12 notes. The largest: key 72 at velocity 100, +15.7 and +25.2 dB; the lowest: key 60 at velocity 60, -3.5
and -8.0.)

- **Half a second of the exact innovation leaves a state whose later level is wrong by up to 26 dB, in either
  direction.** The table inherits it.
- **Why** (mine): a partial is a cluster of modes within a hertz or so, some decaying in under a second and some
  over ten. After 0.5 s the data cannot tell them apart, so the filter's state holds the split its prior gives. In
  teacher forcing the innovations of the next seconds, at the level of the noise, move it to the right one. Cut
  them and the wrong split rings on.
- **Checked on the states** (`scratch/grown_synth/split_check.py`, run): on key 72 the state 0.5 s after the strike
  holds 12-18 dB more energy in its slow modes (T60 over 4 s) than the whole clip gives them, and the right amount
  (0.0, -0.2 dB) by 2.9 s. On keys 36, 48 and 60 the summed energies agree within 2.3 dB at 0.5 s although the
  later level does not: there the error must be in how a cluster's modes add up (their phases), which this check
  does not show.
- **So the innovation is the wrong handle for a free run.** It would have to be right for the note's whole life,
  in a part that looks like noise. A model that samples it without seeing the bank's states cannot know what to
  correct.

### 14.2 The modes are right: set the amplitudes at the strike

`pianonn/grown_fit.py` (`strike_amps`, `modal_render`), `scratch/grown_synth/modal_try.py` (run). Each strike's
complex mode amplitudes at its note-on are estimated from its whole 3 s (the posterior mean under the bank's strike
prior, per cluster in the baseband), and the note is the plain sum of the bank's modes with those amplitudes: no
filter, no innovation. The same 12 notes, take 0, against the clean take:
- **Level within 0.6 dB in every segment of the fitted 3 s** (0.3 dB from 0.1 s on).
- **Envelope reading over 0.1-2.95 s: 0.13-0.62 dB.** The innovation-driven free runs of section 9 read 5-10 dB,
  and two takes of one velocity 3-7 dB.
- **Beyond the 3 s it is an extrapolation**: level -5.0 to +4.8 dB at 3-5.9 s, envelope reading 0.7-7.3 dB. Banks
  grown on 6 s instead (keys 60 and 72, `bank6s_n54`) did not clearly help (-0.4 and -3.7 dB at 3-5.9 s against
  -1.5 and -1.5).
- **Over the keys** the clean take minus its modal sum, from 0.2 s to 3 s, is 28.5 dB under the take (median of
  85 keys' medians over 36 strikes): -28.7 dB for keys 21-44, -31.4 for 45-68, -27.9 for 69-92. For keys 93-108 it
  is -9.2: their banks hold 1-6 modes, and those notes are mostly their first 150 ms.

So the grown bank does hold the notes. What failed in sections 9 and 12 was how its states were set.

### 14.3 Notes and passages from amplitude tables

`scripts/grown_modal.py` (`fit`, `check`, `play`), `runs/grown/modal/table_n54/`, `samples/grown_modal/`. Per key and
recorded strike: the amplitudes, and the attack residual (the clean take minus the modal sum over the first 150 ms,
faded out). A note at any velocity is the nearest recorded velocity's strike, each partial scaled to the power
interpolated between the two neighbouring velocities; the damper's rate is added from the key-up. Nothing is
trained. (The soft pedal came later; it is at the end of this section.)

**Notes at the held-out velocities** (`check`, run; their rows are taken out of the table; the envelope reading of
sections 9 and 12 against the three takes, and the level against the 6 s takes by segment; three renders per
velocity, one from each take of the nearest velocity):

| key | two takes | a neighbouring velocity's take | the modal note | the innovation table (section 12) | the bank's prior alone | level at 0-0.1 / 0.1-1 / 1-3 / 3-5.9 s |
|---|---|---|---|---|---|---|
| 24 | 0.8 | 0.8 | 0.9 | 2.7 | 2.5 | -0.1 / -0.2 / -0.1 / -0.7 |
| 30 | 3.8 | 3.8 | 3.5 | 2.9 | 4.3 | -0.1 / -0.2 / +0.1 / +0.9 |
| 36 | 2.9 | 3.1 | 3.1 | 4.5 | 3.4 | +0.0 / -0.1 / +0.2 / -0.1 |
| 42 | 3.9 | 3.6 | 3.8 | 4.7 | 4.0 | -0.0 / -0.1 / +0.0 / +0.6 |
| 48 | 3.8 | 4.4 | 4.3 | 5.5 | 5.1 | -0.1 / -0.3 / -0.1 / +0.4 |
| 54 | 4.4 | 4.9 | 4.8 | 6.2 | 6.0 | -0.3 / -0.4 / -0.3 / -1.2 |
| 60 | 4.2 | 4.7 | 4.2 | 6.0 | 6.4 | -0.1 / -0.3 / +0.9 / -1.5 |
| 66 | 5.3 | 5.6 | 4.7 | 7.8 | 6.1 | -0.2 / -0.2 / +1.2 / +2.9 |
| 72 | 7.3 | 5.8 | 5.7 | 10.8 | 5.7 | +0.6 / +1.0 / +3.3 / -1.5 |
| 78 | 5.7 | 6.5 | 5.9 | 6.1 | 6.8 | +0.2 / -0.1 / +0.6 / +0.9 |
| 84 | 5.8 | 5.4 | 5.5 | 6.9 | 7.3 | +0.1 / +1.0 / -0.2 / +1.9 |
| 90 | 5.5 | 5.1 | 5.5 | 6.3 | 5.6 | -0.0 / +1.2 / +0.3 / -1.4 |
| 96 | 3.0 | 3.4 | 2.7 | 3.0 | 5.6 | +0.0 / +0.2 / +0.2 / +2.2 |
| median | 4.2 | 4.7 | 4.3 | 6.0 | 5.6 | -0.0 / -0.1 / +0.2 / +0.4 |

(dB.)

- **The modal note is as close to the takes as the takes are to each other** (4.3 against 4.2 dB in the median),
  a little closer than a sampler's neighbouring layer (4.7), and 1.7 dB closer than the innovation table (6.0).
- **Its level holds**: within 1.2 dB up to 1 s on every key, within 3.3 dB up to 5.9 s.
- **Scaling each partial matters**: the nearest velocity's strike played as it is reads 6.0.
- **The bank's file alone gives 5.6 dB**: each cluster's main pattern from the strike prior at the prior's power
  for that velocity, no table of strikes and no attack. So the prior fitted for the filter already is a usable
  description of how a key answers a velocity.
- **Against the 25 s recordings** (keys 24-72, velocities 30, 70, 112; other takes than the table's;
  `scratch/grown_synth/long_level.py`): the level is +0.1 dB at 0-1 s (10th-90th percentile -0.3 to +0.3), -0.2 at
  1-3 s (-2.5 to +1.2), -0.2 at 3-6 s (-2.6 to +2.3), -0.9 at 6-12 s (-6.0 to +2.6), +1.7 at 12-24 s (-10 to +10,
  down at -63 to -108 dBFS). No drift in the median; the scatter grows past the fitted 3 s.

**Passages, first render** (`play --no_soft`; all 12 excerpts, each note with one of the three takes at random, the
notes summed, the floor's noise added once): the level over the 8 s was 0.1 to 1.1 dB under Pianoteq's on the nine
louder excerpts and 1.4, 1.7 and 3.1 dB over it on the three quiet ones (5, 10, 2). On excerpt 2 the cause was not
the notes' later level (run, `scratch/grown_synth/ex2_diag.py`): its loudest note (key 35 at velocity 31) has in
Pianoteq's passage the level the single-note set has at velocity 22-23, 3.3 dB lower. The filter saw the same in
section 10: at the onsets e^2 / F reads -2.4 to -4.5 dB on the quiet excerpts and -0.5 on the loud one.

**The cause is the soft pedal** (run; `scripts/grown_passage_checks.py`, which renders Pianoteq again; logs in
`runs/grown/passages/`). It is down throughout excerpts 2, 10 and 11 and for part of 1, 5, 7 and 9
(`scratch/grown_synth/soft_check.py`), and neither the banks nor that render knew of it.
- **In Pianoteq's single notes** it lowers the level over the first second by 2.2-3.3 dB at velocity 30 (medians by
  register over the 88 keys, the set's soft-pedal strikes; `soft_level.py`), by 2.1-3.4 dB at 70 and 1.7-2.4 dB at
  112. Notes rendered for this (`notes`; keys 45 and 57, velocities 11-55, three takes each): 2.5-3.9 dB
  with the pedal full and 0.7-1.6 dB at half, with the sustain pedal up or down. So it is graded.
- **In the passages themselves** (`soft`: each excerpt's MIDI rendered again in Pianoteq without the soft-pedal
  messages): the level rises by 4.2 dB (excerpt 2), 3.7 (11), 3.4 (10), 2.7 (5), 2.1 (7) and 0.8 (9); by 0.1 dB
  on excerpt 1, and not at all where the pedal is up.
- **The half-pedal is not it.** 72-96 % of these excerpts' sustain values lie between 10 and 110, and the renders
  here take the pedal as on or off at 64. Rendered in Pianoteq with the pedal made on / off the same way
  (`half`), the 12 excerpts change by -0.1 to +0.2 dB over their 8 s. In single quiet seconds it shows (up to 4 dB
  where only earlier notes ring, excerpts 2 and 5).

**The soft pedal in the renderer** (`scripts/grown_modal.py`: `fit --set soft`, `strike_soft`, `check_soft`). The
set's 528 soft-pedal strikes (every key, velocities 30, 70, 112, two takes) get amplitudes on the same modes: the
clean take minus its modal sum is -27.9 dB (median of 88 keys; -28.5 for the main strikes), so the banks grown
without the pedal hold these notes too. A note struck with the pedal at w (0 to 1) is the main table's strike with
every partial's power brought down by the soft table's ratio to the main one, to the power w; from half way down
the pattern within a partial is the soft strike's.
- **The soft notes at their own velocities** (13 keys; the pattern from the take the note is not compared with):
  4.05 dB by the envelope reading where the two takes differ by 3.91, level within 0.1 dB. The same notes from the
  main table alone: 5.23 dB, and 2.5 dB loud. No velocity is held out here (the set has three).
- **Passages again** (`play --clean`: no floor on either side): -3.8 to +0.4 dB against Pianoteq's level, median
  -0.9. Excerpts 2, 5 and 10 are now at +0.4, -1.4 and -0.6 dB. With the pedal known, the sum of single notes is
  under the passage on 11 of 12 excerpts: by up to 1.4 dB on nine of them, by 2.3 dB on excerpt 7 and 3.8 dB on
  excerpt 11 (both with the soft pedal down; the first render's -0.4 and -0.3 there were two errors cancelling).
  With the -54 dBFS floor on both sides, as first rendered, the range reads -3.1 to +0.4 dB: the floor hides part
  of a quiet excerpt's difference.
  `samples/grown_modal_clean/excerptNN_modal.wav` (with the floor: `samples/grown_modal/`).

**Is the gap in the notes or in the sum?** (run; `scripts/grown_passage_checks.py sum`.) Pianoteq itself, the
excerpt's notes rendered one at a time (each alone, the key held to the note's sounding end, the soft pedal as at
its note-on) and summed; against the passage, and the modal render against that sum. Level over the 8 s, dB:

| excerpt | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | median |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Pianoteq's notes summed, re the passage | -0.3 | -0.9 | +1.5 | -0.2 | -0.6 | -0.7 | -0.7 | -1.9 | -0.7 | -0.4 | -0.3 | -2.9 | -0.6 |
| the modal render, re that sum | -0.0 | -0.1 | +0.8 | -0.9 | -0.2 | -0.9 | -0.0 | -0.5 | +0.0 | -0.6 | -0.3 | -0.6 | -0.2 |

- **Over the 8 s the modal notes are within 1 dB of Pianoteq's own notes in every excerpt**, 0.2 dB under in the
  median, with the durations, velocities and pedals of real passages (Pianoteq's strikes themselves vary by about
  1 dB). The dense excerpt 0 is at 0.0 dB.
- **Second by second** (90 seconds with sound): within 1 dB in 82 % of them, within 2 dB in 93 %. The misses are
  quiet tails long after the strikes: up to 8.9 dB under on excerpt 2 and 3.9 dB under at the end of excerpt 11.
  That is the notes' level beyond the fitted 3 s (14.2), which an 8 s level does not show.
- **What is left is the passage against the sum of its notes, in Pianoteq as well**: 0.6 dB in the median, the sum
  under the passage on 11 of 12 excerpts, by 1.9 and 2.9 dB on excerpts 7 and 11.
- **How far Pianoteq's own variation moves these numbers** (`vary`: each excerpt from four random states): a
  passage's level repeats to 0.2 dB in the median, to 0.0-0.4 dB on the dense excerpts, 0.7 dB on excerpt 10 and
  2.1 dB on excerpt 2. So excerpt 2's +1.5 dB is inside its own variation, and the deficits on the dense excerpts
  (0.2-0.9 dB) and on 7 and 11 are outside it. By level the dense excerpt 0 is the sum of its notes to 0.3 dB, so
  the 1.47 bits it keeps (section 10) are not a matter of level.
- **Not each note's own sympathetic strings** (`sum --pedal`: every note that the pedal carries rendered with the
  pedal down from its strike): -2.4 dB instead of -2.9 on excerpt 11, -2.1 instead of -1.9 on excerpt 7.
- **Not the way the notes are rendered alone** (`tracks`: every note alone under the excerpt's own pedal messages,
  summed): -3.6, +1.0 and -0.4 dB on excerpts 11, 2 and 10, where the plain sum gives -2.9, +1.5 and -0.3.
  With each key's notes rendered together (`keys`: the keys one at a time, summed) it is -2.9, +1.2, -0.5, -0.4
  and +0.1 dB on excerpts 11, 2, 10, 5 and 8 (the plain sum: -2.9, +1.5, -0.3, -0.7, -0.7).
- **A reading withdrawn.** The first run of `tracks` read +5.9, +2.7 and +5.8 dB over the passage and the first
  run of `keys` -2.6 to +1.2, and I took the difference for notes of one key acting on each other. It was
  Pianoteq's pedal noise: the pedals with no notes sound at -85 to -91 dBFS, nearly the same waveform in every
  render, so a sum of 190 renders carries it 190 times. Both commands now take the pedals' own render off M - 1
  times (the first logs are kept in `runs/grown/passages/first_runs/`).
- **A second strike on a sounding key adds** (`restrike`: one key at velocity 70, then 1.5 s later at 30, the pedal
  down; keys 45, 57, 33). In the second after it the pair is 0.5, 0.5 and 2.3 dB under its two strikes rendered
  alone and summed, where the second strike alone would be 3.1, 1.7 and 5.8 dB under. So the earlier sound stays,
  a little reduced. In the excerpts 2-55 % of the strikes fall on a key that still sounds, and no two notes of a
  key overlap as written (`overlaps`). With the pedal at 50 the first note is gone when its key comes up, as with
  no pedal: Pianoteq treats 50 as up.
- **The excess arises between keys** (run; `scratch/grown_synth/split_keys.py`,
  `runs/grown/passages/split_keys.txt`). The keys in two groups, each group rendered together and the two summed:
  -0.4, -1.2 and +0.1 dB re the passage on excerpt 11 (low and high keys; every other key; the keys struck in the
  8 s and the rest) and -0.2, -0.1 and 0.0 dB on excerpt 7, where the keys one at a time leave -2.9 dB (excerpt
  11). On excerpt 11 the seven keys struck in the window, rendered together, give the whole passage (+0.1 dB). So
  keys that sound together give more than the sum of each alone, and the loss grows with the number of pieces.
- **The same in a controlled pair** (`pair`: two keys under the pedal, velocity 60, three random states). From 1 to
  3 s after the second strike the pair is 0.1-2.5 dB over its two notes rendered alone and summed in 29 of 30
  cases, median +0.8 dB (a fourth +1.3 to +2.5, a tone +0.2 to +0.7). With no pedal and the first key released the
  pair is the sum to 0.9 dB. (With a key held and no pedal the reading is swamped: a held note's level at
  2.5-4.5 s differs by 3-4 dB between random states.)
- **The pair's excess does not survive averaging over the random states** (`chord`, `runs/grown/passages/chord.txt`:
  both sides as the mean level of four random states). The four pairs then read -0.4 to +0.7 dB re their notes
  alone and summed (two windows each, median +0.05 dB), where one side alone moves by 0.1-3.5 dB between states.
  The seven keys excerpt 11 strikes in its third second, at its velocities, read +1.0, -1.0 and +0.5 dB by window
  with the soft pedal and +1.2, -2.2 and +1.2 dB without (each side moving by 1.1-4.2 dB). So `pair`'s 29 of 30
  was probably the place of a strike in Pianoteq's random sequence (the second note of a pair is the render's
  second strike; alone it is the first), not keys acting on each other (mine). The split of the excerpts' keys
  above stands as measured, but it changes the strikes' places in the same way, so "between keys" is no longer
  shown; what makes Pianoteq's passage 0.6 dB (up to 2.9 dB) more than its notes summed is open.
- **It is not Pianoteq's "Sympathetic Resonance" control** (`--set 45 0`; 0.5 as rendered). With it at 0 the notes
  summed are -2.4 and -1.8 dB re the passage on excerpts 11 and 7 (-2.9 and -1.9 with it), and the pair's excess
  under the pedal is the same (-0.1 to +2.2 dB, 29 of 30 over). What in Pianoteq makes keys under the pedal more
  than their sum was not found; the other candidates above (the notes' level, the half-pedal, each note's own
  sympathetic strings, the pedal's movements on single notes, a second strike on the key) are ruled out.

### 14.4 A network on the unit innovation

`scripts/grown_net.py`, `runs/grown/net/`. Built before 14.1 was known, and run as planned: it measures how much of
the innovation a small causal model predicts, and it tests 14.1's claim from the other side.
- **Data**: every key's 36 strikes through its single-note filter, the unit innovation u = e / sqrt(F) for 1 s from
  2 ms before the note-on (3 168 strikes, 21 min of audio; -54 dBFS noise). Velocities 50 and 90 held out (528).
- **Model**: a GRU of 384 units (614 k parameters) on the past sample, the key, the velocity, the time since the
  note-on and log(F / R); a Gaussian mean and scale per sample; teacher forced, 40 epochs.

**Teacher forced, held-out velocities** (run; 528 strikes; bits per sample; the bank's own Gaussian code length
over the floor's entropy, and the same with the network's model of u in place of the unit Gaussian):

| window after the note-on | -2..5 ms | 5..20 ms | 20..50 ms | 50..100 ms | 100..500 ms | 0.5..1 s | the whole second |
|---|---|---|---|---|---|---|---|
| the bank alone | 0.85 | 2.75 | 2.98 | 1.72 | 0.24 | 0.05 | 0.342 |
| the bank and the network | 0.40 | 0.74 | 0.61 | 0.38 | 0.08 | 0.02 | 0.095 |
| the network's gain | 0.45 | 2.01 | 2.37 | 1.34 | 0.16 | 0.03 | 0.248 |
| the gain of the neighbouring velocities' mean (the table), with a scale fitted per window on the strike itself | 0.13 | 1.09 | 1.42 | 1.01 | 0.04 | -0.09 | 0.079 |

- **The network takes 72 % of what the bank leaves in the first second**, 2.0-2.4 bits per sample in 5-50 ms, and
  three times what the table takes although the table's scale is an oracle's. So the strike's innovation is well
  predicted from its own past: what the table loses to the alignment, the network finds in the samples.
- By register the gain is 0.32 bits (keys 21-44), 0.26 (45-68), 0.21 (69-92), 0.17 (93-108).

**Free running at the held-out velocities** (`check`, run; the 13 keys and the readings of 14.3; three draws per
velocity. The network's u for the first second through the note's filter, nothing after. Of the free run the note's
own part is taken (y less the share R / F of the innovation that the filter books to the floor) and one floor is
added over the whole clip, as in the other checks. Envelope reading over 0.1-2.95 s / level over 0-1 s / level over
1-2.9 s, against the takes, dB):

| key | two takes | the modal note (14.3) | the network, sampled | sampled for 100 ms, its mean after | sampled at temperature 0.7 | its mean alone |
|---|---|---|---|---|---|---|
| 24 | 0.8 | 0.9 | 7.3 / +7.5 / +8.3 | 7.0 / +6.4 / +7.8 | 7.6 / +7.7 / +8.6 | 8.7 / +2.4 / +3.3 |
| 30 | 3.8 | 3.5 | 6.6 / +2.5 / +2.9 | 6.8 / +4.1 / +4.7 | 6.8 / +6.6 / +7.3 | 11.8 / -3.3 / -0.3 |
| 36 | 2.9 | 3.1 | 6.4 / +3.1 / +4.1 | 6.7 / +5.0 / +6.8 | 7.0 / +3.4 / +4.8 | 11.1 / -0.2 / +1.7 |
| 42 | 3.9 | 3.8 | 6.8 / +0.5 / +1.4 | 6.8 / +0.9 / +1.4 | 6.9 / +0.8 / +2.3 | 15.9 / -3.9 / -1.6 |
| 48 | 3.8 | 4.3 | 7.0 / +2.6 / +4.3 | 6.9 / +3.3 / +3.5 | 8.4 / +5.4 / +4.0 | 15.5 / +2.4 / +4.2 |
| 54 | 4.4 | 4.8 | 8.6 / +2.7 / +9.4 | 9.9 / +1.3 / +4.6 | 9.8 / +1.5 / +7.5 | 14.3 / +1.6 / +8.1 |
| 60 | 4.2 | 4.2 | 9.4 / +10.0 / +7.9 | 9.3 / +4.8 / +4.4 | 10.7 / +8.9 / +7.6 | 14.7 / +12.9 / +8.5 |
| 66 | 5.3 | 4.7 | 10.7 / +4.0 / +9.6 | 11.6 / +6.6 / +11.3 | 10.4 / +3.7 / +7.9 | 14.6 / +6.5 / +12.1 |
| 72 | 7.3 | 5.7 | 14.2 / +7.4 / +15.7 | 10.2 / +4.0 / +6.9 | 10.7 / +3.4 / +9.2 | 13.8 / +3.8 / +9.8 |
| 78 | 5.7 | 5.9 | 7.1 / +1.3 / +0.6 | 9.4 / +2.2 / +0.0 | 8.3 / +2.0 / +0.7 | 15.0 / -3.7 / -0.4 |
| 84 | 5.8 | 5.5 | 14.5 / +7.1 / +10.9 | 12.8 / +3.1 / +6.8 | 14.3 / +3.7 / +10.9 | 13.4 / +0.7 / +7.1 |
| 90 | 5.5 | 5.5 | 10.1 / -0.6 / +0.5 | 12.9 / +1.9 / +2.5 | 13.1 / +2.0 / +1.8 | 13.5 / -0.2 / +1.3 |
| 96 | 3.0 | 2.7 | 5.4 / -4.8 / -0.0 | 6.6 / -3.5 / +0.0 | 9.5 / -6.2 / +0.0 | 14.2 / -8.8 / -0.0 |
| median | 4.2 | 4.3 | 7.3 / +2.7 / +4.3 | 9.3 / +3.3 / +4.6 | 9.5 / +3.4 / +7.3 | 14.2 / +0.7 / +3.3 |

(On keys 78, 90 and 96 the note is at the floor after 1 s, so the last level says nothing there.)

- **The model that predicts the innovation best plays the notes worst**: 7.3 dB by the envelope reading, against
  6.0 for the table of mean innovations, 4.3 for the modal note and 4.2 between two takes.
- **Its notes are too loud and stay so**: +2.7 dB over the first second in the median (-4.8 to +10.0 by key), +4.3 dB
  after it (up to +15.7, key 72). The table held the first second within 1.2 dB on every key.
- **No way of sampling repairs it**: the network's mean after 100 ms reads 9.3, a lower temperature 9.5, the mean
  alone 14.2.
- **Why** (mine): teacher forced, every sample is predicted from the take's own past; free running, from the
  network's own samples. What it gets wrong in the first tens of milliseconds, where the gains are high, goes into
  the modes, and nothing later takes it out. This is the failure of `docs/likelihood.md` 13 again, now in the
  innovation. And by 14.1 an exact first half second would still leave the wrong state.
- **Passages** (`play`, all 12 excerpts, each note sampled and played through its own filter, the notes' own parts
  summed): 3.3 to 13.1 dB over Pianoteq's level without the floors (the modal passages of 14.3: -3.8 to +0.4; the
  innovation table's: -1.5 to +4.3). `samples/grown_net_clean/gru384/`.

**A second run with noise on its input** (`gru384_noise`, run): Gaussian noise of sd 0.3 on the past sample the
network sees, 30 epochs, a usual remedy for a model that has only ever seen the true past. Teacher forced it takes
0.228 bits (0.248 without the noise). Free running it reads 8.7 dB, +3.6 dB over the first second and +5.1 dB
after (the first run: 7.3, +2.7, +4.3). No better.

### 14.5 The reading (mine)

- **What plays the bank.** Setting the amplitudes at the strike and letting the modes run is the filter's own free
  run from the right state, with no innovation after. The four other ways reach the state through the gains,
  sample by sample, from an innovation made without sight of the state. So what failed is the innovation as the
  control. The runs do not show that no model of it could work: one that sees the states, or is trained while free
  running, was not tried. It would have to steer the modes to amplitudes that a table sets in one step, and the
  likelihood would hardly reward it: after 0.5 s the innovations that move the states are worth 0.02-0.05 bits per
  sample, against 1.7-3.0 in the first 100 ms.
- **How far the evidence goes.** Envelope and level readings, 13 keys, two held-out velocities, Pianoteq, dry; and
  the level of 12 passages against Pianoteq's own notes summed. The envelope reading cannot rank below what two
  takes differ by (4.2 dB), and that is where the modal note sits. Nothing was judged by ear.
- **What the modal note is.** A table: per key 36 recorded strikes, each the amplitudes of the key's modes (104 per
  key on average) and 150 ms of attack residual, with the velocities in between interpolated. Nothing is trained.
  The attack is stored, not modelled. Past the fitted 3 s the level scatters. Keys 93-108 are mostly attack. A
  passage is a sum of single notes: no re-strike of a sounding string, no sympathetic strings, the sustain pedal
  on or off (the soft pedal graded, from a table of its own).
- **The filter stays the analysis tool.** It found the modes (the search on its residual), fitted the strike prior,
  recovered a tuning from music, and showed where a passage departs from the notes (e^2 / F at the onsets showed the
  soft pedal's notes before the renders did).
- **A network on the innovation** has no support here as the thing that plays a note. Its bits are in the first
  100 ms, the part the modal table stores as a waveform. A model of that attack residual from the key and the
  velocity would be the place for one; that was not tried.

### 14.6 The first listening (2026-12-01, the owner)

- **The first pages could not be judged**: they carried the tests' -54 dBFS floor ("The noise is incredibly loud, so
  it's hard to judge"). Pages without it were made (`--clean` on the three passage renderers, one gain per
  comparison; `samples/grown_passages_clean/`, `samples/grown_notes_clean/`).
- **Two excerpts, blind** (0 and 1): a clear winner both times, which the key gives as the modal notes; the
  innovation table second, the network last. The other two "suffer from weird noise (it's not at all like
  recording noise)". The owner stopped there until that noise was explained.
- **The readings agree with the ear** (run; `scratch/grown_synth/between_partials.py`,
  `runs/grown/passages/between_partials.txt`). Sound between the partials at 1-5 kHz (median over mean of the
  spectrum) against Pianoteq's own, the eight dense excerpts: the modal notes +0.3 dB (-0.4 to +1.9), the
  innovation table +8.1 dB (4.9 to 11.9), the network's samples +10.9 dB (6.3 to 15.3). Leaving out the table's
  white noise after the burst changes nothing (+8.1), and the network's mean alone is erratic (+6.1, -13.6 to
  +17.7).
- **Two explanations of mine, withdrawn.** First "the white noise after the burst" (see above), then "the noise is
  the innovation: what a bank cannot predict of a take is noise-like, and an innovation-driven version cannot be
  cleaned". A take's exact innovation played back is the take (-300 dB), so the path adds nothing. The owner did
  not believe the second ("it's not at all like recording noise"), and the table's noise turned out to be two
  things I did in building it (next two items; run, `runs/grown/passages/noise_origin.txt`, scripts
  `scratch/grown_synth/noise_origin*.py`, `table_passage_cause*.py`, `table_attack_cause.py`, `fix_check*.py`).
- **The table, cause 1: the tests' own floor, frozen in.** The tables averaged takes that carried the -54 dBFS
  noise: such takes share 0-43 % of their unit innovation over the first 0.5 s (key 60 by velocity), clean takes
  27-99 % (78-99 % from velocity 20 up). The mean of three keeps a third of the noise and plays the same piece
  of it at every strike. On single held notes it puts +0.7 to +2.2 dB between the partials at 0.03-0.25 s (key 60)
  and +6 to +12 dB (key 45). Tables from clean takes (`burst --clean_takes`) took 2.3 dB off the passages'
  reading (+5.8, 0.6 to 8.9).
- **The table, cause 2, the larger: innovations moved against the gains.** Before averaging I shifted each take's
  unit innovation by up to 8 samples to line the takes up (they arrive 0-6 samples apart), and shifted again when
  mixing two velocities. An innovation means its sound only at its place in the filter's gain schedule, and at the
  strike the gains and the predicted level change by orders of magnitude within a few samples. One take's
  innovation moved by 2-6 samples and played back raises the floor between the partials at 1-5 kHz in a note's
  first 80 ms by 19-45 dB (7 notes; unmoved +0.7 to +16, and the same as the take's own once nothing is
  subtracted); the stored table read +16 to +42 dB on 8 of 9 notes and 0.0 on the one whose shifts were all zero.
  The band's energy hardly moves (-2.7 to +0.6 dB, one note +9.6), so the single-note reading I used first (all
  energy more than 35 Hz from a mode, 300-8000 Hz) did not see it: over 173 key-velocity pairs it read -0.5 dB.
  Summed over a passage the bursts are the floor: an excerpt rebuilt from held single notes reads +9.7 and +4.8 dB
  with the stored table and -0.1 and -0.2 dB with the mean of the unshifted takes, where Pianoteq's passage
  itself is +0.6 and +0.2 dB from the sum of its takes (excerpts 4 and 0; the excess sits in the 80 ms after a
  note-on). Moving the velocities to recorded ones, ignoring the pedal, a 100 ms table and longer notes had
  changed nothing.
- **The fix** (`scripts/grown_play.py`): the takes are averaged where they lie; each of the two neighbouring
  velocities is played through the filter of its own velocity and the sounds are delayed and mixed (through the
  target velocity's filter three of five in-between notes still read +6 to +11 dB; fixed, -0.8 to +3.5 dB re the
  take below, whose upper neighbour reads +3.8 to +5.9); nothing is subtracted from a clean table's note. The 12
  passages rendered again (`runs/grown/passages/fix_rebuild.txt`, `between_partials_fixed.txt`): floor between the
  peaks re Pianoteq -0.6 to +1.0 dB on seven of the eight dense excerpts (peaks -1.6 to +0.3), where the version
  first heard reads +3.3 to +12.8; the modal notes -0.6 to +0.3. The eighth, excerpt 9, reads +6.1 (peaks +4.3):
  this renderer ignores the soft pedal, and the modal notes without it read +6.3 and +4.4 there. The old tables
  are kept in `runs/grown/step3/bank_n54/shifted_clean/`; the tables from noisy takes (`key*_burst.npz`) are as
  built, shifted. Not re-measured with the fixed tables: the table rows of 14.4 and of `grown_play.py check`.
  Readings only: the fixed version has not been heard.
- **The network's noise is not explained by a run.** It is larger (+10.1 to +17.9 dB on the same reading; on
  single held notes +8 to +12 dB between the partials through its whole second at about the right total level,
  and a short note is nearly all noise while it sounds). It has no shift: it draws the innovation at its place.
  It was trained on the takes with the tests' floor (`scripts/grown_net.py`, `load_key(key, a.noise)`), where
  most of the innovation is that floor, and it draws a value per sample; even a noisy take's own innovation
  carries +4 to +5.5 dB into the note at 0.03-0.25 s. So it may largely be the tests' floor learned and played
  back (mine); a network trained on clean takes was not run. What the shift shows holds for any generated
  innovation: at the strike it has to be right to the sample.
- **The modal notes have none of this** because nothing is averaged, moved or drawn: amplitudes set at the strike
  and 150 ms of a recorded attack residual. They are what is left to judge: against Pianoteq in the passages, and
  against another take and a sampler's layer on the notes page. Neither they nor the table have what Pianoteq's
  note keeps after the key comes up (its short notes are mostly between the partials after the release, e.g. -12
  to -22 dB re the note's own total; ours go silent).

**For the phase after** (to look into, in the order of what each would decide; the owner's call):
1. **Listening**: `samples/grown_passages_clean/index.html` and `samples/grown_notes_clean/index.html` (no noise
   floor). If the modal notes are not a piano to the ear, the rest waits.
2. **Pianoteq, what a passage has that a sum of notes has not.** The dense excerpt keeps 1.47 bits where a backward
   predictor of order 32 keeps 0.64 (section 11), and with the soft pedal in the renderer the sum of notes is
   0.9 dB under the passage in the median, 3.8 dB at most (14.3). The note tables are not what is short: against
   Pianoteq's own notes summed the modal render is within 1 dB over every excerpt. The half-pedal is not it either
   (Pianoteq's level moves by 0.2 dB), nor each note's own sympathetic strings, nor a second strike taking the
   string over (it adds). Open: quiet tails beyond the fitted 3 s (up to 9 dB under in single seconds), and why
   keys rendered one at a time leave up to 2.9 dB (excerpt 11) where two groups of keys do not: a controlled pair
   shows nothing once the random states are averaged, so Pianoteq's variation by a strike's place in the render is
   a candidate beside keys acting on each other (not the "Sympathetic Resonance" control). The
   filter can measure them: every strike's amplitudes from the music itself (run both ways, a smoother; not built).
3. **MAESTRO: the room first** (section 11), then modes through it. Taken up on 2026-12-01 in another order (the
   modes from the music, a hall of a few numbers per band after them): section 15.

The modal bank is also what the C++ engine could run as it is: a sum of decaying sinusoids per note.

## 15. The modal piano on MAESTRO: the plan and the spec (2026-12-01; steps A-C built and run, 15.8; reviewed, 15.9; the route after, 15.10)

**Where this comes from.** The owner heard the 12 passages again with the rebuilt table (as a private artifact,
remotely): "the modal and the table versions sound very good"; the table "still has a bit of onset hiss at times (eg
excerpt 7)" (candidates, not checked: the soft pedal it ignores, the two velocity layers' attacks mixed, the takes'
random part frozen into a mean of three). The network is left as it is. The owner's next question: Pianoteq is very
good but does not sound like a real piano, so can the modal version be carried over to MAESTRO?

This section is the plan as reviewed with the owner, written so that another session can build stage 1 from it.
Stage 1 (15.4-15.5) is specified in full except its last step. Stages 2 and 3 (15.7) are outlines, to be filled in
from stage 1's results. Labels as elsewhere: read / run / mine.

### 15.1 What is to be built

A passage is the sum of its notes, then a hall:

    y(t) = sum over strikes s of note_s(t - t_s)  +  (that sum) * hall tail  [+ the recording's floor, not rendered]

- **A note** is 14.3's modal note: `sum_k Re(A_k exp((-rate_k + 2 pi i f_k) tau))` with the damper's rate added from
  the key-up (`pianonn.grown_fit.modal_render`), plus an attack residual over the first 150 ms. The amplitudes `A`
  and the residual are those of one real strike of that key near that velocity, every partial's power brought to
  the key's velocity curve (`scripts/grown_modal.py`, `strike_for`).
- **What changes against 14.3**: there the strikes were isolated takes. MAESTRO has none that can be trusted (see
  the rules), so every strike's amplitudes are solved from the music, all strikes of a piece together.
- **The hall** is a tail of a few numbers per octave band (a decay time and a level), not a free response. That is
  the form the engine already uses (`pianonn/room.py`: fixed octave-band noise carriers shaped by a T60 and a gain
  per band, per channel).
- **Left out of the first version**: sympathetic strings, what a re-strike does to the string beyond adding,
  the half-pedal, stereo (left channel only, as in every page so far), the recording's noise floor.

### 15.2 Facts the plan rests on

- **The data for stage 1 exists** (run 2026-12-01): `data/pianoteq/steinway_d_dry_music` holds 93 MAESTRO 2018
  pieces rendered through Pianoteq, 27.5 h, dry, with the same `index.json` and MIDI files as `data/maestro24k`
  (`notes` [key, on, off, velocity], `sustain_t/v`, `soft_t/v`).
- **The 12 excerpts come from six pieces**, all in MAESTRO's test split, so the engine never trained on them
  (`data/pianoteq/bench/bench.pkl`; an excerpt is 4 s of context, then 8 s from `ts`):

  | piece (id after `MIDI-Unprocessed_`) | length | excerpts (start `ts`, s) |
  |---|---|---|
  | `Recital13-15_MID--AUDIO_15_R1_2018_wav--1` | 523 s | 0 (340), 6 (196) |
  | `Recital5-7_MID--AUDIO_06_R1_2018_wav--3` | 1464 s | 1 (432), 7 (1440), 8 (136) |
  | `Recital16_MID--AUDIO_16_R1_2018_wav--3` | 251 s | 2 (92), 10 (228) |
  | `Recital17-19_MID--AUDIO_18_R1_2018_wav--3` | 143 s | 3 (96) |
  | `Recital17-19_MID--AUDIO_17_R1_2018_wav--2` | 295 s | 4 (160) |
  | `Recital9-11_MID--AUDIO_09_R1_2018_wav--1` | 1375 s | 5 (1064), 9 (1176), 11 (760) |

- **Onset timing on MAESTRO** (read, `docs/tone_measures.md` 16, "Onset timing"): a strike's sound scatters against its MIDI time
  by 5.7-6.1 ms in the lower and middle registers and 3.3-4.3 ms at the top (detection noise taken out), on top of
  a delay that grows towards the bass (about 7 ms at middle C, 15 ms in the bass; `pianonn.losses.ONSET_DELAY_MS`).
  The 24 ms window of step 4 was a filter setting, not this scatter.
- **The hall** (read): T60 2.3 s at 250 Hz, 1.75 s at 1 kHz, 1.5 s at 4 kHz (`docs/tone_measures.md` 10). The
  engine's fitted tail for 2018 agrees (run: `runs/physics_revamp/round2/train/best.pt`, condition 9, bands
  125 Hz-8 kHz: 2.02, 1.74, 1.78, 2.00, 1.85, 1.55, 1.01 s). Its band levels are relative to the engine's own body
  output and do not carry over. The direct-to-reverberant ratio is not measured; section 11 puts it at +3 dB or
  more.
- **The engine's per-piece gains do not cover these pieces** (run: the checkpoint's `piece_gain` has two entries).
- **The banks the owner heard hold a median of four modes per partial**: 24 % of the partials have one, 10 % two,
  21 % three or four, 45 % five or more (run, the 88 banks of `runs/grown/step3/bank_n54`; median 53 modes and 14
  partials per key).
- **A MAESTRO bank from mined notes failed** (section 11): other notes sound under them. One "would have to be
  grown per piece from the music in context", which is not built.

### 15.3 Rules (each one cost a wrong reading before)

1. **No isolated MAESTRO notes as data or as evidence.** They are not isolated (the owner's rule; section 11 shows
   0.91 bits there before the note starts). Fit from the music, all strikes together.
2. **When two partials can be told apart depends on how far apart they are and how long they sound together**, not
   on whether two keys "share a partial" (nearly all consonant pairs do). Different onsets: separable even at one
   frequency, as far as the earlier note's decay is right. The same onset: about one cycle of difference over the
   time they sound together is needed. Handle it per partial of a strike (step A), not per strike.
3. **The hall is a few numbers per band.** A free response of 2 s resolves 0.5 Hz and would reshape every partial
   on its own, so it would take up the piano's errors and be called the room.
4. **Listening files**: WAV, no added noise floor, one gain per excerpt for every version, the key off the page
   (`scripts/grown_listen.py`, `passages_clean`, is the pattern). The owner listens remotely: publish each page as a
   private artifact (the page and its WAVs, content type `audio/wav`).
5. **Every reading gets its known answer first**, and a reading that cannot see a known change is reported as such.
   14.6: a between-the-modes sum read -0.5 dB on an artefact that stood +16 to +42 dB over the floor at 1-5 kHz.
6. **Pass criteria below are set before the runs** (mine). A failed one is reported with its numbers; it is not
   tuned past the variants listed, and no threshold is changed without saying so.
7. **What stage 1 can show**: that the code is right and the parts come apart on a piano whose strikes repeat and
   whose hall is a noise tail. It does not show that MAESTRO will work.
8. Project rules as in `CLAUDE.md`: `.venv/Scripts/python.exe`, CPU runs with `CUDA_VISIBLE_DEVICES=-1`, runs in
   `runs/grown/ctx/<step>/` with the log inside and a row in `runs/README.md`, scratch in `scratch/`, no commits
   unless asked, this section kept current with the results.

### 15.4 Stage 1: the known answer on Pianoteq

Code: `pianonn/grown_ctx.py` (the design, the solve, the separability, the hall fit), `scripts/grown_ctx.py`
(a subcommand per step), `tests/test_grown_ctx.py`. The modes are given in steps A-D: Pianoteq's grown banks
(`grown_step3.load_bank`), which hold each key's `f`, `rate`, `cluster` (the partial a mode belongs to), the strike
prior (`C0`, `gv`), the attack's noise profile and the damper's rate. Ends of notes: `pianonn.bench.effective_ends`
(the pedal on or off). Report the wall time of step B on the shortest piece (143 s) before running the others.

**Step A: how well each partial of each strike is determined, from the MIDI alone.** No audio.
- For a strike s and one of its partials c, take the columns of the joint fit (step B) that lie in that partial's
  band: its own modes' and every other strike's modes within the band, each over the time it sounds. With G the
  Gram matrix of those columns, `u(s, c)` = the trace of the Schur complement of the partial's own block over the
  trace of that block: the share of the partial's own columns that no other strike's columns can reproduce. 1:
  alone; 0: cannot be told apart.
- Known answers (tests): one strike alone gives 1; two strikes of the same modes at the same instant give 0; the
  same modes struck 1 s apart, and two modes d Hz apart over T s for d T from 0.1 to 10, match the closed forms.
- Output per piece: u for every (strike, partial), and its distribution by register and partial number (the shares
  at u >= 0.9 and >= 0.5). The threshold u* used later is set in step B, not here.

**Step B: every strike's amplitudes from the music.** One weighted least-squares fit per piece:
- Unknowns: a complex amplitude per mode of every strike. Columns: `exp((-rate + 2 pi i f)(t - t_s))` from the
  strike, the damper's rate added from the note's end (as `modal_render`). A key struck again while it sounds gets
  new columns; the two add.
- Weights: the noise variance per sample is the floor times one plus every sounding strike's attack profile
  (`KeyModel.noise_frames` does this for one strike), so the non-modal attack does not pull the amplitudes.
- Regulariser: the bank's strike prior at the strike's velocity (`cx_for`). Run once more with a flat ridge
  instead, because MAESTRO will have no fitted prior at first: report how far the two differ.
- **The stretches to be listened to are held out**: samples from `ts - 4 s` to `ts + 8 s` of every excerpt get no
  weight, and strikes inside them are fitted only as nuisance (they ring on into the fitted samples) and are never
  sources.
- Any solver (per band in the baseband, as `strike_amps` does for one clip, is the obvious one), provided it
  matches a brute-force time-domain solve on the test passage to 1e-6 relative.
- Known answer 1, the own class (exact): two pieces (143 s and 251 s) rendered by our own modal renderer from
  14.3's tables, so every strike's amplitudes are known, with white noise at -54 dBFS. Reading: the error of each
  partial's power against u. Pass: for partials at u >= 0.9 that stand 20 dB over the noise, median error under
  0.5 dB and 90th percentile under 2 dB. **u*** is the lowest u at which the 90th percentile stays under 3 dB.
- Known answer 2, Pianoteq's render of the six pieces: per key and partial, the power against velocity from the
  music (partials at u >= u*) beside 14.3's table from the isolated takes, at the table's velocities. The yardstick
  is the spread between the table's three takes, computed in the same script. Pass: the median difference is no
  more than that spread plus 1 dB. Also report, without a threshold, what the full modal model leaves of each piece
  outside the attacks (single notes: -28.5 dB, 14.2).

**Step C: the table and the passages from the music.**
- Velocity curves: per key and partial, log power against velocity from all (strike, partial) pairs at u >= u*
  (medians in velocity bins of 10, interpolated; a bin with fewer than 3 takes its neighbours').
- Source strikes: those whose partials at u >= u* hold at least 90 % of the strike's power. A source's remaining
  partials take the bank prior's main pattern (`prior_amps`) at the curve's power.
- Attack residual of a source: the recording minus the whole modal model over 2 ms before to 150 ms after its
  note-on, windowed as in `grown_modal.cmd_fit`. A source needs a quiet attack: no other note-on in that window,
  and the other strikes' modelled power in it at least 15 dB under its own. This is not an isolated note: the
  other notes' modal parts are taken out, and what the model does not explain of them stays in.
- The soft pedal: strikes with the pedal under 0.02 form the main pool, those from half way down the soft pool,
  the rest are not sources; a note is rendered as `strike_soft` does. A key with fewer than 3 soft sources takes
  the ratio of its neighbours within two keys.
- A note: the source nearest in velocity (seeded choice among ties), scaled per partial to the curve
  (`strike_for`'s limits), its residual scaled by the residual's own curve.
- Report the coverage first: per key in the 12 excerpts, how many sources by velocity bin. Keys or bins without
  one are listed, and their notes take the nearest key's or bin's source (say which).
- Readings on the 12 excerpts, against 14.3's render from the isolated takes and against Pianoteq: the level over
  the 8 s and by second, and the floor between the peaks at 1-5 kHz over seconds 2-6 (14.6's reading: the median of
  the power spectrum, with its mean as the peaks; `scratch/grown_synth/soft_outlier.py`, `halves`, to be moved into
  the script). Pass: level within 1 dB of the isolated-take render in the median over the 12, and the floor within
  1.5 dB of Pianoteq's on the eight dense excerpts (the isolated-take render reads -0.6 to +0.3 dB).
- Then the first page (15.5). The owner's ear is the check; the readings only raise alarms.

**Step D: what MAESTRO has and Pianoteq's set has not, put on.** All of it at once; taken apart only if it fails.
- A hall: each piece convolved with a delta plus a tail from 5 ms on, octave-band noise carriers (the seven bands
  of `pianonn.room.HALL_BANDS`) with the T60s of 15.2 and one level for all bands that gives a
  direct-to-reverberant energy ratio of +3 dB. A second copy at 0 dB.
- Onset times: the fit is given every note-on moved by the delay law and a draw of 6 ms standard deviation (the
  larger measured value, for every key). The fit knows the law, as it will on MAESTRO, and not the draw.
- Tuning and gain: the fit starts from every key's frequencies scaled by a hidden offset per piece (within 3 cents)
  plus one per key (within 1 cent), and every piece's audio is scaled by a hidden gain (within 3 dB).
- What the fit adds: (1) per piece and key a frequency scale, by a search that maximises what that key's bands
  explain, the others held, two rounds; keys with fewer than 5 strikes in a piece take the piece's median. (2) A
  gain per piece, from the piece's partial powers against the pooled curves, alternated twice. (3) The hall: with
  the modal model m of a piece and the rest e = y - m outside the attacks, per band the level that makes the power
  of m through a unit tail explain e's power in 50 ms frames (a non-negative slope), and the T60 by a search within
  30 % of the engine's value.
- Onset: first measure what the scatter costs with nothing done about it. The amplitudes take up a time shift, and
  a source's residual is cut from the same strike, so a note replayed at its source's velocity is the recording
  itself over the first 150 ms; only the per-partial scaling lets a few ms of modal sound leak before the strike.
  Only if step B's criterion or the level of the first 150 ms by octave band (within 1 dB) fails: estimate each
  source's shift by moving its columns' start over -15 to +15 ms for the least error in that window, and report
  the estimate's error.
- Pass: with the recovered tuning, the modal model explains each piece within 0.5 dB of what it explains with the
  true frequencies; the gains within 0.5 dB; the hall's level within 2 dB and its T60s within 15 % on both copies;
  on the dry pieces a fitted tail at least 15 dB under the direct sound. The modes fitted to wet audio take up a
  part of the tail, so the level may read low: report that bias, and the level by second after releases of the
  render with its fitted hall against the wet original (within 1.5 dB).
- Then the second page (15.5).

**Step E: the modes themselves from the music. Open: not to be started without the owner's word.** Steps A-D take
Pianoteq's banks as given. MAESTRO has none, so before stage 2 each key's frequencies, decays, modes per partial
and damper rate have to come from the music. Nothing in the repository does this, and the choice of method needs
steps B-D's results. A first attempt to weigh then (mine): start from one mode per partial of the mined table
(`pianonn.music_analysis.key_partials`) and the engine's decays; per key and partial, take the stretches where step
A says the partial stands alone, subtract everything else's current model, and run section 9's search
(`esprit_modes`) on those stretches together; alternate over the keys. Known answer: Pianoteq's grown banks, and
14.3's page with this bank as one more version. Open with it: how many modes per partial a real key needs once the
hall is in the model (two leave -27 dB on a dry Pianoteq note, -12.7 dB on a MAESTRO one; section 11), and how
the strike prior is fitted without takes.

### 15.5 Stage 1's pages

- **Page 1 (after step C)**: the 12 excerpts, Pianoteq as the reference; under letters, the modal passages from
  the isolated takes (the version the owner knows) and the modal passages from the music. What it decides: whether
  fitting from music keeps what the owner liked.
- **Page 2 (after step D)**: the same excerpts with the hall at +3 dB as the reference; under letters, the
  from-music modal passages with the fitted hall, and the isolated-take passages with the true hall. What it
  decides: whether the fit survives the hall, the timing, the tuning and the gains together.

### 15.6 What each result changes

- Page 1 as good as the known version, page 2 close to its reference: go to step E, then stage 2.
- Page 1 worse: the from-music path is at fault with the modes given; steps A-C's readings say where (coverage,
  u*, the attack's selection), and MAESTRO waits.
- Page 1 good, page 2 not: one of step D's four is at fault; they are switched on one at a time.

### 15.7 Stages 2 and 3 (outlines)

**Stage 2: MAESTRO.** The same fit on the six pieces of 15.2 in `data/maestro24k`, left channel, the excerpts'
stretches held out, the six pooled with a tuning per piece and key and a gain per piece. Frequencies start from
`runs/measurements/mined_2018.json`. The floor per piece from the silence before its first note, as in section 11.
The damper's rate per key has to be fitted here (Pianoteq's came from its release set). The attack residual has no
known answer on a real piano: before trusting sources, measure how alike the residuals of a key's sources are at
one velocity; if they are not, the engine's attack parts are the fallback (`docs/tone_measures.md` 14).

**Stage 3: the page.** The 12 excerpts, the recording as the reference; under letters, the modal piano with its
hall and the existing engine on the same MIDI (`python -m pianonn.render ... --ckpt
runs/physics_revamp/round2/train/best.pt --year 2018`, left channel). Both carry a hall of the same form, so the
page compares the pianos. It is not even: the modal piano is fitted on the pieces it is judged on (less the
stretches heard), the engine never saw them. A win shows it can sound more real on pieces it was fitted to, not
that it carries to new ones. What the owner names as missing sets what is added next.

**Time.** No run of this size is logged. Step B's time on the shortest piece gives the first estimate.

### 15.8 Stage 1, steps A-C as built and run (2026-12-01)

Code: `pianonn/grown_ctx.py`, `scripts/grown_ctx.py` (`sep`, `truth`, `fit`, `ka1`, `ka2`, `table`, `play`, `page`),
`tests/test_grown_ctx.py` (16 tests). Runs in `runs/grown/ctx/A`, `B`, `C`, each with its log. The six pieces are
numbered by length, 0 (141 s, excerpt 3) to 5 (1464 s). Labels: run / mine.

**Where the spec left a choice, what I chose** (mine; all before the runs they affect, except where said):
- **The solver is exact in the time domain.** The spec named a per-band baseband solve and asked for a match to a
  brute-force time-domain solve to 1e-6; a band split cannot give that (the bands leak into each other). Built:
  conjugate gradients on the normal equations, the synthesis and its adjoint done block-wise (1024 samples; within a
  block a mode is geometric, so one real matrix product per key and piece of the note), preconditioned per strike by
  its own Gram matrix in closed form plus the prior. It matches the brute-force solve to under 1e-6 on the test
  passage (two keys, six strikes, a re-strike, a pedal, a held-out stretch, attack weights; both priors), and
  `strike_amps` on a single clean strike to 5 % of the largest amplitude. Columns are cut 80 dB down, on the block
  grid. The prior's eigenvalues are floored at -60 dB of the largest. Stopping: 200 iterations or a relative
  residual of 1e-4; on the known answer the errors stop moving after about 100 iterations (piece 0: the same at
  100 and 300).
- **u** (step A) is computed with the floor's weight and the held-out stretches at zero, without the attack
  profile: the closed-form Gram needs a weight that is constant between the notes' breakpoints.
- **"Stands 20 dB over the noise"**: the partial's power at the strike (sum |a|^2 / 2) over the noise's power in its
  band (4 R half / SR, the band of `strike_amps`).
- **The flat ridge**: variance 1 (full scale) per mode. After it failed, one more: the piece's mean power spread over
  one strike's modes.
- **u*** per bin of u 0.1 wide (on a 0.05 grid): over "u >= g" the threshold is 0 whatever happens at low u.
- **Known answer 1 without the attack residual.** I first rendered it with the residuals, as `render_note` plays a
  note. That is not the own class: the tables' amplitudes are extrapolated back from 48 ms or more after the strike
  (`strike_amps`), and the residual holds what the first milliseconds do instead. That run is kept as `ka1r`.
- **Wall time of step B** (run): 90 s on the shortest piece (1 s design, 3 s preconditioner, 200 iterations at
  0.4 s); 1.0, 6.3, 5.5, 11.6 and 16.5 min on the others (1.6-4.6 s per iteration).

**Step A** (run; `runs/grown/ctx/A/`; 0.5-14 min per piece). Over the six pieces (648 586 strike-partial pairs,
held-out strikes left out): u >= 0.9 for 36 %, >= 0.5 for 55 %, >= 0.05 for 81 %. Share at u >= 0.9 / >= 0.5:

| keys | partial 1 | 2 | 3-4 | 5-8 | 9+ |
|---|---|---|---|---|---|
| 21-44 | 0.36 / 0.54 | 0.12 / 0.19 | 0.14 / 0.25 | 0.17 / 0.30 | 0.41 / 0.62 |
| 45-68 | 0.24 / 0.38 | 0.12 / 0.20 | 0.11 / 0.21 | 0.20 / 0.37 | 0.47 / 0.68 |
| 69-92 | 0.11 / 0.20 | 0.09 / 0.17 | 0.19 / 0.37 | 0.53 / 0.75 | 0.74 / 0.91 |

- **The partials that carry a note's power are the least determined.** Partials 2-4 reach u 0.9 in 9-19 % of
  strikes. By piece: 80 % at u >= 0.9 on the sparse piece 1, 21 % on the dense pedalled piece 2.

**Step B, known answer 1** (run; `ka1.txt`; pieces 0 and 1 by our own renderer from the isolated-take tables, the
soft pedal as `strike_soft`, white noise at -54 dBFS; partials 20 dB over the noise, held-out strikes left out):

| u | n | median error (dB) | median abs | p90 abs |
|---|---|---|---|---|
| 0-0.1 | 2215 | -0.40 | 0.98 | 3.80 |
| 0.1-0.3 | 1616 | -0.35 | 0.71 | 2.83 |
| 0.5-0.7 | 485 | -0.19 | 0.59 | 2.29 |
| 0.9-1 | 2354 | -0.13 | 0.43 | 2.26 |

- **Fails, narrowly**: at u >= 0.9 the median is 0.43 dB (under 0.5) and the 90th percentile 2.26 dB (over 2).
  Piece 1 passes (0.18 / 0.72), piece 0 does not (0.57 / 2.51). The error is the noise's: 0.26 / 1.46 for
  partials 30 dB over it, 0.20 / 0.88 at 40 dB. Piece 0 is staccato (median hold 0.06 s), so a note has little
  time to show its amplitudes. The -0.1 to -0.4 dB is the prior pulling weak partials in.
- **u predicts little here**: the error at u under 0.1 is 0.98 dB. The prior was fitted on the same takes as the
  tables, so it splits unresolved partials nearly right. MAESTRO will not have that.
- **u* = 0.05** (the 0-0.1 bin's p90 is 3.80, every bin from 0.05 up under 3).
- **Without the bank's prior it fails outright**: the ridge at full scale reads +18 to +28 dB (close modes of one
  partial take large amplitudes that cancel), the ridge from the piece -2.6 to -3.8 dB. So MAESTRO needs a fitted
  strike prior (step E's open question).
- **With the attack residual in the render** (`ka1r.txt`, piece 0): 2.2 dB median error at every u and every level
  over the noise. The amplitudes the music shows are those that explain a note's first milliseconds; the tables'
  are extrapolated from later.

**Step B, known answer 2** (run; `ka2.txt`, `ka2_energy.txt`; Pianoteq's six pieces; main-pool strikes, u >= u*):
- **Fails**: the partial power from the music is +2.36 dB over the isolated-take table in the median (absolute
  2.70 dB, p90 7.4, where the table's takes differ by 0.52 dB); +3.4 dB in the bass, +1.9 in the middle, +0.5 in
  the treble.
- **Mostly the measure** (a diagnostic, not a changed criterion): sum |a|^2 counts close modes that cancel each
  other. A partial's energy over its first second instead differs by +0.26 dB in the median (absolute 1.01, p90
  3.8; the takes' spread 0.27); middle keys 0.73 dB absolute, the bass +0.97. So the fit gives the partials about
  the right sound but its modes within a partial a different, more cancelling pattern than the takes' fits.
- **What the full modal model leaves of each piece outside the attacks** (2 ms before to 150 ms after every
  note-on; 20-77 % of the samples): -15.4 to -20.6 dB (single notes, 14.2: -28.5).

**Step C** (run; `runs/grown/ctx/C/log.txt`; u* 0.05):
- **Coverage, first: the sources are too few.** 105 from 67 min of music (33 main, 72 soft pedal). Rejected:
  14 677 strikes for less than 90 % of their power at u >= u* (the low partials again), 11 363 for another note-on
  within the 152 ms, 3 351 for other notes within 15 dB, 2 406 with the soft pedal between 0.02 and 0.5. 56 of the
  72 keys the 12 excerpts play have no main source. 1174 of their 1765 notes took the fallback: a key without a
  source gets the prior's main pattern within each partial at the energy curve from the music, and the nearest
  key's source residual (mine, the spec's "nearest key's source" cannot carry one key's modes to another).
- **Readings, failed** (against 14.3's render from the isolated takes, which reads -0.6 to +0.3 dB between the
  peaks): the level is +1.85 dB in the median over the 12 (criterion 1 dB); the soft-pedal excerpts 2, 10 and 11
  are +7.8, +7.1 and +12.4 dB; between the peaks at 1-5 kHz +1.0 to +9.1 dB re Pianoteq on the dense excerpts
  (criterion 1.5 dB; +8 to +9 on excerpts 4, 7 and 8). The first run, before the fallback used the energy curves,
  had a curve extrapolated without bound (excerpt 9 at +303 dB); fixed, both runs are in the log.
- **Not the residuals** (a diagnostic, the attack residuals left out): the level +1.07 dB, the floor still +8.1 and
  +8.4 dB on excerpts 7 and 8, the soft-pedal excerpts still +3 to +12 dB. So the extra sound between the peaks
  comes with the modal amplitudes; the within-partial patterns of known answer 2 are the first candidate (mine,
  not traced).
- **Page 1 was not made public.** The readings fail grossly, and two thirds of the notes are fallbacks, so the page
  would not answer its question (whether fitting from music keeps what the owner liked). `page` builds it on
  request.

**What this changes** (mine; 15.6: "page 1 worse: steps A-C's readings say where"):
1. **The within-partial pattern** (first, it is in every from-music note): render single strikes from music fits
   beside the same key and velocity from the isolated takes and read the floor between the peaks; if the
   cancelling pairs are it, candidates are a tighter prior within a partial (the -60 dB eigenvalue floor is loose)
   or fitting each partial's sound rather than its modes.
2. **Coverage**: amplitudes and residuals need not come from the same strikes. Amplitudes from every strike that
   passes the share rule (and that rule on the energy rather than sum |a|^2), residuals only from quiet attacks.
   That changes the spec's step C, so it is the owner's call.
3. **The soft pedal**: the music's soft strikes are 72 of the 105 sources and their path reads +3 to +12 dB; to be
   read on its own once 1 is settled.

### 15.9 The review of 15.8 (2026-12-01, the session that wrote the spec)

Checked: the code read against 15.4, the three logs, the tests (16 pass), and two readings made again from the
saved fits, no refit (`runs/grown/ctx/B/review_ka1_energy.txt`, `review_ka2_by_u.txt`; scripts
`scratch/grown_ctx/review_*.py`). The build is sound: the solve is exact and tested against brute force, nothing was
tuned past the spec, the failures are reported as failures, and holding page 1 back was right. Two of 15.8's
conclusions do not hold, and most of what failed traces to the spec (mine), not to the fit.

**Step B holds once it is read on what the data fix** (run). A partial has a median of four close modes; the data
fix the sound they make together, not sum |a|^2 (15.8 found this for known answer 2 and did not carry it back).
Two energies of a partial's fitted modes: over the samples the strike sounded in the piece, and over a first
second undamped (what a note of another length needs).

| known answer 1, u >= 0.9, 20 dB over the noise (n 2354) | sum of abs a squared | energy 1 s | energy as sounded |
|---|---|---|---|
| bank prior: median abs error / p90 (dB) | 0.43 / 2.26 | 0.14 / 0.79 | 0.09 / 0.57 |
| flat prior (variance 1) | 18.0 / 35.7 | piece 0: 13.1 / 28.8; piece 1: 0.05 / 0.26 | 0.11 / 0.58 |

- **Known answer 1 passes 15.4's criterion (0.5 / 2 dB) on either energy**, and with the flat prior as well as
  with the bank's.
- **"Without the bank's prior it fails outright; MAESTRO needs a fitted strike prior" is withdrawn for a partial's
  sound.** What the flat prior leaves open is the split among a partial's modes, and that shows only where a
  strike sounded too briefly to fix it: piece 0 (median hold 0.06 s) reads +13 dB on the first second, piece 1
  (long notes, n 514) 0.05 dB. The flat-prior fit of piece 0 had also not converged (its sum |a|^2 error still
  falling: 30.0, 24.7, 22.8 dB at 50, 100, 150 iterations).
- **u does what it was built for once the prior does not hand over the answer.** Flat prior, energy as sounded, the
  90th percentile by bin of u: 7.3 dB (0-0.1), 3.5 (0.1-0.2), 2.1 (0.2-0.3), 1.1 (0.4-0.5), 0.6-0.9 from 0.55 up.
  **u\* = 0.15.** The 0.05 of 15.8 came from the bank's prior, which was fitted on the takes that made the truth:
  the spec defined u* on a test that assumed the hard part (mine).
- **Known answer 2 passes on the energy at every threshold** (Pianoteq's music against the isolated takes, energy
  over 1 s; the criterion is the takes' spread, 0.28 dB, plus 1 dB):

  | pairs let in | n | median (dB) | median abs | p90 |
  |---|---|---|---|---|
  | u >= 0.05 | 2935 | +0.26 | 1.01 | 3.82 |
  | u >= 0.05, sounding 0.3 s or more | 2590 | -0.27 | 0.81 | 2.37 |
  | u >= 0.9 | 1792 | +0.01 | 0.99 | 3.34 |
  | u >= 0.9, sounding 0.3 s or more | 1490 | -0.53 | 0.84 | 2.35 |
  | u < 0.05 only | 2423 | +0.79 | 1.63 | 6.57 |

  Raising u from 0.05 to 0.9 does not lower the 0.8-1.0 dB, so what is left is not separability. Not traced
  (candidates, mine: Pianoteq's own variation from strike to strike, the curve's velocity bins). The bass's +0.97 dB
  falls to +0.11 once strikes sounding under 0.3 s are left out. Strikes sounding 1 s or more read -0.5 to -0.7 dB,
  the treble -1.1 to -1.3: not traced.
- **The same by the sustain pedal at the strike** (run; `review_ka2_pedal.txt`; per pair against the table at its
  velocity, u >= 0.15, sounding 0.5 s or more): pedal up -0.33 dB in the median, 0.80 absolute (n 481); pedal down
  -0.44, 1.08 (n 14 407). The struck notes are not credited with more under the pedal; the scatter is a third
  larger. It does not show that the open strings' ringing was told apart: that has no columns in the fit, and how
  much of it Pianoteq makes here is not measured.
- **With the attack residual in the render** (`ka1r`, piece 0 only, u >= 0.9, n 1840): the energy as sounded reads
  -1.25 dB in the median. The fit explains a 60 ms note's whole sound; the table gives a part of it to its
  residual, so the table is not the truth for those samples. What follows (mine): a strike that sounds briefly
  cannot give the amplitudes of a long note. Not run on piece 1.

**Step C failed by the spec's source rule, and what it measured is the fallback** (read from `C/log.txt`; mine).
- The rejections in order: of 29 496 strikes in a pool, 14 677 fail the share rule; of the 14 819 left, 11 363 have
  another note-on within the 152 ms; of the 3 456 left, 3 351 have the other notes within 15 dB. The quiet-attack
  rule passes 0.7 % of what reaches it. A strike 15 dB over everything else for 150 ms is the isolated note under
  another name (rule 1), brought back by the spec.
- The share rule and the sources' scaling run on sum |a|^2, and u* was 0.05: both of the points above.
- 1174 of the 1765 notes are fallbacks (the prior's main pattern, another key's attack residual). So the floor's
  +1 to +9 dB and the levels describe those, and 15.8's "the extra sound comes with the modal amplitudes; the
  within-partial patterns of known answer 2 are the first candidate" is about amplitudes that mostly were not
  fitted. Not traced. Without the residuals excerpts 0, 3 and 4 read -1.4 to +1.0 dB, so not every note from this
  table raises the floor.
- 311 notes under the soft pedal were rendered with no soft ratio at all ("soft ratio 1" in the log).

**Left open in 15.8, not checked here.** The fits of pieces 2-5 ended on the 200-iteration cap at a relative
residual of 1.4e-3 to 3.5e-3 (the tolerance was 1e-4; piece 2's is not monotone); "the errors stop moving after
100 iterations" was shown on piece 0's own class only. What the model leaves outside the attacks (-15 to -21 dB,
single notes -28.5) is not broken down; it is also what leaks into an attack residual cut from one strike.

**What this changes** (mine; nothing built, to be weighed with the owner before step C is repeated):
- The half that carries over to MAESTRO holds on Pianoteq: every strike's partial energies from the music, within
  about 1 dB of the isolated takes, without a fitted prior. What failed is the recipe that turns fits into a note
  table (one source strike carrying both its amplitudes and its attack residual).
- Readings and rules on the energy, u* from the flat prior (0.15).
- Amplitude sources chosen by u and by how long the strike sounded, with no condition on the attack.
- The attack residual is a question of its own: one strike in music cannot give it while the other notes leave
  -15 to -21 dB. Candidates: the mean over many strikes of a key and velocity bin (needs the residuals to repeat,
  which Pianoteq's takes can show), or the engine's attack parts (15.7).

### 15.10 A lab reading of interaction on Pianoteq, and what the route after 15.9 rests on (2026-12-01)

**A reading that sees Pianoteq's interaction** (run; `runs/grown/ctx/lab/held_key.txt`, `held_key_modes.txt`; scripts
`scratch/grown_ctx/reason_held_key*.py`). No pedal. Key 1 is struck at velocity 1 and held, so its strings are open
and it makes almost no sound of its own (-130 dBFS); key 2 is struck at velocity 80 for 0.3 s. Read: the level
0.7-2.7 s after key 2's release, where the two notes rendered alone and summed are nearly silent.

| held, struck | the two alone, summed (dBFS) | the pair (3 random states) | pair over sum | pair re the struck note | with parameter 45 (Sympathetic Resonance) at 0: pair over sum |
|---|---|---|---|---|---|
| 45, 57 (octave above) | -95.3 | -61.4 -61.7 -61.9 | +33.6 dB | -30.9 dB | +0.2 dB |
| 45, 64 (twelfth above) | -104.0 | -68.3 -67.7 -68.3 | +35.9 | -37.3 | +2.0 |
| 46, 57 (no simple relation) | -95.4 | -89.9 -90.4 -90.3 | +5.3 | -59.4 | +1.3 |
| 57, 69 (octave above) | -92.2 | -65.4 -64.6 -64.5 | +27.3 | -29.8 | -1.0 |

- **The reading sees the known change**: +27 to +36 dB with the resonance on, within 2 dB of nothing with it off, and
  it follows the keys' relation. The random states agree within 0.5 dB. The level readings used before (14.3: a
  passage against the sum of its notes, 0.6 dB; unchanged with parameter 45 at 0) were blind to this: a ring 30 dB
  under the struck notes adds 0.004 dB to a passage's level.
- **Its size here**: one related open key rings 30-37 dB under the struck note, for seconds after it. With the
  pedal down more strings are open; not read. A lone staccato note's own tail is also 12 dB higher with the
  resonance on (-95.3 against -107.5 dBFS).
- **The ring is made of the open key's own modes** (the grown banks of step 3, free amplitudes, least squares over
  0.15-2.7 s after the release): projected on the held key's modes it leaves -19.3, -16.9 and -15.1 dB; on the
  struck key's -11.0, -13.4, -3.9; on the neighbouring key's -0.2, -0.1, -0.0. So for this case the bank needs no
  new resonators, only what a strike on one key puts into another's (n 3 pairs).

**What this does and does not carry** (mine; a /reason on the route discussed with the owner: one bank for the whole
instrument built on Pianoteq, moved to MAESTRO, the fit assigning sound to strikes, the synth grown for what rings,
a small network for the short rest):
- **Holds**: the lab half. Interaction can be read on Pianoteq, and the open strings' part fits the existing modes.
- **Does not follow**: that a model right on Pianoteq is a starting point on MAESTRO. What carries over is the
  form. Each key's modes and content are Pianoteq's, and 15.9's 1 dB had the modes given, exact timing and no hall.
  On MAESTRO's music the readings on file are a partial projection leaving -7.1 dB in the median (Pianoteq -10.3
  with the same tool; `pianoteq.md` 16) and the plain bank's 1.0 of 6.17 bits (section 11). Growing a bank from
  music was never done (section 10: the banks came from single notes).
- **The hall stands in the way of a waveform fit.** A hall of a few numbers per band matches the reverberant sound
  in power only, so its waveform stays in the leftover: about -5 dB of the signal at a direct-to-reverberant ratio
  of +3 dB, -10 dB at +10 dB (mine; the ratio is not measured). The leftover is what growth and a network would
  learn from.
- **The small network has no precedent here that worked**: the residual (-0.006 to -0.010), the network on the
  innovation (14.4: predicts well, plays badly; not retrained on clean takes), T3.
- **What would settle the middle**: one Pianoteq piano's model fitted to a differently set Pianoteq piano from its
  music alone, through one fixed hall response the fit does not see and with MAESTRO's timing scatter, checked
  against the second piano's single notes. Not built.

