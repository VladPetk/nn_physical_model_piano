# The likelihood route: a per-sample autoregressive player (2026-11-28)

The goal (owner, 2026-11-11): a real-time player, causal with 2-3 ms of lag, on a CPU, good by ear over the whole
playing range, MAESTRO's performances as the target. Target hardware (owner, 2026-11-28): "a typical laptop from the
last five years or so" - one core of it, not the owner's i7-14700K.

Why this route (docs/pianoteq.md 1-16 are the record): every objective tried so far either rewarded the wrong thing
(the energy score rewarded spread when off-centre, net1 §7; held-out notes got worse while it fell) or was a critic
that constrained only the tells it happened to use (gan1 §8: blind to level, pushed quieter; the published critics
§10 missed audible changes). The one objective not tried is the likelihood: a per-sample autoregressive model
trained by maximum likelihood minimises KL(data || model) directly, with no distance and no critic. A precedent
(read, arXiv 1810.12247, Wave2Midi2Wave): a MIDI-conditioned WaveNet trained by likelihood on MAESTRO was not
significantly different from the recordings in a pairwise test (20 s clips, 640 ratings, ~32 per pair: low power);
its causality was not reported, and it is far too large for a CPU.

The plan: **E0** measurements (this document), **E1** one strictly causal model of the size E0a allows, trained on
all MAESTRO years with a year label, judged by held-out likelihood and the owner's blind listening (the 12 bench
excerpts, long pedalled passages, bass notes); **E2** a large GPU teacher only if E1 fails (too small vs wrong
approach); **E3** shrinking (sparsity, int8, bunching; no parallel-flow distillation: it needed spectral distances;
no subscale: it needs future conditioning); **E4** the C++ streaming port, timed on a real laptop.

## 1. The model (pianonn/armodel.py, vst/ar/ArModel.h)

Stereo, 24 kHz, strictly causal, one step per sample:

- **frame** (every 120 samples = 5 ms, at the frame start): a frame GRU (F = 256) over performance features built
  from the events *before* the frame start sample (per key: down, last velocity, two time-since-onset traces
  (50 ms, 1 s); the three pedals; the year) -> input vectors for the two sample-rate GRUs;
- **events** (note-on with its velocity, note-off, pedal change) at sample s: an embedding added to both GRUs'
  inputs from sample s to the frame end, so every event reaches the output at its own sample (zero added lag); the
  next frame's features carry it, with its exact offset;
- **sample**: GRU_A (N units, 8x4 block-sparse recurrent matrix of density d) <- [x_{t-1} L, R, mu-law(L), mu-law(R)
  | frame | events]; GRU_B (NB = 32) <- [h_A | frame | events]; head L: a mixture of K = 10 discretized logistics
  (16-bit) from h_B; head R from [h_B, L, mu(L)] (R given L).

**The means** (added after E0e's overfit check, section 10): each sample's mean sits on a *computed* backward
predictor - exponentially weighted least squares over the past audio (32 taps, time constant 50 ms, refitted every
frame from the samples before it, poles pulled in by 0.999) - plus learned parts (a static 32-tap correction, per-sample
coefficient corrections from h_B, and the head's own offsets x 0.1); the raw x inputs are scaled x 16. Without the
predictor the network did not learn at all (the means need ~1e-4 absolute precision at MAESTRO's levels). The scales
come from the network (anchoring them on the predictor's running error made a loop through the model's own errors).

All times are integer sample indices: an event at sample s is in frame f's features iff s < 120 f, and in the event
path iff it falls inside frame f - what a real-time host gives (each event's offset in the buffer). An earlier draft
fed note-offs and pedals only through the frames: up to 5 ms of lag on damping, beyond the budget (the /reason pass
of 2026-11-28 caught it).

## 2. E0: what each measurement decides

| | question | decides |
|---|---|---|
| E0a | how large a network one laptop core runs in real time | E1's deployment size |
| E0b | how the training note-ons must be retimed, and the lag M that leaves | the MIDI E1 trains on; the lag |
| E0d | GPU training throughput at E0a's sizes | E1's schedule (not a gate) |
| E0e | the pipeline: causality, C++/PyTorch parity, an overfit check, a free-running render | whether E1 can start |

E0 cannot show whether a model of the budget size sounds right, nor whether it stays stable over minutes: E1 is the
first evidence for both. Dropped from the earlier draft: a backward-adaptive linear predictor's gain (E0c): LPCNet's
precedent is a *forward* predictor (coefficients from the current frame's features), so it said nothing about a
backward one, and no decision hung on it.

## 3. E0a: the CPU budget

**Target and stand-in.** One core of a typical 2020-25 laptop: the weakest common case is a Zen 2 / Zen 3 U-series
core (512 KB L2 per core, AVX2); Intel 11th-13th gen U/P (1.25-2 MB L2), Apple M1+ (NEON). So the kernels use AVX2 +
FMA only (int8 by `maddubs`/`madd`; no AVX-VNNI, no AVX-512), and the budget is stated machine-independently:
multiply-adds per sample, and the per-sample weight bytes against 512 KB (a per-sample model rereads every weight
each sample). Measured on this PC's E-core (Gracemont) as the stand-in, paced like an audio callback (one 64-sample
buffer per 2.67 ms, the core idles in between), MMCSS "Pro Audio" as DAWs do.

**Criterion** (mine): per-sample weights <= 512 KB and the 99.9th percentile of a 64-sample buffer's compute <= half
its period (1.33 ms) on the E-core. The 2x margin is for what a laptop adds (lower sustained clocks: a Tiger Lake U
at a sustained 2 GHz is ~0.6x this E-core by my estimate; battery modes; other plugins). Why not the idle E-core
alone: a cluster of four E-cores shares 4 MB of L2, which one thread uses; a 1-4 MB network would pass here and run
from L3 on a Zen laptop (the /reason pass). Above 512 KB only an estimate from the L3-bound sizes here.

**Built.** `vst/ar/ArKernels.h` (block-sparse 8x4 products fp32 / int8, rational tanh), `vst/ar/ArModel.h` (the
step), `vst/tools/ar_bench.cpp` (`--check` kernels vs plain C++, `--bw` read bandwidth, `--profile` per component,
paced runs per condition), `scripts/e0a_cpu_budget.py` (the sweep, `runs/likelihood/e0a_cpu/`).

**Found while building** (read, measured):
- Registering with MMCSS moved the thread to a P-core whatever its affinity (a probe: pinned to E-core lp 27, after
  `AvSetMmThreadCharacteristics` it ran on lp 11 at P-core speed). The first E-core numbers were P-core numbers;
  the bench now pins after registering and records the core every buffer (`off_core`). It also says a DAW's audio
  thread on a hybrid Intel laptop probably runs on a P-core (not checked on a laptop).
- A scalar `lround` in the activation quantizer cost more than the int8 product; vectorised.
- E-core vs P-core on the int8 step: 2.6x (9.0 vs 3.4 us per sample at N = 512, d = 0.1); the E-core's int8 product
  runs at ~28 GMAC/s against a measured register-only ceiling of ~32 (1.0 maddubs+madd pairs per ns): near its
  roofline.

(Results: section 7.)

## 4. E0b: onset timing

MAESTRO's sound starts ~7 ms after the MIDI note-on at middle C and earlier in the treble (N0, `losses.py:247`, 382
notes). Trained on the raw MIDI, a strictly causal model would learn that lag, or (where the sound leads the MIDI)
sound with no cue. A sampled likelihood model reproduces uncued events at their training rate, so these would become
attacks the player starts by itself (my reasoning, not tested). So the training note-ons are retimed by a law, minus
a margin M; M is the delay the model learns, i.e. lag.

**The measure** (`pianonn/onset_timing.py`, tests `tests/test_onset_timing.py`): per isolated note (no other
note-on 120 ms before to 40 ms after) the *first rise*: the first time the note's band (causal high-pass at
max(500 Hz, 1.5 f0), both channels' power summed, trailing 1 ms average) holds >= 3 dB over its background (the
median 100-50 ms before the note-on) for 3 ms. Causal filtering and a trailing average cannot move sound earlier than
it starts (a zero-phase or centred one would); N0's threshold (10 % of the rise over a background measured from the
rise) is not used. Only notes whose band peak is >= 20 dB over the background count. Checks: synthetic notes A0-G7
with a known onset (found 0-1.5 ms after it, never before), a moved onset, an early burst; on the music, the same
test in a window with no note (false alarms) and a burst 15 dB under the peak injected 5 ms before the measured rise
(found within 0.5 ms).

**Then** a median regression of the first rise on pitch and velocity (the law) on half the pieces, and on the other
half the margin M that leaves 10 / 5 / 1 % of the notes sounding before the retimed note-on
(`scripts/e0b_onset_timing.py`, `runs/likelihood/e0b_onset/`). Thresholds (20 dB, 3 dB, 3 ms, 5 %) are mine.

(Results: section 8.)

## 5. E0e: pipeline checks (tests/test_armodel.py)

- features: an event at the first sample of a frame is not in that frame's features and is held through it;
- causality: changing the audio, an event, or the frames after t* leaves every output before t* unchanged (exact);
- the 16-bit discretized logistic mixture sums to one over the grid;
- the order-32 linear-prediction baseline (least squares on each 0.2 s block itself, coefficients free: an oracle)
  gives white noise's entropy (7.09 vs 7.08 bits);
- parity: the C++ step (`vst/tools/ar_parity`) against PyTorch on the same weights, fp32 and int8;
- overfit (`scripts/e0de_train_check.py overfit`): teacher-forced NLL on one 30 s passage below that oracle LP
  baseline; then a free-running render by the C++ step, which counts only if it passes (a correct pipeline can drift).

## 6. E0d: GPU throughput

`scripts/e0de_train_check.py throughput`: teacher-forced training steps (cuDNN GRUs, fp16 autocast) per size ->
samples per second -> hours per pass over 2018 (22.9 h) and all years (199 h). It schedules E1; it cannot say how
much training is enough (no target to compare with), so E1 runs until its held-out likelihood flattens, capped at
two nights.

## 7. E0a results (2026-11-28)

The sweep (`runs/likelihood/e0a_cpu/table.md`; 20 s paced per run; 42 configurations x 3 conditions) and the
candidates near the criterion again for 60 s with nothing else running and the final step (`e0a_cpu_confirm/`;
frame input 368 features; a few sweep rows had overlapped builds and the GPU test, visible as single max spikes).
64-sample buffers at 24 kHz (period 2667 us), times per buffer; E-core = Gracemont lp 27 under MMCSS, pinned:

| int8 | weights/sample | MAC/sample | E p50 | E p99.9 | E, busy cluster p99.9 | passes (<= 1333 us) |
|---|---|---|---|---|---|---|
| N 384, d 0.1 | 185 KB | 106 k | 615 | 900 | 1105 | yes |
| N 384, d 0.25 | 256 KB | 170 k | 876 | 1108 | 1270 | yes |
| N 512, d 0.1 | 251 KB | 154 k | 837 | 1049 | 1343 | yes |
| N 640, d 0.1 | 327 KB | 212 k | 1042 | 1288 | 1564 | yes |
| N 512, d 0.25 | 379 KB | 271 k | 1068 | 1336 | 1577 | at the limit |
| N 768, d 0.1 | 413 KB | 279 k | 1226 | 1490 | 1851 | no |
| N 640, d 0.25 | 529 KB | 396 k | 1303 | 1662 | 1987 | no |

- **Compute binds, not the cache.** Every configuration that met the time limit also fitted 512 KB; the 512 KB rule
  removed none of them. On the E-core, int8 costs ~6.2 us per sample of fixed work (frame step, GRU_B, heads,
  activations) plus ~30.7 GMAC/s (a fit over 19 configurations), so the budget is **~210-270 k multiply-adds per
  sample in int8** (~1.5 us per buffer of 64 at the margin). fp32 runs at ~11 GMAC/s: about 2.8x fewer MACs for the
  same time, so int8 is the deployment precision; parity int8 vs fp32 ~1 % of the head params (section 10).
- Busy neighbours (three E-cores of the cluster streaming memory) add 15-25 % to the 99.9th percentile; still under
  the period, inside the 2x margin.
- One P-core runs the same steps 2.6-3x faster (e.g. N 512 d 0.25: 5.2 vs 15.0 us per sample): the reference, not
  the target.
- Bandwidth: one E-core reads ~100 GB/s up to 3 MB, the P-core ~225 GB/s up to 1.5 MB (`--bw`).
- Headroom not taken: the fixed 6 us (GRU_B's dense 96 x N product, the activations' 1.6 us at N 512) could shrink
  with NB 16 (LPCNet's) or a sparse GRU_B input; worth up to ~20 % of the budget, not needed to size E1.
- For scale: ~210 k MAC per sample is ~14x fewer than WaveRNN-896 (~3 M dense weights, the size that matched WaveNet
  in its paper) and a few times LPCNet's. Whether that size sounds right is E1's question; E0 cannot answer it.

**E1's deployment size** (before the backward predictor of section 10 was added): N 640 at density 0.1 int8
(212 k MAC, 327 KB, p99.9 1288 us), or N 512 at 0.1-0.2; with the predictor, N 512 at 0.1 (section 10, 11).
Trained dense and pruned to the 8x4 block mask during training (LPCNet's schedule), the C++ step as the renderer.

## 8. E0b results (2026-11-28)

`runs/likelihood/e0b_onset/` (`summary.json`, `notes.jsonl`). All 93 pieces of 2018: 873 158 notes, 123 966 isolated,
**2 066 clean** (band peak >= 20 dB over the background, first rise found): 0.24 % of all notes. Checks on the
music: false alarms 1.8 % (25 682 windows with no note), injected bursts found within 0.5 ms in 96.8 % (n 501).

- **The law of the first rise**: 1.6 - 0.084 (pitch - 60) - 0.048 (velocity - 64) ms (median regression; the two
  halves agree to 0.01 ms in a). At middle C the sound starts ~1.6 ms after the note-on, not 7 ms: N0 (behind
  `losses.ONSET_DELAY_MS`) fires a median 3.4 ms after the first rise (n 2 061; 5-95 %: -0.4 .. 10.3 ms), being a
  10 %-of-the-rise threshold. Median first rise by octave: +6.0 ms (A0-B1) .. -2.5 ms (C7-C8).
- **The scatter**: residual quantiles 5/25/50/75/95 % = -7.0 / -2.6 / 0.1 / 3.1 / 7.3 ms (sd from the IQR 4.2 ms).
  Within pieces: IQR -2.6 .. +2.8 ms; piece medians vary by only 1.1 ms (sd, 65 pieces). It is not the detector
  (one-sided, <= 1.5 ms on synthetic notes) and not per-piece offsets; it agrees with the literature's Disklavier
  MIDI-vs-acoustic sd of 3.8 ms. By pitch and velocity bin the 5 % tail stays at -6.1 .. -6.9 ms in the middle
  octaves and every velocity bin with n > 20: a pitch-velocity law cannot absorb it.
- **The margin** (held-out halves; share of notes sounding before the retimed note-on = MIDI + law - M):

| M (ms) | 0 | 1 | 2 | 3 | 4 | 5 | 7 | 10 |
|---|---|---|---|---|---|---|---|---|
| early share | 50 % | 40 % | 31 % | 22 % | 15 % | 10 % | 4.9 % | 2.5 % |

  M for 5 % is 6.9-7.2 ms (the two halves), for 1 % 24-29 ms (a tail of finger noise, other sounds and false alarms).

**What it means** (/reason, 2026-11-28): MAESTRO's note-ons fix when a note starts sounding only to ~4 ms, so no
pitch-velocity retiming gives both a lag inside the 2-3 ms budget and few uncued onsets. Options:
(a) M ~ 7 ms: few uncued onsets, lag beyond the budget; (b) M ~ 2 ms: inside the budget, ~30 % of training notes
start sounding before their cue - whether a sampled model then starts attacks by itself (my reasoning, untested) is
measurable in E1 (generate over sparse passages and silence, count onsets without a note-on, listen); (c) per-note
alignment by the trained model (each note's shift chosen to maximise its likelihood, as forced alignment in speech):
works where the clean measure cannot (it covers 0.24 % of notes), may be ambiguous inside chords, needs a trained
model first; (d) exact cue timing from Pianoteq renders (0.3 ms) for the onsets, at the price of a second source.
Recommended: E1 on the first-rise law at M ~ 2 ms with the uncued-onset check; (c) if that check fails. The trade-off
between lag and uncued onsets is the owner's. **Decided (owner, 2026-11-28): M = 2 ms, with the uncued-onset check.**

## 9. E0d results

`runs/likelihood/e0d_gpu/throughput.jsonl`, 0.5 s crops, fp16 autocast, cuDNN GRUs. A step takes 0.46-0.67 s
whatever N and batch (the GRUs step through 12 000 samples one by one: latency-bound), so throughput grows with
batch until memory:

| N | batch | samples/s | audio h per h | one pass over 2018 (22.9 h) | over all years (199 h) | memory |
|---|---|---|---|---|---|---|
| 384 | 32 | 664 k | 27.7 | 0.83 h | 7.2 h | 8.0 GB |
| 512 | 32 | 577 k | 24.1 | 0.95 h | 8.3 h | 9.3 GB |
| 768 | 32 | 622 k | 25.9 | 0.88 h | 7.7 h | 12.1 GB |
| 1024 | 16 | 297 k | 12.4 | 1.85 h | 16.1 h | 7.5 GB (batch 32: out of memory) |

At N 640 a night (~10 h) is ~1.3 passes over all years. Memory goes mostly to the dense event and frame inputs
([B, T, 180] and [B, T, 256] in fp32 before the GRUs cast them); halving that would allow batch 64 and ~2x the
throughput, if E1 needs it.

## 10. E0e results (2026-11-28)

**Pipeline tests** (`tests/test_armodel.py`, 15; `tests/test_onset_timing.py`, 9; the whole suite 186): pass. Parity C++ vs PyTorch over
2 400 samples on random weights, the final head (below): fp32 max error 1.4e-4 of the params' range (median 2e-5
absolute), int8 0.7-0.9 % (median 1.3e-3 absolute).

**The overfit check failed first, and caught a design fault.** `runs/likelihood/e0e_overfit/`: N 640 d 0.1, 30 s of
`Chamber2 ... AUDIO_09_R3_2018_wav--1` from 60 s (1 750 events), 25 min: the passage NLL sat at **12.65 bits per
sample from step 200 to step 2 688**, against the oracle order-32 linear predictor's 6.03 / 6.01 (L / R); its
free-running render matched the passage's level to 0.01 dB - it had learned the distribution of sample values and
nothing that predicts the next one. Isolated on a synthetic 440 Hz sine with no MIDI (`scratch/e0e/`): the loss alone
fits a known logistic to 10.417 bits against 10.403 expected (the loss is right); the network did not use its
history (L stayed at the marginal, 12.35 bits) and learned R = L, given exactly as an input, only slowly. Cause (mine,
from those runs): the means are absolute amplitudes needing ~1e-4 precision at MAESTRO's levels (rms ~0.05),
below the weight noise of Adam's steps, through two GRUs and an MLP fed a signal ~20x smaller than the other
inputs. Fix, tested on the sine (300 steps, L / R bits): baseline 12.35 / 9.96; lower learning rate 12.38 / 10.19;
inputs x16 12.35 / 10.76; a learned order-32 linear prediction added to the means 9.92 / 10.81; that plus inputs
x16 and the network's means x0.1 7.60 / 6.24 (oracle 7.13). On the passage the static prediction cannot follow the
music, so the coefficients are made **adaptive**: per sample, linear maps from h_B (zero-initialised) move the 32
coefficients (L from its own past; R from its own past and L now), so a coefficient's error costs in proportion to
the signal - relative, not absolute, precision. LPCNet's principle with learned coefficients; ~2 k MACs per sample
(1 % of the budget). On the passage, 10 min: 12.1 -> 7.9 bits and falling at learning rate 2e-4 (1e-3 reached 8.4
then rose). `ARCH` in `scripts/e0de_train_check.py`; the C++ step has it (`Config::lp`, `lp_adapt`), parity above.

**Then a computed predictor under the means.** The learned coefficients reached 7.24 bits after 40 min
(`e0e_overfit2/`), still falling ~0.2 bits per 10 min, worse than a plain causal least-squares predictor on the
previous 0.2 s block (6.51 / 6.59). Measured on the passage (`scratch/e0e/bwlp*.py`): least squares refitted every
5 ms over a half-Hann 0.2 s past 6.06 / 6.04; the autocorrelation method (stable by construction) 6.7-7.0; an
exponentially weighted least squares (time constant 50 ms; recursive, ~1 k MAC per sample and channel), poles
pulled in by gamma 0.999: **6.03 / 6.00 - the oracle's bits, causally**, 0 % unstable frames on the real audio (0.4 %
at gamma 1). On three more pieces (2004, 2017 x2) within 0.01-0.11 bits of the oracle (4.74 / 4.50 vs 4.72 / 4.49;
6.44 / 6.36 vs 6.37 / 6.32; 6.85 / 6.74 vs 6.74 / 6.65). This reverses dropping E0c: the backward predictor is
measured on MAESTRO, not argued from LPCNet. `pianonn/armodel.py backward_lp` / `base_inputs`, `ArModel::bw_update`
(double precision, Cholesky); the means are its prediction + the learned parts; a known-answer test (an AR(2)
resonance: coefficients within 0.005, residual rms within 1 %) and C++/PyTorch parity on it.

**The overfit check, with the predictor** (`e0e_overfit3`-`5`; pass = the network beats the predictor it sits on):
- run 3 (heads' offsets random at the start): 6.07 bits on 0.5-2 s crops, worse than the predictor alone (6.01);
  its whole-passage figure (7.5) was an artefact - the predictor's cold start in the first second (50.7 bits there)
  was scored; the evaluation now skips the first 0.3 s, as the predictor's own figure does;
- run 4 (offsets zero at the start, scales also anchored on the predictor's running error): **5.93 vs 6.01 - pass**,
  more at onsets (0-50 ms after a note-on, 49 % of this dense passage: 6.08 vs 6.21) than elsewhere (5.78 vs 5.82);
- run 5 (scales from the network, not anchored): 5.94 vs 6.01, pass (onsets 6.10 vs 6.21).
- C++ teacher-forced on run 4's model: 5.954 / 5.906 bits (PyTorch 5.93); **int8 costs 0.001 bits**; the C++ step
  ran 30 s of audio in 3.7-4.5 s (int8, not pinned).

**Free running fails** (the C++ step sampling the passage from its MIDI; `samples/likelihood/e0e_overfit*/`, local):
every model blows up to clipping - run 3 at -7.6 dB rms, run 4 at -1 dB, run 5 at -0.5 dB, the network without the
predictor (run 2) at -2.5 dB from the first 10 ms, against the passage's -26.4 dB. Diagnosis:
- the scale anchor is a loop through the model's own errors (the fitted mixture's spread is 3.1x / 2.0x the running
  error, L / R, from wide components kept for onsets; the actual error is 0.34x / 0.54x that spread); but removing it
  (run 5) did not stop the blow-up, so it is not the cause alone;
- the predictor alone in a closed loop driven by noise at the real residual's level is stable (10 s; largest root
  0.97-0.99, no clipping);
- switching parts of run 5's means off in the free run: nothing off -> clips from 1 s (82 % clipped); the per-sample
  coefficient corrections off -> -36 .. -52 dB, no blow-up; those and the static ones off -> clips at 20 s; the
  network's mean corrections off -> clips from 2 s; all learned mean parts off -> stable at -60 .. -67 dB, i.e.
  almost silent (a switched-off model, not the trained one: it does not show the trained model cannot make attacks);
- run 2's model is at full scale from its first samples: the training crops' first 0.1 s (zero state) are never
  scored, so nothing taught the model to start from a zero state - which a plugin does at start-up.

So the learned per-sample coefficient corrections are the main source of the instability, the other learned mean
parts contribute, and these are overfit models (30 s, 25-40 min): a model trained on 199 h may behave better on its
own outputs; whether it does is not known.

**E0a with the final head** (`runs/likelihood/e0a_cpu_final/`, 60 s paced, nothing else running): the backward
predictor adds ~0.85 us per sample on the E-core (its update is scalar double-precision code, not yet vectorised;
the adaptive coefficients 0.2 us). N 512 d 0.1 int8: p99.9 1234 us (busy cluster 1454): **passes**; N 640 d 0.1:
1420 us: no longer passes until the predictor's update is vectorised.

## 11. What E0 establishes (2026-11-28; /reason)

- **Size**: GRU_A 512 at 10 % block density, int8, with the backward predictor (~155 k MAC per sample + the
  predictor), p99.9 1.23 ms of a 2.67 ms buffer on the E-core stand-in; 640 once the predictor is vectorised.
- **Onsets**: the owner's call between lag and sound before its cue (section 8): ~2 ms of lag leaves ~31 % of
  training notes sounding before their retimed note-on, ~7 ms leaves 5 %; per-note alignment by the model (option c)
  is the way to have both, after a first model exists.
- **Schedule**: ~0.6 M samples/s; one pass over all years ~8 h; a night is ~1.3 passes.
- **Pipeline**: causal, C++ = PyTorch, int8 free of cost in bits; the network learns on top of the computed predictor
  (teacher forced), most at onsets.
- **Not ready**: free running. Before E1's night, one short check (overfit + free run, ~30 min) with a revised head:
  no per-sample coefficient corrections, the network's mean corrections bounded, the warm-up scored from a zero state,
  and noise on the teacher-forced inputs so the model meets its own errors in training (LPCNet's remedy, recalled,
  not re-read). Each outcome changes E1: stable -> E1 with that head; still blowing up -> exposure-bias training first.

## 12. The revised head, checked (2026-11-28)

`runs/likelihood/e0e_overfit6/` (`samples/likelihood/e0e_overfit6/`, local): GRU_A 512 d 0.1 (the budget size), no
learned coefficient corrections (`lp_order 0`), the computed predictor under the means, the network's mean offsets
bounded to +-3 of each component's own scale (`mu_rel`, `mu_bound 3`), log scales from the network, the crops' start
from a zero state scored (`--warm 0`), noise of 1x the predictor's running error on the network's x inputs in
training (`x_noise 1`); 25 min. C++ and PyTorch agree (parity tests 17, the new path included).

- Teacher forced: 5.944 bits vs the predictor's 6.013 - pass; onsets 6.11 vs 6.21, elsewhere 5.79 vs 5.82; C++
  5.960 / 5.927, int8 the same to 0.001.
- Free running (two seeds, fp32 and int8): no longer stuck at clipping, but **15-30 dB too quiet** most of the time
  (-40 .. -60 dB in 0.1 s windows against the passage's -24 .. -29 dB) **with bursts to clipping** (0.3-0.5 % of the
  samples; one seed at -6 dB around 1 s); overall rms -15 .. -19 dB, dominated by the bursts.

So the bounded head removed the runaway but the free-running check still fails, now as a level that does not follow
the music (quiet, no attacks the size of the real ones) plus intermittent bursts. These are still models overfit on
30 s for 25 min; what E1's training on 199 h does to this is not known. Open for the owner (with section 8's onset
lag): whether E1 runs with this head and the listening test decides, or the closed loop is worked on first (e.g. the
cause of the bursts; why the sampled excitation stays small at note-ons).

## 13. Why free running does not follow the music, and noise injection (2026-11-28)

**Two faults, measured** (overfit 6's model free-running through the C++ step; `scratch/e1fix/`; level per 0.1 s
window against the real passage, two seeds):

| predictor in the free run | window level re real p10 / p50 / p90 (dB) | clipped |
|---|---|---|
| gamma 0.999 (as trained) | -31 .. -35 / -23 / +12 .. +14 | 0.26-0.36 % |
| gamma 1, poles capped at radius 0.9999 | -21 .. -29 / -1 .. +2 / +20 .. +22 | 0.7-2.1 % |
| gamma 1, capped at 0.99999 | -23 .. -27 / +1 / +21 .. +23 | 1.9-4.3 % |
| gamma 1, no cap | -12 .. +11 / +22 / +27 .. +28 | 8-13 % |

- **The pole shrink damps.** gamma 0.999 scales the k-th coefficient by 0.999^k, i.e. every pole by 0.999 per sample
  (-1 dB per frame); teacher forced that costs 0.0001 bits (the next sample is predicted from the true past), but in
  a closed loop the refit on the damped output compounds it: the median window sits 23 dB under the real.
- **Nothing anchors the level.** Without the shrink the median is right but the level wanders +-20 dB. The predictor
  alone in a closed loop on its own output, driven by the passage's *exact* innovation (x minus its teacher-forced
  prediction), does not reproduce the passage: rounding differences grow 0.4-0.5 dB per frame (the refit couples
  the coefficients to the output, and an error in a coefficient costs in proportion to the signal, ~37 dB above the
  innovation) and its level wanders -10 / +1.5 / +12.5 dB (p10 / p50 / p90; gamma 1, cap 0.9999). So the backward
  predictor has no level anchor of its own; teacher forcing never shows the network a drifted past, so it has not
  learned to pull one back (its gain over the predictor is 0.04-0.2 bits everywhere, and the trained model wanders
  more than the predictor alone).
- **The bursts are not tail samples**: the largest innovation in the four frames before a burst is a median 3.6-3.9x
  its running rms, the normal maximum of ~480 logistic samples (LPCNet's threshold on low probabilities, Eq. 7 of
  arXiv 1810.11846, would not touch them). Only 26-30 % of the bursts of the gamma-0.999 model follow a frame with a
  pole outside the unit circle; with the cap, which excludes those, there are more bursts, not fewer.

**The cap** (`armodel.stable_rows` / `cap_rows`, `ArModel.h stable_at` / `cap_radius`, the same arithmetic): after
every refit the step-down (Schur-Cohn) test at radius rho; if it fails, every pole is pulled in by the largest s that
passes (a grid search, 4 rounds of 16). It touches 0.45 % of the frames of real audio, and costs 0.0001 bits
(predictor alone 6.0267 / 6.0012 vs 6.0266 / 6.0010 bits L / R with the shrink). Exported in the weights (`ARM3`:
gamma, rho); C++ / PyTorch parity on it (a test whose cap at 0.95 touches 6 of 9 frames).

**Noise injection** (the next check, /reason 2026-11-28): LPCNet computes its prediction from a noisy past and trains
on the clean target (arXiv 1810.11846 Fig. 2: "P(z) is applied to the noisy, quantized input. The excitation is
computed as the difference between the clean, unquantized input and the prediction"); FFTNet's noise injection
removed the clicks of drift (its Sec. 2.3.3). Here: the past feeding *both* the backward predictor and the network is
the audio plus noise of k x the clean predictor's running error rms (k ~ U[0, 2] per crop), the target the clean
audio, so the network meets perturbed pasts and is scored on pulling them back. Neither paper has a backward-fitted
predictor: whether it gives a level anchor here is what the check measures. A risk (mine): least squares on a noisy
past shrinks the fit where the signal is weak, so the network may learn a boost with no counterpart in free running
(a median above 0 dB would show it). The predictor on noisy crops runs vectorised over the frames
(`armodel.backward_lp_batch`, numpy or torch; equal to the per-frame loop to 5e-12; 0.04 s per 0.8 s stereo crop).

**Judged** by free-running readings during training (every 200 steps, the C++ step int8 on the whole passage):
pass = median window within +-3 dB, p10 / p90 within +-6 dB, clipping < 0.01 % (thresholds mine), twice in a row;
a settled fail = three readings outside while the bits gain < 0.01 over 400 steps. The passage is the most
favourable case for the model: a fail says E1 should not run with this design; a pass makes E1 the next evidence.

**Result: overfit 7** (`runs/likelihood/e0e_overfit7/`; overfit 6's settings, 0.5 s crops, batch 16, gamma 1, cap
0.9999, noise k ~ U[0, 2]; stopped by the rule at step 800, 8.7 min): free readings -20 / -15 / -9 dB (step 200) ..
-23 / -17 / -12 dB (step 800), no clipping at any reading; clean teacher-forced bits 6.55-6.73 against the predictor's
6.01. It did not learn: its offsets (1.6e-5 rms) and mixture scale (6.7e-4) are the same whatever the noise of the
past (k = 0, 0.5, 1, 2; `scratch/e1fix/shrink2.py`), so its free run is the predictor driven by white noise. With
k up to 2 the target's offset from the noisy prediction is 1.0-2.1e-3 rms against 5.3e-4 on a clean past: noise
swamped what the network could learn. (A first launch at 1 s crops, not overfit 6's 0.5 s, gave the same first
reading: -21 / -15 / -8 dB.)

**What the free run needs** (`scratch/e1fix/tau_loop.py`; the predictor alone in a closed loop, gamma 1, cap 0.9999):

| tau | predictor bits | exact innovation: p10 / p50 / p90 (dB) | white innovation at its rms: p10 / p50 / p90 |
|---|---|---|---|
| 50 ms | 6.03 | -3 / +6 / +16 | -30 / -24 / -16 |
| 100 ms | 6.09 | -8 / 0 / +12 | -34 / -26 / -18 |
| 200 ms | 6.19 | -5 / +3 / +17 | -37 / -33 / -28 |
| 500 ms | 6.34 | -2 / +4 / +15 | -32 / -25 / -17 |

Driven by white noise at the right level, the loop sits 23-33 dB under the real passage whatever tau: the fit on a
white-driven output finds no resonance to sustain. The tones of the real passage are carried by the *coherent* part
of the innovation (the predictor's fit forgets within tau, and the innovation keeps re-injecting the partials in
phase). So with this predictor, the level and the tone in free running exist only if the network generates that
coherent part, phase-locked to its own past; the likelihood barely rewards it (overfit 6: 0.04-0.2 bits over the
predictor; its offsets 9e-5 rms against an innovation of 5e-4), and a longer tau does not remove the wander.
Whether the overfit passage is the most favourable case for free running, as this section's check assumed, is not
established either way: a model fitted to the passage may carry innovation tied to the passage's own trajectory
(which wanders off it, as the exact-innovation loop does), and a mixture-weighted scale under the innovation's rms
does not show that (overfit 6's gain is 0.07 bits, far under the ~1.4 bits a calibrated scale that small would give).

## 14. A literature-grounded approach (proposed 2026-11-29; /reason; not built)

docs/literature_ar.md is the evidence. The proposal follows LPCNet (the published design closest to our budget:
71.6 k MAC per sample, int8 on 4.5 % of an i7 core, also run at 24 kHz by Bunched LPCNet) and the usual TTS split
into an acoustic model and a vocoder, both trained by likelihood. What is ours, not the papers', is marked.

**Stage 2, the vocoder** (per sample, the real-time part):
- conditioning per 5 ms frame: per-channel log band energies of the audio (~20 bands over 0-12 kHz; *ours*, standing
  in for LPCNet's Bark cepstrum, which needs a pitch our polyphony does not have) plus the MIDI frame features we
  have now; a causal frame network (LPCNet's looks 20 ms ahead: we cannot); the sample-accurate event path kept;
- a **forward** linear predictor per channel and frame, computed from the band energies (PSD -> autocorrelation ->
  Levinson; stable by construction), never from the output;
- the sample network predicts the **excitation** e_t = s_t - p_t on pre-emphasised audio (1 - 0.85 z^-1): a 256-way
  mu-law softmax, inputs s_{t-1}, p_t, e_{t-1} as mu-law values with learned embeddings, GRU_A 512 at 10 % blocks,
  GRU_B 16-32, LPCNet's dual FC; R given L as now (*ours*: LPCNet is mono);
- training: teacher forced on the true features, LPCNet's noise injection (mu-law domain, prediction from the noisy
  past, clean target), the RNN state carried from a previous crop, 100k+ updates;
- sampling: LPCNet's threshold on low probabilities (T = 0.002), sharpening only if a reading asks for it.
- cost (my estimate from LPCNet's formula): 3 d N_A^2 + 3 N_B (N_A + N_B) + 2 N_B Q ~ 79 k + 25 k + 8 k per channel
  path, ~0.12-0.15 M MAC per sample with stereo: inside E0a's budget.

**Stage 1, the acoustic model** (per frame, cheap): MIDI -> the band energies, causal, trained by likelihood of the
features (a Laplace / Gaussian per band). The vocoder is later fine-tuned on stage 1's *predicted* features (Tacotron
2's ground-truth-aligned training; recalled, not read), which also removes the mismatch at onsets inside a frame
(true features of a frame see its onsets; a causal stage 1 cannot).

Why it should not fail as section 13 did: the predictor never sees the output, so there is no closed loop through
coefficients; the level is given every frame by the features (dense conditioning, as every published system that
controls level); the output is discrete with embedded inputs, the form that trains at small size in the literature.
Whether a 512-unit sparse GRU can generate a piano's sustained partials as the excitation is not known: the tests
below are ordered so that this is answered before anything is built on it.

**Tests, in order** (each with what it decides; free-running readings during training, stop rules, held-out data):

| | test | cost (from logs) | decides |
|---|---|---|---|
| T1 | ceiling, no training: real audio -> band features -> forward LPC -> excitation -> 8-bit mu-law -> resynthesis; noise floor per band and in quiet decays; WAVs for the owner | minutes, CPU | 8-bit mu-law, or WaveRNN's 16-bit split; the LPC order; whether the features' LPC whitens piano |
| T2 | pipeline sanity: overfit 30 s | ~10 min | it learns (bits leave the marginal at once; the old head sat at 12.65) |
| T3 | **copy synthesis**: train on the train split, free-run held-out excerpts from their *true* features; readings every ~30 min: level per 0.1 s window vs real, band-energy error vs the conditioning, clipping, noise floor; listening at the end | LPCNet's training (35 G samples) = ~16 h at E0d's 0.6 M samples/s; readings decide earlier | whether the per-sample model can make a piano at our size - the route's key question |
| T4 | stage 1 + the vocoder on predicted features (then ground-truth-aligned fine-tuning) | a few h | whether MIDI -> features holds level and timbre |
| T5 | C++ port (embeddings, softmax sampling, Levinson per frame), parity, E-core timing; the uncued-onset check; the owner's blind listening on the bench | | the player |

Pass thresholds (mine): T3 free run median window level within +-3 dB of the real, p10 / p90 within +-6 dB,
clipping < 0.01 %; the band-energy error against the conditioning near T1's ceiling. The owner's listening is the
judge at T3's end and at T5.

Kept from E0: the CPU budget (section 7), the onset retiming (section 8; M = 2 ms; per-year laws,
`runs/likelihood/e0b_onset_years/laws.json`), the event path, the data pipeline and the readings / stop rules of
`scripts/e1_train.py` and `e0de_train_check.py`. Dropped: the backward predictor and the 16-bit mixture head.

**T1 results (2026-11-29)** (`scripts/t1_ceiling.py`, `runs/likelihood/t1_ceiling/`, WAVs in
`samples/likelihood/t1/`, local). Self-check: an AR(2) resonance at 1 kHz driven by white noise - the band-derived
predictor's gain 17.58 dB against the best possible 17.54 dB (var(s) / var(e)), no unstable frame; the mu-law
quantiser has its 256 levels. On 12 held-out 10 s excerpts (validation split, both channels; medians):

| | predictor gain | SNR | per-window SNR p10 / p50 / p90 | noise floor | noise vs signal, 7-12 kHz bands |
|---|---|---|---|---|---|
| order 16, mu-law of the excitation (LPCNet) | 22.4 dB | 53.7 dB | 47 / 52 / 56 dB | -79 dBFS | -12 .. -4 dB |
| order 24 / 32, the same | 22.6 dB | 53.7-53.8 | the same | -79 | the same |
| order 16, **gain-normalised** (ours) | 22.4 dB | 59.7 dB | 65 / 71 / 74 dB | **-95 dBFS** | -28 .. -22 dB |
| order 16, open loop (true excitation quantised, then 1/A) | 22.4 | 24.6 | 17 / 23 / 30 | -48 | about -20 |
| mu-law of the signal (WaveNet's output) | - | 37.6 | 37 / 37 / 38 | -65 | +8 .. +21 dB (noise above the signal) |

The ends of two pieces (decay to room tone; their quietest windows at -34 / -41.5 dBFS): noise -80 dBFS (LPCNet's)
vs -99 .. -102 dBFS (gain-normalised); per-window SNR p10 39-46 vs 54-59 dB.

- **The order**: 16 is enough; 24 and 32 add 0.2 dB of predictor gain. The forward predictor gains 22 dB on piano,
  against ~37 dB for the backward one fitted to the true past: the rest (the partials) is the network's.
- **8 bits are not the limit with the gain normalisation**: the excitation divided by 8x its expected rms from the
  features (the Levinson error power; forward, never from the output) before the mu-law puts the noise floor at
  -95 dBFS and 22-28 dB under the piano's own content in the top bands. LPCNet's plain form is -79 dBFS with the
  noise within 4-12 dB of the piano's content above 7 kHz (where a piano has little energy); whether that is audible
  over MAESTRO's room tone is for the owner's ears (`ex*_real` vs `ex*_closed_P16` vs `ex*_gain_P16`, `end*_...`;
  `ex*_signal_P16` is what audible 8-bit mu-law noise sounds like).
- **The closed loop is the right ceiling** and the model has it by construction (it samples on the grid given its own
  past): quantising the true excitation and filtering it (open loop) accumulates the error through 1/A (24.6 dB).
- No unstable frame in any configuration (the autocorrelation method with a -40 dB floor and a 40 Hz lag window).
- Not measured here: what the network's own sampling noise adds - T3's question.

**T1, corrected (2026-11-29, /reason).** The first run's band features used a Hann window centred on each frame:
180 samples (7.5 ms) past the frame's end, audio the player never has (at inference stage 1 predicts the features
from the MIDI, causally). Re-run with the window ending at the frame's end (`--align`; the band metric now always
analyses with the centred Hann window - with the feature window it read leakage as signal: an artefact of mine,
caught because it improved the plain quantiser's top bands by 25 dB):

| features' window | quantiser | predictor gain | SNR | per-window p10 / p50 / p90 | noise floor | top bands (7-12 kHz) noise vs signal | lowest-SNR frames |
|---|---|---|---|---|---|---|---|
| centred (looks 7.5 ms ahead) | plain mu-law | 22.4 dB | 53.7 | 47 / 52 / 56 | -79 dBFS | -12 .. -4 dB | |
| centred | gain-normalised | 22.4 | 59.7 | 65 / 71 / 74 | -95 | -28 .. -22 | |
| Hann ending at the frame end | gain-normalised | 22.1 | 51.6 | 64 / 70 / 74 | -95 | -28 .. -22 | 17-28 dB (0.08 % of frames) |
| **half-Hann rising, flat over the frame, ending at its end** | plain mu-law | 20.6 | 53.5 | 47 / 52 / 56 | -79 | -11 .. -4 | |
| **the same** | **gain-normalised** | **20.6** | **58.6** | **64 / 68 / 72** | **-93** | **-27 .. -20** | **51 dB** |

- The symmetric Hann window ending at the frame's end gives the frame's newest samples almost no weight, so at an
  attack the expected excitation rms is 10 dB under the actual one (the lowest-SNR frames: median -10.1 dB; each the
  loudest of the last five frames) and those frames quantise at 17-28 dB SNR. Two earlier guesses of mine were wrong
  and were dropped on the numbers (onset frames by a > 6 dB rise carry ~0 % of the error; an overestimated scale
  after loud frames: +0.1 dB in the worst frames).
- The asymmetric window (rising half-Hann over the 360 samples before the frame, flat over the frame) removes them
  (lowest frames 51 dB) for 1.5-2 dB of predictor gain and ~2 dB of noise floor. **The features from here on use it.**
- So T1's decision stands: an order-16 forward predictor; the excitation, divided by 8x its expected rms from the
  features, as an 8-bit mu-law softmax: noise floor -93 dBFS (-100 in the quietest windows), 20-27 dB under the
  piano's own content in the top bands; 16 bits (WaveRNN's split) not needed.

**T2 results (2026-11-29)** (`scripts/lpcvoc_train.py overfit`, `pianonn/lpcvoc.py`, `pianonn/lpcvoc_model.py`;
`runs/likelihood/t2_overfit/`; renders in `samples/likelihood/t2_overfit/`, local). The 30 s passage of E0e, dense
GRU_A 512 (no pruning in T2), GRU_B 32, embeddings 64, AMSGrad 1e-3 with LPCNet's decay, 0.5 s crops x 16, Laplace
noise of 0-2 index steps on the excitation inside the loop; 15 min, ~990 steps at 0.60 s per step (data never waited).
Tests `tests/test_lpcvoc.py` (6): mu-law round trip, the predictor whitens a known resonance, causal features, the
loop's arithmetic, a causal model, and the sampler fed the loop's indices gives the teacher-forced logits (1e-4) and
rebuilds the loop's signal (1e-9) - it caught a transposed initial state in the trainer's free-run reading.

| step | 100 | 200 | 300 | 400 | 500 | 600 | 700 | 800 | 900 |
|---|---|---|---|---|---|---|---|---|---|
| passage bits (clean loop; marginal 7.304) | 7.310 | 7.259 | 7.171 | 7.013 | 6.882 | 6.755 | 6.653 | 6.565 | 6.495 |
| free run: flatness (real -39.5 dB) | | | -30.0 | | | -31.2 | | | -32.4 |
| free run: level re real p10 / p50 / p90 (dB) | | | -1.0 / -0.5 / +0.5 | | | +0.1 / +0.6 / +1.3 | | | -0.4 / +0.2 / +1.2 |

- **It learns** - the old head sat at its marginal for 2 600 steps; this one falls from step 100 on, monotonically,
  0.81 bits under the marginal at step 900 and still falling ~0.07 bits per 100 steps. My threshold (1 bit under the
  marginal within the run) was not reached by the 15-minute cap; no reading suggests a plateau. Not extended: the
  question (does the pipeline learn) is answered either way.
- The free run's level is pinned by construction (the excitation's scale and the predictor come from the true
  features): it says nothing about the network. The flatness is what still tells content: -30 -> -32.4 dB against the
  real -39.5 (white noise -2.5, a harmonic tone -84; T1's 8-bit mu-law of the waveform -34): tonal content emerging,
  still noisier than the piano. No clipping at any reading. These are of an overfit passage: information, not T3's
  answer.
- The noisy loop costs ~0.1 bit (train 6.62 vs clean 6.49 at step 900): it did not swamp learning (overfit 7's noise
  did).
- With true features the model sees each frame's band energies over that frame's own samples (up to 5 ms ahead):
  the conditioning a vocoder gets, which stage 1 replaces at inference - so T3 (copy synthesis) is easier than the
  player; T4 removes it.
- Rendering: the Python sampler takes ~30 s per second of audio (batching excerpts is free): T3's free readings are
  affordable every ~30 min; the C++ port (T5) is the real renderer.

**T2, checked critically (2026-11-29, /reason).** Could the 0.8 bits under the marginal come from the frame's band
features telling the network each frame's excitation size, with no sample structure? Baselines on the passage
(`scratch/t2_baselines.py`; a Laplace of the given scale on the index bins): one scale for the passage 7.35 bits; the
oracle scale of each frame's own excitation 7.315; the previous frame's 7.354; the pooled marginal 7.304; the model at
step 900 6.495. Knowing the frame's size is worth ~0.04 bits: the model's 0.8 bits come from predicting the waveform
within the frame. And a free run whose excitation is white noise of each frame's true size reads -29.2 dB of
flatness: the model's -32.4 closes 3 of the 10 dB to the real (-39.5). So T2 stands as stated: on an overfit passage,
the network learns sample structure, and tonal content is emerging in its free run.

**T3's criteria, corrected.** The ones above (level within +-3 dB, band-energy error vs the conditioning) are fixed by
construction - the excitation's scale and the predictor come from the true features (T2: +-1 dB before the network
had learned anything) - so T3 could not fail them. T3 is judged instead by what the network contributes:
- held-out teacher-forced bits against the scale-only oracle on the same crops (sample structure on unseen audio);
- free-run flatness on held-out excerpts against the real and against white excitation of the true size (the share
  of that gap closed; pass mine: within 3 dB of the real);
- the owner's listening at the end; level and clipping are still logged, as checks of the pipeline, not of the model.

## 15. T3: copy synthesis on the full data (2026-11-29, overnight; /reason: `scratch/t3/reason_design.md`)

**Design** (`scripts/lpcvoc_train.py train`; the owner away overnight, decisions mine and reasoned in the file above):
- Dense (no pruning): a T3 fail with pruning would confound the design with pruning; pruning comes after as a
  fine-tune from T3's checkpoint (`--init --density 0.1`), read on the same readings.
- Train split, all years (159.7 h); readings on the validation split (19.5 h, other pieces).
- Shape from measurement (`scratch/t3/bench_shapes.py`, `bench_mem.py`): the GPU's step time grows with the crop's
  length, not the batch (cuDNN runs the time steps in sequence), so LPCNet's own shape - 0.15 s crops x 96 - gives
  1.21 M samples/s at 8.9 GB (T2's 0.5 s x 16: 0.34 M; x 128 does not fit the 0.6 memory share). The per-sample
  inputs are now built in half precision under autocast (10.5 -> 9.9 GB at 64 x 0.25 s).
- Each batch slot continues its piece segment (7-40 crops, ~1-6 s) in the next batch of the same data worker: the
  loop's tail and index history carry over, and the trainer carries the network's states (truncated
  backpropagation; LPCNet initialises states from a previous sequence "to generalize to inference", 1903.12087
  Sec. 5); a new segment starts from zero states. Checked: a continued crop equals the same span of one long crop,
  exactly (`tests/test_lpcvoc.py`), and the trainer asserts each worker's batches arrive in order.
- The data workers build whole batches: the closed loop costs ~15 us per time step whatever the rows (2 rows 58 ms,
  256 rows 134 ms for 3 600 steps), so it runs over all 192 rows at once; per crop otherwise ~73 ms (the loop 56,
  the MIDI features 11, reading 5) would need ~25 workers.
- LPCNet's optimiser (AMSGrad, 1e-3 / (1 + 5e-5 b)); Laplace noise of 0-2 index steps per segment, as T2.

**Readings** (each says what it decides):
- every 10 min, teacher-forced bits on 48 fixed held-out crops of 3 s (states carried through each), all samples and
  onsets (0-50 ms after a note-on), against the pooled marginal and the per-frame-size oracle on the same crops:
  sample structure that generalises, beyond the scale the features give;
- every 30 min, free runs of 8 held-out excerpts of 3 s from their true features, three rows each in one batched run
  (two independent draws - their spread is the reading's own noise - and one with LPCNet's sampling threshold
  0.002): flatness per half against the real's and the white baseline's (Laplace excitation of each frame's true
  size through the same predictor), the share of that gap closed, the drift from the first half to the second
  against the real's; level and clipping (pipeline checks: the level is pinned once the excitation's spread is sane - an untrained model, sampling near-uniformly over the mu-law levels, reads +7.7 dB and 0.5 % clipping at step 0); the mean entropy of the sampled
  distributions against the teacher-forced entropy on the real (much higher in the free run = the model in states it
  never trained in, exposure; equal = the distribution itself is wide);
- stop rules: loss non-finite 100 steps; held-out bits 0.05 above the best at two readings in a row; free-run level
  beyond 6 dB at two readings in a row; a plateau (set from the readings' jitter once seen) -> stop and fine-tune
  pruned; the time limit.

**Smoke run** (`scratch/t3_smoke`, 7 min, the full readings): data never waits (0.004 s per step), 0.29 s per step on the
GPU; a teacher-forced reading 2.4 s, a free reading 112 s (24 rows x 3 s); held-out set built in 47 s. Baselines on the
held-out crops: marginal 7.306 bits, per-frame-size oracle 7.329 (onsets 7.329); flatness real -40.2 dB, white
baseline -30.9. Step 0 (untrained): 8.17 bits; free run at the white baseline (closure -0.01), level +7.7 dB.
Step 828 (4 min): held-out 6.99 bits (onsets 6.94), 0.34 under the oracle - sample structure on unseen pieces after
4 minutes; free run -34.4 dB (closure 0.26), with LPCNet's threshold -38.9 (0.73); the two draws 0.24 dB apart (the
reading's noise); free entropy 7.20 vs teacher-forced 7.15 bits (no exposure gap yet); level +0.0 dB, no clipping;
drift +1.1 dB (the free run's second half noisier than its first, re the real's change: watched). Also found: the
trainer's exit left 12 data workers running (Windows); it now shuts them down first (checked: none left).

**The first run collapsed** (`runs/likelihood/t3_collapsed/`, 22:31-22:59, stopped by me at step 6 076). Held-out
bits 7.334 at step 2 017 and 7.312 at 6 076 - the marginal (7.306) - while the smoke run, the same command, was at
6.99 by step 828. The checkpoint (`scratch/t3/diag_collapse.py`): GRU_B's outputs at +-1 in 93.5 % of cells (from a
zero state too: the weights, not the carried state), the output tanhs saturated in 80 %, the logits constant over
time (sd 0.0013 across a crop): the network outputs the marginal whatever it hears; AMSGrad's kept maxima ~100x the
current second moments, so the dead units' tiny gradients move them ~10x slower still. No non-finite step.
- When (`scratch/t3_diag1`, the same command again with a health log every 25 steps): GRU_B saturates at once -
  0.80 of its outputs at step 25, 0.94 at 100 - exactly while the bits fall from 8.17 to the marginal (7.33 at step
  100) with constant logits; then it climbs out slowly (0.38 at step 975, bits 7.05). The first run did not climb out.
- Why (mine, from these numbers): the network's first job is the marginal (8.17 -> 7.31 bits of the 8.17 -> ~7.0 it
  learns in the first minutes), and LPCNet's dual output layer has no free bias: its logits are bounded by
  |a1| + |a2| (2 at the start), so the marginal's log-probabilities are reachable only by saturating the tanhs with a
  constant GRU_B. Whether it recovers is then luck.
- Fix: a free output bias set to the log of the training marginal per channel (estimated on 3 training batches,
  2.07 M samples). Check (`scratch/t3_diag2`): GRU_B's saturation stays <= 0.09 over 600 steps (0.94 without), the
  logits vary from the start, bits at step 600 7.07 (7.12 without). Added: a health log (`health.jsonl`: bits, gradient
  norm, saturation of GRU_A / GRU_B every 50 steps) and a stop rule for this failure (held-out bits within 0.02 of the
  marginal after 3 000 steps).
- Relaunched 23:14 as `runs/likelihood/t3/`, 8.8 h.

**The second run collapsed too, differently** (`runs/likelihood/t3_collapsed2/`, 23:14-23:26). Healthy to step
1 450 (bits 7.004 and falling, GRU_B saturation 0.20, the logits varying); between 1 450 and 1 500 the gradient norm
before clipping reached 23 581 (typical 0.05-0.17) and the fp16 loss scale fell 65 536 -> 1 (>= 16 overflowing steps in
a row); by 1 550 GRU_B 0.996 saturated, GRU_A 0.52, logits constant, bits 7.40 (above the marginal). The norm read
23 581 at scale 1, where nothing overflows: the gradients themselves exploded (fp16 was not the cause, but its scale
falling to 1 then underflows the ordinary gradients). Whether a batch or the weights caused it is not known.
- bf16 (fp32's range, no scaler) is not an option: cuDNN has no bf16 GRU; the fallback runs out of memory at 96 x 0.15 s.
- Guard (covers a bad batch and a passing explosion without knowing which): a step whose gradient norm is non-finite
  or above 10x the median of the last 200 is skipped - it moves neither the weights nor Adam's moments - and logged
  (step, norm, worker, loss); the loss scale has a floor of 2^8; more than 50 skips in 500 steps stops the run (then
  the weights themselves are unstable and the learning rate is the next suspect). Checked with a tight threshold
  (0.9x: 56 skips, the storm stop fired, clean exit).
- Relaunched 23:28 as `runs/likelihood/t3/`, 8.4 h.

**The third run: a real gradient explosion** (`runs/likelihood/t3_exploded3/`, 23:28-23:40). Isolated spikes at
steps 1 005 (NaN), 1 371 (1.7 vs median 0.12), 1 590 (3.6) were skipped; from step 1 704 every batch from every worker
gave a NaN or a norm of 93-7 302 at an ordinary loss (~7.03): the weights (unchanged since 1 703) are where backward
explodes; the storm stop fired at 1 752. At those weights (`scratch/t3/diag_explode.py`, one batch of 24):
fp32 norm 3 544, fp16 6 372 - real, fp16 only doubles it; carried by GRU_A's input (2 974) and recurrent (1 607) weights
and the frame GRU's input (977). The gradient of the last 5 ms' bits with respect to GRU_A's input t ms earlier:
0 ms 1.3e-4, 24 ms 0.0034, 49 ms 0.019, 99 ms 0.44, 149 ms 2.5 - it grows with the lag: the classic exploding gradient
of a recurrent net whose dynamics have become sensitive to its distant past.
- Why GRU_A gets there is not known. A guess, to look into: with no pitch input (LPCNet gets the pitch period and
  correlation as features), tracking a sustained piano tone's phase needs memory of tens of ms - near-marginal
  dynamics, which explode in the gradient.
- What the optimiser did with it: AMSGrad keeps the largest second moment forever (after a spike those parameters
  barely move again), and with beta2 0.999 Adam's step during a sudden burst reaches ~3x the learning rate. LPCNet's
  latest training (our notes on 1903.12087 / P3) uses Adam with beta2 0.99: its second moment catches up with a
  burst within tens of steps.
- Changes: Adam (no AMSGrad), beta2 0.99; checkpoints saved only when healthy (no skip in the last 200 steps); a skip
  storm now recovers - the last healthy checkpoint, fresh optimiser moments, half the learning rate - up to 4 times
  (checked: a storm forced by a tight threshold recovered from step 0 at lr 5e-4, the second stopped the run). How
  often the run needs it, and at which learning rates, is itself a finding.
- Relaunched 23:45 as `runs/likelihood/t3/`, 8.3 h.

**The fourth run** (`runs/likelihood/t3/`, from 23:45; Adam beta2 0.99, guard, recovery): exploded at the same point
as the second and third - training bits ~7.00, steps 1 494-1 588 (two isolated spikes, then every batch) - so the
explosion comes with a stage of learning, not with a chance batch. The recovery reloaded the step-0 weights (the
explosion came before the first 10-minute checkpoint; checkpoints are now saved every 500 healthy steps) at half the
learning rate (4.6e-4, decaying): past the same stage without a skip so far (held-out 6.984 at step 2 747, 6.959 at
3 316; GRU_B saturation 0.18).
- A parallel check of a 50 ms gradient window through the sample GRUs (`--tbptt 1200`, lr 1e-3; `scratch/t3_tb1200`;
  `tests/test_lpcvoc.py`: same forward, no gradient across a chunk): no skip in 1 000 steps, training bits as without
  it (7.026 vs 7.035 at step 1 000) - but stopped before step ~1 500 where the others exploded (it halved the main
  run's speed): not an answer. Whether a window prevents the explosion, or only bounds it (at the exploded weights
  the sensitivity at 49 ms is 1/130 of that at 149 ms), stays open.
- Run 4 exploded again at step 4 056 (training bits ~7.04, at the halved rate): the explosion comes with the stage of
  learning at either rate (7.00 at 1e-3, 7.04 at 4.6e-4); halving only delays it. Recovery 2 reloaded step 3 316
  (held-out 6.959) at 2.1e-4; stopped by me (`runs/likelihood/t3_run4/`).
- **The gradient window, measured** (`scratch/t3/diag_window.py`; one batch of 16, the gradient norm with the
  gradient through the sample GRUs cut every K samples): at run 3's exploded weights K = 150 ms 19 600, 100 ms 1 775,
  50 ms 30, 25 ms 3.8, 10 ms 0.41; at run 4's healthy checkpoint (step 3 316) 0.24 / 0.23 / 0.23 / 0.22 / 0.22. So in a
  healthy model the terms older than ~25 ms are negligible (the window costs the gradient almost nothing), and the
  explosion lives entirely in them (x ~10 per 25 ms beyond). A 25 ms window keeps dependencies down to 40 Hz
  fundamentals learnable (10 ms would lose everything below ~100 Hz).
- **Run 5** (`runs/likelihood/t3/`, from 00:30): from run 4's step 3 316 (`init_from_run4_step3316.pt`), the 25 ms
  window (`--tbptt 600`), lr 5e-4 (run 4's rate there) with LPCNet's decay, the guard and the recovery; 7.5 h.

**Run 5's results (dense, 00:30-04:05, 29 820 steps from run 4's step 3 316; `runs/likelihood/t3/`)** - no storm, no
recovery; 9 isolated skips (8 the fp16 scaler overshooting at scales 2^17-2^20, one real spike of 13.8 vs median 0.82).
Readings (held-out 48 x 3 s; free runs 8 x 3 s, 3 rows each; table `scratch/t3/run5_table.txt`):

| step | 0 | 5 974 | 11 935 | 17 895 | 23 861 | 29 820 |
|---|---|---|---|---|---|---|
| held-out bits (oracle 7.329, marginal 7.306) | 6.959 | 6.850 | 6.771 | 6.738 | 6.715 | 6.702 |
| onsets (oracle 7.329) | 6.901 | 6.788 | 6.708 | 6.674 | 6.653 | 6.635 |
| free flatness, plain (real -40.2, white -30.9 dB) | -35.7 | -35.9 | -35.9 | -36.9 | -36.9 | -36.4 |
| gap closed, plain / threshold 0.002 | 0.34 / 0.89 | 0.40 / 0.91 | 0.42 / 0.87 | 0.50 / 1.05 | 0.60 / 1.00 | 0.51 / 0.97 |
| flatness with the threshold | -40.1 | -41.0 | -40.6 | -42.0 | -41.6 | -40.0 |
| two draws apart / drift (dB) | 0.16 / +0.07 | 0.17 / -0.21 | 0.26 / +0.30 | 0.28 / +0.43 | 0.46 / +0.45 | 0.32 / +0.13 |
| entropy free / teacher-forced (bits) | 7.14 / 7.08 | 7.07 / 6.97 | 7.00 / 6.91 | 6.91 / 6.87 | 6.91 / 6.86 | 6.90 / 6.85 |

Level 0.0 +- 0.1 dB and no clipping at every reading.
- Held-out bits 0.63 under the per-frame-size oracle (onsets 0.69): sample structure that generalises to other pieces.
  Still falling at the end, ~0.015 bits per hour.
- The free run with plain sampling closes about half of the flatness gap from white excitation to the real (0.5-0.6,
  -36.4 to -36.9 dB vs -40.2), and has barely moved since the start of run 5 while the bits fell 0.26: the bits'
  gains are not reaching the plain sampled tone. With LPCNet's sampling threshold (0.002, its published inference)
  the free run is at the real (gap closed 0.87-1.05, -40.0 to -42.0 dB): T3's flatness criterion (mine: within 3 dB of
  the real) is met with the threshold, not without. Reading (mine): the plain draw's noise comes from the
  distributions' low-probability tails, which cost few bits; the threshold cuts them.
- Exposure: the free run's entropy is within 0.04-0.10 bits of the teacher-forced entropy on the real at every
  reading: the model in free running stays in states it knows (the old design's failure is absent).
- No drift beyond the two draws' own spread (drift +0.07 to +0.45 dB, draws 0.16-0.46 apart).
- The long-lag sensitivity grows as it trains (gradient norm, one batch, 150 ms vs 25 ms window: step 7 500 0.79 vs
  0.51; step 12 000 3.65 vs 0.70): the dynamics drift towards the regime that exploded before; the 25 ms window keeps
  training's own gradient normal. Whether that matters for long free runs is not tested (3 s excerpts).
- Stopped by me at 04:05 (the curve's trend visible; ~0.05 bits more by 08:00 would not change T3's answer) to use the
  remaining time on the next open question: what pruning GRU_A to density 0.1 (the CPU budget, section 7) costs.

**The pruned fine-tune** (`runs/likelihood/t3_pruned/`, from 04:08, 3.7 h): from run 5's best (step 29 820), GRU_A's
recurrent weights pruned in 8x4 blocks by magnitude on LPCNet's cubic schedule from step 500 to 15 000 (to density
0.1), then ~2 h at 0.1; lr 2.5e-4 (run 5's rate at its end) with LPCNet's decay, the 25 ms window, guard and recovery;
the divergence rule and the best checkpoint only after pruning ends; no plateau rule. Stopped at the owner's word a
few minutes in (04:15): it does not change T3's result; pruning's cost stays open for later.

**Listening renders** (`samples/likelihood/t3/final/`, local; `scratch/t3/final_render.py`; run 5's best, 8 held-out
excerpts of 6 s - another draw than the 3 s readings - each `N_real.wav`, `N_free_plain.wav`, `N_free_thresh.wav`;
`renders.json`): flatness with the threshold 0.1-3.7 dB from the real's (median ~1 dB; the three excerpts of
2004-2017 recital rooms, -34 to -35 dB real, are the farthest), plain sampling 3.2-8.4 dB noisier (median ~5 dB);
level within +-0.5 dB. The owner's listening is T3's last criterion.

**Where T3 stands (2026-11-30 morning).** Copy synthesis with true features works in the sense the readings can
show: held-out bits 0.63 under the scale-only oracle, the free run at the real's flatness with LPCNet's sampling
threshold (about half-way without it), no exposure gap, no drift or level error. Open: the owner's listening; the
training's instability (GRU_A's long-lag sensitivity grows; the 25 ms gradient window contains it, its cause is not
known - section above); pruning to density 0.1 (not run); T4 (stage 1's predicted features, no lookahead).

**Who judges what (2026-11-30, the current method, not a fixed rule).** Run 5 showed the held-out bits do not rank
sound: they fell 0.26 while the plain free run's flatness moved 0.7 dB and the thresholded one sat at the real from
the first reading, and a 1 % noise tail costs <= 0.015 bits per sample yet is audible. So: the bits train and show
learning; the free-run readings (flatness against white and real, entropy free vs teacher-forced, level, clipping)
are alarms for gross failures; the owner's blind A/B preference between two candidates differing by one change ranks
the sound. No new quality measures (the critics were blind at audible sizes, `docs/pianoteq.md` 10).

**First blind A/B: early vs best** (`scratch/t3/ab_render.py`, key `scratch/t3/ab_key.json`;
`samples/likelihood/t3/ab_early_vs_best/`, local): run 5's start (`init_from_run4_step3316.pt`, 6.96 bits) against its
best (6.70), both with the threshold 0.002, same sampling seed, 8 held-out excerpts of 6 s, A/B drawn per excerpt,
each render scaled to the real's rms (the early one ran up to 1.6 dB loud; the final one within 0.5 dB).
The owner judged five (excerpts 1-5 by their numbering, "I think"; 0, 6, 7 not judged) and picked B in all five
(one "probably"; excerpt 1 first typed A, corrected to B). The random draw had put the best as B in all of 1-5, so
the answers favour the best 5 of 5 (one-sided p 0.03 by chance) but cannot be told from a preference for B or for
the second played: the order is confounded. (If the numbering was 0-4: 4 of 5, excerpt 0's B being the early one.)
Excerpts 0, 6, 7 relabelled with fresh draws (`samples/likelihood/t3/ab_early_vs_best_2/`, key
`scratch/t3/ab_key2.json`) to separate the two; the owner judged the result settled without them
(their call: the lower bits sound better). Flatness agrees in direction: the best render is closer to the
real's flatness in 7 of 8 excerpts (one by 0.1 dB).

**One-step sampling and the hybrid: where the tone is lost** (`scratch/t3/onestep_render.py`,
`scratch/t3/hybrid_render.py`, `scratch/t3/poles.py`; `samples/likelihood/t3/onestep/`, local; run 5's best, the same 8
excerpts of 6 s). One-step: every excitation sample drawn from the model given the *real* past (teacher-forced
logits; head R given the real L index), y = p(real past) + g level(e ~ model) = real + g (e - e_real), the error
added *unfiltered*. The real excitation quantised the same way is the real (flatness within 0.1 dB, level 0.0 dB): the
8-bit coding is transparent. One-step SNR against the real 21-35 dB; the owner: "real piano with a hiss", against
the free run's "abomination" (flatness ranked them the other way round: another miss). By construction the one-step
render gets the real's tone through p, so it cannot show whether the network makes the tone.
The hybrid: the same sampled excitation rebuilt through the predictor from its *own* past (the real indices rebuilt
this way give the real at 44-63 dB): SNR 0.6-4.8 dB. The synthesis filter raises the per-sample error by about its
prediction gain (15-26 dB): the model's excitation matches the true one at only ~1-5 dB SNR, which agrees with the
bits (0.63 under the scale-only oracle ~ 3.8 dB, mine, rough). The predictor's poles: largest radius median
0.94-0.97, time constants 1-2 ms (it comes from the band energies: an envelope model). So nothing tonal lasts in the
predictor beyond ~2 ms; every sustained partial has to be generated in the excitation by the network, which knows it
~4 dB above noise of the right size; the free run is then mostly envelope-shaped noise at the signal's level. Other
contributions (drift on its own past, the threshold) are not excluded; this one suffices. Closing it by training
(~+16 dB on the excitation ~ 2.7 bits per sample, mine, rough) is out of reach at ~0.015 bits per hour.
Reading: the LPCNet split (envelope predictor + network excitation) fits speech, whose excitation is pulses plus
noise with pitch features telling the network where the pulses go; a piano's tone is long-lived partials, which this
split hands entirely to the per-sample network. A component that carries the partials (memory of them beyond the
envelope) is what the design lacks - a direction to reason through, not yet a proposal.

## 16. A strategy for the likelihood route (proposed 2026-11-30; not agreed, nothing built)

**Under revision (2026-11-30, the owner's review).**
- **This section narrowed the brief to one design.** The brief was the likelihood approach in general, with
  engine + network as only one option. Here it became the main line, and the large model (allowed by the brief) became
  a fallback.
- **Phase A is withdrawn.** It asks whether the network can model what is left once the engine's modes have taken the
  partials, if that is only noise. With the engine as it is, it is not only noise. Getting it there would mean an
  engine that is already nearly right, which is the goal itself, so the test assumed the hard part solved.
- **Question 1** ("does the likelihood make a convincing piano when size is not the limit") is taken as answered by
  Wave2Midi2Wave.
- **An option for the map:** the predictor grown and corrected by the likelihood from a rough base, instead of
  required to be right first (`grown_synth.md`, idea only).
- **The rewrite will be a map of questions and options** with an order. What follows stays as the record of the
  first draft and its /reason review.

The owner's brief (2026-11-30): explore the likelihood approach properly; models slower than real time are allowed if
they can be distilled later; find out which losses suit piano; consider combining the likelihood with the physics
engine or an oscillator bank. Literature checked for this section: `scratch/strategy/lit_check.md` (Sonnet agent, full
texts except Tachibana, read from the authors' slides) and the earlier `scratch/reports/likelihood_facts.md`.

### 16.1 What the record says, and what it does not

Checked:
- **A large model can do it.** A 60-layer WaveNet trained by likelihood on MAESTRO for 1M steps was not significantly
  different from the recordings in a pairwise test of 640 ratings (Wave2Midi2Wave, read; low power). A smaller one
  falls short. SaShiMi, a 4 M-parameter S4 model trained by per-sample likelihood on 4 h of piano (YouTubeMix: 16 kHz,
  8-bit mu-law, unconditional, 600k steps on one V100), scored a fidelity MOS of 2.84 against the real data's 3.76.
  WaveNet and SampleRNN scored 2.91 and 2.98 there ("All methods have similar fidelity"; read). Weak evidence for our
  case (16.7): the models were unconditional, noise-like samples were rejected before the rating (its appendix C.4.1),
  and the real clips came from the same 8-bit mu-law data. It says nothing about how a MIDI-conditioned model with long
  learned memory would sound.
- **T3 failed because of its structure.** It is one design at one real-time size, undertrained: ~10 G samples
  against LPCNet's 35 G, and the bits were still falling. The band predictor holds nothing past 1-2 ms, so the
  network has to make every partial, and it knows the excitation only 1-5 dB above noise (section 15). Given the real
  past, its per-step distributions are reasonable: the one-step render was "real piano with a hiss", 21-35 dB SNR.
- **The partials are predictable from the past, but not by a predictor fitted to the model's own output.** The band
  predictor gains 20.6 dB on piano, against ~37 dB for a backward least-squares predictor on the true past (T1). The
  difference is the partials. But a predictor refitted to the model's own output has no level anchor, and driven by
  white noise it finds no resonance to sustain (section 13). High-order LP flattens the residual of a four-note Steinway
  chord by 37 dB (35 dB on a monophonic signal; Giacobello 2010, read). That is spectral flatness from a fit inside
  one 2 048-sample frame, not the prediction of new samples.
- **Oscillators at the measured partials are enough for single notes.** An exact projection of Pianoteq's low and
  middle single notes onto oscillators at the measured partials, plus band noise, sounded "pretty good"
  (pianoteq.md 12). On MAESTRO music that projection leaves a median leftover of -7 dB, and 77-99 % of partials in
  dense music fall within 3 Hz of another note's (pianoteq.md 16).
- **The other losses didn't track the ear.** Spectral distances and critics missed audible changes or rewarded spread
  (pianoteq.md 7-10, 14). Frequencies learned through a spectral loss came out detuned (Piano-SSM, pianoteq.md 11:
  little frequency gradient unless the peaks already overlap).

Not established: whether capacity or structure limits a design. Whether the per-sample likelihood puts a model's
capacity where the ear needs it: a note's timbre is set in its first milliseconds, while noise texture fills most
samples. Whether any structure can carry partials cheaply in free running.

### 16.2 Which objectives are open (mine, from the records above)

| objective | causal at 2-3 ms | needs a critic or a designed distance | piano record |
|---|---|---|---|
| per-sample likelihood (WaveNet / LPCNet family) | yes | no | W2M2W (large) good; T3 (small, wrong split) bad |
| likelihood over neural-codec tokens (AudioLM / MusicGen family) | no: codec frames are ~10-20 ms | the codec's decoder is trained with critics | none for piano with real-time lag |
| diffusion / flow on the waveform | block-wise at best | one-step distillation uses adversarial or consistency terms | none causal |
| spectral regression (DDSP-Piano, our phases) | yes | yes | smooths the take-to-take variation; detuned when frequencies are learned |
| critics (GAN) | yes | yes | blind at audible sizes in our checks |

Only the per-sample likelihood is causal at our lag, proper and free of designed distances. So "which losses suit
piano" becomes two narrower questions here: which choices *within* the likelihood (16.4 D), and the screen of 16.5 for
any extra term a step might need.

### 16.3 The idea: the predictor carries the partials and comes from the MIDI (mine; to be checked, not built)

In LPCNet's form y_t = p_t + e_t, the network makes whatever the predictor cannot. The proposal is a predictor whose
structure comes from the strings: one damped resonance per partial of every sounding note (per string where the
unison matters), with frequencies from the measured tuning and inharmonicity (`runs/measurements/mined_2018.json`;
mining for the other years is `mine_notes.py`), decays from the engine, and damping switched at the note-off and
pedal. The engine's own tables are the first source.

**Form: innovation (Kalman) form, not a pure annihilator.** A filter A(z) with zeros exactly at the partials removes
them from e. But after the onset the real e is then *notched* at the partials, with notches as narrow as the
partials' line widths (~0.1-1 Hz). A per-sample network cannot make notches that narrow. Any noise it puts there is
amplified by 1/A's near-unit-circle poles: white noise through a pole with a 5 s decay gains ~39 dB in power at that
frequency (1 / (1 - r^2), mine), i.e. every partial gets a bowed, noisy component. Cemgil et al. (2006, read) model
notes as damped harmonic oscillators plus noise in a Kalman filter. The innovation form follows that model: each mode
k keeps a complex state s_k, the prediction is p_t = sum_k Re(c_k s_k,t), and the state is updated by
s_k,t+1 = z_k s_k,t + g_k,t e_t. The gain g sets how closely each mode follows the past. It is large at the onset,
where the hammer sets amplitude and phase, and small afterwards. For a correctly specified linear-Gaussian model
the Kalman innovation is white. A piano is not one, so how white the innovation gets is A1's measurement. The free run
re-excites each partial with whatever power the teacher-forced innovation carried there. (A notch A(z) / C(z) with C's zeros slightly inside A's is the same thing in filter terms.)
Cemgil's own limits (read): no inharmonicity, and the cost of large covariance updates. Here frequencies come from
the measured B, and the gains are a small parametric or learned function (time since onset, partial, velocity), with
no covariance matrices.

Properties (mine):
- **Exact likelihood.** e = y - p with p a causal function of the past is a monic, causal, invertible map. The
  likelihood of y equals that of e (unit Jacobian), as in LPCNet, and the map is differentiable in the frequencies,
  decays and gains.
- **Free run = a modal synthesizer driven by the network.** Partials ring for as long as their decays say, whatever
  the network does after the onset burst. The network's job is the burst (which sets each partial's amplitude and
  phase) and the noise-like rest: hammer and damper noise, the room's reverberant response to the burst, the noise
  floor. How well a network makes that rest is not yet known: T3's one-step render had the partials carried by the
  real past, so it shows that the per-step error is small, not that the texture is right. A2's white baseline is the
  no-network reference.
- **How it differs from section 13.** The frequencies and decays never depend on the output: they are forward, from
  the MIDI, like LPCNet's predictor. There is no coefficient loop, and the poles are stable by construction. Only the
  mode states follow the past, and in free running those states are the synthesizer.
- **How it differs from section 15.** The memory lasts as long as the strings ring (seconds), not 1-2 ms.
- **Why not feed an engine render as an input (NSF style).** A render has its own phases, and under teacher forcing
  the network cannot line them up with the real past, so it would still have to make the partials. A predictor works
  on y's own past: it carries the real partials when teacher forced and its own in free running.
- **Cost.** ~8 MAC per mode per sample. 1 000 modes (dense pedalled music) is ~8 k MAC per sample, against the
  network's ~150 k (estimate).

Risks (mine, rough numbers):
- **Precision, and the gain trade-off.**
  - With full tracking (a pure annihilator, which re-reads the last two samples every step), a frequency error Δf
    leaves about 2πΔf / f0 of the partial in the innovation (the comb's slope at its zero): 0.2 Hz at f0 = 73 Hz is
    -35 dB; 1 Hz at 262 Hz is -32 dB; an unmodelled 1 Hz unison beat at 262 Hz ~-38 dB.
  - The innovation form needs small gains after the onset, or the free run re-injects e into the modes. With small
    gains, frequency and decay errors accumulate over the note as phase and amplitude drift (0.2 Hz is 0.63 rad after
    0.5 s), so the residue grows with time. The gain trades that drift against the re-injection. A1 sweeps it.
  - Whatever leak the teacher-forced innovation carries comes back in free running as band-shaped noise at its level,
    since e is heard directly through the synthesis filter. A2 hears exactly this.
  - The tables are thin (`scratch/strategy/tuning_spread.py`, 2018 only). 421 mined notes, 232 reliable, 65 keys,
    many from one note. The partial fit's residual per note is median 0.77 cents (p10 0.37, p90 1.61). A key's tuning
    between pieces varies by sd ~1.3 cents (only 4 keys have enough notes); within a piece, 0.41 cents (n = 18).
    There are no per-note string detunings at all.
- **Nothing models some parts.** Phantom partials, longitudinal modes, the soundboard and the room have no modes in
  the predictor and stay in e. For the room: with a time-invariant predictor, A(h_room * s) = h_room * (A s), so e
  holds the room's response to the onset burst, which is noise-like and decays with the hall's T60.
- **Damper timing.** Dampers act at the MIDI note-off, and MAESTRO's MIDI places the sound only to ~4 ms sd (E0b).
- **No precedent.** No piano predictor of this kind with prediction gains was found (likelihood_facts.md 6, "nothing
  found"). Cemgil's model was run on bass, voice and 2-3-note mixtures, not piano.

### 16.4 The order: each step with what it decides

**Phase A: structure, without training.** This is the lesson of T3: its white baseline and hybrid render would have
flagged it before any training.

**Order within A.** The known answer comes first. Then the predictor with the oracle tables (fitted on each excerpt),
and its renders (a)-(c) below. Only if (a) passes with the oracle is A0 built, then A1-A3 rerun with A0's tables. If
the structure fails even in its best case, fitting tables is wasted work.
- **A0, the modes' tables, fitted by the predictor's own objective** (owner, 2026-11-30: the mined tables are single
  notes cut from polyphonic recordings).
  - **Why the mined tables are not enough.** `mine_notes.py` asks only that no other key is struck within +-1 s. The
    pedal, earlier notes and the room still sound in its window, and of 727k notes in 2018 only 24 have nothing else
    sounding and no pedal. Its 1 s window does not reliably separate unison strings either.
  - **What is fitted.** Per-key tuning and B, plus a tuning offset per piece, by teacher-forced prediction gain on
    real audio: all notes in their context, every sounding note modelled jointly, in the high-gain regime where a
    frequency error shows up in proportion to its size. The data are 2018 training pieces, not the bench pieces.
  - **Starting points.** The mined values start the fit. Decays come from the engine (`runs/physics_revamp/round2/
    train/best.pt`, the VST's checkpoint, 2018), damped at the note-off and pedal.
  - **Known answer first.** Synthetic damped partials at hidden offsets plus noise must give the offsets back.
  - **The limit.** Teacher forcing does not care whose partial a mode is, but the free run does: each note's burst
    must excite its own modes. Attribution comes from the MIDI, and the 77-99 % coincidence in dense music limits how
    well music pins each key down.
  - **Pianoteq** uses its clean isolated-note tables (`runs/pianoteq/measure/mined.json`).
- **A1, prediction gain on real audio, teacher forced.** Read per bench facet (onset, sustain with the pedal down and
  up, release, silence) and per range, on the 12 MAESTRO 2018 bench excerpts and on Pianoteq's render of the same MIDI
  (`data/pianoteq/steinway_d_dry_music`). Pianoteq has fixed tuning and no room, so the pair separates the tables from
  the structure.
  - **Compared:**
    - the band predictor (T3, 20.6 dB);
    - the backward least-squares predictor (reference ~37 dB; not a free-run candidate);
    - the modal predictor with A0's tables, at a few gain schedules (large at the onset, decaying to a floor);
    - the same with the mined tables (a reference only);
    - the same with each note's tuning and B fitted on the excerpt itself (an oracle: it bounds what better tables
      could give).

    A tuning adapted from the model's own past would bring back a bounded output loop in free running (section 13),
    so it is not a free-run candidate.
  - **Known answer first.** Synthetic damped partials plus white noise must give e = that noise.
  - **Two readings that separate leak from room.** The innovation's energy within the modelled partials' line widths
    vs between them: narrow peaks at the partials are leak, broadband is room or noise. And the oracle's gain over A0.
  - **The nearest existing reading.** pianoteq.md 16's non-causal projection (`runs/music_analysis/v1`, the same
    excerpts, both pianos) leaves a median of -7 dB on MAESTRO against -10 dB on Pianoteq. With the pedal up, below
    0.5 kHz, it leaves -2.2 dB against -26.8 dB. So MAESTRO's innovation after the partials may be large. What decides
    the design is whether it is noise-like, not its size.
- **A2, the renders that split the network's job.** Built for the best A1 candidate, plus the band predictor for
  comparison. Bursts are each note's first ~30 ms from just before its note-on, the union where notes overlap. The
  three renders rebuild through the synthesis (band, then modes), in the same closed loop the free run uses:
  - **(a) exact bursts, white rest.** The true excitation in the bursts and white noise of the true per-frame size
    elsewhere. Does the structure carry the sustain, so that the rest is noise to the ear? This is the decisive file.
  - **(b) white everywhere.** The no-network baseline; with the band predictor it is T3's floor.
  - **(c) white bursts, exact rest.** How much of the sound the burst carries.

  Flatness against the real per facet; the owner listens to (a)-(c) and the real for a few excerpts, blind where it
  matters.
- **A3, the burst's error budget.** (a) with noise added inside the bursts only, at 0 / 5 / 10 / 20 dB SNR. It gives
  the accuracy a network must reach where accuracy means anything. In the noise-like rest an SNR means nothing: only
  the distribution can be right, and (a) tests that. T3's network knew its excitation ~1-5 dB above noise, so A3 says
  whether a network of that kind could be enough.
- **What it decides:**
  - If (a) sounds like the real piano with at most a little noise, and A3 tolerates an SNR near what a network
    reaches, the modal predictor becomes the structure for everything after (B).
  - If (a) fails with A0 but passes with the oracle, and the leak readings show narrow peaks at the partials, the
    tables are the problem: refit A0 (more data, per-string modes from the oracle fits). A MAESTRO-Pianoteq difference
    alone does not show this, since the room, the noise floor and the MIDI timing differ too.
  - If (a) fails even with the oracle, the partials need learned memory: a large learned-memory teacher goes first
    (C), and section 15's gradient explosion with lag becomes its first problem.

**Phase B: learn on the structure.** Copy synthesis from the true band features, with T3's pipeline, fixes and
readings.
- **B1.** A ~3 h run at the real-time size (GRU_A 512 dense), then the owner's A/B: 8 excerpts, A/B sides balanced,
  not drawn (section 15's lesson). The pairs are against the design's own white baseline (what the network adds) and
  against T3's best (design against design).
  - **Without the 25 ms gradient window**, guard and recovery on: if it trains without storms, the window goes, along
    with its cap below ~40 Hz. Whether the explosion came from tracking partials stays a reading, not a finding.
  - **What B1 can show.** Copy synthesis gives away more here than in T3: the band features of the innovation carry
    the onset burst's spectrum, i.e. the timbre at band resolution. A pass is necessary, not sufficient (16.7).
- **B2, the mode parameters trained along.** A0's tuning offsets, the decays and the gain schedule are trained by
  the same likelihood together with the network, from A0's values, in the high-gain regime or on short spans. With low
  gains the error accumulates as phase over the note and the loss wraps, the same trap as Piano-SSM's.
- **B3, a size ladder, on the MIDI-conditioned model (after E).** The same design at 512 and at 1024-1536 dense,
  compared at equal samples seen (held-out bits along the way, then the A/B), since the question is capacity, not
  throughput. On copy synthesis only a "capacity binds" answer would carry over to the MIDI task. If the bigger
  model isn't preferred, a teacher is not indicated.

**Phase C: teacher and distillation (only if B3 says capacity binds).**
- **Teacher.** The same predictor plus a larger causal network: a wider GRU, or S4 layers for longer memory. One
  night.
- **Student.** Budget-sized, trained on its own free runs by a per-step divergence to the teacher's distribution.
  This is GKD's on-policy distillation (read: per-token forward KL / reverse KL / JSD on student-sampled sequences;
  on-policy beat supervised-only on every language task tried). Teacher and student share the predictor and the
  mu-law excitation, so the divergence is exact over 256 bins. Training on its own runs also covers the exposure
  problem that teacher forcing leaves.
- **Why not Parallel WaveNet's density distillation.** Its IAF student collapsed to whispering or low volume on KL
  alone and needed power or STFT terms (read), the kind of terms that failed us. Our student is causal and
  autoregressive anyway.
- **Precedent.** None found for per-step distillation between sample-level audio models (two searches); this part is
  ours.
- **What it decides.** Owner A/B: student against teacher, and against the same student trained by likelihood alone.

**Phase D: what the likelihood rewards (the loss for piano).**
- **D1, the bits charged for known changes.** A trained MIDI-conditioned model (after E) scores the real excerpts
  against known changes:
  - level;
  - attack -3 dB;
  - onset spectrum;
  - decay;
  - beat depth;
  - hiss at -60 dB;
  - polarity;
  - a 1 ms shift;
  - a fresh noise realisation.

  These are set against the owner's one calibration session (16.5 stage 2). It shows where the likelihood is blind
  relative to the ear, which decides D2.
- **D2, levers that keep the likelihood exact and proper,** each judged by A/B, batched into the listening sessions of
  B and C where they can be:
  - **Onset weighting.** Sample weights set from the MIDI, never from the outcome, so each term stays proper (mine).
    This moves capacity to the milliseconds that set the timbre.
  - **A perceptual weighting filter on the likelihood's domain.** LPCNet's pre-emphasis is the simplest case (read:
    -16 dB of mu-law noise at Nyquist). Tachibana et al.'s weighting filter was preferred 45.3 % to 23.7 %
    (30.8 % no preference; read from slides). A monic, causal, minimum-phase filter keeps the waveform likelihood
    exact (mine).
  - **The sampling rule:** plain, threshold or temperature.

**Phase E: from the MIDI (T4); runs after B1 and before B3, C and D1 (16.7).** Stage 1 predicts the band features
causally. The modes come from the MIDI, but the burst's spectrum (each partial's amplitude, i.e. the timbre) then has
to come from the MIDI through stage 1 and the network. In this design that is the hardest thing to learn, and copy
synthesis hid it. Then the bench excerpts, the C++ port and the laptop timing.

### 16.5 Screening a loss against known answers (the owner's procedure, 2026-11-30, written up)

The owner's aim: a procedure known to show whether a loss is good, so that many candidates can be put through it
without the owner listening for years. Each stage only rejects. The ear comes in twice, as can-tell / prefer
judgments, never descriptions.
1. **Properness**, no listening, no training. Pianoteq renders any MIDI repeatedly with natural strike variation. A
   candidate must score a real take best on average, never reward added spread or noise, and charge degradations more
   than the take-to-take difference. This would have caught the L4-pooled energy score (pianoteq.md 14).
2. **Sensitivity against the ear**, built once. One session of ~20-30 blind can-tell pairs: known changes (level,
   shelf, attack, decay, beat depth, noise, onset timing) at a few sizes. Every candidate must charge the audible ones
   more than the inaudible ones. Its limit: it covers only the changes included.
3. **Optimisation with a known answer.** Targets made by the model class itself from hidden settings; training on the
   candidate from perturbed settings must find the truth. Then the same on Pianoteq, which the model cannot match
   exactly, to see what the loss gives up.
4. **End to end.** A short training run of the real-time model with each survivor, then the owner's blind A/B.

Before it is trusted, the recorded failures must each be rejected at the stage that matches why they failed:
- the energy score with L4 pooling at stage 1;
- gan1's critic (blind to level, pushed quieter) and the published critics (blind at audible sizes) at stage 2;
- MR-STFT (heard renders cost less than a second take) at stage 2.

T3 is not on this list: one design, undertrained, with the likely cause in the split rather than the loss (owner,
2026-11-30). For this route the likelihood passes stage 1 by construction. Its stage 2 depends on the model (D1), its
stage 3 is A0's known-answer recovery, and its stage 4 is the A/Bs. Any extra term a step might need goes through all four stages
before it trains anything.

### 16.6 Costs (estimates; GPU times from T3's logs, build times are agent hours)

| step | build | compute | owner |
|---|---|---|---|
| A0 | ~1-2 h (fit by prediction gain, known answer) | ~1 h on 2018 training pieces (guess) | none |
| A1-A3 | ~2 h (modes from the tables, innovation-form filter, renders) | minutes per candidate on 12 excerpts | ~15-20 min of listening |
| B1 | ~1-2 h (the predictor in lpcvoc's loop and trainer) | ~3 h (T3 ran 3.6 h for 10.3 G samples: 0.8 M samples/s with the readings; the step alone 1.2 M) | one A/B, 8 excerpts |
| B3 | none | unmeasured: the speed at 1024-1536 is unknown (cuDNN's step is latency-bound, `scratch/t3/bench_shapes.py`), minutes to measure | one A/B |
| C | ~2-3 h (sampler in the loop, KL trainer) | teacher: unmeasured, likely more than a night to beat an MLE student of equal samples; student: dominated by sequential sampling (T2: ~30 s per second of audio, batching free), so sample in large batches | one A/B |
| D1 / stage 2 | ~1 h | minutes | one session of ~20-30 pairs |
| E | ~2 h | a few hours | the bench excerpts |

Not covered here: the onset lag (the owner's call, section 8); the stability of free runs over minutes (readings use
3-6 s); pruning to density 0.1 (it waits for a design worth pruning).

### 16.7 The plan assessed (2026-11-30, /reason; the corrections are already made above)

What holds:
- **The order of the questions.** Structure before training, training-free gates first, a teacher only on evidence.
- **The likelihood stays exact** under the modal predictor (a monic causal map).
- **The argument against a pure annihilator.** A white innovation through a 5 s mode gains ~39 dB.
- **The argument against an engine render as an input.**
- **The screen's framing**, with T3 off the list of loss failures.

The plan's main uncertainty is unchanged and is the first thing measured: whether MAESTRO's innovation after the
modelled partials is noise-like. The nearest existing reading (pianoteq.md 16) suggests it is large in places.

Corrected:
- **SaShiMi** is not evidence on structure (unconditional, noise-like samples rejected before rating).
- **The tuning tables** are thinner than first stated (16.3 risks).
- **The precision numbers** hold for full tracking only. With the small gains the free run needs, errors drift with
  time, and any leak returns as hiss.
- **Giacobello's figure** is 37 dB, and it is spectral flatness within one frame.
- **T3's effective rate** was 0.8 M samples/s.
- **The one-step render** does not show that T3's network makes noise texture well.
- **A1** gains two readings that separate leak from room, and an oracle-tuning variant. Adapted tuning and per-string
  modes are no longer free-run candidates.
- **The MAESTRO-vs-Pianoteq branch** no longer reads "tables at fault" from a difference alone.
- **B1** is judged against the design's own white baseline too. It runs without the 25 ms window instead of inferring
  the explosion's cause from a diagnostic.
- **B2's gradient claim** is limited to the high-gain regime.
- **The size ladder** compares at equal samples.

Reordered:
- **Copy synthesis hands this design its timbre** (the burst's band spectrum), so the capacity question (B3), the
  teacher (C) and the bits-for-known-changes reading (D1) move after E, onto the MIDI-conditioned model.
- **The new order:** A (A0's fitted tables first), then B1 with B2, then E, then B3, then C if capacity binds. D1 follows E;
  D2's levers are A/B'd in whichever listening session comes next.

Costs: the teacher and the on-policy student were under-costed. The teacher's speed is unmeasured, and the student is
dominated by sequential sampling (16.6).

## 17. What a Wave2Midi2Wave-class teacher would cost on this GPU (measured 2026-11-30)

Why: a teacher to distill from would have to be trained here. Google never released Wave2Midi2Wave's WaveNet (the
Magenta list, 2019: not "in a releasable state"; no later release found). The one public reimplementation
(github.com/plunkgj/midi2wave, PyTorch, abandoned 2019) shrank the model to fit one GPU, saw its decoder ignore the
MIDI, and never got free running to work. It has no weights.

`scripts/teacher_throughput.py`, `runs/likelihood/teacher_throughput/`. The paper gives the architecture (6 x 10
dilated layers, a 2 x 6 context stack, 16-bit mixture of logistics, 1M steps) but not the widths, batch, sample rate or
hardware. So this times a grid of widths:
- **What is timed.** Mono, one full training step (forward, backward, Adam), bf16, with the batch that ran fastest
  inside the 0.6 memory share.
- **Model details.** Conditioning of 128 channels at sample rate. 7 680 output samples per row (Parallel WaveNet's
  teacher crop) plus the receptive field of input; "useful" samples are the outputs only. The context stack (250 Hz)
  is left out.
- **Checked:** a tiny instance is causal; an output's last input is exactly the receptive field.

| model | params | useful M samples/s | forward only | 246 G samples | 35 G | per 8 h night |
|---|---|---|---|---|---|---|
| WaveNet 60 layers, 64 ch | 3.3 M | 0.35 (B16) | 0.84 | 195 h | 28 h | 10.1 G (0.73 passes) |
| WaveNet 60, 128 | 9.0 M | 0.20 (B8) | 0.49 | 341 h | 48 h | 5.8 G |
| WaveNet 60, 256 | 27.7 M | 0.10 (B8) | 0.25 | 678 h | 97 h | 2.9 G |
| WaveNet 60, 512 | 103 M | 0.036 (B4) | 0.095 | 1 880 h | 268 h | 1.0 G |
| WaveNet 30, 256 | 13.9 M | 0.24 (B16) | 0.58 | 284 h | 40 h | 6.9 G |
| WaveNet 30, 512 | 51.5 M | 0.089 (B8) | 0.23 | 770 h | 110 h | 2.6 G |
| GRU 512 dense (comparison) | 0.9 M | 1.95 | | 35 h | 5 h | 56 G |
| GRU 1024 dense | 3.4 M | 1.06 | | 64 h | 9 h | 31 G |

How to read the table:
- **The 246 G column** is 1M steps x 32 x 7 680, Parallel WaveNet's documented teacher batch. Wave2Midi2Wave's own
  batch is unreported: at 8 rows instead of 32, its budget would be a quarter of this.
- **"Passes"** are over the 159.7 h train split, mono at 24 kHz (13.8 G samples).
- **GRU 1536 and 2048** ran out of memory at T3's 96 x 3 600 shape.
- **Larger batches** ran out of memory at the next doubling in every row.
- **Utilisation.** Throughput still rose with the batch at the memory limit for the narrow widths (64-128 channels:
  0.32 -> 0.35 and 0.18 -> 0.20 at the last doubling). Those widths might gain with activation checkpointing or longer
  crops. The wide ones barely move (256: 0.094 -> 0.101; 512: 0.034 -> 0.036), so they are near what the GPU does.

Reading (mine):
- **The paper's full budget is out of reach.** At Parallel WaveNet's batch it is 8 days of GPU at the narrowest width
  and about 4 weeks at 256 channels. At a quarter of that batch, 2 days and 1 week.
- **A night buys 1-10 G samples for a 60-layer WaveNet.** That is 0.1-0.7 passes over the train split, well under
  T3's 10 G, so a WaveNet teacher means many nights.
- **Untested here:** whether a narrow one sounds good with that much. The only reduced reimplementation found failed.
- **A stereo teacher roughly doubles all of this.**
- **Forward only runs ~2.4x faster.** That is the cost of scoring a student's samples during distillation.

**One night, per batch (the same log, 8 h; 2026-11-30).** Kim et al. (1811.00223) is the one narrow WaveNet with a
piano result in our notes (`scratch/lit_ar/midi_conditioned.md`): 20 layers, 64 residual channels, 1M steps of
4 x 16 384 samples (65.5 G), 16 kHz 8-bit mu-law, conditioned on a dense mel. Their data was SoundFont-rendered, not
recorded; their MOS was 3.38 from the true mel, against 3.88 for the mu-law round trip. At a batch of 8 x 7 680
(61 k samples, about theirs):

| model | steps per night | samples per night | of Kim's 65.5 G |
|---|---|---|---|
| 60 layers, 64 ch | 147 k | 9.1 G | 14 % |
| 60, 128 | 94 k | 5.8 G | 9 % |
| 30, 256 | 110 k | 6.8 G | 10 % |
| 60, 256 | 47 k | 2.9 G | 4 % |
| 60, 512 (B4) | 34 k | 1.0 G | 2 % |

- **No paper in our notes reports a learning curve.** Each reports only its end point, so none says when a
  MIDI-conditioned WaveNet starts to follow the notes.
- **Ignoring the conditioning is the recorded failure:** NSynth at first, the midi2wave reimplementation, and
  Manzelli's cello when many notes sound.
