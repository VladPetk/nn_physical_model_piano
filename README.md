# nn_physical_model_piano

A physically parametrised piano whose parameters are **fitted to MAESTRO by gradient descent** instead of
by a person tuning them by ear. It is a *parametric modal synthesizer*: every note is a sum of closed-form
damped sinusoids whose frequencies, decays and amplitudes come from per-key tables with physically
motivated shapes (stiff strings, coupled unisons, hammer, dampers, pedals, soundboard, hall). Nothing
interacts at run time, so every effect that would emerge from interaction in a simulation like
Pianoteq's (re-strike, phantom partials, sympathetic resonance) is added by hand as a parametrised
feature (review 3, section 2). MAESTRO gives about 200 h of Disklavier recordings with note- and
pedal-level MIDI aligned to about 3 ms, which is exactly the supervision this needs.

The core is about 1.9k interpretable per-key and global physical parameters, 888 more per MAESTRO year
(bridge conductance, per-key colouration, tuning, level and velocity law, contact time, damper delay), an
8.4k table of per-partial corrections held to +-8 dB, and a recording chain per year (two body FIRs, a
parametric hall, mic gains, a noise floor: 14.4k). A small causal context network is the learned
residual: bounded, zero-initialised corrections per note and per frame that absorb what the physics
omits, switched on only after the physics has been fitted. Synthesis is closed-form or a linear
recurrence, and nothing is autoregressive.

## Honest assessment

**Why it should work.** Most of what makes a piano sound like a piano is linear physics
that we can write down: stiff-string inharmonicity, unison mistuning (beats), two-stage
decay, damper timing, sympathetic resonance through the bridge, and a linear
soundboard/room. Spectral and diffusion models have to learn all of this from data and
still tend to get phase-coherent beating and long decays wrong. A physical model gets it
right by construction, runs in real time on a CPU, and stays editable after training
(you can re-voice, re-tune or change the hall).

**What's not new.** Two earlier projects cover part of this ground:
- *DDSP-Piano* (Renault, Roebel & Mignot, DAFx 2022 and JAES 2023) already trained on
  MAESTRO with learned inharmonicity, per-key detuning, a polyphonic context network and
  a learned reverb. It is more physically informed than "a synth as the base".
- *Wave2Midi2Wave* (Hawthorne et al., ICLR 2019, the MAESTRO paper) did MIDI-to-audio
  with a WaveNet.

What is new here is how far the physics goes:
- coupled-string modes (prompt sound and aftersound),
- time-varying damper physics with continuous half-pedalling,
- a real driven sympathetic-resonance bank,
- una corda,
- hammer knock and damper noise,
- adversarial training to recover the attack.

**Where it will be hard (in rough order of pain):**
1. **Frequencies can't be learned from scratch with spectral losses.** Gradients with
   respect to sinusoid frequency are only informative within about one FFT bin (this is
   a known DDSP failure mode). Inharmonicity B, stretch tuning and unison detune
   therefore start from literature priors, with bounded learned offsets. The robust
   version estimates them first from MAESTRO by partial tracking at known MIDI pitches,
   then fine-tunes them.
2. **MAESTRO is about 10 pianos, not one.** Each competition year means a different
   Disklavier, hall and set of microphones. Everything instrument-specific is
   conditioned on year: tuning, gain, velocity curve, brightness and the full IR. You
   choose the piano at render time.
3. **Identifiability.** Strike position, hammer spectrum, soundboard EQ and the room IR
   can trade off against each other. The sound will fit the data, but the parameters
   will only mean what their names say if priors and smoothness regularisation hold
   them in place.
4. **The last 10% is the attack.** Hammer–string contact, soundboard knock and
   longitudinal/phantom partials are what listeners notice, and they are where
   physical models are weakest. The plan is physics for the tonal part, learned noise
   and context corrections for the rest, and a GAN loss, because an STFT loss alone
   averages transients away.
5. **Evaluation.** Use held-out MAESTRO resynthesis (spectral distance, FAD), round-trip
   transcription F1, and listening tests against the real recording and Pianoteq.

## Signal flow

```
MIDI notes + pedals (+ year), with 12 s of history before the rendered window
   │
   ├─ ContextNet (causal GRU over piano roll/pedals) ─► the residual, only in stage 2:
   │      R1 per-note corrections (gain, brightness, decay + tilt, spectral shape)
   │      R2 attack noise (knock spectrum, a slower learned attack component)
   │      R3 per-frame band gains on the dry signal + a filtered-noise path
   ▼
PianoPhysics: per-key params = prior (literature, Iowa, isolated MAESTRO notes) + bounded learned offset
   │   f_n = n f0 √(1+Bn²) · stretch · unison detune          (inharmonic, beating)
   │   α_n = b1 + b3 f_n^p (+ bridge loss g_year(f) for the prompt mode, 1/6-octave detail)
   │   a_n = gain(v) · hammer(f; T_c(v)) · sin(nπx0) · colouration_year(key, f)
   │   phantom partials at 2f_j, f_j + f_j+1 (~a_j a_k, longitudinal emphasis near 15 f1)
   │   damper decay after note-off + delay_year · (1-lift(sustain))^p · (not sostenuto-latched)
   │   re-strike: a new blow takes part of the ringing vibration out
   ▼
Strings: closed-form damped-sinusoid bank (float64 phase, analytic backward), per-oscillator activity
   │ bridge force, panned per key into two channels
   ├─► knock impulse (the contact pulse into the body)
   ├─► SympatheticBank (off by default): 88 keys × 4 partials as resonators with time-varying poles
   ├─► NoiseBank: hammer knock, key-bottom thump, damper noise, pedal noise (bounded decay times)
   ▼
per channel: mic gain · body FIR ⊛ (direct + parametric octave-band hall), per year
   ▼
+ stationary noise floor per year and channel ─► stereo audio
```

| component | params | learned from data |
|---|---|---|
| `physics` | 1.9k + 888 per year + 8.4k `partial_gain` | inharmonicity, tuning, unison detune, loss curves, prompt/aftersound, strike point, hammer cutoff/rolloff/velocity response, damper strength and delay, pedal curve, una corda, re-strike, phantoms, knock impulse; per year: bridge conductance, colouration, scalars; `partial_gain` (±8 dB, stage 2) |
| `context` | 160k | the residual R1–R3 (zero-initialised, stage 2) |
| `symp` / `noise` | ~9k | coupling gains; knock, attack and release spectra and envelopes |
| `room` | 14.4k per year: 2 × 7.2k body taps + hall, gains, per-key pan, 2 × 32 floor bands | soundboard body per mic; hall T60 and level per octave band; noise floor |

## Usage

Training is GPU-first. Install a CUDA build of PyTorch (the default `pip install torch`
gives the CPU wheel), then the package. On a GPU the string bank and the sympathetic resonators run as fused CUDA
kernels, compiled on first use into `pianonn/csrc/build/` (about a minute); that needs the CUDA toolkit's `nvcc` and,
on Windows, the Visual Studio Build Tools (C++). Without them the model renders with the PyTorch code, three to four
times slower ([`docs/speed.md`](docs/speed.md)); `PIANONN_FUSED=0` forces that.

```bash
python -m venv .venv && .venv/Scripts/activate      # or: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu124  # CUDA build first
pip install -e .[dev]
pytest

# 1. prepare MAESTRO v3 straight from the zip (stereo FLAC at 24 kHz plus cached MIDI); one year takes a minute,
#    all ten (omit --years) ~26 GB. Scripts without a --years default (pianonn.train, mine_notes, measure_phantoms,
#    overfit_excerpt) use every year present in data/maestro24k, so pass --years to stay on one
python scripts/prepare_maestro.py data/maestro-v3.0.0.zip data/maestro24k --years 2018

# 2. measure inharmonicity and stretch on isolated notes of that year (CPU)
python scripts/mine_notes.py data/maestro24k --years 2018 --out runs/measurements/mined_2018.json

# 3. go/no-go: overfit one excerpt with growing parameter sets
python scripts/overfit_excerpt.py data/maestro24k --years 2018 --out runs/exp1/overfit

# 4. train (stage 1 physics + recording chain, stage 2 + residual after 60 %; --minutes caps the time)
python -m pianonn.train --data data/maestro24k --years 2018 --mined runs/measurements/mined_2018.json --out runs/exp1/train --minutes 120 --batch 8
# or continue from a fitted checkpoint's weights and config (fresh optimiser; phase 3, step 4: runs/phase3/step4/chain.sh)
python -m pianonn.train --data data/maestro24k --years 2018 --init-from runs/phase3/step3/spread/model.pt --out runs/exp1/music --minutes 450 --batch 8 --lr 5e-4 --lr-warmup 200 --stage2-at 0.5 --lr-decay-at 0.5 --lr-final 0.05 --onset-weight 0.5 --onset-pool 0.97 --freeze physics.raw_log_B physics.raw_cents physics.cond_cents room.raw_log_t60 room.band_log_gain room.log_gain

# 5. evaluate on the test split, with the identifiability table
python scripts/evaluate.py runs/exp1/train/best.pt data/maestro24k --years 2018 --mined runs/measurements/mined_2018.json --out runs/exp1/train/eval

# the note bench: isolated notes of the recordings vs each model, by register, velocity and pedal (docs/tone_measures.md)
python scripts/note_bench.py data/maestro24k --years 2018 --out runs/exp1/bench --validate --music 24 --model a=runs/exp1/train/best.pt:physics
# pitch glide (N3) and extra narrow peaks (N12) on the bench; N12 on notes after silence, recordings of every year
python scripts/measure_glide_extra.py data/maestro24k --model runs/exp1/train/best.pt --out runs/exp1/glide_extra
python scripts/survey_after_silence.py data/maestro24k --model runs/exp1/train/best.pt --out runs/exp1/after_silence
# a model's options go after its mode: config overrides and re-applied per-key B, e.g.
#   --model b=runs/exp1/train/best.pt:physics:bridge_end_comb=1,mined=runs/measurements/mined_2018.json
# when the strings' first pulse arrives after the strike, bass and tenor (waveforms, not magnitudes)
python scripts/attack_waveforms.py data/maestro24k --out runs/exp1/attack --model a=runs/exp1/train/best.pt:physics

# compare checkpoints excerpt by excerpt over several noise seeds, and render them in turn for listening
python scripts/compare_runs.py data/maestro24k --out runs/exp1/compare.md --model a=runs/exp1/a/last.pt:residual --model b=runs/exp1/b/last.pt:physics
python scripts/ab_render.py data/maestro24k --out runs/exp1/listen --model a=runs/exp1/a/last.pt:residual --model b=runs/exp1/b/last.pt:physics
python scripts/listen_page.py runs/exp1/listen   # index.html: every excerpt's versions side by side, for a browser

# render (stereo; without --ckpt you hear the untrained prior; --physics-only switches the residual off)
python -m pianonn.render some.mid out.wav --ckpt runs/exp1/train/best.pt --year 2018

# sanity check without data: fit a randomly perturbed copy of the model
python -m pianonn.train --synthetic --out runs/scratch/synthetic

# check a model against the literature targets in docs/physical_parameters.md
python -m pianonn.diagnostics [--ckpt runs/exp1/train/best.pt]
```

**The VST** ([`docs/vst.md`](docs/vst.md)): round 2's physics and the causal corrector in C++ (`vst/`), as a VST3
plugin and a standalone program, every stage checked against the Python model. Build and check:

```bash
python vst/export_model.py                       # the model -> vst/bundle/piano.bin
cmake -S vst -B vst/build -G "Visual Studio 17 2022" -A x64 && cmake --build vst/build --config Release --parallel
sh vst/check/run_all.sh                          # logs in runs/vst/checks/
```

**The humanizer** ([`humanize/README.md`](humanize/README.md)): quantized MIDI to a played performance with Pianist Transformer, decoded in C++ on the CPU (about 8 ms per note), optionally with the grid kept as the clock (`humanize/perform.py`), and rendered through the C++ engine.

Outputs go under `runs/` (not in git except its index, [`runs/README.md`](runs/README.md)): one folder per
experiment, one subfolder per run, each holding its checkpoints, `log.jsonl` (every log line), `train.log` (the
console, if redirected) and `eval/`. Measurements taken from the recordings go in `runs/measurements/`. Anything
temporary (throwaway runs, scratch scripts, test renders) goes in `scratch/` at the root, which git ignores.

The physics prior is specified in [`docs/physical_parameters.md`](docs/physical_parameters.md), with
a source for every value. The literature reviews are in [`docs/literature/`](docs/literature/), the
recording calibration is in [`docs/calibration_iowa.md`](docs/calibration_iowa.md) (reproduce it with
`python -m pianonn.calibration data/iowa`).
`samples/demo.mid` is the demo score. Renders and listening sets are not kept in git: `samples/` (apart from the demo
score) is local. Make renders with `python -m pianonn.render samples/demo.mid out.wav --ckpt ...`.

## Status

**2026-12-01, a synth grown by the likelihood** ([`docs/grown_synth.md`](docs/grown_synth.md)): the owner's idea of a
modal bank as the per-sample predictor, built and taken through five test steps in one night (`pianonn/grown*.py`,
`pianonn/csrc/grown.c`, `scripts/grown_*.py`, `runs/grown/`), on the CPU but for two small networks. What held: the
form (exact likelihood, gains from the MIDI alone, 10 ns per mode and sample), and banks for all 88 Pianoteq keys
that leave 0.04-0.28 bits per sample over a -54 dBFS floor. What did not hold as written: the likelihood chose
between candidates but a subspace search, a fitted strike prior and an attack noise profile found the structure;
teacher-forced bits do not show the bank's worth (a 32nd-order backward predictor alone does as well except between
strikes); and notes played through an innovation go wrong (white noise, a table, a network's samples: later levels
off by up to 26 dB; a GRU on the innovation predicts 72 % of the bank's leftover bits and free-runs worse than the
table). With each strike's amplitudes set at the note-on the same modes are a plain modal synth: notes at held-out
velocities come as close to the takes as two takes are to each other (4.3 against 4.2 dB by the envelope reading,
median of 13 keys), and passages summed from such notes are 0.9 dB under Pianoteq's level in the median once the soft
pedal is in the renderer (it lowers Pianoteq's notes by 2.5-3.9 dB; the half-pedal moves the level by 0.2 dB at most),
and within 1 dB of Pianoteq's own notes rendered one at a time and summed (over each 8 s excerpt; quiet tails past the
fitted 3 s are up to 9 dB under). MAESTRO was reached with a plain bank only (it takes 1.0 of 6.2 bits where the backward predictor
takes 3.9). On truly isolated notes the power is at the partials, and eight modes of the note's own per partial leave
-24 dB (Pianoteq's -42 to -44); what they leave is made by the strike, does not carry on and differs between the
channels, as a stand-in room with the hall's decay time (about 2 s) does to Pianoteq's notes (-27 to -31 dB,
depending on a direct-to-reverberant ratio that is not measured). So a bank for a recording needs a room after it.
First listening (the owner, two passages, blind): the modal notes win clearly; the innovation table and the network carry a noise.
The table's was a fault of its build (takes with the tests' floor, and innovations shifted by a few samples against the
filter's gains: a broadband burst at every strike); fixed, its floor reads level with Pianoteq's. Heard again with the
fix: "the modal and the table versions sound very good", the table with a bit of onset hiss at times. The network's
noise is larger and not traced by a run (`docs/grown_synth.md` 14.6).
Next: the modal version carried over to MAESTRO, fitted from the music with a hall after it. The plan and the spec of
its first stage (the known answer on Pianoteq's renders of six 2018 pieces) are `docs/grown_synth.md` 15. Steps A-C
are built and run (15.8; `pianonn/grown_ctx.py`, `scripts/grown_ctx.py`, `runs/grown/ctx/`): every strike's
amplitudes from a whole piece in one exact solve (90 s for 141 s of music). Read on each partial's energy both known
answers pass, with a flat prior too (within about 1 dB of the isolated takes; the review, 15.9). The table from the
music fails: the spec's source rule finds 105 sources in 67 min, two thirds of the passages' notes are fallbacks, and
they put +1 to +9 dB of sound between the peaks; page 1 was not made public. Open (15.9): how a note table and the
attack residual are to come from the fits.
The plan after that (2026-12-01, proposed, not agreed): `docs/from_music.md`. Nothing is cut out of the music: a
partial's energy adds up across the notes that sound together, so one fit over all the music gives each key its
table. Reviewed and first run the same day on Pianoteq (`scripts/grown_stats.py`, `runs/grown/stats/`; its sections
2.2, 5, 6). What came out of the music: a partial's energy over time by key, velocity and pedal (0.3-0.6 dB from the
isolated takes where a cell has 300 strikes; 93 pieces, ten bands), and what the open strings do under the pedal,
which changes a struck note's own partials by whole dB in both directions (the fitted pedal-down table differs
from the pedal-up one as the lab reading does, at about half its size: slope 0.46, the sign right in 88 % of the
cells where the lab reads 2 dB or more; slope 0.01 and 51 % when Pianoteq's resonance is off). What did not: the modes inside a partial
with free tables and a blind search (17 dB short of the bank's), how one strike differs from the next, and the
hall's level. The owner pointed out that these were limits of how I built the fit, not of the approach; the plan
was rewritten (second version) to fit the unison's known structure (strings per key, two polarisations, bridge
coupling) with a few numbers per key from all strikes, the pedal and held keys as continuous inputs, and the hall
as a linear rule on energy. Its first step tests whether that structure comes out of music. A lab reading of Pianoteq's interaction is in 15.10.
Steps 1-4 of it were run on the night of 2026-12-02 (`docs/from_music.md` 9; `scripts/grown_unison.py`,
`scripts/grown_lagfit.py`, `runs/grown/stats/unison/`). As set, steps 1-3 fail: on the exact answer the unison form
fitted to the music matches the takes' own fit at keys 45 and 57 in the median (8-18 dB past a median random guess)
but not at 33 and 72; on Pianoteq's render it fails at both keys, and not because of the sympathetic resonance (the
render without it fails the same way). Step 4 passes as written but says little: through a hidden hall the read,
with no hall term, loses about 10 dB of reach, and my hall estimator fails. The energies by key, velocity and pedal
hold, dry and through the hall. The owner's question that night, whether exact inner modes
matter for a scaffold to train the grown synth from, is answered in 9.7 (exactness no, some inner structure yes as
the grown synth is built), with three routes in 9.8 (not agreed). A first probe in the synth's own terms (9.9, key
57, Pianoteq's music between strikes): one mode per partial is 8-15 dB short of the bank grown on isolated takes at
five keys (mostly partials 1-2), while a random unison around the measured centres comes within a few dB: the
read shows the structure is needed and cannot resolve the unison's exact numbers. On isolated takes with a -74 dBFS
floor, in a note's late part, the bank leaves 0.03-0.12 bits, unisons (random or fitted from music) 0.22-1.39, one
mode per partial about 2 (keys 45, 57, 64): how the modes are fitted matters (the bank's search beats lag-table fits;
the unison form costs more than free modes); whether any of it is audible is the ear's question.
To hear, without the tests' noise floor: `samples/grown_notes_clean/index.html` (single notes),
`samples/grown_passages_clean/index.html` (passages from the MIDI alone), `samples/grown_step4d/` (isolated MAESTRO
notes, their modal part and the rest).

**2026-11-30, an LPCNet-style vocoder, T3 done** ([`docs/likelihood.md`](docs/likelihood.md) 14-15;
[`docs/literature_ar.md`](docs/literature_ar.md)): the backward predictor's free running had no level anchor, so the
design follows LPCNet: band energies per 5 ms frame -> a forward order-16 predictor and the excitation's expected size,
an 8-bit mu-law softmax over the excitation, a closed loop with noise in training (`pianonn/lpcvoc*.py`,
`scripts/lpcvoc_train.py`). T1 (quantisation ceiling: noise floor -93 dBFS), T2 (it learns, beyond the scale), T3
(copy synthesis on all years with true features; `runs/likelihood/t3/`): held-out 6.70 bits vs 7.33 for an oracle that
knows each frame's excitation size; the free run at the real piano's spectral flatness with LPCNet's sampling
threshold (about half-way from white without it), no exposure gap, no level error. Training was unstable until
fixed: an output bias at the marginal (GRU_B saturated without it) and a 25 ms gradient window through the sample
GRUs (GRU_A's gradient explodes with the lag; cause not known). Next: the owner's listening
(`samples/likelihood/t3/final/`), then pruning to density 0.1 and T4 (stage 1's predicted features).

**2026-11-28, the likelihood route** ([`docs/likelihood.md`](docs/likelihood.md)): after every distance and critic
failed (docs/pianoteq.md 1-16), a per-sample autoregressive player trained by likelihood on MAESTRO, strictly
causal, sized for one core of a typical 2020-25 laptop. E0 (measurements and pipeline) done:
- CPU budget (AVX2 only, an E-core as the laptop stand-in, paced 64-sample buffers): ~210-270 k multiply-adds per
  sample in int8; with the computed backward predictor under the means, GRU 512 units at 10 % block density
  (p99.9 1.23 ms of a 2.67 ms buffer);
- onset timing: MAESTRO's note-ons fix when a note starts sounding only to ~4 ms (sd, within pieces), so a lag inside
  2-3 ms leaves ~22-31 % of training notes sounding before their cue (5 % needs ~7 ms); the trade-off is the
  owner's call (section 8);
- GPU: ~0.6 M samples/s teacher-forced (one pass over all years ~8 h);
- pipeline: causal, C++/PyTorch parity (fp32 ~1e-4, int8 ~1 %, int8 costs 0.001 bits); the plain network did not
  learn (its means need ~1e-4 absolute precision); a computed backward least-squares predictor gives the oracle
  linear predictor's bits causally, and the network adds to it (5.93 vs 6.01 bits on the overfit passage, most at
  onsets); **free running fails**: it blows up in every variant with learned mean corrections (section 10); with a
  revised head (bounded offsets, noisy inputs) it no longer runs away but plays 15-30 dB too quiet with bursts to
  clipping (section 12) - on models overfit on 30 s.
Next (the owner's calls): the onset lag (section 8), and whether E1 (one strictly causal model of the budget size on
all years) runs with the revised head or the closed loop is worked on first.

**2026-11-11, a new route** ([`docs/pianoteq.md`](docs/pianoteq.md)): the goal is a proper real-time player, not a
model fitted to MAESTRO's takes. Step 1 done: Pianoteq 6.7's Steinway D rendered as 4,908 dry isolated strikes (every
key, 12 velocities, 3 takes, pedal, una corda, releases), frequencies measured and frozen, and the engine's parameters
fitted to them (40 min, held-out composite 1.42 -> 0.37). Left: the treble's upper partials (dark, decaying too
slowly), its knock (+15 dB), and beats about half as deep as Pianoteq's in the middle registers (the unison's modes
too uneven, not mistuned). Step 2, first check: the engine frozen, the aware residual (slow, per note inside the
oscillator bank) and a causal sample-rate network after the room (`pianonn/postnet.py`, fast) trained on Pianoteq's
playing of 2018's MIDI with the composite energy score: 70 % of the score's drop was the draws spreading apart, not
closeness; on isolated notes the knock and the middle registers' decays got worse. The score, not the networks, is
the open question (docs/pianoteq.md 7).

The documents:
- [`docs/tone_measures.md`](docs/tone_measures.md): what a piano note is made of, the measures that follow,
  and what each loss term can see; the note bench, what it found, and phases 3-6 (sections 9-17).
- [`docs/reviews/review_6_training.md`](docs/reviews/review_6_training.md): the training approach after phase 6.
- [`docs/composite_score.md`](docs/composite_score.md): the composite score, the loss comparison (11) and the GAN (12).
- [`docs/speed.md`](docs/speed.md): the training step from 4.5 s to 1.0 s.
- [`docs/literature_losses.md`](docs/literature_losses.md): the losses of five neural MIDI-to-audio papers.

Earlier plans, trials and reviews 1-5 (`plan_phase0_1.md`, `trial_2018.md`, `plan_round2.md`, `round2_results.md`,
`diagnostics_prior.md`, `reviews/review_1..5`) were removed on 2026-10-03; they are in git at commit `7568049`
(`git show 7568049:docs/plan_round2.md`). Code comments that cite them refer to that version.

In short, on one year (RTX 3090):
- **Distance.** On 96 held-out test excerpts, the round-2 loss (log band energies, fine and attack terms, no
  spectral convergence) matches in 50 minutes the trial's 220-minute log-mel distance: 3.27 vs 3.25 dB, from
  5.88 dB at the measured starting point.
- **Level.** The level is right to within 0.5 dB broadband and 1 dB per octave band, except 4 kHz (−1.8 dB). The
  trial's model was 2.4 dB low, because of its loss.
- **The residual.** It beats a physics-only control by more than the noise-seed spread, but the physics leans
  on it (it takes over turning the knock down). Its noise path stays silent: the per-frame loss shuts it.
- **Frequencies.** Inharmonicity and tuning are measured on isolated notes and frozen: no loss term sees them
  well enough to fit them.
- **The note bench** (isolated notes of the recordings against the models' renders, every measure validated
  on synthetic notes and on known changes pushed through the renderer) found what listening heard:
  - the attack has the wrong spectrum in every register: too much at 8 kHz everywhere (the fitted knock noise),
    too little 250 Hz thump in the bass (−4…−5 dB) and 1 kHz knock in the middle (−10 dB), a low thud too strong
    in the treble (+13…+18 dB);
  - the hall decays 10–30 % too fast;
  - at equal key and velocity the model's notes vary 30–70 % as much as the piano's (step 3 closes part of it);
  - phantom partials are too weak from the bass up to C♯6;
  - the model's soundboard filter has narrow modes that ring after every note.

  Re-strikes, dampers, the touch precursor and the level are close; the pitch glide is real but small; duplex
  strings cannot be told apart from other faint components.
- **Phase 3, steps 0–1** (no training): the hall's T60 and level set from free decays, the soundboard filter's
  narrow modes capped (12.4; the notes come out 1.6–1.7 dB loud in R3–R5 and their onset rise too slow until step 2);
  per-key B fixes a 15–20 % error from MIDI 43 to 63 (the recordings' partials 10–30
  sat ~5 cents sharp of the model's); in the bass the recordings' tone starts about (1 − x0) T/2 after the strike, as
  the bridge end's force predicts, where the round-2 models start it at x0 T/2.
- **Phase 3, step 2 in part** (fits on isolated notes, 12.5): a per-year velocity map with per-key level and
  brightness brings the level within 1.2 dB in R2–R5 and cuts the brightness excess in R2 from +209 to +66 cents; a refit of the existing
  attack parts removes a 10–20 dB low knock excess in R6–R7, but isolated notes cannot set the knock above ~2.5 kHz
  (it barely rises over the background there), and one knock decay per key cannot be right in both low and high bands.
  On music, every attack-aware loss term puts the knock 4.5–7 dB lower than the note fit left it.
- **An onset-aligned attack term for training** (12.6, 12.8; `losses.OnsetLoss`, `train.py --onset-weight
  --onset-pool`, off by default): windows at each note's expected sound onset see the knock impulse below 400 Hz and
  pin the contact time better than the training loss. Pooled over one batch of 2 its bias gate fails (up to 3.2 dB on
  512 segments); pooled across steps (a running pool of ~32 batches) it passes (0.1–0.7 dB). A relative form (the
  attack re the same onset's 30–100 ms) passes too but moves nothing a run would fit. No band-level term at onsets sets
  the knock's level in music.
- **Phase 3, step 3** (12.7): at equal key and velocity the piano's notes differ strike to strike (not key to key) in
  level (R2–R3), brightness, attack, early decay and onset timing, nearly independently. The model now draws a
  per-note offset for each (config `strike_*`; brightness and decay keep the note's level), with spreads set from
  the bench by a variance match, not fitted: onset timing and level now vary as the piano's, brightness and early
  decay part of the way; the attack at 1–2 kHz still varies less (no model part moves it alone; the knock barely
  reaches it). Medians stay; the training loss against the recordings rises 2–6 % (a random model loses to its median
  under L1). Checkpoint `runs/phase3/step3/spread/model.pt`.
- **Phase 3, step 4** (12.9): one 450-minute run on music (2018) from the step-3 checkpoint, 17,840 steps. On 96 held-out
  test excerpts it is the nearest model to the recordings so far: total 0.691 (physics alone; 0.686 with the residual),
  log-mel 3.19 dB, against the round-2 control's 0.719 and 3.35 dB, better on every term beyond two standard errors;
  steps 1–3 alone had cost 0.053 on music. On held-out isolated notes the brightness excess in R2–R3 is gone (+204 /
  +160 → +7 / −72 cents), the level is within 1 dB in R2–R5 at every velocity, the 8 kHz attack excess roughly halves
  (+9…+14 → +5…+10 dB), the bass thump and the phantoms in R4–R5 come close; the level in music is within 0.7 dB in
  every octave band (energy). Left: the quiet stretches of music 0.5–2 dB quieter than the piano's, the 8 kHz attack
  still too strong, the onset rise too fast in R4–R5, phantoms weak in R2. The residual adds 0.005; rendered with the
  per-strike variation on, the distances read 0.032 higher (a random model under median-seeking terms). Checkpoint
  `runs/phase3/step4/train/last.pt`; listening in `runs/phase3/step4/listen/` (the per-strike variation on).
- **The residual's ceiling** (`docs/tone_measures.md` 13): the context net sees the MIDI history but not what the physics
  renders, fixes each note's corrections at its onset, and trained late under a budget; it adds 0.006 on test. Free
  outputs in its own language, fitted per test excerpt on the frozen step-4 model and scored on unseen noise seeds,
  take off 0.136 per note, 0.219 per frame, 0.268 both (24 excerpts): the output language is not the limit. The gain is
  per note (a constant correction gives none); how much of it the context can predict is open.
- **A residual that sees the physics** (13.2, `pianonn/residual.py`, `residual_kind=aware`): each note's expected energy per
  octave group of partials, attention across the sounding notes, a gain curve per group over each note's life inside
  the oscillator bank. 30 min on the frozen step-4 physics: −0.010 ± 0.004 on 96 test excerpts (the GRU residual
  −0.005); the reachable fraction is unknown, since the ceiling includes strike-to-strike variation no context
  predicts (review 5). Fitted to 8 excerpts alone it reaches 86 % of the full ceiling there (13.3): capacity only;
  whether the corrections carry over to new pieces is open.
- **Phase 4** (`docs/tone_measures.md` 14): the attack in three parts (knock noise capped at 2.5 kHz, a thump to 2 kHz,
  a string-borne precursor; smooth rises and decays per band and register; config `attack_model=parts`), fitted on
  isolated notes (held out 3.064 → 2.997 dB) and frozen; a gain per training piece and the whole-excerpt level term
  (`--piece-gain --level-weight`); a cheap sympathetic bank (MIDI 21–59, partials below 2.5 kHz, at 6 kHz). One 50-min
  run: −0.003 ± 0.003 on 96 test excerpts against step 4; the 8 kHz attack excess on isolated notes drops in R2, R5
  and R6 (R6 N4 +9.5 → +3.7 dB), but in music the attack is as abrupt as before (E4), and the bank sits 32–45 dB under
  the strings, so the pedal halo gap is unchanged. Checkpoint `runs/phase4/train_run/train/last.pt`; listening in
  [`samples/phase4/`](samples/phase4/).
- **Isolated tenor notes, partial by partial** (`docs/tone_measures.md` 15, `scripts/note_profile.py`): on 56 isolated
  R3 notes the average model note is close (partial levels within ±2 dB at 50–900 ms, beating as strong, fast and
  irregular), but the notes are too much alike (the spread of the partials' late decays across notes 3–8 dB/s against
  6–24 in the recordings), the fundamental fades too fast early (−15 vs −6 dB/s) and the middle partials peak 15–35 ms
  too soon. A/B files in [`samples/r3_notes/`](samples/r3_notes/).
- **Phase 5** (`docs/tone_measures.md` 16): an onset measure found the model's notes switch on where the piano's build up
  over 10-35 ms, the same at every velocity: the soundboard's ring-up, now in the body (config `body_ring_ms`). After
  one run the attack in music is no longer too abrupt in the bass and tenor (E4) and the onsets are closer in most
  registers; the distances on test excerpts read +0.027 against phase 4, which per-bin terms charge for any fine
  structure not at the recording's own frequencies. Also: the onset jitter re-measured (~6 ms), per-partial strike
  variation, the decays fitted on isolated notes with a per-partial term; the fundamental's early fade is the body's
  low-band ringing (fixed on notes, back after training); the pedal-halo gap is an excess with the pedal up. Checkpoint
  `runs/phase5/train_run/train/last.pt`; listening in [`samples/phase5/`](samples/phase5/).
- **Phase 6** (`docs/tone_measures.md` 17): a note that rang too long led to a measure of the whole note's envelope in
  music (N13: each partial's fade to 2.5 s) and a map of what every measure sees. The upper partials rang 4-7 dB too
  long after 1 s; their decays were fitted on N13 and the term kept in the training loss, the decays free. After a
  310-min run the excess is about halved, the music loss is slightly better (−0.0084 on test excerpts) and does not
  pull against the envelope term. Checkpoint `runs/phase6/train_run/train/last.pt`; listening in
  [`samples/phase6/`](samples/phase6/).
- **Review 6** ([`docs/reviews/review_6_training.md`](docs/reviews/review_6_training.md), 2026-10-02): the training loss
  calibrated on 96 validation excerpts (13 pieces). The model against the recording reads 0.86 with the per-strike
  variation off and 0.91 with it on; against another draw of itself 0.59 and 0.65: a gap of about 0.26, of which 0.05
  is each piece's recording level. The floor is a stand-in (it depends on the variation set by hand). Phases 4–6 read
  0.846, 0.873, 0.860. 75 % of the loss's weight is on notes younger than 0.5 s, 12 % after 1 s; the unison mistuning
  is still its random draw (correlation 0.98). A critique corrected several of the review's readings (its section 7):
  the loss is not shown to be *the* cause, and what makes the renders sound synthetic is not known. The proposal for
  moving forward is its section 8 (not built): listen to excerpts fitted with the residual's current and extended
  outputs, then one long run of the residual from step 0 at the full rate without the budget, and the note
  objectives (attack, early level, fades) moved from fits before training into the training batch with every
  parameter free; the mined frequencies, the initialisation from data and the bench stay.
- **The composite score** (review 6, section 11, 2026-10-02; uncommitted): one training loss with read-by-read and
  pooled comparisons (`pianonn/partial_view.py`, `pianonn/composite.py`), checked on known changes
  (`scripts/score_check.py`). The main bias found was the render, not the score: trained without the per-strike
  variation, every term pulls the aftersound ~4 dB low against varied takes; as an energy score with the variation on
  the pulls shrink. Training on it (`--score composite --energy`) with a wider residual (a curve per partial, noise
  per note, random inputs): the first smoke run diverged (pools across steps lagged the residual); the second, 30
  min, lowers the composite on held-out and training pieces level matched per piece (0.726 → 0.690 held out), through
  the pooled, level and onset terms; the band and partial terms do not move, and unmatched the held-out score rises
  (0.770 → 0.806: the model got louder). The setup is written up in
  [`docs/composite_score.md`](docs/composite_score.md); listening in [`samples/composite_smoke2/`](samples/composite_smoke2/).
- **Training speed** ([`docs/speed.md`](docs/speed.md), 2026-10-02): the composite training step from 4.5 s to 1.0 s on the
  same batches: the CUDA allocator back at its default (its garbage-collection and split settings cost 1.2 s), the
  string bank and the sympathetic resonators as fused CUDA kernels with analytic backwards (`pianonn/csrc`; the PyTorch
  code stays the reference and the fallback), the score reading the render once for both of the energy score's
  comparisons. Audio and gradients agree with the reference to float precision (`tests/test_cuda.py`). Also fixed:
  after running out of memory once, `train.py` kept the failed step's graph and skipped every later batch.
- **Physics revamp** (branch `physics_revamp`, [`docs/physics_revamp.md`](docs/physics_revamp.md), 2026-10-03; in
  progress, uncommitted): the loss fixes (real context instead of mirrored edges, sound onsets, the A0 fundamental;
  `docs/composite_score.md` 13); a literature review of the piano's physics; a coupled string model behind
  `string_model=coupled` (the unison's strings and both polarisations coupled through a complex bridge admittance per
  key, two radiation paths with a level and delay per key between the microphones, the longitudinal force as the
  square of the bridge slope with the free longitudinal modes, the knock's structural resonances, the pitch glide),
  with CUDA kernels (step +30 % against the mode model) and a start fitted to B_comp's partial envelopes (composite
  0.65–0.67 against B_comp's 0.62 on 16 validation excerpts, physics only). The activity threshold is now 70 dB
  (inaudible against 90 on listening). Interaction tables built. After a first run and taking stock (section 12:
  paired evaluation with intervals, ablations, the residual, the beats), the main run's physics beats B_comp's on
  held-out pieces by 0.047 [0.026, 0.070] (test pieces 0.564 against 0.605) and on every term; with a fresh
  residual 0.540 against B_comp-with-residual 0.575. Open: the unison still beats about half as much as the
  recordings (a per-excerpt draw of its tuning is proposed), stage 2's partial gains fit the training pieces, the
  knock resonances and free longitudinal modes stay off, M1–M6 not measured.
  The owner's unreal mid-soft tenor notes (section 13): every single-note feature measured falls inside the real range
  except the stereo image. Stereo (section 14): the measures in `pianonn/stereo.py`, checked against known answers;
  `shared_board` (one board for both microphones, so the direct sound arrives in phase), `hall_mic_d` (a diffuse hall
  with the right low-frequency coherence) and a coherence training term (`--stereo-weight`). After a 30-min check run
  the image is inside the recordings' range; the per-channel score costs +0.028 [+0.017, +0.045] held-out against main.
  The physics' error that the MIDI predicts (section 15): ~17 % of the error per 20 ms frame and 1/3-octave band is
  predictable from the MIDI (a predictor that sees only the past does as well: a live engine loses nothing). A fixed
  microphone EQ from it (+2 dB above 2 kHz) and three rounds of training the physics towards its own predicted error
  took the predictable share from 0.118 to 0.066. Per note and partial (15.10) the predictable part is each key's own
  fixed spectrum (r 0.89 between halves; not tuning, not the room) that band measures cannot see; as a table in the
  synth it shifted the balance and did not sound right (dropped, 15.12). Applied to the render as a time-varying
  correction (the owner's proposal), it sounded more real by ear (15.7); its live form is a causal graphic equaliser
  driven from the MIDI (`error_correct.py`, mode `live`, 15.13); correcting strings and noises separately did not help.
  Open: the energy between the partials (the band correction raises it), the attack (the model's high partials peak
  ~8 ms late and stay ~1 dB high to 80 ms; an 8 ms ring-up fixes the rise, not the rest). The sympathetic bank
  (section 16): no measure moves with its level (off to +20 dB), the pedal halo is within 0.5-0.7 dB of the
  recordings in R3-R5; the one gap (bass, 2.8 dB, 7 pedal-up notes) is between the partials, where a bank driven
  by the struck partials cannot answer. A knock-driven bank is left for later; next is a VST of the physics as it is.

The prior is calibrated against the literature (the KTH *Five Lectures on the Acoustics of the Piano*,
arXiv and Zenodo papers) and against 260 recorded notes of a Steinway B, analysed with the same code as the
model's renders ([`docs/calibration_iowa.md`](docs/calibration_iowa.md)); per-year inharmonicity and
stretch now come from isolated MAESTRO notes. Reviews are in [`docs/reviews/`](docs/reviews/); every open
finding of reviews 1–3 is either fixed or explicitly deferred in the plan.

Phase 3, in this order ([`docs/tone_measures.md`](docs/tone_measures.md), 12.1; the physics from 10.4 and 11.4).
Each step is checked on the note bench with re-renders; one training run comes after step 3:
- [x] 0. Fixes that move the baseline: per-key B (the round-2 models' B was 15–20 % low from MIDI 43 to 63; now on by
      default in `apply_mined_priors`); the strike comb's sign (the bridge end's force; the recordings' bass notes
      side with it, 12.3; config `bridge_end_comb`, off for older checkpoints, proposed on for the next run).
- [x] 1. Set from measurement: hall T60 and level from free decays (P4; T60 was 12–20 % short, now within −7…+3 % on
      held-out decays); the soundboard filter's Q capped at 50 (config `body_q_max`; its recurring narrow peaks go from
      37 to 16 of the model's extra peaks). Side effects left for step 2: notes 1.6–1.7 dB loud in R3–R5, the onset
      rise too slow (R4 median 82 vs 49 ms). Checkpoint `runs/phase3/step1/hall/model.pt` (12.4).
- [ ] 2. Fit on isolated notes, per-note terms aligned to each note's onset (`scripts/fit_notes.py`): done, the
      velocity map and a refit of the existing attack parts (checkpoint `runs/phase3/step2/knock_2k5/model.pt`, 12.5).
      Open: the attack in three parts (a string-borne precursor up to ~5 kHz, a structure thump limited to ~2 kHz with
      the treble's long low ringing, no knock noise above that; the refit shows one knock decay per key is too few)
      with a per-register velocity law; phantoms from (j−1, j+1) pairs.
- [x] 3. Per-strike variation, its spread set from the bench by a variance match (`scripts/strike_spread.py`; config
      `strike_*`; checkpoint `runs/phase3/step3/spread/model.pt`, 12.7). Left: the attack at 1–2 kHz varies ~70 % as
      much as the piano's.
- [ ] Alongside: measures T1–T3 (two-stage decay, beating, pedal and decay) from partial fits with phase; E2, E5.
- [x] 4. One training run on music (12.9): 450 min from the step-3 checkpoint with warm-up and a cosine decay (a constant
      rate lets the level parameters wander with each batch's pieces), the onset-aligned attack term with a running
      pool (`--onset-weight 0.5 --onset-pool 0.97`, 12.8), the hall frozen at its measurement, the per-strike variation
      off in training and on in rendering (12.7); checkpoint `runs/phase3/step4/train/last.pt`. Not in it, still open:
      per-key unison mistuning with per-key long-window terms, the sympathetic bank for the bass and tenor, a
      whole-excerpt band-level term (in energy the octave bands are now within 0.7 dB; the quiet stretches read 0.5–2
      dB low), texture.
- [ ] 5. All years: mine isolated notes per year (B, stretch, velocity curve, damper delay, T60); the per-key stretch
      offset is still shared across conditions.
Phase 5 (`docs/tone_measures.md` 16), one round with one training run at the end:
- [x] 1. The first 20 ms (`measures.onset_profile`, `scripts/onset_profile.py`, 16.1): the model's tone switches on
      where the piano's builds up over 8-35 ms, the same at every velocity: the board's ring-up, missing from the fitted
      body. Built: config `body_ring_ms` (a decaying noise kernel per octave band of the body, its fine structure divided
      out at the partials). The onset jitter matches at 5.7-6.1 ms per strike in R2-R5, not 3.3.
- [x] 2. The medians on isolated notes (16.2): `--fit onset` and `--fit decay` (a per-partial note term); small held-out
      gains (3.734 → 3.695 dB). The fundamental's fast early fade is the body's low-band ringing, not the strings:
      config `body_q_max` per band, Q 20 at 125-250 Hz.
- [x] 3. Per strike and partial (16.3): config `strike_partial_decay`, `strike_after`; the late decay still varies about
      half as much as the piano's.
- [x] 4. The sympathetic bank (16.4): its level does not move the pedal halo (E1), and the E1 gap is an excess with the
      pedal up, not a missing halo; nothing changed.
- [x] 5. One training run (16.6): +0.027 ± 0.005 on 96 test excerpts against phase 4 (the ring-up's fine structure and
      the Q change under the per-bin terms, 16.5), but the attack in music is no longer too abrupt in the bass and tenor
      (E4 8 kHz R2-R4 1.2/1.1/2.1 → 0.2/0.9/1.2 dB, recordings 0.3/0.5/0.5) and closer in the treble; the fundamental's
      early fade came back in training. Listening in [`samples/phase5/`](samples/phase5/).
Phase 6 (`docs/tone_measures.md` 17), the whole note:
- [x] 1. N13, the whole note's envelope in music (`scripts/note_envelope.py`, 17.3): partials to 40 / 6 kHz at 0.1-2.5 s.
      On phase 5 the upper partials ring too long (9+ fade 4-6 dB too little by 1 s, 6-7 by 1.5 s; R3 about +10);
      the fundamental is right; the per-strike spread is not too wide. The coverage map of every measure (17.2).
- [x] 2. The envelope fit (`scripts/fit_envelope.py`, 17.4): the strings' decay and the aftersound on N13's fades.
- [x] 3. One long run (310 min) with the envelope term in the training loss and the decays free (`--env-weight`,
      17.5-17.6), the aware residual in stage 2. The music loss does not pull against the envelope term (gradient
      cosine about −0.01): it barely sees the tails. The upper partials' excess ring is about halved (N13 9-12 at 1.5 s
      +6.4 → +2.0 dB; R3 partial 2's late decay now right), and on 96 test excerpts −0.0084 ± 0.0036 against phase 5.
      Checkpoint `runs/phase6/train_run/train/last.pt`; listening in [`samples/phase6/`](samples/phase6/).
Then: all years (5 above), the residual's read-out and budget, texture.

- [ ] Deferred on measurement: pitch glide (~1.5–3 cents at *ff*), duplex strings. Later: felt model at note-on,
      Weinreich eigenmodes, evaluation suite (FAD, transcription F1, listening tests), 48 kHz stage.
- [x] The real-time engine (2026-10-05, [`docs/vst.md`](docs/vst.md)): round 2's physics + the causal corrector as a
      C++ VST3 / standalone (JUCE). Against the Python render: whole output −60 dB (noise off), per-strike physics
      within 4e-6, corrector 1e-6 dB / −123 dB; 6.4 ms latency (3.9 with a low-latency switch); 11.7x real time on
      one core in music, 7.1x with three threads in a dense pedalled *ff* test. Knobs include live unison detune,
      bridge coupling and inharmonicity (the normal modes recomputed in 30 ms). Found on the way: the checkpoints'
      `physics.harmonic` has drifted in training (docs/vst.md 5). Not yet played by anyone; listening in `samples/vst/`.
