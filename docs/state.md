# State of the project (2026-12-02)

This is the only place the project's status lives. Other docs are records of what was built and measured; when the
direction or a result changes, it changes here. Labels as elsewhere: run, read, mine, the owner's (quoted).

## 1. The aim

A real-time piano player from MIDI that sounds like a real piano over the whole playing range: a few ms of lag, one
core of "a typical laptop from the last five years or so" (the owner, 2026-11-28). Realism, not a match to one
recording (the reset of 2026-11-11).
- Not Pianoteq-like. The owner: "Pianoteq doesn't actually sound like real piano. I mean, it's very good, but it's
  not insane."
- Not a sum of independent notes. Sampling single notes "removes all the life from the sound - all the
  interactions".
- The player need not be a hybrid of engine and network or keep the engine's knobs: good by ear and real time on a
  CPU is enough (the owner, 2026-11-12).
- The ear ranks finished players, blind; it does not diagnose. Bits train; free-run readings are alarms
  (`docs/likelihood.md` 15, "Who judges what").

## 2. The direction (the owner, 2026-12-02)

- **The target is MAESTRO's recorded Yamaha**: "if we get 95% close to the sound of the recorded Yamaha from the
  MAESTRO dataset, that's amazing" (the owner).
- **Each key's content starts from single notes** (the scaffold): its modes, strike pattern and attack. Pianoteq's
  takes are allowed ("we can also always employ Pianoteq for a warm start"); a real piano's recorded notes were
  proposed and the owner is open ("we can get a lot from just the individual notes").
- **The music does two things at once**: it adapts the scaffold's per-key numbers to the target piano and teaches
  context ("isn't it a bit of a false dichotomy ... Why can't it be both?", the owner). On the risk of confounding
  the two: "it's only confounding if you don't take the pedal context into account" (the owner). The scaffold's
  inner structure stays piano A's; of its unison beating: "that is completely fine" (the owner).
- **Context and interactions**: open strings and coupling, re-strikes, the pedals, dampers. That part is large,
  partly nonlinear and partly random given the MIDI; it is "by no means a 'few numbers' thing" (the owner). What is
  known about it: `docs/interactions.md`.
- **The grown synth**, trained on music by its own likelihood, is aimed at that part: seed it with the single-note
  scaffold, "go wide and then see what the gradient rewards, instead of trying to design one right path a priori"
  (the owner).
- **Ruled out**: notes cut out of music, by rule or by weight (MAESTRO's "isolated" notes are not isolated);
  building a key's inner structure from polyphonic music (the owner said so repeatedly; every attempt stalled, 3
  below; adapting the scaffold's numbers is not that); a Wave2Midi2Wave-class model trained for dozens of GPU hours
  (the owner; 3).
- **The plan**: `docs/two_stage_plan.md` (2026-12-02; four of its assumptions and two points of a review checked
  before building, its 4.0; steps 0 and 1 built and run in part on the night of 2026-12-03, and step 2 as a 30 min
  check run on four round 1 pieces; the results in `docs/two_stage_plan_results.md`; the path did not move from its
  start: two faults of its solve found and fixed on 2026-12-03, `runs/two_stage/path_check`).
  The review of 2026-12-03 added D23-D26 to the plan (the first MAESTRO training with the per-key numbers frozen,
  interactions only; the loop on segments with a preconditioned solve to convergence; the residual read by MIDI
  context, and a home for what shows). The second night's brief: `scratch/night_brief_stage2.md` (local).
  The second night (2026-12-03/04, the results doc): on the known answers the path learns slowly and the free decays
  take the room tail; the rows neither see Pianoteq's resonance nor help; the coupling is not in the solve. On MAESTRO
  the frozen-key run put the path near the session's and the per-key error into kappa; the joint run gained 0.56-0.72
  bits/sample on the held-out piece. The rows cost it 0.36, trade with the per-key numbers, and the contact row's
  variance drowns a player. Step 1b: a wrong inner structure goes into kappa and the path's first 30 ms, not the
  rows. Step 1d not run.

## 3. What holds

**The synth's form** (`docs/grown_synth.md`)
- A modal bank as the per-sample predictor in Kalman innovation form: exact likelihood, gains set by the MIDI and
  time only, 10 ns per mode and sample on the CPU (7). It is stable only while its tracking floor is narrow against
  the span within which modes share a covariance; the guard is a cap (10).
- Banks for all 88 Pianoteq keys from single notes, 38 min on the CPU: a median of 53 modes per key and 4 per partial,
  found by a subspace search per partial, a strike prior fitted by EM and an attack noise profile (9, 10, 15.2).
- **The modal player**: the same modes with each strike's amplitudes set at the note-on, no innovation. Notes at
  held-out velocities are as close to the takes as two takes are to each other (4.3 against 4.2 dB, median of 13
  keys); passages from the MIDI alone are within 1 dB of Pianoteq's own notes summed (14.2-14.3). The owner, blind:
  "the modal and the table versions sound very good" (15). Without interactions.
- Played through an innovation (white noise, a table, a network's samples) the notes go wrong, by up to 26 dB later
  in the note (14.1, 14.4).
- Teacher-forced bits do not show the bank's worth: a 32nd-order backward predictor alone takes nearly as much; the
  bank adds 0.05-0.2 bits on top (11).
- One mode per partial is too few: 8-15 dB behind the bank between strikes in music at five keys
  (`from_music.md` 9.9 at commit 8dffca3).

**Training, as built** (`pianonn/grown.py`, `pianonn/grown_fit.py`)
- The scores in the code measure the error against its own local average (per 64-sample frame, or per frame and
  band) and do not use the filter's predicted error variance F; the gradient takes only the error, with the gains
  frozen per fitting stage. So the build has never trained on the model's own likelihood, and the strike prior,
  attack profile and tracking floor are fitted by separate procedures (read).
- On 23 random candidate sets at key 57 the three scores rank alike (0.86-0.99); without the attack profile the own
  likelihood collapses while the frame scores read better (`runs/grown/stats/lab/score_forms.txt`).
- With frozen gains the gradient misplaced close modes (loss 0.209 -> 0.090, 0.206 once the gains were recomputed);
  it did recover a hidden tuning per key from music (`docs/grown_synth.md` 9, 10).

**From music, without single notes** (Pianoteq's renders of 93 MAESTRO pieces)
- Each partial's energy over time by key, velocity and pedal comes out within about 1 dB of the isolated takes
  (0.3-0.6 dB where a cell has 300 strikes; `from_music.md` 2.1 at 8dffca3; `docs/grown_synth.md` 15.9).
- Every strike's amplitudes from a whole piece in one exact solve, 90 s for 141 s of music; read on each partial's
  energy, within about 1 dB of the takes with a flat prior (`docs/grown_synth.md` 15.8-15.9).
- A key's inner modes did not come out: the unison form fitted to music failed at 3 of 4 keys on the exact answer and
  at both keys on Pianoteq's render (`from_music.md` 9.8 at 8dffca3). Per the direction, not to be retried.
- Music between strikes can choose among candidate scaffolds: 23 random unisons at key 57, Spearman 0.85 against
  their late bits on held-out takes (`from_music.md` 9.9 at 8dffca3). One key.

**MAESTRO and the hardware**
- A strike's sound scatters against its MIDI time by about 4-6 ms (`docs/likelihood.md` 8, `docs/tone_measures.md` 16).
- The CPU budget on a laptop-class core: about 210-270 k multiply-adds per sample in int8 (`docs/likelihood.md` 7).
- What modes leave of a MAESTRO note behaves like the hall's answer; the direct-to-reverberant ratio is not measured
  (`docs/grown_synth.md` 11).

**Negative results that stand**
- A predictor refitted to its own output has no level anchor and wanders in free running (`docs/likelihood.md` 13).
- An LPCNet-style vocoder hands every partial to its small network: the free run sounded bad (`docs/likelihood.md` 15).
- Published critics are blind at audible sizes (`docs/pianoteq.md` 10); hand-built scores were not trusted after
  that (`docs/pianoteq.md` 7-9).
- A Wave2Midi2Wave-class teacher: never released; the one public reimplementation failed; 2 days to 4 weeks on this
  GPU (`docs/likelihood.md` 17).
- Learned frequencies under spectral losses come out detuned (Piano-SSM, `docs/pianoteq.md` 11).

## 4. Open (not decided, not known)

- **The per-key source**: Pianoteq's takes, or a real piano's recorded notes. The Iowa Steinway B (260 notes,
  pp/mf/ff, close mics, a room; `docs/calibration_iowa.md`) is no longer on disk and has no velocities; sets with
  many velocity layers exist (e.g. the Salamander Grand, 16 layers; not in the project; a download needs the owner's
  OK). Never tested: whether a real, dry-ish note is held by a few modes per partial as Pianoteq's are (the reading
  of 14.2: what the modal sum leaves of the take; -28.5 dB on Pianoteq).
- **The training on context**: the loss (the model's own likelihood is white, one variance per sample; the score that
  stalled at weak partials was white and took its variance from the frame's own average, and which of the two made
  it stall is not known; a band-wise form needs a predicted error per band); the gradient through the
  gains (a full adjoint, or the gains recomputed at every evaluation, untried); the tracking floor should not train
  freely (wide tracking pays for wrong or missing modes, `docs/grown_synth.md` 8); how components for context enter
  and are kept. Drafts: `docs/grown_training_spec_v2.md` at 8dffca3 (its A4 and order assume per-key structure from
  music: superseded).
- **The player's attack**: a residual cut from single takes (14.3) or something learned.
- **Context itself**: `docs/interactions.md` 5.
- **MAESTRO**: when; the hall's ratio; the timing scatter's cost to a predictor.

## 5. What exists

- Code: `pianonn/grown.py` and `pianonn/csrc/grown.c` (the filter, its adjoint), `pianonn/grown_fit.py` (banks,
  priors, attack profile, `strike_amps`, `modal_render`), `pianonn/grown_music.py`, `pianonn/grown_ctx.py` (the
  per-piece amplitude solve); `scripts/grown_*.py` (steps 0-4, `grown_modal.py`, `grown_play.py`, `grown_listen.py`,
  `grown_lines.py`, `grown_stats.py`, `grown_unison.py`, `grown_lagfit.py`).
- Stage 2 of the plan: `pianonn/stage2.py` (the exact stereo solve on the GPU, the objective, the onset searches),
  `pianonn/stage2_ctx.py` (dampers, pedals, noises, the attack residual), `pianonn/stage2_rows.py` (open strings,
  contact, halo, admittance); `scripts/stage2_*.py`; runs in `runs/two_stage/`.
- Banks and tables: `runs/grown/step3/bank_n54` (88 keys at -54 dBFS), `runs/grown/modal/table_n54`.
- Data: `data/maestro24k` (all years, 24 kHz); `data/pianoteq/steinway_d_dry` (4,908 isolated strikes: every key,
  12 velocities x 3 takes, pedal, una corda, releases; `docs/pianoteq.md` 2), `steinway_d_dry_music` (93 pieces of
  2018, 27.5 h), `steinway_d_dry_music_take2`, `bench` (12 excerpts); `runs/grown/stats/render_off` (the 93 pieces
  with the resonance at 0).
- To hear: `samples/grown_notes_clean/`, `samples/grown_passages_clean/`, `samples/grown_step4d/` (local).
- Parked: the physical engine (`docs/engine.md`), its VST (`docs/vst.md`), the humanizer (`humanize/README.md`).
- Every audio file and script is at 24 kHz (`grown.SR`).

## 6. Records

- `docs/two_stage_plan_results.md`: the results of `docs/two_stage_plan.md`'s steps, by step (from 2026-12-03).
- `docs/grown_synth.md`: the modal synth, steps 0-4, the player, MAESTRO readings, the interaction lab (7-15).
- `docs/likelihood.md`: the per-sample route of 2026-11-28/30: CPU budget, onset timing, why free running fails,
  the LPCNet vocoder, the modal-predictor argument (16.3), the loss screen (16.5), teacher cost (17).
- `docs/pianoteq.md`: the Pianoteq data set and the 2026-11-11 route (critics, Piano-SSM, oscillator ceiling).
- `docs/literature_ar.md`, `docs/literature_losses.md`, `docs/literature/`: the literature.
- `docs/tone_measures.md`, `docs/physics_revamp.md`, `docs/physical_parameters.md`, `docs/calibration_iowa.md`,
  `docs/engine.md`: the engine of September-October and its measurements of MAESTRO.
- Removed from the tree on 2026-12-02, in git at commit 8dffca3: `docs/from_music.md` (the from-music plan and its
  runs, `runs/grown/stats/`), `docs/grown_training_spec_v1.md`, `docs/grown_training_spec_v2.md`,
  `docs/composite_score.md`, `docs/speed.md`, `docs/reviews/review_6_training.md` and `docs/reviews/review_6_scripts/`.
  Removed on 2026-10-03, at commit 7568049: the earlier plans, trials and reviews 1-5. Code comments and older docs
  that cite them refer to those versions.
