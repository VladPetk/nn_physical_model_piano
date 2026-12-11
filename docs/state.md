# State of the project (2026-12-02; the route now worked on: section 2a, 2026-12-10)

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
- Real time is not a constraint for now (the owner, 2026-12-06): "Not quite real time is fine for now, let's focus on getting it right".
  The aim keeps it; the work until further word is on the sound, and the real-time form is a later plan.

## 2. The direction (the owner, 2026-12-02; the rule on what is kept from Pianoteq corrected 2026-12-04)

- **The target is MAESTRO's recorded Yamaha**: "if we get 95% close to the sound of the recorded Yamaha from the
  MAESTRO dataset, that's amazing" (the owner).
- **Each key's content starts from single notes** (the scaffold): its modes, strike pattern and attack. Pianoteq's
  takes are allowed ("we can also always employ Pianoteq for a warm start"); a real piano's recorded notes were
  proposed and the owner is open ("we can get a lot from just the individual notes").
- **The music does two things at once**: it adapts the scaffold's per-key numbers to the target piano and teaches
  context ("isn't it a bit of a false dichotomy ... Why can't it be both?", the owner). On the risk of confounding
  the two: "it's only confounding if you don't take the pedal context into account" (the owner).
- **What the music can teach is learned from the music; Pianoteq's version is kept only for the rest** (the owner,
  2026-12-04): "If you cannot learn something from the music, you keep it from pianoteq." The owner's example of
  what cannot: "the inner workings of a single key and the interactions between the unison strings in it"; of the
  unison beating carried over: "that is completely fine". It is not a rule that the scaffold stays piano A's ("It by
  no means was a claim that we should absolutely just keep it as piano A"): each thing kept needs the reason that
  the music cannot teach it. With that reason on record: a partial's inner modes (3 below). In the build
  without it, and listed as open in the plan since 2026-12-04: the attack's waveform (the agent's untested belief
  that a strike in music cannot give an attack; plan 2, D27) and the partials the scaffold lacks (plan Q1).
  The owner, 2026-12-06, on learning from the music the early course of a key's partials that repeats at its
  strikes (`two_stage/attack_start`; the open item below): fine to add, "If it's really learnable". Shown so far:
  a shape per key carries across pieces. Its size from the MIDI, in part (run, 2026-12-08,
  `two_stage/attack_start_size`): one size per key from the other pieces removes 19 % of what is left at held-out
  strikes and a line in the velocity per key 23 % (30 % with one number per piece), against 36 % with the size
  fitted to the recording; the size for a velocity differs between pieces by more than the piece's gain, and
  chords of four or more, loud strikes and the outer keys are not carried. Not shown: a form per partial; anything
  heard in a player.
- **Context and interactions**: open strings and coupling, re-strikes, the pedals, dampers. That part is large,
  partly nonlinear and partly random given the MIDI; it is "by no means a 'few numbers' thing" (the owner). What is
  known about it: `docs/interactions.md`.
- **The grown synth**, trained on music by its own likelihood, is aimed at that part: seed it with the single-note
  scaffold, "go wide and then see what the gradient rewards, instead of trying to design one right path a priori"
  (the owner).
- **Other keys are in the first training** (the owner, 2026-12-06): "I think we should include other keys, no? Otherwise what are we really doing? It won't hurt either, if done right."
  The player plan had left them until a first player was heard. They are now trained together with each key's own
  strike, in the form `docs/night_spec.md` 3 proposes: the ring of the free strings in the model, and each strike's
  shifts with what the other keys are doing, over every key pair.
- **A trained player on held-out pieces, not more upper bounds** (the owner, 2026-12-06; the direction now, not a
  rule): the readings and listening sets made with the recording's help (amplitudes solved from the audio, starts
  with sizes fitted to the recording) show what the machinery could do at best: "who's to say that when we actually
  start creating things and training a model and trying to produce sounds on a held out piece or on a random MIDI,
  that any of this success will come out there". So: build and train the model for real, and judge its player on
  held-out pieces and on MIDI that has no recording. On record for it: no trained player has yet been heard above
  the scaffold's (the scaffold, rung E and rung G "sound much the same", blind, 2026-12-04).
- **Divisions need a reason** (the owner, 2026-12-05; the current approach, not a rule): the build shares one learned
  number across hand-set groups: eight blocks of 11 keys (the room path, kappa, the pedal and damper law, the soft
  pedal's exponent, the noise waveforms), seven octave bands (the attack's gains), the bank's 12 velocities (the
  strike powers). The owner: "splitting stuff into bins has no actual support in the data and logically doesn't make
  sense". Where a division has no reason on record, the default is a number per key (per velocity likewise) tied to
  its neighbours by a prior; where there is a reason it stays, with the reason stated ("if we find reasons to do so,
  that's okay"; "The rule is do things that make sense"). On record against the blocks (run): the paths of thinly
  played registers at +27 and +34 dB outside their first sample (rung E), damper landing delays of -18 and -16 ms
  (rung G), and a partner string told from the struck one mainly by the register's path
  (`scratch/pair_collinear/log.txt`, local; one window). Not yet built or checked.
- **Ruled out**: notes cut out of music, by rule or by weight (MAESTRO's "isolated" notes are not isolated); a
  Wave2Midi2Wave-class model trained for dozens of GPU hours (the owner; 3).
- **Not ruled out, a fallback**: a key's inner structure is the owner's example of what the music cannot teach, so
  Pianoteq's is kept there (every attempt to build it from polyphonic music stalled, 3 below). It is not a
  prohibition (the owner, 2026-12-05: "I did not rule it out per se"): if the music can teach it, it is learned.
- **Proposed next** (2026-12-06; a proposal, not approved, nothing built): `docs/player_plan.md`. A player from the
  MIDI trained on round 1 of 2018 and judged blind on held-out pieces: each strike as a repeated pattern plus a
  spread per key, partial and velocity, shifted by the pedals and a re-strike; a start per key and partial; the
  partial series continued above the bank's cut, the source of its frequencies open (no reading on record places a
  key's partials in music above about partial 8: `runs/README.md`, `two_stage/upper_known`); the strikes' times
  solved for learning; kappa learned or fixed low by a test on a known
  answer (its 5d). Revised on 2026-12-06 after the other agent's objections (the owner: "we can make those changes
  yes"), and again the same day on the owner's two answers: other keys in the first training, real time not a
  constraint for now (its D11, D15, 14). The first night is specified in `docs/night_spec.md` (a spec the owner
  asked for; built and launched 2026-12-07 02:39, `runs/player/night1`, `scripts/night1.py`, `pianonn/ring.py`; the
  tables, start, player and blind set from its store: `scripts/night1_tables.py`, `night1_player.py`,
  `night1_blind.py`, not yet run on it): one 12 h pass over the round's 67 training pieces with closed-form updates and no
  gradient steps, the other keys included, seven pieces held out; a first-time solve
  costs 10 s per minute of music with kappa as fitted and 36 s at log -5.1 (run), so the pass covers the round
  only with kappa as fitted. Rewritten the same day after two reviews by the other agent, on the owner's word
  ("Please rewrite the spec with what you know, and leave open (to be settled during the run) what you don't
  know"): only the build's own planted test comes before the launch; the pass uses rung G's kappa and 100 min are
  solved at log -5.1 too, the start taken from that solve and a player from each kappa going to the blind set;
  each piece's pitch, gain and noise floor are set as the pass reaches it; keys 84 and up and the keys rung G's
  four pieces never play get their own decisions; what is not known is its section 10, each item with what in
  the run settles it. From the runs behind it: rung G's kappa pulls a strike's solved amplitudes 2-5 dB under
  those at log -5.1, most from key 76 up (run, 11 windows); a 10 min fit of a new piece's own numbers by gradient
  steps does not settle (`runs/two_stage/held_fits`). The night ended after 6 of the 67 pieces (07:25; no player).
  A review the same day (run; `runs/player/session_checks`): the model's one microphone path fits only the
  sessions rung G was fitted on. With both channels the solve explains 15-20 % of the energy of a Recital4 and a
  Recital17-19 piece and 42-54 % of either channel solved alone (Recital12 and 9-11: 55-64 % and 58-66 %; two
  windows a piece); the keys' tuning does not separate the sessions. The path alone, fitted on one 142 s
  Recital17-19 piece, takes two other pieces of that session from 21 and 9 % to 68 and 53 % and a Recital4 piece
  from 16 to 50 % (three and two windows). The night's solves that diverged (24 windows of two pieces) came mostly
  from references made at the search's pitch and kept at the scan's: made again, 10 of one piece's 11 failed
  windows solve, all 11 with the noise floor 6 dB higher or with log kappa -5.1. The spec keeps sections 1-10 as
  night 1 was built from them and gained two (the owner: "I guess we revise as new chapters or additions? So that
  there's history of the mistakes"): 11, the night against the spec; 12, the next run (built 2026-12-07,
  `scripts/round1.py`; its stage 0, the build's test, run the same day, `runs/player/round1_stage0`: the pitch scan
  and the path step work, the tables' parts do not come back on the planted case; stage 1 run 2026-12-07 in
  parts, `runs/player/round1`, and passed): a path per
  session fitted before its pieces, each piece's references made at what it is solved under, nothing chosen by
  bits, the ring out. It runs in stages, each with a reading and a rule for going on (the owner: "maybe we do it
  in batches and check what's going on before investing to many gpu hours"): the build's test; four sessions'
  paths (about 1 h); the whole chain from store to player and both kappas on 100 min (about 3 h); then the rest
  of the round in batches of about an hour. A review of stage 0 (run, CPU; `runs/player/stage0_review`): the
  reading "the pattern's share on held-out strikes against its floor" does not show a learned pattern. Its floor
  skips the search that lines the strikes up; with every strike's phases randomised before that search it reads
  0.07-0.18 on the planted store and 0.09-0.21 on night 1's three real pieces, against 0.10-0.20 and 0.13-0.24 as
  they are. With the times found from the odd partials only, the even partials read 0.00 on randomised phases,
  0.00 on the planted store (0.10-0.19 at the planted times) and 0.03, 0.11, 0.04, 0.02 by key range on the real
  pieces. On the planted store part of the keys' times are found up to whole periods. The stored power (the EM
  statistic the power table and the context and company shifts are made from) follows about a fifth of a planted
  change: slope 0.27 against the planted level over 344 (key, partial)s under the planted path itself, and +0.18
  of the planted company shift of 0.92 where the solved amplitudes it is made from hold +0.94 (19 partials with
  no pattern planted); its mean stands +4.1 dB over the planted one. Why (run, 2026-12-07,
  `runs/player/round1_tables`): the statistic is one EM step; its block's part (64-68 % of it) is the prior the
  solve held (0.91 x rung G's pow_off, 0.00 x the planted), so it reads 0.89 x pow_off + 0.17 x the planted; a mend
  by the blocks' evidence fails, the blocks claiming more than the joint solve gives (0.89 of a planted mean
  against 0.64-0.67, the solve converged). The time search makes its own scatter (2.5-2.8 ms with none planted) and
  finds no planted times at 0-5 ms; the session path's stop rule works (`runs/player/round1_g1`). Stage 1 ran
  (`runs/player/round1`, 2026-12-07): round offset +0.73 c; the four sessions' checks -0.63 -> -3.62, -5.95 ->
  -6.05, -4.95 -> -5.49, -2.80 -> -4.15 dB; 1.8 % of solves failed the first try: go on. Stage 2 as specced does
  not start (T1 failed). EM solved again each epoch (run, 2026-12-08, `runs/player/round1_em*`): on the planted
  case with the times right and the pattern as the prior's mean it learns the pattern (projection 0.99) and the
  power (correlation 0.77, sd 1.45 dB, slope 0.77 and rising) from 140 s, when the model holds everything in the
  signal; the unmodelled start makes the high partials' power run away (sd 8.5 dB), and a start learned in the
  loop by least squares stops it (sd 2.5 dB); at this case's pattern strength the times cannot be found even with
  the pattern known. On real music (Recital9-11, 140 s learned at the MIDI's times, read on the session's check
  piece): the learned starts cost 2-2.7 dB of what the solve leaves and their fit blew up at epoch 5; the power and
  the pattern move it by under 0.2 dB; the pattern's share at the MIDI's times 0.00-0.06. The loudness stage (run, 2026-12-08, `runs/player/round1_loud`): one number per partial, power only, from 300 s;
  stopped at round 6 by a window's rise, not settled (96-99 % of the numbers step the same way each round). The planted
  3 dB is about a quarter undone for both signs when read against the undisturbed numbers, which drift down (median
  -0.7 dB; the raw reading, +3 dB half undone and -3 dB not, is that drift): about 5 % a round (the prior's share of
  the statistic 0.90); a fixed-point step on round 1's statistics would have undone 58-61 % (computed from `hist.npy`,
  not run). The data see a median 14 % of a strike's amplitude: about 6 strikes' worth per number from 300 s. 89 of
  1022 numbers moved over 6 dB, from round 1 on (before a learned number was in kappa's map) and slowing each round,
  and raised form G's level under 0.5 kHz from +0.1 to +2.7 dB over the recording (+1.1 with them put back); a window
  blows up only when both its references and its solve are under round 6's numbers. It takes
  the place of
  `docs/amplitude_model.md` (the amplitude proposal of 2026-12-05, now a record; reviewed in chat on 2026-12-05 and 2026-12-06).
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
  2026-12-04 (`runs/README.md`, `two_stage/level` and `two_stage/onsets`): the Pianoteq known answers were built
  from the render's two channels' mean while the scaffold was fitted on the takes' left channel, which cost their
  attack frames; on consistent data the resynthesis leaves -16 dB at the MIDI's true times and -11 at the scattered
  ones (the owner, blind, on the former: "definitely decent"). The strikes' times are found on Pianoteq by a local
  search per strike (the render then fits to -18.4 dB), but only with the right attack waveform in the model:
  without it the search fails, and on MAESTRO (piano A's attack) it gives no believable times. Open, first: the
  strikes' times and each key's attack waveform learned together from the music (plan D27).
  2026-12-05 (`runs/README.md`, `two_stage/capacity` and `two_stage/attack_read`): the owner, blind, hears a wrong
  ("synthesized") attack on every model version, the resynthesis included. In those clips piano A's attack waveform
  sits 13-21 dB under the recording in a strike's first 10 ms and explains none of it (what is left changes by at
  most 0.3 dB with it); the resynthesis leaves -1.7 to -2.8 dB of the recording in the first 5 ms against -7 to -10
  after 80 ms; rung G's path spreads a strike over its free first 30 ms (the tap at lag 0 holds 3-51 % of the energy).
  2026-12-05 (`two_stage/attack_repeat`; rung G's four pieces, piano A's attack part out, 24 keys, 4,276 strikes):
  half of what is left on a strike's first 40 ms was there before the strike. With each strike at rung H's
  phase-based time, a waveform per key (-5..+80 ms, a gain per strike), fitted jointly over all keys in plain energy
  (`two_stage/attack_start`), removes 36 % of what is left on a held-out piece's strikes (four per key: 45 %; nothing
  locked: 1.4 %; learned at the MIDI's times: 0.1 %): 55 % within 20 Hz of the key's partials, 6 % between them for
  strikes alone. So the times are readable from the music, what repeats is the start of the key's own partials, and
  a knock that repeats per key is not seen. Piano A's attack part with a free shift: 3.9 % against chance 3.3.
  The listening set `samples/attack_start/` (resynthesis with and without the learned starts) does not answer its
  question: the owner heard a short loud hiss on every note. The waveforms hold what does not repeat over about
  3 kHz, and a gain set by their low part places it up to 9 dB over the recording at 5-6 kHz on quiet passages
  (`hiss_log.txt`). With each key's waveforms weighted per frequency by how far they repeat by piece
  (`samples/attack_start2/`), the owner heard better attacks on passage 3 and a faint click on some notes: the
  85 ms span cut each strike's part 5 dB below its peak. What repeats lasts longer (`long_log.txt`, by piece): a
  strike's own part is 3 dB down at 40-80 ms, 7 at 80-160, 10 at 160-320, 14 at 320-600 ms (the learned
  waveform's shape; 600 ms is where the window ends, the part's own end is not measured). The same waveform cut at
  +80 ms removes 20-24 % of the held-out left-over in the slices after +80 ms instead of 28-29 %, and 2-8 %
  instead of 16-19 % in the 30 ms before strikes that stand alone: the tail carries across pieces and is the
  smaller part of the finding.
  `samples/attack_start3/` (-30..+600 ms): passages 2 and 3 pass the checks by band, time and at the span's ends;
  the two quiet passages still get too much at 3-4 kHz. The owner on passage 3: with the starts "a very clear
  improvement", the click gone, still not as good as the recording. What is left there (`left_log.txt`, the files as written):
  under 3 kHz the level is within 1 dB and 9 % of the energy of the strikes' first 40 ms is left (35 % without the
  starts; 5 % at +80..+300 ms), alike over velocity, key range and context; over 3 kHz the model is 2.5-7 dB short
  (4-16 dB in the loud passage 2), 50-90 % is left, the starts add nothing, and the bank's top mode sits at 5.5 kHz
  (median over the 88 keys). Which of the two is heard: `samples/attack_split/` (the model and the recording
  swapped over 3 kHz). The owner on its passage 3, blind (2026-12-06): "they are all kinda good"; the recording
  best, then the recording under 3 kHz with the model over it, then ("I think") the model under 3 kHz with the
  recording over it, the full model last. So both sides are heard, the lower one somewhat more. Where what is left
  under 3 kHz sits (`under_log.txt`, passage 3, with the starts): 6 % of the recording's energy over the whole
  passage (-12.0 dB; -8.3 without the starts), a quarter of it within 40 ms of a strike; at the strikes about half
  of it was there before the strike (it rises 3.7 dB at the strike; 7.4 without the starts); re the recording it
  grows with the time since the last strike (-13 dB at 160-320 ms, -7 dB past 600 ms; the two floors not taken
  off). So the mismatch left under 3 kHz lies mostly in the ring, not at the strike. This measure cannot say what
  of it is heard: a partial a fraction of a Hz off leaves a large difference and sounds the same.

## 2a. The route being worked on: the loudness loss (2026-12-09 on; written 2026-12-10, updated 2026-12-11)

Since 2026-12-09 the work is on a phase-free loss, not on the waveform route of section 2's later entries. Its record
is the rows `spec_loss/...`, `spec_notes/...` and `pianoteq/route` in `runs/README.md` and commits `a65669a`,
`77ab9c2`, `7695632`, `e09f0c0`. All figures below are run (logs under `runs/spec_notes/`), unless labelled.

- **What it is.** The audio goes through three sets of band filters ("looks": quarter-tone, ERB, octave-wide). A
  cell's cost is r - log r - 1, r = recording / expected level. The model gives every cell's expected level from the
  MIDI and a per-key bank of partials (levels, decays, tuning, a start per band, a damper law), without rendering; a
  time offset per strike is searched. No phases are needed. Code: `pianonn/spec_model.py` (the reference),
  `pianonn/spec_fast.py`, `pianonn/spec_cuda.py`, `pianonn/csrc/spec_kernels.cu` (fused kernels, 114-315 times
  faster), `scripts/spec_fit.py` (`KeyFit`), `scripts/spec_bank.py`, `scripts/spec_other.py`.
- **The owner's frame** (2026-12-09): single notes, then simple music, then interactions (pedal on and off first);
  "At each stage we ensure it actually works." The plan of 2026-12-10 (the owner's): 1. commit; 2. "fix the loud"
  (below); 3. think how to model real music, "what will actually allow for all the sounds in an actual recording
  (piano sounds, note interactions, hall, noise, etc.)"; 4. "try on simple Pianoteq music, get it right"; 5. MAESTRO.
  "First fix things properly and ensure all is good, only then next stage."
- **Stage 1, Pianoteq's Steinway D single notes** (scaffold `runs/spec_notes/scaffold74e`, 88 keys): an unused take
  is matched as closely as two takes match each other, nothing fitted: median 0.31 / 0.28 / 0.23 / 0.66 dB at
  0-40 ms, 40-600 ms, 0.6-6 s, after the key-up. That bank had seen all three takes; the two velocities with no takes
  at all (50, 90) read 0.33 / 0.33 / 0.27 / 0.61. The fit adds nothing there (the bank is already right). On planted
  answers the fit puts wrong main levels and decays back (within 0.1 dB of the truth, keys 45 68 84 87; decays no pull,
  -0.03 %, n 99); tuning errors of 10-45 cents come back to 0.02-1.9 cents on main partials (keys 45 68 87).
- **Another piano** (Pianoteq's U4 upright, `data/pianoteq/u4_dry`, 8 keys; `runs/spec_notes/u4/`): the Steinway's
  bank fitted to the U4's notes, read on unseen notes between the unfitted bank and the U4's own bank. Tuning and
  stretch per key are found by the loss (0.66 cents median on 51 main partials; key 28 was helped). With one level and
  one decay per partial the main partials from key 45 up ended +4.1 dB too loud and 26 % too fast; with one shape
  number per partial freed (the balance of its slow and fast modes, `spec_model.tilt`) +0.5 dB, and all 8 keys reach
  61 % of the way at 40-600 ms and 85 % at 0.6-6 s (levels 0.71 dB, decays 10.3 % off the U4's own). Nothing is learnt
  after the key-up (the release sound is not among the fitted numbers). The owner, on reference / before / after:
  "yes the fit defo helps". So one number of a key's inner workings per partial was learnt from another piano's
  single notes; from music, not tested.
- **Faults of the loss.** (1) It settles too loud wherever the model cannot match the sound: the cost is lopsided
  (2x too low costs 0.31, 2x too high 0.19), which is right for chance and wrong for misfit. Mended on 2026-12-10/11
  by a loss that tolerates an error of the model per patch (`spec_loss.Tolerant`, switch `KeyFit.tol`, off by
  default; `runs/spec_notes/loud_*`, `u4/tols_*`): on planted notes +0.06 dB, one volume for the unfitted bank +6.93
  -> +0.22 dB, the U4's main partials with one level and one decay +3.46 -> +0.87 dB (keys 45 60 68, n 19). With the
  shape number freed it does not beat the old loss there: levels +0.76 against +0.63 dB, decays 19 against 7 % off,
  though key 68's partial 2 goes from +5.3 to +0.2 dB. 91 % of what is left repeats from strike to strike and is
  mostly a bend over time that the form cannot follow, the two pianos beating differently (`loud_repeat`,
  `loud_bend`); a table of levels that learns it (`spec_loss.Repeating`) scores unseen notes better and cannot make
  sound. By ear the two cannot be told apart: the owner on a blind set (`samples/u4d`, 12 notes of keys 45 60 68, the U4's
  take then both fits, shape freed): "I don't think I can tell the difference ... They all sound kind of the same"
  (2026-12-11). So the old loss stays the default on single notes; the tolerant one is for where the model starts
  far off (another piano), to be tested on Pianoteq's music first. (2) Cells whose window is shorter than two periods of the
  pitch read the phase between partials and spoil levels when 0.5-2 cents remain: left out from 40 ms on, at no
  measured cost. (3) Only the quarter-tone look slopes towards the right tuning; from far a scan of tuning and stretch
  per key is needed. (The first music checks of 2026-12-09, `spec_loss/s2_*`, `f1*`, `h2`-`h10`, were made before
  stage 1's rebuild.)
- **Pianoteq's music against the sum of separate notes, nothing fitted** (2026-12-11; `scripts/spec_music.py`,
  `runs/spec_music/map1`, `reads`; ten windows of 30 s, 3,046 strikes). The level is right (-0.05 dB); the spread is
  4.0 dB rms where a draw of the model itself shows 3.3 (notes meeting in phase). Beyond that draw, by what is going
  on: after the pedal's lift 4.2 dB, after the key-up 2.4, held with the pedal down 2.3, re-strikes 2.0, held with
  the pedal up 1.2. The two releases are 22 % of the places and 40 % of the excess. Much of it is already there on
  single notes put through the same reading: after the key-up 2.6-3.2 dB, the soft pedal 1.5, velocities between
  the model's ten 0.5 (held notes at the model's own velocities 0.0). Taking the sympathetic resonance out of the
  render brings the model nearer in no class. A re-struck key keeps 0.8 of its old sound's power with the pedal
  fully down and about 0.4 with it part down (the model keeps all). Held by the pedal alone (29 % of the excess):
  not explained. Two renders of a piece are no yardstick for chance: in seven of the ten windows they follow one
  random sequence.
- **The release, one pass on single notes** (2026-12-11; `runs/spec_notes/rel_read`, `rel_pass`, scaffold
  `runs/spec_notes/scaffold74f`, the one to use from here; 2,414 new strikes in
  `data/pianoteq/steinway_d_dry_release2`, holds chosen from the 93 pieces' MIDI: 60 % of key-ups with the pedal up
  come under 0.1 s after the strike). The damper's curves had been read at velocity 40 alone. Read per hold on
  velocities 40, 65, 90: held-out notes outside the valleys between partials 2.20 -> 1.73 dB beyond a draw (the
  mark of 1.3 missed; a second take of the fitted notes already reads 1.48), the offset gone, held notes unchanged.
  In music (`runs/spec_music/map2`): a key-up alone with both pedals up 1.64 -> 1.04; with the sustain pedal part
  of the way down 3.25 -> 3.44, after the pedal's lift 4.03 -> 4.07: what is left of the releases in music is the
  pedal's, not the single note's. The single-note work is closed here (the owner: one pass; the soft pedal and the
  velocities between are left to the music, whose MIDI carries both).
- **Next (the owner, 2026-12-11): train on Pianoteq's music.** "We just need to choose approaches that reasonably
  are expected to work and try all of them ... maybe we start with the ones that require less and we move on.
  Because if we take the cheapest approach and see that it does wonderfully, maybe there is no strictly necessary
  reason to move on to the other ones." The candidates, cheapest first (section "how real music is to be
  modelled" below): the per-key numbers as they are; a damper with a position; the loss at a re-strike; tables or
  a network from zero; the ring. No one of them is preferred beforehand. The order after Pianoteq's music in mono
  (the owner agreed): stereo on Pianoteq, then MAESTRO. The design is checked before anything is trained (the
  owner: "training might be wasted, if we don't confirm that what is being trained actually makes sense").
- **A fault found by that check, mended without training** (2026-12-11; `runs/spec_music/design`, `again`): the
  model ended a note for good when the pedal first passed under 64, though the pedal is back within 0.3 s for 772
  of 1,045 lifted notes in the test windows and the note then rings on. With the damper acting only while it is
  down (`spec_model.Strikes.again`, off by default) and every strike of the last 120 s kept in a window's list:
  loss per cell on the ten test windows 0.854 -> 0.541 (a draw of the model 0.478), 84 % of the excess gone, no
  class worse; the notes the pedal alone holds, called unexplained above, were this fault (3.35 -> 1.53 dB). Left:
  the model about 1 dB too loud after a lift (Pianoteq's damper already touches a little above 64: 4-5 dB/s at
  64-79), the soft pedal's notes (over half of what remains), re-strikes. Not trained yet: one step on 20 training
  windows (4,417 strikes) costs 86 s (`pianonn/spec_piece.py`, `scripts/spec_judge.py`; 193 s before
  `runs/spec_music/cheaper`), and 2.2 times that with the damper's law (`pianonn/spec_damper.py`, built, at its
  start equal to the switch, not trained; planted on one window it was not recovered: `runs/spec_music/law`), so
  the three runs the owner chose (the per-key numbers alone, the damper's law alone, both) wait for a cheaper step
  (`runs/spec_music/paper`: the music path makes every member's waveform; the way being built keeps each cell as
  products of the partials' gains).
- **The damper's law trained on the music, first run** (2026-12-11; `pianonn/spec_gains.py`,
  `runs/spec_music/gains`, `runA`). With each cell kept as products of gains a step on the twenty windows takes
  4.05 s (the exact code about 177 s), a fit under 5 min; results are judged by the exact code. A planted law came
  back on twenty windows (contact 0.013-0.019 rms off, delays 12.3 / 5.4-6.0 ms for 12 / 6; 94 % of the way by the
  exact judge), all but the release's own gain: notes landing at one instant add their release sounds as
  waveforms, to 3.9 times the energy the model expects (a fault in the model's form, open). The music's law (two
  versions, two starts, alike to 0.02 from pedal 40 up): contact 0.90 at 40, 0.51 at 56, 0.49 at 63, 0.25 at 72,
  0.05 at 80, 0.001 from 88; delay 39 ms down, 0 up. Against the 378 part-pedal notes, opened after the judge:
  the delay right (40-60 ms down, 0 up), the contact right from 83 up and too high at 57-75 (0.49 for 0.25 at 63),
  the travel's form wrong. Test windows: loss per cell 0.5406 -> 0.5276 (a draw 0.48), a quarter of the excess;
  read in dB by class it gets worse (after the lift 3.39 -> 4.29), in 3.3 % of the places with 0.4 % of the
  loss's weight, raised over 3 dB where the model was right. Not adopted as it is. Runs B and C not started (the
  exact step for the per-key numbers is still 86 s). Listening pair: `samples/music_damper`.
  Read again (`runs/spec_music/runA2`): "too high at 57-75" above was a contact without tilt set against one
  with it. The law fitted to the part-pedal notes alone and the music's agree: contact within 0.1 from pedal 69 up
  at 125 Hz, 1 and 4 kHz (0.05-0.24 apart under it), tilt -1.7 at 125 Hz both, delay 30 ms against 41-50, 0 up.
  The notes' own law on the test windows reads 0.5314 and 1.86 dB beyond a draw, the music's (release sounds of
  one landing added together, one sound a pedal's lift) 0.5268 and 1.66, today's switch 0.5406 and 1.45: the
  quiet places raised are the model's fault, not the law's. Open: after a pedal's lift the model is 2-3 dB too
  loud from 40 ms to 0.6 s after the landing, with one note landing as with eight, though single lift notes are
  right to 0.5 dB. 378
  part-pedal single notes (`data/pianoteq/steinway_d_dry_partpedal`, `scripts/pianoteq_pedal.py`) are kept unread
  as the yardstick for the law the music teaches.
  The other two runs (`runs/spec_music/runB`, run): the per-key numbers alone (B) and with the law (C), a step 4 s,
  a planted change found back from two starts (0.84-1.02 of it). Test loss per cell, exact code: the switch 0.5415,
  run A's form 0.5268, B 0.5304, C 0.5218 (a draw 0.48; C stopped on its count of evaluations, not stalled, the
  starts 0.0035 apart). B and C are not adopted: the model's median place ends 0.8-0.9 dB over the recording in
  every class (0.14 before), dB beyond a draw 1.44 -> 2.56 (B), 2.23 (C); after a pedal's lift C 3.43, as the
  switch. Why is open: the session's guess is the sympathetic resonance these renders have; mine is the default
  loss's habit of settling too loud where the model misfits (`spec_notes/loud_map`), the level rising as much with
  the pedal up as down. One lag in place of delay and travel is worse (test 0.5290). Blind pair, the switch
  against C: `samples/music_keys/`.
  Three checks on it (`runs/spec_music/loudchecks`, run): both guesses hold, about half each. One volume alone
  under the default loss goes to +0.87 dB on the training windows and +0.57 on the test ones (the model's own draw
  -0.003; a planted misfit of 2 dB a key lifts it +0.26, of 4 dB +1.60); without the resonance (`render_off`)
  +0.17 on test; the mended loss (`spec_loss.Tolerant`, read roughly, test only) +0.17 with the resonance, -0.17
  without. Run B without the resonance: the median place moves 0.43 dB louder (0.79 with it), decays, damper
  factors and attack hardly move (+0.6 %, -2.1 %, +0.27 dB), and unseen music gains 4 % of its excess (training
  0.5232 -> 0.5094, test 0.5220 -> 0.5196): on Pianoteq the scaffold is of the same piano, so little is there for
  the keys to learn. Test window 2's 270 notes rendered alone under its own pedal lines sum to the passage (median
  within 0.25 dB; scatter 2-3 dB rms beyond a take's); against them today's switch is 4.1 dB too loud after a lift
  at the median (4.2-4.4 in the first 150 ms, 5.1 above 1 kHz): the miss is the single note's under a real pedal
  line. Take 2 of the music set is a near copy of take 1 in 7 of the 10 test pieces.
- **How real music is to be modelled** (agreed in chat 2026-12-10, nothing built). Every cell needs an expected level
  and how sure the model is. Three layers: what makes sound (each strike, the ring of open strings, pedal, damper and
  key noises, the noise floor: their levels add, notes meeting at random phase, `docs/interactions.md` 2); what
  changes a strike (pedals, dampers, a re-strike, which other keys are open: kept wide, per key pair with a prior);
  the way to the microphones. On the last the owner corrected a too simple form ("You've made it too simple in the
  past"): levels per partial, per channel and per session belong to the per-key numbers the music adapts, not to a
  shared tone curve; the hall's tail is its own part with its shape learned, per key with a prior, its scatter going
  into "how sure". To be tracked from the MIDI and the model itself (the owner: "let's add all that is needed"):
  each key's damper state at every moment, how loud each string still is, the hall's part of the past. The
  bookkeeping of free strings exists in `pianonn/ring.py` and `pianonn/stage2_ctx.py`. Not to be done: reading the
  hall's tail off MAESTRO's releases (it leans on notes that look isolated). Planted hall and noise on Pianoteq's
  renders only if they reflect a real recording (the owner is wary of planted tests).
  On 2026-12-11 the middle layer was thought through further (chat, nothing built). The owner, against a rule for
  re-strikes: "I don't want to start building rules for each case if we can avoid it, shouldn't we have network
  capacity to absorb it?" The loudness model has no learned part today, so nothing in it can absorb a context. The
  form proposed (mine; the owner: "like the idea, but let's think this through properly"): one learned part that
  starts at "changes nothing", for the three things that act on strings: a hammer on a string that already moves
  (the old sound per partial, with its scatter, the phase being unknown); a damper whose position is continuous
  (key, pedal value and path, sostenuto; each partial's decay for as long as it touches); the bridge (a free
  string's partial picks up whatever the model expects near its frequency, a strike's knock included; per key pair
  with a prior). The mechanism's noises and the room are apart. Its hard part: several of these act on the same
  cell and the loss sees their sum, so only their shape in time and contrasts in the music tell them apart.
  The owner on that: telling them apart is "more of a nice-to-have" than something the final sound needs; what
  counts is the sum on unseen music. Forms that exist already in the parked engine (read, not rerun): the pedal's
  lift and the damper's delay (`pianonn/physics.py` `pedal_lift`, `pedal_damping`, `damper_delay`), the loss at a
  re-strike per key (`restrike`), tables from zero (`pianonn/interactions.py`), a network that sees each sounding
  note's state and gives a gain curve per partial group over its life (`pianonn/residual.py`), the room and the
  two channels (`pianonn/room.py`, `pianonn/stereo.py`). The engine's networks gained 0.006 and 0.010 on held-out
  music; that was 30 minutes on a model far from the piano under a median-seeking loss, so it does not say what a
  network learns on this base (the owner: "that model didn't learn anything in general").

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
  at both keys on Pianoteq's render (`from_music.md` 9.8 at 8dffca3). So they are kept from Pianoteq (section 2);
  not ruled out: learned from the music if a model shows it can (the owner, 2026-12-05 and 2026-12-06).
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
- `docs/amplitude_model.md`: the amplitude proposal (second version, 2026-12-05), not built; superseded by
  `docs/player_plan.md`. Still cited from there: its 2 (the divisions), 3 (pattern and spread), 5b-5c, 6 (the data
  counts, references per window), 9 (the real-time figures).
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
