# State of the project (2026-12-02; the route now worked on: section 2a, 2026-12-10; where it stands and what is weak: sections 2 and 2b, 2026-12-13)

This is the only place the project's status lives. Other docs are records of what was built and measured; when the
direction or a result changes, it changes here. Labels as elsewhere: run, read, mine, the owner's (quoted).

## 1. The aim

A real-time piano player from MIDI that sounds like a real piano over the whole playing range: a few ms of lag, one
core of "a typical laptop from the last five years or so" (the owner, 2026-11-28). Realism, not a match to one
recording (the reset of 2026-11-11). More than one core may be used (the owner, 2026-12-19: "Probably all modern
computers have multiple cores. So we can spread the work smartly"); the lag stays a few ms.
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
- That word came on 2026-12-18. The owner, on `mm4` played in two microphones (`samples/stereo2`): "It's better
  overall. Though we're at a point where it's hard to tell just by ear. Which is a good thing. I think we can
  consider this a good alpha version"; "then we commit and move onto optimizing this for vst". So the sound as it
  stands (`runs/spec_music2/mm4/best.pt` through `pianonn/stereo_play.py`) is the alpha, and the work now is its
  real-time form. Left open on the sound, not blocking: section 2's stereo paragraph (the bass's late cells in
  `mm4`, the image learnt from the two channels, the player's width).
- The real-time form, first night (2026-12-18/19; builders' runs, the files and levels checked by the designer;
  nothing judged by ear yet; briefs `scratch/redesign/brief_live.txt`, `brief_vst2.txt`; today's render surveyed in
  `scratch/vst_scope/survey.txt`). The reference: `pianonn/live.py` (`scripts/live.py`, `tests/test_live.py`), `mm4`
  from MIDI events in time order with nothing from later; fed today's knots its rows equal today's to rounding;
  against today's render the largest octave is 0.7-2.0 dB an excerpt where two of today's seeds differ by 1.2-2.8
  (`scratch/live/differences.txt`). The engine: `vst2/` (an offline renderer, a standalone and a VST3, latency
  4.0 ms; the old `vst/` untouched), matching the reference part by part within about 1 dB by octave
  (`scratch/vst2/differences.txt`); excerpt 5 on one core of an i7-14700K: 16 % mean, worst 64-sample block 45 %
  on a P-core; 37 % and 89 % on an E-core (`scratch/vst2/cpu.txt`). Listening sets `samples/live1` (today's render
  against the live form; four rooms; pruning) and `samples/live1_cpp`. Found on the way, open: the damper law's
  row is chosen by the hold up to the landing, which a live player cannot know under the pedal (the stand-in, "the
  hold so far", moves late levels by 3.4-3.7 dB at the 95 % mark on the pedalled excerpts, worst 12.5 dB); today's
  context reads the pedal before or after a message that sits on a knot by a rounding accident, half each (the
  training saw that too); causal noise bands are late at the bottom (half the energy 200 ms after the event at
  25 Hz); the room's cost (2 paths 123 %, 4 paths 144 % worst block on the E-core), so one path wants to be enough.
  Two cores (2026-12-19, the builder's runs, `scratch/vst2/cpu.txt` "MORE THAN ONE CORE" and "TWO CORES"; brief
  `scratch/redesign/brief_vst2_cores.txt`; build `vst2/build_mt`, a "Cores" choice 1 | 2, default 1): the ring's
  grid step and the pedal's knots made on one worker, each applied at a fixed sample (pedal knots a fixed 8.0 ms
  late), so one and two cores give the same samples (55 of 55 stress renders byte-identical, checked by the
  designer from the hashes; AddressSanitizer clean). Excerpt 5 on an E-core, the audio thread: the pair 25 % mean,
  worst block 65-81 %; Even-1 31 %, 74-79 %. Fixed on the way, also in the one-core engine: the ring's last row
  played stack garbage after all-notes-off. Not built: the room's tail on the worker (the room is chosen by ear
  first). In the plugin since (2026-12-19, `vst2/build_plugin` rebuilt with all of it): a "Cores" control; and a
  fault mended: changing Cores or the room's form reset the engine's clock under the plugin's anchor, so every
  note after it sounded late by the time the plugin had run (the owner's "huge lag"; run, an offline plugin test,
  the control moved at 1.0 s: a note 1.0-1.7 s late before, on time after).
  The plugin's face rebuilt (2026-12-20, after the owner: the knobs "impossible to adjust", one or two cores "a
  settings option"; a builder's runs, the diff, logs and pictures read by the designer; the owner: "very good";
  build `vst2/build_ui`, `mm4` only, the engine untouched): three large knobs, Volume, Room (its lowest place is
  Off) and Touch (a velocity curve, `v' = 127 (v/127)^(2^touch)`, touch -1..1); behind a gear the second core (kept
  per machine, not in the project; on from 4 logical cores, one value for every open instance), a CPU saver
  (pruning at 50 dB, off by default), the room's form (Pair | Even, still to be chosen by ear) and the window's
  size. The parameters `cores`, `prune_thr`, `prune_floor` are gone; old saved states load. Run: `ui_snap` (a
  headless check of the controls and the saved state, `vst2/plugin/ui_snap.cpp`) 59 of 59; the offline plugin test:
  latency 194 samples at 48 kHz (4.04 ms, unchanged), a note after either switch on time. Not checked: the device
  dialog, any DAW. Changing the second core or the room's form still stops sounding notes (the engine resets).
  The keys' evenness (2026-12-19, after the owner played the plugin: "the keys don't really sound even. Some are
  louder than others ... also some are noisier than others"; `runs/spec_music2/mm4_level`, its row in
  `runs/README.md`; nothing trained). Run: every key alone through the engine at MIDI 40/70/100 (264 notes), the
  first second's A-weighted level against the median of its six nearest keys: `mm4` 2.27 dB rms (worst 6.7),
  Pianoteq's Steinway notes 1.20; it came in with `mm1` and does not follow a key's strike count. Mended without
  data: a key's level at the recording's place (`h.kd`, never played) beside the piano's own (`x.kl`); the data
  sees only their sum, so a solve moves level between them until the piano is even against its neighbours
  (`mm4_level.pt`: 1.23 dB rms, the attack 2.65 -> 1.45, the judge's cost unchanged). A second save with the decay
  evened too, one factor a key (`mm4_level_decay.pt`: 1-1.9 s 4.10 -> 2.09 dB rms, the judge's cost +0.0012): the
  keys heard as noisy were mostly notes that died early (keys 90, 94: 7-14 dB under their neighbours late; key 94's
  came with the generated keys). Open: which of the three is the alpha is the owner's by ear (plugin copies
  `Standalone`, `Standalone_level`, `Standalone_level_decay` in `vst2/build_plugin`, the old face; the two new
  ones checked through the offline renderer only); the noise's evenness (evening it without data cost the judge
  +0.0046: left for a training, the prior `noise_nb` built, not run); the levelling inside a training
  (`keylevel=N`, built, not run); the start's own unevenness (2.75 dB rms, another pattern); what a flat shift
  cannot touch (a key's level differing between strengths and windows, 1.78 dB against Pianoteq's 1.04).

## 2. The direction (the owner, 2026-12-02; the rule on what is kept from Pianoteq corrected 2026-12-04)

- **The target is MAESTRO's recorded Yamaha**: "if we get 95% close to the sound of the recorded Yamaha from the
  MAESTRO dataset, that's amazing" (the owner). The piano, that is; its stereo image, microphones and room need not
  be copied (the owner, 2026-12-17): "we don't necessarily want to just copy the stereo image of the maestro data.
  Same with the mics and the room - those were there just to facilitate the training. If we can create realistic
  stereo without learning it from maestro - power to us, right? Same with the room and the mics, if we now can modify
  them - that's an advantage." What data stereo needs at all is the open question its design starts from.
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
- **Every part is in the model before it is trained on music** (the owner, 2026-12-12, after the first trainings
  on Pianoteq's music were run without the ring and the keys paid for it): "of course we add everything
  beforehand". "Cheapest first" (2026-12-11) ranks ways of doing the whole thing ("tables, network, combo"), not
  parts to leave out. The steps on music, each with its design checked before and its result after, the next only
  after good results (the owner): another Pianoteq piano in mono, the same in stereo, then MAESTRO.
- **The test on another piano is piano B's music learnt from piano A's keys** (the owner, 2026-12-13, correcting
  the agent's "each piano goes through its own single notes first"): "That would mean we can't ever move onto
  maestro, as it has no single notes"; "because of that the real test is learn B music from A keys. Otherwise we
  don't show much". MAESTRO's Yamaha has no single notes, so its keys start from Pianoteq's and the music must
  carry them to the target. The Blüthner trained from its own single notes (2a) shows only that the method
  repeats on a piano that has them. The starting gap (run 2026-12-13, `runs/spec_music/bluethner_from_steinway`,
  nothing trained): the Steinway's keys on the Blüthner's ten test windows read 13.75 a cell, 3.08 with one common
  gain (+17.5 dB), against the Blüthner's own keys 0.580 untrained and 0.522 trained. The recording over the model
  runs from -11 dB at velocities under 30 to +9 dB over 90, and +11 to +13 dB over 4 kHz: the two pianos differ in
  level and brightness by velocity, and none of a key's numbers the music can move has a velocity axis (only the
  network's start change); tuning, the start's bands by velocity and the strikes' times are not the music's either.
  With corrections set by plain medians on forty training windows, no training (run, same folder, read 3): a shared
  velocity x band surface 3.64 a cell on the test windows, plus key x band offsets 3.42; about 2.3 of the 3.42 sits
  at 4-12 kHz in the first 160 ms of loud strikes (the Steinway's keys have 38 partials at 8-12 kHz, the Blüthner's
  324), the rest, about 1.2, is two to three times the Blüthner's own in every band and time. The fast step stayed
  within 0.007 a cell of the exact code at those numbers.
  The training itself has not been run; its design comes first. The owner on the design's form (2026-12-13, in
  chat, nothing built): compact shared tables are "too optimistic"; a training loop that takes hours of music "we
  have to do anyway"; the worries about a network carrying the piano's velocity response "might be exaggerated";
  and of today's network, which gets the key as one number: "We should definitely allow the network to learn non
  smooth transitions" (between keys).
  Where it stands at the end of 2026-12-13 (nothing of this designed or built; the agent's reading of the owner's
  words, for the next session to put to the owner): a training loop that streams hours of music with no store per
  excerpt; a network with a learnt vector per key in place of velocity-blind tables, with partials that can be
  added; and the start and the release made by the model in a form the music can teach, in place of replayed
  recordings (section 2b). The cross-piano read above settled nothing the owner had not already decided, and the
  owner judged it not worth running ("we're doing things that don't really need doing"): the training's own curve
  against the known answers (the Blüthner's own keys 0.58 untrained, 0.52 trained) is the check. Not to be done:
  retraining the Blüthner on the mended timing, a new listening set of it. Stereo waits behind this
  (`runs/spec_stereo`: the two-channel cost is built and tested, the design is not written; run on the Blüthner:
  a left/right ratio per mode leaves -33.9 dB of the right channel, one per partial -14.2 dB, and at v10-30 only
  about -5 dB).
  The letters used in chat that day for the forms of cross-piano learning: A compact shared tables (a velocity x
  frequency surface, per-key band offsets; about 1-2 thousand numbers; the owner: "too optimistic", and the
  median read above agrees), B a network in place of the tables, C full per-key tables by velocity (9-34 thousand
  numbers; the owner: "where's the real advantage"), D the streaming loop; "B and D" is the owner's route.
  Proposed by the agent with it, not decided: the network also gives the attack by velocity and an onset delay;
  delay and tuning found by scans, since they are not gains; before the real training a planted piano through the
  same loop (a jump in velocity, per-key colours, top partials removed, a gain per piece, a velocity warp).
  What the music holds (run, `scratch/bl/coverage.py`): the median key's strikes by velocity band (0-30, 30-45,
  45-60, 60-75, 75-90, 90-105, 105-127) in the Blüthner's 27.4 h: 211, 728, 1326, 1916, 1842, 532, 16 (keys
  96-108: 1-37 in all); in twenty minutes 2.6, 8.8, 16, 23, 22, 6.5, 0.2; in all of MAESTRO (198.7 h) 1699,
  4940, 10358, 16210, 15852, 6530, 513.
  A redesign was drafted and put to the owner in chat (2026-12-13, later session; the whole not approved; its
  first step, the evaluator, built on the owner's go-ahead, at the end of this paragraph):
  every sound from a generator the music can move (a partial's modes times a curve of gain and phase turn from
  the hammer on, a body of modes shared by the keys and struck by every event, shaped band noise, the ring), no
  recorded start or release, one evaluator made from the current numbers. The reads behind it (run, CPU,
  `scratch/redesign/*_log.txt`; 13 keys at velocities 30, 60, 100 on each piano; upper bounds fitted to the takes
  in waveform, no player): a gain per partial at knots 0, 1, 2, .. 512 ms after the hammer leaves a median
  18-28 % of the take's energy in the first 10 ms on the Steinway (15-21 % on the Blüthner at v60 and v100) and
  8 % (5 %) at 10-40 ms, 16-21 % of the knots coming out negative; with a turn of phase per knot 5-7 % and 3-4 %,
  but on keys with many partials that is the fit's capacity: keys 84-96 (2-8 partials) still leave 10-35 % in the
  first 10 ms, little of it under 250 Hz. From 40 ms on about 1 % of the take is left, 73-77 % of it under 250 Hz:
  a knock whose peaks sit at the same frequencies for every key of a piano (keys 60-104; Steinway 56-64, 94-98,
  124-126, 157, 166, 208 Hz; Blüthner 53, 66, 70-78, 90-94, 106, 116 Hz; log spectra between keys correlated
  0.61 and 0.56; 24-35 dB down from one 290 ms stretch to the next; energy as velocity^2.3-4.2 and ^3.7-5.4). On
  the Blüthner's soft strikes it comes before the string. The release's recorded sound after the longest hold is
  that same ring (70-76 % under 125 Hz, the same peaks for every key, nothing at the key's partials); after the
  shortest holds it is 15-25 dB louder and partly at the key's partials. Over the 12 table velocities one inner
  pattern holds 90-95 % of a partial's energy, two 98-99 %. An outside agent's review of the draft (read, its own
  CPU runs): the present kernels are an FFT per strike and filter, not closed form per cell, and the exact code
  takes 4.3-8.9 s a window, so the speed of an evaluator without stored products is unproven; a first read of
  the start (its energy near the bank's partials) was circular, the start holding the modes' negative. The
  evaluator was then built (run, `runs/spec_eval/proto`; `pianonn/spec_eval.py`; nothing trained with it): every
  cell's expected level in closed form from the current numbers, nothing stored per window; against a rendered
  reference median |dB| 0.002-0.018 on six 30 s windows of the Steinway's music, no class beyond 0.3 dB; a window
  with its gradient 0.10-0.77 s (0.34 s on average, 0.12 s on a fifth of the cells; 126 s before the speed work).
  My own check of it (run, CPU, `scratch/redesign/eval_check*.py`; one synthetic strike with a hard click, n
  21,261 coarse cells): it agrees with the whole Gaussian filter (largest miss 1.25 dB); the loss's own filters,
  cut at +-4 sf, ring before a hard click (about 500 cells read a median 5 dB, up to 21 dB, over the floor where
  the signal is silent), and the images at negative frequencies, which the evaluator leaves out, are 0.46 dB of
  the mean level in the first 10 ms there. Neither is measured on a real take yet. The owner on its marks
  (2026-12-13): today's 0.51 a cell on the Steinway's music is not a mark for a generated model ("dunno if we're
  ever gonna get to 0.51. Because - it was literally copying the sound from the recording for parts of it"): it is
  reported beside, with today's model's replays switched off as the other end. And for the cross-piano test the
  owner proposes a second render of the Blüthner's music with the interactions exaggerated ("symph resonance set
  very high etc ... It'll be easier to evaluate if they transfer + the two instruments become more different");
  not rendered yet. Its second step was then built (run, 2026-12-13, `runs/spec_gen`, SUMMARY at the end of
  `d_final3/log.txt`; `pianonn/spec_gen.py`; not adopted; heard by the owner 2026-12-13: faulty, a "synth whip"): the Steinway's single notes from learnt
  numbers only, nothing replayed, one network on 88 keys. On 2,527 clips never fitted, median |dB| generated /
  today's scaffold with its replays off / today's scaffold: 0-10 ms 2.25 / 7.43 / 0.45, 10-40 ms 1.28 / 1.96 /
  0.30, 40-600 ms 0.64 / 0.88 / 0.21, from 0.6 s on and after the key-up within 0.04 of today's; velocities never
  fitted read as the fitted ones. Open: the start (the fitted take itself costs 1.91 a cell at 0-10 ms; the modes
  start as a step), the network telling keys apart too little (worse than free numbers on the same 12 keys), and,
  in the listening files as written (my read, `scratch/redesign/set_check.py`), sound before the note-on (-54 to
  -79 dBFS, the top keys starting 9-15 ms early) and a start 10-45 dB too bright over 2 kHz and 5-16 dB short
  under 250 Hz. On the way the evaluator's gradient was found wrong for steep curves (|q| > 100, single
  precision) and mended, and on real takes the filters' cut at +-4 sf does not matter (`runs/spec_gen/cut`).
  2026-12-14 (run, the record `runs/spec_gen/f_fix/log.txt`; sets `samples/gen_notes5_bench`): the work is on
  four bench keys (37, 60, 92, 108; the owner: no 88-key fit while clear faults remain; the gate back to 88 keys is
  the owner's ear on these, key 60 first). Where the form cannot make what a take holds, the loss's steep charge
  for a miss drags the nearest part up to cover it (a low thump, an extra knock: heard); a two-sided cost on
  pooled cells (`cost=logsqc:4`) removes it (plants: cover +30 -> +8 dB; the owner on `r1sym`: "knock gonbe,
  attack still not quite right"), and under it a part that starts at nothing stays there, so every part starts
  from the takes' own levels. Open: the form's attack. The takes' own knock, read where no partial lies (keys
  92-108 under 1 kHz; mine, CPU, `scratch/redesign/knock_read.txt`, `knock_peaks.txt`): one waveform a key,
  the same from take to take (0.99-1.00) and from velocity 30 to 127 (0.92-1.00; only its level and delay
  change), like the neighbouring keys' (0.95-0.99) and unlike keys 8 apart, ringing on shared lines for 60-90 ms;
  the form's body has free levels and phases per velocity and was fitted one key at a time. The owner on
  `r4c` (2026-12-15): "it's pretty good. I like it. It's not even the attack now that catches my attenrtinon.
  Maybe the overall tone is different. But we're reaching places where I find it difficult to judge on single
  notes"; and, away for the night: "after the planned fixes, you can move onto music. unless you see issues
  yourself/ what I flagged". Bench round 5 (run, 2026-12-14/15, `runs/spec_gen/f_r5*`, the record in
  `f_fix/log.txt`; fits on the first 0.6 s with the later cells thinned, 3-6 min a key; IS a cell on an unseen
  take, mean of 12 notes, `r4c` / `r5a`): 0-10 ms 14.7 / 0.73, 10-40 ms 10.7 / 0.97 from the start procedure alone
  (the noise awake); the body tied over velocity (`r5b`) and a rise law (`r5c`) equal on the cost that trains and
  scattered on the IS read, built and off, not heard. Faults found by reading the rendered sets (mine, CPU,
  `scratch/redesign/tone_read*.txt`, `hiss_read.txt`) and mended in the cost, the form or the procedure: the
  pooled cost's bias term was 3-4 % off on pure noise (calibrated on rendered noise: `logsqk`); the start
  procedure read the takes with the cost's floor in them and started empty bands 10 dB under it, a hiss the cost
  cannot see under its -74 dB floor (5-11 kHz at -75..-79 dBFS where the take holds -100..-104, the same at v30 as
  at v60; now each knot starts from the take's level over the floor in its own window, and the audit reads the
  render against the take under the floor); a body mode rang on key 60's partial 2 like a string (523 Hz, Q
  550-820; the fit turned the partial down and in the render the two cancelled: the partial 5-8 dB under the take;
  the body's Q is now capped at 200, the takes' knock modes having Q 11-150); the partials' curve ended at 512 ms
  (knots to 4096 ms added). The form named for the 88 keys: `r5a`'s with those four and 48 shared body modes;
  fitted as `runs/spec_gen/d_r5` (run, 2026-12-15; the start procedure 43 min, 4,700 steps in 3.5 GPU-h, capped,
  not stalled; 0.2018 -> 0.1808 a cell on held-back clips). On the 2,527 clips never fitted, median |dB| by region,
  `d_r5` / `d_final3`: 0-10 ms 0.98 / 2.25, 10-40 ms 0.87 / 1.28, 40-600 ms 0.54 / 0.64, 0.6-6 s 0.16 / 0.16; on the
  four bench keys the network is level with each key's own fit by the cost that trains except the first 10 ms on
  keys 92 and 108 (0.63 against 0.50 on key 108). Not heard by the owner. What reading the set found
  (`samples/gen_notes_d_r5`; mine, CPU, `scratch/redesign/set88_*.txt`, `top_*.txt`, `late_takes.txt`; the fix
  session's reads in `scratch/spec_gen/r5/`): (1) the strings of keys 92-108 have no dampers and ring when a top key
  is struck (lines at the other top keys' partials, the same in every take, -44..-57 dB re the struck partial; a
  third of the energy between key 100's partials above 2 kHz); the note model has no part for it, the noise stands
  in and ends 4-8 dB short on keys 97-106 at v70 and over: it belongs to the music model's ring, those strings
  always free; (2) the bank, cut at -54 dBFS, lacks partials today's model had only through its replayed start (97
  entries over 88 keys x 4 velocities, 64 at v100-127, the loudest -62 dBFS; key 100's partial 2 13 dB low): a step
  added to the procedure finds a missing or misplaced partial from the takes (35 rows added, among them the
  fundamentals of keys 28, 31, 38; 3 replaced; a planted partial back at its frequency and decay), a resumed fit
  with them is running; (3) by energy the model is 0.25-0.5 dB under the take over the attack, the rest of the
  read's "too quiet" being single cells that dip; (4) under the two-sided cost the noise parts step out and the
  body's pulse carries the knock; the damper's thump after the key-up (keys 52 and up, -76..-93 dBFS in the set,
  at the cost's floor) is not generated; (5) a render is one strike of ten members, six of them neighbouring
  velocities' strikes: 8 of 264 notes drew one whose partial dies 8 dB or more under this velocity's takes late,
  the expectation being right: late misses are read against the expectation or several seeds; (6) 40-80 Hz at
  40-150 ms is 3-6 dB short on key 60 (the network moved its low body energy to 91-94 Hz), left. The music stage
  (step 3): brief and a first plan in `scratch/redesign/brief_music.txt`, `plan_music.txt`; the evaluator and the
  generator do not yet fit together for music (a build before a training). Since then (run, 2026-12-15): the
  resumed fits `runs/spec_gen/d_r6` (the found partials) and `d_r7` (the last; set `samples/gen_notes_d_r7`, heard
  by the owner: "everything sounds decent", key 108 "less bright / full" and "it dies earlier (no ring) and instead
  we hear noise": its fundamental 3-6 dB low at 0.1-0.4 s, the rest at the take's level but noise where the take
  has the free strings' lines). Three faults found on the way, none audible in a 6 s note: a law's first knot bent
  the gain curve before the key-up (mended, `FORM up_zero`); the cost `logsqk` settles 0.6-0.9 dB too quiet
  because it counts only noise as chance (a cost with each patch's own variance in `pianonn/spec_cost.py`, its GPU
  check not yet run); and the prior against the hiss (`pull=10`) charged every partial for sounding after the
  key-up, so `d_r5`-`d_r7`'s damper law cuts the low partials off after holds under 1 s (the fundamental falls
  35-63 dB in 20 ms against the takes' 2-3 dB; 69-88 % of partials 1-3 at holds of 35-300 ms): every listening set
  and end read used 6 s holds. The music session (`pianonn/spec_music2.py`, plan `scratch/spec_music2/plan.txt`,
  started 2026-12-15) took the law from its start with the short holds filled, on a copy
  (`runs/spec_music2/law`). The first training on the Steinway's music from generated notes, nothing replayed
  (run, 2026-12-15, `runs/spec_music2/m1`, 40 training windows, 11.6 s a step, stopped by hand at step 400, the
  unseen windows flat from step 150): on the ten unseen windows 0.523 IS a cell (0.667 untrained; its own draw
  0.489), against 0.542 for today's model with its replays, 0.510 for N2b_on with its replays, and 8.47 / 3.84 for
  those two with the replays off; dB beyond a draw 0.95 (untrained 1.96); behind today's model only after a key-up
  with the pedal up (1.21 against 1.06). Heard by the owner blind beside today's model (`samples/gen_music_m1`):
  "it's very good. I will not claim that it's the same, but we definitely shouldn't spend time polishing, because
  this is not the end goal. At this point, we can move on onto a completely different piano". Known and left: keys
  102 and 105-108 are never struck in the training windows; the render is over the recording under the cost's floor
  above 8 kHz (median -92.5 against -112.5 dBFS); the law's start gave each partial one average decay (a per-mode
  start built, `FORM law_modes`, off by default, 0.1844 against 0.1883 a cell on 80 held-out releases). The
  single notes are closed: no further mends unless the music shows the notes hold it back. Step 4, the
  exaggerated Blüthner's music from the Steinway's keys (`runs/spec_gen/d_r7_modes`) with note times moved as
  MAESTRO's are (brief `scratch/redesign/brief_bl.txt`): one training (run, 2026-12-15/16,
  `runs/spec_music2/bl1`; 60 training windows, 450 steps of everything at about 31 s a step, stopped by the clock,
  the last 150 steps gaining 0.004; the notes' network adapting through each key's vector and its last layers, a
  gain, damper speeds, tuning, the ring's decays, per-key tables at 6 dB). On ten unseen windows, dB beyond the
  model's own draw: 7.92 untrained, 2.02 trained with the given times, 1.57 with times found (the Steinway's own
  music with exact times: 0.95); IS a cell 19.4 / 0.76 / 0.58 (its own draw 0.50); worst before a strike (3.04)
  and under 125 Hz (2.57). Note times found by scanning the cost with the model (known answer first: on the
  Steinway's music with `m1`, 2,917 planted moves come back from 4.6 to 2.8 ms rms without bias, keys 76 and up
  1.2 ms, 97 % of the scatter's cost recovered): on the Blüthner's test windows 4.32 -> 2.76 ms (half the 16-84 %
  range; keys 76-87 0.64 ms), chords without bias, the bass little or not at all; a sweep on a model that is still
  wrong makes times worse, so it waits until its own moves lie within 18 ms. From the music alone: the damper
  0.57 times the Steinway's speed (the render's 0.42), keys 89-91 undamped as on this piano, a gain of +6.0 dB.
  Tuning by scan: keys 69 and up placed (34 of 40) and tuned by gradient; both whole-keyboard scans made the stall
  windows worse and were undone, keys 21-68 staying at the Steinway's (the two pianos are within about 2 cents
  from key 33 to 92, so that cost little); bass keys run to the scan's edge unless their levels are refitted.
  Left: the busiest window (1,260 strikes) never fitted the card; one time sweep only; partials the Steinway
  lacks not added. Listening set `samples/bl_music_bl1` (the recording and the model, open); heard by the owner 2026-12-16: "it's pretty good". Next is step 5, MAESTRO in one channel: reads of MAESTRO 2018 are in `scratch/maestro_reads` (run: the room's decay 1.9 s at 125 Hz-1 kHz falling to 1.15 s at 4-8 kHz, also from the late part of gaps alone; the floor coloured, +37 dB at 31-62 Hz to -11 dB at 8-12 kHz about white -74 dB, set by recorded file; the soft pedal down on 32 % of strikes, the sostenuto's latch needed for 0.01 %; no drift between MIDI and audio; the untrained Steinway 1.405 a cell on ten windows, 0.93 with a gain, the room and an octave colour; the ring freed for 30 steps takes 6 dB of the room's level). The owner
  approved the design on 2026-12-16 and it is built and trained (`runs/spec_music2/mm1`, code in
  `pianonn/spec_maestro.py`, `scripts/spec_maestro.py`): ten unseen windows of two pieces, beyond a draw 5.03 dB with
  only gain, colour and room set, 0.95 trained, 0.56 with the note times searched in those windows; training stalled
  at step 450-500. Left (run): the first 80 ms of a strike 0.9-1.9 dB, under 125 Hz 1.4, after releases 1.1-1.6, the
  model about 0.5 dB loud. The early set was heard by the owner 2026-12-16: "It's actually quite impressive where we've
  got. Though yeah, some notes don't sound quite right"; the final set `samples/mm1` 2026-12-17: "I can only say that it's not 100% the same".
  Trained on twice more the same day (run; rows in `runs/README.md`). `mm2`, the faults mended: level with `mm1` by
  ear ("I think I can't tell the difference. Tbh it's already very good"). `mm3`, the room a bank of five fixed fades
  and the notes' late noise held at the start's: unseen music as `mm2` (0.3155 against 0.3156 a cell), the hiss of
  the undamped top keys 3-24 dB lower 1.5-2 s after a strike, the owner's "Amazing". The music leaves nearly all of
  the room in the 1 and 2 s fades. Left: after 640 ms slightly worse than `mm2` (1.25 / 1.86 against 0.99 / 1.66 dB
  beyond a draw), stopped by the clock while still falling; key 24's damper slows to about half the Steinway's in all
  three runs, the cause not known. Eight demonstrations of known piano behaviour: `samples/demos_mm3`
  (`scratch/redesign/demos.py`). Next: stereo, its design first.
  Stereo (2026-12-17/18; throwaway renders of `mm3` in `scratch/stereo/` and `scratch/seat/`, nothing trained; the
  owner's blind listening, one listener, mostly one excerpt): the piano split between two microphones by a simulated
  soundboard, in the room `mm3` learnt, "sounds good", ahead of the one-channel work; `mm3` dry in one channel
  preferred to Pianoteq's dry Steinway; a made small room of box echoes the worst wherever it appeared ("hollow",
  "underwater"), the same room as a smooth random tail better, no room worst; removing the microphones' phase
  differences mildly worse; repairs for what (L + R) / 2 took from the levels not told apart. The player's seat
  tried and parked (heard as wrong; never tested with a sound room). No recordings were needed for any of it. Built
  (brief `scratch/redesign/brief_stereo.txt`; `pianonn/stereo_play.py`, `scripts/stereo_play.py`): a two-channel
  player for `mm3` at the audience's place with smooth rooms that can be changed (`as_recorded` = `mm3`'s learnt
  room, `small`, `hall`, `none`); listening set `samples/stereo1`, not yet judged by the owner. Read on that set
  (run, 5 excerpts): the model 1-3 dB under the recording from 500 Hz to 8 kHz, which is what (L + R) / 2 took from
  the recording there (2.1 / 1.8 / 2.5 / 2.5 dB by octave); the recording's 8-12 kHz is its hiss, not the piano
  (with the learnt hiss on, the model is 1.2-2.2 dB under, 2 excerpts). `mm4` (brief
  `scratch/redesign/brief_mm4.txt`; switch `two=1`): the same one-channel cost on the mean of the two channels'
  cell powers, so the piano's level is no longer what the sum left; no image is learnt. Known answer (`mm3` played
  by the stereo player, 4 windows): the cost's least sits +0.08 dB from the truth, against -2.57 dB for the sum;
  leaves out MAESTRO's real image. Run 2026-12-18 (`runs/spec_music2/mm4`, 163 steps, 2.0 GPU h from `mm3/best`,
  stopped by the clock while still gaining; the baseline `mm4/base` is `mm3`'s piano with only the recording side
  refitted, 52 steps, stalled): unseen music 0.190 a cell against the baseline's 0.217 (10 windows). The notes
  moved: partials at 1-4 kHz up 1.3-1.5 dB (median; 88 keys), with the colour 2.3-2.5 dB, which is what the sum
  had taken. Worse than the baseline below 250 Hz, most in the late cells at 125-250 Hz (0.631 -> 0.838, above its
  own start 0.759): open. "dB beyond a draw" reads 0.00 for both under this target (the judge's draw is one
  channel): it cannot see the difference. Listening set `samples/stereo2` (`mm3` against `mm4`, blind): the owner
  heard `mm4` as "better overall", hard to tell apart by ear (one excerpt named, excerpt 5; `mm4` is 0.7-1.1 dB
  louder in the set). Not built: reading the image from the two channels (scoped and reviewed 2026-12-18; the
  smallest first step would be a linear read of each key's partials' ratios with `mm4` held, on the player's
  render first).
- **The order from here** (the owner, 2026-12-15): no polishing of the Steinway's music ("polishing steinway
  achieves little"): "we see if we can learn from music rather than individual notes and then move directly onto a
  very different piano (Blüthner exaggerated)"; "All these res on/off etc gotta go. only different piano is
  diagnostic really. This will reveal a ton of issues." Then imprecise timing: "when we do Blüthner, we also do it
  with slighly shifted onsets to simlate Maestro. The goal here is probably either (a) ensuring the model can
  ignore it and learn or (2) using something to accurately align midi to the recording before training. After that
  if it all succeeds, we do room and floor for Maestro and do Maestro in mono. Only then stereo once everything
  else works". So: one training of the Steinway's music from generated notes and its listening set; the
  Blüthner's music (a render with the interactions exaggerated: `data/pianoteq/bluethner_x_dry_music`, its settings in `GAIN.txt` there) from the Steinway's keys, with exact
  and with shifted note-ons; the room and the recording's floor, MAESTRO in one channel; stereo last. Checks that
  need Pianoteq's switches (the resonance off, the pedal moved alone) are no longer marks.
- **A training is judged by its sound on unseen music, not by which part produces what** (the owner, 2026-12-12):
  "In the end of the day, it's about an accurate final sound. So it'd only matter if that forced the synth into a
  false optimum"; "our loss doesn't care about what model component produces what part of sound, so how would we
  even solve it your way on anything but Pianoteq?" A part's share of a sound is a reading that may explain a
  miss, not a mark.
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
  Wave2Midi2Wave-class model trained for dozens of GPU hours (the owner; 3), and with it any neural waveform
  generator, also for the sound the synth's parts leave out (the owner, 2026-12-12: done in this repo and
  abandoned; "it requires a huge network and hundreds of hours of training. And then it can't really be real
  time").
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
  a network from zero; the ring. No one of them is preferred beforehand. (Read wrongly as parts to add one at a
  time, cheapest first; corrected by the owner 2026-12-12, section 2: the whole model first, the cheapest way of
  building all of it.) The order after Pianoteq's music in mono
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
  Step 1 of the owner's ladder (`runs/spec_music/mended`, run, 2026-12-12). The 4.1 dB above was the read's own
  doing (only cells loud in the model): on cells loud in either, 0-0.6 s after a lift, the note over the model is
  +0.9 dB under today's switch, +0.3 under the single notes' law, -2.6 under run A's law (157 notes; a draw reads
  -0.5): the damper's form is not at fault, the law learnt from the music damps too lightly. Left after a lift:
  under 250 Hz a sound per note the model lacks (+4.5 dB before the lift, +20 to +24 after), over 4 kHz the note
  ringing on from 0.15 s; what they are is not yet read. The mended loss (`spec_loss.Tolerant`, sums, one s) in
  the fast step at the same cost: on every cell the model's own draw -0.06 dB, a planted 2 dB a key +0.08, 4 dB
  +0.67 (+0.29 over where a cost even in dB goes; cause not found); on the cells the fast step samples the marks
  are missed (few readings a patch). Run B without the resonance under it: the median place moves 0.00 dB (0.43
  under the default loss), by weight 1.28 dB beyond a draw (today 1.38). Counted for the whole model: 8,166 pairs
  of partials within 2 Hz, 847 heard 60 s or more; the ring in energy a step two to four times longer (estimate).
  Read once more with the floor in the model's strike (the +0.9 / +0.3 / -2.6 above were without it): -0.9 dB
  under today's switch, -1.3 under the single notes' law, -3.7 under run A's (n 408,301 cells; a draw -0.5);
  nothing left above 4 kHz; 2-5 dB too loud in the first 150 ms after a lift above 250 Hz. The low sound is not
  the ring (0.4-0.9 dB between the renders with and without the resonance): a knock's tail from the strike on,
  29 dB over the floor, that the dampers do not touch. Whole patches sampled (a fifth) meet the loss's marks on
  the cells the fit reads (draw -0.06, 2 dB +0.08; 4 dB +0.66 for a heard mean of +0.39, the rest being misfit
  inside patches of several keys).
- **The whole model, built, not trained** (`pianonn/spec_whole.py`, `runs/spec_music/whole`, run, 2026-12-12; the
  owner's "everything beforehand"). Every part behind a switch, starting where it changes nothing: the mended
  loss on whole patches; the sostenuto latch; a factor on a key's old sound at its next press; the ring of the
  free strings in energy with a strength for each of the 8,166 pairs of partials within 2 Hz (from 0, a prior to
  the key pair's and the receiving key's) and one width; a level per struck partial by how many matching strings
  are free; noises by band and time for key-down, pedal-down, soft and sostenuto pedals; the soft pedal per
  partial; the damper's law free from today's switch; a network (9-16-16-1, output 0, off) that sees a
  strike-partial at the strike. At its start it reads as today's model (8e-7 of a cell, exact code), gradients
  hold; a step 12 s on the twenty windows. As built it falls short of the design in two places: no change of a
  partial's decay by context (level only), and the network acts at the strike only. (The fast step's gradient for
  the old-sound factor, 65-95 % off in one window, is mended: 2 % off at the start, 13 % with numbers moved.)
- **The whole model's first training on the Steinway's music: not adopted, step 3 not passed** (`runs/spec_music/whole`,
  run, 2026-12-12; the network off; neither fit reached its stall: 165 and 171 evaluations, capped by the GPU
  budget). Ten test windows, exact code, against today's switch on the same render. Without the resonance
  (W-off): loss 0.5220 -> 0.5057, mended cost 0.0515 -> 0.0477, beyond a draw by weight 1.38 -> 1.11 dB, after a
  pedal lift 3.07 -> 2.05. With it (W-on): 0.5415 -> 0.5125, 0.0539 -> 0.0496, 1.26 -> 1.12, 3.01 -> 2.35. About
  three quarters of the training gain carries to unseen windows. What is wrong: "before the strike" gets worse in
  both (1.24 -> 1.82, 1.17 -> 2.30 dB); the ring gives 58 % of the sound the resonance adds (87 % at 1-4 kHz, 15 %
  under 250 Hz where it adds most) and the rest is taken by levels, the attack, the key-down noise and the law;
  the ring grows as large without the resonance (2.1 % of the level) as with it (2.0 %); the ring and the noises
  were still creeping at the stop. The marks: the loudness mark was set wrongly for W-on (mine: the resonance
  itself lifts the recording 0.24 dB at the median place; against a draw today's sits 0.21 dB too loud, W-off
  0.25, W-on 0.27), and the resonance mark hung on how a draw treats the ring's energy. The reads after (run, same
  log, nothing trained): training's own drift is 0.01-0.03 dB; with the ring drawn as partials a draw reads as
  today's (0.478) and W-on's excess is 0.034 a cell against today's 0.044 without the resonance, but the ring put
  back to its start costs W-on only 0.0019 a cell where the resonance costs today's model 0.0195 and the noises
  put back cost 0.0119: the noises took the resonance, and they are what makes "before the strike" worse (put
  back: 1.58 -> 0.97, 2.14 -> 1.41 dB). The law carries most of the gain (put back to the softened start: +0.052 /
  +0.081 a cell). Of what the resonance adds (+3.7 % of the level by weight; it builds from +2.8 % in the 50 ms
  after a strike to +23 % after 1 s), 93 % lies where a free string's partial has another key's sounding partial
  within 2 Hz (89 % under 250 Hz), so the pairs stay; why the ring gives only 16 % under 250 Hz is not known.
  W-off's ring buys nothing by the mended cost. The groundwork (run, same log): Pianoteq's sustain pedal sounds
  going down and coming up alike (under 125 Hz up to 210 x the floor's level at 40-80 ms), the soft and sostenuto
  pedals make no sound, and the model had no pedal-up kind; the knock between a key's partials on single notes
  does not fit one table for all keys x velocity squared (by register +9 to -12 dB, energy as v^2.5-2.7, takes
  repeat to 0.1 in log); the ring fitted alone from W-off's end reaches the low band only with its ties four
  times looser (82 % against 30 % of the added sound) and puts in more than the resonance adds elsewhere (120 %,
  186 %), its width x5.3. Decisions for the next W-off and W-on (mine, the owner away): a pedal-up kind; the knock
  fitted on single notes against the single-note model first (it is part of a single note's sound, the
  scaffold); the ring's strengths in log under one free overall strength (keys, key pairs and pairs deviate
  from it), its width held tighter. The second piano waits.
  The retraining with those (run, 2026-12-12; W2_off 97 evaluations, W2_on 86, both to their stall; the ten test
  windows, the exact judge; the pedal tables still started from the pedal moved alone): the knock needed no
  build, the single-note model already holds it (held-out takes and velocities miss by 0.4 dB at most), so the
  key-down row is held at 0. Loudness against a draw +0.21 / +0.24 dB (today's +0.21): met. Without the
  resonance: loss 0.5220 -> 0.5056, beyond a draw by weight 1.38 -> 0.67 dB, after a lift 3.07 -> 1.71, no class
  worse: met. With it: 0.5415 -> 0.5162, 1.26 -> 0.79, but before the strike 1.17 -> 1.80 (the damper law and
  the keys' numbers take the resonance): missed. The ring gives 109 % of what the resonance adds but 31 % under
  250 Hz, costs 0.0029 a cell put back (the mark 0.0098), and is 5.8 % of the level on the render without the
  resonance: missed; it fits something both renders have. Step 3 still not passed.
  The pedal noises are now learnt from the music, from zero (the owner, 2026-12-12: "yes, switch pedal noises
  to from the music, from zero"; my decision to start them from the pedal moved alone was dropped: MAESTRO has
  no pedal moved alone, and no run has shown that the music cannot teach a pedal noise); the pedal moved alone
  is only the answer the learnt tables are compared against. No prior on those rows beyond non-negative (mine:
  a prior towards nothing cannot bite on what soaked, worth 0.00005 a cell, without forbidding the true table,
  worth 0.0012). W3_off with that (run; 132 evaluations to its stall; without the resonance): on the test
  windows it reads as W2_off (loss 0.5057 against 0.5056, beyond a draw 0.72 against 0.67, before the strike
  1.37 against 1.24, re-strikes 0.73 against 0.62, after a lift 1.71 both), but the learnt rows are not the
  pedal's sound: a quarter of the pedal-alone fit where that is loud (0.13-0.42 of it in the first 0.3 s under
  125 Hz, 0.5-1.1 at 0.6-2.6 s), and the fit put in their place costs more (+0.000047 a cell in training).
  What the ring fits on the render without the resonance (W2_off, 5.8 % of the level): a few pairs (12 hold
  59 %), fifths 49 % and octaves 44 %, partials of two keys within 0.02-0.4 Hz, most into key 53; put back it
  costs 0.0011 a cell; what it is, not checked (a guess: coinciding partials of keys struck together adding in
  step where the model adds energies, or a coupling in Pianoteq apart from its resonance). Why the ring gives
  31 % under 250 Hz with the resonance: not its form (a low pair delivers 0.60 of its sources' energy per unit
  strength, 0.39 at 250-1000 Hz); the lighter damper law and slower decays took the low band first (the
  recording over W2_on with the ring put back +0.08 dB there, today's +0.61). W-on not run again.
  Step 3's marks restated (the owner's yes, 2026-12-12; section 2): on the ten test windows, (1) the median
  place against a draw no more than 0.1 dB louder than today's +0.21; (2) the loss and the mended cost under
  today's, dB beyond a draw lower over all, no class worse than today's by over 0.1 dB. The ring's share of the
  resonance is a reading, no longer a mark. By these: W2_off passes; W3_off (pedal rows from zero) and W2_on
  miss on one class, before the strike (1.24 -> 1.37; 1.17 -> 1.80). Its cause in W2_on, read by putting one
  group back to W2_off's values (run): the attack's level and the damper law together, neither alone (att
  1.54, the law 1.60, both 1.34; the model over the recording there +0.34 -> +0.15 / +0.06 / -0.15 dB; the law
  put back costs the loss 0.0091 a cell); decays, damper factors and levels nothing; 0.17 dB of the 0.63 not in
  these groups. W3_off's 0.13 is not the pedal rows (W2_off's put in: still 1.37); cause not found.
  Next (the owner, 2026-12-12): the network built properly (as built it acts at the strike only; the design
  agreed in chat: no sound of its own, it sets through time each struck partial's starting level, decay and the
  damper's bite and each ringing partial's intake and decay, from the note, the pedals, the damper and the
  other strings; on top of the tables), and a two-note render to tell what the ring fills without the
  resonance. The aim for its training: "a 'decent' state - ie showing it actually trains and the error drops
  noticeablly leaving nothing egregious. Then we actually give it a listen."
  The two-note render (run, CPU; four pairs at velocity 70, struck together, the resonance at 0; an alone
  render repeats bit for bit, a control pair with nothing coinciding adds to 0.02 dB): keys 41 & 53 and 79 & 48
  are the two notes' waveforms adding in step (the two-note render is their sample-by-sample sum to 0.2 dB; over
  the model's sum of energies up to +1.7 dB in the first 0.5 s); 60 & 53 and 72 & 53 show a coupling in
  Pianoteq with the resonance at 0 (+1.2 to +1.4 dB in the first 0.5 s, -2.0 to -2.3 at 2-6 s at the coinciding
  partials). Their shares of the ring's 5.8 % in music: not read.
  The network, built and checked, not trained (`runs/spec_music/net`, run): two networks behind switches, `net`
  (18 -> 32 -> 32 -> 3: a struck partial's starting level, a factor on its decay, a factor on the damper's clock,
  on a 40 ms grid) and `rnet` (6 -> 32 -> 32 -> 2: a ringing partial's intake and decay), 3,109 numbers; inputs
  made once a window from the MIDI and the scaffold. At its start the model reads as today's (8.7e-7 of a cell
  at most); gradients within 0.1 % (the damper factor 0.5-2.5 %); the fast step's move off the exact code's by
  0.07-0.12 of the move (today's `dec` 0.155); an evaluation 27.3 s against 16.0; 265 tests pass. Not reached:
  a partial the exact code has stopped carrying.
  Its first training, N_on (run; the render with the resonance, the setup of W2_on with the pedal rows from 0;
  stopped at its budget of 150 evaluations, 78 GPU-min, not stalled: the last 10 evaluations gained 3.5e-5 a
  cell against the stall rule's 1e-5). On the ten test windows, exact judge, today's / W2_on / N_on: the loss
  0.5415 / 0.5162 / 0.5114, the mended cost 0.05385 / 0.05038 / 0.04932, dB beyond a draw 1.26 / 0.79 / 0.73;
  before the strike 1.17 / 1.80 / 1.60 (the one class worse than today's), held pedal up 1.28 / 0.72 / 0.82,
  held pedal down 1.17 / 0.70 / 0.41, re-strike 1.19 / 0.77 / 0.78, after the key-up 1.06 / 0.71 / 0.79, after a
  lift 3.01 / 2.02 / 1.64; loudness against a draw +0.23 dB (W2_on +0.24). Training loss 0.5508 -> 0.5102, 74 %
  of the gain over today's carried to test (W2_on 79 %); of the network's own gain over W2_on (0.0085 a cell in
  training) 0.0048 carried. Each network put back to its start: `net` +0.0029 a cell, `rnet` +0.0091. The decay
  factor is within reach of its lower bound (6-7 x slower) at 9.5 % of points, the damper factor at 5 %; the
  ring's intake is raised everywhere (x 1.08-1.45). Partials louder than the floor where the exact code stops
  carrying them: 0.2 % (1.1 % by power) of the 38 % that could be read. 265 tests pass.
  The render to audio and the first listening set (run; `runs/spec_music/listen`, scripts in `scratch/listen`,
  files in `samples/net_listen`): the struck notes through `LawWindow.draw` (one member per strike, one seed for
  every player, mono), the ring as one tone per ringing partial with a random phase, the noises as band noise.
  The ring's and the noises' waves first read about 2 dB over the energies the model adds, and in the set as
  sent each band was scaled to the model's. Found after (run): the ring was a fault of the check (the model's
  ring read without `rnet` against a wave rendered with it; read with it the wave is +0.2 dB over the model's),
  so the judge's draws were right, the re-judge "with the ring corrected" is void, and the set as sent has N_on's
  ring 1.4-4.3 dB too quiet by band (a corrected set, `samples/net_listen2`, is being made). The noises were a
  fault of the model's unit (`Whole.levels` took the floor at each filter's first cell, half a window, 3.01 dB
  low in the narrow filters), mended in `spec_whole.noise_weights` (known answers within 0.2 dB after; trained
  noise tables read about 3 dB louder in the narrow filters than when they were trained). Open: the notes' draw
  sits under its expected levels in summed energy (window 8, three seeds: today's -0.12 dB, N_on -0.28). The
  noises are 40-55 dB under the notes; the ring is 13-15 dB under them over an excerpt but over them in quiet
  pedalled moments (window 0, 2.5-3.5 s), where the model with the ring is nearer the recording than the notes
  alone (-1.3 against -2.0 dB): right in energy, pure tones in form. The set: four test windows of 30 s (0 and 3
  little pedal work, 6 and 8 much), the recording open, one blind pair each (today's against N_on, order
  balanced), W2_on and N_on's notes alone apart; one gain per excerpt; no version over the recording by more
  than 2.2 dB in any band around the strikes (a planted 9 dB hiss reads +8.8).
  The owner on that set (2026-12-12): "they are different. But I have to say, the differences are not huge ...
  1 - there difference between recording and both renders is small; 2 - nn is a bit closer to recording but not
  by much. But we're reaching limits of my non-professional hearing on pianoteq. But it sounds nice"; "to my
  ears so far nothing is wrong".
  Next (the owner, 2026-12-12, "rough plan"): "1. Fix anything wrong/ missing in NN and tables. 2. Do different
  pianoteq instrument 3. Do stereo 4. Do maestro". Known wrong or missing at that point: before the strike worse
  than today's; the ring's and noises' 2 dB; the notes' draw under its expectation; the decay factor at its
  bound at 9.5 % of points; 56 % of the network's own gain carried; the ring has no waveform of its own.
  The corrected set (run, `samples/net_listen2`, checked 2026-12-12): N_on's ring unscaled (4-9 dB over the first
  set's under 250 Hz, -2 to +5 dB above; the whole files 0.02-0.10 dB louder), the noises in the mended unit, the
  letters swapped; the ring's wave reads +0.2 to +0.7 dB over the model's by window (by band -1.2 to +1.7, open);
  no file over the recording by 3 dB in any band (the planted hiss +8.8); 266 tests pass.
  Read on N_on (run, `runs/spec_music/net/log.txt`): the networks' damper inputs were made from the law's hard
  starting step, not from the trained law, so they could not see part pedal (where the bound points that carry
  power sit); `net`'s own gain carries 45 % to the test windows, `rnet`'s whole. The retraining N2_on (inputs
  from the law, `_free` with a gradient, every 10th checkpoint kept) spent its 150 evaluations in one round, so
  the inputs were made from the law only after the last one and the mend was not exercised: test loss on the fast
  step 0.5105 against N_on's 0.5090, flat from evaluation 70. Continued as N2b_on with the inputs made again
  every 25 evaluations (run; stalled after 73): on the ten test windows the loss is N_on's (0.5100 against 0.5102;
  today's 0.5415, the tables alone 0.5153), so the inputs did not matter to the loss; the spread beyond a draw is
  smaller (0.62 against 0.74 dB, every held and re-strike class), no damper factor at its bound (5.0 % before);
  after a pedal lift 1.61 dB (1.66); loudness against a draw +0.17 dB (today's -0.03): the mark of 0.1 dB missed,
  as by N_on (+0.24). `net`'s own gain carries 35 % to the test windows (N_on 34 % on the same windows): more
  evaluations on twenty windows buy training loss, not test loss; more windows are next (the Blüthner's run has
  forty).
- **The second piano is the Blüthner** (run, 2026-12-12): the Bechstein DG is not in this Pianoteq 6.7 (the owner:
  "if not avaialbe then Blüthner"). Rendered with the Steinway's recording settings: single notes
  `data/pianoteq/bluethner_dry` (the Steinway's plan, 4,908 strikes; 86 at velocity 10 silent, its own softest
  touch) and the 93 pieces `data/pianoteq/bluethner_dry_music` (6 dB lower, gain 0.25, in its `GAIN.txt`).
  Its scaffold (`runs/spec_notes/bluethner/scaffold`, built on the CPU with the Steinway's steps) against a take
  it has not seen (88 keys, median |dB| before the strike / 0-40 ms / 40-600 ms / 0.6-6 s / after the key-up):
  0.49 / 0.33 / 0.27 / 0.29 / 0.39 at the fitted velocities, two takes against each other 0.51 / 0.25 / 0.26 /
  0.31 / 0.37. At velocities never seen (50, 90) it misses: 0.80 / 1.29 / 0.61 / 0.53 / 0.43, v50 +3.75 dB at
  0-40 ms: the Blüthner's hammer jumps between v30 and v40 (contact 11-22 ms to 6-7 ms to 1.3-2.3 ms at v50, the
  level +17 dB) and an unseen velocity's hammer is interpolated across it. Mended (run, `runs/spec_notes/bluethner/scaffold_m`): between the table's
  velocities the level, the start's energy and the hammer's time follow a monotone cubic through the table (per
  instrument; the Steinway unchanged): v50 at 0-40 ms +3.75 -> +0.28 dB, v90 +0.93 -> -0.11, the fitted
  velocities unchanged. Open: v50 at 40-600 ms -0.44 dB, the soft end's onsets (v20 -1.37, v30 -2.01 dB), the
  bass after the key-up, v90's knock share. Its music (run 2026-12-13, `runs/spec_music/bluethner`, BL_on:
  the whole model as on the Steinway, forty training windows, 150 evaluations, stopped at the budget with the
  test loss still falling): on ten unseen windows the loss 0.5797 -> 0.5223 a cell (the Steinway's gain 0.030),
  beyond a draw 1.17 -> 0.62 dB, no class worse, loudness against a draw +0.20 dB (untrained -0.04); `net`'s
  own gain carries 37 % (the Steinway's twenty windows 35 %). A first build read the Steinway's takes
  (`PIANONN_TAKES` unset) and was thrown away; `set_scaffold` now checks the takes' folder. Listening set
  `samples/bluethner_listen` (not yet heard); 282 tests pass. This run started from the Blüthner's own single
  notes, which MAESTRO will not have: the test that counts (section 2) is its music from the Steinway's keys.
  Heard by the owner in the set's quiet excerpt (velocities 24-51), most in the trained model: "almost like a
  double attack ... that hollow noise followed by the actual onset". Found (run, `runs/spec_notes/bluethner/log.txt`,
  THE DOUBLE ATTACK): on the damped keys the single-note model times a strike by a quiet precursor, not the real
  onset (35-45 ms later at v10-30), with one hammer-to-modes gap per key stuck at its 20 ms search limit on all 68
  damped keys; the start then holds the modes' negative, which fails once levels move (training) or a member
  comes from another velocity: onsets 10-42 ms off both ways between v25 and v55. The Steinway: within a few ms.
  A mend was made (strikes timed by the real onset, per velocity: `"timing": "onset"` in instrument.json, off by
  default, both pianos bit-identical without it; on single notes the leak before the onset +11.7 -> +2.1 dB,
  members within 1-3 ms from 8-16, still failing at v33-36) and is NOT adopted (the owner, 2026-12-13: "your
  'mend' is a bandaid so does not matter"): the start is a replayed recorded snippet, as the release is, and
  neither can carry to another piano ("how do we expect that and the start to transfer between pianos then").
  Replacing them with something the model generates and the music can teach is an open design question.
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

## 2b. Weak constructions (written 2026-12-13, with the owner's approval)

Why this list: the owner heard a double attack in the Blüthner's set and its cause was a construction that only
works at the numbers it was measured at; the owner then asked whether there are more ("relying on canceling things
out and playing some pre-recorded sound is crazy"). Sources: an outside agent's read-only audit (2026-12-13; its
scripts in `scratch/audit_fragile/`; counts marked "audit" are its own runs, not run again), the logs under `runs/`,
and the reads of that day. Nothing here is fixed unless it says so. The items are questions for the next design
(the owner on the one mend made: "a bandaid"), not a queue of mends.

**Recorded sound replayed** (cannot come from a piano without single notes; "how do we expect that and the start to
transfer between pianos then", the owner):
- The start of every note: the takes' mean less the modes, 1.5 s, per key and table velocity, replayed; the music
  can only scale its 7 octave bands per key (`att`). It carries the first milliseconds alone (audit: on the
  Steinway the modes begin over 5 ms after the level's onset in 383 of 1056 key x velocity cells) and whatever the
  bank lacks. `pianonn/spec_model.py` (Repeat: st, st_m; START_S).
- A strike is one whole recorded take ("member"): its own amplitudes and its own start; between table velocities
  the neighbours' takes, their modes rescaled per partial and their starts per band, apart. Repeated notes replay
  the same three takes. `spec_model.py` (Repeat.members), `spec_piece.py` (draw).
- The key-up's sound: the take less the fitted damper laws, from velocity 40 at two short holds and the 6 s notes;
  training moves the law, the residual stays; a second part grows with the start's energy, its factor 9-23 at v127
  extrapolated from three velocities (audit). `scripts/spec_damp.py`, `spec_model.py` (Damper.wave, `_off2`).
- The pedal's landings reuse the key-up's waveforms, summed in step. `pianonn/spec_damper.py` (Lands).
- The soft pedal: recorded soft takes at three velocities, one or two a key, held outside them. `spec_model.py`.

**Parts that must cancel or add up exactly:**
- Under the default timing the modes set in a fixed distance after a 1e-6 energy point and the start holds their
  negative until the string's real onset. It fails when levels move (training) or a member comes from another
  velocity: the Blüthner's double attack (68 damped keys at the 20 ms search limit; onsets 10-42 ms off between
  v25 and v55). The Steinway has it mildly (audit: 89 cells on 19 keys with the modes over 2 ms early, worst
  13.5 ms). The mend (`"timing": "onset"`) is in the code, off, not adopted.

**Heard but not judged by the loss:**
- A listening file is made by recipes the loss never scores: one member per strike, the ring as tones at random
  phase at the model's energies, the noises as octave-band white noise, a white floor matched by hand
  (`scratch/bl/render.py`, `scratch/listen/writeset.py`). Known: the draw 0.12-0.28 dB under its expected level,
  the ring's wave 0.2-0.7 dB over.
- The loss sees no phase and no shape inside a window: 16-40 ms at 100-150 Hz in its shortest looks, 1-3 ms over
  4 kHz (`pianonn/spec_loss.py`). An attack's low-frequency shape is free.
- The loss charges a model that is too quiet far more than one too loud: same-piano trainings settle 0.17-0.24 dB
  loud; one gain fitted alone across pianos went to +17.5 dB, 14 dB too loud at the median place.

**Limits that fitted numbers sit at, unrecorded** (the 20 ms limit above was found by ear):
- At most 8 modes a partial: 2335 of 3363 Steinway partials are at it (audit). `pianonn/spec_fast.py` (KM).
- The bank's highest mode: median 7.5 kHz on the Steinway (56 of 88 keys under 8 kHz), 9.4 kHz on the Blüthner;
  38 against 324 partials at 8-12 kHz. A level cannot raise a partial that is not there; partials cannot be added.
- The takes' alignment lag capped at 0.6-3 ms: the Blüthner's v40 at the cap on 30 of 88 keys (audit).
  `scripts/spec_table.py`. Members' gains searched within +-2: at the edge in 2.8 % (Steinway) and 9.1 %
  (Blüthner) of cases (audit, 8 keys each). `spec_model.py` (`_gains`).
- Strike times in music searched within +-20 ms under a 5 ms prior. `pianonn/spec_times.py`.
- In training: `lvl` within +-17 dB; 50-63 % of the trained noise rows exactly at 0 (audit); the networks' outputs
  near their bounds on 5-10 % of points in N_on; a gain grid that ended at its edge until widened by hand.

**Valid only near the model it starts from:**
- The fast step drops every part under 3e-3 of the window's level at the starting numbers, carries modes by their
  audibility at the starting amplitudes, and keeps about 1.1 GB a window on disk and in memory. Tied to the exact
  code at the start (0.012) and at one set of moved numbers (0.007); not tested for moves of 20 dB over many
  cells. `pianonn/spec_gains.py` (Kept), `spec_piece.py`.
- The ring's pairs are partials within 2 Hz in the starting piano's frequencies. `pianonn/spec_whole.py`.
- The networks get the key as one number, so their output must vary smoothly from key to key (the owner: "We
  should definitely allow the network to learn non smooth transitions"), and a partial only by its frequency.
- None of a key's own numbers that the music moves has a velocity axis (section 2).

**The Steinway's constants and defaults used for any piano:**
- OFF_SLIDE and OFF_GAIN (read on two Steinway keys), NEIGHBOUR, REACH, SOFT_PLAIN, the knock's constants, the
  -74 dBFS floor that decides what is carried, the soft takes' velocities and the releases' holds. `spec_model.py`.
- Defaults that can mix instruments without a word: the takes' folder falls back to the Steinway's
  (`PIANONN_TAKES`; it happened on 2026-12-12 and cost a 94 GB store; `set_scaffold` now checks it where the
  scaffold names its takes), LAST_DAMPER without an instrument.json, a default scaffold in the scripts.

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
- **The player's attack**: a residual cut from single takes (14.3) or something learned. As of 2026-12-13 the
  owner's view is that a replayed residual is not acceptable, for the attack or the release (section 2b).
- **Context itself**: `docs/interactions.md` 5.
- **MAESTRO**: when; the hall's ratio; the timing scatter's cost to a predictor.

## 5. What exists

- Code: `pianonn/grown.py` and `pianonn/csrc/grown.c` (the filter, its adjoint), `pianonn/grown_fit.py` (banks,
  priors, attack profile, `strike_amps`, `modal_render`), `pianonn/grown_music.py`, `pianonn/grown_ctx.py` (the
  per-piece amplitude solve); `scripts/grown_*.py` (steps 0-4, `grown_modal.py`, `grown_play.py`, `grown_listen.py`,
  `grown_lines.py`, `grown_stats.py`, `grown_unison.py`, `grown_lagfit.py`).
- Stage 2 of the plan: `pianonn/stage2.py` (the exact stereo solve on the GPU, the objective, the onset searches),
  `pianonn/stage2_ctx.py` (dampers, pedals, noises, the attack residual), `pianonn/stage2_rows.py` (open strings,
  contact, halo, admittance); `scripts/stage2_*.py`; its runs (`runs/two_stage/`) were deleted on 2026-12-19 to free
  the disk (the owner: "old versions of abandoned architectures"), with `runs/gen2`, `runs/spec_music/mended`, most
  of `runs/spec_music/store` and of `runs/grown/stats` (kept there: `render_off`); their rows in `runs/README.md`
  stay as the record.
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
