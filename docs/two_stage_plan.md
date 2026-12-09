# The two-stage plan: the MAESTRO player from a single-note scaffold (2026-12-02)

This is the plan for the player the direction asks for (`docs/state.md` 2).
- **Stage 1** is the scaffold: each key's content, taken from single notes. It exists for Pianoteq's Steinway D.
- **Stage 2** is the music. It adapts the scaffold to MAESTRO's Yamaha and teaches context at the same time.

The steps in 4 are stage 2's. Status stays in `docs/state.md`; each step's results are written in
`docs/two_stage_plan_results.md`, under the same step.

Labels:
- **owner**: quoted;
- **cited**: file and section;
- **run**: measured here;
- **decision**: mine, with its reason; the owner may overrule any of them;
- **untested**: an assumption the plan rests on. All are collected in 6.

## 1. Aim and frame

- **The target**: "if we get 95% close to the sound of the recorded Yamaha from the MAESTRO dataset, that's amazing"
  (owner). The recording includes the hall and the microphones, so the player has to make them too. They are its
  last stage and can be switched off (decision: my reading of the quote). Switched off, the player is not the Yamaha
  dry: what a register's path cannot hold, the per-key colour of the direct and early sound, stays in the keys'
  per-partial numbers (2, the path). Its size on the Yamaha is not measured.
- **Real time**: the player runs on one laptop core with a few ms of lag (owner, `state.md` 1). This plan builds and
  trains the model; the real-time port comes after it (7).
- **The scaffold** is Pianoteq's takes, as built (`runs/grown/step3/bank_n54`, `runs/grown/modal/table_n54`): "we
  can also always employ Pianoteq for a warm start" (owner). A real piano's notes stay an option (`state.md` 4).
- **Both at once**: the music adapts the scaffold's numbers and teaches context together. "isn't it a bit of a false
  dichotomy ... Why can't it be both?" (owner). The owner, on the risk of confounding the two: "it's only confounding
  if you don't take the pedal context into account". So no training on MAESTRO runs without the context parts (my
  reading: the quote names the pedal context; I take it to cover every context part).
- **What the music can teach is learned from the music; Pianoteq's version is kept only for the rest**: "If you
  cannot learn something from the music, you keep it from pianoteq" (owner, 2026-12-04, correcting this plan's
  earlier "piano A's inner structure stays", which was not the owner's rule). The owner's example of what the music
  cannot teach: "the inner workings of a single key and the interactions between the unison strings in it"; of the
  unison beating carried over: "that is completely fine". So each thing kept from piano A carries the reason that
  the music cannot teach it, or is listed as open (2, per key).
- **Context is "by no means a 'few numbers' thing"** (owner, `state.md` 2).
- **Go wide**: "go wide and then see what the gradient rewards, instead of trying to design one right path a priori"
  (owner). Held to in two ways:
  - nothing is left out of the model because of a reason it was never tested on. A candidate goes in, and a known
    answer shows whether it takes up what it should not;
  - in a part's form, physics adds the structure that is known; it does not remove freedom the data might need.
- **Ruled out** (`state.md` 2):
  - MAESTRO notes that look isolated, whether picked by rule or by weight;
  - building a key's inner structure from music (the owner's example of what the music cannot teach);
  - a Wave2Midi2Wave-class model.
- **The owner's answers of 2026-12-02**:
  - which MAESTRO year "doesn't matter";
  - stereo;
  - which pieces are held out is "irrelevant";
  - the technical choices are not the owner's ("It's not a taste-dependent thing"; "How is that my decision?").
    Each one is marked below as a decision, with its reason.
- **Bits train; free-run readings are alarms; the ear ranks finished players, blind and does not diagnose**
  (`state.md` 1).
- **2018 first** (decision). Its 93 pieces (27.5 h) also exist as Pianoteq renders of the same MIDI, with the
  resonance on and off (`state.md` 5), so every known answer in 4 uses the same music. The hall's T60 was measured
  on 2018 too (`tone_measures.md` 10, the 2018 bench).
- **A session is a competition round**, and round 1 comes first (decision; run, 4.0). 2018 is three rounds:
  - R1: 74 pieces, 18.9 h;
  - R2: the Schubert sonatas, 12 pieces, 6.7 h;
  - R3: 7 pieces, 1.8 h.

  The tuning differs between rounds, and within a round it moves a little between pieces: about 0.9 cents rms
  between pieces of two recital groups (measured, beyond the measure's noise) and perhaps 0.5 within one (a hint;
  4.0). A recital group is a label in the file names (`Recital17-19`); what it stands for, a day or a programme, is
  not known. Round 3's partials stretch
  differently. Its file names say "Chamber" (a venue's or a session's label; MAESTRO's CSV lists solo works), so
  another room, instrument or setup is possible. Repertoire was not excluded as the cause. The hall's decay is
  alike in rounds 1 and 2; round 3's is not checked (11 decays at two bands).

## 2. The model

One model of each microphone's signal given the MIDI (decision):

    y_c(t) = sum_r (h_cr * x_r)(t) + e_c(t),    c in {left, right}

- **x_r** is the strings' sound of register r, a group of keys at one place on the bridge. It holds every strike's
  modes, the open strings' modes and the attacks.
- **h_cr** is the path from register r to microphone c.
- **e_c** is the residual.

The strings vibrate once, so both microphones share every amplitude. Every part is linear in its amplitudes, except
four: the dampers' law, the coupling's normal modes, the onset offsets, and the residual's heavy tails. The normal
modes and the offsets set the columns before a solve; the dampers' level term takes its envelope from the previous
solve's amplitudes (one fixed-point step per training step); the tails are the Student-t weights between solves.

**Per key** (the scaffold: set by the key alone)
- **What it has** (`grown_synth.md` 9, 14.3, 15.2):
  - modes (frequency and rate) in one cluster per partial: a median of 4 per partial and 53 per key;
  - a strike prior per cluster, as a function of velocity and soft pedal;
  - an attack residual per recorded strike.
- **The rule for what adapts** (decision). Every number in which pianos differ audibly adapts, with a prior that
  pulls it toward piano A's value.
  - Each prior's width is learned per kind of number (decision): by EM, the width squared is the mean over the
    numbers of that kind of their departure squared plus their posterior variance, and each number's posterior
    variance comes from the objective's curvature at it (a diagonal Laplace estimate). This is the strike prior's
    EM applied to the numbers. Maximising over the numbers and the width together has no optimum (the width goes to
    zero with every number at piano A's), which is why. The diagonal understates the posterior variance where
    numbers trade (a partial's power against the path, a decay factor against the tail), so the widths come out
    narrow and the priors tight toward piano A: the safe side. The curvature's cost is not timed (3). Where the
    music carries nothing about a number, the prior keeps it in place.
  - The danger is a number that takes up another part's sound, for example a key's decay taking the hall's tail.
    That danger is checked on known answers (step 1).
  - A key's numbers making up for piano A's inner structure as best they can is the fit doing its job.
  - What is kept fixed is what the music cannot teach (the owner's rule, 1). Each kept thing is listed below with
    that reason, or as open where the reason is missing.
- **What adapts**:
  - **Each partial's frequency**: a tuning offset per key and session, a departure from it per key and recital
    group pulled toward none, and one offset per piece for its overall pitch; an inharmonicity per key and session;
    and a shift per partial, pulled toward that law. A cluster's modes move together. The player uses the session's
    tuning.
    - Run (4.0): within a round, each key's tuning moves between pieces by about 0.9 cents rms between recital
      groups (profiles 1.53 cents rms apart against 1.26 for two estimates of one tuning: measured) and perhaps 0.5
      within a group (1.36 against 1.26: a hint), while the overall pitch moves by up to 2 cents.
    - Each key's tuning offset (the median deviation of its first four kept partials, against Pianoteq's tuning)
      sits within about 2 cents of Pianoteq's in the middle; in the bass up to +8 cents off, at the top up to -12.
      This is an offset per key, not a match of the partials one by one.
  - **Each partial's decay**: one factor per cluster, which scales its modes' rates together.
  - **The strike prior's power per partial against velocity and soft pedal**, refitted from the solved amplitudes by
    EM (`grown_synth.md` 9).
  - **The attack residual**: as built, a gain per band per key (seven octave bands) on piano A's waveform. Neither
    the bands nor keeping the waveform has a reason on record; the waveform is open (below, D27).
- **What the record already says** (all on Pianoteq, with the right scaffold, no hall and exact timing):
  - **Tuning.** A hidden ±3 cents per key came back from 12 s of music to 0.21 cents in the median, for 23 keys
    struck at least once (`grown_synth.md` 10). That was another machine: the tracking filter, teacher forced, with
    the gains frozen and the band-wise frame score. It shows that the music carries the tuning, not that this
    plan's batch solve recovers it; step 1a checks that.
  - **Decay.** A partial's energy over time comes out of music within about 1 dB of the takes (`state.md` 3).
  - **Strike levels.** Partial energies come out of music within about 1 dB without a fitted prior (15.9).
- **Kept from piano A, because the music cannot teach it** (the owner's rule, 1):
  - the number of modes per partial;
  - their spacing and rate ratios within a partial;
  - the prior's pattern within a partial.

  These are a key's inner workings, the owner's example. On record: a partial's inner modes fitted to music failed
  at 3 of 4 keys (`from_music.md` 9.8 at 8dffca3).
- **In the build from piano A without that reason** (open; corrected 2026-12-04):
  - **The attack's waveform.** This plan listed it under "Stays piano A's ... the owner's rule" until 2026-12-04.
    That was the agent's extension of the rule, not the owner's. Its only ground was the agent's belief that one
    strike in music cannot give an attack: in 15.9 that is reasoning from one run on one piece of 60 ms notes
    (`ka1r`, piece 0; not run on piece 1), and it says nothing about all of a key's strikes taken together. Whether
    the music can teach a waveform per key is not tested. It needs the strike times first (mine, not run: a
    waveform learned from strikes placed a few ms off is smeared).
  - **Partials the scaffold lacks.** Examples: weak ones under Pianoteq's -54 dBFS fitting floor, phantom partials,
    and the top keys, whose banks hold 1-6 modes (`grown_synth.md` 14.2). As built they stay in the residual and
    are not played. Whether the music can teach them is not examined (Q1).

**Per session** (one recording setup: a competition round, 1 and 4.0)
- **The path h_cr**: per microphone and register, a response 3 s long, in eight registers of 11 keys (decision).
  Reasons:
  - the hall's T60 is 2.3 s at 250 Hz, 1.75 s at 1 kHz and 1.5 s at 4 kHz (`tone_measures.md` 10);
  - a hall-like response explains the kind, and a good part of the size, of what modes leave of a MAESTRO note
    (`grown_synth.md` 11, step 4d);
  - a hall given by a few numbers per band leaves its waveform in the residual (15.10).

  **Its form and prior** (decision). Two parts:
  - the direct part: the first 30 ms, free, with the energy gauge below. 30 ms covers the direct sound and a
    microphone's first reflections (mine); its resolution is about 33 Hz, so it holds the register's shared early
    colour, not a per-key one;
  - the tail: the rest, free per sample under a Gaussian prior whose variance per octave band decays from the
    direct part on at the session's T60 (the form the planted halls of 4.0 have, `u1_hall/drr.py`). Where no
    partial sounds, the prior holds the tail at zero; where one does, the tail takes its colour.

  This reverses rule 3 of `grown_synth.md` 15.3: "A free response of 2 s resolves 0.5 Hz and would reshape every
  partial on its own, so it would take up the piano's errors and be called the room." The danger stands, and it
  differs by part (mine):
  - the tail resolves 0.33 Hz. Each key's partials sit at their own frequencies, so the tail can take each key's
    own tail colour at its partials, and with it the late part of a key's error (a decay factor against the tail's
    level at that frequency). Two keys' partials within 0.33 Hz of each other, mainly fifths and fourths in the
    bass, share one value. One noise-tail hall colours a partial by 4.5 dB sd at +3 dB direct-to-reverberant and
    2.0 at +10 (`runs/grown/stats/lab/hall_colour.txt`); MAESTRO reads like +2 to +8 dB at 0.5-4 kHz (4.0). That
    colour goes into the path, not the keys;
  - the direct part is one per register. What differs between a register's keys in the direct and early sound (the
    source's position, the early reflections) cannot go into it and lands in the keys' per-partial numbers. How
    large that is on the Yamaha is not measured.

  Step 1a reads the path against the hidden response per frequency, and 1b reads how much of a wrong inner
  structure lands in the path.
- **A gain per piece and microphone**, with a prior toward one (decision). It is cheaper to have than to test
  whether MAESTRO's levels moved between pieces (U7).
- **A mean onset delay per key** (7-15 ms on MAESTRO, `interactions.md` 3): the action and the recording chain.
  Each strike's offset is searched around it (per strike, below).
- **Per key and partial, a departure of the right microphone's gain from what the register's response gives**,
  pulled toward none. MAESTRO's two channels are less alike than any model's: coherence 0.55-0.59 at 0.5-4 kHz
  (`interactions.md` 3).
- **The gauges are fixed** (decision). The path's direct part has a set energy per register, and the right
  microphone's departures have a mean of zero over the keys. Otherwise a gain can move between the path, the
  amplitudes and the prior without changing the likelihood.

**The bridge** (per session; shared by coupling and halo)
- **The form** (decision): the transfer admittance between two places on the bridge.
  - Below about 1.4 kHz it is a sum of soundboard modes. Each mode has a frequency, a damping, and a shape along each
    bridge that is smooth in position. 64 modes to start; ones the evidence does not use shrink away.
  - Above about 1.4 kHz it is smooth in frequency and position.
- **Why** (cited, `interactions.md` 4):
  - the coupling is the bridge's admittance;
  - it is modal below about 1.1-1.4 kHz and swings by ±10-15 dB between resonances;
  - a grand's board has 8 modes below 330 Hz.

  A coupling that is smooth in frequency could not hold those swings.

**Context** (set by the MIDI; zero for a note alone, except the dampers and the noises, which act on a lone note's
release too). Each row enters with its size free.

| part | form | in training | in the player |
|---|---|---|---|
| dampers | a rate after the note-off and under CC64, per key and, where Pianoteq's release takes show it, per partial (its damper sits at 1/6.3 of the string, so partials near its nodes damp differently); a term that grows with the string's level (the half-pedal's amplitude limiting); the delay before landing; sostenuto as a latch (98 events in 60 pieces of 2018, `runs/plan_checks/pedal_count/soft_count.txt`); keys without dampers (above MIDI 91 on Pianoteq) | the rate as a smooth function of CC64 per register; the level term, with a prior toward zero, its envelope taken from the previous solve's amplitudes, one fixed-point step per training step (decision); the delay; a rate per key that may go to zero | as trained |
| coupling | each sounding partial, with the open strings' partials within 3 Hz of it, is one coupled system through the bridge's admittance. The strike drives its own string, and the system's normal modes carry the sound, so the open strings' ring and the struck partial's changed decay come from one form | the admittance (above) | as trained |
| halo | at each strike, the knock reaches every open string through the admittance and gives its modes random amplitudes; 30-45 dB under the struck note (read, `interactions.md` 4), the level of the coupling's ring (30-37 dB under, 15.10), so only frequency selectivity tells the two rows apart: that is what 1c's unrelated pair tests | their expected energy per coefficient enters the residual's variance; its law in frequency is learned | random amplitudes drawn on the open keys' modes |
| soft pedal | the strike prior at the CC67 value, between the scaffold's una corda and normal patterns. CC67 is graded in 2018: every piece uses it, 121 distinct values, 78 % of 386,434 events between 10 and 110 (run, `runs/plan_checks/pedal_count/soft_count.txt`) | the interpolation per partial | as trained |
| re-strike | the superposition is already in the model (on MAESTRO the fundamental follows it by up to ±5 dB, the highs change 0.27 dB, 2 % of blows are odd: `interactions.md` 3); a contact term adds random energy on the struck key's modes for the first 150 ms of a re-strike of a ringing string (decision: its form and the 150 ms are cited nowhere, and the one measurement says the part beyond superposition is small, so it is expected near zero) | its expected energy in the residual's variance; its law | random amplitudes drawn on the struck key's modes |
| noises | pedal events (a crossing of CC64 through 64, up or down: decision) and damper events (one per note-off; the key-release noise falls with it): one waveform per kind and register, 100 ms long (decision). No size is on record (`interactions.md` 4). Pianoteq's renders carry damper, pedal and key-release noises (the preset in `data/pianoteq/steinway_d_dry/config.json`: Damper Noise 0 dB, Pedal Noise and Key Release Noise -3 dB) | columns: the waveform and a gain per event, with a learned variance | the waveform at its mean gain |
| generic open strings | every key whose dampers are up and that is not struck: free energy at each of its partials, per register, band and pedal state | its expected energy in the residual's variance | random amplitudes drawn on the open keys' modes |
| generic pedal decay | per key and partial, a free factor on the decay while the sustain pedal is down | the factor, with a prior toward 1 | as trained |

Sources for the table:
- the effects and their sizes: `interactions.md` 1-4;
- the ring is made of the open key's own modes (`grown_synth.md` 15.10);
- the pedal changes a struck note's own partials, both ways (`interactions.md` 2); with the resonance at 0 it changes
  nothing (`runs/grown/stats/lab/lab_pedal.txt`), so on `render_off` the generic pedal factor must come out at 1;
- the reach of 3 Hz (decision): a string mode of bandwidth 0.15-1 Hz (`interactions.md` 4) driven 3 Hz off resonance
  responds 16-32 dB below on-resonance (mine), so a ring 30-37 dB under the struck note on resonance (15.10) is 46-69
  dB under at 3 Hz, below the halo's 30-45 dB. Beyond 3 Hz what is left is the halo's to hold. 3 Hz is also the
  reach `interactions.md` 2 uses for "coinciding" partials;
- under a part-pressed pedal, a released note drops 18 dB below CC 40 and 5 dB from CC 64 on (`interactions.md` 3).
  On MAESTRO the damper's own rate shows only in the direct sound's first tens of ms, before the room's -31 dB/s
  takes over (`interactions.md` 3), so the damper row is read through the path.

Decisions in the table:
- **The physical rows and the generic ones are both in** (go wide, 1). The generic rows hold whatever the physical
  forms miss. They are also the ones most likely to take up per-key error, and step 1 checks exactly that.
- **Random parts are integrated out in training.** As columns per strike, the halo alone would add every open
  string's modes: about 4,700 with the pedal down, or some 10^8 columns per hour of music.
- **The damper has a level term.** The half-pedal's damper-string phase is nonlinear (read: Lehtonen 2009,
  `interactions.md` 4), and 33 % of MAESTRO's 7.04 M strikes have CC64 between 10 and 110 at their note-on (run,
  `runs/plan_checks/pedal_count`). Adding the term is cheaper than testing whether it is needed, and the evidence
  sets its size.
- **A physical row and its generic twin are also read one at a time.** The halo and the generic open strings explain
  the same energy on the open keys' modes; the coupling's changed decay and the generic pedal decay likewise. Fitted
  together, the evidence's split between them is set by their parametrisation and priors, not by physics, so an
  empty physical row beside a full generic one can be collinearity. In 1c and in step 2 each pair is also fitted one
  row at a time, and when both are in, the generic row is the remainder, with a penalty toward zero (decision).
- **Duplex and aliquot strings** ring at frequencies no bank mode has. The Yamaha has them; Pianoteq's renders have
  Duplex Scale Resonance on (the preset). Like the partials the scaffold lacks (per key, above), as built they stay
  in the residual; whether the music can teach them is open (Q1).

**Per strike**
- **The struck modes' complex amplitudes**, integrated out under the prior in training.
- **In the player, a strike is piano A's recorded strike**: a take at random at the nearest recorded velocity, its
  amplitudes and attack residual, with each partial's power from the adapted prior. This is the modal player of
  `grown_synth.md` 14.3 with MAESTRO's powers (decision). The reasons:
  - Drawn from the prior, strikes read 6.5 dB against the takes, against 4.2 for the table's strikes and 4.2
    between two takes. That is worse on 13 of 13 keys (run, 4.0).
  - The table's strike with each partial at the prior's power, as the player plays it, reads 4.35: 0.14 dB over
    the table in the median, worse on 8 of 13 keys (run, 4.0). On Pianoteq the adapted prior is piano A's own.
  - The prior's spread is far wider than one velocity's takes. It is fitted over all velocities, and its
    clusters are independent.
- **An onset offset** within ±15 ms of the key's mean delay (per session, above), per strike. A strike's sound
  scatters by 4-6 ms against its MIDI time, on a delay of 7-15 ms (`interactions.md` 3). It is searched between
  solves (decision): for each strike, a grid of offsets on its own columns against what the solve leaves with the
  other strikes fixed. The column's derivative in the offset is analytic for the modes, but the likelihood in the
  offset has local optima at the high partials' periods, so a gradient alone would stay where it starts. Its cost
  is not timed (step 0).

**The residual** (e_left, e_right) is modelled per coefficient of an orthogonal lapped transform (the MDCT): frames
of 2048 samples (85 ms) every 1024 (decision). Reasons:
- the transform is critically sampled and orthogonal, so a density on its coefficients is a density on the samples
  (Jacobian 1): the priors keep the weight they are written with, and the held-out bits are bits per sample. A
  short-time Fourier transform at 2048 / 512 counts each sample four times, so the data would outweigh every prior
  fourfold and the bits would not be bits per sample;
- 2048 keeps about two bins between the lowest key's partials. The price: the predicted variance steps every 43 ms,
  coarse against an attack.

What it assumes:
- **The coefficients are independent** of each other (as Whittle's approximation does for Fourier bins).
- **The two microphones share a 2 x 2 covariance** per coefficient. The per-key error is the same strings heard
  twice; counting it as independent would count it twice.
- **The tails are heavy** (Student-t, with a learned degree of freedom). These are live recordings: coughs, chairs
  and breathing are not in the model.

The predicted variance of each coefficient is the sum of four things:
- the recording's noise spectrum, per piece. It starts from the silence before the piece (`grown_synth.md` 11) and
  is learned, since 0.8 s of silence does not pin it (11);
- a learned share κ (per register and band) of the energy the sounding strikes are expected to have there;
- the expected energy of the random rows: halo, contact and generic open strings;
- the scaffold's attack profile.

The predicted variance depends only on the MIDI and the parameters. The Student-t's scale per coefficient does
depend on the data, through the EM weights between solves; that is the latent scale of a proper density (a scale
mixture of Gaussians), so the objective stays a likelihood. Reasons for a predicted variance:
- the model's error follows the notes: -28.5 dB on single notes and -15 to -21 dB in music on Pianoteq
  (`grown_synth.md` 14.2, 15.8);
- the frame scores in the code took their variance from the data's local average outside any density, so they
  were not a likelihood (`state.md` 3).

Not a reason: the score that stalled at weak partials (`grown_synth.md` 8) was white and took its variance from the
frame's own average. Which of the two made it stall is not known; spec v2's A1 proposed the test and it was never
run (`docs/grown_training_spec_v2.md` at 8dffca3).

**What the player plays**: every row of the table, as its last column says. It does not play κ (the model's own
error) or the noise.

## 3. The objective and the machinery

- **The objective** is log p(y_left, y_right | MIDI; θ), with every random amplitude integrated out under its prior
  (decision). Spec v2 asked the owner whether this solve-then-score form is a fallback or a candidate (its 6,
  question 2; `docs/grown_training_spec_v2.md` at 8dffca3); the owner has since left technical choices to me (1).
  - It is the likelihood the grown synth's filter computes with no tracking, but with the residual of 2 in place of
    white noise, and computed in batch. It counts as a likelihood because the amplitudes are averaged over under
    their prior, not fitted freely (spec v2 A3's condition).
  - No tracking (decision): tracking pays for wrong or missing modes (`grown_synth.md` 8), and it would take up
    context too, which the rows of 2 are meant to hold.
- **The reading** is the held-out pieces' log-likelihood in bits per sample, by region (attacks, between strikes,
  pedal up, pedal down). It is the objective itself, not a new measure, and with an orthogonal transform it is per
  sample (2, the residual). The strikes' amplitudes are solved on the held-out piece too, so without the
  log-determinant (below) the bits would be an in-sample fit of about 100,000 columns per 142 s of music: at 2-7
  bits per column, 0.03-0.1 bits per sample (mine), the size of the bank's margin over a backward predictor
  (`state.md` 3). So the reading includes the per-strike blocks' estimate of the log-determinant, and step 0 reads
  that term's size per sample on a held-out piece. Compared without it, row sets with more columns always read
  better.
- **The amplitudes** come from the posterior mean by conjugate gradients, exact in the time domain
  (`pianonn/grown_ctx.py`; it matches a brute-force solve to 1e-6, `grown_synth.md` 15.8). The solve moves to the
  GPU:
  - block synthesis as batched matrix products (a mode is geometric within a block);
  - the path as an FFT convolution per register;
  - the residual's weights in the MDCT domain, with the Student-t weights updated between solves.

  Each solve starts from the last step's amplitudes.
- **Gradients.**
  - For frequencies, rates, path, admittance and the generic decay: at the solved amplitudes (the envelope theorem).
    The amplitudes are solved again at every step, not frozen as in `grown_fit` (`state.md` 3). The envelope
    theorem holds only at the solution, so a warm solve that stops early bends the gradient (U14). Four of six fits
    in 15.8 stopped at their iteration cap.
  - For the strike prior: EM, using each strike's own block of the posterior covariance. The blocks have to be
    built: the preconditioner of 15.8 is a closed-form Gram per strike for unconvolved columns under per-sample
    weights, and with a 3 s path per register and the transform's weights there is no closed form. They can be
    built by probing each strike's columns through the operator; the same goes for the preconditioner. Both are
    untimed (U6).
  - For the residual's laws (κ, the random rows, the noise, the tails), which enter only its variance: at the
    solved amplitudes, as for the rest.

  So the objective is computed approximately: the log-determinant of the strikes' full posterior is left out
  (decision; U5). Its gradient, -1/2 tr(Σ_post ∂(AᵀWA)/∂θ), enters every parameter that changes the columns or the
  weights, not only the strike prior: frequencies and rates through the columns' norms and overlaps, and the
  residual's laws through W. Without it the amplitudes soak up part of the noise, so κ and the noise come out low
  (the bias of maximum likelihood against restricted maximum likelihood, known). The per-strike blocks give a
  block estimate of the term, for every parameter's gradient and for the value the reading needs; step 0 reads the
  gradients with it and without it, and the term's size per sample on a held-out piece.
- **The update**: Adam on batches of pieces (decision). Adam copes with the noise that batches add, and its
  per-parameter scaling covers the reason iRprop- was taken in `grown_synth.md` 8 (gradients that differ by orders
  of magnitude); the sign-only steps of `cmd_tune` are dropped.
- **Frequencies start close** (decision). Piano A's partials can be farther off the Yamaha's than a time-domain
  gradient can see, which is about one over the note's length. The recovery in 2 started 3 cents off. So each key's
  tuning in each piece starts from a search over offsets on its partials' spectrum.
- **Speed.** The target is one step over a minute of stereo music in about 1 s (mine).
  - **Measured on the GPU** (run, 4.0): one iteration (synthesis and its adjoint) takes 8-26 ms per minute of music
    on 2018 pieces. With 8 registers, the path to two microphones and the transform's weights (timed with an STFT
    of 2048 / 512, four times the MDCT's coefficients) it takes 13-31 ms. The longer the piece, the lower the cost
    per minute. On the 142 s piece the CPU takes 0.12-0.18 s per minute, as 15.8 had it (0.4 s per CG iteration),
    so the GPU is about 5-7 times faster there.
  - So a step of k iterations plus a gradient is about (k + 2) x 13-31 ms per minute. Nothing on record sets k:
    15.8's cold solves ran to their cap of 200 iterations at a relative residual of 1.4e-3 to 3.5e-3, and a warm
    start is untried. At k = 20 a step takes 0.3-0.7 s per minute; at k = 200, 2.6-6.3 s. Step 0 measures k.
  - **Memory**: a 702 s piece takes 8 GB, so long pieces are cut into stretches.
  - **Not timed yet**: k under the residual's weights, the Student-t reweighting, the onset search per strike, the
    per-strike posterior blocks and the preconditioner, the diagonal curvature for the prior widths (2), and the
    coupled normal modes, which change at every step (U6).
  - One pass over round 1 (18.9 h) takes about 19 min at the target, 5-13 min at k = 20 and 50-120 min at k = 200.
  - The run of 39 steps in 86 min (`runs/grown/step3/tune_n54`) rebuilt everything at every step through a
    per-sample filter on the CPU.
- **The training loop, after the first night (2026-12-03; decisions D23-D24).** The night's rung 9 took 35 s per
  step on 15.4 min of music (`two_stage_plan_results.md`, step 2): every step solved and differentiated four whole
  pieces, the solve ran unpreconditioned on a matrix of condition 5e11 (a cold solve 93 iterations) and hit its cap
  of 40 iterations from step 16 on, which biases the gradient (U14: 20 warm iterations leave it off by up to 4 %
  after a 1-cent move). The owner: "it's an implementation problem, no? Sounds incredibly slow". So:
  - a step is a random segment of 20-30 s with a 3 s lead for the path's tail, not whole pieces; the shared numbers
    (per key, rows, path) get a gradient of the same kind at a thirtieth of the cost, and a piece no longer has to fit
    in memory whole;
  - the per-strike blocks of D6 serve as the solve's preconditioner, refreshed every few steps;
  - the solve runs to a convergence criterion, with its iteration count logged; a cap is an alarm, not a budget;
  - one step is timed before anything trains, and every run logs the objective, the inner iterations, the step time
    and checkpoints at an interval that loses minutes, not the run (the `fitting` skill).
- **The residual's structure (2026-12-03; D25-D26).** Everything the rows cannot place is noise to this model, and
  it is not noise: energy at frequencies no bank mode has; a context effect on a struck note's own partials other
  than its decay under the pedal; any deterministic, phase-coherent context effect (every generic row is a variance
  term, so the model can only call it random energy and the player draws random phases); anything the MIDI predicts
  through a feature no row uses (`interactions.md` 5). The owner: "this is not actually noise of course, so does it
  make sense to treat it as such". It makes sense only as a stage, on two conditions:
  - the residual is read for structure against the MIDI, so that "noise" is a tested claim: its energy against the
    predicted variance by the count of open strings, the pedal state, the time since the last release, re-strike or
    not, beside the regions of 3. This reading is an alarm of the objective's own kind, not a new measure. 1c cannot
    show these gaps, since Pianoteq's resonance is all on string and board modes; MAESTRO can (step 2);
  - when structure shows, it gets a home rather than a wider variance. The homes, from narrow to wide, for the
    plan's next revision after step 2's first reading: the noise variance made a function of the context features
    per band (still random in the player, but it takes the bias off the other parameters); the generic row allowed
    to put energy on any mode the instrument has, struck keys' and board modes included, not only open strings'
    partials; a general additive term driven by the MIDI context, constrained to zero at zero context so it cannot
    carry per-key error, read against the rows one at a time (the owner's "go wide and then see what the gradient
    rewards"). Unmodelled structure does not stay in the residual: any parameter whose effect correlates with it
    takes a share (the leak that 1b and 1c measure for the rows), and the player never makes it.

## 4. Steps

Each step trains every part, together; nothing is frozen. Check runs take about 30 min, on part of round 1 where
needed. There is one long training on MAESTRO, after the known answers pass.

### 4.0 Checked before building (2026-12-02)

Four assumptions, and then two points of a review of the plan, could be tested without building it
(`runs/plan_checks/`, each script with its output).

- **U12, strikes drawn from the prior: fails.**
  - What was run: the check of `grown_synth.md` 14.3 (13 keys, the held-out velocities 50 and 90, the envelope
    error over 0.1-2.95 s against the three takes).
  - Result: strikes drawn from the bank's prior read 6.5 dB in the median, worse than the table's on 13 of 13
    keys. The table reads 4.2, two takes 4.2, and the prior's main pattern 5.3. The check reproduces 14.3 (two
    takes 4.23 there and here).
  - Then the player's own strike (D15): the table's strike with each partial at the prior's power reads 4.35, 0.14
    dB over the table in the median, worse on 8 of 13 keys. The earlier variants read the same as before.
  - Blind spot: the envelope reading cannot see the phases between partials.
  - Changed: the player's strike (2, per strike).
- **U6, speed: the core holds.**
  - What was run: the solve's operator (`grown_ctx.Design`) in torch, checked against numpy to 3e-7.
  - Result: on pieces of 142 and 702 s, 26 and 8.3 ms per minute per iteration. With 8 registers, the path and
    the weights in an STFT of 2048 / 512: 31 and 13 ms.
  - The CPU reference in that script (0.72-0.77 and 0.43-0.45 s per minute, "x30" and "x54") does not reproduce.
    Timed again, the CPU takes 0.12-0.18 s per minute on the 142 s piece, with or without torch imported
    (`u6_gpu_speed/cpu_warm.txt`, `cpu_torch.txt`), as 15.8 had it, so the GPU is about 5-7 times faster there. The
    cause of the slow figures is not established; the tuning search's FFTs were probably running on the CPU at the
    time (its outputs are dated 15:51-15:53, U6's 15:49). The 702 s piece was not timed again.
  - What it leaves out: what 3 lists as not timed.
  - Changed: the speed figures in 3.
- **U8, one instrument and one tuning in 2018: fails as stated.**
  - The measure: the spectral tuning search (D8). Known answers on Pianoteq's renders: shifts of 0 and +3 cents read
    -0.07 and +2.91 (352 keys); a key's estimate has about 0.9 cents of noise. A key's offset is the median
    deviation of its first four kept partials (peaks searched at partials 1-8).
  - Overall pitch re Pianoteq: R1 +0.8 (pieces -0.2 to +1.9), R2 +3.2, R3 +2.4 cents.
  - Each key's tuning profile, with the overall pitch removed, between two pieces of one round: 1.36 cents rms
    within a recital group (n 350 pairs), 1.53 between groups (n 2341), against 1.26 for two estimates of one
    tuning. So the tuning moves within a round by about 0.9 cents rms between groups (a 47 % excess of variance
    over 2,341 pairs: measured) and perhaps 0.5 within a group (16 % over 350 pairs that share pieces: a hint). A
    recital group is a file-name label; what it stands for is not known. The round profiles are 1.6-2.4 cents rms
    apart.
  - Round 3's stretch pattern (the deviations' slope against n^2, per key) correlates 0.51 with rounds 1 and 2.
    Seven random round-1 pieces correlate 0.78-0.95 with the rest of round 1. Round 3's file names say "Chamber",
    and MAESTRO's CSV lists solo works (Berg, Scriabin, Chopin, Bach, Brahms, Beethoven, Mozart). Another room,
    instrument or setup fits; its repertoire was not excluded as the cause.
  - Changed: a session is a round (1); tuning per key and round, a departure per key and recital group, and a pitch
    per piece (2).
- **U1, one hall over 2018: not falsified for rounds 1 and 2, and only as far as T60 can see.**
  - What was run: P4 on 400 free decays.
  - Result: R1 and R2 agree within their 90 % intervals at 250 Hz-2 kHz (1 kHz: 1.82 and 1.87 s). All rounds
    together give 2.30 / 1.82 / 1.40 s at 250 Hz / 1 kHz / 4 kHz, close to the record's 2.3 / 1.75 / 1.5.
  - Round 3 has 11 decays at two bands (n 7 and 5): too few to tell another room with a similar T60. Its hall is
    unchecked.
  - In the early reading (below), round 2 at 4 kHz reads +6.9 against round 1's +2.9 (n 17 and 47; about three
    standard errors from the 10-90 % spreads, mine); the other bands agree. A hint that round 2's setup differs at
    the top.
  - What it cannot see: whether the waveform repeats.
- **The direct-to-reverberant ratio** (a point of the review): on the scale of a planted hall, about +2 dB at 500 Hz, +6
  at 1-2 kHz, +8 at 4 kHz, and over +10 at 125-250 Hz.
  - The measure: P4's early reading (the 50 ms before a free decay's stop over the reverberant line at the stop),
    on the same 400 decays.
  - Known answer: Pianoteq's dry renders of the same MIDI at the same decays, through a planted hall (a direct
    impulse and a noise tail with 2018's T60 per band). The planted ratios 0, +3, +6 and +10 dB read in order in
    every band, but 3-12 dB under what a steady source would give, by band and level: the notes decay before the
    stop and the dampers take time. So MAESTRO's readings are placed on the planted ones, not converted by formula
    (`u1_hall/drr.txt`).
  - MAESTRO's median early reading per band: +5.3 dB at 250 Hz, +2.4 at 500 Hz, +2.1 at 1 kHz, +2.9 at 2 kHz, +3.8 at
    4 kHz (n 127, 214, 179, 151, 64). The spread per decay is wide (10-90 % about 8 dB).
  - What it leaves out: the calibration is Pianoteq's notes and dampers, not the Yamaha's; the real hall's early
    reflections count as direct here, while the planted one has none.
  - Changed: step 1's planted hall (+3 dB was a stand-in).

### Step 0: the solve on the GPU

**Built**: the solve with stereo, the path, the residual's weights and the random rows' variance. The operator's
core exists (4.0).
- It is checked against the CPU solve on that solve's test passage (to 1e-6).
- It is timed per minute of music on round-1 pieces, whole and cut into stretches.
- Built and timed with it: the per-strike posterior blocks and the preconditioner by probing (3), the onset
  search per strike, and the diagonal curvature for the prior widths (2).
- Read on a few steps:
  - k, the number of iterations a warm start needs under the residual's weights;
  - the gradient at k iterations, against the gradient at a full solve (U14);
  - the gradient with the blocks' estimate of the log-determinant's term, against without it, for every kind of
    parameter (U5);
  - the blocks' estimate of the log-determinant per sample on one held-out piece (3, the reading).

**What the result changes**:
- If a step takes well over the target, the check runs use part of round 1. The model stays the same size.
- If the gradient at k strays, k goes up, or the solve gets a better preconditioner, before anything trains on it.
- If the log-determinant's term moves a kind of parameter's gradient, the training keeps the blocks' estimate of it.

**Result**: `docs/two_stage_plan_results.md`, step 0 (with the rows of 2).

### Step 1: known answers on Pianoteq

These are code and form checks on the 2018 renders. They show whether the parts find what they should and leave
alone what they should not. They do not show that the parts will do so on MAESTRO.

**Where it starts** (cited, `from_music.md` 9.5 at 8dffca3; tables in `runs/grown/stats/wet`). The same kind of
known answer was run on the from-music route: the 93 renders through a noise-tail hall (T60 2 s, +3 dB direct), onsets
scattered by 6 ms. The read without a hall term lost about 10 dB of reach; the hall's level, estimated by moments
alternating with the tables, did not converge (it climbed every round); its T60 read 1.5-3.0 s against 2.0. The
plan's answer to that is the hall inside the likelihood with fixed gauges (D3), which is a different estimator; this
step is where it meets that result.

Common to all four fits:
- the whole model of 2;
- the MIDI times moved by MAESTRO's onset scatter;
- the render passed through a known stereo hall with a response per key, alike within a register but not equal,
  in both parts (decision): a direct impulse with a few early reflections at 5-30 ms whose delays and gains move
  along the register, and a noise tail decaying at 2018's T60 per band (4.0), at a direct-to-reverberant ratio
  per band that reads like MAESTRO's on P4 (4.0: about +2 dB at 500 Hz, +6 at 1-2 kHz, +8 at 4 kHz, +10 or more
  at 125-250 Hz). The per-key difference in the direct part is what a register's path cannot hold (2); with the
  difference in the tail alone, the test below would pass without meeting it. So the eight registers are an
  approximation here, as on MAESTRO.

**1a. Resonance off, right inner structure, known changes.** The scaffold the fit starts from has every adapted
number (tuning, inharmonicity, partial shifts, decay factors, strike levels, attack gains) changed by a known random
amount on two thirds of the keys. The other third is left at the true values.
- **What must come back**:
  - each changed number, in that number;
  - the unchanged keys' numbers, moved by no more than the planted hall's direct and early colour explains: each
    key's direct part (the first 30 ms) against its register's mean direct part, at each of its partials. The
    tail's colour is the path's to take (2), so it is not allowed for. The expectation is computed before the run,
    per number (rule 6 of 15.3). Movement beyond it is a number taking up the hall's tail, the dampers or the onset
    scatter, or the path failing to take its colour;
  - the path against the hidden responses per frequency, not only its T60 and direct-to-reverberant ratio: where
    it departs from the register's mean response, which keys' error it holds;
  - coupling, the halo and the generic open strings near zero, since the render has no resonance, and the generic
    pedal factor at 1 (the pedal changes nothing with the resonance at 0, `lab_pedal.txt`). Dampers, soft pedal, the
    contact term and the noises are Pianoteq's own and need not be zero (its preset renders damper, pedal and
    key-release noises);
  - the damper rate, against Pianoteq's release takes (`pianoteq.md` 2);
  - each strike's partial energies, within about 1 dB of the takes (the reading of 15.9).
- **A miss** is fixed in the code or the form here, where the answer is known.
- **Result**: `docs/two_stage_plan_results.md`, step 1a.

**1b. Resonance off, wrong inner structure.** As 1a, but each partial's inner pattern is taken from a neighbouring
key.
- Coupling, the halo and the generic open strings must stay near zero, and the generic pedal factor at 1. This check
  holds the hard part: per-key error that looks like context.
- A row that fills up is taking per-key error. It is dropped or given a narrower form before MAESTRO; the generic
  rows are first in line.
- Also read:
  - how far the adapted numbers land from 1a's. That is what an inner structure the music cannot change does to
    them (U9);
  - how much of the wrong inner structure lands in the path (its departure from 1a's path);
  - the player from these numbers against Pianoteq's own single notes, the reading of 14.3, beside 1a's player.
    That is what a wrong inner structure costs the played sound, in one kind of error (U4, U12).
- **Result**: not run; `docs/two_stage_plan_results.md`.

**1c. Resonance on, right inner structure.**
- The coupling and halo learned from the music are run on the lab's held-key case. They must give its ring: +27 to
  +36 dB over the two notes alone for the three related pairs, about +5 dB for the one unrelated pair
  (`grown_synth.md` 15.10). The fit never sees the lab case. The unrelated pair is what separates the halo from the
  coupling, since their levels are alike (2).
- Also fitted one row at a time: coupling without the generic pedal decay and the reverse, the halo without the
  generic open strings and the reverse (2, the collinearity rule), each read on the lab case too.
- A miss means the coupling's form changes.
- **Result**: not run; `docs/two_stage_plan_results.md`.

**1d. A differently set piano** (spec v2's D, `docs/grown_training_spec_v2.md` at 8dffca3; `grown_synth.md` 15.10,
"what would settle the middle"). Pianoteq's Steinway D with its unisons and hammer set differently, rendered as
the 2018 music and as single notes (about 25 min: the 93 pieces took 18 min and the note set 5, `pianoteq.md` 2).
The fit starts from the first piano's scaffold, as on MAESTRO, with the resonance off.
- Read: the trained player against the second piano's own single notes, the reading of 14.3, beside the first
  piano's player against the same notes. That is a measured cost of a scaffold from another piano, where 1b's
  neighbour-key structure is only a stand-in.
- Also read: coupling, the halo and the generic open strings near zero and the generic pedal factor at 1, as in 1b.
- **Result**: not run; `docs/two_stage_plan_results.md`.

**What step 1 leaves out**:
- the Yamaha's own kind of per-key error (1d comes nearest);
- real coupling, which is not Pianoteq's;
- a real hall's drift over hours, real microphones and live noise.

### Step 2: MAESTRO, round 1 of 2018, everything at once

Check runs on part of round 1, then one long training. A random tenth of the pieces is held out. Rounds 2 and 3 come
after, as sessions of their own, starting from round 1's per-key numbers.

**Order on MAESTRO (the owner, 2026-12-03; D23).** The first training keeps the scaffold's per-key numbers frozen
(tuning, inharmonicity, partial shifts, decay factors, strike powers, attack gains) and fits only the context rows,
the dampers and pedals, the noises, the admittance, the path and the per-piece numbers: the owner's question, "can
you model just the interactions and not change the sound?". The per-key difference between piano A and the Yamaha
then stays in the residual at the struck keys' partials, where the noise per channel and band comes out above 1c's:
that gap is the per-key error's size in nats per band, a reading no other run gives. The rows are not confounded by
it, since their evidence is the contrast between frames where a string is open and frames where it is not, and the
per-key error does not move with that contrast; the one leak is per-key error at partials that coincide with open
related strings under the pedal, absorbed as ring variance (1c reads it). The rows read low where the Yamaha's
interaction shares a band with a large per-key error, since the Student-t discounts large residuals: a lower reading,
not a wrong one. The path takes the register-average colour difference between the pianos (1). The joint training,
per-key numbers adapting too, starts from this run's rows and path: "Individual note sounds are better in the real
recording than Pianoteq of course. So if that is possible we do that" (the owner). D14's "one training with every
part" becomes two, both with every part in the model.

**Read** (alarms):
- the held-out bits by region (3);
- the residual against the predicted variance by MIDI context (3, "The residual's structure"): the count of open
  strings, the pedal state, the time since the last release, re-strike or not. Structure here is an interaction the
  rows do not place;
- the noise per channel and band against 1c's (the per-key error's size, in the frozen run);
- the share of each key's strikes with the pedal up, from the MIDI, before any row is read: only those frames carry
  the contrast that keeps per-key error out of a row;
- the path's T60, against the hall's measured one on 2018 (`tone_measures.md` 10);
- the held-out pieces under the session's path, with only their per-piece numbers fitted (U1);
- the per-piece pitch and the per-key tuning: beyond 4.0's, a sign that round 1 is not one session;
- the residual by key within a register (U2);
- which rows the evidence keeps, generic ones included, and how large they come out against step 1's;
- the board modes, against the record: 8 below 330 Hz on one grand, swings of ±10-15 dB;
- the adapted numbers, for gross departures only. Piano A is not the Yamaha, so no answer exists for them.

**The player**, from the MIDI alone, on the held-out pieces.
- **Free-run alarm**: its level by segment against the recording, the reading of 14.3.
- **The ear ranks, blind**, three things:
  - the player;
  - the modal player from Pianoteq's tables (`grown_synth.md` 14.3), through the player's path, so that the hall is
    not what tells them apart;
  - MAESTRO's recording.

**What the result changes**:
- a T60 far from the hall's, or a path that fails on held-out pieces, changes the path's form (length, registers,
  per piece);
- per-group tuning departures well beyond 4.0's 0.9 cents mean round 1 is split into sessions;
- a row the evidence does not keep is dropped;
- if a generic row stays large while a physical row stays empty when the two are fitted one at a time (2, the
  collinearity rule), that physical form is missing what the music has, and the generic row's shape says where;
- if the player does not rank above the Pianoteq player, the free-run alarm and the held-out bits by region are read
  for where it goes wrong. The ear does not say why.

**Result**: `docs/two_stage_plan_results.md`, step 2 (a check run).

## 5. Decisions in one place

| | decision | reason | what would change it |
|---|---|---|---|
| D1 | 2018 first, round 1 first; a session is a round | the same MIDI exists as Pianoteq renders, resonance on and off; the hall's T60 was measured on 2018; the tuning and round 3's stretch differ by round (4.0) | none needed: the owner left the year open |
| D2 | every number pianos differ in adapts, with a prior toward piano A's; per partial, not only per key; a partial's inner structure is kept from piano A; each kind's prior width by EM with a diagonal Laplace estimate of each number's posterior variance | the rule in 2; the owner's rule (1: keep from Pianoteq only what the music cannot teach; the inner structure is the owner's example); a joint maximum over numbers and width does not exist | step 1a and 1b |
| D3 | the path as 8 register responses of 3 s per microphone, each a direct part of 30 ms with a set energy and a tail under a prior whose variance decays at the T60; a right-microphone departure per key and partial; fixed gauges | the hall's T60; one source position per register; it reverses 15.3's rule 3, whose danger 1a and 1b read; the tail's colour goes to the path, the direct part's per-key colour to the keys (2) | the path against the hidden responses (1a, 1b); the residual by key within a register; the held-out pieces |
| D4 | the residual per MDCT coefficient (2048, hop 1024): predicted variance, 2 x 2 across microphones, Student-t | an orthogonal transform keeps the priors' weight and gives bits per sample; 2, the residual | the held-out bits by region; the 43 ms steps against the attacks |
| D5 | no tracking | tracking takes model error and context alike | none planned |
| D6 | EM with per-strike posterior blocks for the strike prior, and the blocks' estimate of the log-determinant's term for every parameter | the full log-determinant is costly; the blocks have to be built (no closed form with the path) | U5; step 0 |
| D7 | Adam on batches of pieces | a noisy objective; its per-parameter scaling covers iRprop-'s reason; sign steps dropped | step sizes set on step 1's fits |
| D8 | tuning starts from a spectral search per key and piece | a time-domain gradient sees about one over the note's length | none planned |
| D9 | the hall is the player's last stage, switchable | the target is the recording; switched off, the per-key colour of the direct and early sound stays in the keys (1, 2) | the owner |
| D10 | physical and generic context rows, both in; each physical row and its generic twin also fitted one at a time, the generic one the remainder with a penalty | go wide; the generic rows hold what the forms miss; fitted together, their split is set by priors, not physics (2) | steps 1b, 1c |
| D11 | random rows integrated out in training, drawn in the player | as columns, ~10^8 per hour of music | none planned |
| D12 | coupling within 3 Hz | a string mode's bandwidth is 0.15-1 Hz | the admittance's fit at the edge of the reach |
| D13 | coupling and halo through one bridge admittance: 64 board modes below about 1.4 kHz, smooth above | the coupling is modal and swings ±10-15 dB (`interactions.md` 4) | the evidence's use of the modes |
| D14 | one MAESTRO training, with every part | the owner's point on confounding (1, my reading of it); the ear does not diagnose a part-built player | none planned |
| D15 | the player's strike is piano A's table strike, with each partial's power from the adapted prior | prior draws read 6.5 dB against the table's 4.2; the table at the prior's powers 4.35 (4.0) | a strike model that reads like the table |
| D16 | tuning per key and session, a departure per key and recital group, a pitch per piece | 4.0: the tuning moves about 0.9 cents rms between recital groups within a round (0.5 within a group is a hint), more between rounds; the pitch moves by piece | none planned |
| D17 | a gain per piece and microphone; a level term in the damper rate | cheaper to have than to test (U7, U10) | the evidence sets their sizes |
| D18 | the objective is the marginal likelihood with the amplitudes integrated out (solve, then score) | spec v2 asked the owner (its 6, question 2); a likelihood only with the amplitudes averaged over (its A3) | none planned |
| D19 | known answers on Pianoteq before MAESTRO | spec v2 asked the owner (its 6, question 4); a miss is cheap to place where the answer is known | none planned |
| D20 | the music's energy curves do not seed the scaffold | spec v2 asked the owner (its 6, question 1). Levels and decays are smooth in the objective, unlike tuning (D8); on MAESTRO the energy statistics carry the hall (`from_music.md` 9.5: worse with its hall estimate) | 1a's levels or decays slow or stuck |
| D21 | the onset offset searched per strike between solves | the likelihood in the offset has local optima at the high partials' periods | step 0's cost |
| D22 | step 1's planted hall at 2018's T60 and a ratio per band that reads like MAESTRO's | +3 dB was a stand-in; 4.0 placed MAESTRO on a planted scale | none planned |
| D23 | the first MAESTRO training with the per-key numbers frozen (interactions only); the joint one from its rows and path (2026-12-03) | the owner's question ("model just the interactions and not change the sound"); it removes the confounding the plan worries about and reads the per-key error as the noise above 1c's | the owner; the noise gap's size |
| D24 | training on random segments of 20-30 s with a 3 s lead; the per-strike blocks as the solve's preconditioner; the solve to convergence, a cap only as an alarm; one step timed first (2026-12-03) | the first night's 35 s steps on whole pieces, an unpreconditioned solve at condition 5e11 at its cap, the gradient's bias at the cap (U14) | the gradient on a segment set against the whole piece; the iteration count with the preconditioner |
| D25 | the residual read against the predicted variance by MIDI context, on 1c and on MAESTRO (2026-12-03) | what the rows cannot place is treated as noise and is not; the reading makes that a tested claim, in the objective's own units | none needed |
| D26 | a home for residual structure that shows (a context-dependent noise variance; the generic row on any mode of the instrument; a general MIDI-driven term at zero for zero context), in the plan's next revision, after step 2's first reading (2026-12-03) | unmodelled structure biases the parameters that can mimic it and is never played; "go wide and then see what the gradient rewards" (the owner) | step 2's residual-by-context reading: which contexts hold structure, and how much |
| D27 | the attack as built: seven octave-band gains per key on piano A's waveform; the waveform itself is open, not kept by the owner's rule (2026-12-04) | none on record for the bands (the first night's choice) or for keeping the waveform (the agent's untested belief that a strike in music cannot give an attack); the owner: "that sounds incorrect" | a waveform per key taught by all of that key's strikes, on a known answer, once the strike times are placed |

## 6. What it rests on, untested

- **U1. The hall stays the same over a session.** Its T60 does across rounds 1 and 2; round 3's is unchecked (4.0).
  Round 2's direct-to-reverberant reading at 4 kHz differs from round 1's (4.0): a hint of a change at the top.
  Whether its waveform repeats is not seen. If it does not, the path is fitted per piece, or its late part becomes
  a variance, which weakens what context can be learned against. Step 2 reads this on held-out pieces.
- **U2. Eight register responses carry the path well enough.** The tail's colour per key goes into the path where
  partials do not overlap (2); what differs between a register's keys in the direct and early sound goes into the
  keys' per-partial numbers. Its size on the Yamaha is not measured (the 4.5 dB sd of
  `runs/grown/stats/lab/hall_colour.txt` is the tail's colour, which the path can hold). Read from the residual by
  key within a register, and on the known answer in 1a, whose planted hall differs per key in both parts.
- **U3. Where the struck note still sounds, context's forms do not take the Yamaha's per-key error.**
  - Once the driver is damped and other strings stay open, the ring stands out: +27 to +36 dB over what the notes
    alone leave (`grown_synth.md` 15.10).
  - With the pedal down the driver keeps sounding. There the halo, 30-45 dB under the struck note (read,
    `interactions.md` 4), and the open strings' share overlap a per-key error that is -28.5 dB on Pianoteq's own
    notes (14.2) and larger with piano A on the Yamaha (mine).
  - The pedal's change to a struck note's own decay is larger: up to +9 dB at 2-4 s on Pianoteq (`interactions.md`
    2), and the fundamental's T60 rises 40-65 % on one real grand (read, `interactions.md` 4).
  - Step 1b covers one kind of per-key error, not the Yamaha's.
- **U4. Piano A's inner structure, with the numbers adapted, is near enough to the Yamaha.** The owner accepted the
  beating. What another piano's structure costs is measured on Pianoteq in 1b and 1d; on the Yamaha only the ear
  tells. Piano A's attack waveform and the missing partials are in the build without the rule's reason (2): what
  they cost on the Yamaha is untested, and whether the music can teach them is open.
- **U5. Per-strike posterior blocks are good enough for the log-determinant's term.** It enters every parameter
  that changes the columns or the weights (3). The left-out part matters most where strikes overlap (chords, the
  pedal). There the partials that carry a note's power are the least separable: on Pianoteq, partials 2-4 reach
  u ≥ 0.9 in only 9-19 % of strikes (`grown_synth.md` 15.8). Step 0 reads the term's size per kind of parameter.
- **U6. The whole step reaches the target.** The core does (4.0). Not timed: k under the residual's weights, whose
  span (the noise floor against the partials) may raise it, and nothing on record sets it (3); the Student-t
  reweighting; the onset search; the per-strike blocks and the preconditioner, by probing; the coupled normal
  modes. If the target is missed, check runs use less music.
- **U7. The MIDI's velocities and pedal values mean the same thing over a session.** A recording gain that moves
  between pieces is now a parameter (D17).
- **U8. One instrument per round.** Round 3 differs from rounds 1 and 2 in its stretch, and its files are labelled
  "Chamber" (4.0). Within a round the tuning moves by about 0.9 cents rms between recital groups (0.5 within a
  group is a hint), which the per-group departures hold (2).
- **U9. Parts that keep to their own sound on the Pianoteq twin do the same on MAESTRO.** The twin lacks the real
  hall's drift, live noise, and the Yamaha's own error. Steps 1b and 1d show how much a wrong inner structure moves
  the numbers. Nothing shows which part takes up a real hall's drift.
- **U10. A damper rate per CC64 value, with a level term, is close enough** for the third of strikes that start
  under a part-pressed or moving pedal.
- **U11. The coupling's size per pair of keys inherits piano A's detunings within a unison.** The ring depends on
  how far an open string's partial sits from its driver, within about 1 Hz. The owner accepted A's beating for a
  key's own sound. Of what it does to the coupling: "probably, let's find out haha" (owner).
- **U12. Piano A's table strikes, with MAESTRO's powers, are near enough to the Yamaha's strikes.** Drawing
  from the prior failed (4.0), so the player uses the table; at the prior's powers it reads within 0.14 dB of the
  table on Pianoteq (4.0). Another piano's strikes are measured in 1d; on the Yamaha only the ear tells.
- **U13. Music fixes the bridge's 64 board modes, with their shapes along the bridge.**
- **U14. A warm solve that stops after k iterations gives a gradient close to the converged one.** Step 0 reads
  this. Read (2026-12-03): 20 iterations leave it off by up to 4 % after a 1-cent move, 50 by 0.02 %; the first
  night's training ran at a cap of 40 it hit every step (D24).
- **U15. The rows' places suffice: what they cannot hold is small enough to be noise.** Every row puts energy on an
  open string's partials or on the struck key's decay; anything elsewhere, or deterministic in its context, or
  driven by a MIDI feature no row uses, is noise to the model (3, "The residual's structure"). Step 2's
  residual-by-context reading (D25) tests it; D26 is the answer if it fails.

## 7. Not in this plan

- **Real time on a CPU.**
  - With the pedal down, the open strings add about 4,700 modes for 88 keys.
  - The 10 ns per mode and sample on record (`grown_synth.md` 7) is the filter's, with its loss and gradient. At
    that speed they would take 1.1 s per second of sound.
  - The player runs no filter: a mode is one complex multiply-add per sample. Its speed on a laptop core is not
    measured.
  - The path's 16 convolutions of 3 s are not timed either.
  - This comes after step 2. The model is not built with a CPU budget as a constraint, which is a risk of its own.
- **The other nine years.** Each is a session of its own, with its per-session parts fitted again.
- **A network for what the residual holds.** Narrowed on 2026-12-03 to the homes of D26, which come after step 2's
  first reading of the residual by context says where the structure is.
- **The humanizer** (parked, `state.md` 5).

## 8. Open for the owner

- **Q1.** May a partial the scaffold lacks be added from the music? As first written, this said adding one is
  structure taken from music, which the direction rules out. That misread the rule. By the rule as the owner states
  it (1, 2026-12-04), the answer follows (my reading; the owner has not been asked about these partials by name):
  yes, if the music can teach it. What is left is a test, not the owner's question: whether the music can teach a
  partial the bank lacks, and likewise a key's attack waveform (2, D27). Neither is run. Until then those partials
  are not played and the attack keeps piano A's waveform.
