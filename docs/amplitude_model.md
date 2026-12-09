# The amplitude model (proposal, second version, 2026-12-05)

Status: a proposal. The first version was reviewed by the owner the same day (25 points and four flags); this version
is the rework the owner asked for ("yes please do"). Nothing here is built, and nothing is approved. Labels as
elsewhere: run, read, mine, the owner's (quoted). `docs/state.md` does not point here yet.

What changed from the first version:
- The hand-set divisions go first, because the interaction's result depends on them (section 2).
- The interaction is per key pair and covers the attack, the ring and keys struck together. It is no longer a column
  for partner partials within 3 Hz (section 4).
- Nothing is assumed to work out: section 5 lists what is looked into before anything is built, and what each
  outcome changes.
- The interaction's known answer is Pianoteq with its resonance on and off, which contains the misfit (section 7).
- The counts, the player's rule and the estimator are corrected (sections 3 and 6). Section 11 goes through the
  review point by point.

## 1. What it is for

A player from the MIDI has to produce each strike's amplitudes: how hard every mode of the piano is set going, and
with what phase. Today it takes them from a table. This proposal replaces the table with a model that learns, from
the music, how a strike depends on its key, its velocity, the pedals and what else is sounding.

Why the amplitudes: the resynthesis and the player share the modes, the attack waveform and the room path, and differ
only in each strike's amplitudes, solved from the audio in one and taken from the MIDI in the other (read, the
`two_stage/level` row of `runs/README.md`). The owner on the resynthesis: "the ceiling is good", with a slight problem
in the attacks; on the players (blind, 2026-12-04): "the scaffold, rung E and rung G sound much the same, and the
recording clearly better". The two were heard on different passages, never side by side; section 7 puts them in one
set.

What the table is (read, `pianonn/stage2_ctx.py` 558-591, `pianonn/bench.py` 28): a strike's amplitudes are random
around zero, sized by the partial, the nearest of the bank's velocities and the soft pedal, with Pianoteq's pattern
within a partial. A re-strike adds to what rings and knows nothing else about it. Strings that were not struck have no
modes in the model.

The owner's direction:
- "an error term per key and per key interaction, shared across all strikes"; "also the context for what happened
  before ... pedal levels, restrikes, things ringing"; "and also of course individual velocities"; the piano's own
  state as the context: "yes, plus the pedal".
- The interaction term "is meant to cover how one key sounding changes another key sounding: one key's ringing
  strings acting on another's, in the attack and in the ring, including keys struck at the same time. The 3 Hz
  reading is not that."
- Divisions: "where a division has no reason, use a number per key (and per velocity) tied to its neighbours by a
  prior; a division with a reason is fine" (`docs/state.md` 2).
- "These problems are to be looked into, not assumed to work out."

## 2. The divisions

Every number the fit shares across a hand-set group, what replaces it, and what that costs. Shapes are read from the
fit (`runs/two_stage/rungG/fit.pt`) and the code.

| number | shared today across | proposed | to look into |
|---|---|---|---|
| room path (2 x 8 x 72,000 taps) | 8 blocks of 11 keys | a response per key, each tied to its two neighbours by a prior | cost: the convolution takes 88 signals instead of 8 (`pianonn/stage2.py` 144-175); one step is timed first (5a) |
| kappa (8 x 7) | blocks; 7 octave bands | a value per key | its map is stored per block ([8, 3, frames, bins], `pianonn/stage2_seg.py` 351-357): per key it is 11 times the memory, about 7.6 GB for a 5-minute piece (mine), so it has to be stored per strike |
| damper law: centre, width, delay, level (4 x 8) | blocks | per key | - |
| soft pedal's exponent (8) | blocks | per key | it reads 1 in three blocks and 22-66 in five (run): the form itself is in doubt |
| noise bursts at events (2 x 8 x 2,400) | blocks | per key | - |
| strike powers (2,225 x 16) | the nearest of 12 velocities | a value per velocity, tied along velocity (section 3) | - |
| attack gains (88 x 7) | 7 octave bands | not changed here | the attack's waveform is open (plan D27); freeing it lost bits held out (run, `two_stage/wave`) |
| noise floor per piece (2 x 7), kappa's 7 bands | octave bands | not changed here | no reason on record for the bands; a value per bin tied to its neighbours is the default, second in line |
| a note's end at pedal value 64 | one switch | stays | a reading on record: the release drop is -17 dB at CC 40-64 and -5.3 dB at 64-80 (`docs/interactions.md` 3) |

On record against the blocks (run): paths of thinly played registers at +27 and +34 dB outside their first sample
(rung E), damper delays of -18 and -16 ms (rung G), and a partner string told from the struck one mainly through its
block's path (88 % of its column outside the struck key's own columns in another block, 23 % in the same;
`scratch/pair_collinear/log.txt`, one window, n = 162).

A path per key has 12.7 million numbers against today's 1.15 million. Two things have to hold for that to be a fit and
not junk, and neither is assumed:
- **Data.** The four training pieces leave 27 keys unplayed and 43 under 20 strikes (run,
  `scratch/session_counts3.py`). So the divisions cannot be removed on these four pieces (section 6).
- **The prior's width.** It is learned, by key distance and by time along the response. The thin registers' junk grew
  under a prior that did not stop it; whether the neighbour prior does is read on the same reading (the path's level
  outside its first sample, per key).

If a path per key is too slow (5a), the fallback has a reason: one room, and keys that differ by where their strings
sit on the bridge. That is one response for the room and a short filter per key (decision D2, only if needed).

## 3. The own strike

Per key and partial group, the second moment of the strike's amplitudes over the group's modes: the group's power and
its pattern. It does not depend on the strike's exact time (mine: a timing error turns a group's modes together), so
the 4-6 ms scatter does not blur it.

- **Per velocity.** A value for every velocity 1-127, tied along velocity by a smoothness prior whose width is
  learned. The size: the groups' second moments are 50,628 real numbers at one velocity (run,
  `scratch/review_checks.py`), so 6.4 million stored values; how many of them the data set is the prior's business.
  (The first version's "about 460,000" was wrong: 12 nodes would have been 608,000.)
- **Across keys.** A group's power relative to Pianoteq's is tied to the same partial's of the neighbouring keys.
  The pattern cannot be tied that way (neighbouring keys' groups have different modes) and falls back to Pianoteq's
  where a key is thin.
- **Start.** Pianoteq's, taken between the bank's 12 velocities by interpolation (decision D4).

**What the player plays** (decision D5, replacing the first version's rule, which did not return the learned power).
A second moment cannot say which part of it every strike repeats and which part differs from strike to strike. The
proposal: split it into a repeated pattern and a spread, a = (pattern + spread draw) times one phase per strike, with
power(pattern) + power(spread) equal to the learned power by construction. The player plays the pattern with the
table's phase and a fresh draw of the spread for every strike. So the learned power is returned whatever the split,
and the spread is heard. The split is estimated from the solved strikes aligned in phase. That estimate is what
rung H's means were, and its player came out 2.3-4.3 dB over the recording; here the level cannot move with it, only
the share. Whether the share is estimated right is checked on a planted answer (section 7).

**Why this should be audible when rung G's powers were not** is not known. What is new against rung G: the pattern
within a group, a value per velocity, the spread played, the estimator corrected (section 6). The listening set
decides; section 7 says what makes a "can't tell" count.

## 4. The interaction

One object per ordered pair of keys (j acting on i), shared across all strikes, starting at zero. Its strength is
tied by a prior to the same interval one key up and down, (i+1, j+1) and (i-1, j-1), not to (i, j+1): which partials
coincide is set by the interval (mine; on record, held 45 and struck 57 ring at +33.6 dB and held 46 at +5.3). It has three parts, one for each way key j can change what key i does in this model's basis. Each is
switched by j's context, taken from the piano's state and the pedal.

| part | when | what it does | new unknowns in the solve |
|---|---|---|---|
| **A. j rings, i is struck** (the attack) | j is sounding at i's strike, or struck in the same chord | adds to i's strike amplitudes a part that follows j's ringing amplitudes, phase included, through coefficients between modes of the two keys that are close in frequency | none: it is a mean of i's amplitudes given j's, so the prior ties strikes together |
| **B. j is free, i is struck** | j's strings are undamped (its key down, or the pedal by the damper law's own curve) | changes i's own pattern and power: a small matrix per group of i and key j, weighted by how free j is | none |
| **C. i is struck, j rings on** (the ring) | j is free by its own key (or has no damper) when i is struck | sets j's modes going from i's strike amplitudes | columns for j's modes at i's strike, with a prior mean from i's amplitudes |

Why these three, from the record (`docs/interactions.md` 2-3):
- A: on MAESTRO a re-strike's fundamental follows the phase of what rings (±5 dB). An open string "answers its driver
  with a fixed phase". A part locked to j's ringing signal survives the timing scatter (mine: the scatter enters only
  through the two modes' frequency difference, a few Hz times 5 ms).
- B: on Pianoteq the pedal changes a struck note's own partials both ways, by up to +9 dB at 2-4 s and little at
  0.1-0.5 s. That is a change of which of the group's modes carry the energy, which a pattern holds.
- C: an open key's ring after the struck key's release is made of the open key's own modes (30-37 dB under the
  struck note, one key, no pedal; under the pedal every key is open and the sum is not on record).

Choices in the form, each to be checked and not assumed:
- **Which modes pair up.** A string answers a drive only near its own frequencies (a mode is 0.15-1 Hz wide, plan
  D12), so coefficients are kept for mode pairs within a frequency window. The window is a limit on compute, not a
  claim: the fitted coefficients have to fall off inside it, or it is widened (decision D7). All modes of both
  groups, not one chosen mode.
- **C only where j is free by its own key.** Under the pedal both keys ring on together, and a partner's column
  through the same path lies 78-90 % inside the struck key's own columns (run, `scratch/pair_collinear/log.txt`), so
  there the ring is carried by B. A column of j's own is needed where i is damped and j is not. Mine; with a path
  per key the collinear share may differ (5d reads it directly).
- **Keys struck together** are in A, B and C with no special case: each is free and ringing for the other. On record:
  keys sharing a partial and struck within 50 ms are 16-21 ms apart (sd).
- **Linear.** Strings and soundboard add up, so the coupling is a linear map on amplitudes; velocity and the pedals
  enter through the weights and through section 3. The coefficients can be read (their fall-off, their size by
  pair). If the linear form proves too stiff the map becomes a network; not excluded (decision D6).

How much the music holds (run, `scratch/pair_events.py`; 7,656 ordered pairs):

| context at i's strike | four training pieces: pairs with 20+ events | 2018 round 1 less the held-out piece (73 pieces): 20+ / 100+ |
|---|---|---|
| j ringing | 5 % | 74 % / 53 % |
| j's key held, pedal up | 0 % | 38 % / 16 % |
| j struck within 50 ms | 0 % | 52 % / 28 % |

So on four pieces the pair terms have no data. On the whole round the pairs under 20 events are the ones music
rarely plays: pairs with 20 or more hold 99.6 %, 95.7 % and 98.5 % of the events in the three rows
(`scratch/pair_events2.py`). A thin pair stays near its prior, which is today's behaviour; the prior reaches few of
them (13-35 % have a pair of the same interval within two keys at 20 or more). Under the
pedal (60 % of strikes) every key is free at once, so B's per-pair numbers are told apart only by the strikes with
keys held and the pedal up; their sum over j is what the pedal strikes hold.

**Telling an interaction from absorbed error** (the review's 14, 18, 19). The own strike is free to fit everything
that does not depend on j, so the pair terms get only what varies with j's context. That is an argument, not a
check. The checks:
- the same fit with j's context shuffled (A: j's phase turned at random; B, C: the context taken from another time)
  gives the gain that sheer numbers buy; a term counts by what it gains over that;
- Pianoteq with the resonance at 0: the terms must come out at the shuffled level (section 7).

## 5. Looked into first

Each is minutes of compute, on what exists. None is a build.

| | question | how | what the outcome changes |
|---|---|---|---|
| a | What does one step cost with a path per key and kappa per key? | time one step on one window | if 30 minutes still give about 100 steps (today 300; the bar is mine): per key. Otherwise the room-and-key-filter fallback (D2), timed the same way |
| b | How far is the per-strike block from the exact posterior where strikes share modes? | one window, the exact second moment by probing against the block's | large: joint blocks for strikes that share modes before any second moment is learned. Small: the shortcut stays, and rung H's rise has another cause |
| c | Does the loop's gradient match the whole objective? | finite differences of the objective on one window, one number of each kind | the review's 17 (a term left out; I have not identified it). A mismatch is fixed before anything is trained |
| d | What is Pianoteq's resonance made of in this basis? | on the pieces where on minus off stands clear (below), solve the difference signal on the struck keys' own columns and on free keys' columns | how much is B (own modes) and how much needs C; which modes; the frequency window |
| e | Do the solved amplitudes hold the interaction at all? | the solved amplitudes of struck keys regressed on j's context (parts A and B), against the shuffled context: Pianoteq on, Pianoteq off, MAESTRO | nothing over the shuffle on Pianoteq on: this basis cannot see it at today's fit, and section 4 is not built as written. Seen on Pianoteq on and not off: the measure works, and MAESTRO's reading means something |

On d (run, `scratch/onoff_diff.py`, `scratch/onoff_floor.py`; first 60 s, left channel): the renders with the
resonance on and at 0 are sample-aligned (lag 0), and their difference is 7-18 dB under the on render (7 pieces). Two
renders with the resonance on do not subtract to nothing either: their sample-by-sample difference is 9, 19, 28 and
29 dB under the render on four pieces (on record: "Pianoteq varies every strike", waveform difference -7 to -31 dB,
`docs/pianoteq.md` 15). That is a difference of waveform, not of loudness: the two takes' levels agree within 0.1 dB
overall and within 0.06-0.20 dB in the median 50 ms frame (`scratch/take_levels.py`, 6 pieces). On two of the four
the on-off difference stands 14-15 dB over that floor; on the other two it does not. So the plain difference is a
clean signal on some pieces only, and those are the ones used. What Pianoteq varies between takes is not checked.

## 6. Training and data

The objective stays the marginal likelihood with the amplitudes integrated out (plan D4, D18). Kappa is the fit's own
(per key after section 2), and every reading states it.

- **Updates in closed form where there is one** (the own strike's second moment; A's, B's and C's coefficients as
  regressions on the solved amplitudes and their posterior), not gradient steps as for the path, which came out
  10-17 dB short on its known answer (`docs/two_stage_plan_results.md` 450).
- **A in the solve.** The mean of i's amplitudes given j's makes the prior tie strikes together; the solve keeps its
  unknowns. The build may start from the last solve's amplitudes instead (a fixed-point step, as the damper's level
  term is); which one is decision D8.
- **The posterior's second moment** as 5b decides. Today's block shortcut reads too small where strikes overlap.
- **Own strike and pair terms together**, not one after the other: within a key they trade (the review's 18), and
  one listening set judges the batch.

Data (run, `scratch/session_counts3.py`, `scratch/pair_events.py`):

| | pieces | audio | strikes | keys with under 20 strikes | (key, velocity) cells with no strike within 4 velocity units |
|---|---|---|---|---|---|
| the four training pieces | 4 | 15 min | 5,199 | 43 | 53 % |
| picked for cover | 8 | 59 min | - | 0 unplayed | 5 % |
| round 1 less the held-out piece | 73 | 1,131 min | 593,294 | 4 | 3 % |

The references cost 9-17 s per minute of audio (run: 136-257 s for the four pieces, `two_stage/grid`), built for
whole pieces (`pianonn/stage2_seg.py` 330). The whole round is 2.8-5.4 hours of references before a step is taken.
Decision D9: references per window, so that windows are drawn over all 73 pieces and only what is drawn is built.
Until that exists, pieces picked for cover. That round 1 is one piano and one microphone setting is plan D1's
decision, with its own check (the tuning per recital group); not re-checked here.

## 7. How it is judged

**Known answers, before MAESTRO.**

1. *The interaction: Pianoteq, resonance on and at 0.* The same loop from the same start on both renders of the same
   pieces, with the MIDI scattered by 5 ms.
   - Pass: at 0 the pair terms come out at the shuffled level; with it on, above it; the pedal's lab figures come
     back in the player (key 40 partial 1: +0.4, +1.5, +5.5, +9.1 dB over 0.1-4 s; `docs/interactions.md` 2); on
     the pieces where on minus off stands clear, the player with the terms on minus off is set against it by band.
   - It contains: the misfit (the render at 0 still has what "a sum of its takes lacks"), polyphony, the pedal,
     short notes, the timing scatter.
   - It leaves out: a real piano's coupling (its size, its dependence on the bridge), the room, and anything
     Pianoteq's resonance does not model.
2. *The own strike: a planted distribution.* The model's player renders MIDI with planted powers (some keys moved by
   3 dB), planted patterns and a planted spread. Returned means: the power per key, group and velocity within a
   stated margin on cells with a stated number of strikes; the spread's share returned; and a plant with no spread
   returns none. It leaves out the misfit. For that, the second test: Pianoteq's music from a start with powers
   moved by 3 dB, which must move back (the plan's criterion that was "met at the start: blind").
3. *The estimator and the gradient*: 5b and 5c.

**Readings on the held-out piece** (existing ones only): bits; the player's level by band against the recording (an
alarm: within 1 dB); bits with the pair terms on, off and shuffled, by context.

**The ear, once per batch.** One blind set, one common gain, the same passages (held-out and training): the
recording, the resynthesis, the table player (rung G), the new player. With the set goes one reading of change, not
of quality: the level of new player minus table player against the table player, by band. If the change is small, a
"can't tell" says nothing about the terms. If it is large and the owner cannot tell: these terms are not what the ear
misses.

## 8. Order and cost

| step | what | time |
|---|---|---|
| 0 | section 5, a to e | minutes each; e needs solves on Pianoteq on and off (about 65 s of references a piece, run; the solves timed first) |
| 1 | references per window (D9); the divisions removed; the base refitted on more pieces | set by 5a; a 30-minute run once a step is timed |
| 2 | own strike and pair terms together on Pianoteq on and at 0 (the known answer) | 30 minutes each, one after the other |
| 3 | the same on MAESTRO; readings; the listening set | 30 minutes, held-out about 10, the set about 10 (guess) |

One GPU job at a time. Step 1 precedes step 2 because a partner is told from the struck key mainly through the
blocks' paths today (section 2).

## 9. Left out, and kept from Pianoteq

Left out:
- The 15-22 % of MAESTRO's energy outside the modes (the attack, the hammer's knock, the room beyond the path); to be
  added later (the owner: "it could be added later once this is shown to work"). Its weight in the sound against the
  amplitudes' has not been compared.
- The strikes' times: the MIDI's. In the owner's listening on Pianoteq (2026-12-05) a 4.9 ms scatter cost a slightly
  worse attack in one passage of two.
- The frequency bands of kappa, the noise floor and the attack gains (section 2).
- Real time: 9,142 modes at 10 ns per mode and sample is 91 us per sample against 42 us at 24 kHz, and a 3 s
  response per key cannot run as it is fitted. The player needs its own form of both; not part of this proposal.

Kept from Pianoteq, with the reason:
- **The modes within a partial** (frequency splits, decay rates): the music has not been able to teach them
  (`docs/state.md` 3). A fallback, not a prohibition.
- **Each partial's overall phase at the strike**: not learnable while the times scatter by 4-6 ms. If the times are
  solved (rung H's sat 2.2 ms sd from the MIDI's), this reason goes.
- **A thin key's pattern, and velocities between the bank's 12 at the start**: until the music reaches them.
- **The attack waveform**: no reason on record; open (plan D27), outside this proposal.

How this differs from what failed: the rows put the coupling in the variance ("the coupling is not in the solve",
`docs/state.md` 2), and here it is in the prediction; the unison form tried to find a key's modes from music, and
here the modes are kept and the strike's filling of them is learned. That these differences are the ones that matter
is what 5e and the known answers test.

## 10. Decisions

| | choice | basis |
|---|---|---|
| D1 | a number per key and per velocity, tied to its neighbours by a prior of learned width | the owner (`docs/state.md` 2) |
| D2 | the path per key; one room and a short filter per key only if per key is too slow | the owner's default; the fallback's reason is physical (section 2); 5a decides |
| D3 | the attack gains, the frequency bands and the pedal switch at 64 are not changed here | section 2: open elsewhere, second in line, a reading on record |
| D4 | the own strike starts from Pianoteq's, interpolated between the bank's velocities | the owner: each key starts from the scaffold; the interpolation is mine |
| D5 | the player plays a repeated pattern and a fresh spread, their powers summing to the learned power | the review's 11 and 12; mine |
| D6 | the interaction is three linear parts per ordered key pair, switched by j's context | the owner's meaning of the term; the form is mine (section 4) |
| D7 | mode pairs within a frequency window that the coefficients must fall off inside | plan D12; mine |
| D8 | A through the prior in the solve, or from the last solve's amplitudes | open; timed and compared on the known answer |
| D9 | windows drawn over the whole round, references per window | section 6; the owner: short runs |
| D10 | own strike and pair terms trained together, one listening set | the review's 18; the owner: train once after a batch of changes |
| D11 | the interaction's known answer is Pianoteq on and at 0; the own strike's is a planted distribution | the review's 21, 22 |

## 11. The review, point by point

| | the review | here |
|---|---|---|
| 1-2 | blocks of 11 keys; the pair term told apart through them | section 2; step 1 before step 2 |
| 3 | nearest of 12 velocities, nodes every 8 | a value per velocity (section 3) |
| 4 | seven attack bands | not changed, with the reason (D3) |
| 5 | octave bands, the pedal switch not examined | listed (section 2); the switch has a reading |
| 6 | only partials within 3 Hz, one mechanism | three parts per key pair; the window is a compute limit that is checked (D7) |
| 7 | three hand-designed linear terms; the own strike blind to what rings | A and B make the strike depend on what rings and what is free; linear with a reason, a network not excluded |
| 8 | the own strike is closest to rung G's inaudible powers | not known to be audible; what is new is listed (section 3); the change reading (section 7) |
| 9 | thin data | sections 4 and 6: more pieces before anything per key |
| 10 | the power update too small where strikes share modes | 5b, then joint blocks |
| 11-12 | the player's rule; one fixed strike | D5 |
| 13 | 460,000 does not add up | corrected (section 3) |
| 14 | the ring 30-37 dB under, the misfit at -7 to -11 dB | the shuffled context and the render at 0 (sections 4, 7); 5e before any build |
| 15 | 7,800 pairs against 5,199 strikes | the table in section 4 |
| 16 | trained like the path | closed-form updates (section 6) |
| 17 | a term left out of the objective | 5c; not identified by me |
| 18 | the coefficient trades with the own power | trained together; shuffled control |
| 19 | bits on and off cannot tell an interaction from absorbed error | on, off and shuffled; the render at 0 |
| 20 | which partner mode | all modes of both groups within the window |
| 21 | the planted answer leaves out the misfit | Pianoteq on and at 0 |
| 22 | "return what was planted" undefined | defined (section 7, 2) |
| 23 | "can't tell" needs a reading of change | section 7 |
| 24 | resynthesis and players never side by side | one set |
| 25 | kappa not stated | the fit's own, stated with every reading |

## 12. Open, for the owner

1. The player's split into a repeated pattern and a spread (D5): acceptable, or should the player draw the whole
   strike from the learned second moment?
2. Data (D9): windows over the whole round, or a set of pieces picked for cover first?
3. The frequency bands (D3): left for later, or removed with the key blocks?
4. Part C only where j is free by its own key: acceptable as a start, given 5d reads it before anything is built?
