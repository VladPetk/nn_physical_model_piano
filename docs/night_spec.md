# One night: the first player, other keys included (spec, 2026-12-06)

Status: a spec for one 12-hour GPU job. Written on the owner's word (2026-12-06): "I think we should include other
keys, no? Otherwise what are we really doing? It won't hurt either, if done right. Not quite real time is fine for
now, let's focus on getting it right. Can you write a a spec for one night /12h?" Nothing here is built. It makes
`docs/player_plan.md` concrete for one night and departs from it where section 9 says. Labels as elsewhere: run,
read, cited, mine, the owner's (quoted).

Rewritten the same day on the owner's word: "Please rewrite the spec with what you know, and leave open (to be
settled during the run) what you don't know." Two reviews by the other agent (of the first and the second version)
and the short runs they led to are folded in. What is known is stated with its source. What is not known is section
10: each item with what the run does about it and what in the run settles it. Only the build and its own test come
before the launch. The second and third versions, with their lists of changes, are in `scratch/night_spec/`
(local).

Added 2026-12-07, after the night ran (the owner: "I guess we revise as new chapters or additions? So that there's
history of the mistakes"): sections 1-10 are the spec night 1 was built from, kept as written: a record. Section
11 is what the night showed against them. Section 12 is the spec for the next run; where it differs from
sections 1-10, section 12 holds.

## 1. The night in short

One pass over round 1's training pieces: every 25 s window is solved once from the recording under rung G's model,
with the ring of the other keys' free strings in the model. What the pass stores (every strike's solved amplitudes,
its context, what the model leaves of each piece) gives, in closed form, every table the player needs:

- per key, partial and velocity: the power, the pattern and the spread (plan D3);
- how these shift with the pedals, with a re-strike, and with what the other keys are doing;
- a start per key and velocity;
- a strike's mean lag behind its MIDI time.

Then the player renders seven held-out pieces and `samples/demo.mid` from the MIDI alone, in the plan's two forms,
and one blind set goes to the owner. That is the test (plan D1); the night has no other.

No gradient step is taken in this night: the modes, the path and kappa stay rung G's (N6, N7). One night is about
one pass (plan, section 4), and a pass with closed-form updates is the part of the plan that a single pass can
finish.

The night carries its own checks of what is not known (section 10): an opening that tries the one change to the
modes that is in doubt and times the solve, a scan of each piece's pitch as the pass reaches it, and 100 min of
music solved under a second kappa, so that the morning can say which kappa and which start were right.

## 2. What is learned, and what stays

| part | this night | how | basis |
|---|---|---|---|
| power, pattern, spread per key, partial and velocity | learned | from the store: a local fit along velocity, its width per key and partial, tied toward the key's own, set on pieces left out inside the training set | plan D3; N15 |
| a strike's time | found per strike, for learning only; the player plays the MIDI's plus the mean lag by key and velocity | from the store: a key's strikes lined up on their partials' phases (rung H's search); keys 84 and up cannot be placed this way (N11) | plan D8 |
| the strike's own context: sustain pedal, soft pedal, re-strike | learned | one fit per key, together with the next row | plan D4 |
| other keys: the strike in company | learned | from the store (section 3) | the owner; N4 |
| other keys: the ring | learned, in the model during the pass | section 3 | the owner; N3 |
| the start | learned: a waveform per key and velocity, at the microphones | the mean of what the solve at log -5.1 leaves (step 3b), lined up at the strike's found time | N5 |
| each piece's own numbers: pitch, gain, noise floor | set as the pass reaches the piece: the pitch by a scan of three, the noise floor at its usual start, the gain as an offset in the tables | section 4 | N14 |
| the modes, the path, the damper and release laws, the pedal noises | rung G's, not trained; the 27 keys rung G's pieces never play may move by one shift per side, tried in the night's opening | section 4 | N6 |
| kappa | not trained: rung G's table for the pass; 100 min are solved at log -5.1 too, so that the player says which (step 3b) | section 4 | N7 |
| the rows, Pianoteq's attack waveform | off | - | plan D12 |
| partials above the bank's cut | not in | their frequencies have no source yet | plan D6 |

How much of each learned number is kept: by its scatter across pieces, as the plan has it (plan D9), with the
training pieces in ten folds.

## 3. Other keys

The owner (2026-12-05), asked what the interaction acts on: "how one key playing influences another key playing at
the same time ... strings of one key ringing influencing the strings of the other one key ringing, the attack, the
ring, etc. ... Or what if they happen at the same time?" On reading it as partials that coincide and nothing else:
"No, or at least I don't think so." On its form: "go wide and then see what the gradient rewards, instead of trying
to design one right path a priori".

Two parts. The first is the one mechanism the record names, and it reaches only the key pairs that share partials:
on its own it would be the narrow reading again. The second is the wide net over every pair.

**The ring** (in the model). A strike drives every string that is free at that moment, and the free string answers
at the partials it shares with the struck one.
- On record (`docs/interactions.md` 2 run, 4 read): strings couple through the bridge, linearly. On Pianoteq one
  open key rings 30-37 dB under the struck note, on its own modes: an octave pair stands 33.6 dB over the two keys
  alone, a pair a semitone short of the octave 5.3 dB. In the literature a string mode is 0.15-1 Hz wide and a
  coinciding partial rings 25-40 dB under the struck one (derived there, low confidence). Pianoteq's renders of
  music with its resonance on and at 0 differ by 7-18 dB under the render (7 pieces), but two renders with it on
  differ by 9-29 dB under it too (4 pieces), so how much of the first is the resonance is not read
  (`docs/amplitude_model.md` 5). Today's player has no ring at all.
- The form. For partial q of the struck key i and partial p of a free key j within 1 Hz of it: j's partial (its
  modes in the scaffold's pattern, at j's own frequencies and decays) starts at the strike with the amplitude
  g x (the strike's amplitude for partial q) x (how far j's dampers are up). g is one complex number per (i, q, j,
  p), starts at zero and is tied toward zero. These are not new unknowns in the solve: the struck key's column for
  partial q carries the partner's partial with it. The ring lasts until j's dampers come down, then follows j's
  damper law.
- Why this form: a weakly coupled string driven by a decaying partial answers with that partial's own frequency,
  which the struck key's column already holds, plus its own mode starting at the strike (a driven oscillator; the
  application here is mine).
- Free means: the key is down, or the sustain pedal lifts the dampers (graded as the rows do,
  `pianonn/stage2_rows.py`), or the sostenuto holds them. A sounding key is free too, so a key that rings and keys
  struck together are covered as far as the coupling is linear.
- Which partners (N3): within 1 Hz, the wide end of a string mode's width, and both partial numbers up to 8, since
  above that no reading on record places a key's partials in music (plan 5e). Under rung G's fit that is a median
  of 12 partner partials per key (quartiles 3-17), 72 modes against the key's own 53, in 606 of the 7,656 ordered
  key pairs: 966 numbers. The partners sit at octaves, fifths, twelfths, fourths and double octaves. Within 3 Hz
  and any partial number it is 60 partner partials, 290 modes, 7,652 numbers (run,
  `scratch/night_spec/partner_log.txt`, local). The counts are on rung G's fit as it stands; the table itself is
  built in the night's opening, after the tunings of section 4 are tried, since 2.9 c is 1 Hz at 600 Hz.
- What it gives a player: sound at the free strings' own modes. It rings on after the struck key is damped, beats
  against the struck partial and decays at the partner's rate.
- What it cannot hold: the hammer's knock on partials that are not shared (the halo); anything a half pedal does
  that is not linear; partials above number 8; a change in the struck string's own decay.
- How it is learned. Each g from running sums over the strikes of i with j free: the partner partial's weighted
  correlation with what the model leaves, over its weighted energy, with a ridge toward zero and half steps;
  refreshed every ten windows (the estimator, the ridge and the interval are mine). Learned on the first third of
  the night's music and then held, so that the strike's tables come from windows solved with the final ring in the
  model and the ring and the strike's own numbers do not both hold the same sound. A strike's time hardly matters
  here: 5 ms turns the two partials by the same angle to within 0.03 rad at 1 Hz apart. The strikes solved during
  that first third are stored like the rest; whether they enter the tables is N12.
- The risk. Under the pedal a partner's column lies 78-90 % inside the struck key's own columns
  (`scratch/pair_collinear/log.txt`, local), so the first estimates come out low and grow over the refreshes.
  Whether they arrive within a third of a pass is not known; the log shows whether they were still moving when
  held.
- Whether it is played (N13). The ring is in the model during the pass in any case. The player plays it only if
  bits with it stand above bits with its numbers dealt out among the pairs at random, on the guard's windows:
  training pieces it was not learned from (section 6). K2 (section 5) runs the same estimator on Pianoteq, whose
  ring is there by construction: if it finds none there, an empty ring on MAESTRO is the tool's, and is reported
  so.

**The strike in company** (from the store, no GPU time). For a strike of key i, three things are known from the
MIDI about every other key j: how far its dampers are up while it is silent, how hard it still rings, and whether
it was struck within 50 ms. Per key i, one fit over its strikes gives each partial's power and pattern a shift per
other key and situation, next to the shifts for the sustain pedal, the soft pedal and the key's own remaining
level: 264 numbers per partial for all 7,656 ordered pairs, each from zero with a ridge whose strength is set on
left-out pieces. The power shifts with all three situations. The pattern shifts only with a key that is free: keys
that ring or are struck within 50 ms meet the strike at random phase (coherence 0.00-0.07, `docs/interactions.md`
2), so they have no fixed phase to add.
- The attack too. The start's waveform gets the same fit for what is locked to the strike: a shift per pedal and
  per other key that is free (89 waveforms per key). This is where the halo can come in, the hammer's knock setting
  the free strings ringing at partials that are not shared (`docs/interactions.md` 1), for its first 600 ms and as
  far as it repeats from strike to strike, which is not known (its 5). Between the partials the recordings show
  pedal down less pedal up at +1.9 to -2.1 dB by register at 100-400 ms (its 3), so it may well come out empty.
- Apart from the halo this part names no mechanism. That is what the review of the amplitude proposal held against
  its pair terms, and the ring already holds the linear part. It is in because the owner asked for wide and it
  costs nothing in the pass.
- What it cannot tell apart on MAESTRO: an interaction from an error that repeats with the company. Two such
  errors are known. One is the model's: a partner's decay that is wrong at a shared frequency. The other is the
  solve's own (the first review): where two sounding keys share a partial, how the solve splits the energy between
  them is weakly set (under the pedal a partner's column lies 78-90 % inside the struck key's), and it splits the
  same way on a held-out piece. A shift that is only that split passes a shuffled floor, and played it counts the
  partner's sound twice: the partner at its usual power, and again inside the struck key's shift.
- So the rule for playing a shift has four parts (N4). (a) On strikes of training pieces left out of the fit (one
  fold of the ten) the fit accounts for more than the same fit with every strike given another strike's company
  (the shuffled floor). (b) K2 shows nothing for it with Pianoteq's resonance at 0, where any shift is absorbed
  error by construction. (c) For a pair that shares partials, the shift is larger than what the planted cases K1b
  and K1c return for such pairs with nothing planted and a real misfit added: that is the split's size at the
  Yamaha's level of misfit, which K2 cannot give. (d) Where the left-out fold is dense, the player's level by band
  is no further from the recording's with the shifts on than off. If (d) fails, the shifts of the pairs that share
  partials go first and it is read again. A shift whose (b) or (c) has not been read when the blind set is rendered
  stays out. The seven held-out pieces take no part in this choice or in any other (N16).

## 4. The 12 hours

**The pieces.** Round 1 of 2018: 74 pieces, 1,136 min (run, `data/maestro24k/index.json`). Held out, fixed now and
never trained on (plan D2; the owner: which ones "doesn't matter"): the piece held out so far and six picked for
cover from the MIDI (run):

| held-out piece | min | notes per s | mean velocity | struck under the pedal |
|---|---|---|---|---|
| Recital9-11 AUDIO_09 --4 (held out so far) | 4.5 | 17.3 | 65 | 93 % |
| Recital9-11 AUDIO_09 --3 | 5.1 | 6.2 | 50 | 91 % |
| Recital13-15 AUDIO_14 --3 | 6.0 | 15.7 | 66 | 13 % |
| Recital17-19 AUDIO_18 --3 | 2.4 | 12.2 | 71 | 10 % |
| Recital17-19 AUDIO_19 --3 | 3.9 | 17.6 | 71 | 68 % |
| Recital4 AUDIO_04 --1 | 7.6 | 4.4 | 65 | 46 % |
| Recital17-19 AUDIO_17 --2 | 4.9 | 12.9 | 60 | 96 % |

34 min in all. No piece of the round sits low (the 74 pieces' median keys are 58-70, run), so the low keys are
covered only as far as pieces reach them. The other 67 pieces train: 1,101 min. Rung G's four pieces are among them.
Keys 84 and up are 6.5 % of the training strikes and 6.2 % of the held-out ones (run,
`scratch/night_spec/review_counts.py`, local); what they get is N11.

**The cost**, per minute of music, windows of 25 s every 20 s as the passes on record:

| | s per minute | source |
|---|---|---|
| a piece's references | 9.2 | rung H: 141 s for 15.4 min (`runs/two_stage/rungH/log.txt`) |
| a first-time solve, kappa as rung G fitted it | 10.2 | run 2026-12-06: 18 windows, median 222 iterations, none at the cap, 3.3 s a window (`scratch/night_spec/cold_log.txt`, local) |
| a first-time solve, log kappa -5.1 | 35.6 | 48 windows in 549 s, median 624 iterations (`runs/two_stage/attack_repeat/pass_log.txt`) |
| the ring's partner modes | the solve x 1 to x 2.4 | not timed. A strike under the full pedal goes from 53 modes to 125 (run); the upper end assumes the solve's time goes with the modes |

So the pass costs 19-34 s per minute of music with kappa as fitted: the 1,101 min in 5.9-10.3 h. At log -5.1 it
would cost 45-95 s and reach a quarter to three fifths of the round in the same time.

**Kappa** (N7). Kappa scales the misfit the model expects where a register sounds, so a larger kappa pulls the
solved amplitudes harder toward zero (read, `pianonn/stage2.py`, `Variance`). Two tables are on record: rung G's as
fitted, and log -5.1 (kappa 0.006) everywhere, under which every start on record was solved. Rung G's table is
uneven, and thinly founded at both ends (run, `scratch/night_spec/review2.py` and `kappa_shrink.py`, local; the
first four columns are the second review's):

| register (keys) | strikes behind rung G's fit | share of the round's training strikes | rung G's kappa at its partials, median (quartiles) | a strike's solved amplitudes, as fitted over at log -5.1: median (quartiles), strikes |
|---|---|---|---|---|
| 21-31 | 5 | 1.0 % | 8.0 (3.4-17.6) | -4.1 dB (-4.6 to -3.7), 6 |
| 32-42 | 116 | 6.3 % | 1.8 (0.14-28) | -2.6 dB (-3.2 to -1.9), 61 |
| 43-53 | 844 | 16.4 % | 2.9 (0.25-25) | -1.9 dB (-3.5 to -0.8), 375 |
| 54-64 | 1,847 | 28.3 % | 2.6 (1.1-3.3) | -2.2 dB (-4.0 to -0.9), 780 |
| 65-75 | 1,723 | 28.7 % | 4.3 (1.3-10.4) | -2.4 dB (-4.1 to -1.0), 736 |
| 76-86 | 622 | 15.4 % | 11.2 (3.7-125) | -3.9 dB (-6.7 to -1.7), 501 |
| 87-97 | 42 | 3.6 % | 141 (31-193) | -4.9 dB (-9.0 to -1.8), 50 |
| 98-108 | 0 | 0.3 % | 0.01, the starting value | not read: no strikes |

The last column is a run of 2026-12-06: 11 windows of the four pieces, each solved from zero under both tables (the
windows overlap, so some strikes count twice); what the solve leaves of them is -5.7 dB as fitted and -7.7 dB at
log -5.1. So rung G's table pulls every register's strikes down by 2-5 dB against the low one, about twice as far
in dB from key 76 up as in the middle and with a wider spread, and not by the factor its size suggests. From key 76
up it is 1,800 to 23,000 times the low value, on 622 and 42 strikes; a kappa that high probably stands for sound
the model lacks, since the bank holds a median 2 partials from key 84 up (mine).

The pass uses rung G's table: it is the one whose solve covers the round. The power is taken as the loop's update
of the strike powers takes it, with the posterior's block from the piece's references added
(`scripts/stage2_loop.py`, `em_collect`). Which table gives the better tables is not known, and a planted case
cannot say it from key 76 up, where the misfit is lined up with the strikes (the second review). So the night puts
it to the player (step 3b): the first 100 min the pass solves after the ring is held are solved again at log -5.1
with the same ring, a player is built from each solve of those 100 min, and the two are compared on the held-out
pieces by the level by band and in the blind set (section 7).

**The start** (N5). It is the mean of what the solve leaves, with the strikes lined up on their partials' phases.
Under rung G's table a strike's solved partials stand 2-5 dB under those at log -5.1 (above); the rest stays in
what the solve leaves, lined up the same way, so a start taken from that solve would hold partials' sound and the
player would play it twice (the first review). Every start on record came from solves at log -5.1
(`runs/README.md`, `attack_repeat`, `attack_start`). So the night's start comes from step 3b's solve: 100 min,
about 52,000 strikes, against the 5,098 the starts on record came from. The start from the pass's own solve of the
same 100 min is made too; the two side by side say how much of the partials a start takes under rung G's table.

**Each piece's own numbers** (N14). Each recording has three: pitch, gain, noise floor. Known (run):
- The round's tuning search (`scripts/stage2_freq.py search`, 50 s for the 74 pieces; on Pianoteq 0 and +3 c read
  -0.07 and +2.91, `runs/plan_checks/u8_tuning`) gives a piece's pitch as its median deviation at partials 1-4.
  The pieces spread 0.44 c sd across the round (-1.00 to +1.11).
- Rung G's four pieces have their numbers from joint training, about 175 steps a piece over rungs E and G; between
  the two rungs their pitch moved by 0.08-0.31 c and their gains by 0.2-0.4 dB. The search stands 0.56-0.90 c
  under those four pitches.
- A new piece's numbers fitted by gradient steps do not settle in ten minutes (`runs/two_stage/held_fits`, two
  held-out pieces, 182 and 171 steps): the pitch swings between -0.05 and +1.82 c on one and between -1.48 and
  +0.99 c on the other, and the gains are still moving at the optimiser's pace when the time ends (+2.0 and
  -3.4 dB). The first held-out piece's numbers on record came from such a fit, of 83 steps. So those fits are no
  reference, and the second version's rule (the search plus 0.66 c, "0.24 c sd, n 5") does not stand; the second
  review had doubted it for resting on one piece outside the fit.
- The likelihood read directly, on three windows the fit did not use, at nine pitches (`pitch_scan.py` there): on
  the first piece bits are highest near +1.2 c, 0.7 c above the search's +0.49; on the second near -1.3 c, 0.3 c
  under the search's -0.96. At the search's value bits stand 0.0003 and 0.0002 under the best. With 0.66 c added
  they are at the best on the first piece and 0.0019 under it on the second, where the curve also turns up again
  above +0.2 c. Bits are nearly flat in the pitch at this size.
- What a pitch error costs in the plain level of what the solve leaves, on a known answer (`runs/README.md`,
  `two_stage/level`): 0.5 c raises it outside the attacks by 0.3 dB, 1 c by 1.4 dB and by 7 dB over 2 kHz.

So the pass sets them itself, piece by piece, with no fit beforehand:
- Pitch: the search's value, nothing added. The piece's first two windows are solved at that value and at 0.75 c
  either side, and the piece takes the best of the three by bits. The log keeps all three, with what the solve
  leaves over 2 kHz at each. On the two pieces scanned this rule would have taken +1.24 and -0.96 c, within 0.1 and
  0.4 c of the scan's best (mine, read off the scan, whose windows and gains are not the pass's).
- Noise floor: the session's noise against the training pieces' level, set on this piece's level, as
  `scripts/stage2_reads.py heldout` starts it (read). One of the ten-minute fits moved it by up to 14 dB a band
  from that start, without settling.
- Gain: 0 dB in the solve. The solved amplitudes carry the piece's gain, and the tables' fit takes one offset per
  piece and channel (closed form, from the store). The fits on record put the pieces' gains within about 3.5 dB of
  0. From the kappa table, a factor of 300 to 23,000 in kappa moves a strike by 2-5 dB, so a gain 3 dB off, which
  scales the expected misfit by 2, should move it by a few tenths of a dB (mine; a rough reading, not run).

The seven held-out pieces get theirs the same way in step 1, the guard's seven pieces (section 6) in the opening.

**The keys rung G's pieces never play** (N6). With no gradient step the tunings and decays stay where rung G left
them. Its four pieces never play 27 keys (21-32 but for 26 and 31; 91-108 but for 93): there the fit's tuning is
the scaffold's exactly, and those keys carry 2.5 % of the training strikes. They play 16 more keys under 20 times
(9.7 % of the training strikes); rung G moved those tunings by a median 0.42 c, from few strikes (run,
`scratch/night_spec/review_counts.py`, `review_tune.py`, local).

The tuning search reads, per key, how far the fit's frequencies stand from the music. The same search on Pianoteq
against the scaffold, where the answer is zero, gives the tool's own error, and per key it is not small: its size
has a median of 0.8-1.4 c and a 90 % point of 2.1-4.2 c by group of keys, and on the low keys it leans one way
(+1.2 to +3.2 c on 5 of the 6 it reads there). A key's reading taken whole would carry that into the fit, and key
103 would move by +22.2 c on one partial (the second review). What is left when Pianoteq's reading for the same
key is taken off the music's (run, `scratch/night_spec/review2.py`, local, from `runs/two_stage/rungH/freq`):

| keys | partials | the music's reading less Pianoteq's, same key | keys with both readings |
|---|---|---|---|
| never played, 21-32 | 5-8 | +1.5 to +4.8 c, median +2.8 | 6 of 10, all above zero |
| never played, 21-32 | 1-4 | +3.3, +3.6, -2.7 c | 3 of 10, one or two partials each |
| never played, 91-108 | 1-4 | -4.5 to -0.4 c, median -2.4 | 7 of 17, all below zero; keys 99-103 have no Pianoteq reading, keys 104-108 none at all |
| played 1-19 times | 1-4 | -2.9 to +7.1 c, median +1.1, median size 1.7 | 15 of 16, both signs |

One key's difference is no finer than the tool, but the keys of a side agree in sign: 6 of 6 low, 7 of 7 top. So
each side of never-played keys has one candidate shift, the median of its keys' differences from the search run
again over the 67 training pieces (a minute): about +2.8 c for keys 21-32 and -2.4 c for keys 91-108. On the low
side the reading is at partials 5-8 and the whole key would move: the search cannot tell a tuning from an
inharmonicity change there. The 16 keys played 1-19 times stay where rung G put them: their differences have both
signs and stand inside the tool's error. Whether a side's shift is right is not known, so the opening tries it.

**The opening** (the night's first quarter-hour).
- For each side of never-played keys, the six windows of the training pieces with the most strikes on it are
  solved with the side's shift and without, at the search's pitch. A side keeps its shift if what the solve leaves
  on its windows is lower with it. The partner table is built after that.
- The guard's seven pieces get their own numbers, and the guard's first reading is taken.
- The first windows of the pass are timed with the ring's partner modes in. Their rate gives the music the pass is
  projected to cover, and so the point at which the ring is held: a third of that.

**The order.** The training pieces in one fixed random order, so that wherever the pass stops, what it has seen is
a random part of the round.

| | what | time |
|---|---|---|
| 0 | the opening | about 0.2 h |
| 1 | the seven held-out pieces solved once, their strikes stored (no ring yet) | 11-19 min |
| 2 | the pass, first third of the music: each piece's numbers set as it is reached; the ring's numbers refreshed every ten windows; the guard read every twentieth of the music | 2 and 3: what the table below leaves |
| 3 | the pass, the rest: the ring's numbers held | |
| 3b | the first 100 min of music the pass solved after the ring was held, solved again at log -5.1 with the same ring | 1.0-2.4 h |
| 4 | the held-out pieces solved again, with the final ring | 11-19 min |
| 5 | the tables from the store; the starts from what each solve leaves; the readings; the renders | about 40 min (mine; the start's fit ran at 3,800 strikes in 10 s) |

What the 12 hours hold, each range from the ring's lower cost to its upper (from the cost table; not timed):

| | time |
|---|---|
| steps 1 and 4: the held-out pieces, twice | 0.4-0.6 h |
| the opening | 0.2 h |
| each piece's pitch scan: four more solves a piece | 0.3-0.7 h |
| the guard's six readings | 0.1-0.4 h |
| step 3b | 1.0-2.4 h |
| step 5 | 0.7 h |
| kept spare (mine) | 1 h |
| left for the pass | 8.3-6.0 h |
| which holds | the whole round at the lower cost (1,101 min in 5.9 h), 640 min at the upper |

The pass stops by the clock: when what is left of the 12 hours is what steps 3b, 4 and 5 need at the rates
measured so far, plus the hour kept spare. If the round is done with an hour and a quarter in hand, the three
readings of section 5 run inside the night.

## 5. Before the night: the build and its test

**The build** (none of it exists; each piece lands with its test):
1. The pass over many pieces: sources for the 74 pieces, references per piece, each piece's own numbers as section
   4 sets them, the store (per strike: solved amplitudes, key, velocity, MIDI time, pedals, the key's remaining
   level, every other key's state; per piece: what the model leaves), resumable by piece. Extends
   `scripts/stage2_sig.py pass` and `runs/two_stage/attack_repeat/resid_pass.py`.
2. The ring: the partner table from the fit's frequencies, the partner partials carried in the struck key's
   columns, the running sums and the refresh. New, and the hard part.
3. The tables from the store (CPU): the strikes' times, the local fits along velocity with one offset per piece
   and channel, the context and company fit with its shuffled floor, the shrinkage over ten folds of pieces; every
   table with and without the first third's strikes (N12). Extends rung H's `em_sig` and `bootstrap`.
4. The start per key and velocity from what a solve leaves, with its shifts for the pedals and the free keys,
   weighted per frequency by how far it repeats (N5). Extends `runs/two_stage/attack_start/start_fit.py`.
5. The player: forms A and B (plan D3) with the start, the ring, the context and company shifts and the mean lag;
   keys 84 and up as N11; the ring, the company shifts and the top keys' start each with a switch, for the readings
   that need them off. Extends `scripts/stage2_h.py`'s `player_h`.
6. The night's driver: the opening, the guard, the clock, step 3b, the log of section 6.

**The build's test** (K1a; about 40 min; the one thing between the build and the launch). A planted case on 15 min
of MIDI that reaches every register: half from rung G's four pieces, half from 18 windows of 25 s of the training
pieces picked for their strikes in the outer registers; by register those windows hold 239, 627, 642, 1,118, 1,423,
1,437, 1,792 and 770 strikes (run, `scratch/night_spec/review2.py`, local). Rung G's MIDI alone would not do: its
19 keys with 100 strikes or more are all MIDI 50-77, and it reaches keys 21-31, 87-97 and 98-108 with 5, 42 and 0
strikes (run; the second review). The new player renders the case with planted tables, a start for some keys and
none for the others (keys from 84 up among both), ring numbers for half the partner pairs, company shifts for a few
pairs, 5 ms of scatter in the times, a pitch and a gain per piece, and the never-played keys of one side off by
that side's candidate shift. The night's own code then solves it: the opening, three passes with rung G's kappa,
one at log -5.1.
- Every planted number must come back, and nothing where nothing was planted; the opening must find the side that
  was moved and not the other. A part that does not come back is mended or taken out of the night before the
  launch.
- It also gives how much of the ring comes back per refresh, the ceiling of each of the morning's readings, and the
  guard's size (N17).

**Three readings that do not hold the launch.** They give sizes the morning needs. They use the planted renders
and Pianoteq's, not the pass, so they run when the GPU is free: after the build's test if the day has the time,
inside the night if it ends early, else the morning after, before the blind set is rendered.

| | what | what it gives | time |
|---|---|---|---|
| K1b | The planted case with another passage's left-over added: what the solve at log -5.1 left of the four recordings (`runs/two_stage/attack_repeat/piece{0..3}.npz`), each put under another piece's render, cut or repeated to length, at the level it had against its own recording. A real misfit at its real level, not lined up with the strikes, so on average the planted numbers stay the right answer under both kappas. Solved under both | under which kappa the planted power and pattern come back closer, by register; the size of the solve's split between keys that share a partial, for N4 (c); whether the level reading of N4 (d) sees a company shift planted in the player and not in the render | about 24 min |
| K1c | The same with each piece's own left-over, lined up with its strikes, under rung G's kappa. It cannot judge kappa: a left-over favours the kappa it was solved under | the split's size with the misfit lined up with the strikes; the larger of K1b's and K1c's is used | 7-17 min |
| K2 | Pianoteq's renders of round-1 MIDI with its sympathetic resonance on (`data/pianoteq/steinway_d_dry_music`) and at 0 (`runs/grown/stats/render_off`), about 20 min of music each: the ring and the company shifts learned on both (`docs/amplitude_model.md` 5e, with the ring added) | on: both should find something; at 0: whatever they find is the size of absorbed error, and a company shift that shows there stays out of the player (N4 b). No ring found with the resonance on: an empty ring on MAESTRO is the tool's (N13) | 2 x 15 min |

Times are at the ring's lower cost; the solve's part grows by up to 2.4 times at its upper one. The planted case
holds twice the strikes of rung G's four pieces, and its times are those pieces' times 1.4 (mine; not timed).

**What these leave out.** K1 tests the tool: the planted player is the model itself, apart from the added
left-over. K1b leaves out the misfit that is lined up with the strikes; K1c has it and cannot judge kappa; no
planted case on record does both, and from key 76 up that is the whole question, which step 3b puts to the player.
K2's instrument is dry and Pianoteq's misfit is far smaller than the Yamaha's (kappa 0.003 against 1.0, plan
section 2), so a clean result at 0 does not show the company shifts are clean on MAESTRO. None of them says whether
any of it is heard. That is the night's question.

## 6. Watched during the night

Run folder `runs/player/night1/`, its log inside, a row in `runs/README.md`. One GPU process.

| every | logged | stops the run |
|---|---|---|
| the opening | for each side of never-played keys, what the solve leaves with its shift and without, and what was kept; the solve's rate with the partner modes in, the music the pass is projected to cover, the point where the ring is held | - |
| window | strikes, iterations against the cap of 3,000, the solve's last residual, what is left of the data in dB, seconds | anything not finite; 20 windows in a row at the cap |
| ten windows, in the first third | the ring's numbers: how far the refresh moved them, their size by interval | - |
| piece | its three pitches with bits and what the solve leaves over 2 kHz at each, and the pitch taken; seconds per minute of music, the share of the round done, the projected end | - |
| twentieth of the music, in the first third (the guard: six readings) | bits per sample on three fixed windows of each of the last seven training pieces of the order, which the pass has not reached, at the night's kappa. Nothing else in the model moves during the pass, so a change is the ring's | bits lower than at the reading before by more than the size from the build's test (N17): the ring's numbers go back to that reading's and are held from there |
| quarter of the music | the same bits, and bits on three fixed windows of each held-out piece; the pattern's share on the held-out strikes against its floor (rung H's reading); the player's level by band against the recording on fixed held-out passages | - |

Saved: the store after every piece; the ring's numbers at every refresh; the tables at every quarter. A stopped
run resumes at the next piece.

This night cannot stall or arrive in the plan's sense (plan D14): it is one pass. What the log says at the end is
whether the ring's numbers had stopped moving when they were held, and how the pattern's share grew with the music
seen. If either was still moving, a second night is the next step (the owner: a training runs until it stalls or
arrives).

## 7. The morning

Readings, existing ones only, on the held-out pieces:
- the pattern's share by register and band, against its floor and under the ceiling from the build's test;
- bits per sample with the ring on, off, and with its numbers dealt out among the pairs at random (its floor);
- the company shifts against their shuffled floor, and for pairs that share partials against the split's size from
  K1b and K1c (N4 c);
- the player's level by band against the recording where the held-out pieces are dense, with the company shifts on
  and off;
- what the resynthesis leaves by band and by time since the strike, with and without the start;
- the player's level by band against the recording;
- the same for the two players of step 3b, built from the same 100 min under each kappa: over the held-out pieces,
  and on their 5 s spans with the most strikes from key 76 up.

And what the run settled (section 10), from its log and its store: the solve's rate and the share of the round
done; whether the ring was still moving when held; how far the scans moved the pieces' pitches, and whether bits
and the level over 2 kHz agree on them; the pieces' gain offsets under the two kappas; the start from each solve
of the same 100 min; the top keys' start against the same with the strikes' times swapped within the key.

The blind set (plan section 7): four 20 s passages of held-out pieces (sparse, dense, loud, pedalled), each as the
recording, today's player (rung G's) and the new player in forms A (fixed, no draw) and B (the measured spread
drawn); two stretches of `samples/demo.mid` as the three players. On two of the four passages, the dense one and
the one with the most strikes from key 76 up, also form A built from step 3b's 100 min under each kappa: four more
files (N7). One gain per passage, the recording's floor under the players, the files checked by band and around the
strikes before they go out. WAV in `samples/night1/` (local). With it one reading of change: the new player's level
less today's, by band, and the same with the ring off.

| the owner hears | then |
|---|---|
| the new player above today's | a second night on the same build if the log shows numbers still moving; then the parts left out (section 8), the first by what the readings show missing |
| no difference, and the reading of change is large | these parts are not what the ear misses; the readings say which part did not come out |
| no difference, and the reading of change is small | the pass did not move the player: one pass was too little, or the shrinkage ate it |
| the new player worse | the level by band says where. A against B says which form is better, not why (below) |

The two players of step 3b: if the owner hears a difference, that sets the next night's kappa; if not, their level
by band, by register, goes with the next night's proposal.

A against B is not a clean test of the draw. In B the partials differ from strike to strike and the start stays one
waveform. On record the start goes with the strike's own partials: a start built on each partial removes 31.9 % of
what is left on a strike's first 40 ms with the strike's own solved partials, 18.5 % with another strike's of the
same key, and adds 51 % with the phases random (run, `scratch/start_forms/log.txt`, local; 5,098 strikes, held
out by piece). So B differs from A by the draw and by a start that no longer fits its partials. A clean test needs
the start per partial (section 8).

## 8. Left out of this night

- **Gradient steps**: the tunings (but for the two shifts of section 4), decays and path stay rung G's. The path was
  fitted with the strikes at the MIDI's times and spreads a strike over its first 30 ms (plan section 2); a refit
  at the found times is the plan's D10 and needs passes this night does not have.
- **The start per partial**, multiplying the strike's amplitude (plan D5). Not tested on amplitudes from the MIDI,
  and it needs a heavy ridge (plan section 3). The form used here is the one that was heard (N5). It is also what
  form B would need for its start to follow the drawn partials (section 7).
- **The halo after 600 ms**, and whatever of it does not repeat from strike to strike: the start's shifts end with
  the start.
- **Pianoteq's couplings as the place the ring is tied to.** It is tied to zero. For a pair the music does not
  reach, the direction would keep Pianoteq's; that needs a pass over Pianoteq's renders long enough to learn them.
- **Partials above the bank's cut** (plan D6); rounds 2 and 3.
- **The decays of the keys rung G's pieces hardly play**, and their tunings key by key (section 4). The tool that
  brought the other keys to the search's own error is gradient steps on a key's numbers over windows that play
  it; this night takes none.
- **Real time.** The owner: "Not quite real time is fine for now, let's focus on getting it right." The ring adds
  up to 72 modes to a strike's 53 under the pedal; nothing here is costed for a CPU.

## 9. Decisions

| | choice | basis |
|---|---|---|
| N1 | other keys are in the first training, in two parts: the ring in the model, the strike in company (its partials and its start) from the store, over every key pair | the owner (2026-12-06, quoted at the top; 2026-12-05, quoted in section 3); the split is mine |
| N2 | real time is not a constraint of this night | the owner: "Not quite real time is fine for now, let's focus on getting it right" |
| N3 | the ring's partners: within 1 Hz, partial numbers up to 8; from zero, tied to zero; learned on the first third of the music the pass is projected to cover, and held | the limit to shared partials is the mechanism's (a string answers only near its own frequencies; a mode is 0.15-1 Hz wide, cited); run (plan 5e; the counts); the rest is mine |
| N4 | a company shift, of the partials or of the start, enters the player only if (a) it stands above its shuffled floor on strikes of a left-out fold of the training pieces, (b) K2 shows nothing for it at resonance 0, (c) for a pair that shares partials it is larger than the solve's split as K1b and K1c size it, (d) the player's level by band, on the quarter of that fold's 5 s spans with the most strikes, is no further from the recording's with the shifts on than off; a shift whose (b) or (c) has not been read stays out; "struck together" means within 50 ms | (a), (b) and the quarter are mine; (c) and (d) from the first review: a shift that is only the solve's split passes (a) and counts the partner twice; 50 ms is `docs/amplitude_model.md` 4's, with no reason on record |
| N5 | the start is a waveform per key and velocity at the microphones, 600 ms with a 150 ms fade, tied along velocity as the pattern is, each strike weighted by its predicted error variance, and weighted per frequency by how far it repeats on strikes it was not learned from, by piece (as `start_fit.py --keep`). It is taken from step 3b's solve at log -5.1; the same from the pass's own solve of those 100 min is kept beside it | the owner heard this form ("a very clear improvement", with fitted sizes; in the +600 ms version the click was gone); run: 2-6 kHz repeats only for a given velocity (`runs/two_stage/upper_repeat`); read: every start on record is from solves at log -5.1; run: under rung G's table a strike's solved partials stand 2-5 dB under those at log -5.1, and the rest is in what the solve leaves, lined up as the starts are (the leak is the first review's); 100 min is mine; departs from plan D5 |
| N6 | no gradient steps: modes, path, laws stay rung G's. In the night's opening each side of the 27 keys rung G's pieces never play (keys 21-32, keys 91-108) is tried with one shift: the median over the side's keys of the tuning search's reading on the training pieces less its reading on Pianoteq for the same key. A side keeps it if what the solve leaves on its windows is lower with it. The 16 keys played 1-19 times stay | one night is one pass (plan section 4); run: with Pianoteq's reading taken off, the low side reads +1.5 to +4.8 c (6 keys, all above zero) and the top side -4.5 to -0.4 c (7 keys, all below), while the tool's own error per key has a 90 % point of 2.1-2.9 c there; the keys played 1-19 times read both signs, inside that error (section 4). The exposure, the tool's lean and key 103 are the second review's, which proposed a bounded move per key over a threshold; one number per side is mine, because a key's reading is no finer than the tool and a side's keys agree |
| N7 | kappa is not trained. The pass uses rung G's table. Step 3b solves 100 min at log -5.1 too, and the player built from each goes to the readings and, on two passages, to the blind set | the owner ("What if everything just goes to Kappa?"; "a thing to interrogate and test, not a vibes decision"): untrained, nothing new can go to it, and step 3b is its test on the player; run: the solve at -5.1 takes 3.5 times as long, so only rung G's table covers the round; run: that table pulls the solved strikes 2-5 dB under those at -5.1, most from key 76 up, where no planted case can judge it (the second review, which said to consider step 3b always); rung G's for the pass and the pair in the blind set are mine |
| N8 | the strike's tables are not fed back into later windows' solves | a prior mean needs the strike's time, which is found only after the solve; rung H fed it back over repeated visits, which one pass does not have (mine) |
| N9 | seven held-out pieces as listed; the training pieces in a fixed random order; the pass stops by the clock, when what is left is what the later steps need (section 4) | plan D2; the owner ("doesn't matter"); the order and the stop are mine |
| N10 | the ear judges forms A and B against today's player and the recording, once, blind | plan D1, D3 |
| N11 | keys 84 and up get the learned power, the scaffold's pattern, the lag of the nearest key below 84 at the same velocity, and a start learned as the other keys', with their strikes lined up at the phase of their first partial and whole periods left free. The player plays that start only if, on strikes of the left-out fold, it removes more than the same with the strikes' times swapped within the key | run: the bank holds a median 2 partials for them (7 for keys 72-83), and their strikes' phases agree as well with the phases turned at random as without (coherence 1.00 against a floor of 1.00, `runs/two_stage/rungH/pass0/log.txt`), so the music cannot place their strikes and has no pattern across partials to teach; inside a partial the pattern is the unison's, which the direction keeps from Pianoteq. The start: `attack_start`'s 25.8 % for these keys came from 128 strikes of five keys (84-89) as pass 0 placed them, their offsets spread 1.71 ms sd against a first partial's period of 0.71-0.95 ms; for keys 90 and up no start is on record (the second review; run, `scratch/night_spec/review2.py`, local). With whole periods free the mean keeps only what is locked to the partial; from a solve at log -5.1 that is what the columns could not hold (mine). The choice is mine |
| N12 | the strikes solved in the first third, while the ring's numbers were still moving, stay out of the tables unless the tables with them and without them agree within the scatter across the ten folds | mine: they were solved under an unfinished ring; the store is per strike, so both versions cost no GPU time, and with them the tables have half as many strikes again. The start is not touched by this: step 3b's 100 min are solved with the final ring |
| N13 | the ring is in the model during the pass whatever K2 shows. The player plays it only if bits with it stand above bits with its numbers dealt out among the pairs at random, on the guard's windows. If K2 finds no ring on Pianoteq with its resonance on, an empty ring on MAESTRO is reported as the tool's | mine: the floor is a reading the morning has anyway, and K2 no longer holds the launch (N18) |
| N14 | each piece's own numbers are set as the pass reaches it: the pitch from the tuning search, then the best by bits of three pitches 0.75 c apart on its first two windows; the noise floor as `heldout` starts it; the gain 0 dB in the solve and one offset per piece and channel in the tables' fit | run (`runs/two_stage/held_fits`): a 10 min fit by gradient steps does not settle (the pitch swinging over 1.9 and 2.5 c, the gains still moving), so the fits on record are no reference and no constant correction stands; the likelihood's own scan puts the best pitch 0.7 c above the search on one piece and 0.3 c under it on the other, and the search stands 0.6-0.9 c under rung G's four, so 0.75 c either side spans what is on record. The doubt is the second review's; the method and the step are mine |
| N15 | no bands in the fits: the velocity fit's width is per key and partial, tied toward the key's own; the start is weighted per frequency | bands would be hand-set edges with no reason on record (the first review). Run: strikes 25 velocity units apart share nearly as much under 2 kHz as strikes of like velocity, and nothing at 2-6 kHz (`runs/two_stage/upper_repeat`), so the width may differ inside a key; departs from the plan's "per key and band" |
| N16 | the seven held-out pieces take no part in any choice of the night, their own pitch, gain and noise floor aside: the ring's guard reads three windows of each of the last seven training pieces of the order, and N4's (a) and (d), N11's and N13's choices read training pieces | the second review: the guard picked the ring's stopping point on the pieces the player is judged on; N4's two parts did the same, and moving them and the rest is mine |
| N17 | the guard trips on a fall in bits larger than twice the largest fall between two of its readings in the build's test, where the ring is known to be arriving | the second review: "lower than at the reading before" had no size, and on record bits differ between model variants in the third decimal (+6.7010 against +6.7027 held out, `runs/two_stage/rungH/reads_log.txt`); the factor of two is mine |
| N18 | what is not known is left open and settled by the run itself (section 10); only the build's own test comes before the launch | the owner (2026-12-06): "Please rewrite the spec with what you know, and leave open (to be settled during the run) what you don't know" |

Changes to `docs/player_plan.md`: its D11 (other keys after the first player) and D15 (real time) are settled by
the owner; its D5 gives way to N5 for this night; its checks 5a-5d become the build's test, the three readings of
section 5 and the night's own opening (5b, the strikes' times on an hour of music, is the night's own store; 5d's
test of a trained kappa waits for a night that trains it); its D3's width "per key and band" is per key and
partial here (N15).

## 10. Open: settled during the run

| not known | what the run does | what settles it |
|---|---|---|
| what the ring's partner modes cost in the solve, and so how much of the round the night covers | times the solve; the pass stops by the clock; the order is random | the log: the rate, the share of the round done |
| whether the ring's numbers arrive in a third of a pass | refreshes them every ten windows, holds them after the first third; the guard | the log: whether they were still moving when held. If so, a second night |
| whether the first third's strikes can enter the tables | builds every table with them and without | whether the two agree within the scatter across the folds (N12) |
| whether the tuning search's pitch is good enough for a piece, and whether three pitches 0.75 c apart are | scans the three on each piece's first two windows and takes the best by bits | the log: how far the scan moves the pieces, and whether bits and what the solve leaves over 2 kHz agree |
| each piece's gain, and whether an error of a few dB in it changes the solve under rung G's kappa | solves at 0 dB; the tables take one offset per piece and channel | the offsets from the pass against those from step 3b's 100 min, where the prior hardly acts |
| whether the noise floor's start is good enough | starts it as `heldout` does | each piece's left-over by band where nothing sounds, against it |
| whether the never-played keys' tunings should move, and whether the tool leans the same way on the Yamaha as on Pianoteq | the opening tries each side's shift | what the solve leaves on that side's windows, with and without |
| which kappa gives the better tables, most of all from key 76 up | the pass under rung G's table; step 3b under log -5.1 | the two players: level by band by register, and two passages of the blind set |
| how much of the partials a start takes under rung G's table | makes the start from each solve of the same 100 min | the two starts side by side, by key |
| whether keys 84 and up have a start worth playing | learns it as N11 says, behind a switch | what it removes on strikes of the left-out fold, against the same with the strikes' times swapped |
| how large the solve's split between keys that share a partial is at the Yamaha's level of misfit | K1b and K1c, inside the night if it ends early, else beside it | N4 (c); until read, those shifts stay out |
| whether the estimator can see a ring of Pianoteq's size | K2, the same | whether an empty ring on MAESTRO is the data's or the tool's |
| whether one pass gives tables good enough to hear, and whether any of this comes out on a held-out piece | the player, the blind set | the owner's ear. No trained player has been heard above the scaffold's (plan section 2) |

Not settled by this night: the decays of the keys rung G's pieces hardly play; whether the top keys' missing
dampers are in rung G's damper law (they are always free on a real piano; not checked).

## 11. What night 1 showed (2026-12-07)

The night ran as `runs/player/night1` from 03:23 and ended after the sixth of its 67 training pieces (07:25; 122 min
of music; eight hours before its time), with no tables from the pass, no player and no blind set. This section sets
what happened against what sections 1-10 said. Figures are run, from that night's log, unless marked. The checks
made after the night are `runs/player/session_checks` (a review of the same day; each script with its log).

"Left" is the plain energy of the recording less the solved model over the recording's, both channels, as the
night's log gives it per window. "Explained" is one less that share.

**By recording session.** Round 1 was recorded in ten sessions (the pieces' names carry them).

| session | training / held-out pieces | rung G's pieces | left channel less right at 354-707, 707-1414 Hz | night 1: left, the median over a piece's windows (pieces solved whole) |
|---|---|---|---|---|
| Recital1-3 | 12 / 0 | 0 | -0.6, -0.4 dB | -1.3 dB (1) |
| Recital4 | 3 / 1 | 0 | -0.7, -1.1 dB | -1.0 dB (1) |
| Recital5-7 | 10 / 0 | 0 | +1.5, +1.4 dB | -3.0 dB (1) |
| Recital8 | 4 / 0 | 0 | +1.1, +1.4 dB | none |
| Recital9-11 | 11 / 2 | 2 | +1.4, +1.0 dB | -5.7, -4.7, -4.4 dB (3) |
| Recital12 | 3 / 0 | 0 | +1.4, +0.8 dB | -4.2 dB (1) |
| Recital13-15 | 10 / 1 | 1 | +1.0, +1.2 dB | -3.4, -3.3 dB (2) |
| Recital16 | 2 / 0 | 1 | +0.9, +0.5 dB | none |
| Recital17-19 | 10 / 3 | 0 | -0.9, -0.4 dB | -1.7, -1.6, -1.2, -0.9 dB (4) |
| Recital20 | 2 / 0 | 0 | -0.8, -0.5 dB | none |

The fourth column is from the recordings alone (74 pieces, their first 5 min; `session_stereo.py`). In Recital1-3
and 4 the lag of the cross-correlation's peak has the other sign as well (-0.06 and -0.08 ms against +0.04 to
+0.08 ms).

**Against the spec.**

| | sections 1-10 said | what happened | what changes |
|---|---|---|---|
| 1 | one path for every piece, rung G's (section 2; N6) | It fits the sessions rung G was fitted on and those recorded like them. With both channels the solve explains 15-20 % of a Recital4 and a Recital17-19 piece, and 42-54 % of either channel solved alone; in Recital12 and 9-11 it is 55-64 % and 58-66 % (4 pieces, 2 windows each; `mono_test.py`). The keys' tuning does not separate the sessions: their offsets differ between sessions by a median 0.29-0.64 c against 0.19-0.42 c between two halves of one session (`session_tuning.py`). The path alone, fitted on one 142 s Recital17-19 piece, takes two other pieces of that session from 21 and 9 % to 68 and 53 %, a Recital4 piece from 16 to 50 %, and a Recital12 piece from 56 down to 30 % (`path_fit.py`) | a path per session (M1) |
| 2 | seven held-out pieces picked for cover from the MIDI (section 4; N9) | Four of the seven are in sessions the one path does not fit. The piece held out before this night was of Recital9-11, so the held-out readings on record sat in a fitted session | the seven stay, each under its own session's path (M2) |
| 3 | nothing on when a piece's references are made again; the build made them once, at the tuning search's pitch, and kept them through the scan and the pass | The scan then moved 19 of 20 pieces by 0.75 c. 24 windows of two pieces came out above 0 dB (13 of 102 and 11 of 54), 12 of them at +20 to +130 dB, with the ring and without, and were stored. With the references made again at the pitch solved at, 10 of one piece's 11 failed windows solve (`stable_test.py`) | references at what the piece is solved under (M3) |
| 4 | the noise floor "as `heldout` starts it" (N14; open in section 10) | The solve sits on an edge there. AUDIO_12 --1's first two windows: +0.9 dB after 118 and 64 iterations with fresh references; -3.6 dB in 11 and 12 with the noise floor 6 dB higher; the same setting gave 106-118 and once 3,000 iterations in three runs. The eleventh failed window of row 3 solves with +6 dB | +6 dB, and a failed window is solved again or left out (M3) |
| 5 | pitch: the best by bits of three pitches 0.75 c apart (N14) | 15 of 20 pieces took the upper end, 4 the lower, 1 the middle: three points do not bracket the best. Bits moved by 0.0004-0.018 over a scan (median 0.004), and by 0.004-0.008 from the references' pitch alone | a scan with the references made again at each pitch, read by what the solve leaves (M4) |
| 6 | a gain 3 dB off "should move it by a few tenths of a dB (mine; a rough reading, not run)" (section 4) | Wrong. Over gains of -12 to +4 dB bits moved by 0.5-2, and at +4 dB the solve diverged on two of three pieces (`scratch/night1_review/gain_log.txt`, local) | the gain stays 0 dB; the sentence does not stand |
| 7 | bits decide: the scan (N14), the ring's guard (N13, N17); the opening's shifts by what the solve leaves, with no size (N6) | On AUDIO_12 --1 bits were 8.132 for a solve that left +0.9 dB and 8.118 for one that left -3.6 dB. The guard read +0.00006 and then -0.00113, and tripped at 0.0007. The opening kept both sides' shifts on falls of 0.04 and 0.01 dB (-1.39 to -1.43 dB; +0.03 to +0.02 dB at the top side's partials, which the solve does not explain either way) | no choice by bits; a shift needs a size (M4, M6) |
| 8 | the ring in the model, learned in the first third (section 3; N3, N13) | Planted (`plant_log.txt`, 60 windows of rung G's pieces): the share of a planted number that came back, median 0.18, 0.30, 0.39, 0.46 over four refreshes, the error over the planted size 0.88 to 0.83, and where nothing was planted the numbers grew from -37.8 to -32.5 dB against planted ones of -35 to -20 dB. In the night its numbers stood at a median -22 dB, 90 % -10 dB, the largest +6 dB before a cap; a ring is 25-40 dB under the struck partial (section 3, cited). Then the guard tripped | the ring is out (M5) |
| 9 | "A part that does not come back is mended or taken out of the night before the launch" (section 5) | The planted test above ran at 00:22; the night launched at 03:23 with the ring in | the build's test decides (12.8) |
| 10 | the references cost 9.2 s per minute of music, from rung H's four pieces (section 4) | 5-66 s per minute: 2,409 s for the six pieces' 122 min, 43 % of the pass's time. A strike's cost goes with its columns and how long they ring: 15 ms a strike on AUDIO_12 --1 (median 102 columns of 3.3 s), 53 ms on AUDIO_17 --2 (174 columns of 7.1 s) (`scratch/night1_review/ref_profile_log.txt`, local). The round was projected at 15.8 h against section 4's 5.9-10.3 h | the budget from the night's own rates (12.7) |
| 11 | the opening about 0.2 h; step 1 11-19 min | 33.1 min, 18.7 of them the guard's first reading; 20.9 min. Three starts died in the opening before this one (`runs/README.md`) | the same |
| 12 | the shrinkage by the scatter across pieces (section 2) | On three pieces of the store (20,543 strikes; `scratch/night1_tt/tables_log.txt`, local) the pattern's share on held-out folds is 0.13-0.24 for keys under 84 against a floor of -0.04 to -0.01, and the share kept after the shrinkage is a median 0.000 over (key, partial). With three pieces the scatter across pieces is nearly all there is | open (12.11) |
| 13 | held out by piece (plan D2) | Held out by piece was not held out by session: nothing in the plan or here asked which sessions rung G's four pieces came from | a path's check is a piece it was not fitted on (M1) |

**What held.** Where the path fits, the solve is quick and steady: on the Recital9-11 and Recital12 pieces of the
pass 21-160 iterations and 1-14 s a window, -3.3 to -5.8 dB left. The store, the resume by piece and the tables'
code ran. The strikes' pattern shows on held-out folds (row 12).

## 12. The next run, in stages

Written on the owner's word (2026-12-07): asked whether to revise this spec with "a path per session, held-out
pieces chosen per session, the corrected set-up, and the ring left out", "Yeah". Nothing in this section is built.
It is the night of sections 1-10 with five changes; what it does not name stays as sections 1-10 have it. On the
held-out pieces it departs from what was asked: M2.

Changed the same day, before anything was built, on the owner's word: "does it still make sense to do the whole
12-14h run on the whole round 1. Isn't it likely we will encounter more issues along the way? So maybe we do it
in batches and check what's going on before investing to many gpu hours". So it is not one night any more: it
runs in stages (12.7). Its first form, one 12 h job with a gate two hours in, is
`scratch/night_spec/night_spec_v5.md` (local).

### 12.1 In short

1. A microphone path per recording session, fitted first, on that session's training pieces, and then held (M1).
2. A piece is set up so that its solve holds: its references made at what it is solved under, the noise floor 6 dB
   higher, a failed window solved again or left out (M3).
3. Nothing is chosen by bits (M4, M6).
4. The ring is out of the model and of the player; the strike in company stays (M5).
5. It runs in stages, each ending in a reading and a rule for going on. What a later stage's settings depend on
   comes first: the paths, then the chain from store to player and kappa on 100 min of music, then the rest of
   the music in batches of about an hour (M8).

The parts are those of sections 1-10: the pass, step 3b's two kappas, the tables, the player, the blind set. The
test is still the owner's ear on the held-out pieces (plan D1).

### 12.2 What is learned: the rows of section 2 that change

| part | this run | how | basis |
|---|---|---|---|
| the path | learned: one per session (ten), each from rung G's, then held | the loop's path step on stretches of the session's training pieces, before the session's first piece is solved (12.4) | M1 |
| other keys: the ring | out | - | M5 |
| each piece's own numbers | pitch: the tuning search's value plus one offset for the round; noise floor: night 1's start plus 6 dB; gain: 0 dB in the solve, an offset in the tables | 12.4, 12.5 | M3, M4 |
| the keys rung G's pieces never play | as N6, tried after the paths, a shift kept only on a fall of 0.3 dB | 12.4 | M6 |
| the start | as N5, and also built from each session's own strikes | 12.6 | M9 |
| kappa | as N7 | - | M7 |

### 12.3 The pieces

The seven held-out pieces stay (M2). They sit in Recital9-11 (two), 13-15 (one), 17-19 (three) and 4 (one); the
other six sessions are heard only through what their pieces teach the tables. Stage 2 solves step 3b's pieces
(12.6); stage 3 the rest of the 67 training pieces in night 1's fixed order from its start, so night 1's six
pieces are on record under both runs. Night 1's store is not used: its solves are under the one path, and 24 of
its windows are wrong.

### 12.4 The pitch offset and the paths

**O1. The round's pitch offset** (about 12 min). The tuning search stands 0.56-0.90 c under the pitches rung G
fitted for its four pieces (section 4), and night 1's scans leaned up, so the search's value is probably low by a
constant. Six training pieces of Recital9-11, 12 and 13-15, where rung G's path fits (the first two of each in the
order): the first two windows solved at the search's value plus -0.75, 0, +0.75, +1.5 and +2.25 c, the references
made again at each, read by what the solve leaves over both windows. Where the best is at an end the scan goes on
in steps of 0.75 c, to 3 c at most. The offset is the median over the six of the best less the search's value.
Every piece of the round then takes the search's value plus the offset.

**O2. A session's path** (12 min a session at most). It is fitted before the session's first piece is solved: the
four sessions with held-out pieces in stage 1, the other six as stage 3 reaches them.
- The start: rung G's path. Everything else held.
- The fit stretches: stretches of 65 s (three windows) of the session's training pieces, picked from the MIDI.
  First the stretch with the most strikes; then, one at a time, the stretch with the most strikes in the register
  that has the fewest so far; until each of the eight registers has 30 strikes or six stretches are taken. One
  training piece of the session, the last in the order, gives none: its first 65 s are the check.
- The step: as the check ran it (`runs/player/session_checks/path_fit.py`): `stage2_loop.PathStep`, one block per
  register and the late tail, 0.3 of the exact step; the data's gradient at amplitudes solved afresh, plus the path
  prior's; the music counted as the fit stretches' own length; the windows in random order; the references made
  again each epoch.
- After each epoch the check's three windows are solved (their references made again) and what they leave is
  read. The fit ends when that has not fallen by 0.1 dB since the reading before, or after 8 epochs, or at 12 min.
  The path kept is the one at the lowest reading. A session whose first epoch does not lower the check keeps rung
  G's path.
- A register with under 30 strikes in the fit stretches keeps rung G's path for that session, and the log says so.

**O3. The offset again** (about 2 min a session). When a session's path has moved, one of its pieces is scanned
as in O1 under the new path. A session whose best stands more than 0.4 c from the round's offset has each of its
pieces scanned over three pitches as it is reached.

**The never-played keys** (stage 2; about 5 min). The two sides are tried as in section 4, on windows of the four
sessions whose paths are fitted by then: a side keeps its shift only if what the solve leaves at the side's
partials on its six windows falls by 0.3 dB or more.

**A path that does not carry.** A session whose check stands above -2.0 dB after its fit goes to the end of the
order and is reported apart. Stage 1 stops the run if more than one of its four sessions is so; stage 3 stops it
if three sessions in all are.

### 12.5 A piece in the pass

- Pitch: the search's value plus the round's offset (or its own scan, O3). Noise floor: night 1's start plus 6 dB.
  Gain: 0 dB.
- Its references are made once, at that pitch, noise floor, path and kappa, and are never used across a change of
  any of them, with one exception: kappa's map depends on neither kappa nor the noise floor (read,
  `pianonn/stage2_seg.py`), so step 3b keeps the maps and makes only the blocks again. They are kept on disk until
  the piece's last use, and loaded after a restart (`stage2_loop.save_refs`, `load_refs`).
- A window whose solve has not converged in 400 iterations, or leaves more than 0 dB, is solved again with its
  noise floor a further 6 dB up. If that fails too it is not stored, and the log names it.
- Stored per window, besides section 5's store: what it leaves, its iterations, whether it took the second try.

### 12.6 Other keys, and the start

**The ring is out** of the model and of the player (M5); its code stays, switched off. The strike in company stays
as section 3 has it, from the store, with N4's four parts; K2 loses its ring part and keeps the rest.

What the ring needs before it comes back, both on record before a run carries it:
- on the planted case, at least half of each planted number comes back and the numbers where nothing was planted
  stay under the smallest planted one;
- what the model leaves at the partner partials stands under the ring's own level, or the estimator is shown not
  to take it for a ring (the planted case with a real left-over added, as K1b).

The store keeps what the model leaves of each piece, so the ring could be estimated from the store, without a pass
(mine; not built).

**The start under ten paths.** The start is a waveform at the microphones (N5), so one start averaged over
sessions mixes microphone set-ups. Step 3b's music is therefore taken from the four sessions that have held-out
pieces: from each, its first pieces in the order, up to 25 min. The start is built twice from it: over all of it,
and per session. Which one is played is set per session by what each removes on strikes of that session's training
pieces left out of the start (M9).

### 12.7 The stages

Each stage runs from the store and the paths on disk, ends with its reading, and stops. The next one starts only
by its rule. Nothing solved in a stage is solved again later unless a stage's outcome changes the set-up.

| stage | what | GPU time | read at its end | goes on if |
|---|---|---|---|---|
| 0 | the build's test (12.8) | about 40 min | the planted numbers | each came back, or its part is mended or taken out |
| 1 | O1; the paths of Recital4, 9-11, 13-15 and 17-19 (O2), the sessions with held-out pieces; their offsets again (O3) | about 1 h | each session's check before and after; the pitch curves; the share of solves on the second try (12.5) | no more than one of the four checks above -2.0 dB; under 2 % of the solves on the second try and none failing it |
| 2 | the seven held-out pieces solved and stored (with no ring this solve is final: section 4's step 4 falls away); about 100 min of training music, 25 from each of the four sessions (12.6), solved under rung G's kappa and again at log -5.1, the blocks made again, the maps kept; the never-played keys; then the tables, the starts, a player from each kappa, the readings, a small blind set (12.10) | about 3 h, and about 1 h on the CPU | the whole chain from store to player on a real store, for the first time; what the solve leaves by session, held-out pieces included; section 7's readings; the two kappas' players | the chain gave a player; the pattern's share on held-out strikes stands above its floor; the kappa for stage 3 is set (below) |
| 3 | the rest of the training pieces in night 1's order, in batches of about an hour (about 120 min of music); a session's path fitted as its first piece comes up; after each batch the tables and the readings again on the CPU, the next batch running meanwhile | about 1 h a batch; the whole round 7-10 h under rung G's kappa, and up to 1.2 h for the six paths | per batch: what the solve leaves by session; the windows not stored; the pattern's share on held-out strikes and the share kept after the shrinkage, against the batch before; the player's level by band on the held-out passages | 12.9's rules. It ends when two batches in a row move the pattern's share and the level by band by less than their scatter across the folds, or when the round is done |
| 4 | the full blind set (12.10) | renders only | the owner's ear | - |

What a stage costs if it fails: 40 min, 1 h, 3 h, then an hour at a time. In one night the first reading of the
tables and the player came after 11 hours.

**The kappa of stage 3.** If the owner hears the player from log -5.1 above the other on stage 2's small set,
stage 3 runs at log -5.1: about 56 s per minute of music against 25-35, so about half the music an hour. If the
other way, or no difference, or the set is not heard, it runs under rung G's table, and kappa waits for the full
set as N7 has it.

**The rates** these times come from (night 1, run): the references 5-66 s per minute of music, 19.8 s over the six
pieces; the solves 9-29 s per minute on the four pieces with no failed window, two solves a window with the ring
in, so 5-15 s for one (mine); a failed window 25-63 s against 1-14 s; a solve at log -5.1 36 s per minute
(section 4); the blocks alone taken as half the references' rate (mine).

Not in this run, each a way to make the references cheaper (run and read, 2026-12-07; none built): both products
in one pass, which took about two thirds of the two passes' time on two pieces and needs a first map for the
blocks' weights; a strike's columns written in the transform's own domain.

### 12.8 The build and its test (stage 0)

**The build** (extends `scripts/night1.py`):
1. The path by session: a window is built under its piece's session's path; the player renders a piece under its
   session's path, and `samples/demo.mid` under Recital9-11's (M10).
2. O1's scan; O2's stretches, step, check and stop, for one session at a time; O3.
3. A piece's set-up as 12.5: the references' rule, the second try, the store's new fields, the references on disk.
4. The ring switched off in the pass and in the player.
5. Step 3b's music by session, and the start built over all of it and per session.
6. The stages: each starts from the store and the paths on disk and stops at its end with its reading; the tables
   and the readings can be made from the store at any point; the log of 12.9.

**The build's test** (about 40 min; the one thing between the build and stage 1). A planted case as K1a's, 10
min of MIDI in two made-up sessions of 5 min: the first rendered through rung G's path, the second through another
(the one the check fitted, `runs/player/session_checks/path_fit_h.npy`: here a planted object only; it was fitted
on a held-out piece and is not used in the run); each piece off the search's pitch by a planted amount, +1.2 and
-0.8 c; planted tables, a start for some keys, company shifts for a few pairs, 5 ms of scatter in the times. The
run's own code runs on it: stage 1, the pass, the tables.
- O1 must return each planted pitch within 0.25 c.
- O2 must bring the second session's check from where rung G's path leaves it to within 0.5 dB of what the
  planted path leaves, and must not move the first session's check by more than 0.2 dB.
- A window given references 0.75 c off must be caught by the second try or left out, and not stored as it is.
- The planted tables, start and shifts must come back, and nothing where nothing was planted, as K1a asked.
- A part that does not come back is mended or taken out before stage 1. This time that rule decides: night 1's
  planted test showed the ring not coming back, and the night launched with it (section 11, row 9).

What it leaves out: the planted player is the model itself, so it shows the tool and not the Yamaha. That a path
fitted on real music carries to another piece of its session is on record for one session of ten (section 11, row
1). The three readings of section 5 (K1b, K1c, K2 without its ring part) stand as they were and do not hold
stage 1.

### 12.9 Watched

Run folder `runs/player/round1/`, a log per stage. As section 6, with the guard and the ring's lines gone, and:

| every | logged | stops the run |
|---|---|---|
| O1, O3 | each piece's curve: what the solve leaves at each pitch, the best, the offset | - |
| O2, each epoch | what the fit windows left before their updates, what the check leaves, the path's change, the solve's iterations; per session the strikes by register in its stretches, the epochs, the path kept | - |
| a stage's end | its reading (12.7) | its rule (12.7) |
| window | as section 6, and whether it took the second try, and whether it was stored | 20 windows in a row on the second try |
| piece | its pitch; what its windows leave, the median; the running median by session; the windows not stored | over 5 % of a piece's windows not stored: the piece is left out and logged, the run goes on; three such pieces in a row stop it |

### 12.10 The readings and the blind sets

The readings are section 7's, less the ring's, and first of all: what the solve leaves by session, training and
held-out, beside section 11's table; and night 1's six pieces under both runs.

**After stage 2, a small blind set.** Two 20 s passages of held-out pieces, one of a session rung G's path fits
and one of Recital17-19 or 4. Each as the recording, today's player (rung G's) and the new player in form A from
each kappa; the second also as today's player through its session's new path. Nine files. It is for three things:
which kappa stage 3 runs under, whether the path is heard, and whether the chain gives a sound that is not broken.
With 100 min of music behind its tables it does not rank the finished player. The owner may skip it (12.7).

**After stage 3, the full blind set** as section 7. For the two passages from sessions whose path moved most, one
more file each: today's player through the session's new path, so that the ear can tell the path from the tables
(M11).

| the owner hears | then |
|---|---|
| as section 7's four rows | as there |
| the new player above today's only where today's player through the new path is too | the gain is the path's: the tables did not add to it, and the readings say whether the pass moved them |

And apart from the ear: a session whose held-out pieces are still left above -2.0 dB did not get its path. The log
says whether its stretches missed the registers or the fit did not carry; it is not a verdict on the tables.

### 12.11 Decisions, and what is open

| | choice | basis |
|---|---|---|
| M1 | a path per recording session, each from rung G's, fitted before its first piece is solved, on stretches of its own training pieces, and then held; the check is a training piece it was not fitted on; the music counted as the fit stretches' own length | run (section 11, row 1; `runs/player/session_checks`). Per session and not per group of sessions that look alike: the three groups show in two bands' balance, which is no ground for tying sessions together, and a session's own fit costs minutes (mine). The count of the music is the check's; with the session's whole music the prior on the tail would weigh far less than in the one fit on record (mine) |
| M2 | the seven held-out pieces stay; each is solved and rendered under its own session's path | plan D2; N9. I had said the held-out pieces would be chosen per session; the seven already sit in two sessions rung G's path fits and two it does not, so no new choice is needed (mine) |
| M3 | a piece's references are made at the pitch, noise floor, path and kappa it is solved under; the noise floor is night 1's start plus 6 dB; the gain 0 dB; a window that does not converge in 400 iterations or leaves over 0 dB is solved again 6 dB higher, and not stored if it fails again | run (`stable_test.py`: of 11 failed windows 10 solve with the references made again, all 11 with +6 dB as well, in 12-50 iterations; `scratch/night1_review/noise_log.txt`, local). 400: the windows that solved took 12-190 iterations (run); mine |
| M4 | the pitch is the tuning search's value plus one offset for the round, found by O1's scan with the references made again at each pitch and read by what the solve leaves; nothing is chosen by bits | run (section 11, rows 5 and 7); what the solve leaves answers to the pitch on a known answer: 0.5 c raises it by 0.3 dB outside the attacks, 1 c by 1.4 dB (`runs/README.md`, `two_stage/level`). One offset for the round: the search stood 0.56-0.90 c under rung G's four pitches (section 4); six pieces, five pitches and 0.4 c are mine |
| M5 | the ring is out of the model and of the player in this run; the strike in company stays. A departure from N1 for the ring only | the owner (2026-12-07), asked whether to revise with "the ring left out" among the fixes, after asking why: "Yeah". Run (section 11, row 8) |
| M6 | the never-played keys' shifts are tried after the paths, and a side keeps its shift only on a fall of 0.3 dB or more at its partials | run (section 11, row 7); 0.3 dB is what 0.5 c costs on the known answer (as M4); mine |
| M7 | kappa as N7: rung G's table for the pass, about 100 min at log -5.1, a player from each | N7 stands. Run: the 11 windows of M3 leave -3.6 to -5.5 dB at log -5.1 against -2.3 to -3.7 dB under rung G's table with +6 dB, which says the low kappa explains more and not which gives the better tables. Stage 3 runs at log -5.1 only if the owner hears its player above the other on stage 2's small set; else under rung G's table, the one that covers the round (mine) |
| M8 | the run is in stages (12.7), each with a reading and a rule for going on: the paths of the four sessions with held-out pieces; then the whole chain and both kappas on 100 min; then the music in batches of about an hour, the other sessions' paths as they come up. A session's check above -2.0 dB sends it to the end of the order; more than one of stage 1's four, or three in all, stop the run | the owner (2026-12-07): "Isn't it likely we will encounter more issues along the way? So maybe we do it in batches and check what's going on before investing to many gpu hours". The order is mine: what later stages' settings depend on comes first, and nothing after the solve has run on a real store but the tables' code, on three pieces. -2.0 dB: night 1's pieces stood at -3.0 to -5.7 dB where the path fits and at -0.9 to -1.7 dB where it does not (section 11). The counts, 2 % and the hour are mine |
| M9 | step 3b's music comes from the four sessions with held-out pieces, up to 25 min each; the start is built over all of it and per session, and which is played is set per session on strikes left out of it | mine: the start is a waveform at the microphones (N5), and the sessions' microphones differ (section 11) |
| M10 | `samples/demo.mid`, which has no session, is rendered under Recital9-11's path | mine: the session rung G's path was fitted on and night 1's solve explains best. The owner's ear may choose another |
| M11 | two more files in the blind set: today's player through the session's new path | mine: without them a win of the new player on a Recital17-19 or Recital4 passage could be the path alone |

| not known | what the run does | what settles it |
|---|---|---|
| whether a path fitted on a few minutes carries to its session's other pieces, for sessions other than Recital17-19 | each session's check; the pass | stage 1's rule; the log's running median by session |
| whether the chain from store to player works on a real store | stage 2 | a player, its readings, the small blind set |
| how much music the tables need | stage 3's batches | the pattern's share and the level by band, batch against batch |
| whether the sessions rung G's path fits gain from a path of their own | O2 fits them too, and stops when the check does not fall | the checks before and after |
| whether Recital4 and Recital1-3 need a path other than Recital17-19's | each gets its own | the paths kept, side by side |
| whether what the solve leaves has a clear best in the pitch on the Yamaha, and whether one offset serves the round | O1 and O3 | the curves. If most curves vary by under 0.1 dB over the five pitches, the pitch is not set by them: the search's value plus 0.7 c (rung G's four) is used, and the log says so |
| whether the noise floor's start plus 6 dB is right, and not only steady | solves under it | each piece's left-over by band where nothing sounds, against it; the share of windows on the second try |
| whether the path step has stopped moving when a fit ends | logs each epoch | the check's curve; the one fit on record was still falling after 6 epochs |
| whether a start per session is better than one over all sessions | builds both | what each removes on left-out strikes, per session |
| whether the shrinkage keeps anything of the pattern with more pieces | builds the tables at every quarter | the share kept, against section 11's row 12 |
| which kappa gives the better tables | step 3b | the two players (N7) |
| the items of section 10 that do not concern the ring | as there | as there |

Not settled by this run: the ring; the decays of the keys rung G's pieces hardly play; what the paths of the
other rounds' and years' sessions are, each of which will need its own.
