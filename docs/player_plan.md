# The player plan (proposal, 2026-12-06)

Status: a proposal. Written on the owner's word ("You can write a new proposal", 2026-12-06) after the review of
`docs/amplitude_model.md`'s second version, whose place it takes as the plan for what comes next. Nothing here is
built, and nothing is approved beyond writing it down. Labels as elsewhere: run, read, mine, the owner's (quoted).
The first night's training is specified in `docs/night_spec.md` (2026-12-06), which departs from this plan where
its section 9 says; the owner's two answers of that day are recorded in D11, D15 and section 14.
`docs/amplitude_model.md` stays as a record; what is carried over from it is cited by section.

## 1. What it is for

A player from the MIDI that sounds like MAESTRO's recorded Yamaha on pieces it was not trained on. That is the plan's
one test: train on many pieces, render other pieces from their MIDI alone, and let the owner rank the render, blind,
against the recording and against today's player.

The owner (2026-12-06), on the listening sets made with the recording's help: "now you're creating some kind of base
case scenarios of what is possible theoretically given the current machinery. But who's to say that when we actually
start creating things and training a model and trying to produce sounds on a held out piece or on a random MIDI, that
any of this success will come out there". So nothing in this plan is judged on an upper bound. A part is in because a
player needs it, and it counts when it comes out in the player on a held-out piece.

Why a new plan and not the amplitude proposal amended (the review of 2026-12-06, chat):
- **Its premise did not hold.** It took the resynthesis (every strike's amplitudes solved from the recording) as a
  good ceiling and the player as differing from it only in the strikes' amplitudes. Heard side by side, the
  resynthesis is clearly below the recording, with the attack wrong in every model version (section 2).
- **Its centre was the interaction per key pair**, the part with the least evidence of being what is heard and the
  most numbers against the data (`docs/amplitude_model.md` 4; the review's points 15-20).
- **It was organised around one component** on a base assumed good. The question now is what a trained player needs
  to sound right on a held-out piece.

What carries over from it: a number per key and per velocity tied to its neighbours instead of hand-set groups (its
section 2), and the strike as a repeated pattern plus a spread whose powers sum to the learned power (its section 3,
decision D5).

## 2. What is on record

**Players from the MIDI, heard blind.**
- The scaffold's, rung E's and rung G's players "sound much the same, and the recording clearly better" (the owner,
  2026-12-04; three passages of one held-out piece; `docs/two_stage_plan_results.md`, second night). Rung G had
  gained 0.56-0.72 bits per sample on that piece over rung E, and its player had changed (level +2.9 dB, decays
  20-30 % slower in the middle registers; run). Whether that was a change in the player too small to hear or a gain
  in the error model was not read.
- Rung H's player (a mean strike per key, partial and velocity bin, learned on four pieces in 30 min) came out
  2.3-4.3 dB over the recording and was not judged (`runs/README.md`, `two_stage/rungH`).

So no trained player has yet been heard above the scaffold's.

**With the recording's help** (upper bounds; four 20 s passages of training pieces; `runs/README.md`,
`two_stage/capacity` and `two_stage/attack_start`; the owner, blind):
- The resynthesis: "a very good synth", "by no means a convincing piano to a connoisseur"; the attack "sounds
  synthesized" on every model version. On a sparse passage the four model versions were "very close to each other";
  on a dense one the resynthesis was "definitely better than the rest of the fake ones".
- The resynthesis plus a learned start per key, each start's size fitted to the recording: "a very clear
  improvement", the click of a shorter version gone, "still not quite as good" as the recording.
- The same with the model and the recording swapped over 3 kHz: "they are all kinda good"; the recording best, both
  mixed files between it and the full model. Both sides of 3 kHz are heard.

These show which parts a player lacks. They do not show that any of them can be predicted from the MIDI.

**What bears on predicting a strike from the MIDI** (run).
- *The amplitudes.* In the 2.5-6 % of strike-and-partial groups that hold 90 % of the solved power, the solved power
  stands +0.2 to +2.6 dB over the table's in the median (716 strikes; the review of 2026-12-05, chat). Rung H's
  mean strike accounted for 10 % of the held-out strikes' power against a floor of 6 % with every partial's phase
  random (under 1 kHz 26 % against 12 %, over 3 kHz 7 % against 7 %; three 25 s windows, 1,574 strikes). On its own
  training strikes it is 51 % against 2 % under 1 kHz (optimistic; 683 strikes). The floor is not flat: 33-38 % in
  keys 72-83, where an offset is chosen per strike and a strike has about four partials to fix it (the reason is
  mine). It was learned on four pieces that leave 43 keys under 20 strikes and 53 % of the (key, velocity) cells
  without a strike within 4 velocity units (`docs/amplitude_model.md` 6).
- *The start.* A waveform per key learned on three pieces removes 36 % of what the resynthesis leaves on the fourth
  piece's strikes' first 40 ms (four per key: 45 %; nothing planted: 1.4 %; 5,098 strikes, 50 keys), with a size
  fitted per strike. For strikes alone it removes 55 % of what is left within 20 Hz of the key's partials and 6 % of
  what lies between them. Its size against the partials' grows with velocity (rank correlation +0.58 to +0.83 in six
  keys). Learned at the MIDI's times it removes 0.1 %. About 60 % of its energy lies after +40 ms (my arithmetic
  from `runs/two_stage/attack_start/long_log.txt`), and it is still there at +600 ms, where the window that was
  examined ends. With the size from key and velocity instead of fitted, it removes 25.7 % at an exponent picked on
  the left-out piece and 20.4 % with no velocity (`scratch/start_forms/log.txt`, local; the first 40 ms only).
- *Above 2 kHz.* The strikes do repeat there, for a given velocity. Two strikes of the same key within 4 velocity
  units share 27 % of their 2-6 kHz energy in the first 45 ms at the best shift, against 16 % with one of them
  reversed in time (chance with the same spectrum and the same search) and 4 % for another key. Pianoteq's renders
  of the same MIDI, whose strikes repeat by construction, give 40 % against 17 % (3,394 pairs, 18 keys, strikes with
  no other onset within 50 ms; `runs/two_stage/upper_repeat/log.txt`; no model in the reading). With the velocities
  25 or more apart the recordings' share is 13 %, at chance. The two model-based readings pooled velocities and
  found next to nothing: the start, one waveform per key for all velocities, removes 8-11 % at 2-6 kHz at best;
  rung H's mean strike, a kernel 12 velocity units wide, scores 7 % against a floor of 7 % above 3 kHz. Not
  separated: how much of their miss is the pooling, the strikes' times, or modes in the wrong place (which cannot be
  read above about partial 8; section 3, 5e). At 6-11 kHz the recordings show nothing in common (2 % against 2 %;
  Pianoteq 69 %), and whether that is the noise floor is not read. Keys 48-59 show little on either source (14 %
  against 10 %; Pianoteq 18 % against 9 %), so there the reading cannot tell.
- *The strikes' times.* A strike's sound scatters against its MIDI time by 4-6 ms (`docs/state.md` 3). Times read
  from the partials' phases agree with a search up to whole periods on 88-96 % of strikes in five middle keys; they
  exist for four pieces. From key 84 up the phases do not place a strike (`scripts/stage2_h.py` 16-17, from
  `runs/two_stage/rungH/pass0/log.txt`; 5 keys, 128 strikes). Below key 36 the four pieces have one key with 17
  strikes.
- *The top.* The bank's top mode per key has quartiles 4.5 / 5.5 / 5.8 kHz, and 12 of 88 keys have a mode over 6 kHz
  (`scratch/fc_check.py`, local). Over 3 kHz the model is 2.5-7 dB short on a moderate passage and 4-16 dB on a loud
  one, where the recording stands 18-29 dB over its floor at 5-12 kHz (`runs/two_stage/attack_start/left_log.txt`).
- *The ring.* With the starts, three quarters of what is left under 3 kHz lies more than 40 ms after the last strike
  (`runs/two_stage/attack_start/under_log.txt`, one passage). This measure cannot say what of it is heard: a partial
  a fraction of a Hz off leaves a large difference and sounds the same.
- *The room path.* Rung G's spreads a strike over its free first 30 ms: the tap at lag 0 holds 3-51 % of the energy
  by register (`docs/state.md` 2). A player renders through it.
- *Kappa*, the model's allowance for its own error (the predicted error variance is the noise floor plus kappa times
  the register's expected energy, `pianonn/stage2.py` 709): on MAESTRO rung G's median is 1.0 and it is over 1 in 28
  of 56 cells; on Pianoteq 0.003 and none (run, the review of 2026-12-05). The player does not play it.

## 3. What the player plays

Everything below is a function of the MIDI, of the piano's state as the MIDI implies it, and of a random seed.

| part | today's player | proposed | basis |
|---|---|---|---|
| a strike's partials | Pianoteq's take scaled to rung G's powers, the nearest of 12 velocities | the learned power; the learned pattern for the share of the power it holds; the rest as Pianoteq's pattern (form A) or as a draw of the measured spread (form B); per key, partial group and velocity | `docs/amplitude_model.md` 3 (D5), carried over; D3 |
| the strike's own context | a soft-pedal exponent per block; a re-strike adds to what rings | the pattern and the power shift with the sustain pedal, the soft pedal and how hard the key still rings | the owner; `docs/interactions.md` 2-3; D4 |
| the start | Pianoteq's attack waveform with seven band gains per key | a shape per key and partial that multiplies the strike's amplitude for that partial | run (section 2); the owner: fine to add "If it's really learnable"; D5 |
| the upper partials | the bank's frequencies; nothing above its cut | the bank's kept; the key's series continued above the cut, the source of its frequencies open | run (sections 2, 3); plan Q1; D6 |
| a strike's time | the MIDI's | the MIDI's plus the mean lag by key and velocity; solved per strike only for learning | D8 |
| the modes | the bank's, with rung G's per-key tunings and decays | the same form, refitted | not changed here |
| the room path | eight blocks of 11 keys, the first 30 ms free | refitted with the strikes at their solved times; per key if a timed step allows | `docs/amplitude_model.md` 2; D10 |
| dampers, release, pedal noises | as built | as built | not changed here |
| the rows (open strings, contact, halo) | drawn at random | off | run: they cost the held-out piece 0.36 bits per sample and their draws sound bad (`docs/state.md` 2) |
| other keys | nothing | in the first training: the ring of the free strings in the model, the strike in company from the stored strikes (`docs/night_spec.md` 3) | the owner (2026-12-06); D11 |

Hand-set divisions that stay in the first player (the review of 2026-12-06; the owner's current approach is per key
with a prior unless a division has a reason):
- The room path per block of 11 keys: per key if 5a's timing allows (D10).
- The damper law per block of 11 keys: no reason on record. Rung G's landing delays of -18 and -16 ms
  (`docs/state.md` 2) would be played as they are. Not refitted here; flagged.
- Kappa's cells and its seven knots an octave apart: no reason on record beyond smoothness. Kappa is not played.

**The pattern and the spread.** The strike's amplitudes for a partial group are a pattern that every such strike
repeats plus a spread that differs from strike to strike. The group's power comes first: it is the learned sounding
energy, and whatever is played is scaled to it, so the level is right whatever the split (rung H's player was
2.3-4.3 dB loud; why is not settled on record). The power is the group's sounding energy, not the sum of its modes'
squared amplitudes: the two differ by 3.8 dB at 0.5-2 kHz (run, the review of 2026-12-05).
- Two numbers that the last version mixed up (the review of 2026-12-06). *How much of a learned number is kept*
  (section 4) says how reliably it is estimated across pieces; with half a million strikes it is near 1 for most
  groups, however weak the pattern. *The pattern's share* s is the part of the group's power that the pattern holds:
  rung H's read 10 % held out against a floor of 6 % (26 % against 12 % under 1 kHz). What is played turns on s.
- *What is played* (D3). Two players from the same trained model, which differ in the one thing the ear is to decide:
  whether the part of a strike that does not repeat is played as a draw.
  - Form A, fixed, no draw. A strike is the learned pattern plus Pianoteq's pattern for the rest of the power (the
    share 1 - s), the sum scaled so that the group has exactly the learned power at every strike. Where s is near 0
    this is today's player at the learned powers; where it is near 1, the learned pattern alone.
  - Form B, drawn. A strike is the learned pattern plus a fresh draw of the measured spread (the share 1 - s, with
    the spread's shape over the group's modes as measured). The group has the learned power on average over its
    strikes and varies from strike to strike as the draw gives.
  Both go into the blind set (section 7).
- On record for each. A is today's kind of player: its partials start in fixed phase relations, as Pianoteq's take
  has them. No player with drawn strike amplitudes has been heard: rung H's put a Pianoteq take in the draw's place
  (`scripts/stage2_h.py`, `player_h`). With s at 10 %, about 90 % of a strike's power in B is a draw with every
  mode's phase independent, and whatever misfit the solve puts into the spread is played, which the level alarm
  cannot see (the other agent's objections 7-9; reasoning, not a run).
- The risk. Under 1 kHz a pattern is there to learn (section 2). Above that the strikes repeat for a given
  velocity (section 2), but no model-based reading has held it yet, and whether the model's frequencies up there are
  right cannot be read (below). Where the pattern's share is small, form A is today's player at the
  learned powers with the start added, and rung G's player, which differed from the scaffold's by its powers, was not heard
  above it. This is the plan's main risk and it is not assumed away.
- A value for every velocity 1-127, tied along velocity (the owner: "and also of course individual velocities") by
  a local fit over velocity per key and partial group, its width set per key and band on pieces left out inside the
  training set (the method is mine). Above 2 kHz it has to be able to be narrow: 25 velocity units apart, two strikes
  share nothing there (section 2).

**The strike's own context** (the owner: "it's only confounding if you don't take the pedal context into account").
The pattern and the log power each get a shift that is linear in three things known at the strike: the sustain
pedal's position, the soft pedal's position, and the key's own remaining level (a re-strike). Each shift starts at
zero and is tied toward zero. On record for them: the pedal changes a struck note's own partials by up to 9 dB over
2-4 s on Pianoteq; the soft pedal darkens partials 7-16 by 1.6-2.3 dB on MAESTRO; a re-strike changes the
fundamental by up to 5 dB with the phase it meets (`docs/interactions.md` 2-3). The soft-pedal exponent per block
goes: it reads 1 in three blocks and 22-66 in five (`docs/amplitude_model.md` 2). The linear form is a start and
not a claim: a half pedal is not linear (`docs/interactions.md` 1, read), and what it does to a struck note's
partials over time is not measured (its section 5).
- What this cannot hold: the ring of strings that were not struck. They have no modes in the model, so the pedal's
  effect later in a note is reachable only through the struck key's own modes. That is section 8's.

**The start.** For each key and partial, a slowly varying complex envelope around the partial's frequency, zero
after its length. It multiplies the strike's amplitude for that partial, so its size and phase come from the strike
and need nothing fitted to the recording. Because its size against the partial grew with velocity in six keys, each
shape gets a second one scaled by the velocity; the second stays only as far as it repeats on left-out pieces.
Above 2 kHz two shapes may be too few, since the waveform there changes with velocity until nothing is shared 25
units apart (section 2); if so the start is tied along velocity as the pattern is.
- How it is fitted (run, `scratch/start_forms/log.txt`, local; the first 40 ms of 5,098 strikes held out by piece).
  Plain least squares is led by the loud strikes: the growth with velocity that the training strikes pick removes
  -35 % on the left-out piece, against 25.7 % at the best one. So each strike is weighted by its predicted error
  variance, as the likelihood weights it, and the second shape's size is chosen on pieces left out inside the
  training set. The per-partial form also needs strong smoothing: on amplitudes solved from the recording it removes
  31.9 % under a heavy ridge and makes the left-over about 60 times larger without one. The smoothing is set the
  same way.
- Not tested: this form on amplitudes that come from the MIDI. On another strike's amplitudes it removes 18.5 %, and
  with every partial's phase random it adds 51 %, so it lands only where the pattern's phases are right.
- Length: open. At least a few hundred ms on the evidence, with a fade long enough not to click (the version cut at
  +80 ms clicked; the one to +600 ms with a 150 ms fade did not). The runs above cover the first 40 ms only.
- This is the first piece of "a key's inner workings" taken from the music. The inner modes of a partial are not
  (section 11).

**The upper partials.** Inside the bank the partials stay where rung G's tunings put them. Above the bank's cut each
key's series is continued, with one decaying mode per partial, as far as the key's strikes stand clear of the
recording's floor; their amplitudes are learned as any other group's. Where the frequencies above the cut come from
is open. Whether the frequencies inside the bank are right above about partial 8 is not known either, and no reading
on record can tell (5e, below). Two candidates, neither tested: the scaffold's own partials below the bank's
-54 dBFS cut, read from Pianoteq's isolated strikes, where the reading is good to half a cent, and carried up with
the key's learned tuning; and tuning steps in the likelihood, which holds every sounding key at once.

5e, run (`runs/two_stage/upper_known/log.txt`; 18 keys, the four pieces' 3,774 strikes; the reading is the spectrum
30-230 ms after each of a key's strikes, averaged, then the peak within 40 cents of each model partial and the key's
series tracked up the spectrum; `scratch/start_forms/top_log.txt` read it on the recordings first):

| median offset by partial number | 1-8 | 9-16 | 17-24 | 25 up |
|---|---|---|---|---|
| Pianoteq's isolated strikes against Pianoteq's bank | 0.5 c | 0.3 c | 0.4 c | 0.4 c |
| Pianoteq's renders of the four pieces against the same bank | 1.0 c | 9.9 c | 21.6 c | 21.2 c |
| the recordings against rung G's modes | 0.9 c | 6.2 c | 18.4 c | 25.9 c |

- The bank's centres are right on its own instrument and the reading works when no other key sounds. In music it
  cannot place a key's partials above about partial 8, on the known answer as on the recordings; the tracked series
  is at chance there too (0.31-0.33 of the spacing on Pianoteq's renders at partials 17 up; chance 0.25). The MIDI
  is the same in both, so other keys' partials are the likely cause (mine).
- So the 11-22 cents read on the recordings above 3 kHz are no evidence that the model's upper partials are
  misplaced, and none that they are right. The earlier spectral search has the same limit (7-18 cents on Pianoteq's
  renders above partial 16, `runs/two_stage/rungH/freq/log.txt`).
- The same holds for what `top_log.txt` read above the bank's top: 217 of 353 places up to 10.5 kHz hold a peak
  6 dB over the background, but whose peaks they are is not known; and a stiff-string law fitted inside the bank was
  judged against tracked peaks (0.08 of the spacing one or two partials up, n 8; at chance from three up, n 17; four
  keys), a yardstick that is itself 0.16 of the spacing off at partials 9-16 on the known answer.
- What stands: in keys 72-77, where the partials at 3-6 kHz are numbers 5-9 and read right (0.5-0.7 cents on both
  sources), the resynthesis is still 3.3 dB under the recording at its peaks (14 partials). Not read: whether that is
  the solve shrinking weak partials, the decays, the modes within a partial or other keys at the same place, and
  whether a player, which plays the learned power, is short as well. On the last: at 2-6 kHz the versions played
  with the table's powers stand 2.0-5.5 dB over the resynthesis (`runs/README.md`, `two_stage/capacity`), so the
  shortfall may be the solve's and not a player's. Partials above the cut do not address it.

## 4. How it is trained

**The objective stays the marginal likelihood** with the strikes' amplitudes integrated out (plan D18, D4). The
alternative, rendering from the MIDI and comparing spectra, trains exactly what the test does, and the project's
record is against it: spectral distances scored renders the owner told apart below two takes the owner could not, a mean
over a note lets the long part that varies inaudibly outweigh the short audible one, and frequencies learned through
a spectral loss came out detuned (`docs/pianoteq.md` 14, 11; `docs/likelihood.md` 16.1-16.2). It is not proposed.

The owner's worry applies to the likelihood too: the strikes are solved from the recording at every step, and the
bits can rise while the player stays the same. Three conditions make it the player's training:
1. **Every learned number is one the player plays**, or a per-piece number that only lines a recording up with the
   model (its gain, pitch and noise floor).
2. **Kappa does not take what the played parts should learn** (below; tested in 5d).
3. **The player's render of held-out MIDI is read at every checkpoint** (section 6), and heard at the end.

**Kappa: learned or fixed low, by a test.** The owner: "What if everything just goes to Kappa?" Two treatments, and
what each can do wrong (mine):
- *Learned*, as built. Where the model cannot hold the recording, kappa rises, the data's pull on every played
  number weakens, and the misfit is never played. Rung G's reads 1.0 in the median.
- *Fixed low*: log kappa -5.1 in every cell, as the capacity ladder, the attack passes and the level reading used.
  The solve is then made to explain the recording: what the resynthesis leaves of rung G's windows falls from
  -8.9 dB as fitted to -11.2 dB (`runs/README.md`, `two_stage/level`), and bits compare across checkpoints. What it
  costs: three of four solves there hit the 500-iteration cap, cold solves take a median 624 iterations, and
  unmodelled sound is explained with weak modes, which goes into the spread.

The last version's second treatment, a curve set from what the resynthesis leaves, is dropped: what is left depends
on the kappa the solve ran under, and read under the learned kappa such a curve starts where the learned one is, so
the two could hardly be told apart (the review of 2026-12-06).

Which one is used is decided by 5d, on a case where the right answer is known, not chosen here. Either way kappa's
value is stated with every reading.

**The strike's time** is solved per strike from its partials' phases, as rung H did, and kept between passes. It is
needed for learning what is locked to the strike (the pattern's phases, the start). The player plays at the MIDI's
time plus the mean of the solved lags for that key and velocity, which the solved times give for nothing (the other
agent puts it at about 3 ms across each range; not on file, so read again when the times are solved). For keys
where the phases give no time (from key 84 up, on record), the strike stays at the MIDI's time and counts only toward what does not need it (the
powers).

**The updates.** In closed form where there is one: the pattern (the mean of the solved amplitudes with the strikes
aligned in time), the spread (their second moment less the pattern), the start shapes (a joint least-squares fit over
all keys, as `runs/two_stage/attack_start/start_fit.py` does: six rounds, the last moving the fit by 0.1 point, 10 s
for 3,800 strikes; here with each strike weighted by its predicted error variance, section 3). Gradient steps for the
rest: tunings, decays, the path, the per-piece numbers. The path learned by gradient steps came out 10-17 dB short
on its known answer in 30 min (`docs/two_stage_plan_results.md`), so its refit is watched by its own reading.
- The posterior's second moment and the gradient's missing term are open as `docs/amplitude_model.md` 5b and 5c left
  them. The first sits under the plan's main quantity, the learned power, so 5c reads it: the level returned per
  key, with overlapping strikes planted. The second is carried over, not re-examined here.

**How much of a learned number is kept.** This is about how reliably a number is estimated, not about the pattern's
share of a strike's power (section 3). Each learned number is shrunk toward its start (the scaffold's value, or
zero for a shift) by how far it repeats on pieces it was not learned from, read by leaving pieces out inside the
training set. The start's waveforms were weighted that way after the unweighted set gave "a weird hiss on every
note" (the owner); with the weights the owner heard better attacks (`runs/README.md`, `two_stage/attack_start`).
This stands in for "a prior of learned width", which the amplitude
proposal named four times without a method and which collapses to zero width when fitted jointly with the values
(mine).
- The unit is the single learned number (for a pattern: one key's partial group at one velocity), not a group of
  keys or a register set by hand. Its estimate with each piece left out in turn gives its scatter across pieces,
  and the number is kept by the share of its distance from its start that this scatter does not explain: none of
  it where the scatter explains it all. This is the usual shrinkage of an estimate by its own standard error (the
  choice is mine).
- For the closed-form numbers this costs nothing extra: the sums are kept per piece. The numbers learned by gradient
  steps (tunings, decays, the path) have no such shortcut and keep rung G's treatment.
- The same left-out pieces set the three widths named in section 3: the tie along velocity, the start's second
  shape and its smoothing.

**The data.** Round 1 of MAESTRO 2018: 74 pieces, 18.9 h, one session by plan D1. Less one held-out piece it has
593,294 strikes, 4 keys under 20 strikes and 3 % of the (key, velocity) cells without a strike within 4 velocity
units (`docs/amplitude_model.md` 6). Those counts are for 73 pieces; with seven held out the training set is 67, not
recounted.
- Held out: seven pieces, fixed before any training and never trained on, picked for cover (sparse and dense, loud
  and quiet, with and without pedal, low and high). The piece held out so far stays held out
  (`scripts/stage2_loop.py`'s `MAESTRO_HELD`). The owner on checking three pieces on one: maybe fine for the linear
  table, "silly" with more freedom.
- Windows are drawn over all the training pieces, with the references built per window
  (`docs/amplitude_model.md` D9), so nothing waits for 2.8-5.4 h of references for the whole round.

**Speed and the stop.** From logged runs (the last version's 33-80 min a pass came from rung G's 134 iterations,
which are warm solves on four pieces seen many times; the review of 2026-12-06):
- Warm, kappa learned: rung H took 300 steps on segments of 20-30 s in 30 min, its 15.4 min of music seen about
  eight times (`runs/two_stage/rungH/log.txt`). At that rate the round's 1,131 min is about 4.5 h a pass.
- Cold, log kappa -5.1: 48 windows of 25 s took 549 s, a median 624 iterations
  (`runs/two_stage/attack_repeat/pass_log.txt`). At that rate a pass is about 8.6 h. Cold with kappa learned is not
  on record.
- The references come on top: 2.8-5.4 h for the round (`docs/amplitude_model.md` 6), and they change when the modes
  or the path move.

So one night is about one pass over the round, and in it every window is cold. What that night trains (mine): the
closed-form tables, refreshed from running sums every so many windows (incremental EM; known), so that later
windows are solved under what earlier ones taught; and one gradient step per window for the rest, about 2,700
against rung G's 150. Whether a night goes to the whole round once or to a part of it several times is decided by
5a's timing, which is taken on cold windows of pieces not seen before.

The stop. The readings of section 6 are taken every quarter of the round (4.7 h of music; the interval is mine).
The bits cannot see the parts being trained: 0.5 % of the held-out bits is about 0.03 bits per sample, and rung H's
means moved them by 0.0013. So the stop is read on the pattern's share over its floor alone, under one point between
two readings in a row; the bits are an alarm (a fall), not the stop. A checkpoint is saved at every reading.

## 5. Looked into first

Five short runs. Each is here because its result changes the build, not as a gate.

| | what | what it changes | time |
|---|---|---|---|
| a | One step timed on cold windows of pieces not seen before, with the start and the upper partials in the columns and references per window, the references timed apart; then with a path per key | the pass time, and with it whether a night goes to the whole round once or to a part several times; whether the path goes per key now (D10) | minutes |
| b | The strikes' times on an hour of music drawn over the round (a pass over all of it is a night): the cost, and the share of strikes that get a time, by key | which keys learn a pattern and a start, and which stay at the scaffold's | about half an hour at the cold rate (mine) |
| c | The loop on a planted case: the player renders a few pieces of MIDI with a planted pattern, spread, start and a 5 ms scatter of the times; from a wrong start the loop must return them, and return no spread where none was planted. Read as well: the pattern's share, whose right answer here is the planted ratio (its ceiling), and the level per key where planted strikes overlap | whether a flat result later means the data or the tool; what the share reads when the pattern is fully there | 30 min |
| d | Kappa learned against kappa fixed at log -5.1, three readings. (1) The solve's iterations and time on cold windows, each way. (2) A known answer with a real misfit: Pianoteq's renders of round-1 MIDI, the model given a wrong inner structure (as the second night's step 1b) and strike powers moved by 3 dB at the start; the loop run both ways. (3) On MAESTRO b's hour of music run each way | which treatment the training uses | minutes; 30 min each way; about half an hour each way |
| e | The reading of a key's upper partials (the spectrum after its strikes, averaged; section 3) on Pianoteq's renders of the same MIDI, where the bank is right. Run on 2026-12-06: the reading cannot place them in music above about partial 8 (section 3) | whether the model's upper partials are misplaced on MAESTRO or the reading cannot place them: the second, so nothing is moved on its evidence | CPU, under a minute; done |

c tests the tool only. It leaves out everything the model does not hold of the real piano, which is the hard part
and is what the training itself is for. The owner: most things have no known answer, and a run needs none.

d's rule. In (2) the planted powers are known, so the reading is how close each treatment brings them back, the
spread that comes back where none was planted (a low kappa can push misfit into the spread, which is played), and
the player's level by band against the render. In (3) there is no known answer; the readings are the ones kappa cannot
move: the pattern's share, the player's level by band, and what the resynthesis leaves at one common kappa, all on
held-out pieces. The treatment that returns the planted powers closer is used, unless it loses on (3) or (1) makes it
unaffordable. A tie goes to the fixed value, because bits then compare across checkpoints (mine). What d leaves out:
whether a planted misfit on Pianoteq behaves as the Yamaha's does; (3) is there for that, and an hour of music may be
too little to tell.

## 6. Seeing the training

Existing readings only, each on the held-out pieces, every quarter of the round (section 4).

| reading | what it shows | what it cannot see |
|---|---|---|
| bits per sample at one stated kappa, by region (attacks, between, pedal) | whether the model predicts the recording better | whether the player changed: rung G's rose with players heard as the same |
| the pattern's share: how much of the solved strikes' power the player's pattern accounts for, by register and band, each against its own floor with every partial's phase random (rung H's reading; the floor is 33-38 % in keys 72-83) and under the ceiling 5c gives | how much of a strike the MIDI predicts | anything outside the modes |
| what the resynthesis leaves of the recording, by band and by time since the strike (`left_look.py`, `under_look.py`) | whether the start and the upper partials close what they were added for | what is heard: small frequency errors in the ring read large |
| the player's level by band against the recording, per 5 s (the free-run alarm) | a player that is too loud, too bright or too dull | everything finer than level |
| the lag-0 tap's share of the path, by register | whether the path sharpens once the times are solved | - |

At every reading the player renders fixed passages of the held-out pieces and `samples/demo.mid`, which has no
recording. They are kept, not sent: the ear ranks a finished player.

## 7. How it is judged

One blind set when the training has stopped.
- Four 20 s passages of held-out pieces (sparse, dense, loud, pedalled), each as the recording, today's player
  (rung G's) and the new player in its two forms (A: fixed, no draw; B: the measured spread drawn; section 3),
  under shuffled letters. Two stretches of `samples/demo.mid` as today's player and the two new ones.
- One gain per passage; the recording's floor under both players; the files checked by band, by time around the
  strikes and at their ends before they go out (`hiss_look.py`, `click_look.py`).
- With the set goes one reading of change, not of quality: the new player's level minus today's, by band.

| the owner hears | then |
|---|---|
| the new player above today's | section 8 |
| no difference, and the reading of change is large | these parts are not what the ear misses; the pattern's share and the left-over readings say which part did not come out |
| no difference, and the reading of change is small | the training did not move the player; the stop came too early or the shrinkage ate it |
| the new player worse | the alarm's bands say where |

No upper-bound sets by default (the owner, 2026-12-06).

## 8. After the first player: context

Changed on 2026-12-06. The owner: "I think we should include other keys, no? Otherwise what are we really doing? It won't hurt either, if done right." So the other
keys go into the first training, in the form `docs/night_spec.md` 3 gives, and are no longer left for after the
first player. What stays of this section is the reading below, for whatever the first player still gets wrong.

Not designed here. When the first player has been heard, what it gets wrong is read on the held-out pieces by MIDI
context (plan D25: the residual against the predicted variance for re-strikes, the pedal, after a release; the bits
by region), and the next part is proposed from that.

What is known to be missing by then, with its physical reason (`docs/interactions.md` 1):
- **Strings that were not struck**: under the pedal, and held keys. They ring at their own partials and have no
  modes in the model. On Pianoteq one open key rings 30-37 dB under the struck note, on its own modes.
- **Keys struck together** and what one key's ring does to another's strike, in the owner's meaning of the
  interaction.

The form is to be wide, per key and key pair with shrinkage, not three designed parts: "go wide and then see what
the gradient rewards, instead of trying to design one right path a priori" (the owner). The amplitude proposal's
part A (a ringing key changing another key's strike) is not carried over unless its physical effect is named.

The risk in waiting: on the dense passage the per-strike differences from the table were heard, and they may be
context. If the first player is not above today's on dense passages only, this section comes first.

## 9. Order and cost

| step | what | time |
|---|---|---|
| 0 | the held-out list; section 5's a, b, c, d (e is run) | minutes; about half an hour; 30 min; about two hours |
| 1 | the build: the pattern and spread per velocity with the context shifts, the start, the partials above the cut once their frequencies have a source (section 3), kappa as 5d decides, references per window, the tables refreshed within a pass | - |
| 2 | the training on round 1, to its stop | about one pass a night: 4.5 h warm to 8.6 h cold, before the references (section 4) |
| 3 | the readings, the renders, the blind set | about 20 min (guess) |
| 4 | section 8, proposed from step 3 | - |

One GPU job at a time. The strike times that step 2's pass finds are kept.

For the first night the order, the checks and the cost are `docs/night_spec.md`'s (its sections 4-5): one pass
with closed-form updates and no gradient steps, the other keys included.

## 10. The owner's five questions

1. **Can the parameters hold the sound?** Not known for a player. With the recording's help the model plus starts
   was "kinda good" on one passage. Known to be outside the parameters: unstruck strings, the inner modes if
   Pianoteq's are wrong for this piano, anything between the partials.
2. **Is the data reachable?** For a key's own strike, yes on the counts: 593,294 strikes, 3 % of cells empty. Thin:
   4 keys, and whatever the low and top keys' times turn out to be (5b).
3. **Can it be optimised?** The strike's parts have closed-form updates. The path and the decays do not, and the
   path has learned slowly. Whether kappa stays in the fit is 5d's.
4. **Can training be seen?** Section 6, with what each reading cannot see. The pattern's share is the one tied to
   what the player plays.
5. **Pianoteq's role.** The start of every per-key number, and a place to test a tool (5c). No gate on Pianoteq
   before MAESTRO: its attack is the scaffold's own and its times are found there, so a pass says little about the
   Yamaha.

## 11. Kept from Pianoteq, and left out

Kept, each with its reason (the owner: "If you cannot learn something from the music, you keep it from pianoteq"):
- **The modes within a partial** (their splits and decay rates): the music has not taught them; the unison form
  failed at 3 of 4 keys (`docs/state.md` 3). A fallback, not a prohibition; the start is the first step into it.
- **A thin key's numbers**: they stay near the scaffold's through the shrinkage, until the music reaches them.

No longer kept:
- **The attack waveform.** With a free shift per strike it removes 3.9 % of what is left at the strikes against 3.3 %
  by chance, and sits 13-21 dB under the recording in the first 10 ms (run). The start takes its place.
- **Each partial's phase at the strike.** Kept so far because the times scatter; with the times solved it is the
  pattern's where one is learned. Where none is, Pianoteq's stays in form A (section 3): the music has not taught it
  there.

Left out:
- Other keys were listed here; they are in the first training since 2026-12-06 (`docs/night_spec.md` 3).
- **A knock per key.** For strikes alone the starts remove 6 % of what lies between the partials; a knock that
  repeats per key is not seen (run).
- **The path's form** beyond D10, the damper and release laws, the pedal noises.
- **Real time.** The aim keeps it (`docs/state.md` 1). Today 9,142 modes cost 91 us per sample against the 42 us
  there are at 24 kHz, and a 3 s response per key cannot run as fitted (`docs/amplitude_model.md` 9). The owner
  (2026-12-06): "Not quite real time is fine for now, let's focus on getting it right"; the player's real-time
  form is its own plan.
- **Rounds 2 and 3, other years**: other sessions, after round 1 (plan D1).

## 12. How this differs from what was tried

| tried | what it was | how this differs | is the difference why it fell short? |
|---|---|---|---|
| rung G | powers per key and velocity bin, decays and tunings, four pieces, 16 min | the pattern, the start, the upper partials, the context shifts; round 1; kappa's treatment tested | not known. Its powers moved 0.6 dB in the median, which may simply be inaudible |
| rung H | a mean strike per key, partial and velocity bin, times from the phases, four pieces, 30 min | the level kept by construction; 593,294 strikes against 5,199; a value per velocity; trained to its stop | partly known: 43 of its keys had under 20 strikes. Why it came out loud is not settled on record, so that keeping the level by construction cures it is not shown. That its small share (10 % against 6 %) was the data and not the coordinates is not known |
| the starts of 2026-12-05 | a waveform per key on what the resynthesis leaves, each size fitted to the recording | the size comes from the strike's amplitude; per partial; in the player | partly tested since (`scratch/start_forms/log.txt`, local; 5,098 strikes held out by piece, the first 40 ms; a size fitted per strike removes 36.4 %). One waveform per key with its size from key and velocity removes 25.7 % at an exponent picked on the left-out piece (20.4 % with no velocity; -35 % at the exponent the training strikes pick). The per-partial form on amplitudes solved from the recording removes 31.9 % under a strong ridge and makes things far worse without one. Not tested: the per-partial form on amplitudes from the MIDI (on another strike's amplitudes: 18.5 %), and anything after +40 ms |
| the rows | the coupling as a random draw | off; the coupling waits for section 8, in the prediction | they cost bits held out and their draws sounded bad (run) |
| the amplitude proposal | the strike's second moment and three pair terms on a base assumed good | the base's missing parts first, one player judged on held-out pieces | its premise was heard not to hold |

What the earlier builds wasted and what the data cannot hold are separate here: four pieces and 30 minutes are the
builds'. Whether a strike's pattern is predictable from the MIDI in these coordinates is the data's question, and
this training is the first that can answer it.

## 13. Decisions

| | choice | basis |
|---|---|---|
| D1 | the plan's test is the player's render of held-out pieces and of MIDI without a recording, ranked blind | the owner (2026-12-06) |
| D2 | round 1 of 2018 is the training set; seven pieces held out, fixed first, picked for cover by the agent | plan D1; the owner ("silly" with more freedom; which pieces: "doesn't matter"); the count is the plan's tenth |
| D3 | a strike is a repeated pattern plus a spread, per key, partial group and velocity, at the learned sounding energy; the pattern played for the share of the power it holds, the rest as Pianoteq's pattern with no draw (form A: exactly the learned power at every strike) or as a draw of the measured spread (form B: the learned power on average), both rendered and both heard; a value per velocity tied by a local fit | `docs/amplitude_model.md` D5; the owner ("individual velocities"); the two forms are the review's of 2026-12-06 (they differ in what the ear is to decide); the ear decides between them |
| D4 | the strike's own context as shifts linear in the sustain pedal, the soft pedal and the key's remaining level, from zero | the owner (the pedal context); the linear form is mine and a start only: a half pedal is not linear on record |
| D5 | a start per key and partial, multiplying the strike's amplitude; a second shape for its growth with velocity; fitted with each strike weighted by its predicted error variance; the second shape's size and the smoothing set on left-out pieces; length open | run (sections 2, 3); the owner ("If it's really learnable"); the form and the weighting are mine |
| D6 | the bank's partials stay where rung G put them; the series continued above the cut, the source of its frequencies open (two candidates in section 3, neither tested) | run: 5e shows that no reading on record places a key's partials in music above about partial 8, so neither the bank's upper partials nor a law above the cut has evidence for or against; plan Q1 |
| D7 | the objective stays the marginal likelihood; kappa learned or fixed at log -5.1, by 5d's test | plan D18; the project's record on spectral losses (section 4); the owner ("What if everything just goes to Kappa?"; "a thing to interrogate and test, not a vibes decision") |
| D8 | each strike's time solved from its partials' phases for learning; the player plays the MIDI's plus the mean solved lag by key and velocity | run (0.1 % at the MIDI's times); rung H; the lag is the other agent's point 20 |
| D9 | closed-form updates for the strike's parts, refreshed within a pass; shrinkage per learned number by its scatter across left-out pieces, no hand-set groups | `docs/amplitude_model.md` 6; the start's weights (run); the unit and the refresh are mine |
| D10 | the path refitted at the solved times; per key in this training only if a step with 88 responses costs under twice a step with 8 | the owner's default is per key (`docs/state.md` 2); the threshold is mine |
| D11 | other keys are in the first training, in the form `docs/night_spec.md` 3 gives | the owner (2026-12-06): "I think we should include other keys, no? Otherwise what are we really doing? It won't hurt either, if done right." Before that this plan left them until the first player had been heard |
| D12 | the rows and Pianoteq's attack waveform are off | run (sections 3, 11) |
| D13 | Pianoteq is the start and a place to test tools, not a gate | the owner (known answers) |
| D14 | the training stops on the pattern's share over its floor (under one point between two readings in a row, read every quarter of the round); the bits are an alarm only; one night is about one pass | the owner (a training runs "until we see something happening"); the review of 2026-12-06 (the bits' threshold was about 25 times what rung H's means moved them); the threshold and the interval are mine |
| D15 | real time is not a constraint for now; its form is left to its own plan | the owner (2026-12-06): "Not quite real time is fine for now, let's focus on getting it right" |

## 14. Settled by the owner

Two questions about the order of the work stood here. Both were answered on 2026-12-06.

**When the other keys come in.** The plan left them until the first player had been heard; the other way was to
train them together with the strike's parts. The owner: "I think we should include other keys, no? Otherwise what are we really doing? It won't hurt either, if done right."
So they are trained together, and the first listening set judges both batches of parts at once. The form is
`docs/night_spec.md` 3. On record for it (the review of 2026-12-06): the strikes from the table and the strikes
solved from the recording were "very close to each other" on the sparse passage and told apart on the dense one,
so the dense passage's difference may be context.

**Real time.** The aim is a real-time synthesizer, and today's model costs 91 us per sample against the 42 us
there are. The owner: "Not quite real time is fine for now, let's focus on getting it right". The aim keeps real time; the
work until further word is on the sound, and the real-time form is a later plan.

Settled since the first draft (the owner, 2026-12-06): which pieces are held out "doesn't matter"; kappa's
treatment is "a thing to interrogate and test, not a vibes decision" (5d). The objective and what to play where the
pattern is weak were listed here as questions and are not: the first is decided in section 4 on the record, the
second by the ear on two renders of the same model (section 7).
