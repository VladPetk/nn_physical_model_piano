# A piano from its music: the plan (2026-12-01, second version; proposed, not agreed)

The first version (three gates, nothing built) was reviewed and run the same day. Its first runs were then read
wrongly: four limits of how I had built the fit were reported as limits of the approach or of the data, and the
owner caught all four (section 7). This version keeps what the runs showed, puts the structure that physics already
gives into the fit, and says what is still open. Labels as elsewhere: read (from a doc or log of this repository),
run (measured, with where), mine (my reasoning, untested), the owner's (quoted).

Code: `scripts/grown_stats.py` (the fit of the first runs), `tests/test_grown_stats.py`. Runs: `runs/grown/stats/`
(one folder per source; `lab/` the lab readings and the checks from the MIDI, each script beside its output). The
version before this one: `scratch/from_music_review/from_music_v1_after_runs.md` (local).

**In one paragraph.** We want a real-time piano with a real instrument's content and the interactions between its
strings. Only recordings of music hold both, and no note in music stands alone, so nothing is cut out of the music
and no strike is chosen for being clean. In a narrow band around one partial, the energy of the music is on average
the sum of what each sounding note puts there, and so are its products at two moments (fact 1). The MIDI says which
notes sound, since when, how hard, and what the pedals do. So every moment of the music is an equation, and one fit
over all of it gives each key's partials. The first runs did this with free tables and showed that the energy over
time comes out right (fact 3). What does not come out of free tables is the structure inside a partial: two or
three strings, two directions of vibration each, coupled at the bridge. That structure is known physics, with a
handful of numbers per key, and it is what this version fits, together with the pedal and held keys as continuous
inputs and the hall as a linear rule on energy. Everything is tried on Pianoteq, where the answer is known, before
MAESTRO.

## 1. The aim, and what is ruled out

- **The aim** (read, `README.md`, the reset of 2026-11-11): a real-time player from MIDI, a few ms of lag, a
  laptop's CPU, that sounds like a real piano over the whole playing range. Realism, not a match to one recording.
- **Not Pianoteq-like.** The owner: "Pianoteq doesn't actually sound like real piano. I mean, it's very good, but
  it's not insane."
- **Not a sum of independent notes.** The owner: sampling single notes "removes all the life from the sound - all
  the interactions"; that would be "can we imitate a circa 2008 sampled VST".
- **No isolated notes from music, in any form.** The owner: "Trying to identify 'clean' passages for isolation is
  not gonna work." And after the first runs leaned on strikes that sound long and nearly alone: "that's the isolated
  notes idea I've warned about." That covers selection by a rule and selection by a weight that only clean strikes
  can feed.
- **Use what is known.** The owner: "We know how many strings each key has and what to do. And then we have to fit."
- **The owner's ear does not diagnose.** It ranks finished versions blind (read, `likelihood.md` 15).

## 2. What is established

### 2.1 About the data and the statistics

1. **Different strikes meet with a random phase** (run, `lab/midi_checks.txt`, the MIDI of 2018's 93 pieces). Keys
   that share a partial and are struck within 50 ms (20 132 to 121 392 pairs per interval) are 16-21 ms apart (sd);
   the coherence of their cross term is 0.00-0.07 above 80 Hz and 0.09 below. So, on average over strikes, a
   band's energy is the sum of the notes' energies, and its products at two moments are the sum of the notes'
   products. A single meeting is far from that average: a chord against its notes summed differs by up to 14 dB in
   a shared band (run, `lab/lab_super2.txt`). The average needs many strikes, which the music has.
2. **There are plenty of long notes** (run, `lab/long_counts.txt`, 873 158 strikes, 27.5 h):

   | notes that sound for | all | pedal up | per key, median (keys 36-84) |
   |---|---|---|---|
   | 1 s or more | 193 971 | 34 542 | 1645 (3724) |
   | 2 s or more | 74 703 | 12 424 | 668 (1427) |
   | 3 s or more | 37 030 | 5 051 | 358 (670) |
   | 5 s or more | 15 230 | 1 394 | 175 (254) |

   Loud strikes are the real gap: 8225 at velocity 100 or more, 392 at 110 or more (about 2 per key).
3. **The energy fit recovers a known answer and Pianoteq's isolated notes** (run). The fit: per band (12 Hz to each
   side of a partial), every moment of the music a row, the Itakura-Saito divergence (the right one for a sum of
   parts with random phases), free tables per key, partial, velocity, pedal state and time since the strike.
   - The six pieces of the 12 test excerpts rebuilt as a sum of isolated takes, so the answer is exact
     (`sum/energy_six.txt`): median error 0.61 dB over 1376 cells, 0.28 where a cell has 100 strikes or more. All
     93 pieces rebuilt the same way, four bands: 0.33 dB over 912 cells, 0.23 with 100 or more. Two takes of one
     note differ by 0.3-0.7 dB.
   - Pianoteq's own render of the 93 pieces, ten bands from 55 to 1050 Hz, 45 key-partials, each against takes with
     the same pedal (`pianoteq/energy_all_*.txt`, `lab/energy_pianoteq_all_summary.txt`): pedal up 0.95 dB, 0.31
     with 300 strikes or more; pedal down 1.23, 0.62; soft pedal 1.26, 0.65. About 2 minutes of CPU per band.
   - The fit as built split each key's strikes into 5 velocities x 2 pedal states x the soft pedal, with nothing tying
     the cells together. A median cell of long unpedalled notes held 3 strikes; the same key pooled over velocity
     holds 40 (`lab/long_counts.txt`). The thin cells were made by the build, not by the music.

### 2.2 About the piano (all on Pianoteq)

4. **The open strings change a struck note's own partials, in both directions** (run, `lab/lab_pedal.txt`; one note
   at velocity 80, pedal down against key held, 5 keys, 3 paired random states). For example key 40, partial 1:
   +0.4, +1.5, +5.5, +9.1 dB at 0.1-0.5, 0.5-1, 1-2, 2-4 s; key 48, partial 5: -1.2, -5.1, -5.6, +5.3. With
   Pianoteq's Sympathetic Resonance (parameter 45) at 0 the pedal changes nothing (within 0.3 dB over 2 s, 0.5 at
   most). An open string answers the strike that drives it with a fixed phase, so the struck string and the open
   ones are one coupled system: the interaction is not a sound added on top.
5. **That interaction shows in tables fitted from music** (run, `inter/inter_all.txt`; 93 pieces). The pedal-down
   table minus the pedal-up table of the same fit, against the pedal take minus the plain take: slope 0.46 (r 0.55),
   the sign right in 88 % of the cells where the lab reads 2 dB or more; from the same music rendered with parameter
   45 at 0, slope 0.01 (r 0.04), 51 %. About half the lab's size. The fit counted a strike as pedalled from a pedal
   value of 64 a quarter of a second after it; the pedal is graded, it often goes down just after the strike, and
   without it other keys are often held. That is the build, not the music (section 7).
6. **A key's partial is a few close modes.** The grown banks from isolated notes hold a median of 4 modes per partial
   (read, `grown_synth.md` 15.2). The engine's coupled unison core already describes why: per key N strings (1 from
   A0 to E1, 2 from F1 to A#2, 3 above: `pianonn/physics.py`, `pianonn/coupled.py`), two polarisations each,
   coupled at the bridge, so 2, 4 or 6 modes per partial (read, `physics_revamp.md` 1; Weinreich 1977, known). How
   Pianoteq strings its keys is not known; the banks' counts are compatible with this (mine).
7. **The structure inside a partial matters on single notes**: without growth to several modes per partial the
   free-running notes read 10-24 dB by the envelope reading on C4 and C6, with it 6-7 dB (read, `grown_synth.md`
   9). It also carries the beating and the two-stage decay.
8. **A fixed hall colours every partial on its own** (run, `lab/hall_colour.txt`): at +3 dB of direct sound over
   reverberant a partial's level through a noise tail of T60 2 s differs from dry by 4.5 dB (sd), two modes 1 Hz
   apart by 2.5 dB in the median. A recording's answer is the piano as heard at the microphone.

### 2.3 What the first runs did not get, and why

9. **The modes inside a partial, from free tables searched blind.** The lag products (the band signal at two moments,
   multiplied) were pooled over strikes, each weighted by how little else the fit expects in its band, and searched
   for modes on the strikes that sound 3 s. The plain takes leave -23.7 dB on the music's modes against -41.6 on the
   bank's; on the exact-answer passages -29.9 against -45.4 (run, `pianoteq/lag_all_*.txt`, `sum/lag_all_*.txt`).
   That search could only be fed by long, nearly alone strikes: in effect 9 to 52 per half of the data. It was the
   isolated-note idea under a weight (the owner).
10. **The same with the strings' count given and every strike's table** (run, `lab/nls_modes.txt`; 4 bands, 8
    key-partials, partials 1-2, pedal up). 2 modes per string, fitted by least squares to the lag table pooled from
    all strikes over 0.1-3 s, each partial on its own:

    | music | the plain takes leave on the modes found (dB, median) | on the bank's |
    |---|---|---|
    | the exact answer (sum of takes) | -29.8 (blind search on the same table: -24.1) | -45.4 |
    | Pianoteq's render | -29.9 (-27.7) | -45.4 |

    Better by 2-6 dB, still 15 dB short, and 0 of 8 within 3 dB. The bank's modes were fitted to these very takes,
    so -45 is a fit, not a fair yardstick; a 6-mode search on the takes themselves leaves -43.3 for key 57's first
    partial (run, `pianoteq/lag_all_57.txt`). What was not imposed: anything shared between a key's partials (the
    strings' mistuning in cents is the same for all of them, the bridge's coupling changes smoothly with frequency)
    or between velocities. Each partial had 12 free numbers.
11. **How one strike differs from the next**: a free table gives only the average. Nothing in the first runs modelled
    the spread.
12. **The hall**: with the hidden hall, the tables came out about 1 dB worse and 1 dB high, the T60 roughly right
    (6 of 10 bands within 15 %), its level not (run, `wet/energy_six.txt`). I tied a note's tail to its level at the
    damper's fall; what a note leaves in a hall is its past energy fading at the hall's rate (section 7).

## 3. The approach

### 3.1 What is fitted

One model of the instrument whose numbers are few, shared, and physical (mine; the engine has the form):
- **per key, the unison**: the strings' mistuning (cents, N - 1 numbers), how their two polarisations lose energy
  (a few numbers that vary smoothly with frequency), the bridge's coupling (a smooth law in frequency). These set
  the modes of every partial of the key: their frequencies and decays, and how a strike's energy is shared among
  them;
- **per key and partial, the strike**: its energy, as a smooth law in velocity (the music fixes it from all
  strikes; the loud end has few, fact 2);
- **the dampers**: a rate per key, and the pedal's position as a continuous damping, from the MIDI;
- **the open strings**: every string whose damper is up (the pedal, held keys, the keys still sounding) is part of
  the coupled system through the bridge, with the same coupling law. Which strings are open is known at every
  moment from the MIDI; nothing is put into classes;
- **the hall**: per band a decay and a level; what it adds is the direct sound's past energy through that decay,
  which is linear in the rest;
- **the attack**: per key and velocity the energy by band over the first 100 ms (section 5, step 5).

### 3.2 What it is fitted to

Per band around a partial, two quantities that add over strikes (fact 1): the energy over time, and the products at
two moments up to a few seconds apart. The model predicts both for every strike from its key, velocity, the pedal and
the open strings; the MIDI gives the mixture; every moment of the music enters with the weight its scatter gives
it. No strike is chosen, and no table is free per cell. A strike buried under others still carries what it carries,
and it carries it into numbers shared with every other strike of its key.

### 3.3 Why this could get what free tables did not (mine, untested)

- A partial's 6 modes searched freely are 12 numbers per partial, and the weak ones are pinned only by strikes where
  little else sounds. The unison model has a few numbers per key, shared by all its partials, all velocities and all
  pedal states. Every strike of the key then informs the same few numbers.
- The products at two moments keep the modes' frequencies even when the strings' relative phase varies from strike
  to strike, as it does in Pianoteq; the energy alone keeps only the decays.
- The open strings in the same coupled system give the pedal's signed effect (fact 4) without a category.

### 3.4 What it does not give

- One particular strike: the model gives each strike's expected sound, and a strike-to-strike spread only as far as
  it is modelled (a variance of the strike's amounts, fitted like the rest; not built).
- The attack's waveform and the partials' phases at the strike (a label off by a few ms turns them at random).

## 4. Rules (each cost a wrong step before)

1. **No isolated notes, no clean strikes, by rule or by weight.**
2. **Before calling something a failure of the approach**, separate what the data cannot hold from what my
   parametrisation or estimator wasted, and count before saying "too rare" (section 7).
3. **A gate contains the hard part** and says what it leaves out.
4. **The known answer has been through what the music has been through**: the same pedals, the same hall.
5. **A control must not share the treatment**: the first interaction reading compared fitted tables with takes that
   carry the resonance, and its "control" read 0.34 instead of 0 (`inter/inter_all.txt`).
6. **Criteria are set before the run; a failed one is reported with its numbers and its threshold is not moved.**
7. **No new quality measures.** The envelope reading cannot tell an average from a note (an average of takes reads
   closer to each take than another take does), so it can fail a body, not pass one.
8. **The ear ranks finished players only.**

## 5. The plan

Each step only after the one before. Each says what would stop the route.

**Step 1: the unison model fitted to a key's partials, on the exact answer.** The 93 pieces rebuilt as a sum of
isolated takes (built: `grown_stats.py synth`). For a few keys across the keyboard (among them the octave chain 33,
45, 57, struck together often: fact 1's file): partials 1-8, the energy and the products at two moments from all
strikes, the unison model's numbers shared by all partials and velocities.
- Read: what the takes leave on the modes the model gives, against what a search with the same number of modes on
  the takes themselves leaves (-43 dB for key 57's first partial with 6; the bank's -45 is fitted to the takes and
  is not the yardstick).
- Criterion (set now): within 6 dB of the takes' own search in the median over the partials tried, and better than
  fact 10's -30 dB by 6 dB or more. Not judged: the numbers themselves (mistuning and coupling can trade).
- Left out: Pianoteq's own strike-to-strike variation, the pedal, the hall. Not the hard part for this question
  (whether shared structure pins the modes from all strikes), which the exact answer contains in full: every strike
  buried as in the music.
- Stops the route if it fails: then the structure inside a partial does not come out of music even with the physics
  given, and a player from music has only fact 3's energies.

**Step 2: the same on Pianoteq's render.** The same keys and criterion, with Pianoteq's variation from strike to
strike. Then the spread of the strike's amounts, as a fitted variance.

**Step 3: the open strings.** The pedal's position, held keys and sounding keys as the set of open strings at each
moment, coupled through the bridge (3.1). Criterion: the fitted model played in the lab situation of fact 4 gives
that signature with a slope of 0.7-1.3; from the music rendered with the resonance at 0, under 0.15.

**Step 4: the hall.** On the music through the hidden hall (built: sources `wet`, `wet_off`), the hall's two numbers
per band with the linear rule, and note-ons scattered by 6 ms. Criteria: step 1's reading within 3 dB of the dry
result, against the takes through the same hall; T60 within 15 %; the level within 2 dB; step 3's signature holds.
The hall's response changes over half a hertz, which is the scale of the unisons' mistuning (fact 8): this step is
where that is tested.

**Step 5: the attack.** The energy fit in wide bands (a third of an octave) and 5 ms steps over the first 100 ms.
Criterion: the band levels in 5 ms frames (`scripts/error_fine.py`) within what two takes differ by plus 1 dB, the
reading first checked on a known change on single notes. If it fails the attack stays open.

**Step 6: the player and the page.** Offline: the unison model per key with the fitted numbers, the attack, the
hall. The page: Pianoteq through the hall as the reference; under letters the player from music, the same with the
open strings cut off, notes built from isolated takes. The owner ranks it. This is the first point at which the
route is heard.

**Step 7: frequencies not given**, then **MAESTRO** (2018, left channel), where three things stand in for a known
answer: every number agrees between two halves of the pieces; the same pipeline on Pianoteq's render of the same
MIDI through step 4's hall behaves as it did; the second page, the recording as the reference, the player and the
existing engine under letters.

## 6. What is not verified, and what is not decided

**Not verified:**
- that a few shared numbers per key pin the structure inside a partial from music (step 1). The only test so far
  imposed the strings' count and nothing shared (fact 10);
- that the gap between the music's modes and the takes' own matters for how a note sounds. A take refitted on the
  blind search's modes differs from itself by 1.4 dB by the envelope reading, where two takes differ by 1.5 (run,
  `lab/env_by_support.txt`); rule 7 says that reading cannot settle it;
- that Pianoteq strings its keys as the engine does (fact 6);
- that the open strings as a coupled system give the pedal's whole effect (step 3; fact 5 is the cruder fit);
- that the hall's fine structure in frequency does not mix with the unisons' (step 4);
- that the velocity law holds at the loud end, where the music has about 2 strikes per key above velocity 110: the
  engine fitted there before sounded odd (read, the reset of 2026-11-11);
- that the model's expected note, with a fitted spread, sounds like a piano (step 6);
- everything on a real piano.

**Not decided:** the unison model's exact numbers (the engine's coupled core is the start); how far apart in time
the products are taken; the bands' width where many keys share one; how the spread of the strike is modelled.

## 7. What went wrong in reading the first runs

The first runs were reported to the owner as four failures. All four were my build (the owner's corrections, and the
counts afterwards):
- **"The weak modes need strikes that are long and nearly alone"**: that is the isolated-note idea. The search was
  blind and had 12 free numbers per partial; the physics that fixes most of them was left out (facts 6, 10).
- **"Two pedal categories blur the interaction"**: the categories were mine; the MIDI gives the pedal's position and
  the held keys at every moment.
- **"The model of what a note leaves in the room was too simple"**: it was wrong, and the right rule is linear.
- **"Notes later than 2 s and long unpedalled notes are too rare"**: 74 703 notes sound 2 s or more. Free cells cut
  them to 3 per cell (fact 3).
One more I had already corrected: the interaction first read as a slope of 1.05 against 0.10 on six pieces; on 93,
with a control that does not share the resonance, it is 0.46 against 0.01 (rule 5).

## 8. What exists to build on

- `scripts/grown_stats.py`: `synth` (the music as a sum of isolated takes), `energy` (the fit with free tables, any
  source), `render` (Pianoteq with a parameter changed), `inter` (the pedal's signature), `lag` (products at two
  moments by passes, and the blind search). Sources: `pianoteq`, `off` (resonance at 0), `sum` (exact answer),
  `wet` and `wet_off` (through the hidden hall, note-ons scattered). Band signals are cached per source.
- `pianonn/coupled.py`, `pianonn/physics.py`: the engine's coupled unison core (strings per key, polarisations,
  bridge coupling, normal modes), the start for 3.1.
- Data: `data/pianoteq/steinway_d_dry` (isolated takes: plain, pedal, soft pedal, long), the 93 pieces through
  Pianoteq as they are and with the resonance at 0 (`runs/grown/stats/render_off/`), `data/maestro24k`.
- The banks (`runs/grown/step3/bank_n54`): partial frequencies for now, and the comparison for the modes.

## 9. Steps 1-4 as run (the night of 2026-12-02; the owner away, "slowly and thoroughly")

Labels as above. Code: `scripts/grown_unison.py` (bands, the unison model, step 1), `scripts/grown_lagfit.py` (the
lag tables by least squares), `tests/test_grown_unison.py`; `scripts/grown_stats.py` extended (partial centres on the
slow modes, partials up to 8, the lag passes' weight). Runs: `runs/grown/stats/unison/` (step 1's logs and fits),
`runs/grown/stats/<source>/lagfit_*.npz` (the tables), `runs/grown/stats/lab/` (checks). Sources: `sum8` (the exact
answer drawn afresh, seed 0, every piece in order: its own cache), `pianoteq`, `off` (resonance at 0), `wet` (through
the hidden hall, note-ons scattered).

### 9.1 What changed before the runs (two adversary reviews)

- **The criterion of step 1 (5) was redesigned before any number came in.** An adversary review of the draft found
  the absolute bar ("better than -30 dB by 6 dB") impossible for some partials whatever the method, and the 6 dB gap
  too loose. As run (mine, set before the run, `grown_unison.py` `cmd_step1`): each fit's modes are read by what the
  isolated takes leave on them (free amplitudes per take), median over partials 1-8.
  - **Gate A (the form, takes only):** the unison form fitted to the takes' own tables leaves within 3 dB of the
    better of two free searches with as many modes (2N per partial). Of the forms that pass, the one with the fewest
    numbers is taken; if none passes, the closest.
  - **Gate B (music):** that form fitted to the music's tables leaves within 3 dB of it fitted to the takes, and
    less than free 2N modes fitted per partial to the music's tables (the shared structure must earn its keep).
  - Forms tried: detuning in cents with the bridge coupling a line in log f (38-41 numbers per key for 8 partials);
    the same with a detuning in Hz as well (39-43); the coupling free per partial (54-57). Each partial's amplitude
    covariance is projected out of the fit (only the modes are tested); modes may not grow (rates clipped to
    0.05-200 /s). A richer form starts from the simpler form's answer on the same data, never from the takes'.
- **The partials' centres were biased** (key 33's third partial at 160.7 Hz against the takes' 164.5): the bank's
  fast modes pulled them. Centred on the modes slower than 8 /s they lie within 0.14 Hz of the takes' peaks in the
  median (run).
- **The lag tables by passes were invalid**: 22-25 % of their diagonal entries (energies) at or below zero (900 of
  4128 on `sum8`, 1051 on Pianoteq; run). Step 1 had been run on them; those runs (`step1_*`, `step1n_*`,
  `step1w_*` in `unison/`) are void. **Replaced by `grown_lagfit.py`**: per lag d, one weighted least squares over all
  strikes, E z(t) z*(t+d) = sum over strikes of sqrt(E_s(tau) E_s(tau+d)) C_u(tau, d), with the strikes' energies
  E_s from the energy fit and the unknown C_u per unit (target partial x pedal up/down, plus the other partials in the
  band and four register attack units as nuisance), weights 1/(p(t) p(t+d)), the variance of every entry from the
  inverse normal matrix, scaled per lag by the residual's. Two faults were fixed on the way: other keys' leakage
  was modelled for 0.4 s only (now 3 s) and the onset smear before note-on was cut off (now from -0.1 s). The
  residual scale (1 if the weights were the variances; median over 23-24 bands, from the logs) is about 2 at lag
  1.4 s on `sum8` and about 4 on `pianoteq` and `off`, but at lag 0, the energies themselves, about 23 (7-84), 80 and
  120: the model of the tables is far from complete at short lags, on the exact answer too. Checked: no energy at
  or below zero. Not checked until the last review: the tables are not valid covariances either, coherences reach
  1.01 on `sum8` and 1.12 on Pianoteq (`lab/diag_cmp.txt`), above the bound of 1.
- **The yardstick moved between the void runs and these** (not a threshold, but it matters): with the window from
  0.3 s instead of 0.1 s (set after the first review: the early content is the attack's) and the new centres, the
  takes' own free search at key 57 leaves -38.1 dB instead of -42.8, at key 33 -34.2 instead of -41.5. Key 57's gate
  A went from a 9.6 dB fail to a pass partly by this.

### 9.2 Step 1 on the exact answer (`sum8`)

Keys 33, 45, 57, 72; 0.3-3 s at 24 Hz; 6 starts per fit (run, `unison/step1_sum8_lagfit.txt`). Numbers in dB:
gate A's gap; gate B's music - takes; music - free on the music.

| key (strings) | cents, smooth | cents+Hz, smooth | cents, per partial | taken | verdict |
|---|---|---|---|---|---|
| 33 (2) | -3.3 / +11.8 / +4.0 | -3.3 / +12.6 / +4.3 | +0.4 / +7.5 / +3.8 | cents, smooth | FAIL |
| 45 (2) | -1.1 / +2.2 / -5.6 | -1.2 / +3.6 / -3.2 | -2.4 / +5.0 / -5.1 | cents, smooth | **PASS** |
| 57 (3) | +3.9 / +0.7 / -5.6 | +0.3 / +3.6 / -5.5 | +1.1 / +5.3 / -4.9 | cents+Hz | FAIL by 0.6 |
| 72 (3) | +9.2 / -1.7 / +0.8 | +8.8 / -1.4 / +0.8 | +6.2 / +2.7 / +0.5 | none passes A | FAIL |

The music's table over its own reported noise, partials 1-8 (dB): key 33 20.8 16.3 17.4 14.1 16.9 14.2 18.4 -0.2;
45 23.1 21.8 23.5 16.8 21.1 15.7 18.6 7.3; 57 27.8 21.4 24.0 19.0 19.0 18.0 21.1 14.9; 72 26.4 17.0 16.1 18.8 20.8
14.5 20.2 15.6. Medians of what the takes leave: key 45, music -30.1, the form on the takes -32.9, free on the music
-26.5; key 57, -33.5 / -35.7 / -26.2; key 33, -23.2 / -36.9 / -26.0.

Reading (mine):
- **Keys 45 and 57: in the median, near the takes; per partial, not.** Fitted to the music, the unison modes leave
  0.7-3.6 dB more than the same form fitted to the takes (by form), and 5.5 dB less than free modes fitted per
  partial to the same tables. Key 57 misses gate B by 0.6 dB on the form the rule picked; the simplest form (failing
  gate A by 0.9) is 0.7 dB from the takes. What the median hides (an adversary review, checked in the logs): key
  45's pass has partials 2, 3, 4 at +6.7, +7.5, +4.4 dB from the takes' form; key 57's taken form has partial 1 at
  +9.7, 6 at +13.8, 8 at +11.0. And two things weaken the margin over free modes: the unison fit is weighted by the
  tables' variance and the free fit is not, and unweighted (below) the margin at key 57 falls from 5.6 to 1.3 dB.
  The richer form (cents+Hz, started from the simpler one's answer on the same data) fits the music's tables better
  and leaves more on the takes (+3.6 against +0.7; unweighted +11.1 against +4.6): extra freedom follows the tables'
  bias. Reading (mine): at two neighbouring keys a few shared numbers get most of the way, the per-partial misses
  are large, and four keys support no claim about the keyboard.
- **Key 72: the form itself fails** (gate A +6 to +9 dB on the takes alone): three strings and two polarisations do
  not describe what Pianoteq's key 72 does, before any music. Not explained; candidates to look into: a different
  stringing, more modes (a duplex or the board), or the slow-mode centres.
- **Key 33: the lag-fit tables do not carry the takes' modes** (free modes on them also leave -26 against -34 on
  the takes, with the tables 14-21 dB over their noise). The table's noise is not the limit; what is, is not found:
  the estimator, the takes' table not being the music's expectation, or the reading. The void runs on the passes'
  tables (other settings, so only indicative) had key 33's music form at -20 (gate B +14) in the first and -30 to
  -31 (+4) in the later ones, gate A failing by 5-9 dB in all. Candidates to look into: key 33's partials share bands with the octaves above
  (key 45's partials 1-4 are key 33's 2, 4, 6, 8, a few tenths of a hertz apart) and the lag fit's units may be
  confounded where the passes subtracted; key 33's low partials show a pedal signature of the wrong sign in both
  renders (9.4), which two pedal units do not hold.
- **The lag fit is better behaved than the passes, not better everywhere.** On six partials (`lab/check_lagfit.txt`) the passes' tables give
  free modes better by 5-9 dB on three on `sum8` and by 13 dB on key 57 p1 on Pianoteq; the lag fit is better on two
  on Pianoteq. The passes' entries have no noise estimate and a quarter of their energies are negative, so they
  cannot be weighted or trusted entry by entry; but what the lag fit loses against them is a fault of my estimator
  to find, not a limit of the music. One sign of it (`lab/diag_cmp.txt`): the lag fit's energy curves decay slower
  than the takes' on the exact answer, which has no resonance (key 57 p1 -8.4 dB at 1 s against the takes' -10.8;
  key 45 p2 -14.6 at 2.9 s against -17.4), where the passes' curves are closer (-9.9, -16.7). The takes' table
  averages velocities 30-112 and the lag fit's is at velocity 70, so part of this may be the velocity mix; not told
  apart. On Pianoteq the gap is larger (key 57 p1 -6.5 at 1 s, -13.0 at 1.65 s, against -10.8, -17.4) and the
  coherence over 1 s lower (0.79-0.87 against the takes' 0.93-0.97); with the resonance at 0 the same (-7.1 at 1 s,
  first adversary review's run), so not the open strings (9.3).
- **The information check, read where it can be.** The takes' tables plus noise of the music's variance, through the
  same fit. Its flaw: the takes' table is not the music's expectation (velocity mix, normalisation). On `sum8` it
  diverged at key 33 only (objectives about 1e20; there it says nothing) and on Pianoteq at every key (a robustness
  fault of the weighted fit under that much noise, whatever the tables). At keys 45 and 57 on `sum8` it reads: noise
  alone gives +3.8 and +0.6 against the real +2.2 and +3.6, so the two keys' gate B results lie within the fit's own
  scatter and do not separate a pass from a fail; at key 57 p1 the takes' table plus noise is recovered to -45.1 dB
  and the real table to -35.1, so there 10 dB are bias in the table, not noise.

### 9.3 Step 2 on Pianoteq's render (`pianoteq`)

Keys 45 and 57, same gates (run, `unison/step1_pianoteq_lagfit.txt`; keys 33 and 72 not run with the lag-fit
tables: 2 of the plan's 4 keys). The tables are far noisier: over their noise
6.0 8.9 9.0 1.1 8.2 6.6 9.7 -9.3 dB at key 45, 12.2 7.4 12.5 0.6 11.9 5.4 4.2 0.9 at key 57. Gate B (music - takes
by form; music - free on the music for the form taken):

| source | key 45: cents / cents+Hz / per partial | key 57: cents / cents+Hz / per partial |
|---|---|---|
| `pianoteq`, weighted (the gate as set) | +9.1 / +11.0 / +16.2; FAIL | +7.2 / +11.0 / +16.5; FAIL |
| `off` (resonance at 0), weighted | +8.2 / +8.7 / +8.9; FAIL | +8.3 / +11.9 / +11.9; FAIL |
| `pianoteq`, unweighted (diagnostic) | +8.8 / +10.7 / +10.1 | +4.2 / +12.3 / +16.1 |
| `off`, unweighted (diagnostic) | - | +4.8 / +13.6 / +10.5 |
| `sum8`, unweighted (diagnostic) | - | +4.6 / +11.1 / +3.2 |

**Step 2 fails as set.** What it does and does not say:
- **It is not the sympathetic resonance.** The render with the resonance at 0 fails the same way, and its tables are
  as noisy (key 57 p1 11.2 dB over the noise, against 12.2 with the resonance and 27.8 on the exact answer; lag-0
  residual scale, median over bands, about 120 against 80 and 23). My first reading here (open strings ringing pedal up)
  was wrong: the control was available and I had not run it (rule 5). Found by the adversary review, checked in
  `unison/step1_off_lagfit.txt`. What `off` and `pianoteq` share and `sum8` lacks, all untested: Pianoteq's
  strike-to-strike variation (`sum8` draws from 3 takes per velocity), velocities between the 12 recorded ones, a
  hammer striking a string still sounding (in `sum8` the old note and the new one simply add), the dampers' own
  behaviour, and whatever else Pianoteq does between notes that the parameter does not switch off.
- **My weighting is part of it at one key, not at the other.** Unweighted, the simplest form at key 57 is +4.2 on
  Pianoteq, +4.8 with the resonance at 0, +4.6 on the exact answer; at key 45 it is +8.8, no better than weighted. The richer forms are not
  rescued (+10 to +16): extra freedom follows the tables' bias.
- **Gate A's rule picks a form the bias pulls.** It takes the fewest numbers among the forms that pass on the
  takes; at key 57 that is cents+Hz, which the music's bias pulls 4-8 dB further than the simplest form (the form
  free per partial further still). The simplest form is the most robust of the three on `pianoteq` and `off`; not
  everywhere (`sum8` key 33, `sum8` unweighted key 57, `wet` unweighted key 45 favour the per-partial form).

What the tables are (run, `lab/check_lagfit.txt`, six partials, the pedal-up unit). The same estimator on the same
MIDI reports 13-15 dB more noise on Pianoteq than on the exact answer on three of them (key 57 p1 -12.4 against
-27.8 dB of the table; key 45 p2 -9.0 against -21.8; key 45 p4 -1.4 against -16.9); key 33 p8 goes the other way
(-24.2 against -9.7). Yet the tables' distance from the takes' own
table (scale fitted) grows less or not at all: -13.8 against -18.6, -21.0 against -19.2, -11.1 against -16.4. And
on the exact answer that distance is already larger than the reported noise (key 57 p1 -18.6 against -27.8), which
is either a bias of the estimator or the takes' table not being the music's expectation (velocity mix; the same
flaw as the information check), not told apart here. The passes' tables, which have no valid noise at all, give
free modes as good or better on four of the six. Reading (mine): on Pianoteq the reported variance swells with what
the tables' model leaves out (not the resonance, above), and a fit weighted by it does worse than an unweighted one
at key 57 (not at 45).

### 9.4 Step 3, first part: does the music's pedal difference show the resonance?

Before building the open-strings model: from the lag tables, the shape of pedal-down minus pedal-up, against the
takes' own pedal minus plain at velocities 30, 70, 112, per partial (run, `lab/pedal_signature_lag.txt`; 4 keys x 8
partials). With the resonance on: r median +0.53, r > 0.3 in 18 of 32, slope median 0.25. With it at 0 (`off`):
r 0.14, 4 of 32, slope 0.04. The music's tables see the resonance's shape; the slope is a quarter of the takes'
(the pedal-down unit mixes every degree of pedal and every set of held keys; plan 5 asks 0.7-1.3 of the full model).
Key 33's partials 2, 4, 5 are negative in both renders: not the resonance. **The open-strings model itself (3.1,
plan step 3 proper) is not built.**

### 9.5 Step 4 on the music through the hidden hall (`wet`)

Pianoteq's render of the 93 pieces through the hidden hall (noise tail, T60 2 s, direct +3 dB over reverberant),
note-ons scattered by 6 ms; lag tables as on the dry sources, with no hall in their model; the takes go through the
same hall for every comparison (run, `unison/step1_wet_lagfit.txt`, `_lagfit_unw`; hall numbers
`scratch/stats/hall_wet_*.out`, tables `wet/band_hall_*.npz`).

| key | weighted (the gate as set): cents / cents+Hz / per partial; vs free | unweighted (diagnostic) | dry `pianoteq`, weighted |
|---|---|---|---|
| 45 | -0.7 / +0.8 / +2.4; vs free +0.2: FAIL by 0.2 | +2.4 / +2.6 / +1.0; vs free -0.3: PASS | +9.1 / +11.0 / +16.2 |
| 57 | +0.7 / +1.1 / +2.6; vs free +0.8: FAIL by 0.8 | +0.5 / +0.8 / +0.7; vs free -1.2: PASS | +7.2 / +11.0 / +16.5 |

- **The read as built loses its reach through the hall.** What the takes (through the same hall) leave on the
  takes' own form is -19.1 dB at key 45 and -24.0 at key 57 (dry -32.9, -30.3), and on free modes from their own
  tables -21.2 and -25.4 (dry -31.9, -38.1). The hall's tail is not modes, and neither the fit nor the read has a
  hall term (plan 5 asked for one; not built), so the takes' own reference rises by about 10 dB, while the music's
  fit hardly moves (-19.6 / -22.2 through the hall against -22.3 / -21.5 dry). Under that reference the forms, the
  free modes and the music's fit lie within 3-6 dB of each other.
- **Plan 5's criterion as written** (step 1's reading within 3 dB of the dry result, against the takes through the
  same hall): what the takes leave on the music's modes is within 3 dB of the dry render's (2.7 and 0.7 dB), so it
  **passes as written**; but the dry result it is held to is itself a fail (9.3), and with the reference moved by
  10 dB the pass says little. Step 4 does not answer whether the modes survive this hall; it says the read needs a
  hall term before it can. One hall (a noise tail, +3 dB direct, one seed) says nothing about MAESTRO's, whose
  direct-to-reverberant ratio is not measured (`grown_synth.md` 13).
- **The hall's numbers: FAIL.** The energy fit with grown_stats' hall estimate (8 bands of key 57): T60 read as 3.0
  3.0 2.0 2.25 2.0 2.5 1.5 2.5 s against the hidden 2.0, within 15 % on 3 of 8; the tail's level does not converge
  (it climbs with every round, e.g. 0.06, 0.16, 0.29 at 220 Hz, against a hidden reverberant share of 0.33; 0.8 on
  two bands). With it the energy tables are worse than without (median abs error 1.18-1.90 dB against 0.66-1.39; the
  dry render's 0.69-1.90). The estimator (the moments when only tails sound, alternating with the tables) is mine;
  the plan's linear rule, fitted jointly with the tables, is not built.
- **The energy tables survive the hall without a hall model**, read against the takes through the same hall (the
  numbers above; 8 bands of one key).
- Step 3's signature through the hall was not run in a valid form. The six-piece reading through the hall (+1.00
  against +0.06, first version's fact 19) is the withdrawn kind: its plain takes carry the resonance (rule 5).

### 9.6 Two readings for a scaffold: the amplitude law, and a guess against the fit

- **The unison's physical amplitude law, as built, is not usable** (run, `lab/amp_law.txt`; keys 45, 57 on `sum8`
  and Pianoteq). Fitted with the modes (the blow's share over strings and polarisations, the spread from strike to
  strike) instead of a free covariance per partial, its numbers go to their limits (8 fits, 6 distinct: the
  takes' fits repeat across sources): the horizontal share at 0 or in the hundreds in all, the blow on one string in
  3, the spread at 0 in 2 and from 1e3 to 1e20 in 4. Fitted to the takes' own tables it costs the modes 6.1 and 9.5 dB of what
  the takes leave (key 45: -26.7 against -32.8; key 57: -20.8 against -30.3), and on `sum8`'s music 14-16 dB. One
  exception, not explained: on Pianoteq's music at key 57 it improves the modes from -21.5 to -29.0, the best
  Pianoteq number of the night (at key 45 it worsens them, -22.3 to -18.7). Reading (mine): as built the law is
  ill-posed, and within a partial the strike's pattern is safer left as a free covariance, which the music's tables
  give once the modes are fixed (step 1's projection does exactly that). The law the physics would give is not
  ruled out; my form of it is not usable as it stands.
- **What fitting the modes from music buys over not fitting them** (run, `lab/generic_scaffold.txt`; `sum8`, the
  simplest form; what the takes leave, median over partials 1-8):

  | key | one mode per partial, best decay | the unison with random plausible numbers (20 draws) | fitted to the music | fitted to the takes |
  |---|---|---|---|---|
  | 45 | -14.6 | -22 (draws from -30 to -4) | -30.0 | -32.8 |
  | 57 | -10.7 | -14 (draws from -27 to -5) | -31.9 | -30.3 |

  The music's fit is 15-20 dB past a structure-free scaffold, 8 (key 45) and 18 (key 57) dB past the median guess
  with the right form (at key 45 the best of the 20 draws, -29.9, is as good), and level with the takes' own fit at
  these two keys on this read. **On Pianoteq's render it is mostly not**: the same form fitted to Pianoteq's music
  leaves -22.1 at key 45 (level with the median guess) and -21.4 at key 57 (7 dB past it); unweighted -23.7 and
  -28.9 (the latter 15 dB past the guess and 1.4 from the takes' fit); with the resonance at 0, -24.6 and -21.6.
  Partial 1: -39 to -42 on `sum8`, -31.5 and -32.3 on Pianoteq (9 dB short of the takes' own fit there), -26.5 and
  -28.1 through the hall. What these dB mean for the ear is not known.

### 9.7 The owner's question: does it matter that the inner modes were not recovered?

The owner (2026-12-02, before leaving): "The fact that you couldn't isolate individual inner modes, is that really
an issue at all? Does it matter if our call is a grown synth / network? We're just building a foundation, not making
it a perfect representation, right? I think it's drifted from the original goal - get good scaffolding to then train
the grown synth." Reasoned with an adversary review (mine, labelled):
- **Exact recovery: no.** Step 1's gate asked for the takes' modes to within 3 dB, which is a match criterion. A
  scaffold has to be close enough that what trains on it can finish the job, and good enough to sound like a piano
  where training does not reach. The gate was stricter than the aim, and I should have said so when setting it.
- **Some inner structure: yes, as the grown synth is built now.** Its training does not create inner structure: the
  likelihood's gradient corrects one or two modes per partial, and the clusters came from a search on isolated
  strikes (`grown_synth.md` 9, 13). That is "in this build" (the gains frozen during a step); a training that solves
  the amplitudes inside, as step 1's fit does, is not ruled out, and step 1's fit is in effect such a training on the
  music's statistics. One mode per partial is far from a note (9.6; on the takes 0.29 bits against 0.048,
  `grown_synth.md` 9). And the beating and two-stage decay of coupled unisons are what a piano partial does (known,
  Weinreich 1977).
- **So the night's evidence, read for a scaffold:** the energies by key, velocity and pedal come out of the music
  (2.2); the unison form fitted to the music puts 2N modes per partial where the takes' own fit puts them, in the
  median at two keys on the exact answer, past a guess (9.6); on Pianoteq's render it is no better than a guess at
  key 45 and close to the takes at key 57 only unweighted (9.3, 9.6), for reasons not found; within a partial the
  strike's pattern is a free covariance from the same tables. Keys 33 and 72 fail, for reasons not found (9.2).
  Nothing has been heard.
- **The record says the scaffold's modes are what the synth ends with, as built** (an adversary point, checked):
  from a poor start the gradient left 5.1 cents (no capture), and only the search step made the start irrelevant
  (`grown_synth.md` 9). So "the training will fix it" is not available today; whether some training could is
  untested.
- **The drift.** I spent the night making the music's modes match the takes, and building estimators for that. The
  question the aim asks is whether a scaffold from music trains into a good player, and that was never put.

### 9.8 Where this leaves the route

**As set, steps 1-3 fail and step 4 passes in a way that says little** (labels as above; every threshold was set
before its run and is not moved; the yardstick of gate A moved with the window, 9.1):
- step 1 (exact answer): key 45 passes, 57 misses by 0.6 dB, 33 fails (my estimator, not found why), 72 fails on the
  takes alone (the form); the medians hide per-partial misses of 4-14 dB;
- step 2 (Pianoteq): fails at both keys by 7-16 dB; not the sympathetic resonance (the render without it fails the
  same way); what Pianoteq's music has that the exact answer lacks is not found;
- step 3: the music's tables show the resonance's shape (r 0.53 against 0.14 without it) at a quarter of its slope;
  the open-strings model is not built, and step 2's failure is not its job;
- step 4: the modes' reading passes as written (within 3 dB of the dry render's), but the dry result is a fail and
  the read, with no hall term, loses about 10 dB of reach; the hall's numbers fail with my estimator; the energy
  tables survive the hall without a hall model.

**What holds, for a scaffold:** the energies by key, velocity and pedal (dry and through the hall); the unison form's
modes fitted to the exact answer at two keys, median level with the takes' own and 8-18 dB past a median guess; the
strike's pattern within a partial as a free covariance from the same tables. On Pianoteq's render, one key of two
unweighted.

**Three routes from here (mine, proposed, not agreed; the owner's call):**
1. **Build the scaffold and hear it** (rule 8: the ear ranks a finished player). The energies from music, the
   simplest unison form per key (fitted where it holds, a generic start where not), the strike's pattern per partial
   from the tables, the hall as a linear rule fitted jointly with the tables (not built). Played on Pianoteq's MIDI
   through the hidden hall; a page with Pianoteq, the player built from the takes' bank, and this one, under
   letters. Cost from tonight's logs: per band about 6 min of energy fit and 10-15 min of lag fit with 6 processes
   on the CPU; the 24 bands of 4 keys took about 1-1.5 h per source. The keyboard at every 4th key (22 keys, about
   130 bands) would be about 6-8 h per source (estimate); the keys between by the form's smooth numbers.
2. **Let the grown synth judge the candidates** (proposed by the last adversary review; the record's own pattern,
   `grown_synth.md` 13: a search proposes, the likelihood chooses). Candidate scaffolds for a key (the music's fit,
   the takes' fit, random unison draws, one mode per partial) scored by the synth's per-sample likelihood on held-out
   Pianoteq music, each with its strike prior from the same tables. Read where the modes matter: between strikes,
   since teacher-forced bits elsewhere are mostly what a short backward predictor takes too (`grown_synth.md` 11).
   This asks whether the scaffold's precision matters to the synth in its own terms, without the lag-table read.
   The filter pass is cheap (10 ns per mode and sample); to build: a key model from candidate modes and a prior
   from the tables. (A training that moves the inner modes on the same tables would land on the same biased
   optimum: it tests the optimiser, not whether precision matters.)
3. **The match route**: find what Pianoteq's music has that the exact answer lacks, fix key 33's estimator, give
   the read a hall term, build the open strings. Worth it only if 1 or 2 show that precision matters.

A first probe of route 2 was run the same night (9.9): at key 57, on Pianoteq's music between strikes, every
plausible unison (random, fitted to the takes, to either music) predicts within about 2 dB of the takes' bank, and one
mode per partial 8 dB behind; at key 45 within 1-3.5 dB, one mode 8.7 dB behind. At four more keys (9.9) one mode per partial stays 8-15 dB behind and random unisons a few dB; after review the
read is judged too coarse to resolve the unison's exact numbers: it shows the structure is needed, not that the
numbers are not. A finer read on isolated takes at a -74 dBFS floor (9.9): the bank 0.03-0.12 bits, unisons 0.22-1.39,
one mode about 2 in a note's late part; after review, it says how the modes are fitted matters (the search in the
filter's currency beats lag-table fits; the unison form costs more than free modes), not that the music's numbers
beat a random draw, nor what the ear hears. That points to route 1 with a page that includes the bank-built player
as the reference.

My reading (mine): route 2 is cheap and answers the owner's question in the synth's own terms; route 1 reaches the
ear and is what the aim finally asks for. Through a hall the read used tonight loses about 10 dB of reach, so more
precision could not be checked by it without route 3's hall term.

### 9.9 Route 2, a first probe at key 57 (the same night, after 9.8)

Code `scratch/stats/route2.py` (copied to `runs/grown/stats/route2/`). Candidate scaffolds: the takes' grown bank
for key 57 (`runs/grown/step3/bank_n54`) with the modes of partials 1-8 replaced, every other mode kept, the strike's
prior and attack profile refitted on the same training takes for every candidate, so that they differ in their modes
only. Candidates: the bank itself; the simplest unison form fitted to the takes, to `sum8`'s music, to Pianoteq's
music (weighted and unweighted); three random unison draws; one mode per partial with the best decay.

- **The synth's own likelihood on held-out takes** (velocities 50 and 90, bits per sample over the floor at a 1 Hz
  floor; run, `route2/candidates_takes_bits.txt`): the bank 0.094; the unison fitted to `sum8`'s music 0.122; random
  draws 0.128, 0.167, 0.201; the unison fitted to the takes 0.198; fitted to Pianoteq's music 0.239 (unweighted) and
  0.261 (weighted); one mode per partial 0.524.
  **These bits cannot rank where the modes sit** (an adversary check, which re-scored all nine and split them by
  time window): the spread among the unison candidates comes from 20-500 ms (e.g. 0.1-0.5 s: bank 0.081, `sum8`
  0.249, a random draw 0.240, the takes' fit 0.556, Pianoteq's 0.929, one mode 2.07); after 0.5 s every candidate
  with 6 modes per partial is within 0.04 bits of the floor (bank 0.004, `sum8` 0.015, random 0.003; one mode 0.168),
  because at -54 dBFS the takes' tails are at the noise (`grown_synth.md` 9). So the ranking follows how well each
  mode set absorbs the attack (the bank has fast modes of 20-31 /s and spans up to 9 Hz; the candidates span 1-3 Hz,
  the takes' fit with no mode faster than 2.3 /s), not placement. What it does show: 6 modes per partial against 1
  (not "the unison form": no candidate had 6 modes that were not a unison). The random draws are the fit's own start
  distribution around the measured centres, not arbitrary. One key, 6 held-out strikes, 3 draws. To read placement
  this way needs takes with a lower floor (the banks exist at -54 dBFS; -74 was run for four keys, `grown_synth.md` 9)
  or the music read below, working.
- **On Pianoteq's music** (`route2/eval_*.npz`, logs `scratch/stats/route2_eval_*.out`): ten windows around key
  57's strikes (the note sounding 2.6 s or more, no soft pedal, at most 15 keys sounding, 8 s of context, 3 s after),
  the same audio and noise for every candidate; read: the innovation's power in key 57's partial bands (+-12 Hz)
  0.3-2.5 s after its strikes, against the signal's, pooled over the windows (bands under 10 dB over the floor left
  out; dB, lower = the modes predict more):

  | candidate | all | partial 1 | per window, median |
  |---|---|---|---|
  | the takes' bank | -8.04 | -9.7 | -9.35 |
  | unison fitted to `sum8`'s music | -7.46 | -8.5 | -9.24 |
  | random unisons (3) | -6.76, -6.00, -5.72 | -7.4, -6.2, -5.8 | -8.45, -7.96, -7.88 |
  | unison fitted to the takes | -5.68 | -5.8 | -7.75 |
  | one mode per partial | -5.66 | -5.6 | -6.87 |
  | unison fitted to Pianoteq's music (weighted, unweighted) | -5.60, -5.60 | -5.6, -5.6 | -7.69, -7.70 |

  **What this read shows, after an adversary review** (which re-ran it per frame, reproduced every number, and
  changed only the noise seed: the pooled figure moves 0.05 dB at most):
  - The pooled figure is carried by a few windows (window 4, with 17 strikes of key 57, holds 35 % of the signal)
    and 59 % of the signal sits in frames that contain a strike of key 57 (the 0.68 s frames start before the strike
    they follow), so it mostly measures how a mode set takes the strikes, not where its modes sit.
  - **In the frames with no strike in them** (10 % of the signal): the bank -24.8 dB, a random unison -24.6, the
    unison fitted to the takes -23.8, to Pianoteq's music -23.6, to `sum8`'s music -22.7; one mode per partial
    -16.4. Every 6-mode set is within about 2 dB of the bank; one mode per partial is 8 dB behind.
  - The bank beats the `sum8` fit in 10 of 10 windows (0.44 dB on average); the `sum8` fit beats each random unison
    in only 4-5 of 10, its pooled lead coming from two windows of re-strikes. Pianoteq's music fit beats one mode
    per partial in 9 of 10 windows (1.8 dB on average); the pooled tie between them (-5.60 against -5.66) comes from
    window 4 alone. Most of the pooled spread is in partial 1 because partial 1 holds 69 % of the signal.
  - Other keys sounding with a partial within 15 Hz of key 57's bands are in almost every window.

  **Key 45, the same probe** (run after the review, with the between-strikes read built into `route2.py`: frames
  that hold no note-on of any key; `route2/key45/`; key 57 re-run with it, matching the review's numbers): between
  strikes (7 % of the signal) the bank -31.4 dB; the unisons fitted to Pianoteq's music -30.4 (weighted) and -28.2
  (unweighted), random unisons -29.8, -29.8, -28.0, fitted to `sum8`'s music -29.0, to the takes -28.6; one mode per
  partial -22.8. Key 57: the bank -24.8; unisons -22.7 to -24.8; one mode -16.4. Pooled over all frames key 45 reads
  -13.3 (bank) against -10.8 (one mode). The unisons have 32 modes in partials 1-8 at key 45 (two strings), the
  bank 48.

  Reading (mine, after the first review; narrowed after the second, below): in the synth's own currency on
  Pianoteq's music, at two keys, **the number of modes per partial matters and where exactly they sit, within the
  range of plausible unisons, matters much less**:
  between strikes a random unison comes within 0-3.5 dB of the bank grown on isolated takes, one mode per partial
  8-9 dB behind, and fitting the unison to the music does not beat a random draw reliably. That is the owner's point
  (9.7) in numbers: a scaffold needs the structure (2N modes per partial of the unison kind) more than the exact inner
  modes. Limits: two neighbouring keys; 10 windows each; the frames between strikes hold 7-10 % of the signal; the
  read is teacher forced, so it says how well the modes predict, not how a free-running note sounds (the ear decides
  that, rule 8); what the strike frames carry (most of the signal) favours the bank and is about the attack.
- **Four more keys, the guesses only** (random unisons and one mode per partial need no music fit; keys 33 and 72 have
  fits, 64 and 84 not; `route2/key<k>/`, the same read; between strikes, dB):

  | key (strings) | windows | share of the signal | the bank | random unisons (3) | one mode per partial |
  |---|---|---|---|---|---|
  | 33 (2) | 4 | 2 % | -30.1 | -29.3 to -29.7 | -19.7 |
  | 45 (2) | 10 | 7 % | -31.4 | -28.0 to -29.8 | -22.8 |
  | 57 (3) | 10 | 10 % | -24.8 | -23.4 to -24.8 | -16.4 |
  | 64 (3) | 10 | 24 % | -31.6 | -28.8 to -29.7 | -21.9 |
  | 72 (3) | 10 | 3 % | -23.6 | -20.6 to -21.8 | -8.4 |
  | 84 (3) | 6 | 3 % | -18.2 | -16.3 to -19.0 | -9.8 |

  The banks have 18-46 modes in partials 1-8, the unisons 2N x 8 (32 or 48; at key 84 30, since the bank keeps 5
  partials there), one mode 5-8. **An adversary review (which rebuilt the sums from the audio) narrows this:** behind
  the bank, random unisons by -0.8 to 3.5 dB, one mode by 8.5-15.2 dB; but key 33 rests on one frame (unusable), at
  keys 45, 64 and 84 one window carries 73-84 % of the between-strike signal, the sums are mostly partials 1-2
  (partial 1 stands 33-42 dB over the floor, the higher ones 13-30, several of them only 0.4-4 dB of innovation over
  the floor, where nothing can be told apart), and in 42-100 % of the frames another sounding key has a partial in the
  band. The random unisons vary the detuning and decays around measured partial centres, never the centres; and one
  mode per partial is also fewer modes, so this cannot tell "2N modes" from "more than one".

  Reading (mine, after both reviews): **around measured partial centres, one mode per partial is clearly too few for
  the late part of a note in music (8-15 dB, mostly partials 1-2, five keys); this read cannot resolve the unison's
  exact numbers**: a random detuning comes within a few dB of the bank grown on isolated takes, which says the read is
  coarse there, not that the numbers do not matter. On held-out isolated takes the bank's bits are better than random
  unisons' (0.055-0.157 against 0.118-0.303), but those bits are dominated by the attack (above). So the owner's point
  (9.7) holds as far as this goes: the scaffold must have the structure; whether its exact numbers matter is for a
  finer read or the ear. Teacher forced throughout: how well modes predict, not how a free note sounds (rule 8).

- **A finer read: the same candidates on held-out isolated takes at a -74 dBFS floor** (`route2/n74/`; isolated
  takes as the judge only, never fitted from; priors refitted on the training takes at that floor; bits per sample
  over the floor at 1 Hz, in the note's late part, 0.5-3 s, where the attack is over and the tails stand over the
  floor):

  | key | the bank | unison from `sum8`'s music | from Pianoteq's music | from the takes | random unisons (3) | one mode per partial |
  |---|---|---|---|---|---|---|
  | 57 | 0.062 | 0.246 | 0.843 | 0.274 | 0.260, 0.445, 0.795 | 2.087 |
  | 45 | 0.124 | 0.610 | 0.481 | 0.687 | 0.522, 0.581, 1.388 | 2.353 |
  | 64 | 0.025 | - | - | - | 0.222, 0.276, 0.443 | 1.819 |

  What this says, after an adversary review (which also fitted free modes per partial to the takes' tables, one run
  each, noisy): the bank's lead is not in-sample (it was grown on the training velocities; the takes' unison fit saw
  the held-out velocities and still loses), and it is not only mode count: at key 45 free modes per partial leave
  0.25 bits with 32 modes (the unisons' count) and 0.16 with 48, the unisons 0.48-1.39 with 32. So (mine):
  - **how the modes are fitted matters**: the bank's search (on the strikes from the note-on, in the filter's own
    currency) beats every fit to lag tables, which also leaves free modes several times the bank's bits (key 57,
    free 6 per partial from 0.3 s: 0.38);
  - **the unison form costs more than free modes at the same count** (key 45), as gate A found (9.2);
  - **this read does not rank the unison candidates**: at key 57 a random draw (0.26) equals the music's fit (0.25)
    and the takes' (0.27).
  It does not say the exact inner modes matter to the ear; whether fractions of a bit over a -74 dBFS floor are
  audible is the ear's question on a finished player (rule 8).
- **A bug of mine cost most of the night's last hours, and is fixed.** The music render is at 24 kHz, as all the
  project's code; my probe scripts assumed 48 kHz, so every window was cut from twice its time and did not match its
  MIDI. Everything I read from those windows is void: the filter "failing" in music, its over-confidence "in
  proportion to the level", the 220 Hz band "losing its prediction", and an onset "lag" of 20-50 ms (that detector
  read the same misplaced audio). What stands from that hour: the render is aligned with its MIDI (0 ms against the
  exact answer, 6 pieces; `route2/render_xcorr.txt`); the onset detector reads 0 ms on the isolated takes; keys 45
  and 57 struck together under the pedal are predicted at 220 Hz as well as each alone (`route2/couple_test.py`);
  and a window re-rendered from its own MIDI is predicted well (`window_ablate.py`), which is what showed the bug.
  Before the fix, the earlier version of this section is kept in `scratch/from_music_review/from_music_before_sr_fix.md`.
- **Can the music choose a scaffold's inner modes? At key 57, yes** (run after the owner's check-in time, criterion set
  and saved before it: `route2/select_criterion.txt`; result `route2/select_result.txt`). 23 random unisons scored
  by the synth's filter on Pianoteq's music between strikes (no isolated note used), against their late bits on
  held-out isolated takes at -74 dBFS: Spearman +0.85 (criterion 0.4); the five the music likes best have median
  0.53 bits, the five it likes least 1.35. **PASS.** So the record's pattern (a search proposes, the likelihood
  chooses) works from music for the unison's numbers at this key: the music's preference follows what the takes
  show. Limits: one key; the best draws reach 0.26-0.53 bits against the bank's 0.06, so the unison form's ceiling
  stays (gate A, 9.2); ten windows of music. The next test would be the same at other keys, and a search finer than
  random draws.

