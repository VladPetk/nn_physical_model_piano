#!/bin/sh
# Every check of the VST against the Python model (docs/vst.md 4), logs into runs/vst/checks/. From the repo root,
# after building and exporting the bundle (docs/vst.md 1).
export PYTHONIOENCODING=utf-8
PY=.venv/Scripts/python.exe
D=runs/vst/checks
mkdir -p $D scratch/vst
rm -f $D/*.log
PIECE=MIDI-Unprocessed_Recital13-15_MID--AUDIO_14_R1_2018_wav--3
echo "strike $(date)"
$PY vst/check/check_strike.py --out scratch/vst/strikes.bin > $D/strike.log 2>&1
vst/build/Release/check_strike.exe vst/bundle/piano.bin scratch/vst/strikes.bin >> $D/strike.log 2>&1
echo "voicing $(date)"
for dc in "1 1" "1 2.5" "0.3 0.4" "0 1"; do
  set -- $dc
  echo "== detune $1 coupling $2" >> $D/strike.log
  $PY vst/check/check_strike.py --detune $1 --coupling $2 --out scratch/vst/strikes_v.bin > /dev/null 2>&1
  vst/build/Release/check_strike.exe vst/bundle/piano.bin scratch/vst/strikes_v.bin --voiced $1 $2 >> $D/strike.log 2>&1
done
echo "== the frequency tables' port: recompute forced at 1 1 1" >> $D/strike.log
vst/build/Release/check_strike.exe vst/bundle/piano.bin scratch/vst/strikes.bin --voiced 1 1 1 --force >> $D/strike.log 2>&1
for v in "1 1 2" "1 1 0.4" "0.5 1.5 2.5"; do
  set -- $v
  echo "== detune $1 coupling $2 inharm $3" >> $D/strike.log
  $PY vst/check/check_strike.py --detune $1 --coupling $2 --inharm $3 --out scratch/vst/strikes_v.bin > /dev/null 2>&1
  vst/build/Release/check_strike.exe vst/bundle/piano.bin scratch/vst/strikes_v.bin --voiced $1 $2 $3 >> $D/strike.log 2>&1
done
echo "render $(date)"
$PY vst/check/check_render.py --out scratch/vst/render > $D/render_synthetic.log 2>&1
$PY vst/check/check_render.py --piece $PIECE --start 60 --seconds 12 --out scratch/vst/render_m1 > $D/render_maestro.log 2>&1
echo "corrector $(date)"
$PY vst/check/check_corrector.py --dir scratch/vst/render_m1 > $D/corrector.log 2>&1
echo "plugin $(date)"
mkdir -p scratch/vst/render_q
awk '{t=$2; $2=sprintf("%.9f", int(t*48000+0.5)/48000); print}' scratch/vst/render_m1/events.txt > scratch/vst/render_q/events.txt
for o in "" "--no-corrector" "--offline"; do
  echo "== $o" >> $D/plugin.log
  $PY vst/check/check_plugin.py --dir scratch/vst/render_q $o >> $D/plugin.log 2>&1
done
echo "== --low-latency" >> $D/plugin.log
$PY vst/check/check_plugin.py --dir scratch/vst/render_q --low-latency >> $D/plugin.log 2>&1
echo "== 44.1 kHz, 128-sample blocks, events off the grid" >> $D/plugin.log
$PY vst/check/check_plugin.py --dir scratch/vst/render_m1 --rate 44100 --block 128 >> $D/plugin.log 2>&1
echo "fuzz $(date)"
$PY vst/check/check_fuzz.py > $D/fuzz.log 2>&1
echo "knobs $(date)"
$PY vst/check/check_knobs.py > $D/knobs.log 2>&1
echo "done $(date)"
