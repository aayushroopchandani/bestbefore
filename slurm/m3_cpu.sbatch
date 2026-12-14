#!/bin/bash
# M3's CPU jobs, one script, a task per argument (docs/m3-date-reader.md).
# The header fits S2's crop experiment; smaller tasks ask for less on the
# command line.
#
#   cd ~/bestbefore && sbatch --cpus-per-task=4 --mem=16G --time=00:30:00 slurm/m3_cpu.sbatch env
#
# Tasks:
#   env   S1: both venvs on a CPU node with no internet: imports, the local
#         models, one real-val crop read by PaddleOCR (recogniser alone and
#         full pipeline) and RapidOCR (scripts/check_m3_env.py); llama.cpp
#         generating 8 tokens from the Q8_0 GGUF, naming its CPU variant
#   crop-experiment
#         S2: untrained readers on hand-drawn date boxes (scripts/crop_experiment.py):
#         cut (main venv), read (ocr-cpu), score (main venv). Store crops and
#         per-crop reads stay in an owner-only folder under $GENERATED_DIR/m3/;
#         results/runs/ gets counts only, and R1 in m3-decisions.json.
#   crops-smoke [N]
#         S3's sizing: the first N photos (default 2000) of every pile, cut,
#         timed and checked in $GENERATED_DIR/m3/crops-smoke/ (made again each run)
#   crops S3: every crop pile into its LMDB shard in $GENERATED_DIR/m3/crops/
#         (scripts/make_crops.py), every record read back and the counts
#         checked against the sources (--check), a sheet of 64 crops a pile,
#         and the size on disk. ExpDate and generated crops only: the store
#         pile waits for S4's text. Sized from crops-smoke.
#   store-crops
#         S4: the store's piles (store, store-train, store-val) beside S3's,
#         from the export's text.json (the frozen store text): made, checked
#         (--check), a sheet each inside its own folder, the size, and the
#         count of entries open to others (0: they show the retailer's photos).
#   visibility
#         S5: how visible each crop's print is (reader/data.py), measured on
#         every pile, the store's owner-only, beside each LMDB
#         (scripts/visibility.py measure); then the sheets sorted by it for
#         gen, expdate-real and expdate-synth, which the cut-off is chosen on.
#   smoke-crnn
#         S5: the CRNN's smoke, once m3.VISIBLE_MIN is set. First a bf16
#         convolution on this CPU (if it fails, the smoke trains in float32,
#         said here); then the training stream timed alone, as the GPU job
#         will run it (16 workers, batch 256: the GPU estimate's base) with
#         LMDB's random reads; then 2,000 steps at batch 64 on `all`, the
#         ONNX export and its parity (scripts/train_reader.py --smoke).
#         `smoke-crnn fp32` trains in float32 throughout. A step whose loss or
#         gradients aren't finite stops the smoke with a report in its run.json
#         and the batch and weights in its checkpoint folder (owner-only).
#   ppocr-route
#         S6: PP-OCRv6's ONNX path and its fine-tuning route. First
#         scripts/ppocr_route.py check: the official ONNX file against S2's
#         PaddleOCR reads of real-val (S2's own crops, every padding and turn,
#         never its store crops), transformers' module against the ONNX file,
#         its CTC gradients. Then the PyTorch route's CPU smoke: 200 steps of
#         the fine-tune's recipe in float32, the CTC loss on 2,000 crops of the
#         mix before and after, the export's parity. Then the route, by
#         m3.ppocr_route, into m3-decisions.json. Torch runs beside ONNX
#         Runtime here, so OpenMP's idle threads sleep (OMP_WAIT_POLICY=PASSIVE:
#         spinning ones slowed M2c S1's CPU passes several times).
#   vlm-set
#         S7: the VLM's training set (scripts/make_vlm_set.py): store photos in
#         4 turns, ExpDate's by the keyword rule, gen-v2 panels, negatives, one
#         LMDB at the model's sizes in $GENERATED_DIR/m3/vlm-set/; then --check,
#         the size and the entries open to others (0: it holds store photos).
#   vlm-gguf
#         S7: the GGUF path on the untrained model. Qwen3-VL-2B converted by
#         llama.cpp's own converter (scripts/vlm_gguf.sh: Q8_0 and bf16, the
#         projector F16) into $CHECKPOINT_DIR/m3/vlm-gguf/untrained/; our files
#         against the official ones tensor by tensor; then 50 real-val photos
#         read by the HF model (float32), the official GGUF, ours, and ours in
#         bf16 (scripts/score_vlm.py compare): answers, agreement, seconds.
#         llama-server listens on 127.0.0.1 only, with the job's CPUs as threads.
#   vlm-smoke
#         S7: the training loop on the CPU (scripts/train_vlm.py --smoke, float32:
#         a few steps, a held-apart probe loss before and after), its adapter
#         merged, converted, its files against the untrained ones, and the merged
#         model against its GGUF on 4 real-val photos: a trained adapter takes
#         the same path to llama.cpp. Needs the VLM set; owner-only (store photos).
#   vlm-val [MODEL] [grammar]
#         S7: the untrained model as our Q8_0 GGUF on every real-val and
#         store-val photo (scripts/score_vlm.py val); store answers owner-only.
#         `vlm-val grammar` (S7b, decision 25): the same, each answer held to
#         vlm.ANSWER_GRAMMAR, the photo arm's scored row. MODEL (S11):
#         untrained (the default), ft or crop-ft, each read with S7's one
#         projector (decision 24); the fine-tuned ones once `vlm-ft` made them.
#   vlm-crop-smoke
#         S7b, first: the crop arm's seconds a read, 100 reads of real-val's
#         crops (50 crops, both turns) through the untrained Q8_0, one server
#         with the job's CPUs against several side by side, the CPUs split
#         (scripts/score_vlm.py crop-speed): what sizes every crop job. Then the
#         crop loop's CPU smoke (train_vlm.py --task crops --smoke, float32: 6
#         steps, probe crops' loss before and after), its adapter merged and
#         converted (Q8_0, and bf16 to tell Q8_0's rounding apart), its files
#         against S7's untrained ones (the projector byte-identical), and the
#         merged model against both GGUFs on 20 real-val crops read both ways.
#         Owner-only: the smoke's stream draws store crops.
#   vlm-s2 SERVERS
#         S7b: S2's hand-drawn crops (its own PNGs, real-val's and the store's)
#         read by the untrained crop arm at R1's pad, as cut and turned
#         (scripts/score_vlm.py s2), into an owner-only folder beside S2's run.
#   vlm-crops [MODEL] SERVERS SUITE[:K/N] ...
#         S7b: the untrained crop arm on crop suites through llama-server,
#         SERVERS side by side, each a share of the job's CPUs; SUITE:K/N reads
#         the K-th of N runs of a long suite (scripts/score_vlm.py crops).
#         Store suites' reads owner-only. MODEL as for vlm-val (S11: crop-ft).
#   vlm-ft ARM
#         S11: a fine-tuned arm (photo: run m3-vlm-ft-s0; crop: m3-vlm-crop-ft-s0)
#         taken to llama.cpp as the smokes took theirs: its adapter merged and
#         converted (Q8_0, and bf16 to tell Q8_0's rounding apart) into its run's
#         folder under $CHECKPOINT_DIR/m3/vlm/; its files against S7's untrained
#         ones, the projector's tensors byte-identical or the job stops (decision
#         24: every model reads with S7's one projector); then its merged HF
#         model (float32) against both GGUFs: the photo arm on S7's 50 real-val
#         photos, the crop arm on all 187 real-val crops read both ways.
#         Owner-only: the adapters have seen store photos.
#   e2e [all|ctc|vlm|smoke [N]]
#         S12: real-val and store-val photos end to end (scripts/score_pipeline.py)
#         with both detectors, decision 21's stand-in and M2b's (the owner's
#         choice, 2026-12-14). Per detector and set: every CTC run (m3.CTC_CONFIGS)
#         in one pass, the detector once a photo, each reader at its R4
#         (m3.r4(), from the crop suites); then the VLM's crop arm, untrained and
#         fine-tuned, a pass each, SERVERS servers (default 4) of the job's CPUs.
#         Each answer kept before and after the strip (R5), every threshold of the
#         sweep (R6). First (all, vlm), the untrained photo arm's confidences for
#         its R4 (score_vlm.py confidences). `smoke N`: the first N photos of each
#         set (default 5), every pass, to size the job. Per-photo rows owner-only.
#
#   cd ~/bestbefore && sbatch slurm/m3_cpu.sbatch crop-experiment
#   cd ~/bestbefore && sbatch --cpus-per-task=4 --mem=8G --time=00:30:00 slurm/m3_cpu.sbatch store-crops
#   cd ~/bestbefore && sbatch --cpus-per-task=24 --mem=16G --time=00:30:00 slurm/m3_cpu.sbatch visibility
#   cd ~/bestbefore && sbatch --cpus-per-task=24 --mem=32G --time=02:00:00 slurm/m3_cpu.sbatch smoke-crnn
#   cd ~/bestbefore && sbatch --cpus-per-task=24 --mem=64G --time=02:00:00 slurm/m3_cpu.sbatch ppocr-route
#   cd ~/bestbefore && sbatch --cpus-per-task=24 --mem=32G --time=01:00:00 slurm/m3_cpu.sbatch vlm-set
#   cd ~/bestbefore && sbatch --cpus-per-task=24 --mem=64G --time=04:00:00 slurm/m3_cpu.sbatch vlm-gguf
#   cd ~/bestbefore && sbatch --cpus-per-task=24 --mem=64G --time=03:00:00 slurm/m3_cpu.sbatch vlm-smoke
#   cd ~/bestbefore && sbatch --cpus-per-task=24 --mem=32G --time=03:00:00 slurm/m3_cpu.sbatch vlm-val
#   cd ~/bestbefore && sbatch --cpus-per-task=8 --mem=48G --time=03:00:00 slurm/m3_cpu.sbatch vlm-crop-smoke
#   cd ~/bestbefore && sbatch --cpus-per-task=8 --mem=24G --time=02:00:00 slurm/m3_cpu.sbatch vlm-s2 2
#   cd ~/bestbefore && sbatch --cpus-per-task=8 --mem=24G --time=06:00:00 slurm/m3_cpu.sbatch vlm-crops 2 real-val synth-val:1/3
#   cd ~/bestbefore && sbatch --cpus-per-task=8 --mem=48G --time=02:00:00 slurm/m3_cpu.sbatch vlm-ft photo
#   cd ~/bestbefore && sbatch --cpus-per-task=8 --mem=32G --time=03:00:00 slurm/m3_cpu.sbatch vlm-val ft grammar
#   cd ~/bestbefore && sbatch --cpus-per-task=16 --mem=48G --time=04:00:00 slurm/m3_cpu.sbatch vlm-crops crop-ft 4 real-val
#   cd ~/bestbefore && sbatch --cpus-per-task=16 --mem=48G --time=01:00:00 slurm/m3_cpu.sbatch e2e smoke 5
#   cd ~/bestbefore && sbatch --cpus-per-task=16 --mem=48G --time=06:00:00 slurm/m3_cpu.sbatch e2e all
#   (S12's second sweep: THRESHOLDS=0.01,...,0.9 DETECTORS=m2b-n1280-ft-s0 sbatch ... e2e all; sbatch passes
#   the environment on. Without them: score_pipeline.py's default thresholds, both detectors.)
#SBATCH --job-name=m3-cpu
#SBATCH --partition=short
#SBATCH --cpus-per-task=24
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=slurm/logs/%x-%j.out
set -euo pipefail
cd ~/bestbefore

module load Python/3.11.11      # both venvs need the module's libpython
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"   # the job's CPUs, not the node's
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1  # compute nodes have no internet: never try
export YOLO_OFFLINE=1
MAIN=.venv/bin/python
OCR=~/venvs/ocr-cpu/bin/python
LLAMA=~/opt/llama.cpp/build/bin

ck() {          # $CHECKPOINT_DIR
    $MAIN -c 'from bestbefore.config import checkpoint_dir; print(checkpoint_dir())'
}
ft_run() {      # a fine-tuned VLM arm's checkpoint folder (ft: m3-vlm-ft-s0, crop-ft: m3-vlm-crop-ft-s0): exactly one
    local found=("$(ck)"/m3/vlm/*-m3-vlm-"$1"-s0)
    if [ ${#found[@]} -ne 1 ] || [ ! -d "${found[0]}" ]; then
        echo "not exactly one m3-vlm-$1-s0 folder: ${found[*]}" >&2
        return 1
    fi
    echo "${found[0]}"
}
gguf() {        # a VLM by name as score_vlm.py's NAME=MODEL,MMPROJ: S7's one projector for each (decision 24)
    local root run
    root=$(ck) || return 1
    case "$1" in
    untrained) echo "untrained=$root/m3/vlm-gguf/untrained/model-q8_0.gguf,$root/m3/vlm-gguf/untrained/mmproj-f16.gguf" ;;
    ft|crop-ft)
        run=$(ft_run "$1") || return 1
        echo "$1=$run/gguf/model-q8_0.gguf,$root/m3/vlm-gguf/untrained/mmproj-f16.gguf" ;;
    *) echo "unknown VLM '$1': untrained, ft or crop-ft" >&2; return 2 ;;
    esac
}

echo "started $(date '+%F %T') on $(hostname), task ${*:-none}, commit $(git rev-parse --short HEAD)"
case "${1:-}" in
env)
    lscpu | grep "Model name"
    for flag in avx2 avx512f avx512_bf16 amx_tile; do   # which llama.cpp CPU variant fits
        grep -qw "$flag" /proc/cpuinfo && echo "cpu flag $flag: yes" || echo "cpu flag $flag: no"
    done
    DIR=$($MAIN -c 'from bestbefore.config import generated_dir; print(generated_dir() / "m3" / "env-check")')
    $MAIN scripts/check_m3_env.py main "$DIR"
    $OCR -I scripts/check_m3_env.py ocr "$DIR"
    "$LLAMA/llama-server" --version
    # 8 tokens of text from the official Q8_0 GGUF; the verbose log names the
    # CPU variant llama.cpp loaded on this node (the photo path is S7's).
    # Its AMX variant is kept out of build/bin: it dies with SIGILL (S1).
    PRE=$($MAIN -c 'from bestbefore.config import checkpoint_dir; print(checkpoint_dir() / "pretrained")')
    "$LLAMA/llama-completion" -m "$PRE/Qwen3-VL-2B-Instruct-GGUF/Qwen3VL-2B-Instruct-Q8_0.gguf" \
        -p "The expiry date 2027-03-01 is" -n 8 -t "$SLURM_CPUS_PER_TASK" --temp 0 -no-cnv -v \
        < /dev/null > "$DIR/llama.log" 2>&1
    grep -E "loaded CPU backend|AMX|eval time" "$DIR/llama.log" | grep -v "amx repack" || true
    echo "llama.cpp: ok"
    ;;
crop-experiment)
    umask 077                   # store crops: the owner's only (CLAUDE.md)
    RUN=$($MAIN scripts/crop_experiment.py cut | tail -n 1)
    $OCR -I scripts/crop_experiment.py read "$RUN" --threads "$SLURM_CPUS_PER_TASK"
    $MAIN scripts/crop_experiment.py score "$RUN"
    open=$(find "$RUN" -perm /077 | wc -l)
    echo "entries open to others in the run folder: $open"
    ;;
crops-smoke)
    ROOT="$($MAIN -c 'from bestbefore.config import generated_dir; print(generated_dir())')/m3/crops-smoke"
    rm -rf "$ROOT"
    $MAIN scripts/make_crops.py --pile all --limit "${2:-2000}" --root "$ROOT" --workers "$SLURM_CPUS_PER_TASK"
    $MAIN scripts/make_crops.py --check --pile all --root "$ROOT" --workers "$SLURM_CPUS_PER_TASK"
    du -sh "$ROOT"/*
    ;;
crops)
    ROOT="$($MAIN -c 'from bestbefore.config import generated_dir; print(generated_dir())')/m3/crops"
    $MAIN scripts/make_crops.py --pile all --workers "$SLURM_CPUS_PER_TASK"
    $MAIN scripts/make_crops.py --check --pile all --workers "$SLURM_CPUS_PER_TASK"
    for pile in expdate-real expdate-synth gen real-val real-val-rot real-val-rot180 synth-val synth-val-v2; do
        $MAIN scripts/crop_sheet.py --pile "$pile"
    done
    du -sh "$ROOT"/*
    ;;
store-crops)
    umask 077                   # store crops: the owner's only (CLAUDE.md)
    ROOT="$($MAIN -c 'from bestbefore.config import generated_dir; print(generated_dir())')/m3/crops"
    STORE=(--pile store --pile store-train --pile store-val)
    $MAIN scripts/make_crops.py "${STORE[@]}" --workers "$SLURM_CPUS_PER_TASK"
    $MAIN scripts/make_crops.py --check "${STORE[@]}" --workers "$SLURM_CPUS_PER_TASK"
    for pile in store store-train store-val; do
        $MAIN scripts/crop_sheet.py --pile "$pile"
    done
    du -sh "$ROOT"/store*
    open=$(find "$ROOT"/store* -perm /077 | wc -l)
    echo "entries open to others in the store's piles: $open"
    ;;
visibility)
    umask 077                   # the store's piles are measured too: owner-only (CLAUDE.md)
    ROOT="$($MAIN -c 'from bestbefore.config import generated_dir; print(generated_dir())')/m3/crops"
    $MAIN scripts/visibility.py measure --pile all --workers "$SLURM_CPUS_PER_TASK"
    $MAIN scripts/visibility.py sheets --pile gen --pile expdate-real --pile expdate-synth
    open=$(find "$ROOT"/store* -perm /077 | wc -l)
    echo "entries open to others in the store's piles: $open"
    ;;
smoke-crnn)
    umask 077                   # it reads the store pile; its checkpoint has seen store crops
    THREADS=$((SLURM_CPUS_PER_TASK - 2))        # 2 loader workers beside the model
    AMP=""
    if [ "${2:-}" = fp32 ]; then
        echo "float32 asked for: the smoke trains without bf16"
        AMP=--no-amp
    elif ! $MAIN -c "
import torch
c, x = torch.nn.Conv2d(3, 8, 3), torch.randn(2, 3, 48, 64)
with torch.autocast('cpu', dtype=torch.bfloat16):
    y = c(x)
y.float().sum().backward()
print('a bf16 convolution runs on this cpu:', y.dtype)"; then
        echo "a bf16 convolution failed on this node: the smoke trains in float32"
        AMP=--no-amp
    fi
    $MAIN scripts/train_reader.py --loader-only --arm all --workers 16 --batch 256 --batches 300
    $MAIN scripts/train_reader.py --reader crnn --arm all --seed 0 --smoke --device cpu --threads "$THREADS" $AMP
    ;;
ppocr-route)
    umask 077                   # the smoke reads the store pile; its checkpoint has seen store crops
    export OMP_WAIT_POLICY=PASSIVE              # torch beside ONNX Runtime (M2c S1, CLAUDE.md)
    THREADS=$((SLURM_CPUS_PER_TASK - 2))        # 2 loader workers beside the model
    $MAIN scripts/ppocr_route.py check --threads "$SLURM_CPUS_PER_TASK"
    # bf16 training on these CPUs gave NaN (S5), so the smoke is float32. A failed
    # smoke is evidence too: the route is still decided from its record.
    $MAIN scripts/train_reader.py --reader ppocrv6 --arm all --seed 0 --smoke --device cpu --threads "$THREADS" \
        --no-amp || echo "the PP-OCRv6 smoke failed: its run.json says why"
    $MAIN scripts/ppocr_route.py decide
    ;;
vlm-set)
    umask 077                   # the set holds store photos: owner-only (CLAUDE.md)
    ROOT="$($MAIN -c 'from bestbefore.config import generated_dir; print(generated_dir())')/m3/vlm-set"
    $MAIN scripts/make_vlm_set.py --workers "$SLURM_CPUS_PER_TASK"
    $MAIN scripts/make_vlm_set.py --check --workers "$SLURM_CPUS_PER_TASK"
    du -sh "$ROOT"
    open=$(find "$ROOT" -perm /077 | wc -l)
    echo "entries open to others in the set: $open"
    ;;
vlm-gguf)
    export OMP_WAIT_POLICY=PASSIVE              # torch and llama.cpp in one job (M2c S1, CLAUDE.md)
    PRE=$($MAIN -c 'from bestbefore.config import checkpoint_dir; print(checkpoint_dir() / "pretrained")')
    OUT=$($MAIN -c 'from bestbefore.config import checkpoint_dir; print(checkpoint_dir() / "m3" / "vlm-gguf")')/untrained
    QWEN=$PRE/Qwen3-VL-2B-Instruct
    OFFICIAL=$PRE/Qwen3-VL-2B-Instruct-GGUF
    [ -e "$OUT" ] || PYTHON=$MAIN scripts/vlm_gguf.sh "$QWEN" "$OUT" q8_0 bf16
    $MAIN scripts/score_vlm.py tensors \
        --pair model="$OUT/model-q8_0.gguf,$OFFICIAL/Qwen3VL-2B-Instruct-Q8_0.gguf" \
        --pair mmproj="$OUT/mmproj-f16.gguf,$OFFICIAL/mmproj-Qwen3VL-2B-Instruct-F16.gguf"
    $MAIN scripts/score_vlm.py compare --photos 50 --hf "$QWEN" \
        --gguf official="$OFFICIAL/Qwen3VL-2B-Instruct-Q8_0.gguf,$OFFICIAL/mmproj-Qwen3VL-2B-Instruct-F16.gguf" \
        --gguf ours="$OUT/model-q8_0.gguf,$OUT/mmproj-f16.gguf" \
        --gguf ours-bf16="$OUT/model-bf16.gguf,$OUT/mmproj-f16.gguf"
    ;;
vlm-smoke)
    umask 077                   # the adapter has seen store photos
    export OMP_WAIT_POLICY=PASSIVE
    CK=$($MAIN -c 'from bestbefore.config import checkpoint_dir; print(checkpoint_dir())')
    UNTRAINED=$CK/m3/vlm-gguf/untrained
    $MAIN scripts/train_vlm.py train --smoke --device cpu --threads $((SLURM_CPUS_PER_TASK - 2)) --workers 2
    RUN=$(ls -dt "$CK"/m3/vlm/*-m3-vlm-smoke | head -n 1)
    $MAIN scripts/train_vlm.py merge --adapter "$RUN/adapter" --out "$RUN/merged"
    PYTHON=$MAIN scripts/vlm_gguf.sh "$RUN/merged" "$RUN/gguf" q8_0
    PAIRS=(--pair model="$RUN/gguf/model-q8_0.gguf,$UNTRAINED/model-q8_0.gguf")
    PAIRS+=(--pair mmproj="$RUN/gguf/mmproj-f16.gguf,$UNTRAINED/mmproj-f16.gguf")
    [ -e "$UNTRAINED/model-q8_0.gguf" ] || PAIRS=()
    [ ${#PAIRS[@]} -eq 0 ] || $MAIN scripts/score_vlm.py tensors --name m3-vlm-smoke-files "${PAIRS[@]}"
    $MAIN scripts/score_vlm.py compare --photos 4 --hf "$RUN/merged" --name m3-vlm-smoke-gguf \
        --gguf smoke="$RUN/gguf/model-q8_0.gguf,$RUN/gguf/mmproj-f16.gguf"
    open=$(find "$RUN" -perm /077 | wc -l)
    echo "entries open to others in the smoke's folder: $open"
    ;;
vlm-val)
    umask 077                   # store-val's answers
    export OMP_WAIT_POLICY=PASSIVE
    MODEL=untrained
    GRAMMAR=()
    for arg in "${@:2}"; do
        if [ "$arg" = grammar ]; then GRAMMAR=(--grammar); else MODEL=$arg; fi
    done
    G=$(gguf "$MODEL")
    $MAIN scripts/score_vlm.py val --gguf "$G" "${GRAMMAR[@]}"
    ;;
vlm-crop-smoke)
    umask 077                   # the stream draws store crops; the adapter has seen them
    export OMP_WAIT_POLICY=PASSIVE
    CK=$($MAIN -c 'from bestbefore.config import checkpoint_dir; print(checkpoint_dir())')
    UNTRAINED=$CK/m3/vlm-gguf/untrained
    N=$SLURM_CPUS_PER_TASK
    LAYOUTS=(--layout "1x$N")
    for k in 2 3 4 6; do
        if [ $((N % k)) -eq 0 ] && [ $((N / k)) -ge 2 ]; then LAYOUTS+=(--layout "${k}x$((N / k))"); fi
    done
    $MAIN scripts/score_vlm.py crop-speed --gguf untrained="$UNTRAINED/model-q8_0.gguf,$UNTRAINED/mmproj-f16.gguf" \
        "${LAYOUTS[@]}"
    $MAIN scripts/train_vlm.py train --task crops --smoke --device cpu --threads $((N - 2)) --workers 2
    RUN=$(ls -dt "$CK"/m3/vlm/*-m3-vlm-crop-smoke | head -n 1)
    $MAIN scripts/train_vlm.py merge --adapter "$RUN/adapter" --out "$RUN/merged"
    PYTHON=$MAIN scripts/vlm_gguf.sh "$RUN/merged" "$RUN/gguf" q8_0 bf16
    $MAIN scripts/score_vlm.py tensors --name m3-vlm-crop-smoke-files \
        --pair model="$RUN/gguf/model-q8_0.gguf,$UNTRAINED/model-q8_0.gguf" \
        --pair mmproj="$RUN/gguf/mmproj-f16.gguf,$UNTRAINED/mmproj-f16.gguf"
    $MAIN scripts/score_vlm.py crops-compare --crops 20 --hf "$RUN/merged" --threads "$N" \
        --gguf smoke="$RUN/gguf/model-q8_0.gguf,$RUN/gguf/mmproj-f16.gguf" \
        --gguf smoke-bf16="$RUN/gguf/model-bf16.gguf,$RUN/gguf/mmproj-f16.gguf"
    open=$(find "$RUN" -perm /077 | wc -l)
    echo "entries open to others in the smoke's folder: $open"
    ;;
vlm-s2)
    umask 077                   # S2's store crops and their reads
    export OMP_WAIT_POLICY=PASSIVE
    OUT=$($MAIN -c 'from bestbefore.config import checkpoint_dir; print(checkpoint_dir() / "m3" / "vlm-gguf")')/untrained
    $MAIN scripts/score_vlm.py s2 --gguf untrained="$OUT/model-q8_0.gguf,$OUT/mmproj-f16.gguf" --servers "${2:-1}"
    GEN=$($MAIN -c 'from bestbefore.config import generated_dir; print(generated_dir())')
    open=$(find "$GEN"/m3/crop-experiment -perm /077 | wc -l)
    echo "entries open to others under crop-experiment: $open"
    ;;
vlm-crops)
    umask 077                   # store suites' reads
    export OMP_WAIT_POLICY=PASSIVE
    MODEL=untrained
    if ! [[ ${2:-} =~ ^[0-9]+$ ]]; then        # vlm-crops MODEL SERVERS ...
        MODEL=${2:?the model or the servers side by side}
        shift
    fi
    G=$(gguf "$MODEL")
    SERVERS=${2:?the servers side by side}
    shift 2
    for spec in "$@"; do
        PART=()
        [ "${spec#*:}" = "$spec" ] || PART=(--part "${spec#*:}")
        $MAIN scripts/score_vlm.py crops --gguf "$G" --servers "$SERVERS" --suite "${spec%%:*}" "${PART[@]}"
    done
    open=$(find "$(ck)"/m3/vlm -perm /077 | wc -l)
    echo "entries open to others under the vlm's checkpoints: $open"
    ;;
vlm-ft)
    umask 077                   # the adapters have seen store photos (CLAUDE.md)
    export OMP_WAIT_POLICY=PASSIVE
    case "${2:-}" in
    photo) NAME=ft ;;
    crop) NAME=crop-ft ;;
    *) echo "vlm-ft photo, or vlm-ft crop"; exit 2 ;;
    esac
    RUN=$(ft_run "$NAME")
    UNTRAINED=$(ck)/m3/vlm-gguf/untrained
    N=$SLURM_CPUS_PER_TASK
    echo "the $2 arm: $(basename "$RUN"), adapter $(sha256sum "$RUN/adapter/adapter_model.safetensors" | cut -c1-16)"
    [ -e "$RUN/merged" ] || $MAIN scripts/train_vlm.py merge --adapter "$RUN/adapter" --out "$RUN/merged"
    [ -e "$RUN/gguf" ] || PYTHON=$MAIN scripts/vlm_gguf.sh "$RUN/merged" "$RUN/gguf" q8_0 bf16
    $MAIN scripts/score_vlm.py tensors --name "m3-vlm-$NAME-files" --identical mmproj \
        --pair model="$RUN/gguf/model-q8_0.gguf,$UNTRAINED/model-q8_0.gguf" \
        --pair mmproj="$RUN/gguf/mmproj-f16.gguf,$UNTRAINED/mmproj-f16.gguf"
    READERS=(--gguf "$NAME=$RUN/gguf/model-q8_0.gguf,$UNTRAINED/mmproj-f16.gguf"
             --gguf "$NAME-bf16=$RUN/gguf/model-bf16.gguf,$UNTRAINED/mmproj-f16.gguf")
    if [ "$2" = photo ]; then
        $MAIN scripts/score_vlm.py compare --photos 50 --hf "$RUN/merged" --name m3-vlm-ft-gguf "${READERS[@]}"
    else
        $MAIN scripts/score_vlm.py crops-compare --crops 187 --hf "$RUN/merged" --threads "$N" \
            --name m3-vlm-crop-ft-gguf "${READERS[@]}"
    fi
    open=$(find "$RUN" -perm /077 | wc -l)
    echo "entries open to others in the run's folder: $open"
    ;;
e2e)
    umask 077                   # store photos' reads, answers and traces: owner-only (CLAUDE.md)
    export OMP_WAIT_POLICY=PASSIVE              # torch (the detector) beside ONNX Runtime and llama.cpp
    PART=${2:-all}
    case "$PART" in all|ctc|vlm|smoke) ;; *) echo "e2e all, ctc, vlm or smoke [N]"; exit 2 ;; esac
    LIMIT=()
    [ "$PART" != smoke ] || LIMIT=(--limit "${3:-5}")
    SERVERS=${SERVERS:-4}
    THR=()
    [ -z "${THRESHOLDS:-}" ] || THR=(--thresholds "$THRESHOLDS")
    READERS=()
    for run in $($MAIN -c 'from bestbefore import m3; print(" ".join(m3.CTC_CONFIGS))'); do
        READERS+=(--reader "run:$run")
    done
    if [ "$PART" = all ] || [ "$PART" = vlm ]; then
        $MAIN scripts/score_vlm.py confidences --model untrained-grammar
    fi
    for det in ${DETECTORS:-$($MAIN -c 'from bestbefore import m3; print(" ".join(m3.DETECTORS))')}; do
        for set in real-val store-val; do
            if [ "$PART" != vlm ]; then
                echo "== $det $set: $((${#READERS[@]} / 2)) CTC readers, $(date '+%T')"
                time $MAIN scripts/score_pipeline.py --detector "$det" --set "$set" "${READERS[@]}" --r4 \
                    --threads "$SLURM_CPUS_PER_TASK" "${THR[@]}" "${LIMIT[@]}"
            fi
            if [ "$PART" != ctc ]; then
                for model in untrained crop-ft; do
                    echo "== $det $set: the VLM's crop arm, $model, $(date '+%T')"
                    time $MAIN scripts/score_pipeline.py --detector "$det" --set "$set" --reader "vlm:$(gguf "$model")" \
                        --servers "$SERVERS" --threads "$SLURM_CPUS_PER_TASK" --r4 "${THR[@]}" "${LIMIT[@]}"
                done
            fi
        done
    done
    open=$(find "$(ck)"/m3/pipeline -perm /077 | wc -l)
    echo "entries open to others under the pipeline's rows: $open"
    ;;
*)
    echo "unknown task '${1:-}': one of env, crop-experiment, crops-smoke, crops, store-crops, visibility, smoke-crnn, ppocr-route, vlm-set, vlm-gguf, vlm-smoke, vlm-val, vlm-crop-smoke, vlm-s2, vlm-crops, vlm-ft, e2e"
    exit 2
    ;;
esac
echo "ended $(date '+%F %T')"
