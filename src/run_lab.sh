#!/bin/bash
# Measures for the lab workstations (SW1, SW2 or room 210): sequential, OpenMP, MPI, MKL.
#   source /opt/intel/oneapi/setvars.sh
#   nohup bash run_lab.sh > lab.log 2>&1 &
# Everything goes to results_lab/ (another name can be given with OUT=...). Finished runs are skipped: if the script stops,
# start it again with the same command. Settings can be changed on the command line, e.g.
#   SIZES="5000 10000" THREADS="1 2 4 8" REPEATS=1 bash run_lab.sh
cd "$(dirname "$0")" || exit 1
SIZES=${SIZES:-"5000 10000 15000"}
REPEATS=${REPEATS:-2}
CORES=$(lscpu -p=CORE,SOCKET | grep -v '^#' | sort -u | wc -l)   # physical cores
CPUS=$(nproc)                                                    # with hyper-threading
if [ -z "$THREADS" ]; then
    THREADS=$(for t in 1 2 4 8 16 32 64 "$CORES" "$CPUS"; do [ "$t" -le "$CPUS" ] && echo "$t"; done | sort -nu | xargs)
fi
PROCS=${PROCS:-$(for t in $THREADS; do [ "$t" -le "$CORES" ] && echo "$t"; done | xargs)}
ICX=${ICX:-icx}
MPICC=${MPICC:-mpiicx}
OPT=${OPT:-"-O3 -xHost"}
OUT=${OUT:-results_lab}; BIN=$OUT/bin; CSV=$OUT/runs.csv
mkdir -p "$BIN"; touch "$CSV"

command -v "$ICX" > /dev/null || { echo "$ICX not found: source /opt/intel/oneapi/setvars.sh"; exit 1; }

build() { echo "\$ $*" | tee -a $OUT/build_commands.txt; "$@" || { echo "BUILD FAILED"; exit 1; }; }

# measure <label> <command...> : runs REPEATS times, one CSV line "label;command;rep;RES,..."
measure() {
    local label=$1 r line; shift
    for r in $(seq "$REPEATS"); do
        grep -qF "$label;$*;$r;RES" "$CSV" && continue
        line=$("$@" 2>> $OUT/errors.log | grep '^RES')
        if [ -z "$line" ]; then echo "FAILED: $label $* (see $OUT/errors.log)"; return 1; fi
        echo "$label;$*;$r;$line" | tee -a "$CSV"
        [ "${line##*,}" = 0 ] || { echo "WRONG RESULT: $*"; exit 1; }
    done
}
# fastest <label> : last field of the command with the smallest multiply time
fastest() { grep "^$1 " "$CSV" | sort -t, -g -k8,8 | head -1; }

# fits <n> <matrices> : true if that many n x n FP64 matrices fit in 80% of the free memory
FREE=$(awk '/MemAvailable/ {print $2 * 1024}' /proc/meminfo)
fits() { awk -v n="$1" -v m="$2" -v f="$FREE" 'BEGIN {exit !(m * n * n * 8 < 0.8 * f)}'; }

# keep the sizes whose three matrices fit in memory
for n in $SIZES; do
    if fits "$n" 3; then KEEP="$KEEP $n"; else echo "SKIPPED (not enough memory): n=$n" | tee -a $OUT/skipped.txt; fi
done
SIZES=$(echo $KEEP); [ "$SIZES" ] || { echo "not enough memory for any size"; exit 1; }
FIRST=${SIZES%% *}

echo "== machine: $CORES physical cores, $CPUS logical | threads: $THREADS | processes: $PROCS"
{ lscpu; lscpu -e; free -g; $ICX --version; } > $OUT/machine.txt 2>&1
[ "$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null)" ] &&
    cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor >> $OUT/machine.txt
# other users on the machine disturb the measures
echo "open sessions: $(who | wc -l), load: $(cut -d' ' -f1-3 /proc/loadavg)" | tee -a $OUT/machine.txt
if [ ! -s $OUT/bandwidth.txt ]; then
    build $ICX -O3 -xHost -qopenmp bandwidth.c -o $BIN/bandwidth
    for t in 1 "$CORES"; do OMP_PLACES=cores OMP_PROC_BIND=spread OMP_NUM_THREADS=$t $BIN/bandwidth; done | tee $OUT/bandwidth.txt
fi

echo "== 1. original program: hotspot"
if [ ! -s $OUT/gprof.txt ]; then
    build $ICX -O3 -xHost -g -qopt-report=2 -qopt-report-file=$OUT/vec_original.txt ../matrixmult.c -o $BIN/original
    ( cd $OUT && time bin/original ) 2>&1 | tee $OUT/original_time.txt
    build $ICX -O3 -xHost -g -pg -fno-inline mm_seq.c -o $BIN/seq_prof
    ( cd $OUT && bin/seq_prof "$FIRST" ikj && gprof -b -p bin/seq_prof gmon.out > gprof.txt ); cat $OUT/gprof.txt
fi

echo "== 2. compiler options, loop versions, tile sizes (n = $FIRST)"
i=0
for flags in "-O1" "-O2" "-O3" "-O3 -xHost"; do
    i=$((i+1)); build $ICX $flags mm_seq.c -o $BIN/seq_f$i
    for v in ikj block; do measure "flags $flags" $BIN/seq_f$i "$FIRST" $v; done
done
measure "flags $OPT" $BIN/seq_f4 "$FIRST" ijk
for bk in 32 64 128; do for bj in 512 1024 2048; do
    build $ICX $OPT -DBK=$bk -DBJ=$bj mm_seq.c -o $BIN/seq_${bk}_$bj
    measure "tile $bk $bj" $BIN/seq_${bk}_$bj "$FIRST" block
done; done
TILE=$(fastest tile); TILE=${TILE%%;*}; set -- $TILE
OPT="$OPT -DBK=$2 -DBJ=$3"; echo "tile kept: $2 x $3" | tee $OUT/tile.txt

echo "== 3. sequential reference, FP64 and FP32"
for p in "" -DFP32; do
    build $ICX $OPT $p -qopt-report=2 -qopt-report-file=$OUT/vec_seq$p.txt mm_seq.c -o $BIN/seq$p
    build $ICX $OPT $p -qopenmp mm_omp.c -o $BIN/omp$p
    for n in $SIZES; do for v in ikj block; do measure seq $BIN/seq$p $n $v; done; done
done

echo "== 4. OpenMP"
export OMP_PLACES=cores OMP_PROC_BIND=spread
ALL=${THREADS##* }
for s in static static,1 dynamic guided; do for t in $CORES $ALL; do
    measure "schedule $s" env OMP_NUM_THREADS=$t OMP_SCHEDULE=$s $BIN/omp "$FIRST" block
done; done
for bind in false close spread; do
    measure "bind $bind" env OMP_PROC_BIND=$bind OMP_NUM_THREADS=$CORES OMP_SCHEDULE=dynamic $BIN/omp "$FIRST" block
done
for n in $SIZES; do for t in $THREADS; do
    [ "$n" = "$FIRST" ] && measure omp env OMP_NUM_THREADS=$t OMP_SCHEDULE=dynamic $BIN/omp $n ikj
    measure omp env OMP_NUM_THREADS=$t OMP_SCHEDULE=dynamic $BIN/omp $n block
    measure omp env OMP_NUM_THREADS=$t OMP_SCHEDULE=dynamic $BIN/omp-DFP32 $n block
done; done

echo "== 5. MPI"
if command -v "$MPICC" > /dev/null; then
    for p in "" -DFP32; do build $MPICC $OPT $p mm_mpi.c -o $BIN/mpi$p; done
    for n in $SIZES; do for np in $PROCS; do
        # rank 0 holds A, B, C (3 matrices); bcast adds one copy of B per process
        if fits $n $((np + 4)); then measure mpi mpirun $MPIFLAGS -np $np $BIN/mpi $n bcast
        else echo "SKIPPED (not enough memory): mpi bcast n=$n np=$np" | tee -a $OUT/skipped.txt; fi
        # ring: 3 matrices on rank 0 and 4 distributed blocks of n^2/P elements per process
        if fits $n 7; then
            measure mpi mpirun $MPIFLAGS -np $np $BIN/mpi $n ring
            measure mpi mpirun $MPIFLAGS -np $np $BIN/mpi-DFP32 $n ring
        else echo "SKIPPED (not enough memory): mpi ring n=$n np=$np" | tee -a $OUT/skipped.txt; fi
    done; done
else echo "SKIPPED: $MPICC not found"; fi

echo "== 6. Intel MKL"
for p in "" -DFP32; do
    # without MKL on the machine, only this part is skipped
    ( build $ICX $OPT $p -DUSE_MKL -qmkl mm_blas.c -o $BIN/mkl$p $MKL_EXTRA ) || { echo "SKIPPED: MKL $p"; continue; }
    for n in $SIZES; do for t in 1 $CORES; do
        measure mkl env OMP_NUM_THREADS=$t MKL_NUM_THREADS=$t $BIN/mkl$p $n
    done; done
done

cp ../matrixmult.c ./*.c mm_common.h run_lab.sh $OUT/
tar czf "$OUT.tar.gz" --exclude=bin --exclude=mat-res.txt --exclude=gmon.out "$OUT"
echo "== DONE: send $OUT.tar.gz"
