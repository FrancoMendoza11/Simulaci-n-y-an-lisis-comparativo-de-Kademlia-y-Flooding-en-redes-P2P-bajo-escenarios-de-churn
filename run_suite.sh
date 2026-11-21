#!/bin/bash
OUT="data/results_completos.csv"
mkdir -p data logs
ROUNDS=20; QUERIES=30; REPS=10
TOTAL=30; DONE=0

run_sim() {
    local N=$1 MODE=$2 CHURN=$3 REP=$4
    local TMP="data/tmp_${N}_${MODE}_${CHURN}_${REP:-no}.csv"
    DONE=$((DONE+1))

    local REP_BOOL="False"
    if [ "$REP" = "--replication" ]; then
        REP_BOOL="True"
    fi

    if [ -f "$OUT" ]; then
        local n_rows
        n_rows=$(awk -F, -v n="$N" -v m="$MODE" -v c="$CHURN" -v r="$REP_BOOL" \
                 'NR>1 && $1==n && $2==m && ($3+0)==c && $4==r' "$OUT" | wc -l)
        if [ "$n_rows" -ge "$REPS" ]; then
            echo "[$DONE/$TOTAL] SKIP  N=$N $MODE churn=$CHURN rep=$REP_BOOL (ya completo)"
            return
        fi
    fi

    echo "[$DONE/$TOTAL] RUN   N=$N $MODE churn=$CHURN rep=$REP_BOOL  $(date +%H:%M:%S)"
    local t0=$(date +%s)
    python src/simulator.py --n "$N" --mode "$MODE" --churn "$CHURN" $REP \
        --repetitions $REPS --rounds $ROUNDS --queries $QUERIES --output "$TMP" || return 1
    local t1=$(date +%s)

    if [ ! -f "$OUT" ]; then head -1 "$TMP" > "$OUT"; fi
    tail -n +2 "$TMP" >> "$OUT"
    rm -f "$TMP"
    echo "        listo en $(( (t1-t0)/60 ))m $(( (t1-t0)%60 ))s"
}

for N in 1000 5000 10000 25000 50000; do
    run_sim $N kademlia 2  "--replication"
    run_sim $N kademlia 10 "--replication"
done
for N in 1000 5000 10000 25000 50000; do
    run_sim $N kademlia 2  ""
    run_sim $N kademlia 10 ""
done
for N in 1000 5000 10000 25000 50000; do
    run_sim $N flooding 2  ""
    run_sim $N flooding 10 ""
done
echo "Suite completa -> $OUT"
