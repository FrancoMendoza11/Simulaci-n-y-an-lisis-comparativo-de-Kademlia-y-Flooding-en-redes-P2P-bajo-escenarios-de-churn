#!/bin/bash
echo "🚀 Iniciando test de estimación de tiempo..."
echo "Se probarán 4 configuraciones clave con 10 repeticiones cada una."
echo "Esto tomará ~30-40 minutos y nos dará una proyección exacta."
echo ""

REPETITIONS=10
ROUNDS=20
QUERIES=30

run_test() {
    local N=$1
    local MODE=$2
    local CHURN=$3
    local REP_FLAG=$4
    local TEMP_FILE="data/test_time_${N}_${MODE}.csv"
    
    echo "▶ Probando: N=$N, Mode=$MODE, Churn=$CHURN% (10 repeticiones)..."
    local start_time=$(date +%s)
    
    python src/simulator.py --n $N --mode $MODE --churn $CHURN $REP_FLAG \
        --repetitions $REPETITIONS --rounds $ROUNDS --queries $QUERIES --output $TEMP_FILE
    
    local end_time=$(date +%s)
    local duration=$((end_time - start_time))
    local mins=$((duration / 60))
    local secs=$((duration % 60))
    
    echo "  ✓ Completado en ${mins}m ${secs}s"
    echo "$N,$MODE,$duration" >> data/tiempos_test.csv
    rm $TEMP_FILE
}

mkdir -p data
echo "N,MODE,DURATION_SEC" > data/tiempos_test.csv

# Probar los puntos clave de la curva de rendimiento
run_test 1000 "kademlia" 2 "--replication"
run_test 10000 "kademlia" 2 "--replication"
run_test 50000 "kademlia" 2 "--replication"
run_test 50000 "flooding" 2 ""

echo ""
echo "📊 Resultados del test guardados. Calculando proyección..."
python3 -c "
import pandas as pd
import numpy as np

df = pd.read_csv('data/tiempos_test.csv')

t_1k = df[df['N']==1000]['DURATION_SEC'].mean()
t_10k = df[df['N']==10000]['DURATION_SEC'].mean()
t_50k_kad = df[(df['N']==50000) & (df['MODE']=='kademlia')]['DURATION_SEC'].mean()
t_50k_fld = df[(df['N']==50000) & (df['MODE']=='flooding')]['DURATION_SEC'].mean()

# Interpolación conservadora para los N no probados
t_5k = t_1k * 2.0
t_25k = (t_10k + t_50k_kad) / 2.0

# Hay 6 configuraciones por cada N (2 churns x 3 modes)
# Usamos el tiempo de Kademlia como base, y ajustamos el N=50k con el promedio de Kad/Flooding
avg_50k = (t_50k_kad + t_50k_fld) / 2.0

total_secs = 6 * (t_1k + t_5k + t_10k + t_25k + avg_50k)

# Agregamos 15% de margen de seguridad por overhead del sistema
total_secs = total_secs * 1.15

hours = int(total_secs // 3600)
mins = int((total_secs % 3600) // 60)

print('\\n' + '='*50)
print('📈 PROYECCIÓN DE TIEMPO TOTAL DE LA SUITE COMPLETA')
print('='*50)
print(f'  • Tiempo por config en N=1.000:    {t_1k/60:.1f} min')
print(f'  • Tiempo por config en N=10.000:   {t_10k/60:.1f} min')
print(f'  • Tiempo por config en N=50.000:   {avg_50k/60:.1f} min (promedio Kad/Fld)')
print('-' * 50)
print(f'⏱️  TIEMPO TOTAL ESTIMADO (30 configs):')
print(f'   👉 {hours} horas y {mins} minutos')
print(f'   (Incluye 15% de margen de seguridad)')
print('='*50)
"
