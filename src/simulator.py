"""
Simulador Kademlia vs Flooding — SOR2 UNGS 2026
Autor: Franco Mendoza

Correcciones respecto de versiones previas:
  1. Distancia XOR exacta de 160 bits, big-endian (lexsort de 3 palabras uint64).
  2. K-buckets con evicción de entradas muertas y selección desde el bucket
     más profundo (trabajo acotado por búsqueda).
  3. Aprendizaje mutuo de tablas de ruteo en cada RPC (ambas direcciones).
  4. Poblado de tablas por tráfico: warm-up inicial + refresh en background.
  5. Churn continuo: timers exponenciales por nodo (proceso on/off).
  6. Disponibilidad objetivo explícita (--availability), no hardcodeada.
  7. Seed por (N, churn, repetición), compartida entre configuraciones
     con y sin replicación -> misma realización de churn y mismas claves.
  8. Republish con la misma cadencia en baseline (k=1) y tratamiento (k=20),
     para aislar el efecto del factor de replicación.
  9. Inicialización con vecinos XOR cercanos (red convergiada) para evitar
     mínimos locales en el routing greedy en redes grandes (N=50.000).
"""
import argparse
import os
import time
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

# ============================================================
# PARÁMETROS
# ============================================================
ID_BITS = 160
K = 20                    # k de replicación y de bucket
ALPHA = 3                 # paralelismo de lookup
MAX_LOOKUP_ITER = 30      # cota de seguridad
REPUBLISH_INTERVAL = 5    # rondas entre republish
FLOODING_TTL = 7
FLOODING_FANOUT = 5
BOOTSTRAP_CONTACTS = 20

# ============================================================
# DISTANCIA XOR EXACTA (160 bits, big-endian)
# ============================================================
def xor_words(targets: np.ndarray, candidates: np.ndarray):
    """
    targets (M,20), candidates (N,20) -> tres matrices (M,N) uint64
    con la distancia XOR partida en palabras big-endian.
    w0 es la palabra MÁS significativa. Ordenar por (w0,w1,w2) da
    el orden XOR exacto sin pérdida de precisión.
    """
    diff = targets[:, None, :] ^ candidates[None, :, :]      # (M,N,20)
    M, N, _ = diff.shape
    padded = np.zeros((M, N, 24), dtype=np.uint8)            # 160 -> 192 bits
    padded[:, :, :20] = diff
    w = padded.view(">u8").reshape(M, N, 3)
    return w[:, :, 0], w[:, :, 1], w[:, :, 2]


def order_by_xor(target: np.ndarray, cand_ids: np.ndarray) -> np.ndarray:
    """Índices de cand_ids ordenados por distancia XOR creciente al target."""
    w0, w1, w2 = xor_words(target.reshape(1, -1), cand_ids)
    return np.lexsort((w2[0], w1[0], w0[0]))


def prefix_bucket(a: np.ndarray, b: np.ndarray) -> int:
    """Índice de bucket = 159 - largo del prefijo común. Mayor = más cerca."""
    d = int.from_bytes(bytes(a ^ b), "big")
    return d.bit_length() - 1 if d else ID_BITS - 1

# ============================================================
# K-BUCKET
# ============================================================
@dataclass
class KBucket:
    entries: List[int] = field(default_factory=list)
    max_size: int = K

    def add(self, node_idx: int):
        if node_idx in self.entries:                 # LRU: al final
            self.entries.remove(node_idx)
            self.entries.append(node_idx)
            return
        if len(self.entries) < self.max_size:
            self.entries.append(node_idx)
            return
        # Bucket lleno: evacuar una entrada muerta si existe
        for j, e in enumerate(self.entries):
            if not all_nodes[e].alive:
                self.entries[j] = node_idx
                return
        # Lleno de vivos: se descarta (Kademlia real haría ping al LRU)

    def remove(self, node_idx: int):
        if node_idx in self.entries:
            self.entries.remove(node_idx)

# ============================================================
# NODOS
# ============================================================
@dataclass
class KademliaNode:
    idx: int
    node_id: np.ndarray
    buckets: List[KBucket] = field(default_factory=list)
    storage: Dict[bytes, bytes] = field(default_factory=dict)
    alive: bool = True

    def __post_init__(self):
        self.buckets = [KBucket() for _ in range(ID_BITS)]

    def update_routing(self, other_idx: int, other_id: np.ndarray):
        if not self.alive or other_idx == self.idx:
            return
        self.buckets[prefix_bucket(self.node_id, other_id)].add(other_idx)

    def forget(self, other_idx: int, other_id: np.ndarray):
        self.buckets[prefix_bucket(self.node_id, other_id)].remove(other_idx)

    def find_closest_known(self, target_id: np.ndarray, k: int = K) -> List[int]:
        """
        Recolecta desde el bucket del target hacia buckets menos profundos
        hasta reunir >= k candidatos vivos. Trabajo acotado (~k..2k), no O(N).
        """
        b = prefix_bucket(self.node_id, target_id)
        pool: List[int] = []
        seen = set()
        while b >= 0:
            for e in self.buckets[b].entries:
                if e not in seen and all_nodes[e].alive:
                    seen.add(e)
                    pool.append(e)
            if len(pool) >= k:
                break
            b -= 1
        if not pool:
            return []
        order = order_by_xor(target_id, all_node_ids[pool])
        return [pool[i] for i in order[:k]]


@dataclass
class FloodingNode:
    idx: int
    node_id: np.ndarray
    neighbors: List[int] = field(default_factory=list)
    storage: Dict[bytes, bytes] = field(default_factory=dict)
    alive: bool = True

# ============================================================
# ESTADO GLOBAL
# ============================================================
all_nodes: List = []
all_node_ids: np.ndarray = np.zeros((0, 20), dtype=np.uint8)
rng: np.random.Generator = np.random.default_rng(0)

# timers de churn continuo
t_fail: np.ndarray = np.zeros(0)
t_rec: np.ndarray = np.zeros(0)
alive_arr: np.ndarray = np.zeros(0, dtype=bool)


def key_of(data_id: np.ndarray) -> bytes:
    return data_id.tobytes()


def live_indices() -> np.ndarray:
    return np.where(alive_arr)[0]

# ============================================================
# INICIALIZACIÓN
# ============================================================
def init_network(n: int, mode: str):
    global all_nodes, all_node_ids, t_fail, t_rec, alive_arr
    ids = rng.integers(0, 256, size=(n, 20), dtype=np.uint8)
    all_node_ids = ids
    all_nodes = []
    alive_arr = np.ones(n, dtype=bool)
    t_fail = np.full(n, np.inf)
    t_rec = np.full(n, np.inf)

    if mode == "kademlia":
        for i in range(n):
            all_nodes.append(KademliaNode(i, ids[i]))
        
        # >>> CORRECCIÓN: Poblado inicial con vecinos XOR cercanos (red convergiada) <<<
        # En lugar de contactos puramente aleatorios, cada nodo conoce a sus 
        # BOOTSTRAP_CONTACTS más cercanos en el espacio de claves de una muestra.
        # Esto simula que la red ya hizo JOIN y refresh inicial, evitando que 
        # el lookup greedy se atasque en mínimos locales en N=50.000.
        sample_size = min(500, n - 1)
        for i in range(n):
            # Elegir sample_size + 1 nodos al azar, descartar el propio 'i'
            sample = rng.choice(n, size=sample_size + 1, replace=False)
            sample = [int(x) for x in sample if x != i][:sample_size]
            sample_ids = all_node_ids[sample]
            
            # Ordenar la muestra por distancia XOR al nodo i
            order = order_by_xor(ids[i], sample_ids)
            closest_sample = [int(sample[idx]) for idx in order[:BOOTSTRAP_CONTACTS]]
            
            for j in closest_sample:
                all_nodes[i].update_routing(j, ids[j])
    else:
        for i in range(n):
            all_nodes.append(FloodingNode(i, ids[i]))
        for i in range(n):
            nb = rng.choice(n, size=min(FLOODING_FANOUT + 3, n), replace=False)
            all_nodes[i].neighbors = [int(j) for j in nb if int(j) != i]
            for j in all_nodes[i].neighbors:
                if i not in all_nodes[j].neighbors:
                    all_nodes[j].neighbors.append(i)

# ============================================================
# STORE (batch, k nodos XOR más cercanos reales)
# ============================================================
def store_batch(data_ids: np.ndarray, replicas: int):
    """replicas=20 -> tratamiento; replicas=1 -> baseline. Solo nodos vivos."""
    w0, w1, w2 = xor_words(data_ids, all_node_ids)
    dead = ~alive_arr
    w0[:, dead] = np.iinfo(np.uint64).max
    w1[:, dead] = np.iinfo(np.uint64).max
    w2[:, dead] = np.iinfo(np.uint64).max

    for q in range(len(data_ids)):
        k = min(replicas, int(alive_arr.sum()))
        if k <= 0:
            return
        order = np.lexsort((w2[q], w1[q], w0[q]))[:k]
        h = key_of(data_ids[q])
        for idx in order:
            if alive_arr[idx]:
                all_nodes[int(idx)].storage[h] = b"value"

# ============================================================
# LOOKUP KADEMLIA
# ============================================================
def lookup_kademlia(qidx: int, target: np.ndarray) -> Tuple[bool, int, int]:
    """Devuelve (encontrado, mensajes, saltos). Salto = iteración secuencial."""
    h = key_of(target)
    q = all_nodes[qidx]
    if not q.alive:
        return False, 0, 0
    if h in q.storage:
        return True, 0, 0

    known = set(q.find_closest_known(target, K))
    if not known:
        return False, 0, 0
    contacted = set()
    messages = 0

    def closest(pool, limit):
        lst = [i for i in pool if alive_arr[i]]
        if not lst:
            return []
        order = order_by_xor(target, all_node_ids[lst])
        return [lst[i] for i in order[:limit]]

    for hop in range(1, MAX_LOOKUP_ITER + 1):
        top_k = closest(known, K)
        if not top_k:
            break
        # Terminación estándar: los k más cercanos ya fueron contactados
        if all(c in contacted for c in top_k):
            break
        batch = [c for c in top_k if c not in contacted][:ALPHA]
        if not batch:
            break

        for nxt in batch:
            contacted.add(nxt)
            messages += 1
            node = all_nodes[nxt]
            if not node.alive:
                q.forget(nxt, all_node_ids[nxt])
                continue

            # Aprendizaje mutuo: ambos extremos del RPC se registran
            q.update_routing(nxt, all_node_ids[nxt])
            node.update_routing(qidx, all_node_ids[qidx])

            if h in node.storage:
                return True, messages + 1, hop
            messages += 1
            for c in node.find_closest_known(target, K):
                if alive_arr[c]:
                    known.add(c)
                    q.update_routing(c, all_node_ids[c])

        if len(known) > 4 * K:
            known = set(closest(known, 2 * K))

    return False, messages, MAX_LOOKUP_ITER


def warmup_traffic(n_queries: int):
    """
    Poblado de tablas por tráfico (FIND_NODE sobre IDs aleatorios).
    No se mide: representa el tráfico de fondo previo a la medición.
    """
    live = live_indices()
    if len(live) < 2:
        return
    for _ in range(n_queries):
        qi = int(rng.choice(live))
        tgt = rng.integers(0, 256, size=20, dtype=np.uint8)
        lookup_kademlia(qi, tgt)

# ============================================================
# LOOKUP FLOODING
# ============================================================
def lookup_flooding(qidx: int, target: np.ndarray) -> Tuple[bool, int, int]:
    h = key_of(target)
    q = all_nodes[qidx]
    if not q.alive:
        return False, 0, 0
    if h in q.storage:
        return True, 0, 0

    messages = 0
    visited = {qidx}
    frontier = [(qidx, FLOODING_TTL)]
    max_hop = 0
    while frontier:
        nxt = []
        for cur, ttl in frontier:
            if ttl <= 0 or not all_nodes[cur].alive:
                continue
            for nb in all_nodes[cur].neighbors:
                if nb in visited:
                    continue
                visited.add(nb)
                messages += 1
                if not alive_arr[nb]:
                    continue
                max_hop = max(max_hop, FLOODING_TTL - ttl + 1)
                if h in all_nodes[nb].storage:
                    return True, messages, max_hop
                nxt.append((nb, ttl - 1))
        frontier = nxt
    return False, messages, max_hop

# ============================================================
# CHURN CONTINUO (timers exponenciales por nodo)
# ============================================================
def churn_init(lam: float, mu: float):
    global t_fail, t_rec
    t_fail = rng.exponential(1.0 / lam, size=len(all_nodes))
    t_rec = np.full(len(all_nodes), np.inf)


def churn_advance(t_end: float, lam: float, mu: float):
    """
    Procesa en orden temporal todos los eventos de cada nodo hasta t_end.
    Los nodos son independientes, así que basta el orden intra-nodo.
    Solo se itera sobre nodos con eventos en la ventana.
    """
    global alive_arr
    due = np.where((alive_arr & (t_fail <= t_end)) |
                   (~alive_arr & (t_rec <= t_end)))[0]
    live = live_indices()

    for i in due:
        i = int(i)
        node = all_nodes[i]
        while True:
            if alive_arr[i]:
                if t_fail[i] > t_end:
                    break
                t = t_fail[i]
                alive_arr[i] = False
                node.alive = False
                t_rec[i] = t + rng.exponential(1.0 / mu)
            else:
                if t_rec[i] > t_end:
                    break
                t = t_rec[i]
                # Reingreso: identidad nueva, almacenamiento vacío,
                # tabla vacía + bootstrap (simplificación documentada).
                new_id = rng.integers(0, 256, size=20, dtype=np.uint8)
                node.node_id = new_id
                all_node_ids[i] = new_id
                node.storage.clear()
                alive_arr[i] = True
                node.alive = True
                if isinstance(node, KademliaNode):
                    node.buckets = [KBucket() for _ in range(ID_BITS)]
                    if len(live) > 0:
                        for j in rng.choice(live, size=min(BOOTSTRAP_CONTACTS, len(live)),
                                            replace=False):
                            j = int(j)
                            if j != i and alive_arr[j]:
                                node.update_routing(j, all_node_ids[j])
                t_fail[i] = t + rng.exponential(1.0 / lam)

# ============================================================
# ESCENARIO
# ============================================================
def run_scenario(n: int, mode: str, churn_pct: float, with_replication: bool,
                 n_queries: int, n_rounds: int, availability: float,
                 seed: int) -> Dict:
    global rng
    rng = np.random.default_rng(seed)

    lam = churn_pct / 100.0                       # tasa de fallo por unidad de tiempo
    mu = lam * availability / (1.0 - availability)  # tasa de recuperación
    replicas = K if with_replication else 1

    init_network(n, mode)
    churn_init(lam, mu)

    if mode == "kademlia":
        warmup_traffic(min(2000, 2 * n))

    data_ids = rng.integers(0, 256, size=(n_queries, 20), dtype=np.uint8)
    store_batch(data_ids, replicas)

    total_success = total_queries = total_messages = total_hops = 0
    refresh = min(300, max(20, n // 20))

    for r in range(1, n_rounds + 1):
        churn_advance(float(r), lam, mu)

        # Republish con la MISMA cadencia en baseline y tratamiento:
        # lo único que cambia entre ambos es el factor de replicación.
        if mode == "kademlia" and r % REPUBLISH_INTERVAL == 0:
            store_batch(data_ids, replicas)

        # Refresh de buckets en background (no se mide)
        if mode == "kademlia":
            warmup_traffic(refresh)

        live = live_indices()
        if len(live) < 2:
            continue

        for _ in range(min(n_queries, len(live))):
            qi = int(rng.choice(live))
            did = data_ids[int(rng.integers(0, n_queries))]
            if mode == "kademlia":
                found, msgs, hops = lookup_kademlia(qi, did)
            else:
                found, msgs, hops = lookup_flooding(qi, did)
            total_success += int(found)
            total_messages += msgs
            total_hops += hops
            total_queries += 1

    return {
        "n": n,
        "mode": mode,
        "churn_pct": churn_pct,
        "replication": with_replication,
        "success_rate": total_success / max(1, total_queries),
        "avg_messages": total_messages / max(1, total_queries),
        "avg_hops": total_hops / max(1, total_queries),
        "alive_frac": float(alive_arr.mean()),
        "availability_target": availability,
        "total_queries": total_queries,
    }

# ============================================================
# CLI
# ============================================================
def main():
    p = argparse.ArgumentParser(description="Simulador Kademlia vs Flooding")
    p.add_argument("--n", type=int, default=1000)
    p.add_argument("--mode", choices=["kademlia", "flooding"], default="kademlia")
    p.add_argument("--churn", type=float, default=2.0)
    p.add_argument("--replication", action="store_true")
    p.add_argument("--rounds", type=int, default=20)
    p.add_argument("--queries", type=int, default=30)
    p.add_argument("--repetitions", type=int, default=10)
    p.add_argument("--availability", type=float, default=0.9,
                   help="fracción viva en estado estacionario del proceso on/off")
    p.add_argument("--seed-base", type=int, default=20260)
    p.add_argument("--output", type=str, default="data/results.csv")
    args = p.parse_args()

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)

    rows = []
    for rep in range(args.repetitions):
        # La seed NO depende de mode ni de replication: con y sin replicación
        # ven la misma realización de churn y las mismas claves.
        seed = args.seed_base + 1_000_003 * args.n + 10_007 * int(args.churn * 100) + rep
        print(f"[rep {rep+1}/{args.repetitions}] N={args.n} {args.mode} "
              f"churn={args.churn}% rep={args.replication} seed={seed}", flush=True)
        t0 = time.time()
        res = run_scenario(args.n, args.mode, args.churn, args.replication,
                           args.queries, args.rounds, args.availability, seed)
        el = time.time() - t0
        res["repetition"] = rep
        res["elapsed_sec"] = el
        rows.append(res)
        print(f"  -> success={res['success_rate']:.3f} msgs={res['avg_messages']:.1f} "
              f"hops={res['avg_hops']:.2f} alive={res['alive_frac']:.3f} "
              f"time={el:.2f}s", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(args.output, index=False)
    print(f"\nGuardado en {args.output}\n=== RESUMEN ===")
    print(df.groupby(["mode", "replication"]).agg(
        success_mean=("success_rate", "mean"),
        success_std=("success_rate", "std"),
        msgs_mean=("avg_messages", "mean"),
        hops_mean=("avg_hops", "mean"),
        alive_mean=("alive_frac", "mean"),
    ).reset_index().to_string(index=False))


if __name__ == "__main__":
    main()
