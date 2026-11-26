"""
Simulador Kademlia vs Flooding — SOR2 UNGS 2026
Autor: Franco Mendoza

Versión FINAL con todas las correcciones del profesor:
  1. Replicación: 'Rellenar hasta k' para evitar acumulación sin destruir copias buenas.
  2. Generadores: Escenarios pre-generados para reproducibilidad exacta.
  3. Flooding: Republicación periódica con k=1.
  4. Saltos: Contador real de iteraciones ejecutadas.
  5. Buckets: Validación de IDs tras reincorporación de nodos.
  6. Métrica: avg_copies (copias vivas efectivas).
  7. Aclaración: STORE usa conocimiento global; costo medido es búsqueda.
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
    diff = targets[:, None, :] ^ candidates[None, :, :]
    M, N, _ = diff.shape
    padded = np.zeros((M, N, 24), dtype=np.uint8)
    padded[:, :, :20] = diff
    w = padded.view(">u8").reshape(M, N, 3)
    return w[:, :, 0], w[:, :, 1], w[:, :, 2]

def order_by_xor(target: np.ndarray, cand_ids: np.ndarray) -> np.ndarray:
    w0, w1, w2 = xor_words(target.reshape(1, -1), cand_ids)
    return np.lexsort((w2[0], w1[0], w0[0]))

def prefix_bucket(a: np.ndarray, b: np.ndarray) -> int:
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
        if node_idx in self.entries:
            self.entries.remove(node_idx)
            self.entries.append(node_idx)
            return
        if len(self.entries) < self.max_size:
            self.entries.append(node_idx)
            return
        for j, e in enumerate(self.entries):
            if not all_nodes[e].alive:
                self.entries[j] = node_idx
                return

    def remove(self, node_idx: int):
        if node_idx in self.entries:
            self.entries.remove(node_idx)

    def validate_entries(self):
        self.entries = [
            e for e in self.entries
            if all_nodes[e].alive and np.array_equal(all_node_ids[e], all_nodes[e].node_id)
        ]

# ============================================================
# NODOS
# ============================================================
@dataclass
class KademliaNode:
    idx: int
    node_id: np.ndarray
    buckets: List[KBucket] = field(default_factory=list)
    storage: Dict[bytes, Tuple[bytes, int]] = field(default_factory=dict)
    alive: bool = True

    def __post_init__(self):
        self.buckets = [KBucket() for _ in range(ID_BITS)]

    def update_routing(self, other_idx: int, other_id: np.ndarray):
        if not self.alive or other_idx == self.idx:
            return
        self.buckets[prefix_bucket(self.node_id, other_id)].add(other_idx)

    def forget(self, other_idx: int, other_id: np.ndarray):
        self.buckets[prefix_bucket(self.node_id, other_id)].remove(other_idx)

    def validate_buckets(self):
        for b in self.buckets:
            b.validate_entries()

    def find_closest_known(self, target_id: np.ndarray, k: int = K) -> List[int]:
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
    storage: Dict[bytes, Tuple[bytes, int]] = field(default_factory=dict)
    alive: bool = True

# ============================================================
# ESTADO GLOBAL
# ============================================================
all_nodes: List = []
all_node_ids: np.ndarray = np.zeros((0, 20), dtype=np.uint8)
rng: np.random.Generator = np.random.default_rng(0)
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
def init_network(n: int, mode: str, node_ids: np.ndarray):
    global all_nodes, all_node_ids, alive_arr
    all_node_ids = node_ids.copy()
    all_nodes = []
    alive_arr = np.ones(n, dtype=bool)

    if mode == "kademlia":
        for i in range(n):
            all_nodes.append(KademliaNode(i, node_ids[i]))
        for i in range(n):
            for j in rng.integers(0, n, size=BOOTSTRAP_CONTACTS):
                if int(j) != i:
                    all_nodes[i].update_routing(int(j), node_ids[int(j)])
    else:
        for i in range(n):
            all_nodes.append(FloodingNode(i, node_ids[i]))
        for i in range(n):
            nb = rng.choice(n, size=min(FLOODING_FANOUT + 3, n), replace=False)
            all_nodes[i].neighbors = [int(j) for j in nb if int(j) != i]
            for j in all_nodes[i].neighbors:
                if i not in all_nodes[j].neighbors:
                    all_nodes[j].neighbors.append(i)

# ============================================================
# STORE (Batch con lógica de 'Rellenar hasta k')
# ============================================================
def store_batch(data_ids: np.ndarray, replicas: int, current_round: int):
    """
    ACLARACIÓN: STORE utiliza conocimiento global de la topología para colocar
    las claves. El costo medido corresponde a las búsquedas, no al mantenimiento.
    """
    w0, w1, w2 = xor_words(data_ids, all_node_ids)
    dead = ~alive_arr
    w0[:, dead] = w1[:, dead] = w2[:, dead] = np.iinfo(np.uint64).max

    for q in range(len(data_ids)):
        h = key_of(data_ids[q])
        
        # 1. Contar copias vivas actuales
        current_copies = []
        for node in all_nodes:
            if node.alive and h in node.storage:
                current_copies.append(node.idx)
        
        # 2. Si ya tenemos suficientes, no hacemos nada (evita acumulación)
        if len(current_copies) >= replicas:
            continue
        
        # 3. Agregar solo las que faltan
        k_needed = replicas - len(current_copies)
        order = np.lexsort((w2[q], w1[q], w0[q]))
        added = 0
        for idx in order:
            idx = int(idx)
            if alive_arr[idx] and idx not in current_copies:
                all_nodes[idx].storage[h] = (b"value", current_round)
                added += 1
                if added >= k_needed:
                    break

def count_live_copies(data_ids: np.ndarray) -> float:
    total_copies = 0
    for data_id in data_ids:
        h = key_of(data_id)
        for node in all_nodes:
            if node.alive and h in node.storage:
                total_copies += 1
    return total_copies / max(1, len(data_ids))

# ============================================================
# LOOKUP KADEMLIA
# ============================================================
def lookup_kademlia(qidx: int, target: np.ndarray) -> Tuple[bool, int, int]:
    h = key_of(target)
    q = all_nodes[qidx]
    if not q.alive: return False, 0, 0
    if h in q.storage: return True, 0, 0

    known = set(q.find_closest_known(target, K))
    if not known: return False, 0, 0
    contacted, messages, hops_executed = set(), 0, 0

    def closest(pool, limit):
        lst = [i for i in pool if alive_arr[i]]
        if not lst: return []
        order = order_by_xor(target, all_node_ids[lst])
        return [lst[i] for i in order[:limit]]

    for hop in range(1, MAX_LOOKUP_ITER + 1):
        top_k = closest(known, K)
        if not top_k: break
        if all(c in contacted for c in top_k): break
        batch = [c for c in top_k if c not in contacted][:ALPHA]
        if not batch: break

        hops_executed = hop
        for nxt in batch:
            contacted.add(nxt); messages += 1
            node = all_nodes[nxt]
            if not node.alive:
                q.forget(nxt, all_node_ids[nxt]); continue
            q.update_routing(nxt, all_node_ids[nxt])
            node.update_routing(qidx, all_node_ids[qidx])
            if h in node.storage: return True, messages + 1, hop
            messages += 1
            for c in node.find_closest_known(target, K):
                if alive_arr[c]:
                    known.add(c); q.update_routing(c, all_node_ids[c])
        if len(known) > 4 * K: known = set(closest(known, 2 * K))

    return False, messages, hops_executed

def warmup_traffic(n_queries: int):
    live = live_indices()
    if len(live) < 2: return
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
    if not q.alive: return False, 0, 0
    if h in q.storage: return True, 0, 0

    messages, visited = 0, {qidx}
    frontier, max_hop = [(qidx, FLOODING_TTL)], 0
    while frontier:
        nxt = []
        for cur, ttl in frontier:
            if ttl <= 0 or not all_nodes[cur].alive: continue
            for nb in all_nodes[cur].neighbors:
                if nb in visited: continue
                visited.add(nb); messages += 1
                if not alive_arr[nb]: continue
                max_hop = max(max_hop, FLOODING_TTL - ttl + 1)
                if h in all_nodes[nb].storage: return True, messages, max_hop
                nxt.append((nb, ttl - 1))
        frontier = nxt
    return False, messages, max_hop

# ============================================================
# REPUBLISH FLOODING
# ============================================================
def republish_flooding(data_ids: np.ndarray, current_round: int):
    if len(data_ids) == 0: return
    w0, w1, w2 = xor_words(data_ids, all_node_ids)
    dead = ~alive_arr
    w0[:, dead] = w1[:, dead] = w2[:, dead] = np.iinfo(np.uint64).max

    for q in range(len(data_ids)):
        h = key_of(data_ids[q])
        # Contar copias
        current_copies = [node.idx for node in all_nodes if node.alive and h in node.storage]
        if len(current_copies) >= 1: continue # Baseline k=1
        
        order = np.lexsort((w2[q], w1[q], w0[q]))
        for idx in order:
            idx = int(idx)
            if alive_arr[idx] and idx not in current_copies:
                all_nodes[idx].storage[h] = (b"value", current_round)
                break

# ============================================================
# CHURN CONTINUO
# ============================================================
def churn_init(lam: float, mu: float, t_fail_pre: np.ndarray, t_rec_pre: np.ndarray):
    global t_fail, t_rec
    t_fail = t_fail_pre.copy()
    t_rec = t_rec_pre.copy()

def churn_advance(t_end: float, lam: float, mu: float):
    global alive_arr
    due = np.where((alive_arr & (t_fail <= t_end)) | (~alive_arr & (t_rec <= t_end)))[0]
    live = live_indices()
    for i in due:
        i = int(i); node = all_nodes[i]
        while True:
            if alive_arr[i]:
                if t_fail[i] > t_end: break
                t = t_fail[i]; alive_arr[i] = False; node.alive = False
                t_rec[i] = t + rng.exponential(1.0 / mu)
            else:
                if t_rec[i] > t_end: break
                t = t_rec[i]
                new_id = rng.integers(0, 256, size=20, dtype=np.uint8)
                node.node_id = new_id; all_node_ids[i] = new_id
                node.storage.clear(); alive_arr[i] = True; node.alive = True
                if isinstance(node, KademliaNode):
                    node.buckets = [KBucket() for _ in range(ID_BITS)]
                    if len(live) > 0:
                        for j in rng.choice(live, size=min(BOOTSTRAP_CONTACTS, len(live)), replace=False):
                            j = int(j)
                            if j != i and alive_arr[j]: node.update_routing(j, all_node_ids[j])
                t_fail[i] = t + rng.exponential(1.0 / lam)

def validate_all_buckets():
    for node in all_nodes:
        if node.alive and isinstance(node, KademliaNode): node.validate_buckets()

# ============================================================
# PRE-GENERACIÓN DE ESCENARIOS
# ============================================================
def generate_scenario(n: int, churn_pct: float, availability: float, n_queries: int, n_rounds: int, seed: int) -> Dict:
    scenario_rng = np.random.default_rng(seed)
    node_ids = scenario_rng.integers(0, 256, size=(n, 20), dtype=np.uint8)
    lam = churn_pct / 100.0; mu = lam * availability / (1.0 - availability)
    t_fail = scenario_rng.exponential(1.0 / lam, size=n)
    t_rec = np.full(n, np.inf)
    data_ids = scenario_rng.integers(0, 256, size=(n_queries, 20), dtype=np.uint8)
    queries = []
    for r in range(1, n_rounds + 1):
        for _ in range(n_queries):
            q_idx = scenario_rng.integers(0, n); d_idx = scenario_rng.integers(0, n_queries)
            queries.append((r, int(q_idx), int(d_idx)))
    return {'node_ids': node_ids, 't_fail': t_fail, 't_rec': t_rec, 'data_ids': data_ids, 'queries': queries}

# ============================================================
# ESCENARIO
# ============================================================
def run_scenario(n: int, mode: str, churn_pct: float, with_replication: bool, scenario: Dict, availability: float) -> Dict:
    global rng
    seed = scenario['seed']; rng = np.random.default_rng(seed + 1_000_000_000)
    lam = churn_pct / 100.0; mu = lam * availability / (1.0 - availability)
    replicas = K if with_replication else 1
    node_ids = scenario['node_ids']; t_fail_pre = scenario['t_fail']; t_rec_pre = scenario['t_rec']
    data_ids = scenario['data_ids']; queries = scenario['queries']
    n_rounds = scenario['n_rounds']; n_queries = scenario['n_queries']

    init_network(n, mode, node_ids); churn_init(lam, mu, t_fail_pre, t_rec_pre)
    if mode == "kademlia": warmup_traffic(min(2000, 2 * n))
    store_batch(data_ids, replicas, current_round=0)

    total_success = total_queries = total_messages = total_hops = 0
    refresh = min(300, max(20, n // 20))

    for r in range(1, n_rounds + 1):
        churn_advance(float(r), lam, mu)
        if mode == "kademlia": validate_all_buckets()
        
        if r % REPUBLISH_INTERVAL == 0:
            if mode == "kademlia": store_batch(data_ids, replicas, current_round=r)
            elif mode == "flooding": republish_flooding(data_ids, current_round=r)
        
        if mode == "kademlia": warmup_traffic(refresh)
        live = live_indices()
        if len(live) < 2: continue

        for (qr, q_idx, d_idx) in queries:
            if qr != r or q_idx not in live: continue
            did = data_ids[d_idx]
            if mode == "kademlia": found, msgs, hops = lookup_kademlia(q_idx, did)
            else: found, msgs, hops = lookup_flooding(q_idx, did)
            total_success += int(found); total_messages += msgs; total_hops += hops; total_queries += 1

    return {
        "n": n, "mode": mode, "churn_pct": churn_pct, "replication": with_replication,
        "success_rate": total_success / max(1, total_queries),
        "avg_messages": total_messages / max(1, total_queries),
        "avg_hops": total_hops / max(1, total_queries),
        "avg_copies": count_live_copies(data_ids),
        "alive_frac": float(alive_arr.mean()), "availability_target": availability, "total_queries": total_queries,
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
    p.add_argument("--availability", type=float, default=0.9)
    p.add_argument("--seed-base", type=int, default=20260)
    p.add_argument("--output", type=str, default="data/results.csv")
    args = p.parse_args()
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)

    rows = []
    for rep in range(args.repetitions):
        seed = args.seed_base + 1_000_003 * args.n + 10_007 * int(args.churn * 100) + rep
        scenario = generate_scenario(args.n, args.churn, args.availability, args.queries, args.rounds, seed)
        scenario['seed'] = seed; scenario['n_rounds'] = args.rounds; scenario['n_queries'] = args.queries

        print(f"[rep {rep+1}/{args.repetitions}] N={args.n} {args.mode} churn={args.churn}% rep={args.replication} seed={seed}", flush=True)
        t0 = time.time()
        res = run_scenario(args.n, args.mode, args.churn, args.replication, scenario, args.availability)
        el = time.time() - t0; res["repetition"] = rep; res["elapsed_sec"] = el; rows.append(res)
        print(f"  -> success={res['success_rate']:.3f} msgs={res['avg_messages']:.1f} hops={res['avg_hops']:.2f} copies={res['avg_copies']:.2f} alive={res['alive_frac']:.3f} time={el:.2f}s", flush=True)

    df = pd.DataFrame(rows); df.to_csv(args.output, index=False)
    print(f"\nGuardado en {args.output}\n=== RESUMEN ===")
    print(df.groupby(["mode", "replication"]).agg(
        success_mean=("success_rate", "mean"), success_std=("success_rate", "std"),
        msgs_mean=("avg_messages", "mean"), hops_mean=("avg_hops", "mean"),
        copies_mean=("avg_copies", "mean"), alive_mean=("alive_frac", "mean"),
    ).reset_index().to_string(index=False))

if __name__ == "__main__":
    main()
