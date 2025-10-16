# transport_network.py

"""

Transport network algorithms (KT3)

- TransportGraph: Dijkstra, Bellman-Ford, Floyd-Warshall

- NetworkOptimizer: Kruskal and Prim MSTs (interpreting routes as undirected for MST)

- Demo with sample inputs from the task

"""

from typing import Dict, List, Tuple, Any, Optional

import heapq

import math

INF = float('inf')

class TransportGraph:

    """

    Представление ориентированного графа (вершины = станции, ребра = маршруты с весами).

    Для MST (минимального остова) использует неориентированную интерпретацию ребер.

    """

    def __init__(self):

        # adjacency: node -> dict(neighbor -> weight)

        self.adj: Dict[str, Dict[str, float]] = {}

        self.stations_set = set()

    def add_station(self, name: str):

        """Добавляет станцию (вершину)."""

        if name not in self.adj:

            self.adj[name] = {}

        self.stations_set.add(name)

    def add_route(self, frm: str, to: str, weight: float):

        """

        Добавляет ориентированное ребро frm -> to с весом weight.

        (Для MST ребра будут рассматриваться как неориентированные).

        """

        self.add_station(frm)

        self.add_station(to)

        self.adj[frm][to] = weight

    def _all_stations(self) -> List[str]:

        return sorted(list(self.stations_set))

    # ---------------------

    # Dijkstra

    # ---------------------

    def shortest_path_Dijkstra(self, start: str) -> Dict[str, float]:

        """

        Dijkstra: кратчайшие расстояния от start до всех остальных.

        Работает только при неотрицательных весах.

        Возвращает словарь station -> distance (INF, если недостижима).

        """

        dist: Dict[str, float] = {node: INF for node in self._all_stations()}

        if start not in self.stations_set:

            raise ValueError(f"Start station '{start}' not in graph.")

        dist[start] = 0.0

        heap = [(0.0, start)]

        while heap:

            d, u = heapq.heappop(heap)

            if d > dist[u]:

                continue

            for v, w in self.adj.get(u, {}).items():

                nd = d + w

                if nd < dist[v]:

                    dist[v] = nd

                    heapq.heappush(heap, (nd, v))

        return dist

    # ---------------------

    # Bellman-Ford

    # ---------------------

    def shortest_path_BellmanFord(self, start: str) -> Tuple[Optional[Dict[str, float]], bool]:

        """

        Bellman-Ford: кратчайшие расстояния от start до всех остальных.

        Возвращает (distances_dict, has_negative_cycle)

        - distances_dict is None if a negative cycle reachable from start exists.

        - has_negative_cycle == True -> negative cycle detected (affecting reachable nodes)

        """

        nodes = self._all_stations()

        n = len(nodes)

        index = {node: i for i, node in enumerate(nodes)}

        if start not in self.stations_set:

            raise ValueError(f"Start station '{start}' not in graph.")

        dist = {node: INF for node in nodes}

        dist[start] = 0.0

        # Collect edges list for relaxation

        edges: List[Tuple[str, str, float]] = []

        for u in self.adj:

            for v, w in self.adj[u].items():

                edges.append((u, v, w))

        # Relax edges n-1 times

        for _ in range(n - 1):

            updated = False

            for u, v, w in edges:

                if dist[u] != INF and dist[u] + w < dist[v]:

                    dist[v] = dist[u] + w

                    updated = True

            if not updated:

                break

        # Check for negative cycles reachable from start

        has_neg_cycle = False

        for u, v, w in edges:

            if dist[u] != INF and dist[u] + w < dist[v]:

                has_neg_cycle = True

                break

        if has_neg_cycle:

            # Following common practice: return None or partial distances plus flag.

            return None, True

        return dist, False

    # ---------------------

    # Floyd-Warshall

    # ---------------------

    def all_pairs_shortest_paths_FloydWarshall(self) -> Tuple[List[List[float]], List[str]]:

        """

        Floyd-Warshall: матрица всех кратчайших путей.

        Возвращает (dist_matrix, nodes_list) где dist_matrix[i][j] = distance nodes[i] -> nodes[j]

        Если нет пути, значение = INF.

        """

        nodes = self._all_stations()

        n = len(nodes)

        idx = {node: i for i, node in enumerate(nodes)}

        # initialize distance matrix

        dist = [[INF] * n for _ in range(n)]

        for i in range(n):

            dist[i][i] = 0.0

        # fill edges

        for u in self.adj:

            for v, w in self.adj[u].items():

                ui, vi = idx[u], idx[v]

                # If multiple edges, choose minimal

                if w < dist[ui][vi]:

                    dist[ui][vi] = w

        # Floyd-Warshall core

        for k in range(n):

            for i in range(n):

                # small optimization

                if dist[i][k] == INF:

                    continue

                for j in range(n):

                    nd = dist[i][k] + dist[k][j]

                    if nd < dist[i][j]:

                        dist[i][j] = nd

        return dist, nodes

    # ---------------------

    # Helper used by MST: produce undirected edge list (unique pairs with minimal weight)

    # ---------------------

    def undirected_edges(self) -> List[Tuple[str, str, float]]:

        """

        Возвращает список неориентированных ребер в формате (u, v, weight),

        где для пары (u,v) берётся минимальный вес, если ребро задано в обоих направлениях.

        """

        weights = {}  # frozenset({u,v}) -> weight

        for u in self.adj:

            for v, w in self.adj[u].items():

                if u == v:

                    continue

                key = frozenset([u, v])

                if key not in weights or w < weights[key]:

                    weights[key] = w

        edges = []

        for key, w in weights.items():

            u, v = tuple(key)

            edges.append((u, v, w))

        return edges

# ---------------------

# NetworkOptimizer (MST: Kruskal and Prim)

# ---------------------

class NetworkOptimizer:

    def __init__(self, graph: TransportGraph):

        self.graph = graph

    # ---------- Kruskal ----------

    def minimum_spanning_tree_Kruskal(self) -> Tuple[List[Tuple[str, str, float]], float]:

        """

        Возвращает список рёбер MST и их суммарный вес используя алгоритм Крускала.

        Если граф несвязный, возвращает минимальное остовное лесо (forest) и суммарный вес.

        """

        # Union-Find (Disjoint Set)

        parent = {}

        rank = {}

        def make_set(x):

            parent[x] = x

            rank[x] = 0

        def find(x):

            while parent[x] != x:

                parent[x] = parent[parent[x]]

                x = parent[x]

            return x

        def union(x, y):

            rx, ry = find(x), find(y)

            if rx == ry:

                return False

            if rank[rx] < rank[ry]:

                parent[rx] = ry

            else:

                parent[ry] = rx

                if rank[rx] == rank[ry]:

                    rank[rx] += 1

            return True

        nodes = self.graph._all_stations()

        for node in nodes:

            make_set(node)

        edges = self.graph.undirected_edges()

        # sort by weight

        edges_sorted = sorted(edges, key=lambda e: e[2])

        mst_edges: List[Tuple[str, str, float]] = []

        total_weight = 0.0

        for u, v, w in edges_sorted:

            if union(u, v):

                mst_edges.append((u, v, w))

                total_weight += w

        return mst_edges, total_weight

    # ---------- Prim ----------

    def minimum_spanning_tree_Prim(self, start: Optional[str] = None) -> Tuple[List[Tuple[str, str, float]], float]:

        """

        Алгоритм Прима: возвращает список рёбер MST и их суммарный вес.

        Если граф несвязный — вернёт минимальное остовное лесо (MST каждой компоненты).

        start: начальная вершина для прима; если None — берётся по порядку.

        """

        nodes = self.graph._all_stations()

        if not nodes:

            return [], 0.0

        # We'll build adjacency for undirected edges (use minimal weight for pair)

        undirected = {}

        for u, v, w in self.graph.undirected_edges():

            undirected.setdefault(u, []).append((v, w))

            undirected.setdefault(v, []).append((u, w))

        visited = set()

        mst_edges: List[Tuple[str, str, float]] = []

        total_weight = 0.0

        # We'll run Prim for each component (to cover disconnected graphs)

        starts = [start] if start is not None else nodes

        used_starts = set()

        for s in starts:

            if s in used_starts:

                continue

            if s not in undirected:

                # isolated node

                used_starts.add(s)

                visited.add(s)

                continue

            if s in visited:

                continue

            # prime from s

            used_starts.add(s)

            visited.add(s)

            # min-heap of candidate edges (weight, from, to)

            heap = []

            for v, w in undirected.get(s, []):

                heapq.heappush(heap, (w, s, v))

            while heap:

                w, u, v = heapq.heappop(heap)

                if v in visited:

                    continue

                # take edge u-v

                visited.add(v)

                mst_edges.append((u, v, w))

                total_weight += w

                # add edges from v

                for nxt, nw in undirected.get(v, []):

                    if nxt not in visited:

                        heapq.heappush(heap, (nw, v, nxt))

        return mst_edges, total_weight

# ---------------------

# Demo / example usage

# ---------------------

def demo_sample_routes():

    print("=== Demo: sample stations/routes ===")

    stations = ["A", "B", "C", "D"]

    routes = [("A", "B", 4), ("A", "C", 2), ("B", "C", 1), ("B", "D", 5), ("C", "D", 8)]

    g = TransportGraph()

    for s in stations:

        g.add_station(s)

    for u, v, w in routes:

        # treat routes as bidirectional in this example? original data looks undirected;

        # but we'll add both directions to model typical roads (bidirectional).

        g.add_route(u, v, w)

        g.add_route(v, u, w)

    # Dijkstra from "A"

    dijkstra_dist = g.shortest_path_Dijkstra("A")

    print("Dijkstra distances from A:")

    for k in sorted(dijkstra_dist):

        val = dijkstra_dist[k]

        print(f"  {k}: {val if val != INF else 'INF'}")

    # Expected: A:0, B:3 (A->C->B), C:2, D:8

    # Bellman-Ford from "A"

    bf_dist, has_neg = g.shortest_path_BellmanFord("A")

    if has_neg:

        print("Bellman-Ford: обнаружен отрицательный цикл, результаты невалидны.")

    else:

        print("Bellman-Ford distances from A:")

        for k in sorted(bf_dist):

            print(f"  {k}: {bf_dist[k] if bf_dist[k] != INF else 'INF'}")

    # MST via Kruskal & Prim

    optimizer = NetworkOptimizer(g)

    mst_kruskal, weight_k = optimizer.minimum_spanning_tree_Kruskal()

    print("\nMST (Kruskal):")

    for u, v, w in mst_kruskal:

        print(f"  ({u}, {v}) weight={w}")

    print(f"Total weight (Kruskal): {weight_k}")

    mst_prim, weight_p = optimizer.minimum_spanning_tree_Prim(start="A")

    print("\nMST (Prim):")

    for u, v, w in mst_prim:

        print(f"  ({u}, {v}) weight={w}")

    print(f"Total weight (Prim): {weight_p}")

def demo_floyd_8x8():

    """

    Демонстрация Floyd-Warshall на примере 8x8 матрицы из постановки.

    Символ '-' означает отсутствие прямого ребра (INF).

    """

    print("\n=== Demo: Floyd-Warshall on 8x8 example ===")

    nodes = [

        "Центр. вокзал",

        "Пл. Ленина",

        "Автостанция-1",

        "Университет",

        "Вокзал-Северный",

        "Автостанция-2",

        "Парковая",

        "Портовая"

    ]

    # matrix given in task; '-' means no direct route

    raw = [

        [0, 1.2, 3.5, "-", 4.0, "-", "-", "-"],

        [1.2, 0, 2.1, 0.8, "-", 3.0, 1.5, "-"],

        [3.5, 2.1, 0, "-", "-", 5.4, "-", 4.2],

        ["-", 0.8, "-", 0, 2.7, 1.9, "-", "-"],

        [4.0, "-", "-", 2.7, 0, "-", 3.3, 6.0],

        ["-", 3.0, 5.4, 1.9, "-", 0, 2.5, "-"],

        ["-", 1.5, "-", "-", 3.3, 2.5, 0, "-"],

        ["-", "-", 4.2, "-", 6.0, "-", "-", 0]

    ]

    g = TransportGraph()

    for n in nodes:

        g.add_station(n)

    # Add directed edges for defined numeric entries (we'll assume undirected where matrix symmetric by design)

    n = len(nodes)

    for i in range(n):

        for j in range(n):

            val = raw[i][j]

            if val == "-" or val is None:

                continue

            # we add directed edge i->j with weight val

            if isinstance(val, (int, float)):

                g.add_route(nodes[i], nodes[j], float(val))

            else:

                # try convert

                try:

                    g.add_route(nodes[i], nodes[j], float(val))

                except Exception:

                    continue

    # Run Floyd-Warshall

    dist_matrix, order = g.all_pairs_shortest_paths_FloydWarshall()

    # Pretty print matrix (rounded to 2 decimals or INF)

    print("Nodes order:")

    for i, node in enumerate(order):

        print(f"  {i}: {node}")

    print("\nAll-pairs shortest path matrix (rows -> from, cols -> to):")

    print("    " + "  ".join([f"{i:2d}" for i in range(len(order))]))

    for i in range(len(order)):

        row = []

        for j in range(len(order)):

            d = dist_matrix[i][j]

            if d == INF:

                row.append(" INF")

            else:

                row.append(f"{d:5.2f}")

        print(f"{i:2d}: " + " ".join(row))

if __name__ == "__main__":

    demo_sample_routes()

    demo_floyd_8x8()
