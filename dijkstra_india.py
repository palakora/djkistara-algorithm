import heapq
from collections import defaultdict

# ─────────────────────────────────────────────
#  GRAPH DATA  —  30 major Indian cities
#  Edge weights = approximate road distance (km)
# ─────────────────────────────────────────────

CITIES = {
    'DEL': 'Delhi',
    'MUM': 'Mumbai',
    'BLR': 'Bangalore',
    'CHE': 'Chennai',
    'HYD': 'Hyderabad',
    'KOL': 'Kolkata',
    'AHM': 'Ahmedabad',
    'PUN': 'Pune',
    'JAI': 'Jaipur',
    'LUC': 'Lucknow',
    'KAN': 'Kanpur',
    'NAG': 'Nagpur',
    'PAT': 'Patna',
    'IND': 'Indore',
    'BHO': 'Bhopal',
    'VIS': 'Visakhapatnam',
    'VAD': 'Vadodara',
    'SUR': 'Surat',
    'AGR': 'Agra',
    'CHA': 'Chandigarh',
    'AMA': 'Amritsar',
    'JOD': 'Jodhpur',
    'KOC': 'Kochi',
    'COI': 'Coimbatore',
    'MAD': 'Madurai',
    'BHU': 'Bhubaneswar',
    'RAN': 'Ranchi',
    'GUW': 'Guwahati',
    'JAM': 'Jammu',
    'SRI': 'Srinagar',
}

EDGES = [
    ('DEL', 'AGR', 233), ('DEL', 'JAI', 281), ('DEL', 'CHA', 265),
    ('DEL', 'LUC', 554), ('DEL', 'KAN', 488), ('DEL', 'AMA', 450),
    ('AGR', 'LUC', 337), ('AGR', 'JAI', 238), ('AGR', 'BHO', 592), ('AGR', 'KAN', 268),
    ('JAI', 'JOD', 342), ('JAI', 'AHM', 658), ('JAI', 'IND', 590), ('JAI', 'BHO', 556),
    ('CHA', 'AMA', 229), ('CHA', 'JAM', 296),
    ('AMA', 'JAM', 219), ('JAM', 'SRI', 258),
    ('LUC', 'KAN',  82), ('LUC', 'PAT', 554), ('LUC', 'IND', 618),
    ('KAN', 'PAT', 550),
    ('PAT', 'KOL', 597), ('PAT', 'RAN', 331),
    ('KOL', 'BHU', 440), ('KOL', 'RAN', 387), ('KOL', 'GUW', 1020),
    ('BHU', 'RAN', 378), ('BHU', 'VIS', 458),
    ('RAN', 'NAG', 640),
    ('GUW', 'PAT', 985),
    ('MUM', 'PUN', 148), ('MUM', 'SUR', 285), ('MUM', 'AHM', 524), ('MUM', 'NAG', 854),
    ('PUN', 'HYD', 564), ('PUN', 'NAG', 700), ('PUN', 'IND', 535),
    ('SUR', 'AHM', 256), ('SUR', 'VAD', 150),
    ('AHM', 'VAD', 114), ('AHM', 'IND', 452), ('AHM', 'JOD', 607),
    ('VAD', 'IND', 340),
    ('IND', 'BHO', 190), ('IND', 'NAG', 547),
    ('BHO', 'NAG', 343), ('BHO', 'HYD', 697),
    ('NAG', 'HYD', 503), ('NAG', 'VIS', 594),
    ('HYD', 'BLR', 570), ('HYD', 'CHE', 624), ('HYD', 'VIS', 626),
    ('BLR', 'CHE', 346), ('BLR', 'KOC', 545), ('BLR', 'COI', 370), ('BLR', 'MAD', 459),
    ('CHE', 'COI', 488), ('CHE', 'MAD', 462), ('CHE', 'VIS', 792),
    ('COI', 'MAD', 218), ('COI', 'KOC', 213),
    ('MAD', 'KOC', 460),
    ('JOD', 'AHM', 607),
]


def build_graph(edges):
    """Build undirected weighted adjacency list from edge list."""
    graph = defaultdict(list)
    for u, v, w in edges:
        graph[u].append((v, w))
        graph[v].append((u, w))
    return graph


def dijkstra(graph, source, cities):
    """
    Dijkstra's algorithm (Uniform-Cost Search).

    Uses a min-heap priority queue.
    At each step, the node with the smallest accumulated
    road distance is expanded first — this is the
    'best-first' property that guarantees optimality.

    Returns:
        dist  — shortest distance from source to every node
        prev  — predecessor map for path reconstruction
    """
    INF = float('inf')
    dist = {city: INF for city in cities}
    prev = {city: None for city in cities}
    dist[source] = 0

    # heap entries: (current_cost, node)
    heap = [(0, source)]

    visited = set()

    while heap:
        cost, u = heapq.heappop(heap)

        if u in visited:
            continue          # already settled with a shorter path
        visited.add(u)

        for v, weight in graph[u]:
            new_cost = cost + weight
            if new_cost < dist[v]:
                dist[v] = new_cost
                prev[v] = u
                heapq.heappush(heap, (new_cost, v))

    return dist, prev


def reconstruct_path(prev, source, target):
    """Walk the predecessor map backwards to get the full path."""
    path = []
    node = target
    while node is not None:
        path.append(node)
        node = prev[node]
    path.reverse()
    if path and path[0] == source:
        return path
    return []          # target unreachable


def format_path(path, cities):
    """Convert code list to readable city names."""
    return ' → '.join(cities[code] for code in path)


# ─────────────────────────────────────────────
#  DISPLAY HELPERS
# ─────────────────────────────────────────────

W = 80          # total line width
COL1 = 22       # city name column
COL2 = 12       # distance column
COL3 = 46       # path column

def divider(char='─'):
    print(char * W)

def header(text):
    divider('═')
    print(f"  {text}")
    divider('═')

def print_all_distances(dist, prev, source, cities):
    """Pretty-print a full distance table from the source."""
    src_name = cities[source]
    header(f"Dijkstra's Algorithm  |  Source: {src_name}")

    print(f"  {'City':<{COL1}} {'Distance':>{COL2}}   Path")
    divider()

    reachable   = [(d, code) for code, d in dist.items() if d < float('inf') and code != source]
    unreachable = [code for code, d in dist.items() if d == float('inf')]

    # Source row
    print(f"  {src_name:<{COL1}} {'0 km':>{COL2}}   (source)")

    for d, code in sorted(reachable):
        name  = cities[code]
        path  = reconstruct_path(prev, source, code)
        pstr  = format_path(path, cities)
        dist_str = f"{d:,} km"
        # wrap long paths
        if len(pstr) > COL3:
            parts = pstr.split(' → ')
            lines = []
            line  = ''
            for p in parts:
                candidate = line + (' → ' if line else '') + p
                if len(candidate) <= COL3:
                    line = candidate
                else:
                    lines.append(line)
                    line = p
            if line:
                lines.append(line)
            print(f"  {name:<{COL1}} {dist_str:>{COL2}}   {lines[0]}")
            for extra in lines[1:]:
                print(f"  {'':<{COL1}} {'':{COL2}}   {extra}")
        else:
            print(f"  {name:<{COL1}} {dist_str:>{COL2}}   {pstr}")

    if unreachable:
        divider()
        print(f"  Unreachable: {', '.join(cities[c] for c in unreachable)}")

    divider()
    print(f"  Total cities reached: {len(reachable) + 1} / {len(cities)}")
    divider('═')


def print_single_path(dist, prev, source, target, cities):
    """Pretty-print result for a specific source → target query."""
    src_name = cities[source]
    tgt_name = cities[target]
    header(f"Shortest Path  |  {src_name}  →  {tgt_name}")

    if dist[target] == float('inf'):
        print(f"  No road connection found between {src_name} and {tgt_name}.")
    else:
        path     = reconstruct_path(prev, source, target)
        path_str = format_path(path, cities)
        hops     = len(path) - 1

        print(f"  Distance  : {dist[target]:,} km")
        print(f"  Hops      : {hops} city stop{'s' if hops != 1 else ''}")
        print()
        print(f"  Route     : {path_str}")
        print()
        print(f"  Step-by-step:")
        for i in range(len(path) - 1):
            a, b = path[i], path[i+1]
            seg  = dist[b] if prev[b] == a else None
            # find edge weight
            edge_w = next((w for v, w in graph[a] if v == b), '?')
            print(f"    {i+1:2}. {cities[a]:<20}  ──({edge_w:>4} km)──▶  {cities[b]}")

    divider('═')


# ─────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────

if __name__ == '__main__':
    graph = build_graph(EDGES)

    # ── Example 1: All distances from Delhi ──────────────────────
    dist, prev = dijkstra(graph, 'DEL', CITIES)
    print_all_distances(dist, prev, 'DEL', CITIES)

    print()

    # ── Example 2: Specific path — Hyderabad → Guwahati ─────────
    dist2, prev2 = dijkstra(graph, 'HYD', CITIES)
    print_single_path(dist2, prev2, 'HYD', 'GUW', CITIES)

    print()

    # ── Example 3: Specific path — Srinagar → Kochi ─────────────
    dist3, prev3 = dijkstra(graph, 'SRI', CITIES)
    print_single_path(dist3, prev3, 'SRI', 'KOC', CITIES)

    print()

    # ── Example 4: All distances from Mumbai ─────────────────────
    dist4, prev4 = dijkstra(graph, 'MUM', CITIES)
    print_all_distances(dist4, prev4, 'MUM', CITIES)
