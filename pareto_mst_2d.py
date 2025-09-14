"""
pareto_mst.py

Dynamic Pareto-optimal MST finder for graphs with two weights (w1, w2).

Requirements:
    pip install networkx matplotlib scipy

Usage:
    - Edit the `example_edges` (or build a graph loader) and run:
        python pareto_mst.py
"""

import networkx as nx
import matplotlib.pyplot as plt
import math
from scipy.spatial import ConvexHull
import numpy as np

def build_graph(edges, nodes=None):
    """
    Build an undirected NetworkX graph from edge tuples:
        edges: list of (u, v, w1, w2)
    nodes: optional iterable of nodes (if you want to include isolated nodes)
    """
    G = nx.Graph()
    if nodes:
        G.add_nodes_from(nodes)
    for u, v, w1, w2 in edges:
        # If multiple edges between same u,v appear, keep the smallest w1/w2? For now, overwrite.
        G.add_edge(u, v, w1=float(w1), w2=float(w2))
    return G

def compute_mst_totals(G, weight_attr='w1'):
    """
    Compute MST of G using 'weight_attr' as the edge weight for the MST algorithm.
    Return: (mst_graph, total_w1, total_w2, edge_list)
    edge_list is list of (u,v) in MST (undirected edges)
    """
    # check connectivity
    if not nx.is_connected(G):
        raise ValueError("Graph must be connected to compute an MST. Make sure your graph is connected.")
    mst = nx.minimum_spanning_tree(G, weight=weight_attr)
    total_w1 = 0.0
    total_w2 = 0.0
    edges = []
    for u, v in mst.edges():
        data = G[u][v]
        total_w1 += data['w1']
        total_w2 += data['w2']
        edges.append((u, v))
    return mst, total_w1, total_w2, edges

def scalarize_graph(G, lambda1, lambda2, out_attr='scalar_cost'):
    """
    Add an edge attribute to G named out_attr = lambda1 * w1 + lambda2 * w2
    (modifies a copy of G and returns it to avoid mutating original)
    """
    H = G.copy()
    for u, v, d in H.edges(data=True):
        d[out_attr] = lambda1 * d['w1'] + lambda2 * d['w2']
    return H

def nearly_equal_point(a, b, tol=1e-8):
    return abs(a - b) <= tol

def point_in_set(px, py, existing_points, tol=1e-8):
    """
    existing_points: list of (x,y) floats
    uses tolerance to check near-equality
    """
    for (ex, ey) in existing_points:
        if nearly_equal_point(px, ex, tol) and nearly_equal_point(py, ey, tol):
            return True
    return False

# ---------------------------
# Core iterative Pareto discovery
# ---------------------------

def find_pareto_msts(G, tol=1e-8, lambda1=1.0, verbose=False):
    """
    Iteratively find a set of MSTs that represent Pareto-optimal points in (total_w1, total_w2).
    Approach:
    - Start with T1 (min w1) and T2 (min w2).
    - For every pair (i,j) of discovered points, compute lambda2 as:
         lambda2 = (x_i - x_j) / (y_j - y_i)
      (this is the same formula used in your previous program; if denominator is zero, skip)
    - Scalarize the graph using (lambda1, lambda2) and compute MST. If the new point (x,y)
      is not already in the discovered set (within tol), add it.
    - Repeat until one full pass over pairs yields no new points.
    Returns:
      points: list of dicts { 'x': total_w1, 'y': total_w2, 'edges': [(u,v)...], 'lambda': (l1,l2) }
    """
    # T1 using w1
    _, x1, y1, e1 = compute_mst_totals(G, weight_attr='w1')
    # T2 using w2
    _, x2, y2, e2 = compute_mst_totals(G, weight_attr='w2')

    points = [
        {'x': x1, 'y': y1, 'edges': e1, 'lambda': (1.0, 0.0), 'label': 'T1'},
        {'x': x2, 'y': y2, 'edges': e2, 'lambda': (0.0, 1.0), 'label': 'T2'}
    ]

    if verbose:
        print("Initial points:")
        for p in points:
            print(p['label'], (p['x'], p['y']))

    changed = True
    iteration = 0
    # We'll use a list + check for uniqueness by coordinates (tol)
    while changed:
        iteration += 1
        changed = False
        current_snapshot = points.copy()
        n = len(current_snapshot)
        if verbose:
            print(f"\nIteration {iteration}, current #points = {n}")

        # generate pairs (i, j) over indices (i < j)
        for i in range(n):
            for j in range(i + 1, n):
                pi = current_snapshot[i]
                pj = current_snapshot[j]

                xi, yi = pi['x'], pi['y']
                xj, yj = pj['x'], pj['y']

                den = (yj - yi)
                if abs(den) <= tol:
                    # denominator zero -> can't compute lambda2 for this pair
                    if verbose:
                        print(f"  skip pair ({i},{j}) because denominator ~ 0 (y_j - y_i)")
                    continue

                lambda2 = (xi - xj) / den
                # optional: skip absurdly huge lambda2 (numerical instability)
                if not math.isfinite(lambda2) or abs(lambda2) > 1e12:
                    if verbose:
                        print(f"  computed lambda2 is not finite/too large: {lambda2}, skipping")
                    continue

                # Scalarize and compute MST
                H = scalarize_graph(G, lambda1, lambda2, out_attr='scalar_cost_pair')
                try:
                    _, x_new, y_new, edges_new = compute_mst_totals(H, weight_attr='scalar_cost_pair')
                except ValueError:
                    # graph disconnected - shouldn't happen since G was connected and scalarization doesn't change connectivity
                    continue

                # check uniqueness
                if not point_in_set(x_new, y_new, [(p['x'], p['y']) for p in points], tol=tol):
                    # Add new point
                    points.append({
                        'x': x_new,
                        'y': y_new,
                        'edges': edges_new,
                        'lambda': (lambda1, lambda2),
                        'label': f"T{len(points)+1}"
                    })
                    changed = True
                    if verbose:
                        print(f"  Added new point T{len(points)}: ({x_new:.6g}, {y_new:.6g}) via λ2={lambda2:.6g}")

        # loop continues if we added any new points this pass
    # finished
    # sort points by x (or by dominance) for nicer plotting
    points_sorted = sorted(points, key=lambda p: (p['x'], p['y']))
    return points_sorted

# ---------------------------
# Plotting
# ---------------------------

def plot_pareto_and_hull(points, show_graph_points=True):
    """
    points: list of dicts with 'x','y','label'
    """
    xs = [p['x'] for p in points]
    ys = [p['y'] for p in points]
    labels = [p.get('label', f"P{i}") for i, p in enumerate(points, 1)]

    plt.figure(figsize=(8, 6))
    plt.scatter(xs, ys, s=80)
    for i, txt in enumerate(labels):
        #plt.text(xs[i] + 0.05, ys[i], f"{txt} ({xs[i]:.2f},{ys[i]:.2f})")
        plt.text(xs[i]+0.05, ys[i],f"{txt}")

    # if at least 3 points, compute convex hull
    if len(points) >= 3:
        pts = np.array(list(zip(xs, ys)))
        hull = ConvexHull(pts)
        # Draw hull lines
        for simplex in hull.simplices:
            plt.plot(pts[simplex, 0], pts[simplex, 1], 'r--')
    elif len(points) == 2:
        plt.plot(xs, ys, 'r--')

    plt.xlabel("Total w1")
    plt.ylabel("Total w2")
    plt.title("Pareto points (Total w1 vs Total w2) with convex hull")
    plt.grid(True)
    plt.show()

# ---------------------------
# Example & Runner
# ---------------------------

import random

def make_connected_random_graph_unique(num_nodes, num_edges, seed=None):
    """
    Connected graph with continuous unique-ish weights to avoid denominator=0 in Pareto MST.
    """
    if seed is not None:
        random.seed(seed)
    if num_edges < num_nodes - 1:
        raise ValueError("num_edges must be >= num_nodes - 1")

    G = nx.Graph()
    G.add_nodes_from(range(1, num_nodes + 1))

    # First: random spanning tree
    remaining = list(G.nodes)
    random.shuffle(remaining)
    connected = {remaining.pop()}
    while remaining:
        u = random.choice(list(connected))
        v = remaining.pop()
        connected.add(v)
        w1 = random.uniform(5, 50)
        w2 = random.uniform(5, 50) + random.uniform(1e-6, 1e-4)  # jitter for uniqueness
        G.add_edge(u, v, w1=w1, w2=w2)

    # Then: add remaining edges
    while G.number_of_edges() < num_edges:
        u, v = random.sample(range(1, num_nodes + 1), 2)
        if G.has_edge(u, v):
            continue
        w1 = random.uniform(5, 50)
        w2 = random.uniform(5, 50) + random.uniform(1e-6, 1e-4)
        G.add_edge(u, v, w1=w1, w2=w2)

    return G

def main_example():
    G = make_connected_random_graph_unique(num_nodes=100, num_edges=random.randint(700, 800))
    # find pareto mst points
    points = find_pareto_msts(G, tol=1e-8, lambda1=1.0, verbose=True)

    print("\nFinal Pareto points found:")
    for idx, p in enumerate(points, 1):
        print(f"  {p.get('label','P'+str(idx))}: x (total w1) = {p['x']:.6g}, y (total w2) = {p['y']:.6g}, lambda={p['lambda']}")

    # Plot
    # Save only label, total_w1, total_w2 to txt file
    with open("pareto_points.txt", "w") as f:
        f.write("Label\tTotal_w1\tTotal_w2\n")
        for idx, p in enumerate(points, 1):
            label = p.get("label", f"P{idx}")
            f.write(f"{label}\t{p['x']:.6f}\t{p['y']:.6f}\n")

    plot_pareto_and_hull(points)


if __name__ == "__main__":
    main_example()


