# pareto_mst_3d_exact.py
import math
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from scipy.spatial import ConvexHull

# ----------------------------
# USER: choose or replace this graph with your edges
# (u, v, w1, w2, w3)
# ----------------------------
# Graph edges: (u, v, w1, w2, w3)

import random

# Parameters
num_nodes = 300  # between 300-400 nodes
num_edges = 800  # between 900-1000 edges
min_weight = 2
max_weight = 50

# Generate nodes
nodes = [f"N{i}" for i in range(num_nodes)]

# Generate edges with 3 random weights
edges_set = set()
edges = []
while len(edges) < num_edges:
    u, v = random.sample(nodes, 2)
    # avoid duplicate edges (undirected)
    if (u, v) in edges_set or (v, u) in edges_set:
        continue
    w1 = random.randint(min_weight, max_weight)
    w2 = random.randint(min_weight, max_weight)
    w3 = random.randint(min_weight, max_weight)
    edges.append((u, v, w1, w2, w3))
    edges_set.add((u, v))


# ----------------------------
# PARAMETERS
# ----------------------------
M = 10**9            # finite substitute for infinity
L1 = 1.0              # lambda1 fixed to 1
DET_TOL = 1e-12       # treat determinant below this as singular
LAMBDA_CAP = 1e12     # cap lambdas for numerical sanity
MAX_ITER = 1000        # safety cap

# ----------------------------
# Build graph (store original weights)
# ----------------------------
G = nx.Graph()
for u, v, w1, w2, w3 in edges:
    G.add_edge(u, v, w1=float(w1), w2=float(w2), w3=float(w3))

# Quick connectivity check
if not nx.is_connected(G):
    raise SystemExit("Graph must be connected. Make it connected and re-run.")

# ----------------------------
# Helper: compute MST totals for scalarized weights
# ----------------------------
def mst_totals_for_lambda(lambda1, lambda2, lambda3):
    # create scalar weight attribute (do not mutate original w1/w2/w3)
    for u, v, d in G.edges(data=True):
        d['scalar'] = lambda1 * d['w1'] + lambda2 * d['w2'] + lambda3 * d['w3']
    mst = nx.minimum_spanning_tree(G, weight='scalar')
    s1 = s2 = s3 = 0.0
    chosen_edges = []
    for u, v in mst.edges():
        s1 += G[u][v]['w1']
        s2 += G[u][v]['w2']
        s3 += G[u][v]['w3']
        chosen_edges.append((u, v))
    return (int(round(s1)), int(round(s2)), int(round(s3))), chosen_edges

# ----------------------------
# Helper: solve for lambda2, lambda3 using the 2x2 system (Cramer's via numpy)
# Using reference t_i, and equations:
#   (y_i-y_j)*l2 + (z_i-z_j)*l3 = x_j - x_i
#   (y_i-y_k)*l2 + (z_i-z_k)*l3 = x_k - x_i
# ----------------------------
def solve_lambdas_from_triplet(ti, tj, tk, tol=DET_TOL):
    xi, yi, zi = ti
    xj, yj, zj = tj
    xk, yk, zk = tk
    A = np.array([[yi - yj, zi - zj],
                  [yi - yk, zi - zk]], dtype=float)
    b = np.array([xj - xi, xk - xi], dtype=float)
    det = np.linalg.det(A)
    if abs(det) <= tol:
        return None  # singular or ill-conditioned
    sol = np.linalg.solve(A, b)  # [lambda2, lambda3]
    l2, l3 = float(sol[0]), float(sol[1])
    # sanity checks
    if (not math.isfinite(l2)) or (not math.isfinite(l3)):
        return None
    if abs(l2) > LAMBDA_CAP or abs(l3) > LAMBDA_CAP:
        return None
    return (l2, l3)

# ----------------------------
# Main iterative routine, following your replacement policy:
# Start seeds = [T1, T2, T3] where T1=(M,0,0), T2=(0,M,0), T3=(0,0,M).
# Then repeatedly:
#   solve lambdas from (t0, t1, t2) using t0 as reference,
#   scalarize, build MST -> new_t
#   if new_t already seen -> STOP
#   else append new_t to discovered set and rotate window to (t1, t2, new_t)
# ----------------------------
T1 = (M, 0, 0)
T2 = (0, M, 0)
T3 = (0, 0, M)

# discovered - keep insertion order
discovered = [T1, T2, T3]      # includes seeds (you can drop seeds later if you wish)
seen = set(discovered)

# working triple
tri = [T1, T2, T3]

iteration = 0
while True:
    iteration += 1
    ti, tj, tk = tri[0], tri[1], tri[2]
    solved = solve_lambdas_from_triplet(ti, tj, tk)
    if solved is None:
        print(f"[iter {iteration}] Triplet gave singular/ill-conditioned system -> stopping.")
        break
    lam2, lam3 = solved
    lam1 = L1
    # compute MST totals
    new_t, chosen_edges = mst_totals_for_lambda(lam1, lam2, lam3)
    # Print progress
    print(f"[iter {iteration}] tri={tri}  -> lambdas=({lam1:.6g}, {lam2:.6g}, {lam3:.6g})  -> new_t={new_t}")
    # duplication check
    if new_t in seen:
        print(f"[iter {iteration}] new_t {new_t} already seen -> STOPPING phase.")
        break
    # otherwise add & rotate: (t_j, t_k, new_t)
    discovered.append(new_t)
    seen.add(new_t)
    tri = [tri[1], tri[2], new_t]

print("\n=== Final discovered points (in order) ===")
for idx, p in enumerate(discovered, start=1):
    print(f"T{idx}: {p}")

# ----------------------------
# Plot: show only finite (non-infinite) discovered points for clarity
# ----------------------------
finite_pts = [p for p in discovered if all(abs(coord) < M for coord in p)]
if len(finite_pts) == 0:
    print("\nNo finite Pareto points found to plot.")
else:
    arr = np.array(finite_pts)
    fig = plt.figure(figsize=(8,6))
    ax = fig.add_subplot(111, projection='3d')
    ax.scatter(arr[:,0], arr[:,1], arr[:,2], s=80)

    for i, p in enumerate(finite_pts, start=1):
        ax.text(p[0], p[1], p[2], f"T{discovered.index(p)+1}")

    # draw convex hull if possible
    if len(finite_pts) >= 4:
        hull = ConvexHull(arr)
        for simplex in hull.simplices:
            ax.plot(arr[simplex,0], arr[simplex,1], arr[simplex,2], 'k-')
        # filled faces (transparent)
        from mpl_toolkits.mplot3d.art3d import Poly3DCollection
        faces = Poly3DCollection(arr[hull.simplices], alpha=0.25)
        ax.add_collection3d(faces)

    ax.set_xlabel("W1")
    ax.set_ylabel("W2")
    ax.set_zlabel("W3")
    ax.set_title("Discovered (finite) Pareto Points")
    plt.show()
