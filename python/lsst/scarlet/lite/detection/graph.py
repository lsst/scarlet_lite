# This file is part of scarlet_lite.
#
# Developed for the LSST Data Management System.
# This product includes software developed by the LSST Project
# (https://www.lsst.org).
# See the COPYRIGHT file at the top-level directory of this distribution
# for details of code ownership.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

from __future__ import annotations

__all__ = ["COUNT_COVERS_MAX", "COUNT_COVERS_MAX_NODES", "RADIUS_RULES", "SEARCH_CAP"]

import sys

import numpy as np
from scipy.sparse import csr_array
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .schema import COMPONENT_DTYPE, PAIR_DTYPE

# The PAIR_DTYPE field that decides whether a pair is close enough to link,
# for each value of ``radius_rule``.
RADIUS_RULES = {"min": "within_min", "max": "within_max"}


# Minimum covers are only counted for components this small, and at most this
# many of them.
COUNT_COVERS_MAX_NODES = 12
COUNT_COVERS_MAX = 100
SEARCH_CAP = 100_000


def _build_pairs(positions: np.ndarray, link_radius: np.ndarray, radius_rule: str) -> np.ndarray:
    """Find every pair of positions within the largest link radius.

    Parameters
    ----------
    positions :
        The unique positions with dtype `POSITION_DTYPE`.
    link_radius :
        The linking radius in pixels of a position in each template.
    radius_rule :
        Which link radius of a pair bounds its separation, a key of
        `RADIUS_RULES`.

    Returns
    -------
    pairs :
        The pairs with dtype `PAIR_DTYPE`, sorted by ``(i, j)`` with
        ``i < j``.

    Notes
    -----
    Two positions are linked if they are within the link radius and share no
    plane (template and band). Two peaks in one plane each rise at least
    ``kappa`` sigma above the saddle between them (see
    ``_find_peak_candidates``), so they are distinct sources however close
    they are.
    """
    if len(positions) < 2:
        return np.zeros(0, dtype=PAIR_DTYPE)
    yx = np.column_stack([positions["y"], positions["x"]]).astype(float)
    radii = np.asarray(link_radius, dtype=float)[positions["template"]]
    ij = cKDTree(yx).query_pairs(float(radii.max()), output_type="ndarray")
    ij = ij[np.lexsort((ij[:, 1], ij[:, 0]))]
    i, j = ij[:, 0], ij[:, 1]
    flags = positions["plane_flags"]

    pairs = np.zeros(len(ij), dtype=PAIR_DTYPE)
    pairs["i"] = i
    pairs["j"] = j
    pairs["distance"] = np.hypot(yx[i, 0] - yx[j, 0], yx[i, 1] - yx[j, 1])
    pairs["shares_plane"] = (flags[i] & flags[j]) != 0
    pairs["within_min"] = pairs["distance"] <= np.minimum(radii[i], radii[j])
    pairs["within_max"] = pairs["distance"] <= np.maximum(radii[i], radii[j])
    pairs["linked"] = pairs[RADIUS_RULES[radius_rule]] & ~pairs["shares_plane"]
    return pairs


def _full_cliques(neighbors: list[int], clique: list[int], sizes: list[int]) -> list[int]:
    """Cliques that a node is adjacent to every member of, in ascending order.

    Parameters
    ----------
    neighbors :
        The neighbors of the node.
    clique :
        The clique of every node, ``-1`` if unassigned.
    sizes :
        The number of members of each clique.

    Returns
    -------
    cliques :
        The cliques the node could join.
    """
    counts: dict[int, int] = {}
    for u in neighbors:
        g = clique[u]
        if g >= 0:
            counts[g] = counts.get(g, 0) + 1
    return sorted(g for g, count in counts.items() if count == sizes[g])


def _greedy_independent_set(adjacency: list[list[int]], order: list[int]) -> int:
    """Size of a greedy independent set, visiting nodes in ``order``.

    Parameters
    ----------
    adjacency :
        The neighbors of each node.
    order :
        The order in which nodes are offered to the set.

    Returns
    -------
    size :
        The number of nodes in the set.

    Notes
    -----
    Two adjacent nodes (positions) can never be in the same clique (peak),
    so the size of any independent set is a lower bound on the number of
    cliques.
    """
    chosen = [False] * len(adjacency)
    for v in order:
        if not any(chosen[u] for u in adjacency[v]):
            chosen[v] = True
    return sum(chosen)


def _greedy_cover(adjacency: list[list[int]], order: list[int]) -> list[int]:
    """Cover a graph with cliques greedily, visiting nodes in ``order``.

    Parameters
    ----------
    adjacency :
        The neighbors of each node.
    order :
        The order in which nodes are assigned.

    Returns
    -------
    clique :
        The clique of each node. Each node joins the first clique it is
        adjacent to every member of, or opens a new one.
    """
    clique = [-1] * len(adjacency)
    sizes: list[int] = []
    for v in order:
        # Every eligible clique is the clique of a neighbor that is already
        # assigned, so it indexes ``sizes``. The first node has no assigned
        # neighbor and opens clique 0.
        eligible = _full_cliques(adjacency[v], clique, sizes)
        if eligible:
            clique[v] = eligible[0]
            sizes[eligible[0]] += 1
        else:
            clique[v] = len(sizes)
            sizes.append(1)
    return clique


def _search_covers(
    adjacency: list[list[int]],
    order: list[int],
    max_cliques: int,
    max_visits: int,
    max_covers: int,
) -> tuple[list[list[int]], int, bool]:
    """Search for covers of a graph by at most ``k`` cliques.

    Parameters
    ----------
    adjacency :
        The neighbors of each node.
    order :
        The order in which nodes are assigned.
    max_cliques :
        The maximum number of cliques.
    max_visits :
        Stop after visiting this many nodes.
    max_covers :
        Stop after finding this many covers.

    Returns
    -------
    covers :
        The clique of each node, for each cover found.
    n_visited :
        The number of nodes visited.
    cap_hit :
        `True` if the search stopped at ``max_visits`` before finishing.

    Notes
    -----
    A depth-first search that assigns the nodes in ``order``: each node may
    join any clique it is adjacent to every member of, or open a new one
    while fewer than ``max_cliques`` exist. Cliques are numbered in the order
    they are opened, so every partition is reached by exactly one path.
    The stack is explicit because components can be far deeper than the
    recursion limit.
    """
    n = len(order)
    clique = [-1] * n
    sizes: list[int] = []
    covers: list[list[int]] = []

    def options(v: int) -> list[int]:
        eligible = _full_cliques(adjacency[v], clique, sizes)
        if len(sizes) < max_cliques:
            eligible.append(len(sizes))
        # Options are popped from the end, so the oldest clique is tried first.
        return eligible[::-1]

    def unassign(v: int) -> None:
        g = clique[v]
        clique[v] = -1
        sizes[g] -= 1
        if sizes[g] == 0:
            # Only the newest clique can empty, since later ones were opened
            # deeper in the search and have already been unwound.
            sizes.pop()

    stack = [options(order[0])]
    n_visited = 1
    while stack:
        depth = len(stack) - 1
        if not stack[-1]:
            stack.pop()
            if depth > 0:
                unassign(order[depth - 1])
            continue
        v = order[depth]
        g = stack[-1].pop()
        if g == len(sizes):
            sizes.append(1)
        else:
            sizes[g] += 1
        clique[v] = g
        if depth + 1 == n:
            covers.append(clique.copy())
            if len(covers) >= max_covers:
                return covers, n_visited, False
            unassign(v)
            continue
        if n_visited >= max_visits:
            return covers, n_visited, True
        n_visited += 1
        stack.append(options(order[depth + 1]))
    return covers, n_visited, False


def _cover_component(
    adjacency: list[list[int]],
    plane_bound: int,
    search_cap: int,
    count_covers: bool,
) -> tuple[list[int], dict[str, int | bool]]:
    """Find a minimum clique cover of one connected component.

    Parameters
    ----------
    adjacency :
        The neighbors of each node.
    plane_bound :
        The largest number of nodes that share a plane. They are pairwise
        unlinked, so this is a lower bound on the cover.
    search_cap :
        The number of nodes the exact search may visit, summed over every
        ``k`` it tries.
    count_covers :
        Count the distinct minimum covers of a small component.
        This is a diagnostic that should always be ``False`` in production.

    Returns
    -------
    clique :
        The clique of each node.
    stats :
        The values of the `COMPONENT_DTYPE` fields.

    Notes
    -----
    Finding the true clique cover is an NP-hard problem, so this function uses
    a combination of greedy heuristics and exact search within a limited search
    cap to find a minimum cover for small components.

    Many of the functions called iterate over lists, as there are typically
    only 2 or 3 members of a clique, and rarely more than 5, even in a
    a crowded field and they require sequential updates that can not be
    vectorized.
    """
    n = len(adjacency)
    order = sorted(range(n), key=lambda v: (len(adjacency[v]), v))
    # The independent set is a lower bound on the number of cliques,
    # as no two nodes in an independent set can be in the same clique.
    # However, it is dependent on the order of nodes considered and is
    # not guaranteed to be the maximum.
    # It's a cheap way to get a lower bound that might be higher than the
    # number of components.
    lower = max(_greedy_independent_set(adjacency, order), plane_bound)

    # Estimate the upper bound on the number of cliques using a greedy cover.
    clique = _greedy_cover(adjacency, order)
    upper = max(clique) + 1
    max_cliques = upper
    n_visited = 0
    cap_hit = False
    for trial in range(lower, upper):
        if n_visited >= search_cap:
            cap_hit = True
            break
        # Try an exact search for a minimum clique cover
        covers, visited, cap_hit = _search_covers(adjacency, order, trial, search_cap - n_visited, 1)
        n_visited += visited
        if covers:
            # A valid cover was found, so update the clique and the maximum
            # number of cliques.
            clique = covers[0]
            max_cliques = trial
            break
        if cap_hit:
            break
    n_min_covers = -1
    if count_covers and n <= COUNT_COVERS_MAX_NODES and not cap_hit:

        covers, _, _ = _search_covers(adjacency, order, max_cliques, sys.maxsize, COUNT_COVERS_MAX)
        n_min_covers = len(covers)
    stats: dict[str, int | bool] = {
        "lower_bound": lower,
        "upper_bound": upper,
        "k": max_cliques,
        "search_ran": lower < upper,
        "n_visited": n_visited,
        "cap_hit": cap_hit,
        "n_min_covers": n_min_covers,
    }
    return clique, stats


def _max_shared_plane(plane_flags: np.ndarray, component: np.ndarray, n_components: int) -> np.ndarray:
    """Largest number of positions in each component that share a plane.

    Parameters
    ----------
    plane_flags :
        The plane bitmask of each position.
    component :
        The component of each position.
    n_components :
        The number of components.

    Returns
    -------
    count :
        The count for each component.
    """
    flags = plane_flags.astype(np.int64)
    count = np.zeros(n_components, dtype=int)
    n_bits = int(flags.max()).bit_length() if len(flags) else 0
    for bit in range(n_bits):
        has_plane = ((flags >> bit) & 1).astype(bool)
        count = np.maximum(count, np.bincount(component[has_plane], minlength=n_components))
    return count


def _clique_cover(
    plane_flags: np.ndarray,
    edges: np.ndarray,
    search_cap: int = 100_000,
    count_covers: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Partition the position graph into a minimum number of cliques.

    Parameters
    ----------
    plane_flags :
        The plane bitmask of each position, used for a lower bound.
    edges :
        The linked pairs, with shape ``(n_edges, 2)``.
    search_cap :
        The number of nodes the exact search may visit in a component.
    count_covers :
        Count the distinct minimum covers of components with at most
        `COUNT_COVERS_MAX_NODES` nodes, up to `COUNT_COVERS_MAX`.

    Returns
    -------
    clique :
        The clique (peak) of each position. Cliques are numbered in the
        order of their first member.
    component :
        The connected component of each position, numbered in the
        order of their first member. A component is a set of linked positions
        that is split into one or more peaks (cliques).
    components :
        One row per component with dtype `COMPONENT_DTYPE`.

    Notes
    -----
    A missing edge is evidence of two sources, so every peak is a clique and
    the number of peaks is the size of the minimum clique cover. Each
    connected component is covered on its own. A complete component is a
    single clique. Otherwise nodes are visited fewest neighbors first (ties by
    index) to build a greedy cover, an upper bound, and a greedy independent
    set, which together with ``plane_flags`` gives a lower bound. When the
    bounds differ, ``_search_covers`` tries each ``k`` from the lower bound
    up. If it hits ``search_cap`` the greedy cover is kept and ``cap_hit`` is
    set.
    """
    n = len(plane_flags)
    i, j = edges[:, 0], edges[:, 1]
    # The adjacency array needs both directions for each edge, meaning we need
    # i, j and j, i. We do this by concatenating them and switching the
    # order.
    # The format of a CSR array has three attributes:
    # - `data`: the non-zero values of the array. In this case all True.
    # - `indices`: the column indices of the non-zero elements. These are in
    #   the same order as the `data` array, arranged row by row, and by
    #   increasing column within each row (after `sort_indices`).
    # - `indptr`: points to the start of each row in the `indices` and `data`
    #   arrays. It has one entry per position plus a final entry marking the
    #   end of the last row, so the neighbors of position ``v`` are
    #   ``indices[indptr[v]:indptr[v + 1]]``. A row with no non-zero
    #   elements has ``indptr[v] == indptr[v + 1]``.
    adjacency = csr_array(
        (np.ones(2 * len(edges), dtype=bool), (np.concatenate([i, j]), np.concatenate([j, i]))),
        shape=(n, n),
    )
    adjacency.sort_indices()
    indptr, indices = adjacency.indptr, adjacency.indices

    # Split the graph into components.
    # Each component is at a minimum a single peak.
    n_components, component = connected_components(adjacency, directed=False)
    # Count the number of nodes and edges in each component.
    sizes = np.bincount(component, minlength=n_components)
    n_edges = np.bincount(component[i], minlength=n_components)
    # The largest number of positions in each component that share a single
    # (scale, band) plane. Positions in the same plane are always distinct,
    # so this gives us a lower bound on the number of peaks (cliques) in the
    # component.
    plane_bound = _max_shared_plane(plane_flags, component, n_components)

    components = np.zeros(n_components, dtype=COMPONENT_DTYPE)
    components["n_nodes"] = sizes
    complete = n_edges == sizes * (sizes - 1) // 2
    components["lower_bound"] = 1
    components["upper_bound"] = 1
    # Number of cliques (peaks) that each component is divided into.
    components["k"] = 1
    components["n_min_covers"] = -1
    if count_covers:
        components["n_min_covers"][complete & (sizes <= COUNT_COVERS_MAX_NODES)] = 1

    # Nodes (positions) grouped by component, in index order within each one.
    by_component = np.argsort(component, kind="stable")
    # Starts gives the starting index of each component in the sorted array
    # of nodes, so component `c`'s nodes are
    # `by_component[starts[c] : starts[c + 1]]`.
    starts = np.concatenate([[0], np.cumsum(sizes)])
    local = np.empty(n, dtype=int)
    # The local index of each node (candidate) within its component.
    local[by_component] = np.arange(n) - starts[component[by_component]]
    # The local clique index of each node within its component.
    local_clique = np.zeros(n, dtype=int)
    for c in np.flatnonzero(~complete):
        nodes = by_component[starts[c] : starts[c + 1]]
        # The local indices of the neighbors of each node
        # These are the other positions that can potentially be merged
        # with the node.
        neighbors = [local[indices[indptr[v] : indptr[v + 1]]].tolist() for v in nodes]
        # Subdivide the component into cliques (peaks), where each clique is
        # a set of nodes all connected to each other.
        component_clique, stats = _cover_component(neighbors, int(plane_bound[c]), search_cap, count_covers)
        local_clique[nodes] = component_clique
        for name, value in stats.items():
            components[name][c] = value

    # The starting offset of each component's cliques in the raw numbering,
    # where cliques are numbered component by component.
    offsets = np.cumsum(components["k"]) - components["k"]
    # A unique but not yet ordered clique label for each position
    raw_position_cliques = offsets[component] + local_clique
    n_cliques = int(components["k"].sum())
    # Determine the first occurrence of each clique in the global ordering.
    first = np.full(n_cliques, n, dtype=int)
    np.minimum.at(first, raw_position_cliques, np.arange(n))
    # The global index of each clique, determined by the first occurrence
    # of any of its nodes.
    global_clique = np.empty(n_cliques, dtype=int)
    global_clique[np.argsort(first)] = np.arange(n_cliques)
    # The clique that each position (node) belongs to.
    clique = global_clique[raw_position_cliques]
    return clique, component, components


def _link_fractions(
    clique: np.ndarray, edges: np.ndarray, n_cliques: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Measure how strongly each position links to the other cliques.

    Parameters
    ----------
    clique :
        The clique of each position.
    edges :
        The linked pairs, with shape ``(n_edges, 2)``.
    n_cliques :
        The number of cliques.

    Returns
    -------
    n_linked :
        The number of cliques the position is adjacent to every member of,
        counting its own.
    ambiguous :
        `True` where ``n_linked > 1``: the position could move to another
        clique without breaking it.
    max_fraction :
        The largest fraction of another clique's members the position is
        adjacent to, ``0`` if none.
    max_clique :
        The clique of ``max_fraction`` (the lowest id on a tie), ``-1`` if
        none.
    """
    n = len(clique)
    n_linked = np.ones(n, dtype=int)
    max_fraction = np.zeros(n)
    max_clique = np.full(n, -1, dtype=int)
    # Edges are not directed and only stored once.
    # We concatenate to give us both directions.
    # Note that positions with multiple edges will appear multiple times.
    node = np.concatenate([edges[:, 0], edges[:, 1]]).astype(np.int64)
    # We swap the edge order in the concatenate, so each node is paired
    # with its linked partner. `other` is the clique of the partner node,
    # which tells us which cliques each node's partners belong to.
    other = clique[np.concatenate([edges[:, 1], edges[:, 0]])]
    # If the node and its partner are in the same clique,
    # the link carries no information so we ignore those.
    keep = other != clique[node]
    # Pack each (position, foreign clique) pair into one integer.
    # This works because other < n_cliques.
    # np.unique counts how many members of that clique the position is
    # linked to.
    key, count = np.unique(node[keep] * n_cliques + other[keep], return_counts=True)
    if len(key) == 0:
        # This happens if each component has only a single clique (peak)
        # or if there are no edges at all.
        return n_linked, n_linked > 1, max_fraction, max_clique
    # Unpack the position and its partner's clique from the key.
    node, other = np.divmod(key, n_cliques)
    # The number of members in the partner's clique of each pair.
    size = np.bincount(clique, minlength=n_cliques)[other]
    fraction = count / size
    # A position linked to every member of a foreign clique could join
    # that clique.
    n_linked += np.bincount(node[count == size], minlength=n)

    # lexsort uses its last key first: group by position, then descending
    # fraction, then the lowest clique id on a tie.
    order = np.lexsort((other, -fraction, node))
    # The first row of each position's run is its strongest foreign clique.
    first = np.ones(len(order), dtype=bool)
    first[1:] = node[order[1:]] != node[order[:-1]]
    best = order[first]
    # Positions with no foreign links are absent from node and keep the
    # defaults.
    max_fraction[node[best]] = fraction[best]
    max_clique[node[best]] = other[best]
    return n_linked, n_linked > 1, max_fraction, max_clique
