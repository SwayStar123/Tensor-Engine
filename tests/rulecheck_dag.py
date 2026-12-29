"""Immutable read sets shared between chart proofs and shortest input-path discovery.

The leaves are interned facts. A radix node has at most 16 children and a path has at most
16 digits (one machine-sized ordinal per distinct fact). A union copies only changed spines,
not the inherited sets. Equal facts and repeated unions share storage, including on diamonds.
"""


class _Set:
    def __init__(self, children):
        self.children = children
        self.size = sum(child.size for child in children.values())

    def __iter__(self):
        for child in self.children.values():
            yield from child


class _Leaf:
    size = 1

    def __init__(self, index, fact):
        self.index = index
        self.fact = fact

    def __iter__(self):
        yield self.fact


class Index:
    def __init__(self):
        self.leaves = {}
        self.unions = {}

    def add(self, root, fact):
        if fact not in self.leaves:
            self.leaves[fact] = _Leaf(len(self.leaves), fact)
        return self.union(root, self.leaves[fact])

    @staticmethod
    def _children(root, shift):
        if isinstance(root, _Leaf):
            return {(root.index >> shift) & 15: root}
        return root.children

    def union(self, a, b, shift=0):
        if a is None:
            return b
        if b is None or a is b:
            return a
        if a.size < b.size:
            a, b = b, a
        key = a, b, shift
        if key not in self.unions:
            children = self._children(a, shift).copy()
            for digit, part in self._children(b, shift).items():
                children[digit] = self.union(children.get(digit), part, shift + 4)
            combined = _Set(children)
            self.unions[key] = a if combined.size == a.size else combined
        return self.unions[key]

    def _contains(self, root, fact):
        leaf = self.leaves[fact]
        shift = 0
        while isinstance(root, _Set):
            root = root.children.get((leaf.index >> shift) & 15)
            shift += 4
        return root is leaf

    def relevant(self, root, wanted):
        """Intersect the stored subtree with the requests, iterating the smaller collection."""
        if root is not None:
            if root.size < len(wanted):
                yield from (fact for fact in root if fact in wanted)
            else:
                yield from (fact for fact in wanted if self._contains(root, fact))


def index_sources(batch, paths):
    """Memoise each (node, requested ancestor) once, even across distinct consumers.

    First compute which requested owners are reachable at every producer. Route demands down
    the DAG only to children containing that owner. Then choose one shortest next hop in input
    order, constructing full paths only for pairs actually read. No BFS per consumer or owner.
    """
    paths.clear()
    requests, owners = set(), set()
    for args, owner, _ in batch:
        if owner is not args[2]:
            requests.add((args[2], owner))
            owners.add(owner)

    index, edges, present = Index(), {}, {}
    stack = [(op, False) for op, _ in requests]
    while stack:
        node, returned = stack.pop()
        if node in present:
            continue
        if not returned:
            edges[node] = [(i, t.producer) for i, t in enumerate(node.inputs) if t.producer is not None]
            stack.append((node, True))
            stack.extend((parent, False) for _, parent in edges[node] if parent not in present)
        else:
            reachable = index.add(None, node) if node in owners else None
            for _, parent in edges[node]:
                reachable = index.union(reachable, present[parent])
            present[node] = reachable

    wanted = {node: set() for node in present}
    for op, owner in requests:
        wanted[op].add(owner)
    candidates = {}
    for node in reversed(present):
        wanted[node].discard(node)
        for i, parent in edges[node]:
            for owner in index.relevant(present[parent], wanted[node]):
                wanted[parent].add(owner)
                candidates.setdefault((node, owner), []).append((i, parent))

    links = {}
    for (node, owner), choices in reversed(candidates.items()):
        links[node, owner] = min((1 if parent is owner else 1 + links[parent, owner][0], i, parent)
                                 for i, parent in choices)
    for op, owner in requests:
        assert (op, owner) in links, "unencoded owner"
        indices, node = [], op
        while node is not owner:
            _, i, node = links[node, owner]
            indices.append(i)
        paths[op, owner] = tuple(indices)
