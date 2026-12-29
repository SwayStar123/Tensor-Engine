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

    def contains(self, root, owner):
        leaf, shift = self.leaves[owner], 0
        while isinstance(root, _Set):
            root = root.children.get((leaf.index >> shift) & 15)
            shift += 4
        return root is leaf


def _ports(index, leaves):
    """Balanced input routing. A slot subtree can be discarded iff it cannot contain this owner."""
    while len(leaves) > 1:
        layer = []
        for i in range(0, len(leaves) - 1, 2):
            left, right = leaves[i:i + 2]
            layer.append((index.union(left[0], right[0]), left, right))
        if len(leaves) % 2:
            layer.append(leaves[-1])
        leaves = layer
    return leaves[0] if leaves else (None, None, None)


def _viable(index, ports, owner):
    pending = [ports]
    while pending:
        root, a, b = pending.pop()
        if index.contains(root, owner):
            if isinstance(a, int):
                yield a, b
            else:
                pending.extend((b, a))


def _source(index, routes, direct, op, owner, private):
    """Prove a transferable shortest path, or require a witness specific to this owner pair.

    A direct edge is always shortest. Otherwise the only viable input is forced. At
    a genuine fork we do not search for a convenient representative: evidence for
    another pair may not transfer. The port index finds the first TWO viable inputs,
    even at high fan-in. Parallel edges to the same parent keep the earliest slot.
    """
    path, prefix = [], []
    while (op, owner) not in direct:
        if (op, owner) in private:
            break
        prefix.append((op, owner))
        choices = _viable(index, routes[op], owner)
        first = next(choices, None)
        assert first is not None, "unencoded owner"
        if next(choices, None) is not None:
            break
        slot, op = first
        path.append(slot)
    else:
        path.append(direct[op, owner])
        return tuple(path)
    # A fork below a forced hop is still a fork for that hop's consumer. Retain
    # the proof, not a path: each request still needs its own concrete witness.
    private.update(prefix)
    return None


def index_sources(batch, paths):
    """One immutable reachability DAG independent of distances. Charge only the
    forced prefix of each request, never a search of its reachable subgraph.
    """
    paths.clear()
    requests = dict.fromkeys((args[2], owner) for args, owner, _ in batch if args[2] is not owner)
    owners = {owner for _, owner in requests}
    index, edges, routes, direct = Index(), {}, {}, {}
    stack = [(op, False) for op, _ in requests]
    while stack:
        node, returned = stack.pop()
        if node in routes:
            continue
        if not returned:
            edges[node] = [(i, t.producer) for i, t in enumerate(node.inputs) if t.producer is not None]
            stack.append((node, True))
            stack.extend((parent, False) for _, parent in edges[node] if parent not in routes)
        else:
            inputs, seen = [], set()
            for i, parent in edges.pop(node):
                if parent in seen:
                    continue
                seen.add(parent)
                if parent in owners:
                    direct.setdefault((node, parent), i)
                if routes[parent][0] is not None:
                    inputs.append((routes[parent][0], i, parent))
            root, left, right = _ports(index, inputs)
            if node in owners:
                root = index.add(root, node)
            routes[node] = root, left, right

    private = set()
    for op, owner in requests:
        paths[op, owner] = _source(index, routes, direct, op, owner, private)
