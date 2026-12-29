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
        self.intersections = {}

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

    def intersection(self, a, b, shift=0):
        """Owners in both input subtrees have competing routes, regardless of path length."""
        if a is None or b is None:
            return None
        if a is b:
            return a
        key = a, b, shift
        if key not in self.intersections:
            left, right = self._children(a, shift), self._children(b, shift)
            parts = {}
            for digit in left.keys() & right.keys():
                part = self.intersection(left[digit], right[digit], shift + 4)
                if part is not None:
                    parts[digit] = part
            self.intersections[key] = _Set(parts) if parts else None
        return self.intersections[key]

    def discard(self, root, owner, shift=0):
        """Remove a direct owner from the private set, sharing every unaffected radix branch."""
        leaf = self.leaves[owner]
        if root is leaf:
            return None
        if not isinstance(root, _Set):
            return root
        digit = (leaf.index >> shift) & 15
        original = root.children.get(digit)
        remaining = self.discard(original, owner, shift + 4)
        if remaining is original:
            return root
        parts = root.children.copy()
        if remaining is None:
            del parts[digit]
        else:
            parts[digit] = remaining
        return _Set(parts) if parts else None

    def contains(self, root, owner):
        leaf, shift = self.leaves[owner], 0
        while isinstance(root, _Set):
            root = root.children.get((leaf.index >> shift) & 15)
            shift += 4
        return root is leaf


def _ports(index, leaves):
    """Fold reachability and competing routes together. At every join, inherit the two
    private sets and add the intersection of the two reachable sets.
    """
    while len(leaves) > 1:
        layer = []
        for i in range(0, len(leaves) - 1, 2):
            (left, a), (right, b) = leaves[i:i + 2]
            forks = index.union(index.union(a, b), index.intersection(left[0], right[0]))
            layer.append(((index.union(left[0], right[0]), left, right), forks))
        if len(leaves) % 2:
            layer.append(leaves[-1])
        leaves = layer
    return leaves[0] if leaves else ((None, None, None), None)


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
    """A private route costs one membership test. Otherwise every non-direct
    step is forced and each step produces one slot of the returned path.
    """
    if index.contains(private[op], owner):
        return None
    path = []
    while (op, owner) not in direct:
        choices = _viable(index, routes[op], owner)
        first = next(choices, None)
        assert first is not None and next(choices, None) is None, "unproved owner path"
        slot, op = first
        path.append(slot)
    path.append(direct[op, owner])
    return tuple(path)


def index_sources(batch, paths):
    """One reachability and non-transferability proof per DAG node, shared by every requested owner."""
    paths.clear()
    requests = dict.fromkeys((args[2], owner) for args, owner, _ in batch if args[2] is not owner)
    owners = {owner for _, owner in requests}
    index, edges, routes, direct, private = Index(), {}, {}, {}, {}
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
                    inputs.append(((routes[parent][0], i, parent), private[parent]))
            (root, left, right), forks = _ports(index, inputs)
            # Direct edges have a unique first shortest slot, even if an indirect route exists.
            for parent in seen & owners:
                forks = index.discard(forks, parent)
            private[node] = forks
            if node in owners:
                root = index.add(root, node)
            routes[node] = root, left, right

    for op, owner in requests:
        paths[op, owner] = _source(index, routes, direct, op, owner, private)
