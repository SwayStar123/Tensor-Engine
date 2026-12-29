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


class _Route:
    """A lazy common path prefix on a whole owner map. Concatenation is a rope, never a path copy."""
    def __init__(self, tree, length=0, prefix=None):
        self.tree, self.length, self.prefix = tree, length, prefix
        self.parts = None

    def before(self, suffix):
        if not self.length:
            return suffix
        if not suffix.length:
            return _Route(suffix.tree, self.length, self.prefix)
        return _Route(suffix.tree, self.length + suffix.length, (self.prefix, suffix.prefix))

    def children(self, shift):
        if isinstance(self.tree, _Leaf):
            return {(self.tree.index >> shift) & 3: self}
        if self.parts is None:
            self.parts = {digit: self.before(part) for digit, part in self.tree.items()}
        return self.parts

    def slots(self, leaf):
        node, shift = self, 0
        while True:
            pending = [node.prefix]
            while pending:
                part = pending.pop()
                if isinstance(part, tuple):
                    a, b = part
                    pending.extend((b, a))
                elif part is not None:
                    yield part
            if isinstance(node.tree, _Leaf):
                assert node.tree is leaf, "unencoded owner"
                return
            node = node.tree.get((leaf.index >> shift) & 3)
            assert node is not None, "unencoded owner"
            shift += 2


def _shortest(a, b, memo, shift=0):
    """Pointwise minimum. Combine input maps in port order; on a tie keep the earlier prefix."""
    if a is None:
        return b
    if a.tree is b.tree:
        # The suffix is shared for every key. Neither route can win on only part of the subtree.
        return a if a.length <= b.length else b
    # Map identities include the full prefixes (hence relative length), operand order
    # captures the left-on-tie rule. Cache interior joins as well as root joins.
    key = a, b, shift
    if key not in memo:
        left, right = a.children(shift), b.children(shift)
        merged = left | right
        for digit in left.keys() & right.keys():
            merged[digit] = _shortest(left[digit], right[digit], memo, shift + 2)
        memo[key] = a if merged == left else b if merged == right else _Route(merged)
    return memo[key]


def index_sources(batch, paths):
    """One topological route map per shared subgraph. No per-consumer or per-owner search.

    Every path starts with an input edge then an optimal path in that input's map, or is empty
    at the owner itself. Extend a whole map by one edge in O(1). A merge descends only overlapping
    radix prefixes and reuses a shared suffix wholesale. Expand ropes only for emitted paths.
    """
    paths.clear()
    requests, owners = set(), {}
    for args, owner, _ in batch:
        if owner is not args[2]:
            requests.add((args[2], owner))
            if owner not in owners:
                owners[owner] = _Leaf(len(owners), owner)

    routes, edges, extensions, merges = {}, {}, {}, {}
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
            route = _Route(owners[node]) if node in owners else None
            for i, parent in edges.pop(node):
                suffix = routes[parent]
                if suffix is not None:
                    if (i, suffix) not in extensions:
                        extensions[i, suffix] = _Route(None, 1, i).before(suffix)
                    route = _shortest(route, extensions[i, suffix], merges)
            routes[node] = route
    for op, owner in requests:
        assert routes[op] is not None, "unencoded owner"
        paths[op, owner] = tuple(routes[op].slots(owners[owner]))
