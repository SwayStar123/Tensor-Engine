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
    """Minimum distances to owners. A common length and a canonical tree of residuals."""
    def __init__(self, tree, length=0):
        self.tree, self.length = tree, length

    def children(self, shift):
        if isinstance(self.tree, _Leaf):
            return {(self.tree.index >> shift) & 3: self}
        return {digit: _Route(branch, length + self.length) for digit, branch, length in self.tree}

    def distance(self, leaf):
        tree, length, shift = self.tree, self.length, 0
        while not isinstance(tree, _Leaf):
            for digit, child, offset in tree:
                if digit == (leaf.index >> shift) & 3:
                    tree, length = child, length + offset
                    break
            else:
                return None
            shift += 2
        return length if tree is leaf else None


class _Tree:
    # Identity keys make hashing a merge constant work even for a deeply shared subtree.
    def __init__(self, parts):
        self.parts = parts

    def __iter__(self):
        return iter(self.parts)


def _shortest(a, b, memo, shift=0):
    """Pointwise minimum. Translating both distances by d translates their minimum by d.
    Intern equal residuals independently of absolute path lengths, inputs and operand order.
    """
    if a.tree is b.tree:
        return a if a.length <= b.length else b
    low = min(a.length, b.length)
    key = a.tree, b.tree, a.length - b.length, shift
    if key not in memo:
        left, right = a.children(shift), b.children(shift)
        merged = left | right
        for digit in left.keys() & right.keys():
            merged[digit] = _shortest(left[digit], right[digit], memo, shift + 2)
        parts = tuple((digit, merged[digit].tree, merged[digit].length - low) for digit in sorted(merged))
        memo[key] = memo.setdefault(parts, _Tree(parts))
    return _Route(memo[key], low)


def _combine(ports, memo):
    """An ordered tournament over input slots: recover the first winning port without rescanning fan-in."""
    while len(ports) > 1:
        layer = []
        for i in range(0, len(ports)-1, 2):
            a, b = ports[i:i+2]
            layer.append((_shortest(a[0], b[0], memo), (a, b)))
        if len(ports) % 2:
            layer.append(ports[-1])
        ports = layer
    return ports[0] if ports else (None, None)


def index_sources(batch, paths):
    """One topological distance map per shared subgraph. Materialise only the requested paths.

    Every path starts with an input edge then an optimal path in that input's map, or is empty
    at the owner itself. Extend a whole map by one edge in O(1). Intern all distinct radix joins.
    """
    paths.clear()
    requests, owners = set(), {}
    for args, owner, _ in batch:
        if owner is not args[2]:
            requests.add((args[2], owner))
            if owner not in owners:
                owners[owner] = _Leaf(len(owners), owner)

    routes, edges, merges, ports = {}, {}, {}, {}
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
            inputs = [(_Route(r.tree, r.length + 1), i) for i, parent in edges.pop(node)
                      if (r := routes[parent]) is not None]
            route, ports[node] = _combine(inputs, merges)
            if node in owners:
                here = _Route(owners[node])
                route = here if route is None else _shortest(here, route, merges)
            routes[node] = route
    for op, owner in requests:
        leaf = owners[owner]
        assert routes[op] is not None, "unencoded owner"
        distance = routes[op].distance(leaf)
        assert distance is not None, "unencoded owner"
        indices, node = [], op
        while node is not owner:
            choice = ports[node]
            while isinstance(choice, tuple):
                left, right = choice
                _, choice = left if left[0].distance(leaf) == distance else right
            indices.append(choice)
            node = node.inputs[choice].producer
            distance -= 1
        paths[op, owner] = tuple(indices)
