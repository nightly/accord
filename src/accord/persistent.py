"""Small persistent storage primitives shared by traces and temporal monitors."""

from collections.abc import MutableSet, Sequence
from dataclasses import dataclass, field

from immutables import Map

_CHUNK = 64


@dataclass(frozen=True, eq=False)
class Journal(Sequence):
    """Indexed immutable sequence."""

    chunks: Map = field(default_factory=Map, repr=False)
    length: int = 0
    start: int = 0

    @classmethod
    def of(cls, values=()):
        if isinstance(values, cls):
            return values
        result = cls()
        return result.extend(values)

    def __len__(self):
        return self.length

    def __iter__(self):
        # Chunk by chunk: one map lookup per chunk, not per value (history scans in the shield's
        # monitors iterate journals at every search state).
        start, stop = self.start, self.start + self.length
        for chunk in range(start // _CHUNK, (stop + _CHUNK - 1) // _CHUNK):
            base = chunk * _CHUNK
            yield from self.chunks[chunk][max(start - base, 0) : stop - base]

    def __getitem__(self, index):
        if isinstance(index, slice):
            start, stop, step = index.indices(self.length)
            if step == 1:
                return Journal(self.chunks, max(0, stop - start), self.start + start)
            return Journal.of(self[i] for i in range(start, stop, step))
        if index < 0:
            index += self.length
        if not 0 <= index < self.length:
            raise IndexError(index)
        absolute = self.start + index
        return self.chunks[absolute // _CHUNK][absolute % _CHUNK]

    def append(self, value):
        absolute = self.start + self.length
        chunk, offset = divmod(absolute, _CHUNK)
        values = self.chunks.get(chunk, ())[:offset] + (value,)
        return Journal(self.chunks.set(chunk, values), self.length + 1, self.start)

    def extend(self, values):
        result = self
        for value in values:
            result = result.append(value)
        return result

    def __add__(self, values):
        return self.extend(values)

    def __eq__(self, other):
        if self is other:
            return True
        if not isinstance(other, Sequence):
            return NotImplemented
        if len(self) != len(other):
            return False
        if isinstance(other, Journal) and self.chunks is other.chunks and self.start == other.start:
            return True
        return all(a == b for a, b in zip(self, other, strict=True))

    def __hash__(self):
        return hash(tuple(self))


EMPTY_JOURNAL = Journal()


class WorkingSet(MutableSet):
    """Private transactional set builder backed by a persistent map."""

    def __init__(self, values=()):
        self.root = values if isinstance(values, Map) else Map((value, None) for value in values)

    def __contains__(self, value):
        return value in self.root

    def __iter__(self):
        return iter(self.root)

    def __len__(self):
        return len(self.root)

    def add(self, value):
        self.root = self.root.set(value, None)

    def discard(self, value):
        if value in self.root:
            self.root = self.root.delete(value)

    def update(self, values):
        for value in values:
            self.add(value)
