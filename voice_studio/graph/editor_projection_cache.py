"""Keep a bounded set of versioned editorial projections per live Studio graph store."""

from collections import OrderedDict
from threading import Lock
from weakref import WeakKeyDictionary

from voice_studio.graph import editor_pages


# Limit retained payloads, not process RSS. A larger draft still uses the original
# reduction path and never loses fields to meet the cache budget.
MAX_BYTES = 4 * 1024 * 1024
MAX_ENTRIES = 16
_STORES = WeakKeyDictionary()
_LOCK = Lock()


def get(store, key):
    """
    Return a shared read-only projection for this store and exact journal snapshot.
    """
    with _LOCK:
        entries = _STORES.get(store)
        if entries is None or key not in entries:
            return None
        entries.move_to_end(key)
        return entries[key][1]


def remember(store, key, state):
    """
    Keep complete projections by recency. Never hold the cache lock while serializing.

    Concurrent cold readers may finish the same projection independently. Their
    immutable results are equivalent and charge the store for a single entry.
    """
    weight = editor_pages.size(state)
    if weight > MAX_BYTES:
        return
    with _LOCK:
        entries = _STORES.setdefault(store, OrderedDict())
        entries[key] = (weight, state)
        entries.move_to_end(key)
        total = sum(entry[0] for entry in entries.values())
        while len(entries) > MAX_ENTRIES or total > MAX_BYTES:
            _, (removed, _) = entries.popitem(last=False)
            total -= removed
