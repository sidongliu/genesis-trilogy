"""PDF name-tree compatibility repair. Names belong to leaves, never alongside Kids.
Flattening the destination tree into a single sorted root leaf is legal for a PDF
name tree. No destination values or page references are changed.
"""
from pypdf.generic import ArrayObject, NameObject, TextStringObject

def key_bytes(key):
    return key.get_original_bytes()

def entries(node):
    node = node.get_object()
    result = []
    arr = node.get('/Names', ArrayObject()).get_object()
    assert len(arr) % 2 == 0
    result.extend(zip(arr[::2], arr[1::2]))
    for child in node.get('/Kids', []):
        result.extend(entries(child))
    return result

def destination_root(document_root):
    return document_root['/Names']['/Dests']

def normalize_destination_tree(writer):
    root = destination_root(writer._root_object)
    pairs = sorted(entries(root), key=lambda kv: key_bytes(kv[0]))
    assert len({key_bytes(k) for k, v in pairs}) == len(pairs), 'duplicate destination key'
    root.pop(NameObject('/Kids'), None)
    root.pop(NameObject('/Limits'), None)  # root leaf needs no Limits
    root[NameObject('/Names')] = ArrayObject([item for pair in pairs for item in pair])
    return len(pairs)

def strict_find(root, key):
    """Tree traversal that deliberately does not tolerate mixed node kinds."""
    node = root.get_object()
    assert ('/Kids' in node) != ('/Names' in node), 'invalid name tree node'
    if '/Names' in node:
        arr = node['/Names']
        assert len(arr) % 2 == 0
        keys = [key_bytes(k) for k in arr[::2]]
        assert keys == sorted(set(keys)), 'unsorted or duplicate name keys'
        return next((arr[i+1] for i in range(0, len(arr), 2) if key_bytes(arr[i]) == key), None)
    for child in node['/Kids']:
        lo, hi = child.get_object()['/Limits']
        if key_bytes(lo) <= key <= key_bytes(hi):
            return strict_find(child, key)
    return None
