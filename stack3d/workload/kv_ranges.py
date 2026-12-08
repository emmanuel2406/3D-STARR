"""Build ranges.csv (step 4b) from tensor addresses. Pure Python: no vLLM, no torch.

ranges.csv columns (what stack3d_prep.py reads):
    start_hex,end_hex,class,tensor_name      class in weights|local_kv|global_kv|other

Weights: one range per parameter tensor. Tied tensors (Gemma shares the input
embedding with the output layer) point at the same bytes and are merged.

KV cache: vLLM keeps ONE backing buffer. Each KVCacheTensor says where its
layers live in it: the page of layer l, block b starts at
    base + offset + l * layer_stride + b * block_stride
The local and global cache groups overlay each other in that buffer, and a
block id belongs to one group at a time. So the class of a page is decided per
BLOCK (which group owns it right now), not per tensor. Pages of blocks no
request holds are "other".
"""
import csv

CLASSES = ("weights", "local_kv", "global_kv", "other")


class RangeError(ValueError):
    pass


def _merge(rows):
    """Sort and join touching ranges that have the same class and name."""
    rows = sorted(rows)
    out = []
    for start, end, cls, name in rows:
        if end <= start:
            continue
        if out and out[-1][1] == start and out[-1][2] == cls and out[-1][3] == name:
            out[-1][1] = end
        else:
            out.append([start, end, cls, name])
    return [tuple(r) for r in out]


def check_disjoint(rows):
    rows = sorted(rows)
    for a, b in zip(rows, rows[1:]):
        if b[0] < a[1]:
            raise RangeError(
                f"ranges overlap: {a[3]} [{a[0]:x},{a[1]:x}) and {b[3]} [{b[0]:x},{b[1]:x})")
    return rows


def weight_ranges(tensors):
    """tensors: iterable of (name, address, nbytes). Overlaps (tied weights) are
    unioned and keep the name of the first tensor at that address."""
    spans = sorted((addr, addr + n, name) for name, addr, n in tensors if n > 0)
    out = []
    for start, end, name in spans:
        if out and start < out[-1][1]:          # overlaps the previous span
            out[-1][1] = max(out[-1][1], end)
        else:
            out.append([start, end, "weights", name])
    return [tuple(r) for r in out]


def kv_ranges(base, tensors, page_bytes, layer_group, block_group, group_cls, num_blocks):
    """KV ranges for one snapshot of the block table.

    base         address of the backing buffer
    tensors      [{"layers": [names], "offset": int, "layer_stride": int,
                   "block_stride": int}]  (vLLM's KVCacheTensor fields)
    page_bytes   {layer_name: bytes of one block's page in that layer}
    layer_group  {layer_name: group id}
    block_group  {block_id: group id}   blocks that hold data now; others are free
    group_cls    {group id: "local_kv" | "global_kv"}
    num_blocks   blocks in the pool
    """
    pages = {}   # (start, end) -> (cls, name); an owned page beats a free one
    for t in tensors:
        for li, layer in enumerate(t["layers"]):
            gid = layer_group[layer]
            size = page_bytes[layer]
            first = base + t["offset"] + li * t["layer_stride"]
            for b in range(num_blocks):
                start = first + b * t["block_stride"]
                key = (start, start + size)
                if block_group.get(b) == gid:
                    pages[key] = (group_cls[gid], f"kv.{layer}")
                elif b not in block_group:
                    pages.setdefault(key, ("other", "kv.free"))
                # else: the block belongs to another group, whose tensor covers it
    rows = _merge((s, e, c, n) for (s, e), (c, n) in pages.items())
    return check_disjoint(rows)


def write_ranges_csv(rows, path):
    rows = check_disjoint(_merge(rows))
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["start_hex", "end_hex", "class", "tensor_name"])
        for start, end, cls, name in rows:
            if cls not in CLASSES:
                raise RangeError(f"unknown class {cls!r}")
            w.writerow([f"{start:x}", f"{end:x}", cls, name])
    return rows


def class_bytes(rows):
    out = dict.fromkeys(CLASSES, 0)
    for start, end, cls, _ in rows:
        out[cls] += end - start
    return out
