"""Flat song features with one padding row and one gather index per epoch."""
import numpy as np
import torch


FIELDS = ('x', 'roles', 'valid', 'plan', 'rhythm')


def bucket_indices(lengths, size, rng=None):
    """Same shuffles and stable length sort as the row-based training path."""
    if size < 1:
        raise ValueError('Batch size must be positive')
    order = list(range(len(lengths)))
    if rng is not None:
        rng.shuffle(order)
    pieces = []
    for start in range(0, len(order), size*10):
        subset = sorted(order[start:start+size*10], key=lengths.__getitem__)
        pieces.extend(subset[i:i+size] for i in range(0, len(subset), size))
    if rng is not None:
        rng.shuffle(pieces)
    return pieces


class PackedSongs:
    """Store a split by bar. Never pad the dataset to its longest song."""
    def __init__(self, rows):
        if not rows:
            raise ValueError('Cannot pack an empty split')
        self.lengths = [len(row['valid']) for row in rows]
        self.training = all(row.get('split') == 'train' for row in rows)
        self.offsets = np.cumsum([0, *self.lengths], dtype=np.int64)
        self.sizes = np.diff(self.offsets)
        self.positions = np.arange(max(self.lengths), dtype=np.int64)
        self.fields = []
        for key in FIELDS:
            pieces = [row[key] for row in rows]
            sample = pieces[0]
            if any(t.device.type != 'cpu' or t.dtype != sample.dtype
                   or t.shape != (n, *sample.shape[1:]) for t,n in zip(pieces,self.lengths)):
                raise ValueError(f'Inconsistent whole-song field: {key}')
            if key == 'valid' and (sample.ndim != 1 or sample.dtype != torch.bool):
                raise ValueError('Expected one Boolean validity mask per song')
            # Padded indices address this sentinel, never the next chart.
            pieces.append(sample.new_zeros((1, *sample.shape[1:])))
            self.fields.append(torch.cat(pieces, dim=0))

    @property
    def nbytes(self):
        return sum(t.numel()*t.element_size() for t in self.fields)

    def stats(self, key):
        """Bound CPU scratch space and exclude hidden bars and held-out rows."""
        if not self.training or self.fields[0].device.type != 'cpu':
            raise ValueError('Compute statistics on the CPU training split only')
        data = self.fields[FIELDS.index(key)]
        mask = self.fields[FIELDS.index('valid')]
        total = square = count = 0
        for offset in range(0, len(data), 2048):
            valid = mask[offset:offset+2048]
            values = data[offset:offset+2048][valid].double()
            total = total + values.sum(0)
            square = square + values.square_().sum(0)
            count += len(values)
        if not count:
            raise ValueError('No valid training bars')
        mean = total/count
        return mean.float(), (square/count-mean.square()).clamp_min(0.).sqrt().float()

    def _indices(self, size, rng):
        groups = bucket_indices(self.lengths, size, rng)
        widths = [max(self.lengths[i] for i in group) for group in groups]
        indices = np.empty(sum(len(g)*w for g,w in zip(groups,widths)), dtype=np.int64)
        views = []
        start = 0
        for group, width in zip(groups, widths):
            ids = np.asarray(group, dtype=np.int64)
            count = len(group)*width
            view = indices[start:start+count].reshape(len(group), width)
            position = self.positions[:width]
            np.add(self.offsets[ids, None], position, out=view)
            view[position >= self.sizes[ids, None]] = self.offsets[-1]
            views.append((start, count, width))
            start += count
        return torch.from_numpy(indices).to(self.fields[0].device), views

    def batches(self, size, device, rng=None):
        # Only one index upload per epoch. All dimensions come from host
        # metadata, avoiding GPU scalar reads to discover the maximum length.
        indices, views = self._indices(size, rng)
        for start, count, width in views:
            select = indices.narrow(0, start, count)
            yield tuple(t.index_select(0, select).view(-1, width, *t.shape[1:])
                        .to(device, non_blocking=True) for t in self.fields)


def place_splits(splits, device, batch_size):
    """Upload a handful of tensors, or gather on the host and stream batches."""
    if device.type != 'cuda':
        return 'cpu' if device.type == 'cpu' else 'stream'
    # Leave space for activations, optimizer state and quadratic attention.
    # The model itself is already resident at this point.
    width = max(max(s.lengths) for s in splits)
    reserve = max(512 << 20, batch_size*width*(32768 + 128*width))
    required = sum(s.nbytes for s in splits)
    free, _ = torch.cuda.mem_get_info(device)
    if free < required + reserve:
        return 'stream'
    try:
        # Commit only when both splits fit, so an allocation race can
        # always fall back to the original complete CPU tensors.
        uploaded = [[t.to(device) for t in s.fields] for s in splits]
    except torch.cuda.OutOfMemoryError:
        return 'stream'
    for s, fields in zip(splits, uploaded):
        s.fields = fields
    return 'cuda'
