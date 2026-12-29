"""Length packing without moving a chart window across optimizer updates."""
from itertools import islice


class UpdateBatches:
    """Reduce decoder padding only in ordinary batches of each update.

    Never change the native/MERT probe selection or partial batch size. The
    wrapped sampler owns all RNG. Replay it before skipping completed batches.
    """
    def __init__(self, batches, records, accumulation):
        if accumulation < 1:
            raise ValueError('accumulation must be positive')
        self.batches = batches
        self.records = records
        self.accumulation = accumulation

    def __len__(self):
        return len(self.batches)

    def __iter__(self):
        stream = iter(self.batches)
        start = 0
        while block := list(islice(stream, self.accumulation)):
            ordinary = [i for i, row in enumerate(block)
                        if (start+i) % 4 and len(row) == len(block[0])]
            if len(ordinary) > 1:
                order = sorted((index for i in ordinary for index in block[i]),
                               key=lambda index: len(self.records[index]['tokens']))
                # Keep the original batch order approximately aligned with
                # lengths (no consistent short-to-long curriculum).
                original = sorted(ordinary, key=lambda i:
                                  sum(len(self.records[k]['tokens']) for k in block[i]))
                size = len(block[0])
                for k, i in enumerate(original):
                    block[i] = order[k*size:(k+1)*size]
            yield from block
            start += len(block)


def displaced_bars(audio, lengths):
    """Same half-song rotation for both streams, with no per-song CUDA reads."""
    import torch
    n, width, channels = audio.shape
    if not width:
        return audio.clone(), lengths.bool()
    pos = torch.arange(width, device=audio.device)[None, :]
    size = lengths[:, None]
    use = (size >= 4) & (pos < size)
    src = torch.where(use, (pos - size // 2) % size.clamp_min(1), pos)
    shifted = audio.gather(1, src[:, :, None].expand(n, width, channels))
    error = (shifted - audio).float().masked_fill(~use[:, :, None], 0.).square()
    different = error.sum((1, 2)) / (channels * lengths.clamp_min(1)) > 1e-6
    return shifted, different


def training_inputs(batch, host_lengths):
    """Check tiny label arrays while still on host, before the async copies."""
    import torch
    kinds, roles = batch['chart_type'], batch['section_roles']
    if (kinds.dtype != torch.long or kinds.ndim != 1 or torch.any((kinds<0)|(kinds>2))
            or roles.dtype != torch.long or roles.shape != batch['bar_audio'].shape[:2]
            or torch.any((roles<0)|(roles>=11))):
        raise ValueError('Invalid chart type or section roles')
    keep = ('audio_lengths', 'mert_lengths') if host_lengths and 'global_mert' in batch else ()
    def transfer(k, v):
        if isinstance(v, dict):
            return {name: t.cuda(non_blocking=True) for name, t in v.items()}
        return v if k in keep else v.cuda(non_blocking=True)
    return dict(((k,transfer(k,v)) for k,v in batch.items()), _host_checked=True)
