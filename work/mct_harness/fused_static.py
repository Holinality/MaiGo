"""Fused FP64 MaiMuriDX static comparisons, one ragged batch per launch."""
import numpy as np


_SOURCE = r"""
extern "C" __global__ void static_counts(const double *data, unsigned long long *out) {
    const int batch = blockIdx.y;
    const double *meta = data + batch * 9;
    const int n = (int)meta[0], m = (int)meta[1], entries = (int)meta[2];
    const double *notes = data + (long long)meta[3];
    const double *tracks = data + (long long)meta[4];
    const double overlay = meta[5], collide = meta[6], extra = meta[7], tap = meta[8];
    const long long squares = (long long)n * n;
    const long long pairs = squares + (long long)n * m;
    unsigned long long overlap = 0, tail = 0, head = 0;
    for (long long k = (long long)blockIdx.x * blockDim.x + threadIdx.x; k < pairs;
         k += (long long)gridDim.x * blockDim.x) {
        if (k < squares) {
            const int i = k / n, j = k % n;
            if (j <= i) continue;
            const double *a = notes + 5*i, *b = notes + 5*j;
            if (a[1] != b[1]) continue;
            const bool a_inside = b[2]-overlay <= a[2] && a[2] <= b[3]+overlay;
            const bool b_inside = a[2]-overlay <= b[2] && b[2] <= a[3]+overlay;
            if (a[0] == 0 && b[0] == 0) overlap += fabs(a[2]-b[2]) <= overlay;
            else if (a[0] == 0) overlap += a_inside;
            else if (b[0] == 0) overlap += b_inside;
            else overlap += a_inside || b_inside;
        } else {
            const long long j = k - squares;
            const double *a = notes + 5*(j/m);
            const double *s = tracks + (6+4*entries)*(j%m);
            const double t = a[2];
            if (!(a[4] >= 0 && t >= s[3] && t <= s[4]+collide)) continue;
            head += a[4] == s[1] && t-s[3] >= tap && t-s[3] <= collide;
            const int end = (int)s[2];
            if (s[0] == 0) {
                tail += a[1] == end%8 && t > s[5]+collide && t <= s[4]+extra;
                for (int e = 0; e < entries; ++e) {
                    const double *c = s+6+4*e;
                    tail += a[1] == c[0] && t >= c[2] && t <= c[3];
                }
            } else if (s[0] == 1 && (a[1] == end%8 || a[1] == (end+1)%8 || a[1] == (end+7)%8)) {
                const double b1 = s[5]-extra, b2 = s[3]+tap;
                const double e1 = s[5]+collide, e2 = s[4]+extra;
                tail += t >= b1 && t >= b2 && !isnan(e1) && !isnan(e2) && (t <= e1 || t <= e2);
            }
        }
    }
    if (tail) atomicAdd(out+batch*3,tail);
    if (head) atomicAdd(out+batch*3+1,head);
    if (overlap) atomicAdd(out+batch*3+2,overlap);
}
"""


class FusedStaticCounts:
    def __init__(self, cp, device_id):
        self.cp = cp
        self.device = cp.cuda.Device(device_id)
        with self.device:
            self.stream = cp.cuda.Stream(non_blocking=True)
            self.kernel = cp.RawKernel(_SOURCE, 'static_counts', options=('--fmad=false',))
            self.kernel.compile()
        self.host = self.device_data = self.output = None

    @classmethod
    def available(cls, device_id):
        try:
            import cupy
            from cupy.cuda.compiler import CompileException
        except (ImportError,OSError):
            return None
        try:
            return cls(cupy,device_id)
        except (OSError,RuntimeError,CompileException) as exc:
            import warnings
            warnings.warn(f'Fused static kernel unavailable: {exc}',RuntimeWarning,stacklevel=2)
            return None

    def evaluate(self, packets):
        batch = len(packets)
        if batch>1024:
            return [row for i in range(0,batch,1024) for row in self.evaluate(packets[i:i+1024])]
        sizes = [(len(p['simple']), len(p['slides']), p['entry_count']) for p in packets]
        length = batch*9 + sum(n*5 + m*(6+4*e) for n,m,e in sizes)
        with self.device, self.stream:
            if self.host is None or length > self.host.size:
                capacity = 1 << (length-1).bit_length()
                self.host = np.empty(capacity, np.float64)
                self.device_data = self.cp.empty(capacity, np.float64)
            if self.output is None or self.output.shape[0] < batch:
                self.output = self.cp.empty((batch,3),dtype=np.uint64)
            offset = batch*9
            for b,(p,(n,m,e)) in enumerate(zip(packets,sizes,strict=True)):
                slide_offset = offset + n*5
                end = slide_offset + m*(6+4*e)
                self.host[b*9:b*9+9] = (n,m,e,offset,slide_offset,p['overlay_threshold'],
                                       p['collide_threshold'],p['collide_extra_delta'],p['tap_on_slide_threshold'])
                if n:
                    self.host[offset:slide_offset].reshape(n,5)[:] = p['simple']
                if m:
                    self.host[slide_offset:end].reshape(m,6+4*e)[:] = p['slides']
                offset = end
            values = self.device_data[:length]
            values.set(self.host[:length],stream=self.stream)
            counts = self.output[:batch]
            counts.fill(0)
            max_pairs = max(n*(n+m) for n,m,_ in sizes)
            if max_pairs:
                blocks = min(512,(max_pairs+127)//128)
                self.kernel((blocks,batch),(128,),(values,counts))
            rows = counts.get(stream=self.stream).tolist()
        return rows
