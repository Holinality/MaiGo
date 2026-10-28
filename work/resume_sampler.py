"""Skip sampler indices, not expensive audio decoding, on mid-epoch resume."""
class SkipBatches:
    def __init__(self, sampler, skip):
        if skip < 0 or skip > len(sampler):raise ValueError('检查点批次超出数据范围')
        self.sampler,self.skip=sampler,skip
    def __len__(self):return len(self.sampler)-self.skip
    def __iter__(self):
        for index,batch in enumerate(self.sampler):
            if index>=self.skip:yield batch
