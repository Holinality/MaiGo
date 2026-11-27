"""Optional FP32 TensorRT inference for the baseline planner's single-sample heads."""
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from torch import nn


class _Head:
    def __init__(self, trt, runtime, logger, network, width, cache_file, device):
        plan=cache_file.read_bytes() if cache_file.is_file() else None
        self.engine=runtime.deserialize_cuda_engine(plan) if plan else None
        if self.engine is None:
            builder=trt.Builder(logger)
            graph=builder.create_network(0)
            config=builder.create_builder_config()
            config.clear_flag(trt.BuilderFlag.TF32)
            value=graph.add_input('x',trt.float32,(1,width))
            weights=[]

            def constant(tensor):
                array=np.ascontiguousarray(tensor.detach().cpu().numpy())
                weights.append(array)  # TensorRT borrows weight storage until build.
                return graph.add_constant(array.shape,array).get_output(0)

            for layer in network:
                if isinstance(layer,nn.Linear):
                    value=graph.add_matrix_multiply(value,trt.MatrixOperation.NONE,
                        constant(layer.weight),trt.MatrixOperation.TRANSPOSE).get_output(0)
                    value=graph.add_elementwise(value,constant(layer.bias[None]),trt.ElementWiseOperation.SUM).get_output(0)
                elif isinstance(layer,nn.LayerNorm):
                    norm=graph.add_normalization_v2(value,constant(layer.weight[None]),constant(layer.bias[None]),2)
                    norm.epsilon=layer.eps
                    value=norm.get_output(0)
                elif isinstance(layer,nn.GELU) and layer.approximate=='none':
                    value=graph.add_activation(value,trt.ActivationType.GELU_ERF).get_output(0)
                elif not isinstance(layer,nn.Dropout):
                    raise ValueError(f'Unsupported TensorRT planner layer: {layer}')
            value.name='y'
            graph.mark_output(value)
            plan=builder.build_serialized_network(graph,config)
            if plan is None:
                raise RuntimeError('TensorRT could not build the FP32 planner')
            self.engine=runtime.deserialize_cuda_engine(plan)
            if self.engine is None:
                raise RuntimeError('TensorRT could not load the compiled planner')
            cache_file.parent.mkdir(parents=True,exist_ok=True)
            tmp=NamedTemporaryFile(dir=cache_file.parent,delete=False)
            name=Path(tmp.name)
            try:
                with tmp:
                    tmp.write(bytes(plan))
                os.replace(name,cache_file)
            finally:
                name.unlink(missing_ok=True)
        self.context=self.engine.create_execution_context()
        if self.context is None:
            raise RuntimeError('TensorRT could not create a planner context')
        self.source=torch.empty((1,width),dtype=torch.float32,device=device)
        self.result=torch.empty(tuple(self.engine.get_tensor_shape('y')),dtype=torch.float32,device=device)
        self.host_input=torch.empty_like(self.source,device='cpu',pin_memory=True)
        self.host_output=torch.empty_like(self.result,device='cpu',pin_memory=True)
        for name,tensor in [('x',self.source),('y',self.result)]:
            if not self.context.set_tensor_address(name,tensor.data_ptr()):
                raise RuntimeError(f'Could not bind TensorRT planner tensor {name}')

    def infer(self, values, stream, sigmoid=False):
        np.copyto(self.host_input.numpy(),values)
        with torch.cuda.stream(stream):
            self.source.copy_(self.host_input,non_blocking=True)
            if not self.context.execute_async_v3(stream.cuda_stream):
                raise RuntimeError('TensorRT planner execution failed')
            output=self.result.sigmoid() if sigmoid else self.result
            self.host_output.copy_(output,non_blocking=True)
        stream.synchronize()
        return self.host_output.numpy()[0].copy()


class TensorRTPlanner:
    def __init__(self, model, checkpoint_hash, device):
        if device.type!='cuda':
            raise ValueError('TensorRT planner requires a CUDA device')
        try:
            import tensorrt as trt
        except (ImportError,OSError) as exc:
            raise RuntimeError('TensorRT planner requires a compatible TensorRT Python runtime') from exc
        self.logger=trt.Logger(trt.Logger.ERROR)
        self.runtime=trt.Runtime(self.logger)
        properties=torch.cuda.get_device_properties(device)
        identity=[checkpoint_hash,trt.__version__,torch.version.cuda,properties.name,
                  properties.major,properties.minor,str(getattr(properties,'uuid','')),str(model),'fp32-v1']
        key=sha256(json.dumps(identity).encode()).hexdigest()
        base=Path(os.environ.get('LOCALAPPDATA') or Path.home()/'.cache')/'MCT'/'tensorrt'/key
        with torch.cuda.device(device):
            self.stream=torch.cuda.Stream(device=device)
            self.context=_Head(trt,self.runtime,self.logger,model.context,246,base/'context.plan',device)
            self.risk=_Head(trt,self.runtime,self.logger,model.risk,28,base/'risk.plan',device)
        self.version=trt.__version__
