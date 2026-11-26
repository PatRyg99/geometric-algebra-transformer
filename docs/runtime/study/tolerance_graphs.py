"""Capture geometric feedforward forward/backward with owned output and gradient buffers."""
from contextlib import ExitStack
from unittest.mock import patch

import torch

_RECORDS={}


class FeedforwardGraph:
    def __init__(self,function,inputs,parameters,training):
        self.function=function
        self.parameters=parameters
        self.training=training
        self.inputs=tuple(t.detach().clone().requires_grad_(training and t.requires_grad) for t in inputs)
        self.targets=tuple(t for t in (*self.inputs,*parameters) if t.requires_grad)
        self.forward_graph=torch.cuda.CUDAGraph()
        stream=torch.cuda.Stream(device=inputs[0].device)
        current=torch.cuda.current_stream(inputs[0].device)
        stream.wait_stream(current)
        with torch.cuda.stream(stream),torch.set_grad_enabled(training):
            for _ in range(3):
                outputs=self.function(*self.inputs)
                if training:
                    torch.autograd.grad(outputs,self.targets,tuple(torch.ones_like(t) for t in outputs),
                                        allow_unused=True)
        current.wait_stream(stream)
        torch.cuda.synchronize(inputs[0].device)
        with torch.cuda.graph(self.forward_graph),torch.set_grad_enabled(training):
            self.outputs=self.function(*self.inputs)
        self.counter=0
        self.current_generation=-1
        if not training:
            return
        self.upstream=tuple(torch.ones_like(t) for t in self.outputs)
        self.backward_graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.backward_graph):
            gradients=torch.autograd.grad(self.outputs,self.targets,self.upstream,
                                          retain_graph=True,allow_unused=True)
            self.packed_gradients=torch.cat([t.reshape(-1) for t in gradients if t is not None])
        self.gradient_sizes=[None if t is None else (t.shape,t.numel()) for t in gradients]

    def forward(self,inputs):
        with torch.no_grad():
            for target,source in zip(self.inputs,inputs):
                target.copy_(source)
        self.forward_graph.replay()
        self.counter+=1
        self.current_generation=self.counter
        return tuple(t.clone() for t in self.outputs)

    def backward(self,inputs,upstream,generation):
        with torch.no_grad():
            if self.current_generation!=generation:
                for target,source in zip(self.inputs,inputs):
                    target.copy_(source)
                self.forward_graph.replay()
                self.current_generation=generation
            for target,source in zip(self.upstream,upstream):
                target.copy_(source)
        self.backward_graph.replay()
        owned=self.packed_gradients.clone()
        parts=[]
        offset=0
        for entry in self.gradient_sizes:
            if entry is None:
                parts.append(None)
            else:
                shape,count=entry
                parts.append(owned[offset:offset+count].reshape(shape))
                offset+=count
        return parts


class GraphFeedforward(torch.autograd.Function):
    @staticmethod
    def forward(ctx,record,*tensors):
        ctx.set_materialize_grads(False)
        ctx.record=record
        ctx.save_for_backward(*tensors)
        result=record.forward(tensors[:3])
        ctx.generation=record.counter
        return result

    @staticmethod
    def backward(ctx,*upstream):
        tensors=ctx.saved_tensors
        record=ctx.record
        higher_order=torch.is_grad_enabled()
        if higher_order or any(t is None for t in upstream):
            with torch.enable_grad():
                result=record.function(*tensors[:3])
                active=[(out,grad) for out,grad in zip(result,upstream) if grad is not None]
                targets=[t for t,needed in zip(tensors,ctx.needs_input_grad[1:]) if needed]
                values=torch.autograd.grad(
                    [out for out,_ in active],targets,[grad for _,grad in active],
                    create_graph=higher_order,allow_unused=True)
            values=iter(values)
        else:
            values=iter(record.backward(tensors[:3],upstream,ctx.generation))
        return (None,)+tuple(next(values) if needed else None for needed in ctx.needs_input_grad[1:])


def integrate(stack,model):
    from gatr.utils import fused_cuda
    for module in model.modules():
        if type(module).__name__!="GeoMLP":
            continue
        function=module.forward
        parameters=tuple(module.parameters())

        def forward(multivectors,scalars,reference_mv,*,module=module,function=function,parameters=parameters):
            inputs=(multivectors,scalars,reference_mv)
            if not all(isinstance(t,torch.Tensor) and t.is_cuda for t in inputs):
                return function(*inputs)
            training=torch.is_grad_enabled()
            stream=torch.cuda.current_stream(multivectors.device).cuda_stream
            key=(module,training,tuple((t.shape,t.dtype,t.requires_grad) for t in inputs),
                 tuple(t.data_ptr() for t in parameters),fused_cuda._REQUESTED,stream)
            if key not in _RECORDS:
                _RECORDS[key]=FeedforwardGraph(function,inputs,parameters,training)
            record=_RECORDS[key]
            if not training:
                return record.forward(inputs)
            return GraphFeedforward.apply(record,*inputs,*parameters)

        stack.enter_context(patch.object(module,"forward",forward))
