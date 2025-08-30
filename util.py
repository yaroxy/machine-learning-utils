

import torch
from torch import nn


def model_memory_size(model, input_dtype=torch.float32):
    total_params = 0
    total_grads = 0
    for param in model.parameters():
        # Calculate total number of elements per parameter
        param_size = param.numel()
        total_params += param_size
        # Check if gradients are stored for this parameter
        if param.requires_grad:
            total_grads += param_size

    # Calculate buffer size (non-parameters that require memory)
    total_buffers = sum(buf.numel() for buf in model.buffers())

    # Size in bytes = (Number of elements) * (Size of each element in bytes)
    # We assume parameters and gradients are stored in the same type as input dtype
    element_size = torch.tensor(0, dtype=input_dtype).element_size()
    total_memory_bytes = (total_params + total_grads + total_buffers) * element_size

    # Convert bytes to gigabytes
    total_memory_gb = total_memory_bytes / (1024 ** 3)

    return total_memory_gb


def print_trainable_parameters(model: nn.Module):
    # trainable_params = 0.0    # 可训练参数总数
    # all_param = 0.0           # 模型所有参数总数

    # for _, param in model.named_parameters():
    #     num_params = param.numel()  # 获取当前参数的元素总数

    #     # 兼容 DeepSpeed Zero 或其他库中可能存在的特殊属性
    #     if num_params == 0 and hasattr(param, "ds_numel"):
    #         num_params = param.ds_numel

    #     all_param += num_params

    #     # 只统计 requires_grad=True 的参数
    #     if param.requires_grad:
    #         trainable_params += num_params

    all_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"trainable params: {trainable_params:,} || all params: {all_params:,} || trainable: {100 * (trainable_params / all_params):.4f}%")


def print_parameters_grad(model: nn.Module):
    for name, param in model.named_parameters():
        print(f"{name}: requires_grad={param.requires_grad}")


def make_print_shapes_hook(name):
    def hook(module, input, output):
        class_name = module.__class__.__name__

        # input 和 output 可能是 tuple
        input_shapes = [tuple(t.shape) for t in input if isinstance(t, torch.Tensor)]
        if isinstance(output, torch.Tensor):
            output_shapes = [tuple(output.shape)]
        elif isinstance(output, (list, tuple)):
            output_shapes = [tuple(t.shape) for t in output if isinstance(t, torch.Tensor)]
        else:
            output_shapes = [str(type(output))]

        print(f"[{name}] {class_name}: input {input_shapes} --> output {output_shapes}")
    return hook


def model_dtype_summary(model):
    dtypes = set(param.dtype for param in model.parameters())
    print(f"Model dtypes: {dtypes}")