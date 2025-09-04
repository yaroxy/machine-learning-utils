"""

"""

import torch
from torch import nn


def print_trainable_parameters(model: nn.Module, logger=None):
    all_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    msg = (f"trainable params: {trainable_params:,} || "
           f"all params: {all_params:,} || "
           f"trainable: {100 * (trainable_params / all_params):.4f}%")

    if logger:
        logger.info(msg)
    else:
        print(msg)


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


def model_dtype_summary(model, logger=None):
    dtypes = set(param.dtype for param in model.parameters())
    msg = f"Model dtypes: {dtypes}"
    if logger:
        logger.info(msg)
    else:
        print(msg)

