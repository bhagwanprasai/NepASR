"""Torch equivalents of the k2 activations used by the released encoder."""
from functools import partial
import torch

torch_autocast = partial(torch.autocast, device_type="cpu")

def swoosh(x, offset, bias):
    return torch.nn.functional.softplus(x-offset) - .08*x - bias

def derivative(x, offset, bias):
    return swoosh(x, offset, bias), torch.sigmoid(x-offset)-.08

swoosh_l = swoosh_l_forward = partial(swoosh, offset=4., bias=.035)
swoosh_r = swoosh_r_forward = partial(swoosh, offset=1., bias=.313261687)
swoosh_l_forward_and_deriv = partial(derivative, offset=4., bias=.035)
swoosh_r_forward_and_deriv = partial(derivative, offset=1., bias=.313261687)
