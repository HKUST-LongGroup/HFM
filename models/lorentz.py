# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""
Implementation of common operations for the Lorentz model of hyperbolic geometry.
This model represents a hyperbolic space of `d` dimensions on the upper-half of
a two-sheeted hyperboloid in a Euclidean space of `(d+1)` dimensions.

Hyperbolic geometry has a direct connection to the study of special relativity
theory -- implementations in this module borrow some of its terminology. The axis
of symmetry of the Hyperboloid is called the _time dimension_, while all other
axes are collectively called _space dimensions_.

All functions implemented here only input/output the space components, while
while calculating the time component according to the Hyperboloid constraint:

    `x_time = torch.sqrt(1 / curv + torch.norm(x_space) ** 2)`
"""
from __future__ import annotations

import math

import torch
from torch import Tensor


def pairwise_inner(x: Tensor, y: Tensor, curv: float | Tensor = 1.0):
    """
    Compute pairwise Lorentzian inner product between input vectors.

    Args:
        x: Tensor of shape `(B1, D)` giving a space components of a batch
            of vectors on the hyperboloid.
        y: Tensor of shape `(B2, D)` giving a space components of another
            batch of points on the hyperboloid.
        curv: Positive scalar denoting negative hyperboloid curvature.
        eps: Small float number to avoid numerical instability.

    Returns:
        Tensor of shape `(B1, B2)` giving pairwise Lorentzian inner product
        between input vectors.
    """

    x_time = torch.sqrt(1 / curv + torch.sum(x**2, dim=-1, keepdim=True))
    y_time = torch.sqrt(1 / curv + torch.sum(y**2, dim=-1, keepdim=True))
    xyl = x @ y.T - x_time @ y_time.T
    return xyl


def pairwise_dist(
    x: Tensor, y: Tensor, curv: float | Tensor = 1.0, eps: float = 1e-8
) -> Tensor:
    """
    Compute the pairwise geodesic distance between two batches of points on
    the hyperboloid.

    Args:
        x: Tensor of shape `(B1, D)` giving a space components of a batch
            of point on the hyperboloid.
        y: Tensor of shape `(B2, D)` giving a space components of another
            batch of points on the hyperboloid.
        curv: Positive scalar denoting negative hyperboloid curvature.
        eps: Small float number to avoid numerical instability.

    Returns:
        Tensor of shape `(B1, B2)` giving pairwise distance along the geodesics
        connecting the input points.
    """

    # Ensure numerical stability in arc-cosh by clamping input.
    c_xyl = -curv * pairwise_inner(x, y, curv)
    _distance = torch.acosh(torch.clamp(c_xyl, min=1 + eps))
    return _distance / curv**0.5


def exp_map0(x: Tensor, curv: float | Tensor = 1.0, eps: float = 1e-8) -> Tensor:
    """
    Map points from the tangent space at the vertex of hyperboloid, on to the
    hyperboloid. This mapping is done using the exponential map of Lorentz model.

    Args:
        x: Tensor of shape `(B, D)` giving batch of Euclidean vectors to project
            onto the hyperboloid. These vectors are interpreted as velocity
            vectors in the tangent space at the hyperboloid vertex.
        curv: Positive scalar denoting negative hyperboloid curvature.
        eps: Small float number to avoid division by zero.

    Returns:
        Tensor of same shape as `x`, giving space components of the mapped
        vectors on the hyperboloid.
    """

    rc_xnorm = curv**0.5 * torch.norm(x, dim=-1, keepdim=True)

    # Ensure numerical stability in sinh by clamping input.
    sinh_input = torch.clamp(rc_xnorm, min=eps, max=math.asinh(2**15))
    _output = torch.sinh(sinh_input) * x / torch.clamp(rc_xnorm, min=eps)
    return _output


def log_map0(x: Tensor, curv: float | Tensor = 1.0, eps: float = 1e-8) -> Tensor:
    """
    Inverse of the exponential map: map points from the hyperboloid on to the
    tangent space at the vertex, using the logarithmic map of Lorentz model.

    Args:
        x: Tensor of shape `(B, D)` giving space components of points
            on the hyperboloid.
        curv: Positive scalar denoting negative hyperboloid curvature.
        eps: Small float number to avoid division by zero.

    Returns:
        Tensor of same shape as `x`, giving Euclidean vectors in the tangent
        space of the hyperboloid vertex.
    """

    # Calculate distance of vectors to the hyperboloid vertex.
    rc_x_time = torch.sqrt(1 + curv * torch.sum(x**2, dim=-1, keepdim=True))
    _distance0 = torch.acosh(torch.clamp(rc_x_time, min=1 + eps))

    rc_xnorm = curv**0.5 * torch.norm(x, dim=-1, keepdim=True)
    _output = _distance0 * x / torch.clamp(rc_xnorm, min=eps)
    return _output


def half_aperture(
    x: Tensor, curv: float | Tensor = 1.0, min_radius: float = 0.1, eps: float = 1e-8
) -> Tensor:
    """
    Compute the half aperture angle of the entailment cone formed by vectors on
    the hyperboloid. The given vector would meet the apex of this cone, and the
    cone itself extends outwards to infinity.

    Args:
        x: Tensor of shape `(B, D)` giving a batch of space components of
            vectors on the hyperboloid.
        curv: Positive scalar denoting negative hyperboloid curvature.
        min_radius: Radius of a small neighborhood around vertex of the hyperboloid
            where cone aperture is left undefined. Input vectors lying inside this
            neighborhood (having smaller norm) will be projected on the boundary.
        eps: Small float number to avoid numerical instability.

    Returns:
        Tensor of shape `(B, )` giving the half-aperture of entailment cones
        formed by input vectors. Values of this tensor lie in `(0, pi/2)`.
    """

    # Ensure numerical stability in arc-sin by clamping input.
    asin_input = 2 * min_radius / (torch.norm(x, dim=-1) * curv**0.5 + eps)
    _half_aperture = torch.asin(torch.clamp(asin_input, min=-1 + eps, max=1 - eps))

    return _half_aperture


def oxy_angle(x: Tensor, y: Tensor, curv: float | Tensor = 1.0, eps: float = 1e-8):
    """
    Given two vectors `x` and `y` on the hyperboloid, compute the exterior
    angle at `x` in the hyperbolic triangle `Oxy` where `O` is the origin
    of the hyperboloid.

    This expression is derived using the Hyperbolic law of cosines.

    Args:
        x: Tensor of shape `(B, D)` giving a batch of space components of
            vectors on the hyperboloid.
        y: Tensor of same shape as `x` giving another batch of vectors.
        curv: Positive scalar denoting negative hyperboloid curvature.

    Returns:
        Tensor of shape `(B, )` giving the required angle. Values of this
        tensor lie in `(0, pi)`.
    """

    # Calculate time components of inputs (multiplied with `sqrt(curv)`):
    x_time = torch.sqrt(1 / curv + torch.sum(x**2, dim=-1))
    y_time = torch.sqrt(1 / curv + torch.sum(y**2, dim=-1))

    # Calculate lorentzian inner product multiplied with curvature. We do not use
    # the `pairwise_inner` implementation to save some operations (since we only
    # need the diagonal elements).
    c_xyl = curv * (torch.sum(x * y, dim=-1) - x_time * y_time)

    # Make the numerator and denominator for input to arc-cosh, shape: (B, )
    acos_numer = y_time + c_xyl * x_time
    acos_denom = torch.sqrt(torch.clamp(c_xyl**2 - 1, min=eps))

    acos_input = acos_numer / (torch.norm(x, dim=-1) * acos_denom + eps)
    _angle = torch.acos(torch.clamp(acos_input, min=-1 + eps, max=1 - eps))

    return _angle


####### Lin Add ########

def get_full_hyperbolic_vector(space_feats: Tensor, curv: float | Tensor) -> Tensor:
    """根据空间分量重建完整的 (d+1) 维双曲向量。"""
    time_comp = torch.sqrt(1 / curv + torch.sum(space_feats**2, dim=-1, keepdim=True))
    return torch.cat([time_comp, space_feats], dim=-1)

EPS = 1e-6 # 建议在文件顶部定义

def _lorentz_inner_product_space(x_space: Tensor, y_space: Tensor, curv: float | Tensor) -> Tensor:
    """根据空间分量计算洛伦兹内积"""
    x_time = torch.sqrt(1 / curv + torch.sum(x_space**2, dim=-1, keepdim=True))
    y_time = torch.sqrt(1 / curv + torch.sum(y_space**2, dim=-1, keepdim=True))
    return torch.sum(x_space * y_space, dim=-1, keepdim=True) - x_time * y_time

def project_to_tangent_space(x_space: Tensor, u_space: Tensor, curv: float | Tensor) -> Tensor:
    """
    将一个环境向量 u (由其空间分量 u_space 表示)
    投影到点 x (由 x_space 表示) 的切空间上。
    """
    x_time = torch.sqrt(1 / curv + torch.sum(x_space**2, dim=-1, keepdim=True))
    inner_prod = torch.sum(x_space * u_space, dim=-1, keepdim=True)
    
    # 环境向量 u 的时间分量被假定为 0
    # 投影后的切向量的时间分量 v_time = <x_space, u_space> / x_time
    v_time = inner_prod / x_time.clamp_min(EPS)
    
    # 投影后的切向量的空间分量 v_space = u_space + v_time * x_space
    return u_space + v_time * x_space

def exp_map_space(x_space: Tensor, v_space: Tensor, curv: float | Tensor) -> Tensor:
    """
    在点 x 沿切向量 v 的指数映射 (处理并返回空间分量)。
    """
    # 重建完整的 x 向量
    x_time = torch.sqrt(1 / curv + torch.sum(x_space**2, dim=-1, keepdim=True))
    x_full = torch.cat([x_time, x_space], dim=-1)
    
    # 重建完整的切向量 v
    v_time = torch.sum(x_space * v_space, dim=-1, keepdim=True) / x_time.clamp_min(EPS)
    v_full = torch.cat([v_time, v_space], dim=-1)
    
    # 计算切向量的范数
    norm_v = torch.sqrt(torch.clamp(
        _lorentz_inner_product_space(v_space, v_space, curv), min=EPS
    ))
    
    # 执行指数映射
    result_full = torch.cosh(norm_v) * x_full + torch.sinh(norm_v) * v_full / norm_v.clamp_min(EPS)
    
    # 返回结果的空间分量
    return result_full[..., 1:]



def log_map_space(x_space: Tensor, y_space: Tensor, curv: float | Tensor) -> Tensor:
    """
    Logarithmic map from point y to the tangent space at point x.
    (更稳健的、带有条件判断的版本)

    Args:
        x_space (Tensor): 起点的空间分量. Shape: [B, D].
        y_space (Tensor): 终点的空间分量. Shape: [B, D].
        curv (float | Tensor): 空间曲率.

    Returns:
        Tensor: 在 x_space 切空间上的切向量的空间分量. Shape: [B, D].
    """
    # 1. 计算两点间的洛伦兹内积
    inner_prod = _lorentz_inner_product_space(x_space, y_space, curv)
    
    # 2. 计算测地距离
    # 使用一个稍大的 epsilon 来增强稳定性
    acosh_input = torch.clamp(-inner_prod, min=1.0 + 1e-6)
    dist = torch.acosh(acosh_input) / torch.sqrt(curv)

    # --- 核心修改：增加条件判断 ---
    # 检查距离是否大于一个小的阈值
    cond = dist.gt(EPS)

    # 3. 计算未缩放的切向量方向 u
    # u = y + <x, y>_L * x
    # 我们的 inner_prod 是 -<x,y>_L, 所以 u = y - inner_prod * x
    
    # 重建完整向量
    x_time = torch.sqrt(1 / curv + torch.sum(x_space**2, dim=-1, keepdim=True))
    x_full = torch.cat([x_time, x_space], dim=-1)
    y_time = torch.sqrt(1 / curv + torch.sum(y_space**2, dim=-1, keepdim=True))
    y_full = torch.cat([y_time, y_space], dim=-1)

    u_full = y_full - inner_prod * x_full
    u_space = u_full[..., 1:] # 只取空间分量

    # 4. 计算方向向量 u 的范数
    u_norm = torch.norm(u_space, p=2, dim=-1, keepdim=True).clamp_min(EPS)
    
    # 5. 根据条件选择计算方式
    #    a. 如果距离 > EPS，使用标准公式： dist * u / ||u||
    #    b. 如果距离很小，直接返回 u (此时 u 约等于 y-x 投影到切平面，是一个很好的线性近似)
    result = torch.where(
        cond,
        u_space * dist / u_norm,
        u_space
    )
    
    return result

def lorentz_norm_space(v_space: Tensor, curv: float | Tensor) -> Tensor:
    """
    计算位于【任意点切空间】上的切向量 v 的洛伦兹范数。
    输入和输出都是空间分量。
    """
    # 洛伦兹内积 <v, v>_L 就是范数的平方
    # 注意：这里的 inner product 应该是 batch-wise 的
    inner_prod_sq = _lorentz_inner_product_space(v_space, v_space, curv)
    return torch.sqrt(torch.clamp(inner_prod_sq, min=EPS))

def dist(x: Tensor, y: Tensor, k: float | Tensor = 1.0, keepdim: bool = False) -> Tensor:
    """
    Compute the element-wise geodesic distance between two batches of points 
    x and y on the hyperboloid.

    Args:
        x: Tensor of shape `(..., D)` giving space components.
        y: Tensor of shape `(..., D)` giving space components.
        k: Positive scalar or tensor denoting curvature (often 1/curv in other contexts, 
           but here consistent with 'curv' parameter naming).
           Note: In this module's convention, 'curv' usually means 'k'.
        keepdim: Whether to keep the last dimension (size 1).

    Returns:
        Tensor of shape `(..., 1)` or `(...)` representing the geodesic distance.
    """
    # 1. Calculate Lorentzian inner product <x, y>_L
    # Since inputs are space components, we first recover time components implicitly 
    # or use the formula: <x,y>_L = <x_s, y_s> - x_t * y_t
    
    # We can reuse the logic from pairwise_inner but for element-wise operation
    x_sq_norm = torch.sum(x**2, dim=-1, keepdim=True)
    y_sq_norm = torch.sum(y**2, dim=-1, keepdim=True)
    
    x_time = torch.sqrt(1.0 / k + x_sq_norm)
    y_time = torch.sqrt(1.0 / k + y_sq_norm)
    
    # Lorentzian inner product
    inner_prod = torch.sum(x * y, dim=-1, keepdim=True) - x_time * y_time
    
    # 2. Compute Distance
    # Formula: dist = (1/sqrt(k)) * arccosh(-k * <x, y>_L)
    # Clamp for numerical stability (argument of acosh must be >= 1)
    
    # Note: inner_prod is negative (<= -1/k). 
    # So -k * inner_prod will be >= 1.
    arg = -k * inner_prod
    
    # Clamp minimum to 1 + eps to avoid NaN gradients at distance=0
    arg = torch.clamp(arg, min=1.0 + 1e-7)
    
    distance = torch.acosh(arg) / torch.sqrt(k)
    
    if not keepdim:
        distance = distance.squeeze(-1)
        
    return distance

# Alias for compatibility if code uses L.inner for element-wise
def inner(x: Tensor, y: Tensor, dim: int = -1, keepdim: bool = False) -> Tensor:
    """
    Compute Lorentzian inner product (element-wise) given space components.
    Assumes curvature is handled externally or implicitly unit/standard logic.
    For this specific module which often requires 'curv', this helper assumes
    standard checking or is a utility for 'dist'. 
    
    However, strictly speaking, calculating time component DEPENDS on curvature.
    If this is intended to be a generic L.inner(x, y), it is ambiguous without 'curv'.
    
    Assuming standard usage where x, y are full (D+1) vectors OR this is a helper 
    where user handles time component manually. 
    
    BUT, looking at user's `test_diameter_convergence` code:
       inner_prod = L.inner(t1, t2, dim=-1)
    It seems `L.inner` there might be expecting full vectors or just space? 
    In `calculate_logits_and_dist`, it passes `x_t` (restored time dim).
    
    So L.inner likely expects FULL vectors (Time + Space).
    """
    # Lorentzian Inner Product for full vectors:
    # <x, y>_L = -x_0*y_0 + x_1*y_1 + ... + x_d*y_d
    # Assumes time is at index 0 (standard physics convention) or implicitly handled.
    
    # Check shape to guess convention. If user passes inputs from restore_time_dim,
    # then x[..., 0] is time.
    
    # Calculate dot product of time components (negative signature)
    time_prod = x[..., 0] * y[..., 0]
    
    # Calculate dot product of space components (positive signature)
    space_prod = torch.sum(x[..., 1:] * y[..., 1:], dim=dim)
    
    res = -time_prod + space_prod
    
    if keepdim:
        return res.unsqueeze(dim)
    return res

# Helper for arcosh if not present
def arcosh(x: Tensor) -> Tensor:
    return torch.acosh(x)

# Helper for projecting tangent u (if distinct from project_to_tangent_space)
def project_u(x: Tensor, u: Tensor, k: float | Tensor = 1.0) -> Tensor:
    """
    Project vector u onto the tangent space at x.
    Inputs x and u are full vectors (D+1).
    Tangent space condition: <x, v>_L = 0.
    Projection: v = u + <x, u>_L * k * x
    """
    # 1. Calculate <x, u>_L
    inn = inner(x, u) # shape (...)
    
    # 2. Project
    # Formula: P_x(u) = u + k * <x, u>_L * x
    # (Checking sign convention: if <x,x> = -1/k)
    return u + k * inn.unsqueeze(-1) * x
