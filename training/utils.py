import numpy as np
import torch
from moviepy.editor import ImageSequenceClip

def save_video_from_tensor(tensor, output_path, fps=30):
    # Convert the PyTorch tensor to a NumPy array
    video_array = tensor.numpy()

    # Rearrange dimensions to (N, T, H, W, C) and swap color channels to RGB
    video_array = np.transpose(video_array, (0, 1, 3, 4, 2))

    # Remove the Batch dimension
    video_array = video_array.squeeze(0)

    # Create a list of frames
    frames = [video_array[i] for i in range(video_array.shape[0])]

    # Create a video clip using MoviePy
    clip = ImageSequenceClip(frames, fps=fps)

    # Write the video clip to an MP4 file
    clip.write_videofile(output_path, codec='libx264')

def normalize_quaternion_batch(q):
    """Normalize batch of quaternions with shape (..., 4)"""
    norm = torch.norm(q, dim=-1, keepdim=True)
    # Handle zero-norm quaternions to avoid NaN
    return torch.where(norm > 1e-6, q / norm, q)

def quaternion_conjugate_batch(q):
    """Compute conjugate of batch of quaternions with shape (..., 4)"""
    return torch.cat([q[..., :1], -q[..., 1:]], dim=-1)

def quaternion_multiply_batch(q1, q2):
    """Multiply batch of quaternions with shape (..., 4)"""
    w1, x1, y1, z1 = q1[..., 0:1], q1[..., 1:2], q1[..., 2:3], q1[..., 3:4]
    w2, x2, y2, z2 = q2[..., 0:1], q2[..., 1:2], q2[..., 2:3], q2[..., 3:4]
    
    w = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
    x = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
    y = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
    z = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2
    
    return torch.cat([w, x, y, z], dim=-1)

def H1_wxyz_quat_logarithm_batch(q):
    """Compute H1 logarithm of batch of quaternions with shape (..., 4)"""
    w, xyz = q[..., :1], q[..., 1:]
    
    theta = torch.acos(torch.clamp(w, -1.0, 1.0))
    sin_theta = torch.sin(theta)
    
    # Avoid division by zero
    scale = torch.where(sin_theta.abs() > 1e-6, 
                       theta / sin_theta, 
                       torch.ones_like(theta))
    
    scaled_xyz = scale * xyz
    return torch.cat([torch.zeros_like(w), scaled_xyz], dim=-1)

def quaternion_displacement_loss(pred_quat_part, gt_quat_part):
    """Robust quaternion displacement loss that avoids NaN values"""
    batch_size, horizon, quat_length = pred_quat_part.shape
    num_quats = quat_length // 4
    
    # Reshape to separate quaternion dimension
    pred_reshaped = pred_quat_part.reshape(batch_size, horizon, num_quats, 4)
    gt_reshaped = gt_quat_part.reshape(batch_size, horizon, num_quats, 4)
    
    total_loss = 0.0
    
    for i in range(num_quats):
        # Extract individual quaternions
        q1 = pred_reshaped[..., i, :]
        q2 = gt_reshaped[..., i, :]
        
        # Normalize with epsilon for numerical stability
        norm1 = torch.norm(q1, dim=-1, keepdim=True)
        norm2 = torch.norm(q2, dim=-1, keepdim=True)
        
        # Avoid division by zero with safe normalization
        epsilon = 1e-6
        safe_norm1 = torch.maximum(norm1, torch.ones_like(norm1) * epsilon)
        safe_norm2 = torch.maximum(norm2, torch.ones_like(norm2) * epsilon)
        
        q1_norm = q1 / safe_norm1
        q2_norm = q2 / safe_norm2
        
        # Compute dot product (clamped for numerical stability)
        dot_product = torch.sum(q1_norm * q2_norm, dim=-1)
        dot_product_neg = torch.sum(q1_norm * (-q2_norm), dim=-1)
        
        # Use a more numerically stable approach - double cover handling
        # Take absolute value of dot product to handle double cover
        cos_theta = torch.abs(torch.clamp(dot_product, -1.0 + epsilon, 1.0 - epsilon))
        cos_theta_neg = torch.abs(torch.clamp(dot_product_neg, -1.0 + epsilon, 1.0 - epsilon))
        
        # Use arccos to get the distance (theta)
        theta = 2.0 * torch.acos(torch.maximum(cos_theta, cos_theta_neg))
        
        # Use theta^2 as the loss
        theta_squared = theta * theta
        
        # Add this quaternion's loss to the total
        total_loss += torch.mean(theta_squared)
    
    # Average across all quaternions
    return total_loss / num_quats


def quaternion_displacement_huber_loss(pred_quat_part, gt_quat_part, delta=0.5):
    """
    Quaternion displacement loss using Huber loss to reduce sensitivity to outliers
    
    Args:
        pred_quat_part: Tensor of shape (batch, horizon, quat_indices)
        gt_quat_part: Tensor of shape (batch, horizon, quat_indices)
        delta: Threshold for switching between quadratic and linear behavior
    """
    batch_size, horizon, quat_length = pred_quat_part.shape
    num_quats = quat_length // 4
    
    # Reshape to separate quaternion dimension
    pred_reshaped = pred_quat_part.reshape(batch_size, horizon, num_quats, 4)
    gt_reshaped = gt_quat_part.reshape(batch_size, horizon, num_quats, 4)
    
    total_loss = 0.0
    
    for i in range(num_quats):
        # Extract individual quaternions
        q1 = pred_reshaped[..., i, :]
        q2 = gt_reshaped[..., i, :]
        
        # Normalize with epsilon for numerical stability
        norm1 = torch.norm(q1, dim=-1, keepdim=True)
        norm2 = torch.norm(q2, dim=-1, keepdim=True)
        
        # Avoid division by zero with safe normalization
        epsilon = 1e-6
        safe_norm1 = torch.maximum(norm1, torch.ones_like(norm1) * epsilon)
        safe_norm2 = torch.maximum(norm2, torch.ones_like(norm2) * epsilon)
        
        q1_norm = q1 / safe_norm1
        q2_norm = q2 / safe_norm2
        
        # Compute dot product (clamped for numerical stability)
        dot_product = torch.sum(q1_norm * q2_norm, dim=-1)
        dot_product_neg = torch.sum(q1_norm * (-q2_norm), dim=-1)
        
        # Take absolute value of dot product to handle double cover
        cos_theta = torch.abs(torch.clamp(dot_product, -1.0 + epsilon, 1.0 - epsilon))
        cos_theta_neg = torch.abs(torch.clamp(dot_product_neg, -1.0 + epsilon, 1.0 - epsilon))
        
        # Use arccos to get the distance (theta)
        theta = 2.0 * torch.acos(torch.maximum(cos_theta, cos_theta_neg))
        
        # Apply Huber loss to theta
        quadratic_mask = (theta <= delta)
        
        # Compute quadratic loss where theta is small
        quadratic_loss = 0.5 * theta * theta
        
        # Compute linear loss where theta is large
        linear_loss = delta * (theta - 0.5 * delta)
        
        # Combine using mask
        huber_loss = torch.where(quadratic_mask, quadratic_loss, linear_loss)
        
        # Add this quaternion's loss to the total
        total_loss += torch.mean(huber_loss)
    
    # Average across all quaternions
    return total_loss / num_quats