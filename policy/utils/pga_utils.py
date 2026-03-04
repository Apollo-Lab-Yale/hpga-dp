import enum
import torch
from torch import Tensor
import time
from gatr.interface import (embed_oriented_plane, extract_oriented_plane,
                            embed_point, extract_point, extract_point_embedding_reg,
                            embed_pseudoscalar, extract_pseudoscalar,
                            embed_pluecker_ray, extract_pluecker_ray,
                            embed_reflection, extract_reflection,
                            embed_rotation, extract_rotation,
                            embed_scalar, extract_scalar,
                            embed_translation, extract_translation,
                            embed_3d_object,
                            extract_3d_object)

from gatr.primitives.bilinear import geometric_product
from gatr.primitives.normalization import equi_layer_norm
from gatr.primitives.invariants import inner_product

class PGAEmbedding(enum.Enum):
    OBJECT = 0
    PLANE = 1
    POINT = 2
    PSEUDOSCALAR = 3
    RAY = 4
    REFLECTION = 5
    ROTATION = 6
    SCALAR = 7
    TRANSLATION = 8
    REG = 9

def _string_to_enum(emb_type_str):
    # Handle case where the string already includes the class name
    if emb_type_str.startswith('PGAEmbedding.'):
        emb_type_str = emb_type_str.split('.')[1]

    if emb_type_str == 'OBJECT':
        return PGAEmbedding.OBJECT
    elif emb_type_str == 'PLANE':
        return PGAEmbedding.PLANE
    elif emb_type_str == 'POINT':
        return PGAEmbedding.POINT
    elif emb_type_str == 'PSEUDOSCALAR':
        return PGAEmbedding.PSEUDOSCALAR
    elif emb_type_str == 'RAY':
        return PGAEmbedding.RAY
    elif emb_type_str == 'REFLECTION':
        return PGAEmbedding.REFLECTION
    elif emb_type_str == 'ROTATION':
        return PGAEmbedding.ROTATION
    elif emb_type_str == 'SCALAR':
        return PGAEmbedding.SCALAR
    elif emb_type_str == 'TRANSLATION':
        return PGAEmbedding.TRANSLATION
    elif emb_type_str == 'REG':
        return PGAEmbedding.REG
    else:
        raise ValueError(f"Invalid PGA embedding type: {emb_type_str}")

def _get_mapping_info(element):
    """Helper function to extract mapping information from various config formats."""
    # For OmegaConf objects with direct attribute access
    if hasattr(element, 'indices') and hasattr(element, 'type'):
        indices = element.indices
        emb_type_str = element.type
    elif hasattr(element, 'index') and hasattr(element, 'type'):
        index = element.index
        emb_type_str = element.type
        return {'index': index, 'type': _string_to_enum(emb_type_str)}
    # For dictionary representation
    elif isinstance(element, dict):
        if 'indices' in element:
            indices = element['indices']
            emb_type_str = element['type']
        elif 'index' in element:
            index = element['index']
            emb_type_str = element['type']
            return {'index': index, 'type': _string_to_enum(emb_type_str)}
    # For tuple representation (legacy)
    else:
        return element

    return {'indices': indices, 'type': _string_to_enum(emb_type_str)}

def _safe_index_select(data, indices):
    """Safely select elements from data tensor using indices."""
    # Get the number of dimensions in the data tensor
    ndim = data.dim()
    
    # Select the appropriate dimension for indexing based on data dimensions
    if ndim <= 1:
        # For 1D tensors, select from dim 0
        select_dim = 0
    elif ndim == 2:
        # For 2D tensors (batch, features), select from features dim
        select_dim = 1
    elif ndim == 3:
        # For 3D tensors (batch, horizon, features), select from features dim
        select_dim = 2
    else:
        raise ValueError(f"Unsupported tensor shape with {ndim} dimensions")
    
    # Ensure indices are valid
    max_idx = data.shape[select_dim]
    valid_indices = [i for i in indices if i < max_idx]
    if not valid_indices:
        raise ValueError(f"None of the indices {indices} are valid for tensor of shape {data.shape}, max_idx={max_idx}")
    
    # Convert indices to tensor and send to same device as data
    indices_tensor = torch.tensor(valid_indices, device=data.device)
    
    # Select data using the appropriate dimension
    return torch.index_select(data, select_dim, indices_tensor)

def get_num_mv_channels_from_mapping(data_mapping):
    channel = 0

    for entry in data_mapping:
        if isinstance(entry, dict):
            emb_type = entry['type']
        else:
            info = _get_mapping_info(entry)
            if isinstance(info, tuple):
                emb_type = info[1]
            else:
                emb_type = info['type']
    
        if emb_type == PGAEmbedding.OBJECT:
            channel += 4
        else:
            channel += 1
    
    return channel

def embed_data_in_pga(data, data_mapping):     
    if not isinstance(data, torch.Tensor):
        data = torch.tensor(data).float()
    
    # Save original shape information
    orig_shape = data.shape
    orig_ndim = len(orig_shape)
    
    # Handle different input dimensions
    if orig_ndim == 1:
        # Single sample, add batch dimension
        data = data.unsqueeze(0)
        batch_size = 1
        horizon_size = 1
    elif orig_ndim == 2:
        # Batch of samples or sequence
        batch_size = 1
        horizon_size = orig_shape[0]
    elif orig_ndim == 3:
        # Batch of sequences
        batch_size = orig_shape[0]
        horizon_size = orig_shape[1]
    else:
        raise ValueError(f"Unsupported input dimension: {orig_ndim}")

    pga_embedded_data = None

    for entry in data_mapping:
        if isinstance(entry, dict):
            element_ids = entry['indices']
            pga_emb_type = entry['type']
        else:
            info = _get_mapping_info(entry)
            if isinstance(info, tuple):
                element_ids = info[0]
                pga_emb_type = info[1]
            else:
                element_ids = info['indices']
                pga_emb_type = info['type']

        input_to_embed = None
        embed_func = None
        
        if pga_emb_type == PGAEmbedding.OBJECT:
            if len(element_ids) == 7:
                position_ids = element_ids[:3]
                orientation_ids = element_ids[3:]
                position = _safe_index_select(data, position_ids)
                orientation = _safe_index_select(data, orientation_ids)
            else:
                raise ValueError("Object data should have 7 elements, with the first 3 elements representing the position and the last 4 elements representing the orientation")

            if position.shape[-2] != 1:
                position = position.unsqueeze(-2)
            if orientation.shape[-2] != 1:
                orientation = orientation.unsqueeze(-2)

            input_to_embed = (position, orientation, True)
            embed_func = embed_3d_object
        elif pga_emb_type == PGAEmbedding.PLANE:
            if len(element_ids) == 6:
                normal_ids = element_ids[:3]
                position_ids = element_ids[3:]
                normal = _safe_index_select(data, normal_ids)
                position = _safe_index_select(data, position_ids)
            else:
                raise ValueError("Plane data should have 6 elements, with the first 3 elements representing the normal and the last 3 elements representing the position")
            
            input_to_embed = (normal, position)
            embed_func = embed_oriented_plane
        elif pga_emb_type == PGAEmbedding.POINT:
            if len(element_ids) == 3:
                coordinates = _safe_index_select(data, element_ids)
            else:
                raise ValueError("Point data should have 3 elements")
            
            input_to_embed = (coordinates,)
            embed_func = embed_point

        elif pga_emb_type == PGAEmbedding.PSEUDOSCALAR:
            if len(element_ids) == 1:
                pseudoscalar = _safe_index_select(data, element_ids)
            else:
                raise ValueError("Pseudoscalar data should have 1 element")
            
            input_to_embed = (pseudoscalar,)
            embed_func = embed_pseudoscalar

        elif pga_emb_type == PGAEmbedding.RAY:
            if len(element_ids) == 6:
                ray = _safe_index_select(data, element_ids)
            else:
                raise ValueError("Ray data should have 6 elements")
            
            input_to_embed = (ray,)
            embed_func = embed_pluecker_ray

        elif pga_emb_type == PGAEmbedding.REFLECTION:
            if len(element_ids) == 6:
                normal_ids = element_ids[:3]
                position_ids = element_ids[3:]
                normal = _safe_index_select(data, normal_ids)
                position = _safe_index_select(data, position_ids)
            else:
                raise ValueError("Reflection data should have 6 elements, with the first 3 elements representing the normal and the last 3 elements representing the position")

            input_to_embed = (normal, position)
            embed_func = embed_reflection

        elif pga_emb_type == PGAEmbedding.ROTATION:
            if len(element_ids) == 4:
                quaternion = _safe_index_select(data, element_ids)
            else:
                raise ValueError("Rotation data should have 4 elements.")
            
            # Convert quaternion from mujoco's (w, x, y, z) to (x, y, z, w) format
            quaternion = quaternion[..., [1, 2, 3, 0]]
            
            input_to_embed = (quaternion,)
            embed_func = embed_rotation

        elif pga_emb_type == PGAEmbedding.SCALAR:
            if len(element_ids) == 1:
                scalar = _safe_index_select(data, element_ids)
            else:
                raise ValueError("Scalar data should have 1 element")
            
            input_to_embed = (scalar,)
            embed_func = embed_scalar
        elif pga_emb_type == PGAEmbedding.TRANSLATION:
            if len(element_ids) == 3:
                translation_vector = _safe_index_select(data, element_ids)
            else:
                raise ValueError("Translation data should have 3 elements")
            
            input_to_embed = (translation_vector,)
            embed_func = embed_translation

        embed = embed_func(*input_to_embed)

        if pga_emb_type != PGAEmbedding.OBJECT and embed.shape[-2] != 1:
            embed = embed.unsqueeze(-2)

        if pga_embedded_data is None:
            pga_embedded_data = embed
        else:
            pga_embedded_data = torch.cat([pga_embedded_data, embed], dim=-2)
    
    # Reshape the output based on original input dimensions
    mv_count = pga_embedded_data.shape[-2]
    mv_length = pga_embedded_data.shape[-1]
    
    if orig_ndim == 1:
        # For 1D input: output shape should be (mv_count, mv_length)
        pga_embedded_data = pga_embedded_data.squeeze(0)
    elif orig_ndim == 2:
        # For 2D input: output shape should be (horizon, mv_count, mv_length)
        pga_embedded_data = pga_embedded_data.view(horizon_size, mv_count, mv_length)
    elif orig_ndim == 3:
        # For 3D input: output shape should be (batch, horizon, mv_count, mv_length)
        pga_embedded_data = pga_embedded_data.view(batch_size, horizon_size, mv_count, mv_length)
    
    return pga_embedded_data

def extract_data_from_pga(pga_embedded_data, data_mapping):
    orig_ndim = pga_embedded_data.dim()
    if orig_ndim == 2:  # (mv_count, mv_length)
        batch_size, horizon_size = 1, 1
        pga_embedded_data = pga_embedded_data.unsqueeze(0).unsqueeze(0)
    elif orig_ndim == 3:  # (batch, mv_count, mv_length)
        batch_size, horizon_size = pga_embedded_data.shape[0], 1
        pga_embedded_data = pga_embedded_data.unsqueeze(1)
    elif orig_ndim == 4:  # (batch, horizon, mv_count, mv_length)
        batch_size, horizon_size = pga_embedded_data.shape[0], pga_embedded_data.shape[1]
    else:
        raise ValueError("Input must have shape (mv_count, mv_length), (batch, mv_count, mv_length), or (batch, horizon, mv_count, mv_length).")

    # Flatten to shape (B*H, mv_count, mv_length)
    pga_embedded_data = pga_embedded_data.view(
        batch_size * horizon_size,
        pga_embedded_data.shape[-2],
        pga_embedded_data.shape[-1]
    )

    start_idx = 0
    extracted_data_2d = None
    for entry in data_mapping:
        # If entry is a dictionary
        if isinstance(entry, dict):
            element_id = entry['index']
            pga_emb_type = entry['type']
        else:
            info = _get_mapping_info(entry)
            if isinstance(info, tuple):
                element_id = info[0]
                pga_emb_type = info[1]
            else:
                element_id = info['index']
                pga_emb_type = info['type']
            
        extracted = None

        # set end_idx based on pga_emb_type
        if pga_emb_type == PGAEmbedding.OBJECT:
            end_idx = start_idx + 4
        else:
            end_idx = start_idx + 1

        # Slice for all samples at once (no per-sample loop)
        current_slice = pga_embedded_data[:, start_idx:end_idx, :]

        # Get the data based on pga_emb_type
        extracted = current_slice
        # Example for OBJECT (the same idea applies for PLANE, POINT, etc.):
        if pga_emb_type == PGAEmbedding.OBJECT:
            position, quat = extract_3d_object(current_slice)
            extracted = torch.cat([position, quat], dim=-1)
        elif pga_emb_type == PGAEmbedding.PLANE:
            extracted = extract_oriented_plane(current_slice)
        elif pga_emb_type == PGAEmbedding.POINT:
            extracted = extract_point(current_slice)
        elif pga_emb_type == PGAEmbedding.PSEUDOSCALAR:
            extracted = extract_pseudoscalar(current_slice)
        elif pga_emb_type == PGAEmbedding.RAY:
            extracted = extract_pluecker_ray(current_slice)
        elif pga_emb_type == PGAEmbedding.REFLECTION:
            extracted = extract_reflection(current_slice)
        elif pga_emb_type == PGAEmbedding.ROTATION:
            extracted = extract_rotation(current_slice)
            # Convert quaternion from (x, y, z, w) to (w, x, y, z) format for Mujoco
            extracted = extracted[..., [3, 0, 1, 2]]
        elif pga_emb_type == PGAEmbedding.SCALAR:
            extracted = extract_scalar(current_slice)
        elif pga_emb_type == PGAEmbedding.TRANSLATION:
            extracted = extract_translation(current_slice)
        elif pga_emb_type == PGAEmbedding.REG:
            extracted = extract_point_embedding_reg(current_slice)
        else:
            raise ValueError("Invalid PGA embedding type")

        start_idx = end_idx

        if extracted_data_2d is None:
            extracted_data_2d = extracted
        else:
            extracted_data_2d = torch.cat([extracted_data_2d, extracted], dim=-1)

    # Reshape to original batch/horizon structure
    if orig_ndim == 2:  # Return shape (action)
        return extracted_data_2d.view(-1)
    elif orig_ndim == 3:  # Return shape (batch, action)
        return extracted_data_2d.view(batch_size, -1)
    else:  # Return shape (batch, horizon, action)
        return extracted_data_2d.view(batch_size, horizon_size, -1)


def geometric_loss(pred: torch.Tensor, target: torch.Tensor, 
                   epsilon: float = 0.01, gain: float = 1.0,
                   magnitude_weight: float = 0.5) -> torch.Tensor:
    """Compute loss based on geometric product.
    
    Parameters
    ----------
    pred : torch.Tensor with shape (..., 16)
        Predicted multivector
    target : torch.Tensor with shape (..., 16)
        Target multivector
    epsilon : float
        Small numerical factor to avoid instabilities
    gain : float
        Target output scale
        
    Returns
    -------
    loss : torch.Tensor
        Geometric similarity loss
    """
    # Calculate directional loss
    pred_normalized = equi_layer_norm(pred.unsqueeze(-2), gain=gain, epsilon=epsilon).squeeze(-2)
    target_normalized = equi_layer_norm(target.unsqueeze(-2), gain=gain, epsilon=epsilon).squeeze(-2)
    
    similarity = geometric_product(pred_normalized, target_normalized)
    # The scalar part represents the similarity
    # We want to maximize it, so we minimize 1 - scalar
    directional_loss = 1.0 - torch.mean(similarity[..., 0])
    
    
    # Calculate magnitude loss
    pred_squared_norm = inner_product(pred, pred)
    target_squared_norm = inner_product(target, target)

    magnitude_loss = torch.mean(
        (torch.sqrt(pred_squared_norm + epsilon) - torch.sqrt(target_squared_norm + epsilon))**2
    )

    # Combine to get the final loss
    combined_loss = (1.0 - magnitude_weight) * directional_loss + magnitude_weight * magnitude_loss
    return combined_loss

def masked_pga_mse_loss(pred, target, epsilon=1e-6):
    """
    Computes MSE loss only on non-zero and non-NaN elements of the target PGA embedding.
    
    Args:
        pred: Predicted PGA embeddings
        target: Target PGA embeddings
        epsilon: Small value to avoid division by zero
        
    Returns:
        Masked MSE loss ignoring zero elements and NaNs
    """
    # Create mask for valid elements (non-zero and non-NaN)
    mask = ((target.abs() > epsilon) & ~torch.isnan(target) & ~torch.isnan(pred)).float()
    
    # Count number of valid elements per batch item
    num_valid = mask.sum(dim=[1, 2, 3]).clamp(min=1.0)
    
    # Calculate squared error
    squared_error = (pred - target) ** 2
    
    # Mask the squared error (zero out elements we want to ignore)
    masked_squared_error = squared_error * mask
    
    # Sum the masked errors and divide by number of valid elements
    loss_per_item = masked_squared_error.sum(dim=[1, 2, 3]) / num_valid
    
    # Average over batch
    loss = loss_per_item.mean()
    
    return loss