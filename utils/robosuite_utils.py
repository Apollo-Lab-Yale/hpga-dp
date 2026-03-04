import numpy as np
from scipy.spatial.transform import Rotation as R


def convert_to_quaternion_action(action):
    """
    Convert OSC POSE controller action with axis-angle rotation representation to quaternion format.
    Supports both single actions and batched actions.
    
    Args:
        action (numpy.ndarray): Action array with the following formats:
            - (7,): Single action where:
                - action[0:3]: position (x, y, z)
                - action[3:6]: rotation as axis-angle (ax, ay, az) in global world frame
                - action[6]: gripper command
            - (horizon, 7): Batch of actions over a time horizon
            - (batch, horizon, 7): Batch of trajectories
            
    Returns:
        numpy.ndarray: Action array with quaternion rotation, with format matching input:
            - (8,): Single action where:
                - result[0:3]: position (x, y, z) (unchanged)
                - result[3:7]: rotation as quaternion (w, x, y, z)
                - result[7]: gripper command
            - (horizon, 8): Batch of actions over a time horizon
            - (batch, horizon, 8): Batch of trajectories
    """
    original_shape = action.shape
    
    # Handle different input shapes
    if len(original_shape) == 1:
        # Single action
        return _convert_single_action_to_quaternion(action)
    elif len(original_shape) == 2:
        # (horizon, 7)
        horizon = original_shape[0]
        # Reshape for vectorized processing
        positions = action[:, 0:3]
        axis_angles = action[:, 3:6]
        grippers = action[:, 6]
        
        # Vectorized conversion from axis-angle to quaternion
        quats = _batch_axis_angle_to_quat(axis_angles)
        
        # Create result array
        result = np.zeros((horizon, 8))
        result[:, 0:3] = positions
        result[:, 3:7] = quats
        result[:, 7] = grippers
        
        return result
    elif len(original_shape) == 3:
        # (batch, horizon, 7)
        batch, horizon = original_shape[0], original_shape[1]
        
        # Reshape for vectorized processing
        positions = action[:, :, 0:3]
        axis_angles = action[:, :, 3:6]
        grippers = action[:, :, 6]
        
        # Flatten batch and horizon dimensions for vectorized processing
        flat_axis_angles = axis_angles.reshape(-1, 3)
        flat_quats = _batch_axis_angle_to_quat(flat_axis_angles)
        
        # Reshape quaternions back to batch format
        quats = flat_quats.reshape(batch, horizon, 4)
        
        # Create result array
        result = np.zeros((batch, horizon, 8))
        result[:, :, 0:3] = positions
        result[:, :, 3:7] = quats
        result[:, :, 7] = grippers
        
        return result
    else:
        raise ValueError(f"Unsupported action shape: {original_shape}")


def _batch_axis_angle_to_quat(axis_angles):
    """
    Vectorized conversion from batch of axis-angles to quaternions.
    
    Args:
        axis_angles (numpy.ndarray): Batch of axis-angle rotations with shape (N, 3)
        
    Returns:
        numpy.ndarray: Batch of quaternions with shape (N, 4) in (w, x, y, z) format
    """
    # Handle zero rotations (to avoid nan/inf in normalization)
    magnitudes = np.linalg.norm(axis_angles, axis=1)
    zero_rotations = magnitudes < 1e-6
    
    # Initialize result array
    quats = np.zeros((len(axis_angles), 4))
    
    # Set identity quaternion for zero rotations
    quats[zero_rotations] = np.array([1.0, 0.0, 0.0, 0.0])
    
    # Process non-zero rotations using scipy
    if not np.all(zero_rotations):
        non_zero_indices = ~zero_rotations
        r = R.from_rotvec(axis_angles[non_zero_indices])
        scipy_quats = r.as_quat()  # (N, 4) in (x, y, z, w) format
        
        # Convert from scipy's (x, y, z, w) to our (w, x, y, z) format
        quats[non_zero_indices, 0] = scipy_quats[:, 3]  # w
        quats[non_zero_indices, 1:4] = scipy_quats[:, 0:3]  # x, y, z
    
    return quats


def _convert_single_action_to_quaternion(action):
    """
    Helper function to convert a single action from axis-angle to quaternion format.
    
    Args:
        action (numpy.ndarray): 7-element action array
            
    Returns:
        numpy.ndarray: 8-element action array with quaternion rotation
    """
    # Extract components
    position = action[0:3]
    axis_angle = action[3:6]
    gripper = action[6]
    
    # Convert axis-angle to quaternion
    # For OSC_POSE, the rotation is relative to the global world coordinate frame
    if np.linalg.norm(axis_angle) < 1e-6:
        # Handle zero rotation case
        quat = np.array([1., 0., 0., 0.])  # Identity quaternion (w, x, y, z)
    else:
        # Use scipy's Rotation to convert axis-angle to quaternion
        r = R.from_rotvec(axis_angle)
        quat = r.as_quat()
        
        # scipy returns quaternions as (x, y, z, w), but we want (w, x, y, z)
        quat = np.array([quat[3], quat[0], quat[1], quat[2]])
    
    # Combine into new action format
    new_action = np.zeros(8)
    new_action[0:3] = position
    new_action[3:7] = quat
    new_action[7] = gripper
    
    return new_action


def convert_to_axis_angle_action(action):
    """
    Convert action with quaternion rotation representation back to axis-angle format for OSC POSE controller.
    Supports both single actions and batched actions.
    
    Args:
        action (numpy.ndarray): Action array with the following formats:
            - (8,): Single action where:
                - action[0:3]: position (x, y, z)
                - action[3:7]: rotation as quaternion (w, x, y, z)
                - action[7]: gripper command
            - (horizon, 8): Batch of actions over a time horizon
            - (batch, horizon, 8): Batch of trajectories
            
    Returns:
        numpy.ndarray: Action array with axis-angle rotation, with format matching input:
            - (7,): Single action where:
                - result[0:3]: position (x, y, z) (unchanged)
                - result[3:6]: rotation as axis-angle (ax, ay, az) in global world frame
                - result[6]: gripper command
            - (horizon, 7): Batch of actions over a time horizon
            - (batch, horizon, 7): Batch of trajectories
    """
    original_shape = action.shape
    
    # Handle different input shapes
    if len(original_shape) == 1:
        # Single action
        return _convert_single_action_to_axis_angle(action)
    elif len(original_shape) == 2:
        # (horizon, 8)
        horizon = original_shape[0]
        
        # Extract components vectorized
        positions = action[:, 0:3]
        quats = action[:, 3:7]  # (w, x, y, z)
        grippers = action[:, 7]
        
        # Vectorized conversion from quaternion to axis-angle
        axis_angles = _batch_quat_to_axis_angle(quats)
        
        # Create result array
        result = np.zeros((horizon, 7))
        result[:, 0:3] = positions
        result[:, 3:6] = axis_angles
        result[:, 6] = grippers
        
        return result
    elif len(original_shape) == 3:
        # (batch, horizon, 8)
        batch, horizon = original_shape[0], original_shape[1]
        
        # Extract components vectorized
        positions = action[:, :, 0:3]
        quats = action[:, :, 3:7]  # (w, x, y, z)
        grippers = action[:, :, 7]
        
        # Flatten batch and horizon dimensions for vectorized processing
        flat_quats = quats.reshape(-1, 4)
        flat_axis_angles = _batch_quat_to_axis_angle(flat_quats)
        
        # Reshape axis-angles back to batch format
        axis_angles = flat_axis_angles.reshape(batch, horizon, 3)
        
        # Create result array
        result = np.zeros((batch, horizon, 7))
        result[:, :, 0:3] = positions
        result[:, :, 3:6] = axis_angles
        result[:, :, 6] = grippers
        
        return result
    else:
        raise ValueError(f"Unsupported action shape: {original_shape}")


def _batch_quat_to_axis_angle(quats):
    """
    Vectorized conversion from batch of quaternions to axis-angles.
    
    Args:
        quats (numpy.ndarray): Batch of quaternions with shape (N, 4) in (w, x, y, z) format
        
    Returns:
        numpy.ndarray: Batch of axis-angle rotations with shape (N, 3)
    """
    # Convert from our (w, x, y, z) to scipy's (x, y, z, w) format
    scipy_quats = np.zeros_like(quats)
    scipy_quats[:, 0:3] = quats[:, 1:4]  # x, y, z
    scipy_quats[:, 3] = quats[:, 0]  # w
    
    # Use scipy's Rotation to convert quaternion to axis-angle
    r = R.from_quat(scipy_quats)
    axis_angles = r.as_rotvec()
    
    return axis_angles


def _convert_single_action_to_axis_angle(action):
    """
    Helper function to convert a single action from quaternion to axis-angle format.
    
    Args:
        action (numpy.ndarray): 8-element action array
            
    Returns:
        numpy.ndarray: 7-element action array with axis-angle rotation
    """
    # Extract components
    position = action[0:3]
    quat = action[3:7]  # (w, x, y, z)
    gripper = action[7]
    
    # Convert quaternion to axis-angle
    # Reorganize to scipy's expected format (x, y, z, w)
    scipy_quat = np.array([quat[1], quat[2], quat[3], quat[0]])
    
    # Use scipy's Rotation to convert quaternion to axis-angle
    r = R.from_quat(scipy_quat)
    axis_angle = r.as_rotvec()
    
    # Combine into new action format
    new_action = np.zeros(7)
    new_action[0:3] = position
    new_action[3:6] = axis_angle
    new_action[6] = gripper
    
    return new_action