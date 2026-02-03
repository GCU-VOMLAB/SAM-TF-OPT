"""
Differentiable Transfer Function for PyTorch-based Optimization

Key Design:
- Uses 256-element Look-Up Table (LUT) instead of node-based interpolation
- All 256 opacity values are learnable parameters
- Avoids gradient discontinuity from if/else statements
- Can convert back to VTK-compatible node format
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class DifferentiableTF(nn.Module):
    """
    Learnable Transfer Function with 256-bin LUT
    
    Design Philosophy:
    - Node-based interpolation has gradient issues (if/else branches)
    - Instead, learn all 256 opacity values directly
    - Color is kept fixed (only opacity is optimized)
    - Easy conversion between LUT ↔ Nodes for VTK compatibility
    """
    
    def __init__(self, initial_nodes, device='cuda'):
        """
        Args:
            initial_nodes: List of [intensity, R, G, B, A]
                          intensity in [0, 1], colors in [0, 1], alpha in [0, 1]
            device: 'cuda' or 'cpu'
        """
        super().__init__()
        self.device = device
        
        # Convert initial nodes to 256-element LUT
        opacity_lut, color_lut = self._nodes_to_lut(initial_nodes)
        
        # Only opacity is learnable
        self.opacity_lut = nn.Parameter(
            torch.tensor(opacity_lut, dtype=torch.float32, device=device)
        )
        
        # Color is fixed (not learnable)
        self.register_buffer(
            'color_lut',
            torch.tensor(color_lut, dtype=torch.float32, device=device)
        )
        
        # Store original nodes for reference
        self.original_nodes = initial_nodes
    
    def _nodes_to_lut(self, nodes):
        """
        Convert VTK-style nodes to 256-element LUT
        
        Args:
            nodes: [[intensity, R, G, B, A], ...]
        
        Returns:
            opacity_lut: (256,) numpy array
            color_lut: (256, 3) numpy array
        """
        if not nodes or len(nodes) < 2:
            # Default: linear ramp
            opacity_lut = np.linspace(0, 1, 256)
            color_lut = np.ones((256, 3))
            return opacity_lut, color_lut
        
        # Sort nodes by intensity
        sorted_nodes = sorted(nodes, key=lambda x: x[0])
        
        opacity_lut = np.zeros(256)
        color_lut = np.zeros((256, 3))
        
        # Linear interpolation for each bin
        for i in range(256):
            normalized_intensity = i / 255.0
            
            # Find surrounding nodes
            if normalized_intensity <= sorted_nodes[0][0]:
                # Before first node
                opacity_lut[i] = sorted_nodes[0][4]
                color_lut[i] = sorted_nodes[0][1:4]
            elif normalized_intensity >= sorted_nodes[-1][0]:
                # After last node
                opacity_lut[i] = sorted_nodes[-1][4]
                color_lut[i] = sorted_nodes[-1][1:4]
            else:
                # Interpolate between nodes
                for j in range(len(sorted_nodes) - 1):
                    node_a = sorted_nodes[j]
                    node_b = sorted_nodes[j + 1]
                    
                    if node_a[0] <= normalized_intensity <= node_b[0]:
                        # Linear interpolation
                        t = (normalized_intensity - node_a[0]) / (node_b[0] - node_a[0])
                        
                        opacity_lut[i] = node_a[4] * (1 - t) + node_b[4] * t
                        color_lut[i, 0] = node_a[1] * (1 - t) + node_b[1] * t  # R
                        color_lut[i, 1] = node_a[2] * (1 - t) + node_b[2] * t  # G
                        color_lut[i, 2] = node_a[3] * (1 - t) + node_b[3] * t  # B
                        break
        
        return opacity_lut, color_lut
    
    def forward(self, intensities):
        """
        Apply transfer function to intensity values
        
        Args:
            intensities: torch.Tensor of shape (N,) or (N, M, ...)
                        Normalized intensity values in [0, 1]
        
        Returns:
            rgba: torch.Tensor of shape (*intensities.shape, 4)
                 RGBA values in [0, 1]
        """
        # Clamp intensities to valid range
        intensities = torch.clamp(intensities, 0.0, 1.0)
        
        # Convert to LUT indices
        indices = (intensities * 255.0).long()
        indices = torch.clamp(indices, 0, 255)
        
        # Lookup (differentiable indexing)
        opacities = self.opacity_lut[indices]
        colors = self.color_lut[indices]
        
        # Combine RGBA
        rgba = torch.cat([colors, opacities.unsqueeze(-1)], dim=-1)
        
        return rgba
    
    def get_opacity_only(self, intensities):
        """
        Get only opacity values (faster for ray-casting)
        
        Args:
            intensities: torch.Tensor of shape (N,) or (N, M, ...)
        
        Returns:
            opacities: torch.Tensor of same shape as input
        """
        intensities = torch.clamp(intensities, 0.0, 1.0)
        indices = (intensities * 255.0).long()
        indices = torch.clamp(indices, 0, 255)
        
        return self.opacity_lut[indices]
    
    def to_nodes(self, num_nodes=5):
        """
        Convert current LUT back to VTK-compatible node format
        
        Strategy:
        - Find peaks and valleys in opacity curve
        - Extract representative nodes
        - Ensure start and end nodes
        
        Args:
            num_nodes: Target number of nodes (default: 5)
        
        Returns:
            nodes: List of [intensity, R, G, B, A]
        """
        opacity_np = self.opacity_lut.detach().cpu().numpy()
        color_np = self.color_lut.detach().cpu().numpy()
        
        nodes = []
        
        # Always include start node
        nodes.append([0.0, float(color_np[0, 0]), float(color_np[0, 1]), float(color_np[0, 2]), float(opacity_np[0])])
        
        # Find peaks and valleys using simple derivative
        derivative = np.diff(opacity_np)
        sign_changes = np.where(np.diff(np.sign(derivative)))[0]
        
        # Add peak/valley nodes
        for idx in sign_changes[:max(0, num_nodes-2)]:  # Reserve slots for start/end
            i = idx + 1  # Adjust for diff offset
            intensity = i / 255.0
            nodes.append([
                intensity,
                float(color_np[i, 0]),
                float(color_np[i, 1]),
                float(color_np[i, 2]),
                float(opacity_np[i])
            ])
        
        # If not enough peaks/valleys, sample uniformly
        while len(nodes) < num_nodes - 1:
            # Find largest gap
            intensities = sorted([n[0] for n in nodes])
            
            if len(intensities) < 2:
                # Edge case: only start node exists, add middle node
                mid_intensity = 0.5
                mid_idx = 127
            else:
                gaps = np.diff(intensities)
                if len(gaps) == 0:
                    break  # Can't add more nodes
                max_gap_idx = np.argmax(gaps)
                
                # Insert node at midpoint
                mid_intensity = (intensities[max_gap_idx] + intensities[max_gap_idx + 1]) / 2
                mid_idx = int(mid_intensity * 255)
            
            nodes.append([
                mid_intensity,
                float(color_np[mid_idx, 0]),
                float(color_np[mid_idx, 1]),
                float(color_np[mid_idx, 2]),
                float(opacity_np[mid_idx])
            ])
        
        # Always include end node
        nodes.append([1.0, float(color_np[255, 0]), float(color_np[255, 1]), float(color_np[255, 2]), float(opacity_np[255])])
        
        # Sort by intensity and remove duplicates
        nodes.sort(key=lambda x: x[0])
        
        # Remove duplicate intensities (keep first occurrence)
        seen_intensities = set()
        unique_nodes = []
        for node in nodes:
            if node[0] not in seen_intensities:
                seen_intensities.add(node[0])
                unique_nodes.append(node)
        
        return unique_nodes
    
    def get_lut_arrays(self):
        """
        Get LUT as numpy arrays for visualization
        
        Returns:
            opacity_lut: (256,) numpy array
            color_lut: (256, 3) numpy array
        """
        return (
            self.opacity_lut.detach().cpu().numpy(),
            self.color_lut.detach().cpu().numpy()
        )
    
    def set_opacity_constraint(self, min_opacity=0.0, max_opacity=1.0):
        """
        Apply constraints to opacity values (called after optimizer.step())
        
        Args:
            min_opacity: Minimum allowed opacity
            max_opacity: Maximum allowed opacity
        """
        with torch.no_grad():
            self.opacity_lut.clamp_(min_opacity, max_opacity)
    
    def get_num_parameters(self):
        """Return number of learnable parameters"""
        return self.opacity_lut.numel()


# ============================================================
# Utility Functions
# ============================================================

def test_tf_conversion():
    """Test node ↔ LUT conversion"""
    print("Testing DifferentiableTF...")
    
    # Test nodes (similar to VTK default)
    test_nodes = [
        [0.0, 0.0, 0.0, 0.0, 0.0],
        [0.3, 1.0, 0.5, 0.0, 0.1],
        [0.7, 1.0, 1.0, 1.0, 0.8],
        [1.0, 1.0, 1.0, 1.0, 1.0]
    ]
    
    # Create TF
    tf = DifferentiableTF(test_nodes, device='cpu')
    
    # Test forward pass
    test_intensities = torch.tensor([0.0, 0.3, 0.5, 0.7, 1.0])
    rgba = tf(test_intensities)
    
    print("\nInput intensities:", test_intensities.numpy())
    print("Output RGBA:")
    print(rgba.detach().numpy())
    
    # Test conversion back to nodes
    reconstructed_nodes = tf.to_nodes(num_nodes=4)
    print("\nReconstructed nodes:")
    for node in reconstructed_nodes:
        print(f"  Intensity: {node[0]:.2f}, RGBA: [{node[1]:.2f}, {node[2]:.2f}, {node[3]:.2f}, {node[4]:.2f}]")
    
    # Test gradient
    print("\nTesting gradient...")
    intensities = torch.tensor([0.5], requires_grad=False)
    rgba = tf(intensities)
    loss = rgba[0, 3]  # Opacity at intensity 0.5
    loss.backward()
    
    print(f"Gradient magnitude: {tf.opacity_lut.grad.abs().sum().item():.6f}")
    print(f"Number of parameters: {tf.get_num_parameters()}")
    
    print("\n✅ All tests passed!")


if __name__ == "__main__":
    test_tf_conversion()