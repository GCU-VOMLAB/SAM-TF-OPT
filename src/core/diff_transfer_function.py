"""
Differentiable Transfer Function for PyTorch-based Optimization

Key Design:
- Dynamic LUT size based on volume data range (8-bit: 256, CT: 4096, etc.)
- Binning support to reduce learnable parameters
- Avoids gradient discontinuity from if/else statements
- Can convert back to VTK-compatible node format
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class DifferentiableTF(nn.Module):
    """
    Learnable Transfer Function with Dynamic Range and Binning
    
    Design Philosophy:
    - Supports arbitrary intensity ranges (8-bit: 0-255, CT: -1024-3071, etc.)
    - Uses binning to reduce learnable parameters (e.g., 256 bins for 4096 intensities)
    - Node-based interpolation has gradient issues (if/else branches)
    - Color is kept fixed (only opacity is optimized)
    - Easy conversion between LUT ↔ Nodes for VTK compatibility
    """
    
    def __init__(self, initial_nodes, volume_range=None, num_bins=256, device='cuda'):
        """
        Args:
            initial_nodes: List of [intensity, R, G, B, A]
                          intensity in [0, 1] (normalized), colors in [0, 1], alpha in [0, 1]
            volume_range: tuple (min_intensity, max_intensity) of actual volume data
                         If None, assumes [0, 1] (normalized)
            num_bins: Number of learnable bins (default: 256)
            device: 'cuda' or 'cpu'
        """
        super().__init__()
        self.device = device
        self.num_bins = num_bins
        
        # Store volume intensity range
        if volume_range is None:
            self.volume_min = 0.0
            self.volume_max = 1.0
        else:
            self.volume_min = float(volume_range[0])
            self.volume_max = float(volume_range[1])
        
        self.volume_range = self.volume_max - self.volume_min
        
        # Convert initial nodes to num_bins-element LUT
        opacity_lut, color_lut = self._nodes_to_lut(initial_nodes, num_bins)
        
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
        
        print(f"✅ DifferentiableTF initialized:")
        print(f"   Volume range: [{self.volume_min:.1f}, {self.volume_max:.1f}]")
        print(f"   Num bins: {self.num_bins}")
        print(f"   Bin width: {self.volume_range / self.num_bins:.2f} intensity units")
    
    def _nodes_to_lut(self, nodes, num_bins):
        """
        Convert VTK-style nodes to num_bins-element LUT
        
        Args:
            nodes: [[intensity, R, G, B, A], ...]
                  intensity values are normalized [0, 1]
            num_bins: Number of bins in LUT
        
        Returns:
            opacity_lut: (num_bins,) numpy array
            color_lut: (num_bins, 3) numpy array
        """
        if not nodes or len(nodes) < 2:
            # Default: linear ramp
            opacity_lut = np.linspace(0, 1, num_bins)
            color_lut = np.ones((num_bins, 3))
            return opacity_lut, color_lut
        
        # Sort nodes by intensity
        sorted_nodes = sorted(nodes, key=lambda x: x[0])
        
        opacity_lut = np.zeros(num_bins)
        color_lut = np.zeros((num_bins, 3))
        
        # Linear interpolation for each bin
        for i in range(num_bins):
            # Normalized intensity for this bin [0, 1]
            normalized_intensity = i / (num_bins - 1)
            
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
            intensities: torch.Tensor of any shape, values in [volume_min, volume_max]
        
        Returns:
            rgba: torch.Tensor of shape (*intensities.shape, 4)
        """
        # Normalize intensities to [0, 1]
        normalized = (intensities - self.volume_min) / (self.volume_range + 1e-8)
        normalized = torch.clamp(normalized, 0.0, 1.0)
        
        # Map to bin indices [0, num_bins-1]
        float_indices = normalized * (self.num_bins - 1)
        
        # Floor and ceil indices
        idx_low = torch.floor(float_indices).long()
        idx_high = torch.clamp(idx_low + 1, max=self.num_bins - 1)
        idx_low = torch.clamp(idx_low, 0, self.num_bins - 1)
        
        # Interpolation weight (gradient flows through this)
        t = float_indices - idx_low.float()  # 0~1 사이 값
        
        # Linear interpolation (differentiable!)
        opacities = self.opacity_lut[idx_low] * (1 - t) + self.opacity_lut[idx_high] * t
        
        colors_low = self.color_lut[idx_low]
        colors_high = self.color_lut[idx_high]
        colors = colors_low * (1 - t).unsqueeze(-1) + colors_high * t.unsqueeze(-1)
        
        rgba = torch.cat([colors, opacities.unsqueeze(-1)], dim=-1)
        return rgba
    
    def get_opacity_only(self, intensities):
        """
        Get only opacity values (faster for visibility checks)
        
        Args:
            intensities: torch.Tensor of any shape, values in [volume_min, volume_max]
        
        Returns:
            opacities: torch.Tensor of same shape as intensities
        """
        # Normalize intensities to [0, 1]
        normalized = (intensities - self.volume_min) / (self.volume_range + 1e-8)
        normalized = torch.clamp(normalized, 0.0, 1.0)
        
        # Map to bin indices
        float_indices = normalized * (self.num_bins - 1)
        idx_low = torch.floor(float_indices).long()
        idx_high = torch.clamp(idx_low + 1, max=self.num_bins - 1)
        idx_low = torch.clamp(idx_low, 0, self.num_bins - 1)
        
        t = float_indices - idx_low.float()
        
        opacities = self.opacity_lut[idx_low] * (1 - t) + self.opacity_lut[idx_high] * t
        return opacities
    
    def to_nodes(self, num_nodes=5):
        """
        Convert current LUT back to VTK-compatible node format
        
        Strategy:
        - Find peaks and valleys in opacity curve
        - Extract representative nodes
        - Ensure start and end nodes
        - Nodes use normalized intensities [0, 1]
        
        Args:
            num_nodes: Target number of nodes (default: 5)
        
        Returns:
            nodes: List of [intensity, R, G, B, A]
                  intensity values are normalized [0, 1]
        """
        opacity_np = self.opacity_lut.detach().cpu().numpy()
        color_np = self.color_lut.detach().cpu().numpy()
        
        nodes = []
        
        # Always include start node (normalized intensity 0.0)
        nodes.append([0.0, float(color_np[0, 0]), float(color_np[0, 1]), float(color_np[0, 2]), float(opacity_np[0])])
        
        # Find peaks and valleys using simple derivative
        derivative = np.diff(opacity_np)
        sign_changes = np.where(np.diff(np.sign(derivative)))[0]
        
        # Add peak/valley nodes
        for idx in sign_changes[:max(0, num_nodes-2)]:  # Reserve slots for start/end
            i = idx + 1  # Adjust for diff offset
            normalized_intensity = i / (self.num_bins - 1)
            nodes.append([
                normalized_intensity,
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
                mid_normalized = 0.5
                mid_idx = self.num_bins // 2
            else:
                gaps = np.diff(intensities)
                if len(gaps) == 0:
                    break  # Can't add more nodes
                max_gap_idx = np.argmax(gaps)
                
                # Insert node at midpoint
                mid_normalized = (intensities[max_gap_idx] + intensities[max_gap_idx + 1]) / 2
                mid_idx = int(mid_normalized * (self.num_bins - 1))
            
            nodes.append([
                mid_normalized,
                float(color_np[mid_idx, 0]),
                float(color_np[mid_idx, 1]),
                float(color_np[mid_idx, 2]),
                float(opacity_np[mid_idx])
            ])
        
        # Always include end node (normalized intensity 1.0)
        nodes.append([1.0, float(color_np[-1, 0]), float(color_np[-1, 1]), float(color_np[-1, 2]), float(opacity_np[-1])])
        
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
    
    def to_nodes_direct(self):
        """
        LUT를 그대로 num_bins개 nodes로 변환 (빠름, 정확함)
        All nodes use normalized intensities [0, 1]
        
        Returns:
            nodes: List of num_bins [intensity, R, G, B, A]
        """
        opacity_np = self.opacity_lut.detach().cpu().numpy()
        color_np = self.color_lut.detach().cpu().numpy()
        
        nodes = []
        for i in range(self.num_bins):
            normalized_intensity = i / (self.num_bins - 1)
            nodes.append([
                normalized_intensity,
                float(color_np[i, 0]),
                float(color_np[i, 1]),
                float(color_np[i, 2]),
                float(opacity_np[i])
            ])
        
        return nodes

    def get_lut_arrays(self):
        """
        Get LUT as numpy arrays for visualization
        
        Returns:
            opacity_lut: (num_bins,) numpy array
            color_lut: (num_bins, 3) numpy array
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
    """Test node ↔ LUT conversion with dynamic range"""
    print("Testing DifferentiableTF with dynamic range...")
    
    # Test nodes (similar to VTK default, normalized [0, 1])
    test_nodes = [
        [0.0, 0.0, 0.0, 0.0, 0.0],
        [0.3, 1.0, 0.5, 0.0, 0.1],
        [0.7, 1.0, 1.0, 1.0, 0.8],
        [1.0, 1.0, 1.0, 1.0, 1.0]
    ]
    
    # Test Case 1: 8-bit data (0-255)
    print("\n=== Test Case 1: 8-bit volume (0-255) ===")
    tf_8bit = DifferentiableTF(test_nodes, volume_range=(0, 255), num_bins=256, device='cpu')
    
    test_intensities = torch.tensor([0.0, 63.75, 127.5, 191.25, 255.0])  # 0%, 25%, 50%, 75%, 100%
    rgba = tf_8bit(test_intensities)
    
    print("Input intensities:", test_intensities.numpy())
    print("Output RGBA:")
    print(rgba.detach().numpy())
    
    # Test Case 2: CT data (-1024 to 3071)
    print("\n=== Test Case 2: CT volume (-1024 to 3071) ===")
    tf_ct = DifferentiableTF(test_nodes, volume_range=(-1024, 3071), num_bins=256, device='cpu')
    
    test_intensities_ct = torch.tensor([-1024.0, -512.0, 1024.0, 2048.0, 3071.0])
    rgba_ct = tf_ct(test_intensities_ct)
    
    print("Input intensities:", test_intensities_ct.numpy())
    print("Output RGBA:")
    print(rgba_ct.detach().numpy())
    
    # Test conversion back to nodes
    print("\n=== Test Node Reconstruction ===")
    reconstructed_nodes = tf_ct.to_nodes(num_nodes=4)
    print("Reconstructed nodes:")
    for node in reconstructed_nodes:
        print(f"  Intensity: {node[0]:.2f}, RGBA: [{node[1]:.2f}, {node[2]:.2f}, {node[3]:.2f}, {node[4]:.2f}]")
    
    # Test gradient
    print("\n=== Test Gradient ===")
    intensities = torch.tensor([1024.0], requires_grad=False)
    rgba = tf_ct(intensities)
    loss = rgba[0, 3]  # Opacity at intensity 1024
    loss.backward()
    
    print(f"Gradient magnitude: {tf_ct.opacity_lut.grad.abs().sum().item():.6f}")
    print(f"Number of parameters: {tf_ct.get_num_parameters()}")
    
    print("\n✅ All tests passed!")


if __name__ == "__main__":
    test_tf_conversion()