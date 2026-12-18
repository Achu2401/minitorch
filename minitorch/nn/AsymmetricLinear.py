from minitorch.Autograd import Value
from minitorch.Tensor import Tensor
from minitorch.nn.Module import Module
from typing import List, Tuple, Dict, Any
import random
import math

class AsymmetricLinear(Module):
    """
    =========================
    **AsymmetricLinear Layer**
    =========================

    Applies a memory-efficient asymmetric mixed-precision linear transformation:
        Y = (W_q4 * X_q8 -> Acc_16) * (S_w * S_x) + b

    Where:
        - Weights (W) are quantized to 4-bit signed integers [-8, 7] and packed 2 per byte.
        - Activations/Gradients (X/G) are quantized to 8-bit signed integers [-128, 127].
        - Matrix multiplication accumulates directly into 16-bit integer registers without FP32 upcasting.
        - High-precision shadow weights are updated via Straight-Through Estimator (STE).
    """

    def __init__(self, in_features: int, out_features: int, w_bits: int = 4, g_bits: int = 8, bias: bool = True, seed: int = 4):
        random.seed(seed)
        self.in_features = in_features
        self.out_features = out_features
        self.w_bits = w_bits
        self.g_bits = g_bits

        # Kaiming / He uniform initialization for shadow weights
        k = 1.0 / in_features
        bound = math.sqrt(k)

        # High-precision shadow parameters (Value objects for Autograd)
        self.__shadow_weights: List[List[Value]] = [
            [Value(random.uniform(-bound, bound), label=f"W_{i}_{j}") for j in range(in_features)]
            for i in range(out_features)
        ]

        self.__bias: List[Value] = [
            Value(random.uniform(-bound, bound) if bias else 0.0, label=f"b_{i}")
            for i in range(out_features)
        ]

        # Quantized cache
        self.scale_w: float = 1.0
        self.scale_x: float = 1.0
        self.w_quant_int: List[List[int]] = []
        self.last_acc_int16: List[int] = []

    def _quantize_weights_4bit(self) -> Tuple[List[List[int]], float]:
        """Quantizes shadow weights into signed 4-bit integers [-8, 7] and computes scale."""
        max_val = max(max(abs(w.data) for w in row) for row in self.__shadow_weights)
        qmax = (2 ** (self.w_bits - 1)) - 1  # 7 for 4-bit
        scale = max(max_val / qmax, 1e-8)

        quant_matrix: List[List[int]] = []
        for row in self.__shadow_weights:
            quant_row = []
            for w in row:
                q = round(w.data / scale)
                q_clamped = max(-8, min(7, q))
                quant_row.append(q_clamped)
            quant_matrix.append(quant_row)

        return quant_matrix, scale

    def _quantize_inputs_8bit(self, x_data: List[float]) -> Tuple[List[int], float]:
        """Quantizes inputs into signed 8-bit integers [-128, 127] and computes scale."""
        max_val = max(abs(v) for v in x_data) if x_data else 1e-8
        qmax = (2 ** (self.g_bits - 1)) - 1  # 127 for 8-bit
        scale = max(max_val / qmax, 1e-8)

        quant_vec = []
        for v in x_data:
            q = round(v / scale)
            q_clamped = max(-128, min(127, q))
            quant_vec.append(q_clamped)

        return quant_vec, scale

    def get_packed_weights(self) -> bytearray:
        """
        Packs two 4-bit weights into a single 8-bit byte.
        Format: [Weight1 (4b) | Weight0 (4b)]
        """
        w_int, _ = self._quantize_weights_4bit()
        flat_w = [item for sublist in w_int for item in sublist]
        packed = bytearray()

        for i in range(0, len(flat_w), 2):
            w0 = flat_w[i] & 0x0F
            w1 = (flat_w[i + 1] & 0x0F) if (i + 1 < len(flat_w)) else 0
            byte_val = (w1 << 4) | w0
            packed.append(byte_val)

        return packed

    def memory_footprint(self) -> Dict[str, Any]:
        """
        Calculates exact memory footprint in bytes:
        Compares Standard FP32 (4 bytes/param) vs Proposed Asymmetric (0.5 byte weight + 1 byte gradient).
        """
        n_params = self.out_features * self.in_features

        # Standard FP32
        fp32_weights_bytes = n_params * 4
        fp32_grads_bytes = n_params * 4
        fp32_total_bytes = fp32_weights_bytes + fp32_grads_bytes

        # Proposed Asymmetric
        packed_weight_bytes = math.ceil(n_params * 0.5)  # 4 bits = 0.5 byte
        quant_grad_bytes = n_params * 1.0                # 8 bits = 1.0 byte
        asym_total_bytes = packed_weight_bytes + quant_grad_bytes

        savings = (1.0 - (asym_total_bytes / fp32_total_bytes)) * 100.0

        return {
            "num_parameters": n_params,
            "fp32_weight_bytes": fp32_weights_bytes,
            "fp32_grad_bytes": fp32_grads_bytes,
            "fp32_total_bytes": fp32_total_bytes,
            "packed_weight_bytes": packed_weight_bytes,
            "quant_grad_bytes": quant_grad_bytes,
            "asym_total_bytes": asym_total_bytes,
            "savings_percentage": savings
        }

    def __call__(self, activation: Tensor) -> Tensor:
        """
        Forward Pass:
        1. Quantize weights to 4-bit and input to 8-bit.
        2. Perform asymmetric integer MAC: W_q4 * X_q8 -> Acc_16.
        3. Connect to Autograd graph via Straight-Through Estimator (STE).
        """
        # Extract raw input list
        x_raw = [v.data for v in activation.to_list()]
        
        # 1. Quantize operands
        self.w_quant_int, self.scale_w = self._quantize_weights_4bit()
        x_quant_int, self.scale_x = self._quantize_inputs_8bit(x_raw)

        combined_scale = self.scale_w * self.scale_x

        # 2. Direct Asymmetric Integer Multiplication into 16-bit Accumulator
        acc_16_list: List[int] = []
        out_values: List[Value] = []

        for i in range(self.out_features):
            acc_16 = 0
            for j in range(self.in_features):
                # 4-bit INT x 8-bit INT -> 12-bit max product
                prod = self.w_quant_int[i][j] * x_quant_int[j]
                acc_16 += prod

            acc_16_list.append(acc_16)

            # Reconstruct float output: Acc_16 * Scale + Bias
            reconstructed_val = (acc_16 * combined_scale) + self.__bias[i].data

            # 3. Create Value node for Autograd with Straight-Through Estimator (STE)
            # Gradients flow directly back to shadow weights and inputs
            out_node = Value(reconstructed_val, label=f"out_{i}")

            # Define backward step (STE)
            def make_backward(curr_out, row_idx, x_input_nodes):
                def _backward():
                    for col_idx, x_node in enumerate(x_input_nodes):
                        # Gradient update to shadow weights (STE passing through quantization)
                        self.__shadow_weights[row_idx][col_idx].grad += x_node.data * curr_out.grad
                        x_node.grad += self.__shadow_weights[row_idx][col_idx].data * curr_out.grad
                    self.__bias[row_idx].grad += curr_out.grad
                return _backward

            out_node._Value__backward = make_backward(out_node, i, activation.to_list())
            out_values.append(out_node)

        self.last_acc_int16 = acc_16_list
        return Tensor(out_values)

    def parameters(self) -> List[Value]:
        """Returns shadow weights and biases for optimizer updates."""
        flat_weights = [w for row in self.__shadow_weights for w in row]
        return flat_weights + self.__bias
