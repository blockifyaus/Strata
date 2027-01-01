// include/strata/core/geometries/agnes.hpp - Agnes-3.1-Flash (Sapiens AI): q4_lite's shape with eight more layers.
// hidden 2048, 48 layers, 16:2 heads, 32 GDN value heads, 256 experts top-8, ff 512, hc low rank 256 — every number
// identical to q4_lite (Qwen4-35B-A3B) except the depth: Agnes carries 48 trunk layers plus its nextn (MTP) block
// as blk.48 in the file (nextn_predict_layers=1), where Qwen4's is blk.40. The published GGUFs merge the same four
// projections (attn_qkv_gate, ssm_beta_alpha, hc_*_down_inject) that qwen4exp files merge; the reader splits them.
#pragma once

namespace strata::core {

inline constexpr const char* kGeometryName = "agnes";
inline constexpr ModelGeometry kCompiledGeometry = [] {
    ModelGeometry g;
    g.n_embd = 2048;
    g.n_layers = 48;
    g.n_head = 16;
    g.n_head_kv = 2;
    g.ssm_v_heads = 32;
    g.ssm_conv_channels = 2 * g.ssm_state_size * g.ssm_k_heads + g.ssm_state_size * g.ssm_v_heads;
    g.ssm_value_dim = g.ssm_state_size * g.ssm_v_heads;
    g.hc_lr = 256;
    g.n_expert = 256;
    g.n_expert_used = 8;
    g.n_ff = 512;
    g.n_ff_shexp = 512;
    // Agnes-3.1-Flash ships its single nextn (MTP) layer inside the model file as blk.48 (nextn_predict_layers=1).
    // The trunk is 48 layers; the MTP block is loaded separately (drafting), as with q4_lite's blk.40.
    g.n_mtp_layers = 1;
    return g;
}();

}  // namespace strata::core