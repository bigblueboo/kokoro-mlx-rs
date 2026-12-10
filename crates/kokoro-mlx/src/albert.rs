//! PL-BERT: HF `AlbertModel` as configured by Kokoro (`CustomAlbert`, returns last_hidden_state).
//!
//! Config (transformers `AlbertConfig` defaults + Kokoro `plbert`): embedding 128, hidden 768,
//! 12 heads, intermediate 2048, 12 layers sharing ONE layer group (`albert_layer_groups.0`
//! `.albert_layers.0`), `hidden_act = gelu_new` (tanh approximation), LayerNorm eps 1e-12,
//! absolute position embeddings, token_type_ids all zero. Dropout is identity at inference.

use crate::nn::{gelu_new, Embedding, LayerNorm, Linear};
use crate::weights::Weights;
use anyhow::Result;
use mlx_rs::ops::indexing::IndexOp;
use mlx_rs::{ops, Array};

const LN_EPS: f32 = 1e-12;

pub struct Albert {
    word: Embedding,
    position: Array,   // [512, 128]
    token_type0: Array, // [128], row 0 of token_type_embeddings
    emb_ln: LayerNorm,
    mapping_in: Linear,
    qkv: Linear, // fused [768, 3*768]
    dense: Linear,
    attn_ln: LayerNorm,
    ffn: Linear,
    ffn_out: Linear,
    full_ln: LayerNorm,
    num_layers: usize,
    heads: i32,
    hidden: i32,
}

impl Albert {
    pub fn load(w: &Weights, prefix: &str) -> Result<Self> {
        let p = |k: &str| format!("{prefix}.{k}");
        let l = |k: &str| format!("{prefix}.encoder.albert_layer_groups.0.albert_layers.0.{k}");
        let q = Linear::load(w, &l("attention.query"))?;
        let k = Linear::load(w, &l("attention.key"))?;
        let v = Linear::load(w, &l("attention.value"))?;
        let hidden = q.out_dim();
        Ok(Self {
            word: Embedding::load(w, &p("embeddings.word_embeddings"))?,
            position: crate::nn::materialize(w.get(&p("embeddings.position_embeddings.weight"))?)?,
            token_type0: crate::nn::materialize(
                w.get(&p("embeddings.token_type_embeddings.weight"))?.index(0),
            )?,
            emb_ln: LayerNorm::load(w, &p("embeddings.LayerNorm"), LN_EPS)?,
            mapping_in: Linear::load(w, &p("encoder.embedding_hidden_mapping_in"))?,
            qkv: Linear::fuse(&[q, k, v])?,
            dense: Linear::load(w, &l("attention.dense"))?,
            attn_ln: LayerNorm::load(w, &l("attention.LayerNorm"), LN_EPS)?,
            ffn: Linear::load(w, &l("ffn"))?,
            ffn_out: Linear::load(w, &l("ffn_output"))?,
            full_ln: LayerNorm::load(w, &l("full_layer_layer_norm"), LN_EPS)?,
            num_layers: 12,
            heads: 12,
            hidden,
        })
    }

    pub fn max_positions(&self) -> i32 {
        self.position.shape()[0]
    }

    /// `ids`: `[B, T]` int32. `pad_mask`: optional `[B, T]` bool, true = padding (upstream passes
    /// `attention_mask = ~text_mask`). Returns last hidden state `[B, T, 768]`.
    pub fn forward(&self, ids: &Array, pad_mask: Option<&Array>) -> Result<Array> {
        let t = ids.shape()[1];
        anyhow::ensure!(t <= self.max_positions(), "ALBERT input of {t} tokens exceeds {}", self.max_positions());
        let pos = self.position.index(..t); // [T, 128]
        let e = self.word.forward(ids)?.add(&self.token_type0)?.add(&pos)?;
        let e = self.emb_ln.forward(&e)?;
        let mut h = self.mapping_in.forward(&e)?;

        // HF additive mask: (1 - mask) * finfo.min on padded keys -> [B, 1, 1, T].
        let add_mask = match pad_mask {
            None => None,
            Some(m) => {
                let neg = ops::select(m, Array::from_f32(f32::MIN), Array::from_f32(0.0))?;
                Some(neg.expand_dims_axes(&[1, 2])?)
            }
        };
        for _ in 0..self.num_layers {
            h = self.layer(&h, add_mask.as_ref())?;
        }
        Ok(h)
    }

    fn layer(&self, x: &Array, add_mask: Option<&Array>) -> Result<Array> {
        let shape = x.shape();
        let (b, t) = (shape[0], shape[1]);
        let hd = self.hidden / self.heads;
        let qkv = self.qkv.forward(x)?.reshape(&[b, t, 3, self.heads, hd])?;
        let qkv = qkv.transpose_axes(&[2, 0, 3, 1, 4])?; // [3, B, H, T, hd]
        let (q, k, v) = (qkv.index(0), qkv.index(1), qkv.index(2));
        let scale = 1.0 / (hd as f32).sqrt();
        let mask = add_mask.map(mlx_rs::fast::ScaledDotProductAttentionMask::Array);
        let ctx = mlx_rs::fast::scaled_dot_product_attention(&q, &k, &v, scale, mask, None)?;
        let ctx = ctx.transpose_axes(&[0, 2, 1, 3])?.reshape(&[b, t, self.hidden])?;
        let attn = self.attn_ln.forward(&x.add(self.dense.forward(&ctx)?)?)?;
        let f = self.ffn_out.forward(&gelu_new(&self.ffn.forward(&attn)?)?)?;
        self.full_ln.forward(&f.add(&attn)?)
    }
}
