//! The generic multimodal runtime (Part E1.2's declarative-assembly
//! maturation): a declared image-text model is assembled from shared
//! components — a vision tower, the embedding-stream connector, and ANY
//! backbone that exposes the embedding-splice contract. Registration
//! files declare the assembly; this runtime is the shared assembly.
//!
//! The tower stays concrete ([`SiglipTower`]) until a second tower
//! architecture exists (the two-instance rule); the backbone boundary is
//! already a trait because the splice contract is what makes the image
//! path inherit the decoder's parity.

use super::tower::SiglipTower;
use crate::chat::registry::{ImagePlacement, ImageTextSpec, ModelForward};

/// The backbone contract behind a declared image-text model: a text decoder
/// that can run a PRECOMPUTED embedding stream (the splice target) and can
/// hand out embedding rows for the text tokens around the image spans.
/// [`Qwen2Native`](crate::chat::registrations) implements it; the bit-exact
/// contract test (`forward_embedded_matches_token_forward_bit_exact`) pins
/// the splice semantics.
pub(crate) trait EmbeddingSpliceBackbone: ModelForward {
    /// The language-model hidden width (the projector's output must match).
    fn hidden_size(&self) -> usize;
    /// The prefill over a precomputed embedding stream — the splice target.
    fn forward_embedded(
        &mut self,
        embeddings: &[f32],
        offset: usize,
        chunk_rows: usize,
    ) -> Result<Vec<f32>, String>;
    /// One text token's embedding row (the tokens around the image spans).
    fn embedding_row_into(&mut self, token: usize, out: &mut [f32]) -> Result<(), String>;
}

/// The assembled image-text runtime: backbone + tower + declaration. Text
/// forwards delegate to the backbone untouched; image forwards run tower →
/// projector → scatter into the embedding stream → the backbone's embedded
/// prefill.
#[derive(Clone)]
pub(crate) struct MultimodalRuntime<B: EmbeddingSpliceBackbone> {
    backbone: B,
    tower: SiglipTower,
    spec: ImageTextSpec,
}

impl<B: EmbeddingSpliceBackbone> MultimodalRuntime<B> {
    /// Assembles the runtime from the declared components.
    pub(crate) fn new(backbone: B, tower: SiglipTower, spec: ImageTextSpec) -> Self {
        Self {
            backbone,
            tower,
            spec,
        }
    }

    /// Projects one image span's pixels through tower + projector —
    /// `[grid², projector_output]`, the rows that replace the image-token
    /// embedding lookups.
    fn project_image(&mut self, pixels: &[f32], count: usize) -> Vec<f32> {
        let hidden_states = self.tower.forward(pixels, self.spec.image_size);
        self.tower.project(&hidden_states, count)
    }
}

impl<B: EmbeddingSpliceBackbone + Clone + 'static> ModelForward for MultimodalRuntime<B> {
    fn forward(&mut self, tokens: &[u32], offset: usize) -> Result<Vec<f32>, String> {
        self.backbone.forward(tokens, offset)
    }

    fn image_spec(&self) -> Option<ImageTextSpec> {
        Some(self.spec)
    }

    /// The splice (Part E1.2): tower → projector → masked-scatter into the
    /// embedding stream, then the backbone's embedded prefill. Image-token
    /// spans take their stream positions (no rope, no KV special-casing —
    /// LLaVA semantics).
    fn forward_with_images(
        &mut self,
        tokens: &[u32],
        images: &[ImagePlacement],
    ) -> Result<Vec<f32>, String> {
        let hidden = self.backbone.hidden_size();
        let mut stream: Vec<f32> = Vec::with_capacity(tokens.len() * hidden);
        let mut row = vec![0f32; hidden];
        let mut placement_index = 0usize;
        let mut token_index = 0usize;
        while token_index < tokens.len() {
            if placement_index < images.len() && images[placement_index].start_idx == token_index
            {
                let placement = &images[placement_index];
                let count = placement.grid_h * placement.grid_w;
                if tokens[token_index] != self.spec.image_token_id {
                    return Err(format!(
                        "image span at {} does not start at the image token {}",
                        token_index, self.spec.image_token_id
                    ));
                }
                if token_index + count > tokens.len() {
                    return Err("image span overruns the token stream".to_string());
                }
                let features = self.project_image(&placement.pixels, count);
                stream.extend_from_slice(&features);
                token_index += count;
                placement_index += 1;
            } else {
                self.backbone
                    .embedding_row_into(tokens[token_index] as usize, &mut row)?;
                stream.extend_from_slice(&row);
                token_index += 1;
            }
        }
        if placement_index != images.len() {
            return Err("an image placement did not land in the token stream".to_string());
        }
        self.backbone.forward_embedded(&stream, 0, 256)
    }

    fn clear_cache(&mut self) {
        self.backbone.clear_cache();
    }

    fn kv_snapshot(&self) -> Option<crate::chat::registry::KvSnapshot> {
        self.backbone.kv_snapshot()
    }

    fn restore_kv_prefix(
        &mut self,
        snapshot: &crate::chat::registry::KvSnapshot,
        positions: usize,
    ) -> bool {
        self.backbone.restore_kv_prefix(snapshot, positions)
    }

    fn device_name(&self) -> &'static str {
        self.backbone.device_name()
    }

    fn as_ant_tier_control(&mut self) -> Option<&mut dyn crate::chat::registry::AntTierControl> {
        self.backbone.as_ant_tier_control()
    }
}
