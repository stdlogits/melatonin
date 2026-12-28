use serde::{Deserialize, Serialize};
use std::fmt;

/// Named activation point inside a model graph (e.g. `"blocks.0.mlp.act"`).
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct SiteId(pub String);

impl SiteId {
    pub fn new(name: impl Into<String>) -> Self {
        Self(name.into())
    }

    pub fn block(layer: usize, suffix: &str) -> Self {
        Self(format!("blocks.{layer}.{suffix}"))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl From<&str> for SiteId {
    fn from(s: &str) -> Self {
        Self(s.to_owned())
    }
}

impl From<String> for SiteId {
    fn from(s: String) -> Self {
        Self(s)
    }
}

impl fmt::Display for SiteId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// Semantic category of a named site.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SiteKind {
    Embed,
    Residual,
    ResidualRoute,
    Norm,
    AttentionQ,
    AttentionK,
    AttentionV,
    AttentionQMap,
    AttentionQRot,
    AttentionKRot,
    AttentionPattern,
    AttentionGate,
    AttentionZ,
    AttentionOut,
    DeltaNetConv,
    DeltaNetBeta,
    DeltaNetDecay,
    DeltaNetQueryKey,
    DeltaNetQueryRead,
    DeltaNetO,
    MlpGate,
    MlpUp,
    MlpPre,
    MlpAct,
    MlpOut,
    MoeRouterLogits,
    MoeRouterWeights,
    MoeRouterIndices,
    MoeExpertOut,
    MoeExpertNorm,
    MoeSharedAct,
    Logits,
}

/// Metadata describing an exposed site on a loaded model.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SiteDescriptor {
    pub name: String,
    pub layer: Option<usize>,
    pub kind: SiteKind,
    /// Trailing feature dimensions (after `[batch, seq_len]`), empty if dynamic (e.g. `attn.pattern`).
    pub feature_dims: Vec<usize>,
    /// Natural unit width along the flattened feature dimension (`1` for neurons/attn-neurons, `head_dim` for heads).
    pub unit_width: Option<usize>,
    pub description: String,
}

impl SiteDescriptor {
    pub fn new(
        name: impl Into<String>,
        layer: Option<usize>,
        kind: SiteKind,
        feature_dims: Vec<usize>,
        unit_width: Option<usize>,
        description: impl Into<String>,
    ) -> Self {
        Self {
            name: name.into(),
            layer,
            kind,
            feature_dims,
            unit_width,
            description: description.into(),
        }
    }
}
