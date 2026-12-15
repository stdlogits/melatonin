use thiserror::Error;

pub type Result<T> = std::result::Result<T, MelatoninError>;

#[derive(Debug, Error)]
pub enum MelatoninError {
    #[error("GPU initialization failed: {0}")]
    GpuInit(String),

    #[error("GPU device lost ({reason}): {message}")]
    DeviceLost { reason: String, message: String },

    #[error("GPU out of memory: {0}")]
    OutOfMemory(String),

    #[error("shader error: {0}")]
    Shader(String),

    #[error("shape mismatch: {0}")]
    ShapeMismatch(String),

    #[error("invalid site: {0}")]
    InvalidSite(String),

    #[error("invalid hook: {0}")]
    InvalidHook(String),

    #[error("weight loading error: {0}")]
    WeightLoad(String),

    #[error("config error: {0}")]
    Config(String),

    #[error("GPU buffer map error: {0}")]
    BufferMap(String),

    #[error("unsupported: {0}")]
    Unsupported(String),

    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
}
