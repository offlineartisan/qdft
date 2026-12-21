use gedk::prelude::*;

pub struct QdftDashboard {
    pub backend: &'static str,
    pub samplerate: f64,
    pub n_bins: usize,
    pub resolution: f64,
    pub quality: f64,
    pub latency: f64,
}

impl Default for QdftDashboard {
    fn default() -> Self {
        Self {
            backend: "rust",
            samplerate: 44_100.0,
            n_bins: 211,
            resolution: 24.0,
            quality: 0.0,
            latency: 0.0,
        }
    }
}

impl Render for QdftDashboard {
    fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
        div().flex().flex_col().child(format!(
            "qdft [{}] sr={:.0} Hz bins={} res={:.0} q={:.1} lat={:.1}",
            self.backend, self.samplerate, self.n_bins, self.resolution, self.quality, self.latency,
        ))
    }
}
