use gedk::prelude::*;

/// Minimal headless-safe GEDK view summarizing the active `wavelib` configuration.
pub struct WavelibView {
    pub backend: &'static str,
    pub wavelet: &'static str,
    pub method: &'static str,
    pub ext: &'static str,
    pub cmethod: &'static str,
    pub sig_len: usize,
    pub levels: usize,
}

impl Default for WavelibView {
    fn default() -> Self {
        Self {
            backend: "rust",
            wavelet: "db4",
            method: "dwt",
            ext: "per",
            cmethod: "direct",
            sig_len: 1024,
            levels: 4,
        }
    }
}

impl Render for WavelibView {
    fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
        div().flex().flex_col().child(format!(
            "wavelib [{}] wavelet={} method={} ext={} conv={} N={} J={}",
            self.backend,
            self.wavelet,
            self.method,
            self.ext,
            self.cmethod,
            self.sig_len,
            self.levels,
        ))
    }
}
