//! Thin typed wrappers over the Tauri 2 global API.
//!
//! The window is created with `withGlobalTauri`, so `window.__TAURI__.core`
//! and `window.__TAURI__.event` are available without a JS bundle or a
//! generated client. Every call here is Rust; the only JS is the Tauri
//! runtime itself.

use serde::de::DeserializeOwned;
use serde::Deserialize;
use wasm_bindgen::prelude::*;
use wasm_bindgen_futures::{spawn_local, JsFuture};

#[wasm_bindgen]
extern "C" {
    #[wasm_bindgen(js_namespace = ["window", "__TAURI__", "core"], js_name = invoke, catch)]
    fn tauri_invoke(cmd: &str, args: JsValue) -> Result<js_sys::Promise, JsValue>;

    #[wasm_bindgen(js_namespace = ["window", "__TAURI__", "event"], js_name = listen, catch)]
    fn tauri_listen(event: &str, handler: &js_sys::Function) -> Result<js_sys::Promise, JsValue>;
}

fn js_error(value: &JsValue) -> String {
    value
        .as_string()
        .or_else(|| {
            js_sys::Reflect::get(value, &JsValue::from_str("message"))
                .ok()?
                .as_string()
        })
        .unwrap_or_else(|| format!("{value:?}"))
}

pub async fn invoke<T: DeserializeOwned>(
    cmd: &str,
    args: Option<serde_json::Value>,
) -> Result<T, String> {
    let args = args.unwrap_or_else(|| serde_json::Value::Object(Default::default()));
    let args = serde_wasm_bindgen::to_value(&args).map_err(|e| e.to_string())?;
    let promise = tauri_invoke(cmd, args).map_err(|e| js_error(&e))?;
    let value = JsFuture::from(promise).await.map_err(|e| js_error(&e))?;
    serde_wasm_bindgen::from_value::<T>(value).map_err(|e| e.to_string())
}

#[derive(Deserialize)]
struct EventEnvelope<T> {
    payload: T,
}

/// Subscribe to a Tauri event. The listener lives for the app's lifetime.
pub fn listen<T>(event: &str, callback: impl Fn(T) + 'static)
where
    T: DeserializeOwned + 'static,
{
    let closure = Closure::<dyn FnMut(JsValue)>::new(move |value: JsValue| {
        if let Ok(envelope) = serde_wasm_bindgen::from_value::<EventEnvelope<T>>(value) {
            callback(envelope.payload);
        }
    });
    match tauri_listen(event, closure.as_ref().unchecked_ref()) {
        Ok(promise) => {
            spawn_local(async move {
                let _ = JsFuture::from(promise).await;
            });
            closure.forget();
        }
        Err(_) => {
            // No Tauri runtime (e.g. `trunk serve` in a plain browser).
        }
    }
}

pub fn copy_text(text: String) {
    let Some(window) = web_sys::window() else {
        return;
    };
    let clipboard = window.navigator().clipboard();
    let _ = clipboard.write_text(&text);
}

pub fn storage_set(key: &str, value: &str) {
    if let Some(storage) = web_sys::window().and_then(|w| w.local_storage().ok().flatten()) {
        let _ = storage.set_item(key, value);
    }
}

pub fn storage_get(key: &str) -> Option<String> {
    web_sys::window()
        .and_then(|w| w.local_storage().ok().flatten())
        .and_then(|storage| storage.get_item(key).ok().flatten())
}
