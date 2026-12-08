use std::path::Path;

const FALLBACK: &str = r#"<!doctype html>
<html lang="en" data-theme="dark">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>T4 Studio</title>
<style>
html,body{height:100%;margin:0;background:#09090b;color:#fafafa;font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}
body{display:grid;place-items:center}
main{max-width:560px;padding:32px;text-align:center}
h1{font-size:18px;font-weight:600;margin:0 0 8px}
p{color:#a1a1aa;font-size:13px;line-height:1.6;margin:0 0 14px}
code{display:inline-block;padding:6px 9px;border:1px solid #27272a;border-radius:6px;background:#141416;color:#d4d4d8;font-size:12px}
</style>
</head>
<body>
<main>
<h1>T4 Studio frontend is not built</h1>
<p>The Tauri shell is running, but the Leptos WebAssembly bundle is missing.</p>
<p>Build it once, then rebuild the app:</p>
<code>cd crates/t4-studio-ui &amp;&amp; trunk build --release --dist ../t4-studio/dist</code>
</main>
</body>
</html>
"#;

fn main() {
    let dist = Path::new("dist");
    if !dist.join("index.html").exists() {
        let _ = std::fs::create_dir_all(dist);
        let _ = std::fs::write(dist.join("index.html"), FALLBACK);
    }
    tauri_build::build();
}
