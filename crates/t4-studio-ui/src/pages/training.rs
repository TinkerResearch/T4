//! Training workspace: run configuration, advanced controls and the live
//! monitor fed by real trainer events.

use leptos::*;
use wasm_bindgen_futures::spawn_local;

use crate::api;
use crate::components::{
    ChartSeries, EmptyState, ErrorBanner, Field, Icon, LineChart, Metric, Panel, PanelHead,
    ProgressBar, Segmented, StatePill, Toggle,
};
use crate::pages::PageHeader;
use crate::state::{
    decimate_points, format_duration, format_float, format_opt_bytes, format_opt_duration,
    format_opt_percent, mode_label, AppCtx, Page, ToastKind,
};

#[component]
pub fn TrainingPage() -> impl IntoView {
    let ctx = expect_context::<AppCtx>();
    let settings = ctx.settings.get_untracked();
    let mut initial = settings.last_training.clone();
    if initial.output_dir.trim().is_empty() {
        initial.output_dir = settings.output_dir.clone();
    }
    let cfg = create_rw_signal(initial);
    let models = create_rw_signal(Vec::<t4_studio_api::ModelInfo>::new());
    let datasets = create_rw_signal(Vec::<t4_studio_api::DatasetInfo>::new());
    let tab = create_rw_signal("basic".to_string());
    let start_error = create_rw_signal(None::<String>);
    let starting = create_rw_signal(false);
    let model_select = create_node_ref::<html::Select>();
    let dataset_select = create_node_ref::<html::Select>();

    create_effect(move |_| {
        let path = cfg.get().model_dir;
        let _ = models.get();
        if let Some(el) = model_select.get() {
            if el.value() != path {
                el.set_value(&path);
            }
        }
    });
    create_effect(move |_| {
        let path = cfg.get().dataset_path;
        let _ = datasets.get();
        if let Some(el) = dataset_select.get() {
            if el.value() != path {
                el.set_value(&path);
            }
        }
    });

    create_effect(move |_| {
        let _ = ctx.data_revision.get();
        spawn_local(async move {
            if let Ok(m) = api::list_models().await {
                models.set(m);
            }
            if let Ok(d) = api::list_datasets().await {
                datasets.set(d);
            }
        });
    });

    create_effect(move |_| {
        if let Some(path) = ctx.pending_model.get() {
            cfg.update(|c| c.model_dir = path);
            ctx.pending_model.set(None);
        }
        if let Some(path) = ctx.pending_dataset.get() {
            cfg.update(|c| c.dataset_path = path);
            ctx.pending_dataset.set(None);
        }
    });

    create_effect(move |_| {
        let ms = models.get();
        if cfg.get_untracked().model_dir.trim().is_empty() {
            if let Some(m) = ms.first() {
                cfg.update(|c| c.model_dir = m.path.clone());
            }
        }
    });
    create_effect(move |_| {
        let ds = datasets.get();
        if cfg.get_untracked().dataset_path.trim().is_empty() {
            if let Some(d) = ds.first() {
                cfg.update(|c| c.dataset_path = d.path.clone());
            }
        }
    });

    let mode = Signal::derive(move || cfg.get().mode);
    let set_text = move |f: fn(&mut t4_studio_api::TrainingConfig, String), value: String| {
        cfg.update(|c| f(c, value));
    };
    let set_usize = move |f: fn(&mut t4_studio_api::TrainingConfig, usize), value: String| {
        if let Ok(v) = value.parse::<usize>() {
            cfg.update(|c| f(c, v));
        }
    };
    let set_f64 = move |f: fn(&mut t4_studio_api::TrainingConfig, f64), value: String| {
        if let Ok(v) = value.parse::<f64>() {
            cfg.update(|c| f(c, v));
        }
    };
    let browse_model = move |_| {
        spawn_local(async move {
            if let Ok(Some(path)) = api::pick_path("directory").await {
                cfg.update(|c| c.model_dir = path);
            }
        });
    };
    let browse_dataset = move |_| {
        spawn_local(async move {
            if let Ok(Some(path)) = api::pick_path("dataset").await {
                cfg.update(|c| c.dataset_path = path);
            }
        });
    };
    let browse_output = move |_| {
        spawn_local(async move {
            if let Ok(Some(path)) = api::pick_path("directory").await {
                cfg.update(|c| c.output_dir = path);
            }
        });
    };
    let reset = move |_| {
        let s = ctx.settings.get_untracked();
        let defaults = t4_studio_api::TrainingConfig {
            model_dir: cfg.get_untracked().model_dir,
            dataset_path: cfg.get_untracked().dataset_path,
            output_dir: s.output_dir,
            ..Default::default()
        };
        cfg.set(defaults);
        start_error.set(None);
    };
    let start = move |_| {
        let config = cfg.get_untracked();
        if config.model_dir.trim().is_empty() {
            start_error.set(Some("Choose a model directory.".into()));
            return;
        }
        if config.dataset_path.trim().is_empty() {
            start_error.set(Some("Choose a dataset.".into()));
            return;
        }
        start_error.set(None);
        starting.set(true);
        let mut settings = ctx.settings.get_untracked();
        settings.last_training = config.clone();
        ctx.settings.set(settings.clone());
        spawn_local(async move {
            let _ = api::save_settings(settings).await;
            match api::start_training(config).await {
                Ok(status) => {
                    ctx.losses.set(Vec::new());
                    ctx.eval_losses.set(Vec::new());
                    ctx.status.set(status);
                    ctx.toast(ToastKind::Info, "Training started");
                    ctx.reload();
                }
                Err(e) => start_error.set(Some(e)),
            }
            starting.set(false);
        });
    };
    let pause = move |_| {
        spawn_local(async move {
            match api::pause_training().await {
                Ok(s) => ctx.status.set(s),
                Err(e) => ctx.error(e),
            }
        });
    };
    let resume = move |_| {
        spawn_local(async move {
            match api::resume_training().await {
                Ok(s) => ctx.status.set(s),
                Err(e) => ctx.error(e),
            }
        });
    };
    let stop = move |_| {
        spawn_local(async move {
            match api::stop_training().await {
                Ok(s) => ctx.status.set(s),
                Err(e) => ctx.error(e),
            }
        });
    };
    let demo = move |_| {
        spawn_local(async move {
            match api::create_demo_workspace().await {
                Ok(_) => {
                    ctx.toast(ToastKind::Success, "Demo model and dataset created");
                    ctx.reload();
                }
                Err(e) => ctx.error(e),
            }
        });
    };

    view! {
        <div class="page training-page">
            <PageHeader
                page=Page::Training
                actions=view! {
                    <button class="btn btn-sm btn-ghost" on:click=reset><Icon name="refresh" size=14 />"Reset defaults"</button>
                    <Show when=move || ctx.status.get().can_pause>
                        <button class="btn btn-sm btn-secondary" on:click=pause><Icon name="pause" size=14 />"Pause"</button>
                    </Show>
                    <Show when=move || ctx.status.get().can_resume>
                        <button class="btn btn-sm btn-secondary" on:click=resume><Icon name="play" size=14 />"Resume"</button>
                    </Show>
                    <Show when=move || ctx.status.get().can_stop>
                        <button class="btn btn-sm btn-danger" on:click=stop><Icon name="stop" size=14 />"Stop"</button>
                    </Show>
                    <button
                        class="btn btn-sm btn-primary"
                        disabled=move || starting.get() || ctx.active_run()
                        on:click=start
                    >
                        <Icon name="play" size=14 />
                        {move || if starting.get() { "Starting…" } else { "Start run" }}
                    </button>
                }.into_view()
            />
            <ErrorBanner message=Signal::derive(move || start_error.get()) on_retry=Callback::new(move |_| start_error.set(None)) />
            <Show
                when=move || !models.get().is_empty() && !datasets.get().is_empty()
                fallback=move || view! {
                    <Panel>
                        <EmptyState
                            title="Training needs a model and a dataset"
                            body="Create the demo workspace to get a small Qwen2-shaped checkpoint and a JSONL dataset, or import your own. No download is required."
                            icon_name="activity"
                            action=view! {
                                <button class="btn btn-primary" on:click=demo><Icon name="zap" size=14 />"Create demo workspace"</button>
                            }.into_view()
                        />
                    </Panel>
                }
            >
                <div class="training-grid">
                    <div class="config-col stack">
                        <Panel>
                            <PanelHead title="Run setup" sub="Model, data and output" />
                            <div class="panel-body form-grid">
                                <Field label="Model">
                                    <div class="input-row">
                                        <select node_ref=model_select class="select" prop:value=move || cfg.get().model_dir on:change=move |ev| set_text(|c, v| c.model_dir = v, event_target_value(&ev))>
                                            <option value="" selected=move || cfg.get().model_dir.is_empty()>"Select a model…"</option>
                                            <For each=move || models.get() key=|m| m.path.clone() let:m>
                                                {
                                                    let value = m.path.clone();
                                                    let label = m.name.clone();
                                                    let selected = m.path.clone();
                                                    view! {
                                                        <option value=value selected=move || cfg.get().model_dir == selected>{label}</option>
                                                    }
                                                }
                                            </For>
                                        </select>
                                        <button class="btn btn-secondary" title="Browse for a model directory" on:click=browse_model><Icon name="folder" size=14 /></button>
                                    </div>
                                    <span class="field-note mono">{move || cfg.get().model_dir}</span>
                                </Field>
                                <Field label="Dataset">
                                    <div class="input-row">
                                        <select node_ref=dataset_select class="select" prop:value=move || cfg.get().dataset_path on:change=move |ev| set_text(|c, v| c.dataset_path = v, event_target_value(&ev))>
                                            <option value="" selected=move || cfg.get().dataset_path.is_empty()>"Select a dataset…"</option>
                                            <For each=move || datasets.get() key=|d| d.path.clone() let:d>
                                                {
                                                    let value = d.path.clone();
                                                    let label = d.name.clone();
                                                    let selected = d.path.clone();
                                                    view! {
                                                        <option value=value selected=move || cfg.get().dataset_path == selected>{label}</option>
                                                    }
                                                }
                                            </For>
                                        </select>
                                        <button class="btn btn-secondary" title="Browse for a dataset file" on:click=browse_dataset><Icon name="folder" size=14 /></button>
                                    </div>
                                    <span class="field-note mono">{move || cfg.get().dataset_path}</span>
                                </Field>
                                <Field label="Experiment name" hint="optional">
                                    <input class="input" placeholder="lora-demo" prop:value=move || cfg.get().experiment_name on:input=move |ev| set_text(|c, v| c.experiment_name = v, event_target_value(&ev)) />
                                </Field>
                                <Field label="Output directory">
                                    <div class="input-row">
                                        <input class="input mono" prop:value=move || cfg.get().output_dir on:input=move |ev| set_text(|c, v| c.output_dir = v, event_target_value(&ev)) />
                                        <button class="btn btn-secondary" on:click=browse_output><Icon name="folder" size=14 /></button>
                                    </div>
                                </Field>
                            </div>
                        </Panel>

                        <Segmented
                            options=vec![("basic", "Basic"), ("advanced", "Advanced")]
                            value=Signal::derive(move || tab.get())
                            on_change=Callback::new(move |v| tab.set(v))
                        />

                        {move || {
                            if tab.get() == "basic" {
                                view! {
                                    <div class="stack">
                                        <Panel>
                                            <PanelHead title="Optimization" sub="Core training hyperparameters" />
                                            <div class="panel-body form-grid">
                                                <Field label="Training mode">
                                                    <select class="select" prop:value=move || cfg.get().mode on:change=move |ev| set_text(|c, v| c.mode = v, event_target_value(&ev))>
                                                        <option value="lora" selected=move || cfg.get().mode == "lora">"LoRA adapter"</option>
                                                        <option value="qlora" selected=move || cfg.get().mode == "qlora">"QLoRA adapter"</option>
                                                        <option value="full" selected=move || cfg.get().mode == "full">"Full fine-tune"</option>
                                                    </select>
                                                </Field>
                                                <Field label="Optimizer">
                                                    <select class="select" prop:value=move || cfg.get().optimizer on:change=move |ev| set_text(|c, v| c.optimizer = v, event_target_value(&ev))>
                                                        <option value="adamw" selected=move || cfg.get().optimizer == "adamw">"AdamW"</option>
                                                        <option value="adamw8bit" selected=move || cfg.get().optimizer == "adamw8bit">"AdamW 8-bit"</option>
                                                    </select>
                                                </Field>
                                                <Field label="Epochs">
                                                    <input class="input mono" type="number" min="1" prop:value=move || cfg.get().epochs.to_string() on:input=move |ev| set_usize(|c, v| c.epochs = v, event_target_value(&ev)) />
                                                </Field>
                                                <Field label="Batch size">
                                                    <input class="input mono" type="number" min="1" prop:value=move || cfg.get().batch_size.to_string() on:input=move |ev| set_usize(|c, v| c.batch_size = v, event_target_value(&ev)) />
                                                </Field>
                                                <Field label="Gradient accumulation">
                                                    <input class="input mono" type="number" min="1" prop:value=move || cfg.get().grad_accum.to_string() on:input=move |ev| set_usize(|c, v| c.grad_accum = v, event_target_value(&ev)) />
                                                </Field>
                                                <Field label="Learning rate">
                                                    <input class="input mono" type="number" step="0.00001" prop:value=move || cfg.get().learning_rate.to_string() on:input=move |ev| set_f64(|c, v| c.learning_rate = v, event_target_value(&ev)) />
                                                </Field>
                                                <Field label="Sequence length">
                                                    <input class="input mono" type="number" min="2" prop:value=move || cfg.get().seq_len.to_string() on:input=move |ev| set_usize(|c, v| c.seq_len = v, event_target_value(&ev)) />
                                                </Field>
                                                <Field label="Max grad norm">
                                                    <input class="input mono" type="number" step="0.1" prop:value=move || cfg.get().max_grad_norm.to_string() on:input=move |ev| set_f64(|c, v| c.max_grad_norm = v, event_target_value(&ev)) />
                                                </Field>
                                                <Field label="Seed">
                                                    <input class="input mono" type="number" prop:value=move || cfg.get().seed.to_string() on:input=move |ev| { if let Ok(v) = event_target_value(&ev).parse::<u64>() { cfg.update(|c| c.seed = v); } } />
                                                </Field>
                                                <Field label="Scheduler">
                                                    <select class="select" prop:value=move || cfg.get().scheduler on:change=move |ev| set_text(|c, v| c.scheduler = v, event_target_value(&ev))>
                                                        <option value="linear_warmup" selected=move || cfg.get().scheduler == "linear_warmup">"Linear warmup + decay"</option>
                                                        <option value="cosine" selected=move || cfg.get().scheduler == "cosine">"Cosine decay"</option>
                                                        <option value="constant" selected=move || cfg.get().scheduler == "constant">"Constant"</option>
                                                    </select>
                                                </Field>
                                                <Field label="Warmup steps" hint="0 = automatic">
                                                    <input class="input mono" type="number" min="0" prop:value=move || cfg.get().warmup_steps.to_string() on:input=move |ev| set_usize(|c, v| c.warmup_steps = v, event_target_value(&ev)) />
                                                </Field>
                                            </div>
                                        </Panel>
                                        <Show when=move || mode.get() != "full">
                                            <Panel>
                                                <PanelHead title="Adapter" sub="LoRA and QLoRA settings" />
                                                <div class="panel-body form-grid">
                                                    <Field label="LoRA rank">
                                                        <input class="input mono" type="number" min="1" prop:value=move || cfg.get().lora_rank.to_string() on:input=move |ev| set_usize(|c, v| c.lora_rank = v, event_target_value(&ev)) />
                                                    </Field>
                                                    <Field label="LoRA alpha">
                                                        <input class="input mono" type="number" prop:value=move || cfg.get().lora_alpha.to_string() on:input=move |ev| set_f64(|c, v| c.lora_alpha = v, event_target_value(&ev)) />
                                                    </Field>
                                                    <Show when=move || mode.get() == "qlora">
                                                        <Field label="QLoRA group size">
                                                            <input class="input mono" type="number" min="1" prop:value=move || cfg.get().qlora_group.to_string() on:input=move |ev| set_usize(|c, v| c.qlora_group = v, event_target_value(&ev)) />
                                                        </Field>
                                                        <Field label="Quantization scheme">
                                                            <select class="select" prop:value=move || cfg.get().qlora_scheme on:change=move |ev| set_text(|c, v| c.qlora_scheme = v, event_target_value(&ev))>
                                                                <option value="nf4" selected=move || cfg.get().qlora_scheme == "nf4">"NF4"</option>
                                                                <option value="fp4" selected=move || cfg.get().qlora_scheme == "fp4">"FP4"</option>
                                                            </select>
                                                        </Field>
                                                        <Toggle label="Double quantization" checked=Signal::derive(move || cfg.get().qlora_double_quant) on_change=Callback::new(move |v| cfg.update(|c| c.qlora_double_quant = v)) />
                                                        <Toggle label="Compact quantized base" checked=Signal::derive(move || cfg.get().compact_qlora) on_change=Callback::new(move |v| cfg.update(|c| c.compact_qlora = v)) />
                                                    </Show>
                                                </div>
                                            </Panel>
                                        </Show>
                                        <Panel>
                                            <PanelHead title="Hardware and export" />
                                            <div class="panel-body form-grid">
                                                <Field label="Device">
                                                    <select class="select" prop:value=move || cfg.get().device on:change=move |ev| set_text(|c, v| c.device = v, event_target_value(&ev))>
                                                        <option value="cpu" selected=move || cfg.get().device == "cpu">"CPU"</option>
                                                        <option value="cuda" disabled>"CUDA (not wired into training)"</option>
                                                    </select>
                                                </Field>
                                                <Field label="Precision">
                                                    <select class="select" prop:value=move || cfg.get().precision on:change=move |ev| set_text(|c, v| c.precision = v, event_target_value(&ev))>
                                                        <option value="f32" selected=move || cfg.get().precision == "f32">"f32"</option>
                                                        <option value="bf16" disabled>"bf16 (unavailable)"</option>
                                                        <option value="fp16" disabled>"fp16 (unavailable)"</option>
                                                    </select>
                                                </Field>
                                                <Field label="Export after training">
                                                    <select class="select" prop:value=move || cfg.get().export_after on:change=move |ev| set_text(|c, v| c.export_after = v, event_target_value(&ev))>
                                                        <option value="" selected=move || cfg.get().export_after.is_empty()>"None"</option>
                                                        <option value="gguf" selected=move || cfg.get().export_after == "gguf">"GGUF"</option>
                                                        <option value="safetensors" selected=move || cfg.get().export_after == "safetensors">"Safetensors directory"</option>
                                                    </select>
                                                </Field>
                                                <Field label="Export name">
                                                    <input class="input" prop:value=move || cfg.get().export_name on:input=move |ev| set_text(|c, v| c.export_name = v, event_target_value(&ev)) />
                                                </Field>
                                            </div>
                                            <p class="hint pad">"The trainer is CPU-only in this build. CUDA monitoring is real on the Device Monitor page; CUDA kernels are not wired into the training loop."</p>
                                        </Panel>
                                    </div>
                                }.into_view()
                            } else {
                                view! {
                                    <div class="stack">
                                        <Panel>
                                            <PanelHead title="Checkpointing" />
                                            <div class="panel-body form-grid">
                                                <Field label="Checkpoint every" hint="steps, 0 = final only">
                                                    <input class="input mono" type="number" min="0" prop:value=move || cfg.get().checkpoint_every.to_string() on:input=move |ev| set_usize(|c, v| c.checkpoint_every = v, event_target_value(&ev)) />
                                                </Field>
                                                <Toggle label="Auto-resume from the latest valid checkpoint" checked=Signal::derive(move || cfg.get().resume) on_change=Callback::new(move |v| cfg.update(|c| c.resume = v)) />
                                                <Toggle label="Gradient checkpointing" hint="recompute activations in backward" checked=Signal::derive(move || cfg.get().gradient_checkpointing) on_change=Callback::new(move |v| cfg.update(|c| c.gradient_checkpointing = v)) />
                                                <Toggle label="Packing" hint="pack short conversations into blocks" checked=Signal::derive(move || cfg.get().packing) on_change=Callback::new(move |v| cfg.update(|c| c.packing = v)) />
                                                <Toggle label="Assistant-only loss" hint="mask non-assistant tokens" checked=Signal::derive(move || cfg.get().assistant_only_loss) on_change=Callback::new(move |v| cfg.update(|c| c.assistant_only_loss = v)) />
                                            </div>
                                        </Panel>
                                        <Panel>
                                            <PanelHead title="Validation and early stopping" />
                                            <div class="panel-body form-grid">
                                                <Field label="Validation split" hint="percent">
                                                    <input class="input mono" type="number" min="0" max="90" step="1" prop:value=move || format!("{:.0}", cfg.get().validation_split * 100.0) on:input=move |ev| { if let Ok(v) = event_target_value(&ev).parse::<f64>() { cfg.update(|c| c.validation_split = (v / 100.0).clamp(0.0, 0.9)); } } />
                                                </Field>
                                                <Field label="Evaluate every" hint="optimizer steps">
                                                    <input class="input mono" type="number" min="1" prop:value=move || cfg.get().eval_every_steps.to_string() on:input=move |ev| set_usize(|c, v| c.eval_every_steps = v.max(1), event_target_value(&ev)) />
                                                </Field>
                                                <Field label="Early stopping patience" hint="0 = disabled">
                                                    <input class="input mono" type="number" min="0" prop:value=move || cfg.get().early_stopping_patience.to_string() on:input=move |ev| set_usize(|c, v| c.early_stopping_patience = v, event_target_value(&ev)) />
                                                </Field>
                                                <p class="hint span-2">"Validation runs only when the split is above 0%. Early stopping compares validation loss and needs a non-zero patience."</p>
                                            </div>
                                        </Panel>
                                        <Show when=move || mode.get() != "full">
                                            <Panel>
                                                <PanelHead title="Adapter and quantization" />
                                                <div class="panel-body form-grid">
                                                    <Field label="LoRA rank">
                                                        <input class="input mono" type="number" min="1" prop:value=move || cfg.get().lora_rank.to_string() on:input=move |ev| set_usize(|c, v| c.lora_rank = v, event_target_value(&ev)) />
                                                    </Field>
                                                    <Field label="LoRA alpha">
                                                        <input class="input mono" type="number" prop:value=move || cfg.get().lora_alpha.to_string() on:input=move |ev| set_f64(|c, v| c.lora_alpha = v, event_target_value(&ev)) />
                                                    </Field>
                                                    <Show when=move || mode.get() == "qlora">
                                                        <Field label="QLoRA group size">
                                                            <input class="input mono" type="number" min="1" prop:value=move || cfg.get().qlora_group.to_string() on:input=move |ev| set_usize(|c, v| c.qlora_group = v, event_target_value(&ev)) />
                                                        </Field>
                                                        <Field label="Quantization scheme">
                                                            <select class="select" prop:value=move || cfg.get().qlora_scheme on:change=move |ev| set_text(|c, v| c.qlora_scheme = v, event_target_value(&ev))>
                                                                <option value="nf4" selected=move || cfg.get().qlora_scheme == "nf4">"NF4"</option>
                                                                <option value="fp4" selected=move || cfg.get().qlora_scheme == "fp4">"FP4"</option>
                                                            </select>
                                                        </Field>
                                                        <Toggle label="Double quantization" checked=Signal::derive(move || cfg.get().qlora_double_quant) on_change=Callback::new(move |v| cfg.update(|c| c.qlora_double_quant = v)) />
                                                        <Toggle label="Compact quantized base" checked=Signal::derive(move || cfg.get().compact_qlora) on_change=Callback::new(move |v| cfg.update(|c| c.compact_qlora = v)) />
                                                    </Show>
                                                </div>
                                            </Panel>
                                        </Show>
                                        <Panel>
                                            <PanelHead title="Hardware and export" />
                                            <div class="panel-body form-grid">
                                                <Field label="Device">
                                                    <select class="select" prop:value=move || cfg.get().device on:change=move |ev| set_text(|c, v| c.device = v, event_target_value(&ev))>
                                                        <option value="cpu" selected=move || cfg.get().device == "cpu">"CPU"</option>
                                                        <option value="cuda" disabled>"CUDA (not wired into training)"</option>
                                                    </select>
                                                </Field>
                                                <Field label="Precision">
                                                    <select class="select" prop:value=move || cfg.get().precision on:change=move |ev| set_text(|c, v| c.precision = v, event_target_value(&ev))>
                                                        <option value="f32" selected=move || cfg.get().precision == "f32">"f32"</option>
                                                        <option value="bf16" disabled>"bf16 (unavailable)"</option>
                                                        <option value="fp16" disabled>"fp16 (unavailable)"</option>
                                                    </select>
                                                </Field>
                                                <Field label="Export after training">
                                                    <select class="select" prop:value=move || cfg.get().export_after on:change=move |ev| set_text(|c, v| c.export_after = v, event_target_value(&ev))>
                                                        <option value="" selected=move || cfg.get().export_after.is_empty()>"None"</option>
                                                        <option value="gguf" selected=move || cfg.get().export_after == "gguf">"GGUF"</option>
                                                        <option value="safetensors" selected=move || cfg.get().export_after == "safetensors">"Safetensors directory"</option>
                                                    </select>
                                                </Field>
                                                <Field label="Export name">
                                                    <input class="input" prop:value=move || cfg.get().export_name on:input=move |ev| set_text(|c, v| c.export_name = v, event_target_value(&ev)) />
                                                </Field>
                                            </div>
                                            <div class="notice subtle">
                                                <Icon name="info" size=14 />
                                                <span>"Distributed data parallel is implemented in the T4 engine and available from the CLI. Studio does not expose a distributed launcher yet."</span>
                                            </div>
                                        </Panel>
                                    </div>
                                }.into_view()
                            }
                        }}

                        <div class="run-note">
                            {move || format!("{} · {}", mode_label(&mode.get()), if cfg.get().device == "cpu" { "CPU reference path" } else { "CUDA" })}
                        </div>
                    </div>

                    <div class="monitor-col">
                        <MonitorPanel />
                    </div>
                </div>
                <TrainingLog />
            </Show>
        </div>
    }
}

#[component]
fn MonitorPanel() -> impl IntoView {
    let ctx = expect_context::<AppCtx>();
    let status = move || ctx.status.get();
    let step_progress = Signal::derive(move || {
        let s = status();
        if s.total_steps == 0 {
            0.0
        } else {
            s.step as f64 / s.total_steps as f64 * 100.0
        }
    });
    let epoch_progress = Signal::derive(move || {
        let s = status();
        if s.epochs == 0 {
            0.0
        } else {
            s.epoch as f64 / s.epochs as f64 * 100.0
        }
    });
    let series = Signal::derive(move || {
        let mut out = Vec::new();
        let train = decimate_points(&ctx.losses.get(), 900);
        if !train.is_empty() {
            out.push(ChartSeries {
                label: "Training loss".into(),
                color: "var(--chart-1)",
                points: train,
            });
        }
        let eval = ctx.eval_losses.get();
        if !eval.is_empty() {
            out.push(ChartSeries {
                label: "Validation loss".into(),
                color: "var(--chart-2)",
                points: eval.iter().map(|(step, v)| (*step as f64, *v)).collect(),
            });
        }
        out
    });

    view! {
        <Panel class="monitor-panel">
            <PanelHead
                title="Run monitor"
                sub="Live trainer telemetry"
                actions=view! {
                    <StatePill state=Signal::derive(move || status().state) />
                }.into_view()
            />
            <div class="panel-body">
                <div class="run-head stacked">
                    <span class="run-name mono" title=move || status().experiment_id.clone().unwrap_or_default()>
                        {move || status().experiment_id.unwrap_or_else(|| "No run".into())}
                    </span>
                    <span class="run-message">{move || status().message.unwrap_or_else(|| "Ready".into())}</span>
                </div>
                <div class="progress-block">
                    <div class="progress-labels">
                        <span>"Step progress"</span>
                        <span class="mono">{move || format!("{} / {}", status().step, status().total_steps)}</span>
                    </div>
                    <ProgressBar value=step_progress />
                    <div class="progress-labels">
                        <span>"Epoch progress"</span>
                        <span class="mono">{move || format!("{} / {}", status().epoch, status().epochs)}</span>
                    </div>
                    <ProgressBar value=epoch_progress tone="soft" />
                </div>
                <div class="metric-row">
                    <Metric label="Training loss" value=Signal::derive(move || format_float(status().loss, 4)) />
                    <Metric label="Validation loss" value=Signal::derive(move || format_float(status().eval_loss, 4)) />
                    <Metric label="Learning rate" value=Signal::derive(move || status().learning_rate.map(|v| format!("{v:.2e}")).unwrap_or_else(|| "—".into())) />
                    <Metric label="Tokens/s" value=Signal::derive(move || status().tokens_per_sec.map(|v| format!("{v:.0}")).unwrap_or_else(|| "—".into())) />
                    <Metric label="Grad norm" value=Signal::derive(move || status().grad_norm.map(|v| format!("{v:.3}")).unwrap_or_else(|| "—".into())) />
                    <Metric label="Elapsed" value=Signal::derive(move || format_duration(status().elapsed_secs)) />
                    <Metric label="ETA" value=Signal::derive(move || format_opt_duration(status().eta_secs)) />
                    <Metric label="GPU" value=Signal::derive(move || format_opt_percent(status().gpu_utilization)) />
                    <Metric label="VRAM" value=Signal::derive(move || format_opt_bytes(status().vram_used)) />
                    <Metric label="Best loss" value=Signal::derive(move || format_float(status().best_loss, 4)) />
                </div>
                <LineChart series=series height=200.0 x_label="micro-batch" />
            </div>
        </Panel>
    }
}

#[component]
fn TrainingLog() -> impl IntoView {
    let ctx = expect_context::<AppCtx>();
    let lines = move || {
        ctx.logs
            .get()
            .into_iter()
            .filter(|l| l.source == "training")
            .rev()
            .take(12)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect::<Vec<_>>()
    };
    view! {
        <Panel class="log-panel">
            <PanelHead
                title="Run log"
                actions=view! {
                    <button class="btn btn-sm btn-ghost" on:click=move |_| ctx.navigate(Page::Logs)>"All logs" <Icon name="arrow-right" size=13 /></button>
                }.into_view()
            />
            <div class="log-tail">
                <Show
                    when=move || !lines().is_empty()
                    fallback=|| view! { <div class="muted small">"Training log lines appear when a run starts."</div> }
                >
                    <For each=lines key=|l| l.seq let:line>
                        <div class=format!("log-line {}", line.level)>
                            <span class="log-src">{line.source.clone()}</span>
                            <span class="log-msg">{line.message.clone()}</span>
                        </div>
                    </For>
                </Show>
            </div>
        </Panel>
    }
}
