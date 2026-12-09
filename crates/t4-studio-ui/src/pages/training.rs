//! Training workspace: configuration, controls and live metrics.

use leptos::*;
use wasm_bindgen_futures::spawn_local;

use crate::api;
use crate::components::{
    EmptyState, Field, Icon, Panel, PanelHead, ProgressBar, Sparkline, StatePill,
};
use crate::pages::PageHeader;
use crate::state::{
    format_duration, format_float, format_opt_duration, format_opt_percent, AppCtx, ToastKind,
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
    let load_error = create_rw_signal(None::<String>);

    create_effect(move |_| {
        let _ = ctx.data_revision.get();
        spawn_local(async move {
            match api::list_models().await {
                Ok(list) => models.set(list),
                Err(e) => load_error.set(Some(e)),
            }
            match api::list_datasets().await {
                Ok(list) => datasets.set(list),
                Err(e) => load_error.set(Some(e)),
            }
        });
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
    let browse_output = move |_| {
        spawn_local(async move {
            if let Ok(Some(path)) = api::pick_path("directory").await {
                cfg.update(|c| c.output_dir = path);
            }
        });
    };
    let start = move |_| {
        let config = cfg.get_untracked();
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
                }
                Err(e) => ctx.error(e),
            }
        });
    };
    let reset = move |_| {
        let defaults = t4_studio_api::TrainingConfig {
            model_dir: cfg.get_untracked().model_dir,
            dataset_path: cfg.get_untracked().dataset_path,
            output_dir: ctx.settings.get_untracked().output_dir,
            ..Default::default()
        };
        cfg.set(defaults);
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

    let mode = move || cfg.get().mode;
    let active = move || ctx.active_run();

    view! {
        <PageHeader
            title="Training"
            description="The real t4-trainer loop: f32 CPU execution, LoRA/QLoRA/full fine-tuning, checkpointing and export."
            actions=view! {
                <button class="btn btn-sm btn-ghost" on:click=reset><Icon name="refresh" size=14 />"Reset"</button>
                <button
                    class="btn btn-sm btn-primary"
                    disabled=active
                    on:click=start
                >
                    <Icon name="play" size=14 />
                    {move || if active() { "Run in progress" } else { "Start training" }}
                </button>
            }.into_view()
        />
        <Show when=move || load_error.get().is_some()>
            <div class="banner error"><Icon name="alert" size=15 /><span>{move || load_error.get().unwrap_or_default()}</span></div>
        </Show>
        <Show when=move || models.get().is_empty() || datasets.get().is_empty()>
            <Panel class="notice-panel">
                <EmptyState
                    title="A model and a dataset are required"
                    body="Create the demo workspace, or import a model directory and a JSONL dataset first."
                    icon_name="zap"
                    action=view! {
                        <button class="btn btn-primary" on:click=demo><Icon name="zap" size=14 />"Create demo workspace"</button>
                    }.into_view()
                />
            </Panel>
        </Show>
        <div class="training-layout">
            <div class="stack">
                <Panel>
                    <PanelHead title="Run" />
                    <div class="panel-body form-grid">
                        <Field label="Experiment name" hint="optional">
                            <input class="input" placeholder="lora-qwen-demo" prop:value=move || cfg.get().experiment_name on:input=move |ev| set_text(|c, v| c.experiment_name = v, event_target_value(&ev)) />
                        </Field>
                        <Field label="Output directory">
                            <div class="input-row">
                                <input class="input mono" prop:value=move || cfg.get().output_dir on:input=move |ev| set_text(|c, v| c.output_dir = v, event_target_value(&ev)) />
                                <button class="btn btn-ghost" on:click=browse_output><Icon name="folder" size=14 /></button>
                            </div>
                        </Field>
                    </div>
                </Panel>

                <Panel>
                    <PanelHead title="Data" />
                    <div class="panel-body form-grid">
                        <Field label="Model">
                            <select class="select" prop:value=move || cfg.get().model_dir on:change=move |ev| set_text(|c, v| c.model_dir = v, event_target_value(&ev))>
                                <For each=move || models.get() key=|m| m.path.clone() let:m>
                                    <option value=m.path.clone()>{format!("{} · {}", m.name, crate::state::format_number(m.parameters))}</option>
                                </For>
                            </select>
                        </Field>
                        <Field label="Dataset">
                            <select class="select" prop:value=move || cfg.get().dataset_path on:change=move |ev| set_text(|c, v| c.dataset_path = v, event_target_value(&ev))>
                                <For each=move || datasets.get() key=|d| d.path.clone() let:d>
                                    <option value=d.path.clone()>{format!("{} · {} records", d.name, d.records)}</option>
                                </For>
                            </select>
                        </Field>
                        <Field label="Sequence length">
                            <input class="input" type="number" min="2" prop:value=move || cfg.get().seq_len.to_string() on:input=move |ev| set_usize(|c, v| c.seq_len = v, event_target_value(&ev)) />
                        </Field>
                        <Field label="Validation split" hint="% of batches">
                            <input class="input" type="number" min="0" max="90" prop:value=move || format!("{:.0}", cfg.get().validation_split * 100.0) on:input=move |ev| set_f64(|c, v| c.validation_split = (v / 100.0).clamp(0.0, 0.9), event_target_value(&ev)) />
                        </Field>
                        <label class="check"><input type="checkbox" prop:checked=move || cfg.get().packing on:change=move |ev| { let v = event_target_checked(&ev); cfg.update(|c| c.packing = v); } /><span>"Padding-free packing"</span></label>
                        <label class="check"><input type="checkbox" prop:checked=move || cfg.get().assistant_only_loss on:change=move |ev| { let v = event_target_checked(&ev); cfg.update(|c| c.assistant_only_loss = v); } /><span>"Assistant-only loss"</span></label>
                    </div>
                </Panel>

                <Panel>
                    <PanelHead title="Optimization" />
                    <div class="panel-body form-grid">
                        <Field label="Mode">
                            <select class="select" prop:value=move || cfg.get().mode on:change=move |ev| set_text(|c, v| c.mode = v, event_target_value(&ev))>
                                <option value="lora">"LoRA"</option>
                                <option value="qlora">"QLoRA"</option>
                                <option value="full">"Full fine-tune"</option>
                            </select>
                        </Field>
                        <Field label="Optimizer">
                            <select class="select" prop:value=move || cfg.get().optimizer on:change=move |ev| set_text(|c, v| c.optimizer = v, event_target_value(&ev))>
                                <option value="adamw">"AdamW"</option>
                                <option value="adamw8bit">"AdamW 8-bit"</option>
                            </select>
                        </Field>
                        <Field label="Epochs">
                            <input class="input" type="number" min="1" prop:value=move || cfg.get().epochs.to_string() on:input=move |ev| set_usize(|c, v| c.epochs = v, event_target_value(&ev)) />
                        </Field>
                        <Field label="Batch size">
                            <input class="input" type="number" min="1" prop:value=move || cfg.get().batch_size.to_string() on:input=move |ev| set_usize(|c, v| c.batch_size = v, event_target_value(&ev)) />
                        </Field>
                        <Field label="Gradient accumulation">
                            <input class="input" type="number" min="1" prop:value=move || cfg.get().grad_accum.to_string() on:input=move |ev| set_usize(|c, v| c.grad_accum = v, event_target_value(&ev)) />
                        </Field>
                        <Field label="Learning rate">
                            <input class="input mono" type="number" step="0.00001" prop:value=move || cfg.get().learning_rate.to_string() on:input=move |ev| set_f64(|c, v| c.learning_rate = v, event_target_value(&ev)) />
                        </Field>
                        <Field label="Max grad norm">
                            <input class="input" type="number" step="0.1" prop:value=move || cfg.get().max_grad_norm.to_string() on:input=move |ev| set_f64(|c, v| c.max_grad_norm = v, event_target_value(&ev)) />
                        </Field>
                        <Field label="Seed">
                            <input class="input" type="number" prop:value=move || cfg.get().seed.to_string() on:input=move |ev| { if let Ok(v) = event_target_value(&ev).parse::<u64>() { cfg.update(|c| c.seed = v); } } />
                        </Field>
                        <Field label="Checkpoint every" hint="steps, 0 = final only">
                            <input class="input" type="number" min="0" prop:value=move || cfg.get().checkpoint_every.to_string() on:input=move |ev| set_usize(|c, v| c.checkpoint_every = v, event_target_value(&ev)) />
                        </Field>
                        <label class="check"><input type="checkbox" prop:checked=move || cfg.get().resume on:change=move |ev| { let v = event_target_checked(&ev); cfg.update(|c| c.resume = v); } /><span>"Auto-resume from the latest valid checkpoint"</span></label>
                        <label class="check"><input type="checkbox" prop:checked=move || cfg.get().gradient_checkpointing on:change=move |ev| { let v = event_target_checked(&ev); cfg.update(|c| c.gradient_checkpointing = v); } /><span>"Gradient checkpointing"</span></label>
                    </div>
                </Panel>

                <Show when=move || mode() != "full">
                    <Panel>
                        <PanelHead title="Adapter" />
                        <div class="panel-body form-grid">
                            <Field label="LoRA rank">
                                <input class="input" type="number" min="1" prop:value=move || cfg.get().lora_rank.to_string() on:input=move |ev| set_usize(|c, v| c.lora_rank = v, event_target_value(&ev)) />
                            </Field>
                            <Field label="LoRA alpha">
                                <input class="input" type="number" prop:value=move || cfg.get().lora_alpha.to_string() on:input=move |ev| set_f64(|c, v| c.lora_alpha = v, event_target_value(&ev)) />
                            </Field>
                            <Show when=move || mode() == "qlora">
                                <Field label="QLoRA group size">
                                    <input class="input" type="number" min="1" prop:value=move || cfg.get().qlora_group.to_string() on:input=move |ev| set_usize(|c, v| c.qlora_group = v, event_target_value(&ev)) />
                                </Field>
                                <Field label="Quant scheme">
                                    <select class="select" prop:value=move || cfg.get().qlora_scheme on:change=move |ev| set_text(|c, v| c.qlora_scheme = v, event_target_value(&ev))>
                                        <option value="nf4">"NF4"</option>
                                        <option value="fp4">"FP4"</option>
                                    </select>
                                </Field>
                                <label class="check"><input type="checkbox" prop:checked=move || cfg.get().qlora_double_quant on:change=move |ev| { let v = event_target_checked(&ev); cfg.update(|c| c.qlora_double_quant = v); } /><span>"Double quantization"</span></label>
                                <label class="check"><input type="checkbox" prop:checked=move || cfg.get().compact_qlora on:change=move |ev| { let v = event_target_checked(&ev); cfg.update(|c| c.compact_qlora = v); } /><span>"Compact quantized base"</span></label>
                            </Show>
                        </div>
                    </Panel>
                </Show>

                <Panel>
                    <PanelHead title="Hardware & export" />
                    <div class="panel-body form-grid">
                        <Field label="Device">
                            <select class="select" prop:value=move || cfg.get().device on:change=move |ev| set_text(|c, v| c.device = v, event_target_value(&ev))>
                                <option value="cpu">"CPU"</option>
                                <option value="cuda" disabled>"CUDA (not implemented)"</option>
                            </select>
                        </Field>
                        <Field label="Precision">
                            <select class="select" prop:value=move || cfg.get().precision on:change=move |ev| set_text(|c, v| c.precision = v, event_target_value(&ev))>
                                <option value="f32">"f32"</option>
                                <option value="bf16" disabled>"bf16 (unavailable)"</option>
                                <option value="fp16" disabled>"fp16 (unavailable)"</option>
                            </select>
                        </Field>
                        <Field label="Export after training">
                            <select class="select" prop:value=move || cfg.get().export_after on:change=move |ev| set_text(|c, v| c.export_after = v, event_target_value(&ev))>
                                <option value="">"None"</option>
                                <option value="gguf">"GGUF"</option>
                                <option value="safetensors">"Safetensors"</option>
                            </select>
                        </Field>
                        <Field label="Export name">
                            <input class="input" prop:value=move || cfg.get().export_name on:input=move |ev| set_text(|c, v| c.export_name = v, event_target_value(&ev)) />
                        </Field>
                    </div>
                    <p class="hint pad">"The trainer is CPU-only in this build. CUDA monitoring is real and available on the Devices page; CUDA kernels are not wired into the training loop."</p>
                </Panel>
            </div>

            <div class="stack run-column">
                <Panel class="run-panel">
                    <PanelHead title="Live run" actions=view! {
                        <Show when=move || ctx.status.get().can_pause>
                            <button class="btn btn-sm btn-ghost" on:click=pause><Icon name="pause" size=13 />"Pause"</button>
                        </Show>
                        <Show when=move || ctx.status.get().can_resume>
                            <button class="btn btn-sm btn-primary" on:click=resume><Icon name="play" size=13 />"Resume"</button>
                        </Show>
                        <Show when=move || ctx.status.get().can_stop>
                            <button class="btn btn-sm btn-danger" on:click=stop><Icon name="stop" size=13 />"Stop"</button>
                        </Show>
                    }.into_view() />
                    <div class="panel-body">
                        <div class="run-head">
                            <div class="run-state">
                                <StatePill state=Signal::derive(move || ctx.status.get().state) />
                                <span class="run-message">{move || ctx.status.get().message.unwrap_or_else(|| "Ready".into())}</span>
                            </div>
                            <span class="mono muted">{move || ctx.status.get().experiment_id.unwrap_or_default()}</span>
                        </div>
                        <ProgressBar value=Signal::derive(move || {
                            let s = ctx.status.get();
                            if s.total_steps == 0 { 0.0 } else { s.step as f64 / s.total_steps as f64 * 100.0 }
                        }) />
                        <div class="metric-grid">
                            <div class="metric"><span>"Loss"</span><strong>{move || format_float(ctx.status.get().loss, 4)}</strong></div>
                            <div class="metric"><span>"Val loss"</span><strong>{move || format_float(ctx.status.get().eval_loss, 4)}</strong></div>
                            <div class="metric"><span>"LR"</span><strong>{move || ctx.status.get().learning_rate.map(|v| format!("{v:.2e}")).unwrap_or_else(|| "—".into())}</strong></div>
                            <div class="metric"><span>"Step"</span><strong>{move || format!("{} / {}", ctx.status.get().step, ctx.status.get().total_steps)}</strong></div>
                            <div class="metric"><span>"Epoch"</span><strong>{move || format!("{} / {}", ctx.status.get().epoch, ctx.status.get().epochs)}</strong></div>
                            <div class="metric"><span>"Tokens/s"</span><strong>{move || ctx.status.get().tokens_per_sec.map(|v| format!("{v:.0}")).unwrap_or_else(|| "—".into())}</strong></div>
                            <div class="metric"><span>"Elapsed"</span><strong>{move || format_duration(ctx.status.get().elapsed_secs)}</strong></div>
                            <div class="metric"><span>"ETA"</span><strong>{move || format_opt_duration(ctx.status.get().eta_secs)}</strong></div>
                            <div class="metric"><span>"GPU"</span><strong>{move || format_opt_percent(ctx.status.get().gpu_utilization)}</strong></div>
                            <div class="metric"><span>"VRAM"</span><strong>{move || crate::state::format_opt_bytes(ctx.status.get().vram_used)}</strong></div>
                        </div>
                        <Show when=move || !ctx.losses.get().is_empty()>
                            <Sparkline data=Signal::derive(move || ctx.losses.get()) width=680.0 height=140.0 label="Training loss" />
                        </Show>
                        <Show when=move || !ctx.eval_losses.get().is_empty()>
                            <Sparkline data=Signal::derive(move || ctx.eval_losses.get().into_iter().map(|(_, v)| v).collect()) width=680.0 height=100.0 color="var(--blue)" label="Validation loss" />
                        </Show>
                        <Show when=move || ctx.losses.get().is_empty()>
                            <div class="chart-empty">"Metrics stream from the trainer as soon as the first batch completes."</div>
                        </Show>
                    </div>
                </Panel>
                <Panel>
                    <PanelHead title="Run log" actions=view! {
                        <button class="btn btn-sm btn-ghost" on:click=move |_| ctx.navigate(crate::state::Page::Logs)>"All logs" <Icon name="arrow-right" size=13 /></button>
                    }.into_view() />
                    <div class="log-tail tall">
                        <Show when=move || ctx.logs.get().iter().any(|l| l.source == "training") fallback=|| view! { <div class="muted small">"No training logs yet."</div> }>
                            <For
                                each=move || {
                                    ctx.logs
                                        .get()
                                        .into_iter()
                                        .filter(|l| l.source == "training")
                                        .rev()
                                        .take(14)
                                        .collect::<Vec<_>>()
                                        .into_iter()
                                        .rev()
                                        .collect::<Vec<_>>()
                                }
                                key=|l| l.seq
                                let:line
                            >
                                <div class=format!("log-line {}", line.level)>
                                    <span class="log-src">{line.source.clone()}</span>
                                    <span class="log-msg">{line.message.clone()}</span>
                                </div>
                            </For>
                        </Show>
                    </div>
                </Panel>
            </div>
        </div>
    }
}
