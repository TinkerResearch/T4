//! GPU smoke test: exercises the CUDA layer **when a GPU + driver are
//! present**; otherwise prints an explicit SKIP with the reason and
//! exits successfully. This is the honest contract: GPU results are only
//! reported when they actually ran.

use t4_cuda::{enumerate_devices, CudaBuffer, CudaContext};

#[test]
fn gpu_smoke() {
    match CudaContext::new(0) {
        Ok(ctx) => {
            let devices = enumerate_devices().expect("enumerate after context");
            let info = devices.first().expect("device 0");
            println!(
                "GPU SMOKE: {} ({}, {} MiB)",
                info.name,
                info.capability(),
                info.total_memory / 1024 / 1024
            );

            // Alloc + fill + readback roundtrip.
            let n = 1024usize;
            let buf = CudaBuffer::full_f32(&ctx, n, 2.5).expect("alloc+fill");
            let back = buf.to_host_tensor_f32(n).expect("readback");
            assert_eq!(back.numel(), n);
            assert!(
                back.to_f64s().iter().all(|&v| (v - 2.5).abs() < 1e-6),
                "fill/readback mismatch"
            );

            // Host -> device -> host roundtrip.
            let host: Vec<f32> = (0..n as i32).map(|i| i as f32 * 0.5).collect();
            let host_t =
                t4_tensor::Tensor::from_f32s(host.clone(), t4_core::Shape::new(vec![n]).unwrap())
                    .unwrap();
            let up = CudaBuffer::from_tensor(&ctx, &host_t).expect("upload");
            let down = up.to_host_tensor_f32(n).expect("download");
            assert!(
                down.to_f64s()
                    .iter()
                    .zip(host.iter())
                    .all(|(a, b)| (a - *b as f64).abs() < 1e-5),
                "upload/download mismatch"
            );

            // Memory info is sane.
            let (free, total) = ctx.mem_info().expect("mem info");
            assert!(free <= total);
            println!("GPU SMOKE: PASS (free {free} / total {total} bytes)");
        }
        Err(e) => {
            println!("GPU SMOKE: SKIP — no usable GPU in this environment: {e}");
            // The skip is only legitimate when the reason is the documented
            // no-driver / no-device error class.
            let msg = e.to_string();
            assert!(
                msg.contains("CUDA driver")
                    || msg.contains("device index")
                    || msg.contains("libcuda"),
                "unexpected error class: {msg}"
            );
        }
    }
}
