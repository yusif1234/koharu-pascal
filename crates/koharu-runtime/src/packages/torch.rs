//! libtorch and Koharu's C shim to it, built and released apart from
//! `koharu-rs/torch`.

use std::path::PathBuf;

use anyhow::Result;
use futures::future::BoxFuture;

use super::{Host, LIBRARIES, Package, Release, preload};
use crate::{Backend, Device};

pub(super) struct Torch;

/// libtorch at the release the shim was built against. It keeps the store
/// folder of the releases that shipped both, so a start removes them.
static LIBTORCH: Release = Release {
    repository: "koharu-rs/torch",
    package: "torch",
    tag: koharu_torch_sys::LIBTORCH,
    // Its libraries, and on AMD GPUs the kernels of AOTriton, libtorch's
    // fused attention there, which it reads from `aotriton.images` beside its
    // own library.
    files: &[
        "**/*.dll",
        "**/*.dylib",
        "**/*.so",
        "**/*.so.*",
        "**/aotriton.images/**",
    ],
};

/// The shim at the release `koharu-torch-sys`'s headers come from.
static SHIM: Release = Release {
    repository: "koharu-rs/torch",
    package: "koharu-torch",
    tag: koharu_torch_sys::SHIM,
    files: LIBRARIES,
};

/// libtorch's own libraries for a GPU's `backend`, in load order, before the
/// shim. libtorch has no Vulkan build, so a Vulkan GPU's models run on its
/// CPU one. On macOS the root goes first, so dyld resolves libtorch's weak
/// C++ symbols inside one local image group instead of publishing them
/// globally.
fn libraries(backend: Backend) -> &'static [&'static str] {
    match backend {
        Backend::Cuda { .. } if cfg!(windows) => &[
            "c10.dll",
            "c10_cuda.dll",
            "caffe2_nvrtc.dll",
            "torch_global_deps.dll",
            "torch_cpu.dll",
            "torch_cuda.dll",
            "torch.dll",
        ],
        Backend::Cuda { .. } => &[
            "libc10.so",
            "libc10_cuda.so",
            "libcaffe2_nvrtc.so",
            "libtorch_global_deps.so",
            "libtorch_cpu.so",
            "libtorch_cuda.so",
            "libtorch.so",
        ],
        Backend::Rocm { .. } if cfg!(windows) => &[
            "c10.dll",
            "c10_hip.dll",
            "caffe2_nvrtc.dll",
            "torch_global_deps.dll",
            "torch_cpu.dll",
            "aotriton_v2.dll",
            "torch_hip.dll",
            "torch.dll",
        ],
        Backend::Rocm { .. } => &[
            "libc10.so",
            "libc10_hip.so",
            "libcaffe2_nvrtc.so",
            "libtorch_global_deps.so",
            "libtorch_cpu.so",
            "libaotriton_v2.so",
            "libtorch_hip.so",
            "libtorch.so",
        ],
        Backend::Metal => &[
            "libtorch.dylib",
            "libtorch_global_deps.dylib",
            "libtorch_cpu.dylib",
            "libc10.dylib",
        ],
        // Its OpenMP runtime first.
        Backend::Cpu | Backend::Vulkan if cfg!(windows) => &[
            "libiomp5md.dll",
            "c10.dll",
            "torch_global_deps.dll",
            "torch_cpu.dll",
            "torch.dll",
        ],
        Backend::Cpu | Backend::Vulkan => &[
            "libgomp.so.1",
            "libc10.so",
            "libtorch_global_deps.so",
            "libtorch_cpu.so",
            "libtorch.so",
        ],
    }
}

/// The archive libtorch comes in for `backend`.
fn variant(backend: Backend) -> Backend {
    match backend {
        Backend::Vulkan => Backend::Cpu,
        backend => backend,
    }
}

impl Package for Torch {
    /// Downloads libtorch and the shim.
    fn download(&self, host: Host, backend: Backend) -> BoxFuture<'_, Result<()>> {
        Box::pin(async move {
            let libraries = libraries(backend);
            LIBTORCH
                .download(host, variant(backend), move |folder| {
                    libraries
                        .iter()
                        .all(|library| folder.join(library).is_file())
                        // Without its kernels, AOTriton fails every fused
                        // attention as an invalid kernel image.
                        && (!matches!(backend, Backend::Rocm { .. })
                            || folder.join("aotriton.images").is_dir())
                })
                .await?;
            SHIM.download(host, variant(backend), |folder| {
                folder.join(shim_library()).is_file()
            })
            .await
        })
    }

    /// Loads libtorch from its folder, then the shim from its own. The shim
    /// finds libtorch's libraries already loaded, not beside it.
    fn load(&self, host: Host, gpu: &mut Device) -> Result<()> {
        #[cfg(all(windows, target_arch = "x86_64"))]
        if let Some(root) = std::env::var_os("KOHARU_SM61_DIR") {
            return load_pascal(gpu, PathBuf::from(root));
        }
        let backend = gpu.backend;
        let libtorch = LIBTORCH.folder(host, variant(backend));
        let shim = SHIM.folder(host, variant(backend));
        for library in libraries(backend) {
            preload(&libtorch.join(library), false)?;
        }
        // libtorch's own C functions for the shim's tensors live in torch_cpu.
        koharu_torch_sys::load(&[
            &shim.join(shim_library()),
            &libtorch.join(libloading::library_filename("torch_cpu")),
        ])?;
        set_cudnn(backend)
    }

    fn versions(&self) -> Vec<PathBuf> {
        vec![LIBTORCH.version(), SHIM.version()]
    }
}

/// Sets libtorch's cuDNN switch once, before any model runs: on, but off for
/// ROCm on Windows, since the switch also turns MIOpen on and off and MIOpen
/// isn't reliable on Windows.
fn set_cudnn(backend: Backend) -> Result<()> {
    let miopen = cfg!(windows) && matches!(backend, Backend::Rocm { .. });
    let error = unsafe {
        koharu_torch_sys::aten_set_setting(koharu_torch_sys::ATEN_CUDNN_ENABLED, i64::from(!miopen))
    };
    anyhow::ensure!(error == 0, "libtorch has no cuDNN setting");
    Ok(())
}

fn shim_library() -> std::ffi::OsString {
    libloading::library_filename("koharu-torch")
}

#[cfg(all(windows, target_arch = "x86_64"))]
fn load_pascal(gpu: &Device, folder: PathBuf) -> Result<()> {
    use anyhow::{Context, ensure};
    use crate::hardware;
    // Never redirect the bundled CUDA 13 packages or assume Vulkan ordinals
    // map to CUDA ordinals on a multi-GPU system.
    ensure!(gpu.backend == Backend::Vulkan, "SM61 requires the Vulkan backend");
    let mut devices = hardware::gpus().iter().filter(|g| matches!(g.device.backend, Backend::Cuda { .. }));
    let cuda = &devices.next().context("no CUDA device found")?.device;
    ensure!(devices.next().is_none() && cuda.index == 0 &&
        matches!(cuda.backend, Backend::Cuda { compute_capability: 61 }),
        "SM61 requires exactly one visible CUDA device of capability 6.1");
    ensure!(folder.is_absolute(), "KOHARU_SM61_DIR must be absolute");
    let marker = std::fs::read_to_string(folder.join("sm61.ok"))
        .context("missing SM61 build and GPU smoke-test marker")?;
    ensure!(marker.trim() == "2.16.0-sm61-v1", "wrong SM61 package version");
    let dlls = ["c10.dll", "c10_cuda.dll", "torch_cpu.dll", "torch_cuda.dll", "torch.dll"];
    for name in dlls.into_iter().chain(["koharu-torch.dll"]) {
        ensure!(folder.join(name).is_file(), "SM61 missing {name}");
    }
    hardware::hold_primary_context(0);
    for name in dlls {
        preload(&folder.join(name), false)?;
    }
    koharu_torch_sys::load(&[&folder.join(shim_library()), &folder.join("torch_cpu.dll")])?;
    let rc = unsafe { koharu_torch_sys::aten_set_setting(koharu_torch_sys::ATEN_CUDNN_ENABLED, 0) };
    ensure!(rc == 0, "could not disable cuDNN for SM61");
    crate::PASCAL_TORCH.store(true, std::sync::atomic::Ordering::Release);
    tracing::info!("SM61 Torch loaded for {} (CUDA:0 FP32); llama.cpp stays on Vulkan", cuda.description);
    Ok(())
}
