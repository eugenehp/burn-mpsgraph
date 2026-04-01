use criterion::{criterion_group, criterion_main, Criterion, BenchmarkId};
use burn::tensor::{Tensor, Distribution, backend::Backend};

// ─── Backend aliases ────────────────────────────────────────────────────────

use burn_mpsgraph::{MpsGraph, MpsGraphDevice};
use burn_ndarray::{NdArray, NdArrayDevice};
use burn_wgpu::{Metal, WgpuDevice};

type Mps = MpsGraph;
type Nd  = NdArray;
type Mtl = Metal;

fn mps_dev() -> MpsGraphDevice  { MpsGraphDevice::default() }
fn nd_dev()  -> NdArrayDevice   { NdArrayDevice::Cpu }
fn mtl_dev() -> WgpuDevice      { WgpuDevice::default() }

// ─── Matmul ─────────────────────────────────────────────────────────────────

fn bench_matmul(c: &mut Criterion) {
    let mut g = c.benchmark_group("matmul");
    for n in [64, 256, 512, 1024, 2048] {
        g.bench_with_input(BenchmarkId::new("mpsgraph", n), &n, |b, &n| {
            let a = Tensor::<Mps,2>::random([n,n], Distribution::Default, &mps_dev());
            let bb = Tensor::<Mps,2>::random([n,n], Distribution::Default, &mps_dev());
            b.iter(|| { let _ = a.clone().matmul(bb.clone()).into_data(); });
        });
        g.bench_with_input(BenchmarkId::new("metal_wgpu", n), &n, |b, &n| {
            let a = Tensor::<Mtl,2>::random([n,n], Distribution::Default, &mtl_dev());
            let bb = Tensor::<Mtl,2>::random([n,n], Distribution::Default, &mtl_dev());
            b.iter(|| { let _ = a.clone().matmul(bb.clone()).into_data(); });
        });
        g.bench_with_input(BenchmarkId::new("ndarray", n), &n, |b, &n| {
            let a = Tensor::<Nd,2>::random([n,n], Distribution::Default, &nd_dev());
            let bb = Tensor::<Nd,2>::random([n,n], Distribution::Default, &nd_dev());
            b.iter(|| { let _ = a.clone().matmul(bb.clone()).into_data(); });
        });
    }
    g.finish();
}

// ─── Element-wise add ───────────────────────────────────────────────────────

fn bench_add(c: &mut Criterion) {
    let mut g = c.benchmark_group("element_add");
    for n in [10_000, 100_000, 1_000_000] {
        g.bench_with_input(BenchmarkId::new("mpsgraph", n), &n, |b, &n| {
            let a = Tensor::<Mps,1>::random([n], Distribution::Default, &mps_dev());
            let bb = Tensor::<Mps,1>::random([n], Distribution::Default, &mps_dev());
            b.iter(|| { let _ = a.clone().add(bb.clone()).into_data(); });
        });
        g.bench_with_input(BenchmarkId::new("metal_wgpu", n), &n, |b, &n| {
            let a = Tensor::<Mtl,1>::random([n], Distribution::Default, &mtl_dev());
            let bb = Tensor::<Mtl,1>::random([n], Distribution::Default, &mtl_dev());
            b.iter(|| { let _ = a.clone().add(bb.clone()).into_data(); });
        });
        g.bench_with_input(BenchmarkId::new("ndarray", n), &n, |b, &n| {
            let a = Tensor::<Nd,1>::random([n], Distribution::Default, &nd_dev());
            let bb = Tensor::<Nd,1>::random([n], Distribution::Default, &nd_dev());
            b.iter(|| { let _ = a.clone().add(bb.clone()).into_data(); });
        });
    }
    g.finish();
}

// ─── Unary chain: sin → exp → sum ──────────────────────────────────────────

fn bench_unary_chain(c: &mut Criterion) {
    let mut g = c.benchmark_group("chain_sin_exp_sum");
    for n in [10_000, 100_000] {
        g.bench_with_input(BenchmarkId::new("mpsgraph", n), &n, |b, &n| {
            let a = Tensor::<Mps,1>::random([n], Distribution::Default, &mps_dev());
            b.iter(|| { let _ = a.clone().sin().exp().sum().into_data(); });
        });
        g.bench_with_input(BenchmarkId::new("metal_wgpu", n), &n, |b, &n| {
            let a = Tensor::<Mtl,1>::random([n], Distribution::Default, &mtl_dev());
            b.iter(|| { let _ = a.clone().sin().exp().sum().into_data(); });
        });
        g.bench_with_input(BenchmarkId::new("ndarray", n), &n, |b, &n| {
            let a = Tensor::<Nd,1>::random([n], Distribution::Default, &nd_dev());
            b.iter(|| { let _ = a.clone().sin().exp().sum().into_data(); });
        });
    }
    g.finish();
}

// ─── Conv2d ─────────────────────────────────────────────────────────────────

fn bench_conv2d(c: &mut Criterion) {
    let mut g = c.benchmark_group("conv2d_3x3_64ch");
    // batch=1, in_ch=64, spatial=32x32, out_ch=64, kernel=3x3
    use burn_backend::ops::{ConvOptions, ModuleOps};

    g.bench_function("mpsgraph", |b| {
        let x = Tensor::<Mps,4>::random([1,64,32,32], Distribution::Default, &mps_dev());
        let w = Tensor::<Mps,4>::random([64,64,3,3], Distribution::Default, &mps_dev());
        b.iter(|| {
            let _ = Mps::conv2d(
                x.clone().into_primitive().tensor(),
                w.clone().into_primitive().tensor(),
                None,
                ConvOptions::new([1,1],[1,1],[1,1],1),
            );
        });
    });
    g.bench_function("metal_wgpu", |b| {
        let x = Tensor::<Mtl,4>::random([1,64,32,32], Distribution::Default, &mtl_dev());
        let w = Tensor::<Mtl,4>::random([64,64,3,3], Distribution::Default, &mtl_dev());
        b.iter(|| {
            let _ = Mtl::conv2d(
                x.clone().into_primitive().tensor(),
                w.clone().into_primitive().tensor(),
                None,
                ConvOptions::new([1,1],[1,1],[1,1],1),
            );
        });
    });

    g.finish();
}

// ─── Large matmul (the GPU-wins regime) ─────────────────────────────────────

fn bench_matmul_large(c: &mut Criterion) {
    let mut g = c.benchmark_group("matmul_large");
    g.sample_size(20);

    for n in [2048, 4096] {
        g.bench_with_input(BenchmarkId::new("mpsgraph", n), &n, |b, &n| {
            let a = Tensor::<Mps,2>::random([n,n], Distribution::Default, &mps_dev());
            let bb = Tensor::<Mps,2>::random([n,n], Distribution::Default, &mps_dev());
            b.iter(|| { let _ = a.clone().matmul(bb.clone()).into_data(); });
        });
        g.bench_with_input(BenchmarkId::new("metal_wgpu", n), &n, |b, &n| {
            let a = Tensor::<Mtl,2>::random([n,n], Distribution::Default, &mtl_dev());
            let bb = Tensor::<Mtl,2>::random([n,n], Distribution::Default, &mtl_dev());
            b.iter(|| { let _ = a.clone().matmul(bb.clone()).into_data(); });
        });
        g.bench_with_input(BenchmarkId::new("ndarray", n), &n, |b, &n| {
            let a = Tensor::<Nd,2>::random([n,n], Distribution::Default, &nd_dev());
            let bb = Tensor::<Nd,2>::random([n,n], Distribution::Default, &nd_dev());
            b.iter(|| { let _ = a.clone().matmul(bb.clone()).into_data(); });
        });
    }
    g.finish();
}

criterion_group!(benches, bench_matmul, bench_add, bench_unary_chain, bench_conv2d, bench_matmul_large);
criterion_main!(benches);
