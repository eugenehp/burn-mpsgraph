//! Parity tests: run the same operations on MpsGraph and NdArray, compare results.

use burn_backend::ops::*;
use burn_backend::{Backend, DType, Distribution, Scalar, TensorData, TensorMetadata};
use burn_mpsgraph::{MpsGraph, MpsGraphDevice};
use burn_ndarray::{NdArray, NdArrayDevice};
use burn_std::Shape;

type M = MpsGraph;
type N = NdArray;
fn md() -> MpsGraphDevice { MpsGraphDevice::default() }
fn nd() -> NdArrayDevice { NdArrayDevice::Cpu }

fn read_f32_m(t: <M as Backend>::FloatTensorPrimitive) -> Vec<f32> {
    burn_std::future::block_on(M::float_into_data(t)).unwrap().to_vec::<f32>().unwrap()
}
fn read_f32_n(t: <N as Backend>::FloatTensorPrimitive) -> Vec<f32> {
    burn_std::future::block_on(N::float_into_data(t)).unwrap().to_vec::<f32>().unwrap()
}
fn read_i32_m(t: <M as Backend>::IntTensorPrimitive) -> Vec<i32> {
    burn_std::future::block_on(M::int_into_data(t)).unwrap().to_vec::<i32>().unwrap()
}
fn read_i64_n(t: <N as Backend>::IntTensorPrimitive) -> Vec<i64> {
    burn_std::future::block_on(N::int_into_data(t)).unwrap().to_vec::<i64>().unwrap()
}
fn read_i32_n(t: <N as Backend>::IntTensorPrimitive) -> Vec<i32> {
    // ndarray uses i64 by default, convert
    read_i64_n(t).iter().map(|&v| v as i32).collect()
}

/// Create matching tensors on both backends from the same f32 data.
fn f32_pair(data: &[f32], shape: Vec<usize>) -> (<M as Backend>::FloatTensorPrimitive, <N as Backend>::FloatTensorPrimitive) {
    let td = TensorData::new(data.to_vec(), shape);
    (M::float_from_data(td.clone(), &md()), N::float_from_data(td, &nd()))
}

fn int_pair(data_i32: &[i32], shape: Vec<usize>) -> (<M as Backend>::IntTensorPrimitive, <N as Backend>::IntTensorPrimitive) {
    let m_td = TensorData::new(data_i32.to_vec(), shape.clone());
    let n_td = TensorData::new(data_i32.iter().map(|&v| v as i64).collect::<Vec<i64>>(), shape);
    (M::int_from_data(m_td, &md()), N::int_from_data(n_td, &nd()))
}

fn approx(a: &[f32], b: &[f32], tol: f32, op: &str) {
    assert_eq!(a.len(), b.len(), "{op}: length mismatch {} vs {}", a.len(), b.len());
    for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
        let diff = (x - y).abs();
        let denom = x.abs().max(y.abs()).max(1e-7);
        assert!(diff / denom < tol || diff < tol,
            "{op}: mismatch at [{i}]: mps={x} ndarray={y} diff={diff} tol={tol}");
    }
}

macro_rules! parity_binary {
    ($name:ident, $op:ident, $data_a:expr, $data_b:expr, $shape:expr, $tol:expr) => {
        #[test]
        fn $name() {
            let (ma, na) = f32_pair($data_a, $shape.to_vec());
            let (mb, nb) = f32_pair($data_b, $shape.to_vec());
            let mr = read_f32_m(M::$op(ma, mb));
            let nr = read_f32_n(N::$op(na, nb));
            approx(&mr, &nr, $tol, stringify!($name));
        }
    };
}

macro_rules! parity_unary {
    ($name:ident, $op:ident, $data:expr, $shape:expr, $tol:expr) => {
        #[test]
        fn $name() {
            let (m, n) = f32_pair($data, $shape.to_vec());
            let mr = read_f32_m(M::$op(m));
            let nr = read_f32_n(N::$op(n));
            approx(&mr, &nr, $tol, stringify!($name));
        }
    };
}

// ── Arithmetic parity ───────────────────────────────────────────────────────

parity_binary!(parity_add, float_add, &[1.0,2.0,3.0,4.0], &[5.0,6.0,7.0,8.0], [2,2], 1e-5);
parity_binary!(parity_sub, float_sub, &[10.0,20.0,30.0,40.0], &[1.0,2.0,3.0,4.0], [4], 1e-5);
parity_binary!(parity_mul, float_mul, &[2.0,3.0,4.0], &[5.0,6.0,7.0], [3], 1e-5);
parity_binary!(parity_div, float_div, &[10.0,21.0,36.0], &[2.0,3.0,4.0], [3], 1e-5);
parity_binary!(parity_remainder, float_remainder, &[10.0,7.0,5.5], &[3.0,4.0,2.0], [3], 1e-5);

// ── Unary math parity ───────────────────────────────────────────────────────

parity_unary!(parity_exp, float_exp, &[0.0,1.0,2.0,-1.0], [4], 1e-5);
parity_unary!(parity_log, float_log, &[1.0,2.0,10.0,0.5], [4], 1e-5);
parity_unary!(parity_sqrt, float_sqrt, &[1.0,4.0,9.0,100.0], [4], 1e-5);
parity_unary!(parity_abs, float_abs, &[-3.0,0.0,5.0,-0.1], [4], 1e-5);
parity_unary!(parity_sin, float_sin, &[0.0,1.0,2.0,3.0], [4], 1e-5);
parity_unary!(parity_cos, float_cos, &[0.0,1.0,2.0,3.0], [4], 1e-5);
parity_unary!(parity_tanh, float_tanh, &[0.0,0.5,-0.5,2.0], [4], 1e-5);
parity_unary!(parity_erf, float_erf, &[0.0,0.5,1.0,-1.0], [4], 1e-4);
parity_unary!(parity_floor, float_floor, &[1.3,2.7,-0.5,-1.9], [4], 1e-5);
parity_unary!(parity_ceil, float_ceil, &[1.3,2.7,-0.5,-1.9], [4], 1e-5);
parity_unary!(parity_recip, float_recip, &[2.0,4.0,0.5,10.0], [4], 1e-5);

// ── Matmul parity ───────────────────────────────────────────────────────────

#[test]
fn parity_matmul() {
    let a = [1.0f32,2.0,3.0,4.0,5.0,6.0];
    let b = [7.0f32,8.0,9.0,10.0,11.0,12.0];
    let (ma, na) = f32_pair(&a, vec![2,3]);
    let (mb, nb) = f32_pair(&b, vec![3,2]);
    let mr = read_f32_m(M::float_matmul(ma, mb));
    let nr = read_f32_n(N::float_matmul(na, nb));
    approx(&mr, &nr, 1e-4, "matmul");
}

#[test]
fn parity_matmul_large() {
    // Use seeded random for reproducibility
    M::seed(&md(), 123);
    let m_a = M::float_random(Shape::new([32, 64]), Distribution::Default, &md());
    let m_b = M::float_random(Shape::new([64, 48]), Distribution::Default, &md());
    // Read back data from MPS and create matching ndarray tensors
    let a_data = burn_std::future::block_on(M::float_into_data(m_a.clone())).unwrap();
    let b_data = burn_std::future::block_on(M::float_into_data(m_b.clone())).unwrap();
    let n_a = N::float_from_data(a_data, &nd());
    let n_b = N::float_from_data(b_data, &nd());

    let mr = read_f32_m(M::float_matmul(m_a, m_b));
    let nr = read_f32_n(N::float_matmul(n_a, n_b));
    approx(&mr, &nr, 1e-3, "matmul_large");
}

// ── Reduction parity ────────────────────────────────────────────────────────

#[test]
fn parity_sum() {
    let data = [1.0f32,2.0,3.0,4.0,5.0,6.0];
    let (m, n) = f32_pair(&data, vec![2,3]);
    let mr = read_f32_m(M::float_sum(m));
    let nr = read_f32_n(N::float_sum(n));
    approx(&mr, &nr, 1e-4, "sum");
}

#[test]
fn parity_sum_dim() {
    let data = [1.0f32,2.0,3.0,4.0,5.0,6.0];
    let (m, n) = f32_pair(&data, vec![2,3]);
    approx(&read_f32_m(M::float_sum_dim(m.clone(),0)), &read_f32_n(N::float_sum_dim(n.clone(),0)), 1e-4, "sum_dim0");
    approx(&read_f32_m(M::float_sum_dim(m,1)), &read_f32_n(N::float_sum_dim(n,1)), 1e-4, "sum_dim1");
}

#[test]
fn parity_mean_dim() {
    let data = [2.0f32,4.0,6.0,8.0];
    let (m, n) = f32_pair(&data, vec![2,2]);
    approx(&read_f32_m(M::float_mean_dim(m,1)), &read_f32_n(N::float_mean_dim(n,1)), 1e-4, "mean_dim");
}

// ── Shape ops parity ────────────────────────────────────────────────────────

#[test]
fn parity_reshape() {
    let data = [1.0f32,2.0,3.0,4.0,5.0,6.0];
    let (m, n) = f32_pair(&data, vec![2,3]);
    approx(&read_f32_m(M::float_reshape(m, Shape::new([3,2]))),
           &read_f32_n(N::float_reshape(n, Shape::new([3,2]))), 1e-5, "reshape");
}

#[test]
fn parity_transpose() {
    let data = [1.0f32,2.0,3.0,4.0,5.0,6.0];
    let (m, n) = f32_pair(&data, vec![2,3]);
    approx(&read_f32_m(M::float_swap_dims(m,0,1)),
           &read_f32_n(N::float_swap_dims(n,0,1)), 1e-5, "transpose");
}

#[test]
fn parity_cat() {
    let (ma, na) = f32_pair(&[1.0,2.0], vec![1,2]);
    let (mb, nb) = f32_pair(&[3.0,4.0], vec![1,2]);
    approx(&read_f32_m(M::float_cat(vec![ma,mb],0)),
           &read_f32_n(N::float_cat(vec![na,nb],0)), 1e-5, "cat");
}

#[test]
fn parity_slice() {
    let data = [1.0f32,2.0,3.0,4.0,5.0,6.0];
    let (m, n) = f32_pair(&data, vec![2,3]);
    let s = [burn_std::Slice::new(0,Some(1),1), burn_std::Slice::new(1,Some(3),1)];
    approx(&read_f32_m(M::float_slice(m,&s)), &read_f32_n(N::float_slice(n,&s)), 1e-5, "slice");
}

#[test]
fn parity_expand() {
    let (m, n) = f32_pair(&[1.0,2.0,3.0], vec![1,3]);
    approx(&read_f32_m(M::float_expand(m, Shape::new([4,3]))),
           &read_f32_n(N::float_expand(n, Shape::new([4,3]))), 1e-5, "expand");
}

#[test]
fn parity_flip() {
    let data = [1.0f32,2.0,3.0,4.0,5.0,6.0];
    let (m, n) = f32_pair(&data, vec![2,3]);
    approx(&read_f32_m(M::float_flip(m,&[1])), &read_f32_n(N::float_flip(n,&[1])), 1e-5, "flip");
}

// ── Sort parity ─────────────────────────────────────────────────────────────

#[test]
fn parity_sort() {
    let data = [3.0f32,1.0,4.0,1.0,5.0,9.0];
    let (m, n) = f32_pair(&data, vec![2,3]);
    approx(&read_f32_m(M::float_sort(m,1,false)), &read_f32_n(N::float_sort(n,1,false)), 1e-5, "sort");
}

// ── Cumulative parity ───────────────────────────────────────────────────────

#[test]
fn parity_cumsum() {
    let data = [1.0f32,2.0,3.0,4.0,5.0,6.0];
    let (m, n) = f32_pair(&data, vec![2,3]);
    approx(&read_f32_m(M::float_cumsum(m,1)), &read_f32_n(N::float_cumsum(n,1)), 1e-4, "cumsum");
}

// ── Int ops parity ──────────────────────────────────────────────────────────

#[test]
fn parity_int_add() {
    let (ma, na) = int_pair(&[1,2,3,4], vec![4]);
    let (mb, nb) = int_pair(&[10,20,30,40], vec![4]);
    assert_eq!(read_i32_m(M::int_add(ma,mb)), read_i32_n(N::int_add(na,nb)));
}

#[test]
fn parity_int_mul() {
    let (ma, na) = int_pair(&[2,3,4], vec![3]);
    let (mb, nb) = int_pair(&[5,6,7], vec![3]);
    assert_eq!(read_i32_m(M::int_mul(ma,mb)), read_i32_n(N::int_mul(na,nb)));
}

#[test]
fn parity_int_sum() {
    let (m, n) = int_pair(&[1,2,3,4,5,6], vec![2,3]);
    assert_eq!(read_i32_m(M::int_sum(m)), read_i32_n(N::int_sum(n)));
}

// ── Conv2d parity ───────────────────────────────────────────────────────────

#[test]
fn parity_conv2d() {
    // Simple 1-channel, 1-filter, 3x3 kernel, no padding
    let x_data: Vec<f32> = (0..16).map(|i| i as f32).collect();
    let w_data: Vec<f32> = vec![1.0; 9]; // 3x3 all-ones kernel

    let (mx, nx) = f32_pair(&x_data, vec![1,1,4,4]);
    let (mw, nw) = f32_pair(&w_data, vec![1,1,3,3]);

    let opts = ConvOptions::new([1,1],[0,0],[1,1],1);
    let mr = read_f32_m(M::conv2d(mx, mw, None, opts.clone()));
    let nr = read_f32_n(N::conv2d(nx, nw, None, opts));
    approx(&mr, &nr, 1e-4, "conv2d");
}

// ── Embedding parity ────────────────────────────────────────────────────────

#[test]
fn parity_embedding() {
    // ndarray embedding requires 2D indices with specific shapes;
    // MPS embedding tested in ops.rs. Here we test with 2D indices for parity.
    let w_data = [0.1f32,0.2,0.3, 0.4,0.5,0.6, 0.7,0.8,0.9];
    let (mw, nw) = f32_pair(&w_data, vec![3,3]);
    let mi_td = TensorData::new(vec![2i32,0,1], vec![1,3]);
    let ni_td = TensorData::new(vec![2i64,0,1], vec![1,3]);
    let mi = M::int_from_data(mi_td, &md());
    let ni = N::int_from_data(ni_td, &nd());
    approx(&read_f32_m(M::embedding(mw,mi)), &read_f32_n(N::embedding(nw,ni)), 1e-5, "embedding");
}

// ── Argmax/Argmin parity ────────────────────────────────────────────────────

#[test]
fn parity_argmax() {
    let data = [3.0f32,1.0,4.0, 1.0,5.0,9.0];
    let (m, n) = f32_pair(&data, vec![2,3]);
    let mr: Vec<i32> = read_i32_m(M::float_argmax(m,1));
    let nr: Vec<i32> = read_i64_n(N::float_argmax(n,1)).iter().map(|&v| v as i32).collect();
    assert_eq!(mr, nr);
}

#[test]
fn parity_argmin() {
    let data = [3.0f32,1.0,4.0, 1.0,5.0,9.0];
    let (m, n) = f32_pair(&data, vec![2,3]);
    let mr: Vec<i32> = read_i32_m(M::float_argmin(m,1));
    let nr: Vec<i32> = read_i64_n(N::float_argmin(n,1)).iter().map(|&v| v as i32).collect();
    assert_eq!(mr, nr);
}

// ── Powf parity ─────────────────────────────────────────────────────────────

#[test]
fn parity_powf() {
    let (ma, na) = f32_pair(&[2.0,3.0,4.0], vec![3]);
    let (mb, nb) = f32_pair(&[3.0,2.0,0.5], vec![3]);
    approx(&read_f32_m(M::float_powf(ma,mb)), &read_f32_n(N::float_powf(na,nb)), 1e-4, "powf");
}

// ── Mask parity ─────────────────────────────────────────────────────────────

#[test]
fn parity_mask_fill() {
    let (m, n) = f32_pair(&[1.0,2.0,3.0,4.0], vec![4]);
    let mask_td = TensorData::new(vec![true, false, true, false], vec![4]);
    let mm = M::bool_from_data(mask_td.clone(), &md());
    let nm = N::bool_from_data(mask_td, &nd());
    approx(&read_f32_m(M::float_mask_fill(m, mm, Scalar::from(0.0f32))),
           &read_f32_n(N::float_mask_fill(n, nm, Scalar::from(0.0f32))), 1e-5, "mask_fill");
}

// ── Max/Min dim parity (now native) ─────────────────────────────────────────

#[test]
fn parity_max_dim() {
    let data = [3.0f32,1.0,4.0, 1.0,5.0,9.0];
    let (m, n) = f32_pair(&data, vec![2,3]);
    approx(&read_f32_m(M::float_max_dim(m,1)), &read_f32_n(N::float_max_dim(n,1)), 1e-5, "max_dim");
}

#[test]
fn parity_min_dim() {
    let data = [3.0f32,1.0,4.0, 1.0,5.0,9.0];
    let (m, n) = f32_pair(&data, vec![2,3]);
    approx(&read_f32_m(M::float_min_dim(m,1)), &read_f32_n(N::float_min_dim(n,1)), 1e-5, "min_dim");
}

#[test]
fn parity_prod_dim() {
    let data = [1.0f32,2.0,3.0, 4.0,5.0,6.0];
    let (m, n) = f32_pair(&data, vec![2,3]);
    approx(&read_f32_m(M::float_prod_dim(m,1)), &read_f32_n(N::float_prod_dim(n,1)), 1e-4, "prod_dim");
}

// ── Neg parity ──────────────────────────────────────────────────────────────

#[test]
fn parity_neg() {
    let (m, n) = f32_pair(&[1.0, -2.0, 3.0, 0.0], vec![4]);
    approx(&read_f32_m(M::float_neg(m)), &read_f32_n(N::float_neg(n)), 1e-5, "neg");
}

// ── Log1p parity ────────────────────────────────────────────────────────────

#[test]
fn parity_log1p() {
    let (m, n) = f32_pair(&[0.0, 0.5, 1.0, 2.0], vec![4]);
    approx(&read_f32_m(M::float_log1p(m)), &read_f32_n(N::float_log1p(n)), 1e-5, "log1p");
}

// ── Trunc parity ────────────────────────────────────────────────────────────

#[test]
fn parity_trunc() {
    let (m, n) = f32_pair(&[1.7, -2.3, 3.9, -0.1], vec![4]);
    approx(&read_f32_m(M::float_trunc(m)), &read_f32_n(N::float_trunc(n)), 1e-5, "trunc");
}

// ── Round parity ────────────────────────────────────────────────────────────

#[test]
fn parity_round() {
    let (m, n) = f32_pair(&[1.5, 2.5, -1.5, 3.7], vec![4]);
    approx(&read_f32_m(M::float_round(m)), &read_f32_n(N::float_round(n)), 1e-5, "round");
}

// ── Asin/Acos/Atan parity ──────────────────────────────────────────────────

#[test]
fn parity_asin() {
    let (m, n) = f32_pair(&[0.0, 0.5, -0.5, 0.9], vec![4]);
    approx(&read_f32_m(M::float_asin(m)), &read_f32_n(N::float_asin(n)), 1e-5, "asin");
}

#[test]
fn parity_atan2() {
    let (ma, na) = f32_pair(&[1.0, -1.0, 0.0, 1.0], vec![4]);
    let (mb, nb) = f32_pair(&[1.0, 1.0, 1.0, -1.0], vec![4]);
    approx(&read_f32_m(M::float_atan2(ma,mb)), &read_f32_n(N::float_atan2(na,nb)), 1e-5, "atan2");
}

// ── Int reshape/transpose parity ────────────────────────────────────────────

#[test]
fn parity_int_reshape() {
    let (m, n) = int_pair(&[1,2,3,4,5,6], vec![2,3]);
    assert_eq!(read_i32_m(M::int_reshape(m, Shape::new([3,2]))),
               read_i32_n(N::int_reshape(n, Shape::new([3,2]))));
}

#[test]
fn parity_int_neg() {
    let (m, n) = int_pair(&[1, -2, 3, 0], vec![4]);
    assert_eq!(read_i32_m(M::int_neg(m)), read_i32_n(N::int_neg(n)));
}

// ── Conv2d with padding parity ──────────────────────────────────────────────

#[test]
fn parity_conv2d_padded() {
    let x: Vec<f32> = (0..9).map(|i| (i+1) as f32).collect();
    let w = vec![1.0f32, 0.0, -1.0, 0.0];
    let (mx, nx) = f32_pair(&x, vec![1,1,3,3]);
    let (mw, nw) = f32_pair(&w, vec![1,1,2,2]);
    let opts = ConvOptions::new([1,1],[1,1],[1,1],1);
    approx(&read_f32_m(M::conv2d(mx, mw, None, opts.clone())),
           &read_f32_n(N::conv2d(nx, nw, None, opts)), 1e-4, "conv2d_padded");
}

// ── Conv2d with bias parity ─────────────────────────────────────────────────

#[test]
fn parity_conv2d_bias() {
    let x: Vec<f32> = vec![1.0; 16];
    let w = vec![1.0f32; 9];
    let b = vec![10.0f32];
    let (mx, nx) = f32_pair(&x, vec![1,1,4,4]);
    let (mw, nw) = f32_pair(&w, vec![1,1,3,3]);
    let (mb, nb) = f32_pair(&b, vec![1]);
    let opts = ConvOptions::new([1,1],[0,0],[1,1],1);
    approx(&read_f32_m(M::conv2d(mx, mw, Some(mb), opts.clone())),
           &read_f32_n(N::conv2d(nx, nw, Some(nb), opts)), 1e-4, "conv2d_bias");
}
