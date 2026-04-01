//! Integration tests for the MPSGraph backend.
//!
//! Each test creates tensors, runs operations, reads back data, and checks
//! against expected values computed on the CPU.

use burn_mpsgraph::{MpsGraph, MpsGraphDevice};
use burn_backend::ops::*;
use burn_backend::{Backend, DType, TensorData, Scalar, Distribution};
use burn_std::Shape;

type B = MpsGraph;
fn dev() -> MpsGraphDevice { MpsGraphDevice::default() }

/// Helper: create f32 tensor from slice.
fn f32_tensor(data: &[f32], shape: Vec<usize>) -> <B as Backend>::FloatTensorPrimitive {
    let bytes = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4) };
    let td = TensorData::from_bytes_vec(bytes.to_vec(), shape, DType::F32);
    B::float_from_data(td, &dev())
}

/// Helper: create i32 tensor from slice.
fn i32_tensor(data: &[i32], shape: Vec<usize>) -> <B as Backend>::IntTensorPrimitive {
    let bytes = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4) };
    let td = TensorData::from_bytes_vec(bytes.to_vec(), shape, DType::I32);
    B::int_from_data(td, &dev())
}

/// Helper: read f32 data back.
fn read_f32(t: <B as Backend>::FloatTensorPrimitive) -> Vec<f32> {
    let td = burn_std::future::block_on(B::float_into_data(t)).unwrap();
    td.to_vec::<f32>().unwrap()
}

/// Helper: read i32 data back.
fn read_i32(t: <B as Backend>::IntTensorPrimitive) -> Vec<i32> {
    let td = burn_std::future::block_on(B::int_into_data(t)).unwrap();
    td.to_vec::<i32>().unwrap()
}

/// Helper: read bool data back.
fn read_bool(t: <B as Backend>::BoolTensorPrimitive) -> Vec<bool> {
    let td = burn_std::future::block_on(B::bool_into_data(t)).unwrap();
    td.to_vec::<bool>().unwrap()
}

fn approx_eq(a: &[f32], b: &[f32], tol: f32) {
    assert_eq!(a.len(), b.len(), "length mismatch: {} vs {}", a.len(), b.len());
    for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
        assert!((x - y).abs() < tol, "mismatch at [{}]: {} vs {} (tol={})", i, x, y, tol);
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// Float tensor tests
// ═══════════════════════════════════════════════════════════════════════════

#[test]
fn test_float_from_data_roundtrip() {
    let data = vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    let t = f32_tensor(&data, vec![2, 3]);
    let got = read_f32(t);
    assert_eq!(got, data);
}

#[test]
fn test_float_add() {
    let a = f32_tensor(&[1.0, 2.0, 3.0], vec![3]);
    let b = f32_tensor(&[10.0, 20.0, 30.0], vec![3]);
    let c = B::float_add(a, b);
    approx_eq(&read_f32(c), &[11.0, 22.0, 33.0], 1e-5);
}

#[test]
fn test_float_add_scalar() {
    let a = f32_tensor(&[1.0, 2.0, 3.0], vec![3]);
    let c = B::float_add_scalar(a, Scalar::from(10.0f32));
    approx_eq(&read_f32(c), &[11.0, 12.0, 13.0], 1e-5);
}

#[test]
fn test_float_sub() {
    let a = f32_tensor(&[10.0, 20.0, 30.0], vec![3]);
    let b = f32_tensor(&[1.0, 2.0, 3.0], vec![3]);
    let c = B::float_sub(a, b);
    approx_eq(&read_f32(c), &[9.0, 18.0, 27.0], 1e-5);
}

#[test]
fn test_float_mul() {
    let a = f32_tensor(&[2.0, 3.0, 4.0], vec![3]);
    let b = f32_tensor(&[5.0, 6.0, 7.0], vec![3]);
    let c = B::float_mul(a, b);
    approx_eq(&read_f32(c), &[10.0, 18.0, 28.0], 1e-5);
}

#[test]
fn test_float_div() {
    let a = f32_tensor(&[10.0, 20.0, 30.0], vec![3]);
    let b = f32_tensor(&[2.0, 5.0, 10.0], vec![3]);
    let c = B::float_div(a, b);
    approx_eq(&read_f32(c), &[5.0, 4.0, 3.0], 1e-5);
}

#[test]
fn test_float_matmul() {
    // [2,2] x [2,2]
    let a = f32_tensor(&[1.0, 2.0, 3.0, 4.0], vec![2, 2]);
    let b = f32_tensor(&[5.0, 6.0, 7.0, 8.0], vec![2, 2]);
    let c = B::float_matmul(a, b);
    // [[1*5+2*7, 1*6+2*8], [3*5+4*7, 3*6+4*8]] = [[19,22],[43,50]]
    approx_eq(&read_f32(c), &[19.0, 22.0, 43.0, 50.0], 1e-4);
}

#[test]
fn test_float_neg() {
    let a = f32_tensor(&[1.0, -2.0, 3.0], vec![3]);
    let c = B::float_neg(a);
    approx_eq(&read_f32(c), &[-1.0, 2.0, -3.0], 1e-5);
}

#[test]
fn test_float_recip() {
    let a = f32_tensor(&[2.0, 4.0, 5.0], vec![3]);
    let c = B::float_recip(a);
    approx_eq(&read_f32(c), &[0.5, 0.25, 0.2], 1e-5);
}

#[test]
fn test_float_exp_log() {
    let a = f32_tensor(&[0.0, 1.0, 2.0], vec![3]);
    let e = B::float_exp(a.clone());
    let expected = [1.0f32, std::f32::consts::E, std::f32::consts::E * std::f32::consts::E];
    approx_eq(&read_f32(e), &expected, 1e-4);

    let back = B::float_log(B::float_exp(a));
    approx_eq(&read_f32(back), &[0.0, 1.0, 2.0], 1e-5);
}

#[test]
fn test_float_sqrt() {
    let a = f32_tensor(&[1.0, 4.0, 9.0, 16.0], vec![4]);
    let c = B::float_sqrt(a);
    approx_eq(&read_f32(c), &[1.0, 2.0, 3.0, 4.0], 1e-5);
}

#[test]
fn test_float_abs() {
    let a = f32_tensor(&[-3.0, 0.0, 5.0], vec![3]);
    let c = B::float_abs(a);
    approx_eq(&read_f32(c), &[3.0, 0.0, 5.0], 1e-5);
}

#[test]
fn test_float_sin_cos() {
    let a = f32_tensor(&[0.0, std::f32::consts::FRAC_PI_2], vec![2]);
    let s = B::float_sin(a.clone());
    let c = B::float_cos(a);
    approx_eq(&read_f32(s), &[0.0, 1.0], 1e-5);
    approx_eq(&read_f32(c), &[1.0, 0.0], 1e-5);
}

#[test]
fn test_float_tanh() {
    let a = f32_tensor(&[0.0], vec![1]);
    approx_eq(&read_f32(B::float_tanh(a)), &[0.0], 1e-5);
}

#[test]
fn test_float_erf() {
    let a = f32_tensor(&[0.0, 1.0], vec![2]);
    let r = read_f32(B::float_erf(a));
    assert!((r[0]).abs() < 1e-5);
    assert!((r[1] - 0.8427).abs() < 1e-3);
}

#[test]
fn test_float_floor_ceil_round() {
    let a = f32_tensor(&[1.3, 2.7, -0.5, -1.9], vec![4]);
    approx_eq(&read_f32(B::float_floor(a.clone())), &[1.0, 2.0, -1.0, -2.0], 1e-5);
    approx_eq(&read_f32(B::float_ceil(a.clone())), &[2.0, 3.0, 0.0, -1.0], 1e-5);
    // round half to even: -0.5 -> 0.0
    approx_eq(&read_f32(B::float_round(a)), &[1.0, 3.0, 0.0, -2.0], 1e-5);
}

#[test]
fn test_float_sum() {
    let a = f32_tensor(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![2, 3]);
    let s = B::float_sum(a);
    approx_eq(&read_f32(s), &[21.0], 1e-4);
}

#[test]
fn test_float_sum_dim() {
    let a = f32_tensor(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![2, 3]);
    let s0 = read_f32(B::float_sum_dim(a.clone(), 0));
    approx_eq(&s0, &[5.0, 7.0, 9.0], 1e-4);
    let s1 = read_f32(B::float_sum_dim(a, 1));
    approx_eq(&s1, &[6.0, 15.0], 1e-4);
}

#[test]
fn test_float_argmax_argmin() {
    let a = f32_tensor(&[3.0, 1.0, 4.0, 1.0, 5.0, 9.0], vec![2, 3]);
    let mx = read_i32(B::float_argmax(a.clone(), 1));
    assert_eq!(mx, [2, 2]); // indices of max in each row
    let mn = read_i32(B::float_argmin(a, 1));
    assert_eq!(mn, [1, 0]); // indices of min in each row
}

#[test]
fn test_float_reshape() {
    let a = f32_tensor(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![2, 3]);
    let b = B::float_reshape(a, Shape::new([3, 2]));
    let data = read_f32(b);
    assert_eq!(data, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
}

#[test]
fn test_float_transpose() {
    let a = f32_tensor(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![2, 3]);
    let b = B::float_swap_dims(a, 0, 1);
    let data = read_f32(b);
    assert_eq!(data, vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);
}

#[test]
fn test_float_slice() {
    let a = f32_tensor(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![2, 3]);
    let slices = [
        burn_std::Slice::new(0, Some(1), 1), // row 0
        burn_std::Slice::new(1, Some(3), 1), // cols 1..3
    ];
    let b = B::float_slice(a, &slices);
    approx_eq(&read_f32(b), &[2.0, 3.0], 1e-5);
}

#[test]
fn test_float_equal() {
    let a = f32_tensor(&[1.0, 2.0, 3.0], vec![3]);
    let b = f32_tensor(&[1.0, 0.0, 3.0], vec![3]);
    let eq = read_bool(B::float_equal(a, b));
    assert_eq!(eq, vec![true, false, true]);
}

#[test]
fn test_float_greater() {
    let a = f32_tensor(&[1.0, 2.0, 3.0], vec![3]);
    let b = f32_tensor(&[2.0, 2.0, 1.0], vec![3]);
    let gt = read_bool(B::float_greater(a, b));
    assert_eq!(gt, vec![false, false, true]);
}

#[test]
fn test_float_mask_fill() {
    let a = f32_tensor(&[1.0, 2.0, 3.0], vec![3]);
    let mask_data = vec![1u8, 0, 1]; // true, false, true
    let mask_td = TensorData::from_bytes_vec(mask_data, vec![3], DType::Bool);
    let mask = B::bool_from_data(mask_td, &dev());
    let c = B::float_mask_fill(a, mask, Scalar::from(0.0f32));
    approx_eq(&read_f32(c), &[0.0, 2.0, 0.0], 1e-5);
}

#[test]
fn test_float_cat() {
    let a = f32_tensor(&[1.0, 2.0], vec![1, 2]);
    let b = f32_tensor(&[3.0, 4.0], vec![1, 2]);
    let c = B::float_cat(vec![a, b], 0);
    approx_eq(&read_f32(c), &[1.0, 2.0, 3.0, 4.0], 1e-5);
}

#[test]
fn test_float_expand() {
    let a = f32_tensor(&[1.0, 2.0, 3.0], vec![1, 3]);
    let b = B::float_expand(a, Shape::new([3, 3]));
    approx_eq(&read_f32(b), &[1.0, 2.0, 3.0, 1.0, 2.0, 3.0, 1.0, 2.0, 3.0], 1e-5);
}

#[test]
fn test_float_sort() {
    let a = f32_tensor(&[3.0, 1.0, 2.0], vec![1, 3]);
    let s = B::float_sort(a, 1, false);
    approx_eq(&read_f32(s), &[1.0, 2.0, 3.0], 1e-5);
}

#[test]
fn test_float_cumsum() {
    let a = f32_tensor(&[1.0, 2.0, 3.0, 4.0], vec![1, 4]);
    let c = B::float_cumsum(a, 1);
    approx_eq(&read_f32(c), &[1.0, 3.0, 6.0, 10.0], 1e-4);
}

#[test]
fn test_float_random_shape() {
    let t = B::float_random(Shape::new([10, 20]), Distribution::Default, &dev());
    use burn_backend::TensorMetadata;
    assert_eq!(t.shape(), Shape::new([10, 20]));
}

#[test]
fn test_float_cast() {
    let a = f32_tensor(&[1.5, 2.7], vec![2]);
    let b = B::float_into_int(a);
    assert_eq!(read_i32(b), [1, 2]);
}

// ═══════════════════════════════════════════════════════════════════════════
// Int tensor tests
// ═══════════════════════════════════════════════════════════════════════════

#[test]
fn test_int_roundtrip() {
    let t = i32_tensor(&[10, 20, 30], vec![3]);
    assert_eq!(read_i32(t), [10, 20, 30]);
}

#[test]
fn test_int_add() {
    let a = i32_tensor(&[1, 2, 3], vec![3]);
    let b = i32_tensor(&[4, 5, 6], vec![3]);
    let c = B::int_add(a, b);
    assert_eq!(read_i32(c), [5, 7, 9]);
}

#[test]
fn test_int_mul() {
    let a = i32_tensor(&[2, 3, 4], vec![3]);
    let b = i32_tensor(&[5, 6, 7], vec![3]);
    assert_eq!(read_i32(B::int_mul(a, b)), [10, 18, 28]);
}

#[test]
fn test_int_neg() {
    let a = i32_tensor(&[1, -2, 3], vec![3]);
    assert_eq!(read_i32(B::int_neg(a)), [-1, 2, -3]);
}

#[test]
fn test_int_into_float() {
    let a = i32_tensor(&[1, 2, 3], vec![3]);
    let f = B::int_into_float(a);
    approx_eq(&read_f32(f), &[1.0, 2.0, 3.0], 1e-5);
}

#[test]
fn test_int_equal() {
    let a = i32_tensor(&[1, 2, 3], vec![3]);
    let b = i32_tensor(&[1, 0, 3], vec![3]);
    assert_eq!(read_bool(B::int_equal(a, b)), [true, false, true]);
}

#[test]
fn test_int_sum() {
    let a = i32_tensor(&[1, 2, 3, 4], vec![4]);
    assert_eq!(read_i32(B::int_sum(a)), [10]);
}

#[test]
fn test_int_reshape() {
    let a = i32_tensor(&[1, 2, 3, 4, 5, 6], vec![2, 3]);
    let b = B::int_reshape(a, Shape::new([3, 2]));
    assert_eq!(read_i32(b), [1, 2, 3, 4, 5, 6]);
}

// ═══════════════════════════════════════════════════════════════════════════
// Bool tensor tests
// ═══════════════════════════════════════════════════════════════════════════

#[test]
fn test_bool_roundtrip() {
    let data = vec![1u8, 0, 1, 1];
    let td = TensorData::from_bytes_vec(data, vec![4], DType::Bool);
    let t = B::bool_from_data(td, &dev());
    assert_eq!(read_bool(t), [true, false, true, true]);
}

#[test]
fn test_bool_not() {
    let data = vec![1u8, 0, 1];
    let td = TensorData::from_bytes_vec(data, vec![3], DType::Bool);
    let t = B::bool_from_data(td, &dev());
    let n = B::bool_not(t);
    assert_eq!(read_bool(n), [false, true, false]);
}

#[test]
fn test_bool_and() {
    let a_td = TensorData::from_bytes_vec(vec![1u8, 1, 0, 0], vec![4], DType::Bool);
    let b_td = TensorData::from_bytes_vec(vec![1u8, 0, 1, 0], vec![4], DType::Bool);
    let a = B::bool_from_data(a_td, &dev());
    let b = B::bool_from_data(b_td, &dev());
    assert_eq!(read_bool(B::bool_and(a, b)), [true, false, false, false]);
}

#[test]
fn test_bool_or() {
    let a_td = TensorData::from_bytes_vec(vec![1u8, 1, 0, 0], vec![4], DType::Bool);
    let b_td = TensorData::from_bytes_vec(vec![1u8, 0, 1, 0], vec![4], DType::Bool);
    let a = B::bool_from_data(a_td, &dev());
    let b = B::bool_from_data(b_td, &dev());
    assert_eq!(read_bool(B::bool_or(a, b)), [true, true, true, false]);
}

#[test]
fn test_bool_into_int() {
    let td = TensorData::from_bytes_vec(vec![1u8, 0, 1], vec![3], DType::Bool);
    let t = B::bool_from_data(td, &dev());
    assert_eq!(read_i32(B::bool_into_int(t)), [1, 0, 1]);
}

#[test]
fn test_bool_into_float() {
    let td = TensorData::from_bytes_vec(vec![1u8, 0, 1], vec![3], DType::Bool);
    let t = B::bool_from_data(td, &dev());
    approx_eq(&read_f32(B::bool_into_float(t)), &[1.0, 0.0, 1.0], 1e-5);
}

// ═══════════════════════════════════════════════════════════════════════════
// Module tests
// ═══════════════════════════════════════════════════════════════════════════

#[test]
fn test_embedding() {
    // weights: 4 x 3, indices: [1, 0, 2]
    let w = f32_tensor(&[
        0.1, 0.2, 0.3,
        0.4, 0.5, 0.6,
        0.7, 0.8, 0.9,
        1.0, 1.1, 1.2,
    ], vec![4, 3]);
    let idx = i32_tensor(&[1, 0, 2], vec![3]);
    let out = B::embedding(w, idx);
    approx_eq(&read_f32(out), &[0.4, 0.5, 0.6, 0.1, 0.2, 0.3, 0.7, 0.8, 0.9], 1e-5);
}

// ═══════════════════════════════════════════════════════════════════════════
// Seed / determinism test
// ═══════════════════════════════════════════════════════════════════════════

#[test]
fn test_seed_determinism() {
    B::seed(&dev(), 42);
    let a = read_f32(B::float_random(Shape::new([100]), Distribution::Default, &dev()));
    B::seed(&dev(), 42);
    let b = read_f32(B::float_random(Shape::new([100]), Distribution::Default, &dev()));
    assert_eq!(a, b, "Same seed should produce same random values");
}
