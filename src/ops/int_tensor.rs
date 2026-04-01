use burn_backend::ops::{FloatTensorOps, IntTensorOps};
use burn_backend::tensor::{BoolTensor, Device, FloatTensor, IntTensor};
use burn_backend::{DType, Distribution, ExecutionError, Scalar, TensorData};
use burn_std::{IntDType, Shape, Slice};
use std::future::Future;

use crate::bridge::{self, burn_to_mps_dtype};
use crate::ffi::{self};
use crate::{MpsGraph, MpsGraphTensor};

use super::float_tensor::{ADD, SUB, MUL, DIV, MOD, EQ, GT, GTE, LT, LTE};

macro_rules! int_binary  { ($name:ident, $s:expr) => { fn $name(a: IntTensor<MpsGraph>, b: IntTensor<MpsGraph>) -> IntTensor<MpsGraph> { bridge::run_binary(&a,&b,|g,pa,pb| unsafe{ffi::graph_binary(g,$s,pa,pb)}) } }; }
macro_rules! int_scalar  { ($name:ident, $s:expr) => { fn $name(a: IntTensor<MpsGraph>, b: Scalar) -> IntTensor<MpsGraph> { bridge::run_unary_ctx(&a,|g,ph| unsafe{ let s=ffi::graph_constant_scalar(g,b.elem::<f64>(),burn_to_mps_dtype(a.dtype)); ffi::graph_binary(g,$s,ph,s) }) } }; }
macro_rules! int_cmp     { ($name:ident, $s:expr) => { fn $name(a: IntTensor<MpsGraph>, b: IntTensor<MpsGraph>) -> BoolTensor<MpsGraph> { bridge::run_binary(&a,&b,|g,pa,pb| unsafe{ffi::graph_binary(g,$s,pa,pb)}) } }; }
macro_rules! int_cmp_s   { ($name:ident, $s:expr) => { fn $name(a: IntTensor<MpsGraph>, b: Scalar) -> BoolTensor<MpsGraph> { bridge::run_unary_ctx(&a,|g,ph| unsafe{ let s=ffi::graph_constant_scalar(g,b.elem::<f64>(),burn_to_mps_dtype(a.dtype)); ffi::graph_binary(g,$s,ph,s) }) } }; }

impl IntTensorOps<MpsGraph> for MpsGraph {
    fn int_empty(shape: Shape, device: &Device<MpsGraph>, dtype: IntDType) -> IntTensor<MpsGraph> {
        bridge::tensor_zeros(shape, dtype.into(), *device)
    }

    fn int_into_data(t: IntTensor<MpsGraph>) -> impl Future<Output = Result<TensorData, ExecutionError>> + Send {
        async move { Ok(TensorData::from_bytes_vec(bridge::tensor_to_bytes(&t), t.shape.clone(), t.dtype)) }
    }

    fn int_from_data(data: TensorData, device: &Device<MpsGraph>) -> IntTensor<MpsGraph> {
        bridge::tensor_from_bytes(data.as_bytes(), Shape::from(data.shape.clone()), data.dtype, *device)
    }

    fn int_device(t: &IntTensor<MpsGraph>) -> Device<MpsGraph> { t.device }
    fn int_to_device(t: IntTensor<MpsGraph>, d: &Device<MpsGraph>) -> IntTensor<MpsGraph> { { let buf = unsafe { crate::ffi::retain(t.buffer) }; MpsGraphTensor { buffer: buf, shape: t.shape.clone(), dtype: t.dtype, device: *d } } }

    fn int_reshape(t: IntTensor<MpsGraph>, shape: Shape) -> IntTensor<MpsGraph> {
        let ns = bridge::shape_to_ns(&shape);
        bridge::run_unary_ctx(&t, |g, ph| unsafe { ffi::graph_reshape(g, ph, ns) })
    }

    fn int_slice(t: IntTensor<MpsGraph>, slices: &[Slice]) -> IntTensor<MpsGraph> {
        let (sa,ea,st) = bridge::slices_to_ns(slices, &t.shape);
        bridge::run_unary_ctx(&t, |g,ph| unsafe { ffi::graph_slice(g,ph,sa,ea,st) })
    }

    fn int_slice_assign(t: IntTensor<MpsGraph>, slices: &[Slice], v: IntTensor<MpsGraph>) -> IntTensor<MpsGraph> {
        let (sa,ea,st) = bridge::slices_to_ns(slices, &t.shape);
        bridge::run_binary_ctx(&t, &v, |g,pd,pu| unsafe { ffi::graph_slice_update(g,pd,pu,sa,ea,st) })
    }

    fn int_into_float(t: IntTensor<MpsGraph>) -> FloatTensor<MpsGraph> {
        let mut r = bridge::run_unary_ctx(&t, |g,ph| unsafe { ffi::graph_cast(g,ph,ffi::MPSDataType::FLOAT32) });
        r.dtype = DType::F32; r
    }

    fn int_mask_where(t: IntTensor<MpsGraph>, m: BoolTensor<MpsGraph>, v: IntTensor<MpsGraph>) -> IntTensor<MpsGraph> {
        bridge::run_ternary(&t,&m,&v, |g,pt,pm,pv| unsafe { ffi::graph_select(g,pm,pv,pt) })
    }

    fn int_mask_fill(t: IntTensor<MpsGraph>, m: BoolTensor<MpsGraph>, v: Scalar) -> IntTensor<MpsGraph> {
        bridge::run_binary_ctx(&t,&m, |g,pt,pm| unsafe {
            let s = ffi::graph_constant_scalar(g, v.elem::<f64>(), burn_to_mps_dtype(t.dtype));
            ffi::graph_select(g, pm, s, pt)
        })
    }

    fn int_gather(dim: usize, t: IntTensor<MpsGraph>, idx: IntTensor<MpsGraph>) -> IntTensor<MpsGraph> {
        bridge::run_binary_ctx(&t, &idx, |g,a,b| unsafe { ffi::graph_gather(g,a,b,dim,0) })
    }

    fn int_scatter_add(dim: usize, t: IntTensor<MpsGraph>, idx: IntTensor<MpsGraph>, v: IntTensor<MpsGraph>) -> IntTensor<MpsGraph> {
        bridge::run_multi_ctx(&[&t,&idx,&v], t.device, |g,phs| unsafe {
            ffi::graph_scatter_along(g, dim as isize, phs[0], phs[2], phs[1], ffi::MPSGraphScatterMode::ADD)
        })
    }

    fn int_select(t: IntTensor<MpsGraph>, dim: usize, idx: IntTensor<MpsGraph>) -> IntTensor<MpsGraph> { Self::int_gather(dim,t,idx) }
    fn int_select_add(t: IntTensor<MpsGraph>, dim: usize, idx: IntTensor<MpsGraph>, v: IntTensor<MpsGraph>) -> IntTensor<MpsGraph> { Self::int_scatter_add(dim,t,idx,v) }

    int_cmp!(int_equal, EQ); int_cmp_s!(int_equal_elem, EQ);
    int_cmp!(int_greater, GT); int_cmp_s!(int_greater_elem, GT);
    int_cmp!(int_greater_equal, GTE); int_cmp_s!(int_greater_equal_elem, GTE);
    int_cmp!(int_lower, LT); int_cmp_s!(int_lower_elem, LT);
    int_cmp!(int_lower_equal, LTE); int_cmp_s!(int_lower_equal_elem, LTE);

    int_binary!(int_add, ADD); int_scalar!(int_add_scalar, ADD);
    int_binary!(int_sub, SUB); int_scalar!(int_sub_scalar, SUB);
    int_binary!(int_mul, MUL); int_scalar!(int_mul_scalar, MUL);
    int_binary!(int_div, DIV); int_scalar!(int_div_scalar, DIV);
    int_binary!(int_remainder, MOD); int_scalar!(int_remainder_scalar, MOD);

    fn int_matmul(a: IntTensor<MpsGraph>, b: IntTensor<MpsGraph>) -> IntTensor<MpsGraph> {
        let af = Self::int_into_float(a); let bf = Self::int_into_float(b);
        MpsGraph::float_into_int(MpsGraph::float_matmul(af, bf))
    }

    fn int_neg(t: IntTensor<MpsGraph>) -> IntTensor<MpsGraph> {
        bridge::run_unary_ctx(&t, |g,ph| unsafe { ffi::graph_unary(g, "negativeWithTensor:name:", ph) })
    }

    fn int_abs(t: IntTensor<MpsGraph>) -> IntTensor<MpsGraph> {
        bridge::run_unary_ctx(&t, |g,ph| unsafe { ffi::graph_unary(g, "absoluteWithTensor:name:", ph) })
    }

    fn int_swap_dims(t: IntTensor<MpsGraph>, d1: usize, d2: usize) -> IntTensor<MpsGraph> {
        bridge::run_unary_ctx(&t, |g,ph| unsafe { ffi::graph_transpose(g,ph,d1,d2) })
    }

    fn int_permute(t: IntTensor<MpsGraph>, axes: &[usize]) -> IntTensor<MpsGraph> {
        let p = unsafe { ffi::ns_usize_array(axes) };
        bridge::run_unary_ctx(&t, |g,ph| unsafe { ffi::graph_permute(g,ph,p) })
    }

    fn int_flip(t: IntTensor<MpsGraph>, axes: &[usize]) -> IntTensor<MpsGraph> {
        let nd = t.shape.num_dims(); let shape = &t.shape;
        let starts: Vec<isize> = (0..nd).map(|d| if axes.contains(&d) { shape[d] as isize-1 } else { 0 }).collect();
        let ends:   Vec<isize> = (0..nd).map(|d| if axes.contains(&d) { -(shape[d] as isize)-1 } else { shape[d] as isize }).collect();
        let strides: Vec<isize> = (0..nd).map(|d| if axes.contains(&d) { -1 } else { 1 }).collect();
        bridge::run_unary_ctx(&t, |g,ph| unsafe {
            ffi::graph_slice_masked(g,ph, ffi::ns_isize_array(&starts), ffi::ns_isize_array(&ends), ffi::ns_isize_array(&strides), 0,0,0)
        })
    }

    fn int_expand(t: IntTensor<MpsGraph>, shape: Shape) -> IntTensor<MpsGraph> {
        let ns = bridge::shape_to_ns(&shape);
        bridge::run_unary_ctx(&t, |g,ph| unsafe { ffi::graph_broadcast(g,ph,ns) })
    }

    fn int_sum(t: IntTensor<MpsGraph>) -> IntTensor<MpsGraph> {
        let axes: Vec<isize> = (0..t.shape.num_dims() as isize).collect();
        bridge::run_unary_ctx(&t, |g,ph| unsafe { ffi::graph_reduction_sum(g,ph, ffi::ns_isize_array(&axes)) })
    }

    fn int_sum_dim(t: IntTensor<MpsGraph>, dim: usize) -> IntTensor<MpsGraph> {
        bridge::run_unary_ctx(&t, |g,ph| unsafe { ffi::graph_reduction_sum_axis(g,ph,dim as isize) })
    }

    fn int_prod(t: IntTensor<MpsGraph>) -> IntTensor<MpsGraph> {
        let axes: Vec<isize> = (0..t.shape.num_dims() as isize).collect();
        bridge::run_unary_ctx(&t, |g,ph| unsafe { ffi::graph_reduction_prod(g,ph, ffi::ns_isize_array(&axes)) })
    }

    fn int_prod_dim(t: IntTensor<MpsGraph>, dim: usize) -> IntTensor<MpsGraph> {
        bridge::run_unary_ctx(&t, |g,ph| unsafe { ffi::graph_reduction_prod_axis(g,ph,dim as isize) })
    }

    fn int_mean_dim(t: IntTensor<MpsGraph>, dim: usize) -> IntTensor<MpsGraph> {
        let n = t.shape[dim]; let sum = Self::int_sum_dim(t, dim);
        Self::int_div_scalar(sum, Scalar::from(n as i64))
    }

    fn int_cumsum(t: IntTensor<MpsGraph>, d: usize) -> IntTensor<MpsGraph> { bridge::run_unary_ctx(&t, |g,ph| unsafe { ffi::graph_cumsum(g,ph,d as isize) }) }
    fn int_cumprod(t: IntTensor<MpsGraph>, d: usize) -> IntTensor<MpsGraph> { bridge::run_unary_ctx(&t, |g,ph| unsafe { ffi::graph_cumprod(g,ph,d as isize) }) }
    fn int_cummin(t: IntTensor<MpsGraph>, d: usize) -> IntTensor<MpsGraph> { bridge::run_unary_ctx(&t, |g,ph| unsafe { ffi::graph_cummin(g,ph,d as isize) }) }
    fn int_cummax(t: IntTensor<MpsGraph>, d: usize) -> IntTensor<MpsGraph> { bridge::run_unary_ctx(&t, |g,ph| unsafe { ffi::graph_cummax(g,ph,d as isize) }) }

    fn int_argmax(t: IntTensor<MpsGraph>, dim: usize) -> IntTensor<MpsGraph> {
        let f = Self::int_into_float(t); MpsGraph::float_argmax(f, dim)
    }
    fn int_argmin(t: IntTensor<MpsGraph>, dim: usize) -> IntTensor<MpsGraph> {
        let f = Self::int_into_float(t); MpsGraph::float_argmin(f, dim)
    }

    fn int_random(shape: Shape, dist: Distribution, device: &Device<MpsGraph>) -> IntTensor<MpsGraph> {
        let n = shape.num_elements(); let mut buf = vec![0i32; n];
        let mut rng = crate::ops::get_seeded_rng(); use rand::Rng;
        match dist {
            Distribution::Uniform(lo,hi) => buf.iter_mut().for_each(|v| *v = rng.gen_range(lo as i32..hi as i32)),
            _ => buf.iter_mut().for_each(|v| *v = rng.gen_range(-1000..1000)),
        }
        let bytes = unsafe { std::slice::from_raw_parts(buf.as_ptr() as *const u8, n*4) };
        bridge::tensor_from_bytes(bytes, shape, DType::I32, *device)
    }

    fn int_sort(t: IntTensor<MpsGraph>, dim: usize, desc: bool) -> IntTensor<MpsGraph> {
        bridge::run_unary_ctx(&t, |g,ph| unsafe { ffi::graph_sort(g,ph,dim as isize,desc) })
    }

    fn int_argsort(t: IntTensor<MpsGraph>, dim: usize, desc: bool) -> IntTensor<MpsGraph> {
        let mut r = bridge::run_unary_ctx(&t, |g,ph| unsafe { ffi::graph_argsort(g,ph,dim as isize,desc) });
        r.dtype = DType::I32; r
    }

    // ── Bitwise ─────────────────────────────────────────────────────────
    int_binary!(bitwise_and, "bitwiseANDWithPrimaryTensor:secondaryTensor:name:");
    int_scalar!(bitwise_and_scalar, "bitwiseANDWithPrimaryTensor:secondaryTensor:name:");
    int_binary!(bitwise_or, "bitwiseORWithPrimaryTensor:secondaryTensor:name:");
    int_scalar!(bitwise_or_scalar, "bitwiseORWithPrimaryTensor:secondaryTensor:name:");
    int_binary!(bitwise_xor, "bitwiseXORWithPrimaryTensor:secondaryTensor:name:");
    int_scalar!(bitwise_xor_scalar, "bitwiseXORWithPrimaryTensor:secondaryTensor:name:");
    fn bitwise_not(t: IntTensor<MpsGraph>) -> IntTensor<MpsGraph> {
        bridge::run_unary_ctx(&t, |g,ph| unsafe {
            let ones = ffi::graph_constant_scalar(g, -1.0, burn_to_mps_dtype(t.dtype));
            ffi::graph_binary(g, "bitwiseXORWithPrimaryTensor:secondaryTensor:name:", ph, ones)
        })
    }
    int_binary!(bitwise_left_shift, "bitwiseLeftShiftWithPrimaryTensor:secondaryTensor:name:");
    int_scalar!(bitwise_left_shift_scalar, "bitwiseLeftShiftWithPrimaryTensor:secondaryTensor:name:");
    int_binary!(bitwise_right_shift, "bitwiseRightShiftWithPrimaryTensor:secondaryTensor:name:");
    int_scalar!(bitwise_right_shift_scalar, "bitwiseRightShiftWithPrimaryTensor:secondaryTensor:name:");

    fn int_unfold(t: IntTensor<MpsGraph>, dim: usize, size: usize, step: usize) -> IntTensor<MpsGraph> {
        let n = t.shape[dim]; let nw = (n.saturating_sub(size))/step+1;
        let mut wins = Vec::with_capacity(nw);
        for i in 0..nw {
            let st = i*step;
            let slices: Vec<Slice> = (0..t.shape.num_dims()).map(|d| {
                if d==dim { Slice::new(st as isize, Some((st+size) as isize), 1) }
                else      { Slice::new(0, Some(t.shape[d] as isize), 1) }
            }).collect();
            let w = Self::int_slice(t.clone(), &slices);
            let mut dims: Vec<usize> = (0..w.shape.num_dims()).map(|d| w.shape[d]).collect();
            dims[dim]=1; dims.push(size);
            wins.push(Self::int_reshape(w, Shape::from(dims)));
        }
        Self::int_cat(wins, dim)
    }

    fn int_cat(tensors: Vec<IntTensor<MpsGraph>>, dim: usize) -> IntTensor<MpsGraph> {
        if tensors.len()==1 { return tensors.into_iter().next().unwrap(); }
        let refs: Vec<&MpsGraphTensor> = tensors.iter().collect();
        bridge::run_multi_ctx(&refs, tensors[0].device, |g,phs| unsafe { ffi::graph_concat(g, ffi::ns_array(phs), dim as isize) })
    }

    fn int_cast(t: IntTensor<MpsGraph>, dtype: IntDType) -> IntTensor<MpsGraph> {
        let dt: DType = dtype.into(); if t.dtype == dt { return t; }
        let mps = burn_to_mps_dtype(dt);
        let mut r = bridge::run_unary_ctx(&t, |g,ph| unsafe { ffi::graph_cast(g,ph,mps) });
        r.dtype = dt; r
    }
}
