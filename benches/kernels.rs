//! Core Sift kernel micro-benchmarks (field arithmetic, RS NTT & streaming Merkle build,
//! Merkle trees, and multilinear/sumcheck folding).
//!
//! For end-to-end PCS timings, use the CLI binary: `cargo run --release -- -d 20 -r 1`.

use criterion::{Criterion, black_box, criterion_group, criterion_main};
use sift::algebra::field::{F, K2, K3, dot_ext_base, dot_ext_ext};
use sift::algebra::ntt::{
    encode_and_build_merkle_k, encode_table_f, encode_table_k, eval_columns_k,
};
use sift::algebra::poly::{eq_table, fold_f_to_k, mle_multi_f, sumcheck_quad_f};
use sift::hash::{Blake3Backend, Sha3Backend};
use sift::merkle::MerkleTree;
use std::time::Duration;

#[inline]
fn det_f(i: u64, salt: u64) -> F {
    F::new(i.wrapping_mul(0x9e37_79b9_7f4a_7c15).wrapping_add(salt))
}

#[inline]
fn det_k2(i: u64) -> K2 {
    K2::new([det_f(i, 1), det_f(i, 2)])
}

#[inline]
fn det_k3(i: u64) -> K3 {
    K3::new([det_f(i, 1), det_f(i, 2), det_f(i, 3)])
}

fn bench_field(c: &mut Criterion) {
    let mut group = c.benchmark_group("field");
    let a = det_f(1, 0x11);
    let b = det_f(2, 0x22);
    let k2a = det_k2(1);
    let k2b = det_k2(2);
    let k3a = det_k3(1);
    let k3b = det_k3(2);
    let base_vec: Vec<F> = (0..256).map(|i| det_f(i, 7)).collect();
    let k3_vec_a: Vec<K3> = (0..256).map(det_k3).collect();
    let k3_vec_b: Vec<K3> = (0..256).map(|i| det_k3(i + 256)).collect();

    group.bench_function("f_mul", |bencher| {
        bencher.iter(|| black_box(a) * black_box(b));
    });
    group.bench_function("k2_mul", |bencher| {
        bencher.iter(|| black_box(k2a) * black_box(k2b));
    });
    group.bench_function("k3_mul", |bencher| {
        bencher.iter(|| black_box(k3a) * black_box(k3b));
    });
    group.bench_function("k3_dot_base_256", |bencher| {
        bencher.iter(|| dot_ext_base(black_box(&k3_vec_a), black_box(&base_vec)));
    });
    group.bench_function("k3_dot_ext_256", |bencher| {
        bencher.iter(|| dot_ext_ext(black_box(&k3_vec_a), black_box(&k3_vec_b)));
    });
    group.finish();
}

fn bench_rs_and_merkle(c: &mut Criterion) {
    let mut group = c.benchmark_group("rs_and_merkle");
    group.sample_size(10);
    group.measurement_time(Duration::from_secs(4));

    let msg_f: Vec<F> = (0..(1u64 << 16)).map(|i| det_f(i, 3)).collect();
    let msg_k3: Vec<K3> = (0..(1u64 << 14)).map(det_k3).collect();
    let table_f = encode_table_f(&msg_f, 4, 1);
    let cols: Vec<usize> = (0..32).map(|i| i * 37).collect();

    group.bench_function("encode_table_f_d16_b4_r1", |bencher| {
        bencher.iter(|| encode_table_f(black_box(&msg_f), 4, 1));
    });
    group.bench_function("encode_table_k3_d14_b4_r4", |bencher| {
        bencher.iter(|| encode_table_k(black_box(&msg_k3), 4, 4));
    });
    group.bench_function("fused_encode_merkle_k3_d14_b4_r4_blake3", |bencher| {
        bencher.iter(|| {
            encode_and_build_merkle_k::<Blake3Backend, K3>(
                0,
                [1u8; 8],
                black_box(&msg_k3),
                4,
                4,
                None,
            )
        });
    });
    group.bench_function("eval_columns_k3_d14_b4_r4_32cols", |bencher| {
        bencher.iter(|| eval_columns_k(black_box(&msg_k3), 4, 4, black_box(&cols)));
    });
    group.bench_function("merkle_build_f_n8192_w16_blake3", |bencher| {
        bencher.iter(|| MerkleTree::<Blake3Backend>::build_f(0, [1u8; 8], black_box(&table_f), 16));
    });
    group.bench_function("merkle_build_f_n8192_w16_sha3", |bencher| {
        bencher.iter(|| MerkleTree::<Sha3Backend>::build_f(0, [1u8; 8], black_box(&table_f), 16));
    });
    group.finish();
}

fn bench_sumcheck_and_mle(c: &mut Criterion) {
    let mut group = c.benchmark_group("sumcheck_and_mle");
    group.sample_size(15);
    group.measurement_time(Duration::from_secs(4));

    let d = 16usize;
    let msg: Vec<F> = (0..(1u64 << d)).map(|i| det_f(i, 9)).collect();
    let points: Vec<Vec<K2>> = (0..16)
        .map(|p| (0..d).map(|i| det_k2((p * d + i) as u64)).collect())
        .collect();
    let w = eq_table(&points[0]);
    let beta = det_k2(999);

    group.bench_function("mle_multi_f_d16_16pts_k2", |bencher| {
        bencher.iter(|| mle_multi_f(black_box(&msg), black_box(&points)));
    });
    group.bench_function("sumcheck_quad_f_d16_k2", |bencher| {
        bencher.iter(|| sumcheck_quad_f(black_box(&msg), black_box(&w)));
    });
    group.bench_function("fold_f_to_k2_d16", |bencher| {
        bencher.iter(|| fold_f_to_k(black_box(&msg), black_box(beta)));
    });
    group.finish();
}

criterion_group!(
    benches,
    bench_field,
    bench_rs_and_merkle,
    bench_sumcheck_and_mle
);
criterion_main!(benches);
