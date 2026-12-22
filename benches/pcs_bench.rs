use criterion::{BatchSize, BenchmarkId, Criterion, black_box, criterion_group, criterion_main};
use rand::{RngCore, SeedableRng};
use rand_chacha::ChaCha20Rng;
use sift_code::field::{F, GOLDILOCKS_P, K};
use sift_code::hash::{Blake3Backend, HashBackend, Sha3Backend};
use sift_code::merkle::MerkleTree;
use sift_code::ntt::{encode_table_f, encode_table_k};
use sift_code::pcs::{commit, open, verify_bytes};
use sift_code::plan::{CORE_CONFIGS, find_config_spec, load_all_plans, select_plan};
use sift_code::poly::mle_f;
use std::path::PathBuf;
use std::time::Duration;

fn plans_json_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("repro/data/plans.json")
}

fn rand_f(rng: &mut ChaCha20Rng) -> F {
    loop {
        let v = rng.next_u64();
        if v < GOLDILOCKS_P {
            return F::new_canonical(v).unwrap();
        }
    }
}

fn rand_k(rng: &mut ChaCha20Rng) -> K {
    K::new(rand_f(rng), rand_f(rng))
}

fn bench_primitives(c: &mut Criterion) {
    let mut group = c.benchmark_group("primitives");
    let a = F::from_u64(0x1234_5678_9abc_def1);
    let b = F::from_u64(0xfedc_ba98_7654_3211);
    let ka = K::new(a, b);
    let kb = K::new(b, a + F::ONE);
    let node80 = [0x5au8; 80];
    let leaf144 = [0xa5u8; 144];

    group.bench_function("goldilocks_f_mul", |bencher| {
        bencher.iter(|| black_box(a) * black_box(b))
    });
    group.bench_function("goldilocks_k_mul", |bencher| {
        bencher.iter(|| black_box(ka) * black_box(kb))
    });
    group.bench_function("goldilocks_k_square", |bencher| {
        bencher.iter(|| black_box(ka).square())
    });
    group.bench_function("sha3_256_internal_80b", |bencher| {
        bencher.iter(|| Sha3Backend::hash_bytes(black_box(&node80)))
    });
    group.bench_function("sha3_256_leaf_144b", |bencher| {
        bencher.iter(|| Sha3Backend::hash_bytes(black_box(&leaf144)))
    });
    group.bench_function("blake3_internal_80b", |bencher| {
        bencher.iter(|| Blake3Backend::hash_bytes(black_box(&node80)))
    });
    group.bench_function("blake3_leaf_144b", |bencher| {
        bencher.iter(|| Blake3Backend::hash_bytes(black_box(&leaf144)))
    });
    group.finish();
}

fn bench_ntt_and_merkle(c: &mut Criterion) {
    let pool32 = rayon::ThreadPoolBuilder::new()
        .num_threads(32)
        .build()
        .unwrap();
    let mut group = c.benchmark_group("ntt_and_merkle_32t");
    group.sample_size(10);
    group.measurement_time(Duration::from_secs(5));

    let mut rng = ChaCha20Rng::seed_from_u64(0x5555);
    let msg_f: Vec<F> = (0..(1usize << 16)).map(|_| rand_f(&mut rng)).collect();
    let msg_k: Vec<K> = (0..(1usize << 16)).map(|_| rand_k(&mut rng)).collect();
    let table_f = pool32.install(|| encode_table_f(&msg_f, 4, 1));

    group.bench_function("encode_table_f_d16_b4_r1", |bencher| {
        bencher.iter(|| pool32.install(|| encode_table_f(black_box(&msg_f), 4, 1)))
    });
    group.bench_function("encode_table_k_d16_b4_r4", |bencher| {
        bencher.iter(|| pool32.install(|| encode_table_k(black_box(&msg_k), 4, 4)))
    });
    group.bench_function("merkle_build_f_n8192_w16_sha3", |bencher| {
        bencher.iter(|| {
            pool32.install(|| {
                MerkleTree::<Sha3Backend>::build_f(0, [1u8; 8], black_box(&table_f), 16)
            })
        })
    });
    group.bench_function("merkle_build_f_n8192_w16_blake3", |bencher| {
        bencher.iter(|| {
            pool32.install(|| {
                MerkleTree::<Blake3Backend>::build_f(0, [1u8; 8], black_box(&table_f), 16)
            })
        })
    });
    group.finish();
}

fn bench_e2e_m20(c: &mut Criterion) {
    let plans = load_all_plans(plans_json_path()).unwrap();
    let spec = find_config_spec("m20_r2_s1_local").unwrap();
    let plan = select_plan(&plans, spec).unwrap();
    let pool32 = rayon::ThreadPoolBuilder::new()
        .num_threads(32)
        .build()
        .unwrap();

    let mut rng = ChaCha20Rng::seed_from_u64(0x20_c0de);
    let msg: Vec<F> = (0..(1usize << plan.d)).map(|_| rand_f(&mut rng)).collect();
    let z: Vec<K> = (0..plan.d).map(|_| rand_k(&mut rng)).collect();
    let y = mle_f(&msg, &z);

    let (cm, st, _) = pool32.install(|| commit::<Sha3Backend>(&plan, msg.clone()).unwrap());
    let cm_bytes = cm.to_bytes();
    let (_, proof_bytes, _) = pool32.install(|| open::<Sha3Backend>(&cm, &st, &z, y).unwrap());

    let mut group = c.benchmark_group("e2e_m20_r2_s1_local_sha3");
    group.sample_size(10);
    group.measurement_time(Duration::from_secs(6));

    group.bench_function("commit_32t", |bencher| {
        bencher.iter_batched(
            || msg.clone(),
            |msg_copy| pool32.install(|| commit::<Sha3Backend>(&plan, msg_copy).unwrap()),
            BatchSize::PerIteration,
        )
    });
    group.bench_function("open_32t", |bencher| {
        bencher.iter(|| {
            pool32.install(|| open::<Sha3Backend>(&cm, &st, black_box(&z), black_box(y)).unwrap())
        })
    });
    group.bench_function("verify_1t", |bencher| {
        bencher.iter(|| {
            verify_bytes::<Sha3Backend>(
                &plan,
                black_box(&cm_bytes),
                black_box(&z),
                black_box(y),
                black_box(&proof_bytes),
                false,
            )
            .unwrap()
        })
    });
    group.bench_function("verify_32t", |bencher| {
        bencher.iter(|| {
            pool32.install(|| {
                verify_bytes::<Sha3Backend>(
                    &plan,
                    black_box(&cm_bytes),
                    black_box(&z),
                    black_box(y),
                    black_box(&proof_bytes),
                    true,
                )
                .unwrap()
            })
        })
    });
    group.finish();
}

fn bench_verify_m24_core(c: &mut Criterion) {
    let plans = load_all_plans(plans_json_path()).unwrap();
    let pool32 = rayon::ThreadPoolBuilder::new()
        .num_threads(32)
        .build()
        .unwrap();

    let mut group = c.benchmark_group("verify_m24_core_sha3");
    group.sample_size(15);
    group.measurement_time(Duration::from_secs(5));

    for (idx, spec) in CORE_CONFIGS.iter().enumerate() {
        let plan = select_plan(&plans, spec).unwrap();
        let mut rng = ChaCha20Rng::seed_from_u64(0x2400 + idx as u64);
        let msg: Vec<F> = (0..(1usize << plan.d)).map(|_| rand_f(&mut rng)).collect();
        let z: Vec<K> = (0..plan.d).map(|_| rand_k(&mut rng)).collect();
        let y = pool32.install(|| mle_f(&msg, &z));

        let (cm, st, _) = pool32.install(|| commit::<Sha3Backend>(&plan, msg).unwrap());
        let cm_bytes = cm.to_bytes();
        let (_, proof_bytes, _) = pool32.install(|| open::<Sha3Backend>(&cm, &st, &z, y).unwrap());
        // Release large ProverState immediately before running Criterion loops!
        drop(st);

        group.bench_with_input(
            BenchmarkId::new("verify_1t", spec.name),
            spec.name,
            |bencher, _| {
                bencher.iter(|| {
                    verify_bytes::<Sha3Backend>(
                        &plan,
                        black_box(&cm_bytes),
                        black_box(&z),
                        black_box(y),
                        black_box(&proof_bytes),
                        false,
                    )
                    .unwrap()
                })
            },
        );
        group.bench_with_input(
            BenchmarkId::new("verify_32t", spec.name),
            spec.name,
            |bencher, _| {
                bencher.iter(|| {
                    pool32.install(|| {
                        verify_bytes::<Sha3Backend>(
                            &plan,
                            black_box(&cm_bytes),
                            black_box(&z),
                            black_box(y),
                            black_box(&proof_bytes),
                            true,
                        )
                        .unwrap()
                    })
                })
            },
        );
    }
    group.finish();
}

criterion_group!(
    benches,
    bench_primitives,
    bench_ntt_and_merkle,
    bench_e2e_m20,
    bench_verify_m24_core
);
criterion_main!(benches);
