//! The shipment rollup of issue #63: one filter, six grouped sums, over loaded `i64` columns.
//!
//! The fixture ports `generate-shipments.rex` from correxxt at `f2774fae` row for row, with
//! (flag, state) encoded as a dense group id, AF=0, AO=1, NF=2, NO=3, RF=4, RO=5. Each variant
//! returns the same 36 `i64` values, six fields for each of the six groups: count, units,
//! cents, discounted cents, charged cents, and discount sum. A naive loop that follows
//! `shipments.sql` checks every variant before timing starts.
//!
//! The variants are a fused scalar Rust loop over the columns and two prepared Verkehrt plans:
//! `compact` compresses the selected rows and then reduces into six buckets, and `discard`
//! sends rejected rows to a seventh bucket and slices it off. Timing covers execution and
//! result materialization, not fixture generation or preparation.
//!
//! The harness alternates variants within each block, rotating the order, because the
//! benchmark host's clock drifts between runs. It reports each variant's median block time and
//! the median and range of the per-block ratio to the scalar loop. The ranges are paired
//! ratios, not confidence intervals. `VERKEHRT_SHIPMENT_BLOCKS` (11) sets the block count, and
//! `VERKEHRT_SHIPMENT_ISA` (`x86-64-v4`, `x86-64-v3`, `neon`, or `scalar`) the instruction set
//! of the prepared plans, by default the best one this CPU has.

use std::hint::black_box;
use std::io::sink;
use std::time::Instant;

use verkehrt::kernels::{Backend, Isa};
use verkehrt::value::{Array, Value};
use verkehrt::{Interpreter, Options};

/// The predicate `day <= DAY_LIMIT` selects the rows of the rollup.
const DAY_LIMIT: i64 = 270;
const GROUPS: usize = 6;
const FIELDS: usize = 6;
/// The result width, six fields per group.
const OUT: usize = GROUPS * FIELDS;

/// The six input columns, row aligned.
struct Columns {
    day: Vec<i64>,
    group: Vec<i64>,
    units: Vec<i64>,
    cents: Vec<i64>,
    disc: Vec<i64>,
    tax: Vec<i64>,
}

/// The rows of `generate-shipments.rex`. Rexx `//` is the remainder and `%` the integer
/// quotient, both of non-negative operands here.
fn generate(rows: i64) -> Columns {
    let mut c = Columns {
        day: Vec::new(),
        group: Vec::new(),
        units: Vec::new(),
        cents: Vec::new(),
        disc: Vec::new(),
        tax: Vec::new(),
    };
    for i in 0..rows {
        c.day.push((i * 17) % 365 + 1);
        // flag is A, N, R for `i % 3` and state is F, O for `(i / 3) % 2`.
        c.group.push((i % 3) * 2 + (i / 3) % 2);
        c.units.push(1 + (i * 41) % 50);
        c.cents.push(100 + (i * 7919) % 99001);
        c.disc.push((i * 37) % 1001);
        c.tax.push((i * 67) % 801);
    }
    c
}

/// `shipments.sql` written as plainly as possible, with checked arithmetic so that an
/// overflow fails instead of producing a wrapped reference.
fn reference(c: &Columns) -> Vec<i64> {
    let mut out = vec![0i64; OUT];
    for i in 0..c.day.len() {
        if c.day[i] > DAY_LIMIT {
            continue;
        }
        let g = usize::try_from(c.group[i]).unwrap() * FIELDS;
        let net = c.cents[i].checked_mul(10000 - c.disc[i]).unwrap();
        let charge = net.checked_mul(10000 + c.tax[i]).unwrap();
        for (f, v) in [1, c.units[i], c.cents[i], net, charge, c.disc[i]]
            .into_iter()
            .enumerate()
        {
            out[g + f] = out[g + f].checked_add(v).unwrap();
        }
    }
    out
}

/// The fused scalar loop: one pass over the columns, the predicate checked before any price
/// arithmetic, and all six fields updated together. It wraps like the Verkehrt kernels.
fn scalar_soa(c: &Columns) -> Vec<i64> {
    let mut acc = [[0i64; FIELDS]; GROUPS];
    let n = c.day.len();
    let (day, group) = (&c.day[..n], &c.group[..n]);
    let (units, cents, disc, tax) = (&c.units[..n], &c.cents[..n], &c.disc[..n], &c.tax[..n]);
    for i in 0..n {
        if day[i] <= DAY_LIMIT {
            let a = &mut acc[usize::try_from(group[i]).unwrap_or(0).min(GROUPS - 1)];
            let net = cents[i].wrapping_mul(10000 - disc[i]);
            a[0] = a[0].wrapping_add(1);
            a[1] = a[1].wrapping_add(units[i]);
            a[2] = a[2].wrapping_add(cents[i]);
            a[3] = a[3].wrapping_add(net);
            a[4] = a[4].wrapping_add(net.wrapping_mul(10000 + tax[i]));
            a[5] = a[5].wrapping_add(disc[i]);
        }
    }
    acc.into_iter().flatten().collect()
}

const INPUTS: &str = "\
input day: i64[];
input grp: i64[];
input units: i64[];
input cents: i64[];
input disc: i64[];
input tax: i64[];
";

/// Compress the group ids and the four measures, then reduce the selected rows.
const COMPACT: &str = "\
let m = day <= 270;
let g = compress(grp, m);
let c = compress(cents, m);
let d = compress(disc, m);
let net = c * (10000 - d);
export f_count = histogram(g, 6);
export f_units = reduce_into(g, compress(units, m), 6, add);
export f_cents = reduce_into(g, c, 6, add);
export f_net = reduce_into(g, net, 6, add);
export f_charge = reduce_into(g, net * (10000 + compress(tax, m)), 6, add);
export f_disc = reduce_into(g, d, 6, add);
";

/// Send rejected rows to a seventh bucket and slice it off. The seventh bucket's sums fit
/// `i64` on this fixture but need not on other data, so this is a control, not a rewrite.
const DISCARD: &str = "\
let k = zip_map(day, grp, |d, g| if d <= 270 { g } else { 6 });
let net = cents * (10000 - disc);
export f_count = slice(histogram(k, 7), 0, 6);
export f_units = slice(reduce_into(k, units, 7, add), 0, 6);
export f_cents = slice(reduce_into(k, cents, 7, add), 0, 6);
export f_net = slice(reduce_into(k, net, 7, add), 0, 6);
export f_charge = slice(reduce_into(k, net * (10000 + tax), 7, add), 0, 6);
export f_disc = slice(reduce_into(k, disc, 7, add), 0, 6);
";

/// SPIKE for #63: the scratch fused kernel, one export holding the 36 values.
const FUSED: &str = "\
export flat = shipment_rollup(day, grp, units, cents, disc, tax, 270, 6);
";

/// A prepared plan with its inputs bound.
struct Plan {
    interp: Interpreter,
    prepared: verkehrt::Prepared,
    inputs: Vec<(&'static str, Value)>,
}

impl Plan {
    fn new(isa: Isa, body: &str, c: &Columns) -> Plan {
        let opts = Options {
            isa: Some(isa),
            backend: Backend::Intrinsics,
            ..Options::default()
        };
        let interp = Interpreter::new(opts).unwrap();
        let src = format!("{INPUTS}{body}");
        let prepared = interp.prepare(&src).unwrap();
        let col = |v: &Vec<i64>| Value::Array(Array::from_vec(v.clone()));
        let inputs = vec![
            ("day", col(&c.day)),
            ("grp", col(&c.group)),
            ("units", col(&c.units)),
            ("cents", col(&c.cents)),
            ("disc", col(&c.disc)),
            ("tax", col(&c.tax)),
        ];
        if std::env::var_os("VERKEHRT_SHIPMENT_TRACE").is_some() {
            // An untimed run with its own interpreter, so the timed one keeps tracing off.
            let traced = Interpreter::new(Options {
                show_plan: true,
                trace: true,
                ..opts
            })
            .unwrap();
            let mut err = std::io::stderr();
            let p = traced.prepare_to(&src, &mut err).unwrap();
            p.execute(&traced, &inputs, &mut err).unwrap();
        }
        Plan {
            interp,
            prepared,
            inputs,
        }
    }

    /// The exports, field by field, regrouped into the 36 values group by group.
    fn run(&self) -> Vec<i64> {
        let fields = self
            .prepared
            .execute(&self.interp, &self.inputs, &mut sink())
            .unwrap();
        if let [(_, Value::Array(a))] = &fields[..] {
            return a.as_slice::<i64>().to_vec();
        }
        let mut out = vec![0i64; OUT];
        for (f, (_, v)) in fields.iter().enumerate() {
            let Value::Array(a) = v else {
                panic!("expected an array, got {v}")
            };
            for (g, &x) in a.as_slice::<i64>().iter().enumerate() {
                out[g * FIELDS + f] = x;
            }
        }
        out
    }
}

/// The plans' instruction set: `VERKEHRT_SHIPMENT_ISA`, or the best one this CPU has.
fn isa_from_env() -> Isa {
    let Ok(name) = std::env::var("VERKEHRT_SHIPMENT_ISA") else {
        return Isa::detect();
    };
    let isa = match name.as_str() {
        "scalar" => Isa::Scalar,
        "x86-64-v3" => Isa::X86_64V3,
        "x86-64-v4" => Isa::X86_64V4,
        "neon" => Isa::Neon,
        other => panic!("VERKEHRT_SHIPMENT_ISA: unknown instruction set {other}"),
    };
    assert!(isa.is_available(), "{name} is not available on this CPU");
    isa
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(f64::total_cmp);
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        (v[n / 2 - 1] + v[n / 2]) / 2.0
    }
}

fn bench_rows(rows: i64, reps: usize, blocks: usize, isa: Isa) {
    let c = generate(rows);
    let want = reference(&c);
    let selected: i64 = (0..GROUPS).map(|g| want[g * FIELDS]).sum();
    let compact = Plan::new(isa, COMPACT, &c);
    let discard = Plan::new(isa, DISCARD, &c);
    let fused = Plan::new(isa, FUSED, &c);
    let variants: Vec<(&str, Box<dyn Fn() -> Vec<i64> + '_>)> = vec![
        ("scalar-soa", Box::new(|| scalar_soa(&c))),
        ("compact", Box::new(|| compact.run())),
        ("discard", Box::new(|| discard.run())),
        ("fused", Box::new(|| fused.run())),
    ];
    for (name, f) in &variants {
        assert_eq!(
            f(),
            want,
            "{name} at {rows} rows disagrees with the reference"
        );
    }
    // `times[v][b]` is the mean time of one execution of variant `v` in block `b`.
    let mut times = vec![Vec::with_capacity(blocks); variants.len()];
    for b in 0..blocks {
        for k in 0..variants.len() {
            let v = (b + k) % variants.len();
            let start = Instant::now();
            for _ in 0..reps {
                black_box(variants[v].1());
            }
            times[v].push(start.elapsed().as_secs_f64() / reps as f64);
        }
    }
    println!("shipment rows={rows} selected={selected} isa={isa:?} blocks={blocks} reps={reps}");
    for (v, (name, _)) in variants.iter().enumerate() {
        let mut ratios: Vec<f64> = (0..blocks).map(|b| times[v][b] / times[0][b]).collect();
        let lo = ratios.iter().copied().fold(f64::INFINITY, f64::min);
        let hi = ratios.iter().copied().fold(0.0, f64::max);
        let mut t = times[v].clone();
        println!(
            "  {name:<12} median={:>9.3} ms  vs scalar-soa median={:.2}x range={lo:.2}..{hi:.2}x",
            median(&mut t) * 1e3,
            median(&mut ratios),
        );
    }
    let mut paired: Vec<f64> = (0..blocks).map(|b| times[2][b] / times[1][b]).collect();
    let lo = paired.iter().copied().fold(f64::INFINITY, f64::min);
    let hi = paired.iter().copied().fold(0.0, f64::max);
    println!(
        "  discard/compact median={:.3}x range={lo:.3}..{hi:.3}x",
        median(&mut paired)
    );
}

fn main() {
    // `cargo bench` passes `--bench`, and a filter argument selects nothing here.
    let blocks = std::env::var("VERKEHRT_SHIPMENT_BLOCKS").map_or(11, |v| {
        v.parse()
            .unwrap_or_else(|_| panic!("VERKEHRT_SHIPMENT_BLOCKS: not a number"))
    });
    let isa = isa_from_env();
    bench_rows(150_000, 22, blocks, isa);
    bench_rows(1_000_000, 8, blocks, isa);
}
