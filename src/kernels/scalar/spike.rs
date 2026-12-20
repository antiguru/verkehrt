//! SPIKE for issue #63, not for merging: a hand-fused shipment rollup kernel, named so a
//! benchmark can call it. It exists to measure whether fusing one filter with several grouped
//! sums is worth a planner rewrite.

use crate::kernels::scalar::construct::i64_arg;
use crate::kernels::scalar::elementwise::arity_error;
use crate::kernels::scalar::reduce::array_arg;
use crate::kernels::{InputSpec, KernelClass, KernelDef, KernelImpl, Registry, WholeBody};
use crate::ops::Op;
use crate::value::{Array, ScalarType, Value, ValueType};

const FIELDS: usize = 6;

/// `shipment_rollup(day, grp, units, cents, disc, tax, limit, n)`: for the rows with
/// `day <= limit`, six wrapping sums per group in `0..n`, flat and group by group: count,
/// units, cents, `cents * (10000 - disc)`, that times `(10000 + tax)`, and disc. The predicate
/// is checked before any arithmetic, and only selected rows need a group id in `0..n`.
pub(crate) struct ShipmentRollup;

impl WholeBody for ShipmentRollup {
    #[inline(always)]
    fn run(args: &[Value]) -> Result<Value, String> {
        let [day, grp, units, cents, disc, tax, limit, n] = args else {
            return Err(arity_error(8, args.len()));
        };
        let col = |v| array_arg(v, ScalarType::I64).map(|a| a.as_slice::<i64>());
        let (day, grp, units) = (col(day)?, col(grp)?, col(units)?);
        let (cents, disc, tax) = (col(cents)?, col(disc)?, col(tax)?);
        let len = day.len();
        if [grp, units, cents, disc, tax]
            .iter()
            .any(|c| c.len() != len)
        {
            return Err("shipment_rollup: columns differ in length".into());
        }
        let limit = i64_arg(limit)?;
        let buckets = i64_arg(n)?;
        let Ok(groups) = usize::try_from(buckets) else {
            return Err(format!("negative bucket count {buckets}"));
        };
        // Reslicing to `len` lets the compiler drop the bounds checks in the loop.
        let (grp, units, cents) = (&grp[..len], &units[..len], &cents[..len]);
        let (disc, tax) = (&disc[..len], &tax[..len]);
        let mut acc = vec![[0i64; FIELDS]; groups];
        for i in 0..len {
            if day[i] <= limit {
                let k = grp[i];
                let Some(a) = usize::try_from(k).ok().and_then(|g| acc.get_mut(g)) else {
                    return Err(format!("bucket key {k} out of range for {buckets} buckets"));
                };
                let net = cents[i].wrapping_mul(10000i64.wrapping_sub(disc[i]));
                a[0] = a[0].wrapping_add(1);
                a[1] = a[1].wrapping_add(units[i]);
                a[2] = a[2].wrapping_add(cents[i]);
                a[3] = a[3].wrapping_add(net);
                a[4] = a[4].wrapping_add(net.wrapping_mul(10000i64.wrapping_add(tax[i])));
                a[5] = a[5].wrapping_add(disc[i]);
            }
        }
        Array::try_build::<i64>(groups * FIELDS, |out| {
            for (o, v) in out.iter_mut().zip(acc.iter().flatten()) {
                *o = *v;
            }
        })
        .map(Value::Array)
    }
}

pub(crate) fn register(reg: &mut Registry) {
    let col = InputSpec::Array(ScalarType::I64);
    let scalar = InputSpec::Scalar(ScalarType::I64);
    reg.add(KernelDef {
        name: "shipment_rollup".into(),
        class: KernelClass::Whole,
        op: Some(Op::ShipmentRollup),
        inputs: vec![
            col.clone(),
            col.clone(),
            col.clone(),
            col.clone(),
            col.clone(),
            col,
            scalar.clone(),
            scalar,
        ],
        output: ValueType::Array(ScalarType::I64),
        // Six columns read per row.
        cost: 6 * 8,
        commutative: false,
        pattern: None,
        total: false,
        impls: KernelImpl::whole::<ShipmentRollup>(),
    });
}
