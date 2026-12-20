//! The kernel registry. It is the source of truth for which primitives exist on which
//! types (an op on a type without a kernel is a type error) and the dispatch table.

use std::collections::HashMap;
use std::sync::Arc;

pub use crate::ops::Isa;
use crate::ops::Op;
use crate::value::{Arg, ArrayBuilder, Scalar, ScalarType, Value, ValueType};

#[cfg(target_arch = "aarch64")]
mod aarch64;
mod arch;
mod auto;
pub mod dispatch;
pub mod features;
pub mod scalar;
mod select_loops;
#[cfg(target_arch = "x86_64")]
mod x86;

pub use dispatch::Dispatch;
pub use features::{Feature, FeatureSet};

#[cfg(test)]
mod tests;

/// An elementwise entry. `out` is the destination rows of the output type as bytes, every
/// `Rows` argument has exactly `out.len() / width` rows, and the caller guarantees that the
/// CPU supports the entry's ISA. The `String` is the runtime error message, the executor
/// adds the span.
///
/// `Rows` windows and `out` are aligned for their element type only, because an array view
/// can start at any row. An entry must not assume 32 or 64 byte alignment. A `Bool` output
/// must be written as 0 or 1, because later kernels read bool bytes as exactly those values.
pub type ElementwiseFn = unsafe fn(args: &[Arg], out: &mut [u8]) -> Result<(), String>;

/// Creates the accumulator of a reduction. The caller guarantees that the CPU supports the
/// entry's ISA.
///
/// The `Rows` windows that the accumulator's `update` receives are aligned for their element
/// type only, as for `ElementwiseFn`. A `Bool` result must be 0 or 1. The arguments of
/// `update` are not checked by the caller, because `Dispatch::reducer` hands the accumulator
/// out for tiles, so an `update` that relies on equal row counts or argument kinds for memory
/// safety must check them itself.
pub type ReducerFn = unsafe fn() -> Box<dyn Reducer>;

/// The row multiple of every `Reducer::update` but the last.
pub const REDUCE_BLOCK: usize = 16;

/// The running state of one reduction.
///
/// Every `update` except the last receives a row count that is a multiple of
/// `REDUCE_BLOCK`, and `finish` follows the last `update`. An empty input means no `update`
/// at all, and `finish` then returns the identity, or the empty-array error for
/// `reduce_min`, `reduce_max`, `argmin`, and `argmax`. Index results (`argmin`, `argmax`) count rows over all updates, so a tile's
/// local index is offset by the rows consumed before it.
pub trait Reducer: Send {
    /// Consumes one tile. `args` may arrive with unchecked kinds and row counts, see
    /// `ReducerFn`.
    fn update(&mut self, args: &[Arg]) -> Result<(), String>;
    fn finish(self: Box<Self>) -> Result<Scalar, String>;
}

/// Creates the state of a scan, which maps an array to an array of the same length where a
/// row may depend on the rows before it. The caller guarantees that the CPU supports the
/// entry's ISA.
///
/// The `Rows` windows that the scanner's `update` receives are aligned for their element type
/// only, as for `ElementwiseFn`, and its arguments are not checked by the caller, as for
/// `ReducerFn`.
pub type ScanFn = unsafe fn() -> Box<dyn Scanner>;

/// The running state of one scan.
///
/// `update` consumes one tile and writes the output rows of exactly that tile to `out`, the
/// bytes of the tile's rows of the output type. The state carries to the next `update`.
/// Tiles may have any length, and the output must not depend on how the rows split into
/// tiles. A `Bool` output must be written as 0 or 1. An empty input means no `update` at all.
pub trait Scanner: Send {
    /// Consumes one tile. `args` may arrive with unchecked kinds and row counts, and `out`
    /// with a row count that differs from the arguments', see `ScanFn`. An `update` that
    /// relies on them for memory safety must check them itself.
    fn update(&mut self, args: &[Arg], out: &mut [u8]) -> Result<(), String>;
}

/// A selection entry. It appends the selected rows of this tile to `out`, and `base` is the
/// tile's first row index in the whole array. The caller guarantees that the CPU supports
/// the entry's ISA.
///
/// Every `Rows` argument has the same number of rows, and the windows are aligned for their
/// element type only, as for `ElementwiseFn`. Rows appended to a `Bool` builder must be
/// exactly 0 or exactly 1. The output is the concatenation of the tiles' appends, so a
/// selection must not depend on how the rows are split into tiles.
pub type SelectionFn =
    unsafe fn(args: &[Arg], base: usize, out: &mut ArrayBuilder) -> Result<(), String>;

/// The portable body of an elementwise kernel. It is a type rather than a function pointer
/// so that each ISA variant can instantiate the same body under its own `#[target_feature]`.
/// `run` has the contract of `ElementwiseFn` and needs no CPU feature.
pub trait ElementwiseBody: 'static {
    fn run(args: &[Arg], out: &mut [u8]) -> Result<(), String>;
}

/// The portable body of a reduction: a `Reducer` that starts from `new`, see `ElementwiseBody`.
pub trait ReductionBody: Reducer + Sized + 'static {
    fn new() -> Self;
}

/// The portable body of a scan: a `Scanner` that starts from `new`, see `ElementwiseBody`.
pub trait ScanBody: Scanner + Sized + 'static {
    fn new() -> Self;
}

/// The portable body of a whole kernel. `run` has the contract of `WholeFn` and needs no CPU
/// feature, see `ElementwiseBody`.
pub trait WholeBody: 'static {
    fn run(args: &[Value]) -> Result<Value, String>;
}

/// The portable body of a selection. `run` has the contract of `SelectionFn` and needs no
/// CPU feature, see `ElementwiseBody`.
pub trait SelectionBody: 'static {
    fn run(args: &[Arg], base: usize, out: &mut ArrayBuilder) -> Result<(), String>;
}

fn scalar_elementwise<B: ElementwiseBody>(args: &[Arg], out: &mut [u8]) -> Result<(), String> {
    B::run(args, out)
}

fn scalar_reducer<R: ReductionBody>() -> Box<dyn Reducer> {
    Box::new(R::new())
}

fn scalar_selection<S: SelectionBody>(
    args: &[Arg],
    base: usize,
    out: &mut ArrayBuilder,
) -> Result<(), String> {
    S::run(args, base, out)
}

fn scalar_scanner<S: ScanBody>() -> Box<dyn Scanner> {
    Box::new(S::new())
}

fn scalar_whole<W: WholeBody>(args: &[Value]) -> Result<Value, String> {
    W::run(args)
}

/// A kernel that sees its whole arguments at once, for class `Whole`. It checks its own
/// arguments. The caller guarantees that the CPU supports the entry's ISA, which a plain
/// function does not need.
pub type WholeFn = unsafe fn(&[Value]) -> Result<Value, String>;

/// Whether the result bits of a reduction entry depend on how its rows split into updates
/// that follow the contract of `Reducer`. The default is `Bound`, so an entry is `Free` only
/// where its registration says so.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Split {
    /// Every split into updates gives the bits of one update, NaN results included.
    Free,
    /// Different splits may give different bits, so only one update over all rows fixes the
    /// result.
    #[default]
    Bound,
}

/// The entry of a kernel variant. The variant of the entry matches `KernelDef::class`.
#[derive(Clone, Copy)]
pub enum KernelImpl {
    Elementwise(ElementwiseFn),
    Reduction(ReducerFn, Split),
    Selection(SelectionFn),
    Scan(ScanFn),
    Whole(WholeFn),
}

impl KernelImpl {
    /// Whether the entry fits a kernel of `class`.
    fn fits(self, class: KernelClass) -> bool {
        matches!(
            (self, class),
            (KernelImpl::Elementwise(_), KernelClass::Elementwise)
                | (KernelImpl::Reduction(..), KernelClass::Reduction)
                | (KernelImpl::Selection(_), KernelClass::Selection)
                | (KernelImpl::Scan(_), KernelClass::Scan)
                | (KernelImpl::Whole(_), KernelClass::Whole)
        )
    }

    /// A table with only the scalar slot set.
    pub fn scalar_only(self) -> KernelTable {
        KernelTable::scalar_only(self)
    }

    /// The scalar entry of an elementwise body.
    pub(crate) fn elementwise_scalar<B: ElementwiseBody>() -> KernelImpl {
        KernelImpl::Elementwise(scalar_elementwise::<B>)
    }

    /// The table of an elementwise body: its scalar entry, and its ISA variants on targets
    /// that compile them.
    pub(crate) fn elementwise<B: ElementwiseBody>() -> KernelTable {
        let mut impls = KernelImpl::elementwise_scalar::<B>().scalar_only();
        arch::add_elementwise::<B>(&mut impls);
        impls
    }

    /// The table of a reduction body, see `elementwise`, whose entries all have `split`.
    pub(crate) fn reduction<R: ReductionBody>(split: Split) -> KernelTable {
        let mut impls = KernelImpl::Reduction(scalar_reducer::<R>, split).scalar_only();
        arch::add_reduction::<R>(&mut impls, split);
        impls
    }

    /// The table of a selection body, see `elementwise`.
    pub(crate) fn selection<S: SelectionBody>() -> KernelTable {
        let mut impls = KernelImpl::Selection(scalar_selection::<S>).scalar_only();
        arch::add_selection::<S>(&mut impls);
        impls
    }

    /// The table of a scan body, see `elementwise`.
    pub(crate) fn scan<S: ScanBody>() -> KernelTable {
        let mut impls = KernelImpl::Scan(scalar_scanner::<S>).scalar_only();
        arch::add_scan::<S>(&mut impls);
        impls
    }

    /// The table of a whole body, see `elementwise`. A whole kernel whose body is a loop over
    /// its arguments gets auto variants this way, and one that only forwards to other kernels
    /// stays `scalar_only`.
    pub(crate) fn whole<W: WholeBody>() -> KernelTable {
        let mut impls = KernelImpl::Whole(scalar_whole::<W>).scalar_only();
        arch::add_whole::<W>(&mut impls);
        impls
    }
}

/// How an ISA variant of a kernel is written.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Backend {
    /// Plain Rust that the compiler vectorizes for the ISA.
    Auto,
    /// Hand-written intrinsics.
    #[default]
    Intrinsics,
}

/// One implementation of a kernel: an instruction set and how it is written.
/// `Isa::Scalar` has only the scalar entry, whatever its backend says.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Variant {
    pub isa: Isa,
    pub backend: Backend,
}

impl Variant {
    /// The number of slots in `KernelDef::impls`.
    pub const COUNT: usize = 7;

    pub const SCALAR: Variant = Variant {
        isa: Isa::Scalar,
        backend: Backend::Auto,
    };

    /// Position in a `KernelDef::impls` table: scalar, then auto and intrinsics for each of
    /// `x86-64-v3`, `x86-64-v4`, and NEON.
    pub fn index(self) -> usize {
        let base = match self.isa {
            Isa::Scalar => return 0,
            Isa::X86_64V3 => 1,
            Isa::X86_64V4 => 3,
            Isa::Neon => 5,
        };
        base + match self.backend {
            Backend::Auto => 0,
            Backend::Intrinsics => 1,
        }
    }
}

impl std::fmt::Display for Variant {
    /// `isa=scalar`, or `isa=x86-64-v3 backend=auto`.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "isa={}", self.isa.name())?;
        if self.isa != Isa::Scalar {
            let backend = match self.backend {
                Backend::Auto => "auto",
                Backend::Intrinsics => "intrinsics",
            };
            write!(f, " backend={backend}")?;
        }
        Ok(())
    }
}

/// The entries of a kernel by variant. Each slot holds an entry and the features it declares
/// beyond the level of its ISA, which only intrinsics entries may declare.
#[derive(Clone, Copy)]
pub struct KernelTable([Option<(KernelImpl, FeatureSet)>; Variant::COUNT]);

impl KernelTable {
    /// A table with only the scalar slot set.
    pub fn scalar_only(imp: KernelImpl) -> KernelTable {
        let mut table = KernelTable([None; Variant::COUNT]);
        table.set(Variant::SCALAR, imp);
        table
    }

    /// The entry of variant `v`, if it has one.
    pub fn get(&self, v: Variant) -> Option<KernelImpl> {
        self.0[v.index()].map(|(imp, _)| imp)
    }

    /// The features that the entry of `v` declares beyond its level, empty for an unset slot.
    pub fn declared(&self, v: Variant) -> FeatureSet {
        self.0[v.index()].map_or(FeatureSet::EMPTY, |(_, declared)| declared)
    }

    /// Sets the entry of `v`, declaring no feature beyond its level.
    pub(crate) fn set(&mut self, v: Variant, imp: KernelImpl) {
        self.set_declared(v, imp, FeatureSet::EMPTY);
    }

    /// Sets the entry of `v`, which needs `declared` beyond the level of `v.isa`.
    pub(crate) fn set_declared(&mut self, v: Variant, imp: KernelImpl, declared: FeatureSet) {
        self.0[v.index()] = Some((imp, declared));
    }

    /// Every entry that is set, in `Variant::index` order.
    pub fn entries(&self) -> impl Iterator<Item = KernelImpl> {
        self.0.into_iter().flatten().map(|(imp, _)| imp)
    }
}

/// The variant of `table` that `Registry::resolve` installs for `isa` and `backend` when the
/// CPU supports `available`: the intrinsics entry when `backend` is `Intrinsics` and
/// `features::runnable` holds for its level and declared features, else the auto entry when
/// `runnable` holds for its level, else `Variant::SCALAR`. It installs nothing.
pub fn select(table: &KernelTable, isa: Isa, backend: Backend, available: FeatureSet) -> Variant {
    // Both backends of the scalar level index the scalar slot, and its variant is
    // `Variant::SCALAR` whatever the backend.
    if isa == Isa::Scalar {
        return Variant::SCALAR;
    }
    let intrinsics = Variant {
        isa,
        backend: Backend::Intrinsics,
    };
    if backend == Backend::Intrinsics
        && table.get(intrinsics).is_some()
        && features::runnable(isa, table.declared(intrinsics), available)
    {
        return intrinsics;
    }
    let auto = Variant {
        isa,
        backend: Backend::Auto,
    };
    // `Registry::add` rejects an auto entry that declares a feature, so this is the level
    // check. Passing the declared set keeps it sound for a table that bypassed `add`.
    if table.get(auto).is_some() && features::runnable(isa, table.declared(auto), available) {
        return auto;
    }
    Variant::SCALAR
}

/// The expression a fused kernel implements, as an egglog pattern over single-op kernel names.
/// The planner later emits `(rewrite <lhs> (<kernel name> <vars...>))` for it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FusedPattern {
    /// Pattern text with `?`-variables. `(Bcast ?c)` marks a scalar broadcast operand.
    pub lhs: String,
    /// The variables in the fused kernel's argument order.
    pub vars: Vec<String>,
}

/// What a kernel accepts for one argument.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum InputSpec {
    Array(ScalarType),
    Scalar(ScalarType),
    /// An array or a scalar of the type. Used for elementwise operands.
    Either(ScalarType),
    Str,
}

impl InputSpec {
    pub fn accepts(self, ty: ValueType) -> bool {
        match (self, ty) {
            (InputSpec::Array(s), ValueType::Array(t)) => s == t,
            (InputSpec::Scalar(s), ValueType::Scalar(t)) => s == t,
            (InputSpec::Either(s), ValueType::Array(t) | ValueType::Scalar(t)) => s == t,
            (InputSpec::Str, ValueType::Str) => true,
            _ => false,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum KernelClass {
    Elementwise,
    Reduction,
    Selection,
    Scan,
    Whole,
}

pub struct KernelDef {
    pub name: String,
    pub class: KernelClass,
    pub op: Option<Op>,
    pub inputs: Vec<InputSpec>,
    pub output: ValueType,
    /// Bytes moved per element, with every operand treated as an array.
    pub cost: u64,
    pub commutative: bool,
    pub pattern: Option<FusedPattern>,
    /// The kernel's entries never fail on arguments the kernel accepts whose arrays have equal
    /// lengths.
    pub total: bool,
    /// The entries by variant. The scalar entry is always set.
    pub impls: KernelTable,
}

impl KernelDef {
    /// Whether the kernel applies to arguments of these types.
    /// Elementwise kernels with an `Either` operand are array kernels, so they need at
    /// least one array argument. All-scalar arguments resolve to the scalar-only kernel.
    pub fn accepts(&self, args: &[ValueType]) -> bool {
        self.inputs.len() == args.len()
            && self
                .inputs
                .iter()
                .zip(args)
                .all(|(spec, ty)| spec.accepts(*ty))
            && (self.class != KernelClass::Elementwise
                || !self
                    .inputs
                    .iter()
                    .any(|s| matches!(s, InputSpec::Either(_)))
                || args.iter().any(|t| matches!(t, ValueType::Array(_))))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct KernelId(pub u32);

/// How lowering applies an op to its operands, see `Registry::lookup_lifted`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Lifted {
    pub kernel: KernelId,
    /// Per operand, whether it is a scalar broadcast to an array.
    pub bcast: Vec<bool>,
}

pub struct Registry {
    /// Identifies this registry by pointer, so that a `Dispatch` can tell which registry it was
    /// resolved from.
    token: Arc<()>,
    defs: Vec<KernelDef>,
    by_name: HashMap<String, KernelId>,
    by_op: HashMap<Op, Vec<KernelId>>,
}

impl Registry {
    /// Builds every kernel. There is no global kernel state, each call returns an independent
    /// registry.
    pub fn new() -> Registry {
        let mut reg = Registry::empty();
        scalar::elementwise::register(&mut reg);
        scalar::reduce::register(&mut reg);
        scalar::select::register(&mut reg);
        scalar::scan::register(&mut reg);
        scalar::index::register(&mut reg);
        scalar::group::register(&mut reg);
        scalar::spike::register(&mut reg);
        scalar::construct::register(&mut reg);
        scalar::fused::register(&mut reg);
        reg
    }

    /// A registry without kernels.
    fn empty() -> Registry {
        Registry {
            token: Arc::new(()),
            defs: Vec::new(),
            by_name: HashMap::new(),
            by_op: HashMap::new(),
        }
    }

    /// Adds a kernel. Panics on a duplicate name, a missing scalar implementation, an entry
    /// that does not match the class, a scalar or auto entry that declares a feature, or a
    /// fused kernel with an `op`, because all are bugs in the kernel tables.
    pub(crate) fn add(&mut self, def: KernelDef) -> KernelId {
        // Planning without fusion drops every kernel with a pattern. That leaves a plan for
        // every term only because no fused kernel is also the single-op kernel of an op.
        assert!(
            def.pattern.is_none() || def.op.is_none(),
            "fused kernel {} must not have an op, fusion off would lose that op's kernel",
            def.name
        );
        assert!(
            def.impls.get(Variant::SCALAR).is_some(),
            "kernel {} lacks a scalar impl",
            def.name
        );
        for imp in def.impls.entries() {
            assert!(
                imp.fits(def.class),
                "kernel {} has an entry that does not fit its class",
                def.name
            );
        }
        for isa in Isa::ALL {
            let auto = Variant {
                isa,
                backend: Backend::Auto,
            };
            assert_eq!(
                def.impls.declared(auto),
                FeatureSet::EMPTY,
                "kernel {} has a scalar or auto entry that declares features",
                def.name
            );
        }
        let id = KernelId(u32::try_from(self.defs.len()).expect("kernel count fits in u32"));
        let previous = self.by_name.insert(def.name.clone(), id);
        assert!(previous.is_none(), "duplicate kernel name {}", def.name);
        if let Some(op) = def.op {
            self.by_op.entry(op).or_default().push(id);
        }
        self.defs.push(def);
        id
    }

    /// Resolves an op on argument types to a kernel. Elementwise ops with an array
    /// argument resolve to the array kernel and all-scalar arguments to the `_s` kernel.
    /// Every other op resolves by exact argument types.
    pub fn lookup(&self, op: Op, args: &[ValueType]) -> Option<KernelId> {
        self.by_op
            .get(&op)?
            .iter()
            .copied()
            .find(|id| self.get(*id).accepts(args))
    }

    /// Resolves `op` on operands of types `args` the way lowering builds the operation. With
    /// no array operand this is `lookup`. With one, the kernel that `lookup` finds on `args`
    /// decides which scalars are broadcast: those at its `Either` positions, while a scalar at
    /// a `Scalar` position stays. When no kernel accepts `args`, every scalar is broadcast,
    /// unless `op` has a kernel with a `Scalar` input. The kernel is then looked up on the
    /// broadcast types. On failure, returns the operand types that the error reports.
    pub fn lookup_lifted(&self, op: Op, args: &[ValueType]) -> Result<Lifted, Vec<ValueType>> {
        if !args.iter().any(|t| matches!(t, ValueType::Array(_))) {
            return match self.lookup(op, args) {
                Some(kernel) => Ok(Lifted {
                    kernel,
                    bcast: vec![false; args.len()],
                }),
                None => Err(args.to_vec()),
            };
        }
        let bcast: Vec<bool> = match self.lookup(op, args) {
            Some(id) => self
                .get(id)
                .inputs
                .iter()
                .zip(args)
                .map(|(spec, t)| {
                    matches!(spec, InputSpec::Either(_)) && matches!(t, ValueType::Scalar(_))
                })
                .collect(),
            // Broadcasting would hide the operand types the user wrote, so the error
            // reports them as given. `lookup` on `args` already failed, so no second
            // lookup is needed.
            None if self.has_scalar_input(op) => return Err(args.to_vec()),
            None => args
                .iter()
                .map(|t| matches!(t, ValueType::Scalar(_)))
                .collect(),
        };
        let tys: Vec<ValueType> = args
            .iter()
            .zip(&bcast)
            .map(|(t, b)| match (t, b) {
                (ValueType::Scalar(s), true) => ValueType::Array(*s),
                _ => *t,
            })
            .collect();
        match self.lookup(op, &tys) {
            Some(kernel) => Ok(Lifted { kernel, bcast }),
            None => Err(tys),
        }
    }

    /// Whether some kernel of `op` takes a scalar that must stay a scalar.
    pub fn has_scalar_input(&self, op: Op) -> bool {
        self.by_op.get(&op).is_some_and(|ids| {
            ids.iter().any(|id| {
                self.get(*id)
                    .inputs
                    .iter()
                    .any(|s| matches!(s, InputSpec::Scalar(_)))
            })
        })
    }

    pub fn get(&self, id: KernelId) -> &KernelDef {
        &self.defs[usize::try_from(id.0).expect("u32 fits in usize")]
    }

    pub fn by_name(&self, name: &str) -> Option<KernelId> {
        self.by_name.get(name).copied()
    }

    pub fn iter(&self) -> impl Iterator<Item = (KernelId, &KernelDef)> {
        self.defs.iter().enumerate().map(|(i, d)| {
            (
                KernelId(u32::try_from(i).expect("kernel count fits in u32")),
                d,
            )
        })
    }

    /// Picks one entry per kernel for `isa` and `backend` with `select` and records the
    /// variant picked. The available features are what `FeatureSet::detect` reports minus
    /// `disable`, so an entry is installed only when `features::runnable` holds for it on this
    /// CPU. Feature detection runs once here.
    pub fn resolve(&self, isa: Isa, backend: Backend, disable: FeatureSet) -> Dispatch {
        let available = FeatureSet::detect().minus(disable);
        let entries = self
            .defs
            .iter()
            .map(|def| {
                let variant = select(&def.impls, isa, backend, available);
                let imp = def.impls.get(variant).expect("select picks a set slot");
                (imp, variant)
            })
            .collect();
        Dispatch::new(Arc::clone(&self.token), entries)
    }
}

impl Default for Registry {
    fn default() -> Registry {
        Registry::new()
    }
}
