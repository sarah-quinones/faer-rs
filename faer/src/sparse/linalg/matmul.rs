use crate::assert;
use crate::internal_prelude_sp::*;
use core::cell::UnsafeCell;

/// info about the matrix multiplication operation to help split the workload
/// between multiple threads
pub struct SparseMatMulInfo {
	flops_prefix_sum: alloc::vec::Vec<f64>,
}
/// performs a symbolic matrix multiplication of a sparse matrix `lhs` by a
/// sparse matrix `rhs`, and returns the result.
///
/// # note
/// allows unsorted matrices, and produces a sorted output.
#[track_caller]
pub fn sparse_sparse_matmul_symbolic<I: Index>(
	lhs: SymbolicSparseColMatRef<'_, I>,
	rhs: SymbolicSparseColMatRef<'_, I>,
) -> Result<(SymbolicSparseColMat<I>, SparseMatMulInfo), FaerError> {
	assert!(lhs.ncols() == rhs.nrows());
	let m = lhs.nrows();
	let n = rhs.ncols();
	let mut col_ptr = try_zeroed::<I>(n + 1)?;
	let mut row_idx = alloc::vec::Vec::new();
	let mut work = try_collect(repeat_n!(I::truncate(usize::MAX), m))?;
	let mut info = try_zeroed::<f64>(n + 1)?;
	for j in 0..n {
		let mut count = 0usize;
		let mut flops = 0.0f64;
		for k in rhs.row_idx_of_col(j) {
			for i in lhs.row_idx_of_col(k) {
				if work[i] != I::truncate(j) {
					row_idx
						.try_reserve(1)
						.ok()
						.ok_or(FaerError::OutOfMemory)?;
					row_idx.push(I::truncate(i));
					work[i] = I::truncate(j);
					count += 1;
				}
			}
			flops += lhs.row_idx_of_col_raw(k).len() as f64;
		}
		info[j + 1] = info[j] + flops;
		col_ptr[j + 1] = col_ptr[j] + I::truncate(count);
		if col_ptr[j + 1] > I::from_signed(I::Signed::MAX) {
			return Err(FaerError::IndexOverflow);
		}
		row_idx[col_ptr[j].zx()..col_ptr[j + 1].zx()].sort_unstable();
	}
	unsafe {
		Ok((
			SymbolicSparseColMat::new_unchecked(m, n, col_ptr, None, row_idx),
			SparseMatMulInfo {
				flops_prefix_sum: info,
			},
		))
	}
}
/// computes the layout of the workspace required to perform the numeric matrix
/// multiplication into `dst`.
pub fn sparse_sparse_matmul_numeric_scratch<I: Index, T: ComplexField>(
	dst: SymbolicSparseColMatRef<'_, I>,
	par: Par,
) -> StackReq {
	temp_mat_scratch::<T>(dst.nrows(), par.degree())
}

/// performs a numeric matrix multiplication of a sparse matrix `lhs` by a
/// sparse matrix `rhs` multiplied by `alpha`, and stores or adds the result to
/// `dst`.
///
/// # note
/// `lhs` and `rhs` are allowed to be unsorted matrices.
#[track_caller]
pub fn sparse_sparse_matmul_numeric<
	I: Index,
	T: ComplexField,
	LhsT: Conjugate<Canonical = T>,
	RhsT: Conjugate<Canonical = T>,
>(
	dst: SparseColMatMut<'_, I, T>,
	beta: Accum,
	lhs: SparseColMatRef<'_, I, LhsT>,
	rhs: SparseColMatRef<'_, I, RhsT>,
	alpha: T,
	info: &SparseMatMulInfo,
	par: Par,
	stack: &mut MemStack,
) {
	assert!(all(
		dst.nrows() == lhs.nrows(),
		dst.ncols() == rhs.ncols(),
		lhs.ncols() == rhs.nrows()
	));
	let m = lhs.nrows();
	let n = rhs.ncols();
	let mut dst = dst;
	if let Accum::Replace = beta {
		for j in 0..n {
			dst.rb_mut().val_of_col_mut(j).fill(zero());
		}
	}
	let alpha = &alpha;
	let (c_symbolic, c_values) = dst.parts_mut();
	let total_flop_count = info.flops_prefix_sum[n];
	let (mut work, _) = temp_mat_zeroed::<T, _, _>(m, par.degree(), stack);
	let work = work.as_mat_mut();
	let work = work.rb();
	#[derive(Copy, Clone)]
	struct SyncWrapper<T>(T);
	unsafe impl<T> Sync for SyncWrapper<T> {}
	unsafe impl<T> Send for SyncWrapper<T> {}
	let c_values = SyncWrapper(&*UnsafeCell::from_mut(c_values));
	let nthreads = par.degree();
	let job = &|tid: usize| {
		assert!(tid < nthreads);
		fn partition_fn(
			total_flop_count: f64,
			nthreads: usize,
			tid: usize,
		) -> impl FnMut(&f64) -> bool {
			move |&x| x < total_flop_count * (tid as f64 / nthreads as f64)
		}
		let mut work = unsafe {
			work.col(tid).const_cast().try_as_col_major_mut().unwrap()
		};
		let col_start = info.flops_prefix_sum.partition_point(partition_fn(
			total_flop_count,
			nthreads,
			tid,
		));
		let col_end =
			col_start
				+ info.flops_prefix_sum[col_start..].partition_point(
					partition_fn(total_flop_count, nthreads, tid + 1),
				);
		let c_values = unsafe {
			&*({ c_values }.0 as *const UnsafeCell<[T]>
				as *const [UnsafeCell<T>])
		};
		for j in col_start..col_end {
			for (k, b_k) in iter::zip(rhs.row_idx_of_col(j), rhs.val_of_col(j))
			{
				let ref b_k = Conj::apply(b_k) * alpha;
				for (i, a_i) in
					iter::zip(lhs.row_idx_of_col(k), lhs.val_of_col(k))
				{
					let a_i = Conj::apply(a_i);
					work[i] += a_i * b_k;
				}
			}
			let c_values = unsafe {
				&mut *UnsafeCell::raw_get(
					(&c_values[c_symbolic.col_range(j)])
						as *const [UnsafeCell<T>]
						as *const UnsafeCell<[T]>,
				)
			};
			for (i, c_i) in iter::zip(c_symbolic.row_idx_of_col(j), c_values) {
				*c_i += &work[i];
				work[i] = zero();
			}
		}
	};
	match par {
		Par::Seq => {
			job(0);
		},
		#[cfg(feature = "rayon")]
		Par::Rayon(nthreads) => {
			use rayon::prelude::*;
			(0..nthreads.get()).into_par_iter().for_each(|tid| {
				job(tid);
			});
		},
	}
}

/// performs a numeric matrix multiplication of a sparse matrix `lhs` by a
/// sparse matrix `rhs` multiplied by `alpha`, and returns the result.
///
/// # note
/// `lhs` and `rhs` are allowed to be unsorted matrices.
#[track_caller]
pub fn sparse_sparse_matmul<
	I: Index,
	T: ComplexField,
	LhsT: Conjugate<Canonical = T>,
	RhsT: Conjugate<Canonical = T>,
>(
	lhs: SparseColMatRef<'_, I, LhsT>,
	rhs: SparseColMatRef<'_, I, RhsT>,
	alpha: T,
	par: Par,
) -> Result<SparseColMat<I, T>, FaerError> {
	assert!(lhs.ncols() == rhs.nrows());
	let (symbolic, info) =
		sparse_sparse_matmul_symbolic(lhs.symbolic(), rhs.symbolic())?;
	let mut val = alloc::vec::Vec::new();
	val.try_reserve_exact(symbolic.row_idx().len())
		.ok()
		.ok_or(FaerError::OutOfMemory)?;
	val.resize(symbolic.row_idx().len(), zero());
	sparse_sparse_matmul_numeric(
		SparseColMatMut::new(symbolic.rb(), &mut val),
		Accum::Add,
		lhs,
		rhs,
		alpha,
		&info,
		par,
		MemStack::new(&mut MemBuffer::try_new(
			sparse_sparse_matmul_numeric_scratch::<I, T>(symbolic.rb(), par),
		)?),
	);
	Ok(SparseColMat::new(symbolic, val))
}

#[doc(hidden)]
pub trait SparseDenseMatMul<T: ComplexField>: Sized {
	fn matmul_impl<RhsT: Conjugate<Canonical = T>>(
		dst: MatMut<'_, T>,
		beta: Accum,
		lhs: Self,
		rhs: MatRef<'_, RhsT>,
		alpha: T,
		par: Par,
	);
}

#[doc(hidden)]
pub trait DenseSparseMatMul<T: ComplexField>: Sized {
	fn matmul_impl<RhsT: Conjugate<Canonical = T>>(
		dst: MatMut<'_, T>,
		beta: Accum,
		lhs: MatRef<'_, RhsT>,
		rhs: Self,
		alpha: T,
		par: Par,
	);
}

/// multiplies a sparse matrix `lhs` by a dense matrix `rhs`, and stores or adds
/// the result to `dst`. see
/// [`faer::linalg::matmul::matmul`](crate::linalg::matmul::matmul) for more
/// details.
///
/// # note
/// allows unsorted matrices.
#[track_caller]
pub fn sparse_dense_matmul<T: ComplexField, RhsT: Conjugate<Canonical = T>>(
	dst: MatMut<'_, T>,
	beta: Accum,
	lhs: impl SparseDenseMatMul<T>,
	rhs: MatRef<'_, RhsT>,
	alpha: T,
	par: Par,
) {
	SparseDenseMatMul::matmul_impl(dst, beta, lhs, rhs, alpha, par);
}

impl<I: Index, T: ComplexField, LhsT: Conjugate<Canonical = T>>
	DenseSparseMatMul<T> for SparseColMatRef<'_, I, LhsT>
{
	#[track_caller]
	fn matmul_impl<RhsT: Conjugate<Canonical = T>>(
		dst: MatMut<'_, T>,
		beta: Accum,
		lhs: MatRef<'_, RhsT>,
		rhs: Self,
		alpha: T,
		par: Par,
	) {
		dense_sparse_csc_matmul(dst, beta, lhs, rhs, alpha, par)
	}
}

impl<I: Index, T: ComplexField, LhsT: Conjugate<Canonical = T>>
	DenseSparseMatMul<T> for SparseRowMatRef<'_, I, LhsT>
{
	#[track_caller]
	fn matmul_impl<RhsT: Conjugate<Canonical = T>>(
		dst: MatMut<'_, T>,
		beta: Accum,
		lhs: MatRef<'_, RhsT>,
		rhs: Self,
		alpha: T,
		par: Par,
	) {
		sparse_dense_csc_matmul(
			dst.transpose_mut(),
			beta,
			rhs.transpose(),
			lhs.transpose(),
			alpha,
			par,
		)
	}
}
impl<I: Index, T: ComplexField, LhsT: Conjugate<Canonical = T>>
	SparseDenseMatMul<T> for SparseColMatRef<'_, I, LhsT>
{
	#[track_caller]
	fn matmul_impl<RhsT: Conjugate<Canonical = T>>(
		dst: MatMut<'_, T>,
		beta: Accum,
		lhs: Self,
		rhs: MatRef<'_, RhsT>,
		alpha: T,
		par: Par,
	) {
		sparse_dense_csc_matmul(dst, beta, lhs, rhs, alpha, par)
	}
}

impl<I: Index, T: ComplexField, LhsT: Conjugate<Canonical = T>>
	SparseDenseMatMul<T> for SparseRowMatRef<'_, I, LhsT>
{
	#[track_caller]
	fn matmul_impl<RhsT: Conjugate<Canonical = T>>(
		dst: MatMut<'_, T>,
		beta: Accum,
		lhs: Self,
		rhs: MatRef<'_, RhsT>,
		alpha: T,
		par: Par,
	) {
		dense_sparse_csc_matmul(
			dst.transpose_mut(),
			beta,
			rhs.transpose(),
			lhs.transpose(),
			alpha,
			par,
		)
	}
}

#[track_caller]
fn sparse_dense_csc_matmul<
	I: Index,
	T: ComplexField,
	LhsT: Conjugate<Canonical = T>,
	RhsT: Conjugate<Canonical = T>,
>(
	dst: MatMut<'_, T>,
	beta: Accum,
	lhs: SparseColMatRef<'_, I, LhsT>,
	rhs: MatRef<'_, RhsT>,
	alpha: T,
	par: Par,
) {
	assert!(all(
		dst.nrows() == lhs.nrows(),
		dst.ncols() == rhs.ncols(),
		lhs.ncols() == rhs.nrows()
	));
	let _ = par;
	let mut dst = dst;
	if let Accum::Replace = beta {
		dst.fill(zero());
	}
	with_dim!(M, dst.nrows());
	with_dim!(N, dst.ncols());
	with_dim!(K, lhs.ncols());
	let mut dst = dst.as_shape_mut(M, N);
	let lhs = lhs.as_shape(M, K);
	let rhs = rhs.as_shape(K, N);
	let ref alpha = alpha;
	for j in N.indices() {
		if let Some(dst_j) = dst.rb_mut().col_mut(j).try_as_col_major_mut() {
			let dst_j = dst_j.as_slice_mut();
			if let Some(rhs_j) = rhs.col(j).try_as_col_major() {
				let rhs_j = rhs_j.as_slice();
				for depth in K.indices() {
					let ref rhs_kj =
						Conj::apply(unsafe { rhs_j.get_unchecked(*depth) })
							* alpha;
					let row_idx = lhs.row_idx_of_col_raw(depth);
					let vals = lhs.val_of_col(depth);
					let mut idx_chunks = row_idx.chunks_exact(4);
					let mut val_chunks = vals.chunks_exact(4);
					for (ic, vc) in
						iter::zip(idx_chunks.by_ref(), val_chunks.by_ref())
					{
						// SAFETY: `Idx<M, I>` guarantees each index is `< M ==
						// dst_j.len()`.
						unsafe {
							*dst_j.get_unchecked_mut(ic[0].unbound().zx()) +=
								Conj::apply(&vc[0]) * rhs_kj;
							*dst_j.get_unchecked_mut(ic[1].unbound().zx()) +=
								Conj::apply(&vc[1]) * rhs_kj;
							*dst_j.get_unchecked_mut(ic[2].unbound().zx()) +=
								Conj::apply(&vc[2]) * rhs_kj;
							*dst_j.get_unchecked_mut(ic[3].unbound().zx()) +=
								Conj::apply(&vc[3]) * rhs_kj;
						}
					}
					for (&i, lhs_ik) in iter::zip(
						idx_chunks.remainder(),
						val_chunks.remainder(),
					) {
						unsafe {
							*dst_j.get_unchecked_mut(i.unbound().zx()) +=
								Conj::apply(lhs_ik) * rhs_kj;
						}
					}
				}
			} else {
				for depth in K.indices() {
					let ref rhs_kj = Conj::apply(&rhs[(depth, j)]) * alpha;
					for (&i, lhs_ik) in iter::zip(
						lhs.row_idx_of_col_raw(depth),
						lhs.val_of_col(depth),
					) {
						unsafe {
							*dst_j.get_unchecked_mut(i.unbound().zx()) +=
								Conj::apply(lhs_ik) * rhs_kj;
						}
					}
				}
			}
		} else {
			for depth in K.indices() {
				let ref rhs_kj = Conj::apply(&rhs[(depth, j)]) * alpha;
				for (i, lhs_ik) in
					iter::zip(lhs.row_idx_of_col(depth), lhs.val_of_col(depth))
				{
					dst[(i, j)] += Conj::apply(lhs_ik) * rhs_kj;
				}
			}
		}
	}
}

/// multiplies a dense matrix `lhs` by a sparse matrix `rhs`, and stores or adds
/// the result to `dst`. see
/// [`faer::linalg::matmul::matmul`](crate::linalg::matmul::matmul) for more
/// details.
///
/// # note
/// allows unsorted matrices.
#[track_caller]
pub fn dense_sparse_matmul<T: ComplexField, LhsT: Conjugate<Canonical = T>>(
	dst: MatMut<'_, T>,
	beta: Accum,
	lhs: MatRef<'_, LhsT>,
	rhs: impl DenseSparseMatMul<T>,
	alpha: T,
	par: Par,
) {
	DenseSparseMatMul::matmul_impl(dst, beta, lhs, rhs, alpha, par);
}

#[inline(always)]
fn sparse_dot_slice_seq<
	'k,
	I: Index,
	T: ComplexField,
	LhsT: Conjugate<Canonical = T>,
	RhsT: Conjugate<Canonical = T>,
>(
	lhs_row: &[LhsT],
	row_idx: &[Idx<'k, I>],
	vals: &[RhsT],
) -> T {
	let mut acc = zero::<T>();
	let mut idx_chunks = row_idx.chunks_exact(4);
	let mut val_chunks = vals.chunks_exact(4);
	for (ic, vc) in iter::zip(idx_chunks.by_ref(), val_chunks.by_ref()) {
		// SAFETY: `Idx<K, I>` guarantees each index is `< K == lhs_row.len()`.
		unsafe {
			acc += Conj::apply(lhs_row.get_unchecked(ic[0].unbound().zx()))
				* Conj::apply(&vc[0]);
			acc += Conj::apply(lhs_row.get_unchecked(ic[1].unbound().zx()))
				* Conj::apply(&vc[1]);
			acc += Conj::apply(lhs_row.get_unchecked(ic[2].unbound().zx()))
				* Conj::apply(&vc[2]);
			acc += Conj::apply(lhs_row.get_unchecked(ic[3].unbound().zx()))
				* Conj::apply(&vc[3]);
		}
	}
	for (&idx, rhs_kj) in
		iter::zip(idx_chunks.remainder(), val_chunks.remainder())
	{
		// SAFETY: `Idx<K, I>` guarantees `idx < K == lhs_row.len()`.
		unsafe {
			acc += Conj::apply(lhs_row.get_unchecked(idx.unbound().zx()))
				* Conj::apply(rhs_kj);
		}
	}
	acc
}

fn dense_sparse_csc_matmul<
	I: Index,
	T: ComplexField,
	LhsT: Conjugate<Canonical = T>,
	RhsT: Conjugate<Canonical = T>,
>(
	dst: MatMut<'_, T>,
	beta: Accum,
	lhs: MatRef<'_, LhsT>,
	rhs: SparseColMatRef<'_, I, RhsT>,
	alpha: T,
	par: Par,
) {
	assert!(all(
		dst.nrows() == lhs.nrows(),
		dst.ncols() == rhs.ncols(),
		lhs.ncols() == rhs.nrows()
	));
	let ref alpha = alpha;
	let _ = par;
	with_dim!(M, dst.nrows());
	with_dim!(N, dst.ncols());
	with_dim!(K, lhs.ncols());
	let mut dst = dst.as_shape_mut(M, N);
	let lhs = lhs.as_shape(M, K);
	let rhs = rhs.as_shape(K, N);
	let m = M.unbound();
	if lhs.col_stride() == 1 {
		let mut i_raw = 0usize;
		while i_raw + 4 <= m {
			let i0 = M.idx(i_raw);
			let i1 = M.idx(i_raw + 1);
			let i2 = M.idx(i_raw + 2);
			let i3 = M.idx(i_raw + 3);
			let lhs0 = lhs.row(i0).try_as_row_major().unwrap().as_slice();
			let lhs1 = lhs.row(i1).try_as_row_major().unwrap().as_slice();
			let lhs2 = lhs.row(i2).try_as_row_major().unwrap().as_slice();
			let lhs3 = lhs.row(i3).try_as_row_major().unwrap().as_slice();
			for j in N.indices() {
				let mut acc0 = zero::<T>();
				let mut acc1 = zero::<T>();
				let mut acc2 = zero::<T>();
				let mut acc3 = zero::<T>();
				let row_idx = rhs.row_idx_of_col_raw(j);
				let vals = rhs.val_of_col(j);
				for (&idx, rhs_kj) in iter::zip(row_idx, vals) {
					let k = idx.unbound().zx();
					let ref r = Conj::apply(rhs_kj);
					// SAFETY: `Idx<K, I>` guarantees `k < K ==
					// lhs{0..3}.len()`.
					unsafe {
						acc0 += Conj::apply(lhs0.get_unchecked(k)) * r;
						acc1 += Conj::apply(lhs1.get_unchecked(k)) * r;
						acc2 += Conj::apply(lhs2.get_unchecked(k)) * r;
						acc3 += Conj::apply(lhs3.get_unchecked(k)) * r;
					}
				}
				match beta {
					Accum::Replace => {
						dst[(i0, j)] = alpha * acc0;
						dst[(i1, j)] = alpha * acc1;
						dst[(i2, j)] = alpha * acc2;
						dst[(i3, j)] = alpha * acc3;
					},
					Accum::Add => {
						dst[(i0, j)] += alpha * acc0;
						dst[(i1, j)] += alpha * acc1;
						dst[(i2, j)] += alpha * acc2;
						dst[(i3, j)] += alpha * acc3;
					},
				}
			}
			i_raw += 4;
		}
		if i_raw + 2 <= m {
			let i0 = M.idx(i_raw);
			let i1 = M.idx(i_raw + 1);
			let lhs0 = lhs.row(i0).try_as_row_major().unwrap().as_slice();
			let lhs1 = lhs.row(i1).try_as_row_major().unwrap().as_slice();
			for j in N.indices() {
				let mut acc0 = zero::<T>();
				let mut acc1 = zero::<T>();
				let row_idx = rhs.row_idx_of_col_raw(j);
				let vals = rhs.val_of_col(j);
				for (&idx, rhs_kj) in iter::zip(row_idx, vals) {
					let k = idx.unbound().zx();
					let ref r = Conj::apply(rhs_kj);
					// SAFETY: `Idx<K, I>` guarantees `k < K ==
					// lhs{0..1}.len()`.
					unsafe {
						acc0 += Conj::apply(lhs0.get_unchecked(k)) * r;
						acc1 += Conj::apply(lhs1.get_unchecked(k)) * r;
					}
				}
				match beta {
					Accum::Replace => {
						dst[(i0, j)] = alpha * acc0;
						dst[(i1, j)] = alpha * acc1;
					},
					Accum::Add => {
						dst[(i0, j)] += alpha * acc0;
						dst[(i1, j)] += alpha * acc1;
					},
				}
			}
			i_raw += 2;
		}
		if i_raw < m {
			let i = M.idx(i_raw);
			let lhs_row = lhs.row(i).try_as_row_major().unwrap().as_slice();
			for j in N.indices() {
				let acc = sparse_dot_slice_seq(
					lhs_row,
					rhs.row_idx_of_col_raw(j),
					rhs.val_of_col(j),
				);
				match beta {
					Accum::Replace => dst[(i, j)] = alpha * acc,
					Accum::Add => dst[(i, j)] += alpha * acc,
				}
			}
		}
	} else if lhs.row_stride() == 1 {
		let mut i_raw = 0usize;
		while i_raw + 4 <= m {
			let i0 = M.idx(i_raw);
			let i1 = M.idx(i_raw + 1);
			let i2 = M.idx(i_raw + 2);
			let i3 = M.idx(i_raw + 3);
			for j in N.indices() {
				let mut acc0 = zero::<T>();
				let mut acc1 = zero::<T>();
				let mut acc2 = zero::<T>();
				let mut acc3 = zero::<T>();
				let row_idx = rhs.row_idx_of_col_raw(j);
				let vals = rhs.val_of_col(j);
				for (&idx, rhs_kj) in iter::zip(row_idx, vals) {
					let depth = unsafe { K.unchecked_idx(idx.unbound().zx()) };
					let col =
						lhs.col(depth).try_as_col_major().unwrap().as_slice();
					let ref r = Conj::apply(rhs_kj);
					// SAFETY: `i_raw + 4 <= m == col.len()`.
					unsafe {
						acc0 += Conj::apply(col.get_unchecked(i_raw)) * r;
						acc1 += Conj::apply(col.get_unchecked(i_raw + 1)) * r;
						acc2 += Conj::apply(col.get_unchecked(i_raw + 2)) * r;
						acc3 += Conj::apply(col.get_unchecked(i_raw + 3)) * r;
					}
				}
				match beta {
					Accum::Replace => {
						dst[(i0, j)] = alpha * acc0;
						dst[(i1, j)] = alpha * acc1;
						dst[(i2, j)] = alpha * acc2;
						dst[(i3, j)] = alpha * acc3;
					},
					Accum::Add => {
						dst[(i0, j)] += alpha * acc0;
						dst[(i1, j)] += alpha * acc1;
						dst[(i2, j)] += alpha * acc2;
						dst[(i3, j)] += alpha * acc3;
					},
				}
			}
			i_raw += 4;
		}
		while i_raw < m {
			let i = M.idx(i_raw);
			for j in N.indices() {
				let mut acc = zero::<T>();
				let row_idx = rhs.row_idx_of_col_raw(j);
				let vals = rhs.val_of_col(j);
				for (&idx, rhs_kj) in iter::zip(row_idx, vals) {
					let depth = unsafe { K.unchecked_idx(idx.unbound().zx()) };
					let col =
						lhs.col(depth).try_as_col_major().unwrap().as_slice();
					// SAFETY: `i_raw < m == col.len()`.
					unsafe {
						acc += Conj::apply(col.get_unchecked(i_raw))
							* Conj::apply(rhs_kj);
					}
				}
				match beta {
					Accum::Replace => dst[(i, j)] = alpha * acc,
					Accum::Add => dst[(i, j)] += alpha * acc,
				}
			}
			i_raw += 1;
		}
	} else {
		let mut i_raw = 0usize;
		while i_raw + 4 <= m {
			let i0 = M.idx(i_raw);
			let i1 = M.idx(i_raw + 1);
			let i2 = M.idx(i_raw + 2);
			let i3 = M.idx(i_raw + 3);
			for j in N.indices() {
				let mut acc0 = zero::<T>();
				let mut acc1 = zero::<T>();
				let mut acc2 = zero::<T>();
				let mut acc3 = zero::<T>();
				let row_idx = rhs.row_idx_of_col_raw(j);
				let vals = rhs.val_of_col(j);
				for (&idx, rhs_kj) in iter::zip(row_idx, vals) {
					let depth = unsafe { K.unchecked_idx(idx.unbound().zx()) };
					let ref r = Conj::apply(rhs_kj);
					acc0 += Conj::apply(&lhs[(i0, depth)]) * r;
					acc1 += Conj::apply(&lhs[(i1, depth)]) * r;
					acc2 += Conj::apply(&lhs[(i2, depth)]) * r;
					acc3 += Conj::apply(&lhs[(i3, depth)]) * r;
				}
				match beta {
					Accum::Replace => {
						dst[(i0, j)] = alpha * acc0;
						dst[(i1, j)] = alpha * acc1;
						dst[(i2, j)] = alpha * acc2;
						dst[(i3, j)] = alpha * acc3;
					},
					Accum::Add => {
						dst[(i0, j)] += alpha * acc0;
						dst[(i1, j)] += alpha * acc1;
						dst[(i2, j)] += alpha * acc2;
						dst[(i3, j)] += alpha * acc3;
					},
				}
			}
			i_raw += 4;
		}
		while i_raw < m {
			let i = M.idx(i_raw);
			for j in N.indices() {
				let mut acc = zero::<T>();
				for (depth, rhs_kj) in
					iter::zip(rhs.row_idx_of_col(j), rhs.val_of_col(j))
				{
					acc += Conj::apply(&lhs[(i, depth)]) * Conj::apply(rhs_kj);
				}
				match beta {
					Accum::Replace => dst[(i, j)] = alpha * acc,
					Accum::Add => dst[(i, j)] += alpha * acc,
				}
			}
			i_raw += 1;
		}
	}
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::assert;
	#[test]
	fn test_sp_matmul() {
		let a = SparseColMat::<usize, f64>::try_new_from_triplets(
			5,
			4,
			&[
				Triplet::new(0, 0, 1.0),
				Triplet::new(1, 0, 2.0),
				Triplet::new(3, 0, 3.0),
				Triplet::new(1, 1, 5.0),
				Triplet::new(4, 1, 6.0),
				Triplet::new(0, 2, 7.0),
				Triplet::new(2, 2, 8.0),
				Triplet::new(0, 3, 9.0),
				Triplet::new(2, 3, 10.0),
				Triplet::new(3, 3, 11.0),
				Triplet::new(4, 3, 12.0),
			],
		)
		.unwrap();
		let b = SparseColMat::<usize, f64>::try_new_from_triplets(
			4,
			6,
			&[
				Triplet::new(0, 0, 1.0),
				Triplet::new(1, 0, 2.0),
				Triplet::new(3, 0, 3.0),
				Triplet::new(1, 1, 5.0),
				Triplet::new(3, 1, 6.0),
				Triplet::new(1, 2, 7.0),
				Triplet::new(3, 2, 8.0),
				Triplet::new(1, 3, 9.0),
				Triplet::new(3, 3, 10.0),
				Triplet::new(1, 4, 11.0),
				Triplet::new(3, 4, 12.0),
				Triplet::new(1, 5, 13.0),
				Triplet::new(3, 5, 14.0),
			],
		)
		.unwrap();
		let c =
			sparse_sparse_matmul(a.rb(), b.rb(), 2.0, Par::rayon(12)).unwrap();
		assert!(c.to_dense() == Scale(2.0) * a.to_dense() * b.to_dense());
	}

	#[test]
	fn test_sparse_dense_and_dense_sparse_matmul() {
		let m = 11;
		let k = 13;
		let mut triplets = alloc::vec::Vec::new();
		for r in 0..m {
			// Exercise row lengths 0..=9 (empty, <4, ==4, >4, >8)
			let count = r % 10;
			for t in 0..count {
				let c = (r * 3 + t * 5) % k;
				triplets.push(Triplet::new(
					r,
					c,
					((r * 7 + t * 11) as f64) * 0.25 - 2.0,
				));
			}
		}
		let csr =
			SparseRowMat::<usize, f64>::try_new_from_triplets(m, k, &triplets)
				.unwrap();
		let csc =
			SparseColMat::<usize, f64>::try_new_from_triplets(m, k, &triplets)
				.unwrap();
		let dense_a = csr.to_dense();

		for ncols in [1usize, 4, 5, 8] {
			let x = Mat::<f64>::from_fn(k, ncols, |i, j| {
				((i * 5 + j * 3) as f64) * 0.125 - 1.0
			});
			let expected = Scale(2.5) * (&dense_a * &x);

			// CSR * dense (Accum::Replace and Accum::Add)
			let mut y = Mat::<f64>::from_fn(m, ncols, |i, j| (i + j) as f64);
			sparse_dense_matmul(
				y.rb_mut(),
				Accum::Replace,
				csr.rb(),
				x.rb(),
				2.5,
				Par::Seq,
			);
			for j in 0..ncols {
				for i in 0..m {
					assert!((y[(i, j)] - expected[(i, j)]).abs() < 1e-11);
				}
			}

			sparse_dense_matmul(
				y.rb_mut(),
				Accum::Add,
				csr.rb(),
				x.rb(),
				2.5,
				Par::Seq,
			);
			for j in 0..ncols {
				for i in 0..m {
					assert!((y[(i, j)] - 2.0 * expected[(i, j)]).abs() < 1e-11);
				}
			}

			// CSC * dense (unit-stride and non-unit-stride views)
			let mut y_csc = Mat::<f64>::zeros(m, ncols);
			sparse_dense_matmul(
				y_csc.rb_mut(),
				Accum::Replace,
				csc.rb(),
				x.rb(),
				2.5,
				Par::Seq,
			);
			for j in 0..ncols {
				for i in 0..m {
					assert!((y_csc[(i, j)] - expected[(i, j)]).abs() < 1e-11);
				}
			}

			// Non-unit-stride dense RHS (row-major view via transpose)
			let xt = x.transpose().to_owned();
			let mut y_strided = Mat::<f64>::zeros(m, ncols);
			sparse_dense_matmul(
				y_strided.rb_mut(),
				Accum::Replace,
				csr.rb(),
				xt.transpose(),
				2.5,
				Par::Seq,
			);
			for j in 0..ncols {
				for i in 0..m {
					assert!(
						(y_strided[(i, j)] - expected[(i, j)]).abs() < 1e-11
					);
				}
			}

			// Dense * CSC
			let lhs = Mat::<f64>::from_fn(ncols, m, |i, j| {
				((i * 7 + j * 2) as f64) * 0.1 - 0.5
			});
			let expected_ds = Scale(1.5) * (&lhs * &dense_a);
			let mut y_ds = Mat::<f64>::zeros(ncols, k);
			dense_sparse_matmul(
				y_ds.rb_mut(),
				Accum::Replace,
				lhs.rb(),
				csc.rb(),
				1.5,
				Par::Seq,
			);
			for j in 0..k {
				for i in 0..ncols {
					assert!((y_ds[(i, j)] - expected_ds[(i, j)]).abs() < 1e-11);
				}
			}
		}
	}

	#[test]
	fn test_sparse_dense_summation_order_matches_sequential() {
		// Cancelling terms where sequential left-to-right summation gives 1.0
		// while 4-way reassociation ((a0 + a1) + (a2 + a3)) gives 0.0.
		let triplets = [
			Triplet::new(0usize, 0usize, 1e16f64),
			Triplet::new(0, 1, 1e-300),
			Triplet::new(0, 2, -1e16),
			Triplet::new(0, 3, 1.0),
		];
		let csr =
			SparseRowMat::<usize, f64>::try_new_from_triplets(1, 4, &triplets)
				.unwrap();
		let csc =
			SparseColMat::<usize, f64>::try_new_from_triplets(1, 4, &triplets)
				.unwrap();

		// 5 identical columns exercise both the 4-row tiled path and the tail
		// path.
		for ncols in [1usize, 2, 3, 4, 5, 6, 7, 8, 9] {
			let x = Mat::<f64>::from_fn(4, ncols, |_, _| 1.0);

			// CSR * dense (col-major RHS -> lhs.col_stride() == 1 after
			// transpose)
			let mut y_csr = Mat::<f64>::zeros(1, ncols);
			sparse_dense_matmul(
				y_csr.rb_mut(),
				Accum::Replace,
				csr.rb(),
				x.rb(),
				1.0,
				Par::Seq,
			);
			for j in 0..ncols {
				assert!(y_csr[(0, j)].to_bits() == 1.0f64.to_bits());
			}

			// CSR * dense with non-unit-stride RHS view
			let xt = x.transpose().to_owned();
			let mut y_csr_strided = Mat::<f64>::zeros(1, ncols);
			sparse_dense_matmul(
				y_csr_strided.rb_mut(),
				Accum::Replace,
				csr.rb(),
				xt.transpose(),
				1.0,
				Par::Seq,
			);
			for j in 0..ncols {
				assert!(y_csr_strided[(0, j)].to_bits() == 1.0f64.to_bits());
			}

			// CSC * dense (unit-stride and non-unit-stride RHS)
			let mut y_csc = Mat::<f64>::zeros(1, ncols);
			sparse_dense_matmul(
				y_csc.rb_mut(),
				Accum::Replace,
				csc.rb(),
				x.rb(),
				1.0,
				Par::Seq,
			);
			for j in 0..ncols {
				assert!(y_csc[(0, j)].to_bits() == 1.0f64.to_bits());
			}

			// Dense * CSC (both col-major and strided LHS)
			let csc_t = SparseColMat::<usize, f64>::try_new_from_triplets(
				4,
				1,
				&[
					Triplet::new(0, 0, 1e16f64),
					Triplet::new(1, 0, 1e-300),
					Triplet::new(2, 0, -1e16),
					Triplet::new(3, 0, 1.0),
				],
			)
			.unwrap();
			let lhs_cm = Mat::<f64>::from_fn(ncols, 4, |_, _| 1.0);
			let mut y_ds = Mat::<f64>::zeros(ncols, 1);
			dense_sparse_matmul(
				y_ds.rb_mut(),
				Accum::Replace,
				lhs_cm.rb(),
				csc_t.rb(),
				1.0,
				Par::Seq,
			);
			for i in 0..ncols {
				assert!(y_ds[(i, 0)].to_bits() == 1.0f64.to_bits());
			}

			// Row-major LHS (col_stride == 1)
			let lhs_t_owned = lhs_cm.transpose().to_owned();
			let mut y_ds_rm = Mat::<f64>::zeros(ncols, 1);
			dense_sparse_matmul(
				y_ds_rm.rb_mut(),
				Accum::Replace,
				lhs_t_owned.transpose(),
				csc_t.rb(),
				1.0,
				Par::Seq,
			);
			for i in 0..ncols {
				assert!(y_ds_rm[(i, 0)].to_bits() == 1.0f64.to_bits());
			}

			// Strided LHS (row_stride == 2, col_stride > 1)
			let big = Mat::<f64>::from_fn(ncols * 2, 8, |_, _| 1.0);
			let lhs_strided = unsafe {
				MatRef::from_raw_parts(
					big.as_ptr(),
					ncols,
					4,
					2 * big.row_stride(),
					2 * big.col_stride(),
				)
			};
			let mut y_ds_strided = Mat::<f64>::zeros(ncols, 1);
			dense_sparse_matmul(
				y_ds_strided.rb_mut(),
				Accum::Replace,
				lhs_strided,
				csc_t.rb(),
				1.0,
				Par::Seq,
			);
			for i in 0..ncols {
				assert!(y_ds_strided[(i, 0)].to_bits() == 1.0f64.to_bits());
			}
		}
	}
}
