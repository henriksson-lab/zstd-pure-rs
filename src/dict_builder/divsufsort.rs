//! Translation of `lib/dictBuilder/divsufsort.c` (libdivsufsort-lite,
//! Yuta Mori, BSD/MIT). Constructs the suffix array of a byte string.
//!
//! The C library is written entirely in terms of `int *` pointer
//! arithmetic over a single output array `SA` (plus the input `T` and the
//! bucket arrays). This port mirrors that 1:1 with raw pointers, so the
//! intricate pointer comparisons / differences / in-place rewrites
//! translate verbatim; the `unsafe` is contained behind the safe
//! [`divsufsort`] entry point.
//!
//! Compiled for the only configuration zstd uses: `ALPHABET_SIZE == 256`
//! and `SS_BLOCKSIZE == 1024`. The C preprocessor branches for other
//! configurations are not reproduced.
//!
//! Rust: the C code routinely forms pointers one element before `SA` (and
//! past bucket ends) without dereferencing them. `ptr::offset` and
//! `offset_from` make that undefined behaviour in Rust, so all pointer
//! steps use `wrapping_offset` and all differences use [`pdiff`]; only
//! dereferences need to be in bounds.

#![allow(non_snake_case)]
#![allow(non_upper_case_globals)]
#![allow(clippy::many_single_char_names)]
// TODO(divsufsort): remove once the full file is translated and wired up.
#![allow(dead_code)]

/// Element distance `a - b`, like `offset_from` but defined for pointers
/// outside the allocation (C's `a - b` on `int *` the code relies on).
#[inline(always)]
fn pdiff<T>(a: *const T, b: *const T) -> isize {
    (a as isize).wrapping_sub(b as isize) / core::mem::size_of::<T>() as isize
}

// ---- Constants (ALPHABET_SIZE == 256, SS_BLOCKSIZE == 1024) ----
const ALPHABET_SIZE: i32 = 256;
const BUCKET_A_SIZE: usize = ALPHABET_SIZE as usize;
const BUCKET_B_SIZE: usize = (ALPHABET_SIZE * ALPHABET_SIZE) as usize;
const SS_INSERTIONSORT_THRESHOLD: i32 = 8;
const SS_BLOCKSIZE: i32 = 1024;
const SS_MISORT_STACKSIZE: usize = 16;
const SS_SMERGE_STACKSIZE: usize = 32;
const TR_INSERTIONSORT_THRESHOLD: i32 = 8;
const TR_STACKSIZE: usize = 64;

// `BUCKET_A(c0)` -> bucket_A[c0]
// `BUCKET_B(c0, c1)` -> bucket_B[(c1 << 8) | c0]
// `BUCKET_BSTAR(c0, c1)` -> bucket_B[(c0 << 8) | c1]
#[inline(always)]
fn bucket_b_idx(c0: i32, c1: i32) -> usize {
    (((c1) << 8) | (c0)) as usize
}
#[inline(always)]
fn bucket_bstar_idx(c0: i32, c1: i32) -> usize {
    (((c0) << 8) | (c1)) as usize
}

#[rustfmt::skip]
static lg_table: [i32; 256] = [
 -1,0,1,1,2,2,2,2,3,3,3,3,3,3,3,3,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,
  5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,
  6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,
  6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,
  7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,
  7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,
  7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,
  7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,
];

#[rustfmt::skip]
static sqq_table: [i32; 256] = [
  0,  16,  22,  27,  32,  35,  39,  42,  45,  48,  50,  53,  55,  57,  59,  61,
 64,  65,  67,  69,  71,  73,  75,  76,  78,  80,  81,  83,  84,  86,  87,  89,
 90,  91,  93,  94,  96,  97,  98,  99, 101, 102, 103, 104, 106, 107, 108, 109,
110, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126,
128, 128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142,
143, 144, 144, 145, 146, 147, 148, 149, 150, 150, 151, 152, 153, 154, 155, 155,
156, 157, 158, 159, 160, 160, 161, 162, 163, 163, 164, 165, 166, 167, 167, 168,
169, 170, 170, 171, 172, 173, 173, 174, 175, 176, 176, 177, 178, 178, 179, 180,
181, 181, 182, 183, 183, 184, 185, 185, 186, 187, 187, 188, 189, 189, 190, 191,
192, 192, 193, 193, 194, 195, 195, 196, 197, 197, 198, 199, 199, 200, 201, 201,
202, 203, 203, 204, 204, 205, 206, 206, 207, 208, 208, 209, 209, 210, 211, 211,
212, 212, 213, 214, 214, 215, 215, 216, 217, 217, 218, 218, 219, 219, 220, 221,
221, 222, 222, 223, 224, 224, 225, 225, 226, 226, 227, 227, 228, 229, 229, 230,
230, 231, 231, 232, 232, 233, 234, 234, 235, 235, 236, 236, 237, 237, 238, 238,
239, 240, 240, 241, 241, 242, 242, 243, 243, 244, 244, 245, 245, 246, 246, 247,
247, 248, 248, 249, 249, 250, 250, 251, 251, 252, 252, 253, 253, 254, 254, 255,
];

/// Port of `ss_ilg` (SS_BLOCKSIZE == 1024 branch: `>= 256`).
#[inline(always)]
fn ss_ilg(n: i32) -> i32 {
    if (n & 0xff00) != 0 {
        8 + lg_table[((n >> 8) & 0xff) as usize]
    } else {
        lg_table[((n >> 0) & 0xff) as usize]
    }
}

/// Port of `ss_isqrt`.
fn ss_isqrt(x: i32) -> i32 {
    if x >= (SS_BLOCKSIZE * SS_BLOCKSIZE) {
        return SS_BLOCKSIZE;
    }
    let e: i32 = if ((x as u32) & 0xffff0000) != 0 {
        if ((x as u32) & 0xff000000) != 0 {
            24 + lg_table[((x >> 24) & 0xff) as usize]
        } else {
            16 + lg_table[((x >> 16) & 0xff) as usize]
        }
    } else if (x & 0x0000ff00) != 0 {
        8 + lg_table[((x >> 8) & 0xff) as usize]
    } else {
        lg_table[((x >> 0) & 0xff) as usize]
    };

    let mut y: i32;
    if e >= 16 {
        y = sqq_table[(x >> ((e - 6) - (e & 1))) as usize] << ((e >> 1) - 7);
        if e >= 24 {
            y = (y + 1 + x / y) >> 1;
        }
        y = (y + 1 + x / y) >> 1;
    } else if e >= 8 {
        y = (sqq_table[(x >> ((e - 6) - (e & 1))) as usize] >> (7 - (e >> 1))) + 1;
    } else {
        return sqq_table[x as usize] >> 4;
    }

    if x < (y * y) {
        y - 1
    } else {
        y
    }
}

/* ------------------------------------------------------------------------ */

/// Port of `ss_compare`. Compares two suffixes.
#[inline(always)]
///
/// # Safety
///
/// `T`/`Td` must be readable at every suffix position the comparison
/// reaches (inside `T[0..n]`); `PA` must point at the B* position array
/// (`PAb`) inside `SA`; every `first..last` (and `buf`) element range
/// must lie inside the `SA` allocation given to `divsufsort`.
/// Pointer steps use `wrapping_offset`, so only dereferenced
/// positions need to be in bounds; libdivsufsort keeps them in
/// bounds for every input (module-level note).
unsafe fn ss_compare(T: *const u8, p1: *const i32, p2: *const i32, depth: i32) -> i32 {
    let mut U1 = T.wrapping_offset((depth + *p1) as isize);
    let mut U2 = T.wrapping_offset((depth + *p2) as isize);
    let U1n = T.wrapping_offset((*p1.wrapping_offset(1) + 2) as isize);
    let U2n = T.wrapping_offset((*p2.wrapping_offset(1) + 2) as isize);

    while (U1 < U1n) && (U2 < U2n) && (*U1 == *U2) {
        U1 = U1.wrapping_offset(1);
        U2 = U2.wrapping_offset(1);
    }

    if U1 < U1n {
        if U2 < U2n {
            *U1 as i32 - *U2 as i32
        } else {
            1
        }
    } else if U2 < U2n {
        -1
    } else {
        0
    }
}

/* ------------------------------------------------------------------------ */

/// Port of `ss_insertionsort`. Insertion sort for small size groups.
///
/// # Safety
///
/// `T`/`Td` must be readable at every suffix position the comparison
/// reaches (inside `T[0..n]`); `PA` must point at the B* position array
/// (`PAb`) inside `SA`; every `first..last` (and `buf`) element range
/// must lie inside the `SA` allocation given to `divsufsort`.
/// Pointer steps use `wrapping_offset`, so only dereferenced
/// positions need to be in bounds; libdivsufsort keeps them in
/// bounds for every input (module-level note).
unsafe fn ss_insertionsort(
    T: *const u8,
    PA: *const i32,
    first: *mut i32,
    last: *mut i32,
    depth: i32,
) {
    let mut i: *mut i32;
    let mut j: *mut i32;
    let mut t: i32;
    let mut r: i32;

    i = last.wrapping_offset(-2);
    while first <= i {
        t = *i;
        j = i.wrapping_offset(1);
        loop {
            r = ss_compare(T, PA.wrapping_offset(t as isize), PA.wrapping_offset(*j as isize), depth);
            if r <= 0 {
                break;
            }
            loop {
                *j.wrapping_offset(-1) = *j;
                j = j.wrapping_offset(1);
                if !((j < last) && (*j < 0)) {
                    break;
                }
            }
            if last <= j {
                break;
            }
        }
        if r == 0 {
            *j = !*j;
        }
        *j.wrapping_offset(-1) = t;
        i = i.wrapping_offset(-1);
    }
}

/* ------------------------------------------------------------------------ */

/// Port of `ss_fixdown`.
#[inline(always)]
///
/// # Safety
///
/// `T`/`Td` must be readable at every suffix position the comparison
/// reaches (inside `T[0..n]`); `PA` must point at the B* position array
/// (`PAb`) inside `SA`; every `first..last` (and `buf`) element range
/// must lie inside the `SA` allocation given to `divsufsort`.
/// Pointer steps use `wrapping_offset`, so only dereferenced
/// positions need to be in bounds; libdivsufsort keeps them in
/// bounds for every input (module-level note).
unsafe fn ss_fixdown(Td: *const u8, PA: *const i32, SA: *mut i32, mut i: i32, size: i32) {
    let mut j: i32;
    let mut k: i32;
    let v: i32;
    let c: i32;
    let mut d: i32;

    v = *SA.wrapping_offset(i as isize);
    c = *Td.wrapping_offset(*PA.wrapping_offset(v as isize) as isize) as i32;
    loop {
        j = 2 * i + 1;
        if !(j < size) {
            break;
        }
        k = j;
        j += 1;
        d = *Td.wrapping_offset(*PA.wrapping_offset(*SA.wrapping_offset(k as isize) as isize) as isize) as i32;
        let e = *Td.wrapping_offset(*PA.wrapping_offset(*SA.wrapping_offset(j as isize) as isize) as isize) as i32;
        if d < e {
            k = j;
            d = e;
        }
        if d <= c {
            break;
        }
        *SA.wrapping_offset(i as isize) = *SA.wrapping_offset(k as isize);
        i = k;
    }
    *SA.wrapping_offset(i as isize) = v;
}

/// Port of `ss_heapsort`. Simple top-down heapsort.
///
/// # Safety
///
/// `T`/`Td` must be readable at every suffix position the comparison
/// reaches (inside `T[0..n]`); `PA` must point at the B* position array
/// (`PAb`) inside `SA`; every `first..last` (and `buf`) element range
/// must lie inside the `SA` allocation given to `divsufsort`.
/// Pointer steps use `wrapping_offset`, so only dereferenced
/// positions need to be in bounds; libdivsufsort keeps them in
/// bounds for every input (module-level note).
unsafe fn ss_heapsort(Td: *const u8, PA: *const i32, SA: *mut i32, size: i32) {
    let mut i: i32;
    let mut m: i32;
    let mut t: i32;

    m = size;
    if (size % 2) == 0 {
        m -= 1;
        if (*Td.wrapping_offset(*PA.wrapping_offset(*SA.wrapping_offset((m / 2) as isize) as isize) as isize) as i32)
            < (*Td.wrapping_offset(*PA.wrapping_offset(*SA.wrapping_offset(m as isize) as isize) as isize) as i32)
        {
            t = *SA.wrapping_offset(m as isize);
            *SA.wrapping_offset(m as isize) = *SA.wrapping_offset((m / 2) as isize);
            *SA.wrapping_offset((m / 2) as isize) = t;
        }
    }

    i = m / 2 - 1;
    while 0 <= i {
        ss_fixdown(Td, PA, SA, i, m);
        i -= 1;
    }
    if (size % 2) == 0 {
        t = *SA.wrapping_offset(0);
        *SA.wrapping_offset(0) = *SA.wrapping_offset(m as isize);
        *SA.wrapping_offset(m as isize) = t;
        ss_fixdown(Td, PA, SA, 0, m);
    }
    i = m - 1;
    while 0 < i {
        t = *SA.wrapping_offset(0);
        *SA.wrapping_offset(0) = *SA.wrapping_offset(i as isize);
        ss_fixdown(Td, PA, SA, 0, i);
        *SA.wrapping_offset(i as isize) = t;
        i -= 1;
    }
}

/* ------------------------------------------------------------------------ */

/// Port of `ss_median3`. Returns the median of three elements.
#[inline(always)]
///
/// # Safety
///
/// `T`/`Td` must be readable at every suffix position the comparison
/// reaches (inside `T[0..n]`); `PA` must point at the B* position array
/// (`PAb`) inside `SA`; every `first..last` (and `buf`) element range
/// must lie inside the `SA` allocation given to `divsufsort`.
/// Pointer steps use `wrapping_offset`, so only dereferenced
/// positions need to be in bounds; libdivsufsort keeps them in
/// bounds for every input (module-level note).
unsafe fn ss_median3(
    Td: *const u8,
    PA: *const i32,
    mut v1: *mut i32,
    mut v2: *mut i32,
    v3: *mut i32,
) -> *mut i32 {
    if (*Td.wrapping_offset(*PA.wrapping_offset(*v1 as isize) as isize))
        > (*Td.wrapping_offset(*PA.wrapping_offset(*v2 as isize) as isize))
    {
        core::mem::swap(&mut v1, &mut v2);
    }
    if (*Td.wrapping_offset(*PA.wrapping_offset(*v2 as isize) as isize))
        > (*Td.wrapping_offset(*PA.wrapping_offset(*v3 as isize) as isize))
    {
        if (*Td.wrapping_offset(*PA.wrapping_offset(*v1 as isize) as isize))
            > (*Td.wrapping_offset(*PA.wrapping_offset(*v3 as isize) as isize))
        {
            return v1;
        } else {
            return v3;
        }
    }
    v2
}

/// Port of `ss_median5`. Returns the median of five elements.
#[inline(always)]
///
/// # Safety
///
/// `T`/`Td` must be readable at every suffix position the comparison
/// reaches (inside `T[0..n]`); `PA` must point at the B* position array
/// (`PAb`) inside `SA`; every `first..last` (and `buf`) element range
/// must lie inside the `SA` allocation given to `divsufsort`.
/// Pointer steps use `wrapping_offset`, so only dereferenced
/// positions need to be in bounds; libdivsufsort keeps them in
/// bounds for every input (module-level note).
unsafe fn ss_median5(
    Td: *const u8,
    PA: *const i32,
    mut v1: *mut i32,
    mut v2: *mut i32,
    mut v3: *mut i32,
    mut v4: *mut i32,
    mut v5: *mut i32,
) -> *mut i32 {
    if (*Td.wrapping_offset(*PA.wrapping_offset(*v2 as isize) as isize))
        > (*Td.wrapping_offset(*PA.wrapping_offset(*v3 as isize) as isize))
    {
        core::mem::swap(&mut v2, &mut v3);
    }
    if (*Td.wrapping_offset(*PA.wrapping_offset(*v4 as isize) as isize))
        > (*Td.wrapping_offset(*PA.wrapping_offset(*v5 as isize) as isize))
    {
        core::mem::swap(&mut v4, &mut v5);
    }
    if (*Td.wrapping_offset(*PA.wrapping_offset(*v2 as isize) as isize))
        > (*Td.wrapping_offset(*PA.wrapping_offset(*v4 as isize) as isize))
    {
        core::mem::swap(&mut v2, &mut v4);
        core::mem::swap(&mut v3, &mut v5);
    }
    if (*Td.wrapping_offset(*PA.wrapping_offset(*v1 as isize) as isize))
        > (*Td.wrapping_offset(*PA.wrapping_offset(*v3 as isize) as isize))
    {
        core::mem::swap(&mut v1, &mut v3);
    }
    if (*Td.wrapping_offset(*PA.wrapping_offset(*v1 as isize) as isize))
        > (*Td.wrapping_offset(*PA.wrapping_offset(*v4 as isize) as isize))
    {
        core::mem::swap(&mut v1, &mut v4);
        core::mem::swap(&mut v3, &mut v5);
    }
    if (*Td.wrapping_offset(*PA.wrapping_offset(*v3 as isize) as isize))
        > (*Td.wrapping_offset(*PA.wrapping_offset(*v4 as isize) as isize))
    {
        return v4;
    }
    v3
}

/// Port of `ss_pivot`. Returns the pivot element.
#[inline(always)]
///
/// # Safety
///
/// `T`/`Td` must be readable at every suffix position the comparison
/// reaches (inside `T[0..n]`); `PA` must point at the B* position array
/// (`PAb`) inside `SA`; every `first..last` (and `buf`) element range
/// must lie inside the `SA` allocation given to `divsufsort`.
/// Pointer steps use `wrapping_offset`, so only dereferenced
/// positions need to be in bounds; libdivsufsort keeps them in
/// bounds for every input (module-level note).
unsafe fn ss_pivot(
    Td: *const u8,
    PA: *const i32,
    mut first: *mut i32,
    mut last: *mut i32,
) -> *mut i32 {
    let mut middle: *mut i32;
    let mut t: i32;

    t = pdiff(last, first) as i32;
    middle = first.wrapping_offset((t / 2) as isize);

    if t <= 512 {
        if t <= 32 {
            return ss_median3(Td, PA, first, middle, last.wrapping_offset(-1));
        } else {
            t >>= 2;
            return ss_median5(
                Td,
                PA,
                first,
                first.wrapping_offset(t as isize),
                middle,
                last.wrapping_offset(-1 - t as isize),
                last.wrapping_offset(-1),
            );
        }
    }
    t >>= 3;
    first = ss_median3(
        Td,
        PA,
        first,
        first.wrapping_offset(t as isize),
        first.wrapping_offset((t << 1) as isize),
    );
    middle = ss_median3(
        Td,
        PA,
        middle.wrapping_offset(-(t as isize)),
        middle,
        middle.wrapping_offset(t as isize),
    );
    last = ss_median3(
        Td,
        PA,
        last.wrapping_offset(-1 - (t << 1) as isize),
        last.wrapping_offset(-1 - t as isize),
        last.wrapping_offset(-1),
    );
    ss_median3(Td, PA, first, middle, last)
}

/* ------------------------------------------------------------------------ */

/// Port of `ss_partition`. Binary partition for substrings.
#[inline(always)]
///
/// # Safety
///
/// `T`/`Td` must be readable at every suffix position the comparison
/// reaches (inside `T[0..n]`); `PA` must point at the B* position array
/// (`PAb`) inside `SA`; every `first..last` (and `buf`) element range
/// must lie inside the `SA` allocation given to `divsufsort`.
/// Pointer steps use `wrapping_offset`, so only dereferenced
/// positions need to be in bounds; libdivsufsort keeps them in
/// bounds for every input (module-level note).
unsafe fn ss_partition(PA: *const i32, first: *mut i32, last: *mut i32, depth: i32) -> *mut i32 {
    let mut a: *mut i32;
    let mut b: *mut i32;
    let mut t: i32;
    a = first.wrapping_offset(-1);
    b = last;
    loop {
        loop {
            a = a.wrapping_offset(1);
            if !((a < b)
                && ((*PA.wrapping_offset(*a as isize) + depth) >= (*PA.wrapping_offset((*a + 1) as isize) + 1)))
            {
                break;
            }
            *a = !*a;
        }
        loop {
            b = b.wrapping_offset(-1);
            if !((a < b)
                && ((*PA.wrapping_offset(*b as isize) + depth) < (*PA.wrapping_offset((*b + 1) as isize) + 1)))
            {
                break;
            }
        }
        if b <= a {
            break;
        }
        t = !*b;
        *b = *a;
        *a = t;
    }
    if first < a {
        *first = !*first;
    }
    a
}

/// Port of `ss_mintrosort`. Multikey introsort for medium size groups.
///
/// # Safety
///
/// `T`/`Td` must be readable at every suffix position the comparison
/// reaches (inside `T[0..n]`); `PA` must point at the B* position array
/// (`PAb`) inside `SA`; every `first..last` (and `buf`) element range
/// must lie inside the `SA` allocation given to `divsufsort`.
/// Pointer steps use `wrapping_offset`, so only dereferenced
/// positions need to be in bounds; libdivsufsort keeps them in
/// bounds for every input (module-level note).
unsafe fn ss_mintrosort(
    T: *const u8,
    PA: *const i32,
    mut first: *mut i32,
    mut last: *mut i32,
    mut depth: i32,
) {
    #[derive(Clone, Copy)]
    struct StackEntry {
        a: *mut i32,
        b: *mut i32,
        c: i32,
        d: i32,
    }
    let mut stack = [StackEntry {
        a: core::ptr::null_mut(),
        b: core::ptr::null_mut(),
        c: 0,
        d: 0,
    }; SS_MISORT_STACKSIZE];
    let mut ssize: usize = 0;

    let mut a: *mut i32;
    let mut b: *mut i32;
    let mut c: *mut i32;
    let mut d: *mut i32;
    let mut e: *mut i32;
    let mut f: *mut i32;
    let mut s: i32;
    let mut t: i32;
    let mut limit: i32;
    let mut v: i32;
    let mut x: i32 = 0;

    // local Td reused inside the loop (declared here to mirror C scoping)
    macro_rules! stack_push {
        ($a:expr, $b:expr, $c:expr, $d:expr) => {{
            stack[ssize] = StackEntry {
                a: $a,
                b: $b,
                c: $c,
                d: $d,
            };
            ssize += 1;
        }};
    }
    macro_rules! stack_pop {
        ($a:ident, $b:ident, $c:ident, $d:ident) => {{
            if ssize == 0 {
                return;
            }
            ssize -= 1;
            $a = stack[ssize].a;
            $b = stack[ssize].b;
            $c = stack[ssize].c;
            $d = stack[ssize].d;
        }};
    }

    limit = ss_ilg(pdiff(last, first) as i32);
    loop {
        if (pdiff(last, first) as i32) <= SS_INSERTIONSORT_THRESHOLD {
            if 1 < pdiff(last, first) as i32 {
                ss_insertionsort(T, PA, first, last, depth);
            }
            stack_pop!(first, last, depth, limit);
            continue;
        }

        let Td = T.wrapping_offset(depth as isize);
        let prev_limit = limit;
        limit -= 1;
        if prev_limit == 0 {
            ss_heapsort(Td, PA, first, pdiff(last, first) as i32);
        }
        if limit < 0 {
            a = first.wrapping_offset(1);
            v = *Td.wrapping_offset(*PA.wrapping_offset(*first as isize) as isize) as i32;
            while a < last {
                x = *Td.wrapping_offset(*PA.wrapping_offset(*a as isize) as isize) as i32;
                if x != v {
                    if 1 < pdiff(a, first) as i32 {
                        break;
                    }
                    v = x;
                    first = a;
                }
                a = a.wrapping_offset(1);
            }
            if (*Td.wrapping_offset((*PA.wrapping_offset(*first as isize) - 1) as isize) as i32) < v {
                first = ss_partition(PA, first, a, depth);
            }
            if (pdiff(a, first) as i32) <= (pdiff(last, a) as i32) {
                if 1 < pdiff(a, first) as i32 {
                    stack_push!(a, last, depth, -1);
                    last = a;
                    depth += 1;
                    limit = ss_ilg(pdiff(a, first) as i32);
                } else {
                    first = a;
                    limit = -1;
                }
            } else if 1 < pdiff(last, a) as i32 {
                stack_push!(first, a, depth + 1, ss_ilg(pdiff(a, first) as i32));
                first = a;
                limit = -1;
            } else {
                last = a;
                depth += 1;
                limit = ss_ilg(pdiff(a, first) as i32);
            }
            continue;
        }

        /* choose pivot */
        a = ss_pivot(Td, PA, first, last);
        v = *Td.wrapping_offset(*PA.wrapping_offset(*a as isize) as isize) as i32;
        core::ptr::swap(first, a);

        /* partition */
        b = first;
        loop {
            b = b.wrapping_offset(1);
            if !(b < last) {
                break;
            }
            x = *Td.wrapping_offset(*PA.wrapping_offset(*b as isize) as isize) as i32;
            if x != v {
                break;
            }
        }
        a = b;
        if (a < last) && (x < v) {
            loop {
                b = b.wrapping_offset(1);
                if !(b < last) {
                    break;
                }
                x = *Td.wrapping_offset(*PA.wrapping_offset(*b as isize) as isize) as i32;
                if x > v {
                    break;
                }
                if x == v {
                    core::ptr::swap(b, a);
                    a = a.wrapping_offset(1);
                }
            }
        }
        c = last;
        loop {
            c = c.wrapping_offset(-1);
            if !(b < c) {
                break;
            }
            x = *Td.wrapping_offset(*PA.wrapping_offset(*c as isize) as isize) as i32;
            if x != v {
                break;
            }
        }
        d = c;
        if (b < d) && (x > v) {
            loop {
                c = c.wrapping_offset(-1);
                if !(b < c) {
                    break;
                }
                x = *Td.wrapping_offset(*PA.wrapping_offset(*c as isize) as isize) as i32;
                if x < v {
                    break;
                }
                if x == v {
                    core::ptr::swap(c, d);
                    d = d.wrapping_offset(-1);
                }
            }
        }
        while b < c {
            core::ptr::swap(b, c);
            loop {
                b = b.wrapping_offset(1);
                if !(b < c) {
                    break;
                }
                x = *Td.wrapping_offset(*PA.wrapping_offset(*b as isize) as isize) as i32;
                if x > v {
                    break;
                }
                if x == v {
                    core::ptr::swap(b, a);
                    a = a.wrapping_offset(1);
                }
            }
            loop {
                c = c.wrapping_offset(-1);
                if !(b < c) {
                    break;
                }
                x = *Td.wrapping_offset(*PA.wrapping_offset(*c as isize) as isize) as i32;
                if x < v {
                    break;
                }
                if x == v {
                    core::ptr::swap(c, d);
                    d = d.wrapping_offset(-1);
                }
            }
        }

        if a <= d {
            c = b.wrapping_offset(-1);

            s = pdiff(a, first) as i32;
            t = pdiff(b, a) as i32;
            if s > t {
                s = t;
            }
            e = first;
            f = b.wrapping_offset(-(s as isize));
            while 0 < s {
                core::ptr::swap(e, f);
                s -= 1;
                e = e.wrapping_offset(1);
                f = f.wrapping_offset(1);
            }
            s = pdiff(d, c) as i32;
            t = pdiff(last, d).wrapping_sub(1) as i32;
            if s > t {
                s = t;
            }
            e = b;
            f = last.wrapping_offset(-(s as isize));
            while 0 < s {
                core::ptr::swap(e, f);
                s -= 1;
                e = e.wrapping_offset(1);
                f = f.wrapping_offset(1);
            }

            a = first.wrapping_offset(pdiff(b, a));
            c = last.wrapping_offset(-(pdiff(d, c)));
            b = if v <= (*Td.wrapping_offset((*PA.wrapping_offset(*a as isize) - 1) as isize) as i32) {
                a
            } else {
                ss_partition(PA, a, c, depth)
            };

            if (pdiff(a, first) as i32) <= (pdiff(last, c) as i32) {
                if (pdiff(last, c) as i32) <= (pdiff(c, b) as i32) {
                    stack_push!(b, c, depth + 1, ss_ilg(pdiff(c, b) as i32));
                    stack_push!(c, last, depth, limit);
                    last = a;
                } else if (pdiff(a, first) as i32) <= (pdiff(c, b) as i32) {
                    stack_push!(c, last, depth, limit);
                    stack_push!(b, c, depth + 1, ss_ilg(pdiff(c, b) as i32));
                    last = a;
                } else {
                    stack_push!(c, last, depth, limit);
                    stack_push!(first, a, depth, limit);
                    first = b;
                    last = c;
                    depth += 1;
                    limit = ss_ilg(pdiff(c, b) as i32);
                }
            } else if (pdiff(a, first) as i32) <= (pdiff(c, b) as i32) {
                stack_push!(b, c, depth + 1, ss_ilg(pdiff(c, b) as i32));
                stack_push!(first, a, depth, limit);
                first = c;
            } else if (pdiff(last, c) as i32) <= (pdiff(c, b) as i32) {
                stack_push!(first, a, depth, limit);
                stack_push!(b, c, depth + 1, ss_ilg(pdiff(c, b) as i32));
                first = c;
            } else {
                stack_push!(first, a, depth, limit);
                stack_push!(c, last, depth, limit);
                first = b;
                last = c;
                depth += 1;
                limit = ss_ilg(pdiff(c, b) as i32);
            }
        } else {
            limit += 1;
            if (*Td.wrapping_offset((*PA.wrapping_offset(*first as isize) - 1) as isize) as i32) < v {
                first = ss_partition(PA, first, last, depth);
                limit = ss_ilg(pdiff(last, first) as i32);
            }
            depth += 1;
        }
    }
}

/* ------------------------------------------------------------------------ */

/// Port of `ss_blockswap`.
#[inline(always)]
///
/// # Safety
///
/// `a`, `b`, `first..last` must be element ranges inside one live `i32`
/// allocation (the `SA` array); `ss_blockswap`'s two `n`-element
/// ranges must not overlap partially in a way the C code does not
/// expect (it swaps element by element).
/// Pointer steps use `wrapping_offset`, so only dereferenced
/// positions need to be in bounds; libdivsufsort keeps them in
/// bounds for every input (module-level note).
unsafe fn ss_blockswap(mut a: *mut i32, mut b: *mut i32, mut n: i32) {
    let mut t: i32;
    while 0 < n {
        t = *a;
        *a = *b;
        *b = t;
        n -= 1;
        a = a.wrapping_offset(1);
        b = b.wrapping_offset(1);
    }
}

/// Port of `ss_rotate`.
#[inline(always)]
///
/// # Safety
///
/// `a`, `b`, `first..last` must be element ranges inside one live `i32`
/// allocation (the `SA` array); `ss_blockswap`'s two `n`-element
/// ranges must not overlap partially in a way the C code does not
/// expect (it swaps element by element).
/// Pointer steps use `wrapping_offset`, so only dereferenced
/// positions need to be in bounds; libdivsufsort keeps them in
/// bounds for every input (module-level note).
unsafe fn ss_rotate(mut first: *mut i32, middle: *mut i32, mut last: *mut i32) {
    let mut a: *mut i32;
    let mut b: *mut i32;
    let mut t: i32;
    let mut l: i32;
    let mut r: i32;
    l = pdiff(middle, first) as i32;
    r = pdiff(last, middle) as i32;
    while (0 < l) && (0 < r) {
        if l == r {
            ss_blockswap(first, middle, l);
            break;
        }
        if l < r {
            a = last.wrapping_offset(-1);
            b = middle.wrapping_offset(-1);
            t = *a;
            loop {
                // *a-- = *b, *b-- = *a;
                *a = *b;
                a = a.wrapping_offset(-1);
                *b = *a;
                b = b.wrapping_offset(-1);
                if b < first {
                    *a = t;
                    last = a;
                    r -= l + 1;
                    if r <= l {
                        break;
                    }
                    a = a.wrapping_offset(-1);
                    b = middle.wrapping_offset(-1);
                    t = *a;
                }
            }
        } else {
            a = first;
            b = middle;
            t = *a;
            loop {
                // *a++ = *b, *b++ = *a;
                *a = *b;
                a = a.wrapping_offset(1);
                *b = *a;
                b = b.wrapping_offset(1);
                if last <= b {
                    *a = t;
                    first = a.wrapping_offset(1);
                    l -= r + 1;
                    if l <= r {
                        break;
                    }
                    a = a.wrapping_offset(1);
                    b = middle;
                    t = *a;
                }
            }
        }
    }
}

/* ------------------------------------------------------------------------ */

/// Port of `ss_inplacemerge`.
///
/// # Safety
///
/// `T`/`Td` must be readable at every suffix position the comparison
/// reaches (inside `T[0..n]`); `PA` must point at the B* position array
/// (`PAb`) inside `SA`; every `first..last` (and `buf`) element range
/// must lie inside the `SA` allocation given to `divsufsort`.
/// Pointer steps use `wrapping_offset`, so only dereferenced
/// positions need to be in bounds; libdivsufsort keeps them in
/// bounds for every input (module-level note).
unsafe fn ss_inplacemerge(
    T: *const u8,
    PA: *const i32,
    first: *mut i32,
    mut middle: *mut i32,
    mut last: *mut i32,
    depth: i32,
) {
    let mut p: *const i32;
    let mut a: *mut i32;
    let mut b: *mut i32;
    let mut len: i32;
    let mut half: i32;
    let mut q: i32;
    let mut r: i32;
    let mut x: i32;

    loop {
        if *last.wrapping_offset(-1) < 0 {
            x = 1;
            p = PA.wrapping_offset((!*last.wrapping_offset(-1)) as isize);
        } else {
            x = 0;
            p = PA.wrapping_offset((*last.wrapping_offset(-1)) as isize);
        }
        a = first;
        len = pdiff(middle, first) as i32;
        half = len >> 1;
        r = -1;
        while 0 < len {
            b = a.wrapping_offset(half as isize);
            q = ss_compare(
                T,
                PA.wrapping_offset(if 0 <= *b { *b } else { !*b } as isize),
                p,
                depth,
            );
            if q < 0 {
                a = b.wrapping_offset(1);
                half -= (len & 1) ^ 1;
            } else {
                r = q;
            }
            len = half;
            half >>= 1;
        }
        if a < middle {
            if r == 0 {
                *a = !*a;
            }
            ss_rotate(a, middle, last);
            last = last.wrapping_offset(-(pdiff(middle, a)));
            middle = a;
            if first == middle {
                break;
            }
        }
        last = last.wrapping_offset(-1);
        if x != 0 {
            loop {
                last = last.wrapping_offset(-1);
                if !(*last < 0) {
                    break;
                }
            }
        }
        if middle == last {
            break;
        }
    }
}

/* ------------------------------------------------------------------------ */

/// Port of `ss_mergeforward`. Merge-forward with internal buffer.
///
/// # Safety
///
/// `T`/`Td` must be readable at every suffix position the comparison
/// reaches (inside `T[0..n]`); `PA` must point at the B* position array
/// (`PAb`) inside `SA`; every `first..last` (and `buf`) element range
/// must lie inside the `SA` allocation given to `divsufsort`.
/// Pointer steps use `wrapping_offset`, so only dereferenced
/// positions need to be in bounds; libdivsufsort keeps them in
/// bounds for every input (module-level note).
unsafe fn ss_mergeforward(
    T: *const u8,
    PA: *const i32,
    first: *mut i32,
    middle: *mut i32,
    last: *mut i32,
    buf: *mut i32,
    depth: i32,
) {
    let mut a: *mut i32;
    let mut b: *mut i32;
    let mut c: *mut i32;
    let bufend: *mut i32;
    let t: i32;
    let mut r: i32;

    bufend = buf.wrapping_offset(pdiff(middle, first)).wrapping_offset(-1);
    ss_blockswap(buf, first, pdiff(middle, first) as i32);

    a = first;
    t = *a;
    b = buf;
    c = middle;
    loop {
        r = ss_compare(T, PA.wrapping_offset(*b as isize), PA.wrapping_offset(*c as isize), depth);
        if r < 0 {
            loop {
                *a = *b;
                a = a.wrapping_offset(1);
                if bufend <= b {
                    *bufend = t;
                    return;
                }
                *b = *a;
                b = b.wrapping_offset(1);
                if !(*b < 0) {
                    break;
                }
            }
        } else if r > 0 {
            loop {
                *a = *c;
                a = a.wrapping_offset(1);
                *c = *a;
                c = c.wrapping_offset(1);
                if last <= c {
                    while b < bufend {
                        *a = *b;
                        a = a.wrapping_offset(1);
                        *b = *a;
                        b = b.wrapping_offset(1);
                    }
                    *a = *b;
                    *b = t;
                    return;
                }
                if !(*c < 0) {
                    break;
                }
            }
        } else {
            *c = !*c;
            loop {
                *a = *b;
                a = a.wrapping_offset(1);
                if bufend <= b {
                    *bufend = t;
                    return;
                }
                *b = *a;
                b = b.wrapping_offset(1);
                if !(*b < 0) {
                    break;
                }
            }
            loop {
                *a = *c;
                a = a.wrapping_offset(1);
                *c = *a;
                c = c.wrapping_offset(1);
                if last <= c {
                    while b < bufend {
                        *a = *b;
                        a = a.wrapping_offset(1);
                        *b = *a;
                        b = b.wrapping_offset(1);
                    }
                    *a = *b;
                    *b = t;
                    return;
                }
                if !(*c < 0) {
                    break;
                }
            }
        }
    }
}

/// Port of `ss_mergebackward`. Merge-backward with internal buffer.
///
/// # Safety
///
/// `T`/`Td` must be readable at every suffix position the comparison
/// reaches (inside `T[0..n]`); `PA` must point at the B* position array
/// (`PAb`) inside `SA`; every `first..last` (and `buf`) element range
/// must lie inside the `SA` allocation given to `divsufsort`.
/// Pointer steps use `wrapping_offset`, so only dereferenced
/// positions need to be in bounds; libdivsufsort keeps them in
/// bounds for every input (module-level note).
unsafe fn ss_mergebackward(
    T: *const u8,
    PA: *const i32,
    first: *mut i32,
    middle: *mut i32,
    last: *mut i32,
    buf: *mut i32,
    depth: i32,
) {
    let mut p1: *const i32;
    let mut p2: *const i32;
    let mut a: *mut i32;
    let mut b: *mut i32;
    let mut c: *mut i32;
    let bufend: *mut i32;
    let t: i32;
    let mut r: i32;
    let mut x: i32;

    bufend = buf.wrapping_offset(pdiff(last, middle)).wrapping_offset(-1);
    ss_blockswap(buf, middle, pdiff(last, middle) as i32);

    x = 0;
    if *bufend < 0 {
        p1 = PA.wrapping_offset((!*bufend) as isize);
        x |= 1;
    } else {
        p1 = PA.wrapping_offset((*bufend) as isize);
    }
    if *middle.wrapping_offset(-1) < 0 {
        p2 = PA.wrapping_offset((!*middle.wrapping_offset(-1)) as isize);
        x |= 2;
    } else {
        p2 = PA.wrapping_offset((*middle.wrapping_offset(-1)) as isize);
    }
    a = last.wrapping_offset(-1);
    t = *a;
    b = bufend;
    c = middle.wrapping_offset(-1);
    loop {
        r = ss_compare(T, p1, p2, depth);
        if 0 < r {
            if (x & 1) != 0 {
                loop {
                    *a = *b;
                    a = a.wrapping_offset(-1);
                    *b = *a;
                    b = b.wrapping_offset(-1);
                    if !(*b < 0) {
                        break;
                    }
                }
                x ^= 1;
            }
            *a = *b;
            a = a.wrapping_offset(-1);
            if b <= buf {
                *buf = t;
                break;
            }
            *b = *a;
            b = b.wrapping_offset(-1);
            if *b < 0 {
                p1 = PA.wrapping_offset((!*b) as isize);
                x |= 1;
            } else {
                p1 = PA.wrapping_offset((*b) as isize);
            }
        } else if r < 0 {
            if (x & 2) != 0 {
                loop {
                    *a = *c;
                    a = a.wrapping_offset(-1);
                    *c = *a;
                    c = c.wrapping_offset(-1);
                    if !(*c < 0) {
                        break;
                    }
                }
                x ^= 2;
            }
            *a = *c;
            a = a.wrapping_offset(-1);
            *c = *a;
            c = c.wrapping_offset(-1);
            if c < first {
                while buf < b {
                    *a = *b;
                    a = a.wrapping_offset(-1);
                    *b = *a;
                    b = b.wrapping_offset(-1);
                }
                *a = *b;
                *b = t;
                break;
            }
            if *c < 0 {
                p2 = PA.wrapping_offset((!*c) as isize);
                x |= 2;
            } else {
                p2 = PA.wrapping_offset((*c) as isize);
            }
        } else {
            if (x & 1) != 0 {
                loop {
                    *a = *b;
                    a = a.wrapping_offset(-1);
                    *b = *a;
                    b = b.wrapping_offset(-1);
                    if !(*b < 0) {
                        break;
                    }
                }
                x ^= 1;
            }
            *a = !*b;
            a = a.wrapping_offset(-1);
            if b <= buf {
                *buf = t;
                break;
            }
            *b = *a;
            b = b.wrapping_offset(-1);
            if (x & 2) != 0 {
                loop {
                    *a = *c;
                    a = a.wrapping_offset(-1);
                    *c = *a;
                    c = c.wrapping_offset(-1);
                    if !(*c < 0) {
                        break;
                    }
                }
                x ^= 2;
            }
            *a = *c;
            a = a.wrapping_offset(-1);
            *c = *a;
            c = c.wrapping_offset(-1);
            if c < first {
                while buf < b {
                    *a = *b;
                    a = a.wrapping_offset(-1);
                    *b = *a;
                    b = b.wrapping_offset(-1);
                }
                *a = *b;
                *b = t;
                break;
            }
            if *b < 0 {
                p1 = PA.wrapping_offset((!*b) as isize);
                x |= 1;
            } else {
                p1 = PA.wrapping_offset((*b) as isize);
            }
            if *c < 0 {
                p2 = PA.wrapping_offset((!*c) as isize);
                x |= 2;
            } else {
                p2 = PA.wrapping_offset((*c) as isize);
            }
        }
    }
}

#[inline(always)]
fn getidx(a: i32) -> i32 {
    if 0 <= a {
        a
    } else {
        !a
    }
}

/// Port of `ss_swapmerge`. D&C based merge.
///
/// # Safety
///
/// `T`/`Td` must be readable at every suffix position the comparison
/// reaches (inside `T[0..n]`); `PA` must point at the B* position array
/// (`PAb`) inside `SA`; every `first..last` (and `buf`) element range
/// must lie inside the `SA` allocation given to `divsufsort`.
/// Pointer steps use `wrapping_offset`, so only dereferenced
/// positions need to be in bounds; libdivsufsort keeps them in
/// bounds for every input (module-level note).
unsafe fn ss_swapmerge(
    T: *const u8,
    PA: *const i32,
    mut first: *mut i32,
    mut middle: *mut i32,
    mut last: *mut i32,
    buf: *mut i32,
    bufsize: i32,
    depth: i32,
) {
    #[derive(Clone, Copy)]
    struct StackEntry {
        a: *mut i32,
        b: *mut i32,
        c: *mut i32,
        d: i32,
    }
    let mut stack = [StackEntry {
        a: core::ptr::null_mut(),
        b: core::ptr::null_mut(),
        c: core::ptr::null_mut(),
        d: 0,
    }; SS_SMERGE_STACKSIZE];
    let mut ssize: usize = 0;

    let mut l: *mut i32;
    let mut r: *mut i32;
    let mut lm: *mut i32;
    let mut rm: *mut i32;
    let mut m: i32;
    let mut len: i32;
    let mut half: i32;
    let mut check: i32;
    let mut next: i32;

    // MERGE_CHECK(a, b, c)
    macro_rules! merge_check {
        ($a:expr, $b:expr, $c:expr) => {{
            let aa: *mut i32 = $a;
            let bb: *mut i32 = $b;
            let cc: i32 = $c;
            if ((cc & 1) != 0)
                || (((cc & 2) != 0)
                    && (ss_compare(
                        T,
                        PA.wrapping_offset(getidx(*aa.wrapping_offset(-1)) as isize),
                        PA.wrapping_offset(*aa as isize),
                        depth,
                    ) == 0))
            {
                *aa = !*aa;
            }
            if ((cc & 4) != 0)
                && (ss_compare(
                    T,
                    PA.wrapping_offset(getidx(*bb.wrapping_offset(-1)) as isize),
                    PA.wrapping_offset(*bb as isize),
                    depth,
                ) == 0)
            {
                *bb = !*bb;
            }
        }};
    }
    macro_rules! stack_push {
        ($a:expr, $b:expr, $c:expr, $d:expr) => {{
            stack[ssize] = StackEntry {
                a: $a,
                b: $b,
                c: $c,
                d: $d,
            };
            ssize += 1;
        }};
    }
    macro_rules! stack_pop {
        ($a:ident, $b:ident, $c:ident, $d:ident) => {{
            if ssize == 0 {
                return;
            }
            ssize -= 1;
            $a = stack[ssize].a;
            $b = stack[ssize].b;
            $c = stack[ssize].c;
            $d = stack[ssize].d;
        }};
    }

    check = 0;
    loop {
        if (pdiff(last, middle) as i32) <= bufsize {
            if (first < middle) && (middle < last) {
                ss_mergebackward(T, PA, first, middle, last, buf, depth);
            }
            merge_check!(first, last, check);
            stack_pop!(first, middle, last, check);
            continue;
        }

        if (pdiff(middle, first) as i32) <= bufsize {
            if first < middle {
                ss_mergeforward(T, PA, first, middle, last, buf, depth);
            }
            merge_check!(first, last, check);
            stack_pop!(first, middle, last, check);
            continue;
        }

        m = 0;
        len = core::cmp::min(
            pdiff(middle, first) as i32,
            pdiff(last, middle) as i32,
        );
        half = len >> 1;
        while 0 < len {
            if ss_compare(
                T,
                PA.wrapping_offset(getidx(*middle.wrapping_offset((m + half) as isize)) as isize),
                PA.wrapping_offset(getidx(*middle.wrapping_offset((-m - half - 1) as isize)) as isize),
                depth,
            ) < 0
            {
                m += half + 1;
                half -= (len & 1) ^ 1;
            }
            len = half;
            half >>= 1;
        }

        if 0 < m {
            lm = middle.wrapping_offset(-(m as isize));
            rm = middle.wrapping_offset(m as isize);
            ss_blockswap(lm, middle, m);
            l = middle;
            r = middle;
            next = 0;
            if rm < last {
                if *rm < 0 {
                    *rm = !*rm;
                    if first < lm {
                        loop {
                            l = l.wrapping_offset(-1);
                            if !(*l < 0) {
                                break;
                            }
                        }
                        next |= 4;
                    }
                    next |= 1;
                } else if first < lm {
                    while *r < 0 {
                        r = r.wrapping_offset(1);
                    }
                    next |= 2;
                }
            }

            if (pdiff(l, first) as i32) <= (pdiff(last, r) as i32) {
                stack_push!(r, rm, last, (next & 3) | (check & 4));
                middle = lm;
                last = l;
                check = (check & 3) | (next & 4);
            } else {
                if ((next & 2) != 0) && (r == middle) {
                    next ^= 6;
                }
                stack_push!(first, lm, l, (check & 3) | (next & 4));
                first = r;
                middle = rm;
                check = (next & 3) | (check & 4);
            }
        } else {
            if ss_compare(
                T,
                PA.wrapping_offset(getidx(*middle.wrapping_offset(-1)) as isize),
                PA.wrapping_offset(*middle as isize),
                depth,
            ) == 0
            {
                *middle = !*middle;
            }
            merge_check!(first, last, check);
            stack_pop!(first, middle, last, check);
        }
    }
}

/* ------------------------------------------------------------------------ */

/// Port of `sssort`. Substring sort.
#[allow(clippy::too_many_arguments)]
///
/// # Safety
///
/// `T`/`Td` must be readable at every suffix position the comparison
/// reaches (inside `T[0..n]`); `PA` must point at the B* position array
/// (`PAb`) inside `SA`; every `first..last` (and `buf`) element range
/// must lie inside the `SA` allocation given to `divsufsort`.
/// Pointer steps use `wrapping_offset`, so only dereferenced
/// positions need to be in bounds; libdivsufsort keeps them in
/// bounds for every input (module-level note).
unsafe fn sssort(
    T: *const u8,
    PA: *const i32,
    mut first: *mut i32,
    last: *mut i32,
    mut buf: *mut i32,
    mut bufsize: i32,
    depth: i32,
    n: i32,
    lastsuffix: i32,
) {
    let mut a: *mut i32;
    let mut b: *mut i32;
    let middle: *mut i32;
    let mut curbuf: *mut i32;
    let mut j: i32;
    let mut k: i32;
    let mut curbufsize: i32;
    let mut limit: i32;
    let mut i: i32;

    if lastsuffix != 0 {
        first = first.wrapping_offset(1);
    }

    if (bufsize < SS_BLOCKSIZE) && (bufsize < (pdiff(last, first) as i32)) && {
        limit = ss_isqrt(pdiff(last, first) as i32);
        bufsize < limit
    } {
        if SS_BLOCKSIZE < limit {
            limit = SS_BLOCKSIZE;
        }
        middle = last.wrapping_offset(-(limit as isize));
        buf = middle;
        bufsize = limit;
    } else {
        middle = last;
        limit = 0;
    }
    a = first;
    i = 0;
    while SS_BLOCKSIZE < (pdiff(middle, a) as i32) {
        ss_mintrosort(T, PA, a, a.wrapping_offset(SS_BLOCKSIZE as isize), depth);
        curbufsize = pdiff(last, a.wrapping_offset(SS_BLOCKSIZE as isize)) as i32;
        curbuf = a.wrapping_offset(SS_BLOCKSIZE as isize);
        if curbufsize <= bufsize {
            curbufsize = bufsize;
            curbuf = buf;
        }
        b = a;
        k = SS_BLOCKSIZE;
        j = i;
        while (j & 1) != 0 {
            ss_swapmerge(
                T,
                PA,
                b.wrapping_offset(-(k as isize)),
                b,
                b.wrapping_offset(k as isize),
                curbuf,
                curbufsize,
                depth,
            );
            b = b.wrapping_offset(-(k as isize));
            k <<= 1;
            j >>= 1;
        }
        a = a.wrapping_offset(SS_BLOCKSIZE as isize);
        i += 1;
    }
    ss_mintrosort(T, PA, a, middle, depth);
    k = SS_BLOCKSIZE;
    while i != 0 {
        if (i & 1) != 0 {
            ss_swapmerge(
                T,
                PA,
                a.wrapping_offset(-(k as isize)),
                a,
                middle,
                buf,
                bufsize,
                depth,
            );
            a = a.wrapping_offset(-(k as isize));
        }
        k <<= 1;
        i >>= 1;
    }
    if limit != 0 {
        ss_mintrosort(T, PA, middle, last, depth);
        ss_inplacemerge(T, PA, first, middle, last, depth);
    }

    if lastsuffix != 0 {
        /* Insert last type B* suffix. */
        let PAi: [i32; 2] = [*PA.wrapping_offset(*first.wrapping_offset(-1) as isize), n - 2];
        a = first;
        i = *first.wrapping_offset(-1);
        while (a < last)
            && ((*a < 0) || (0 < ss_compare(T, PAi.as_ptr(), PA.wrapping_offset(*a as isize), depth)))
        {
            *a.wrapping_offset(-1) = *a;
            a = a.wrapping_offset(1);
        }
        *a.wrapping_offset(-1) = i;
    }
}

/* ======================================================================== */
/* Suffix-array sort (tr_*)                                                  */
/* ======================================================================== */

/// Port of `tr_ilg`.
#[inline(always)]
fn tr_ilg(n: i32) -> i32 {
    if (n & 0xffff0000u32 as i32) != 0 {
        if (n & 0xff000000u32 as i32) != 0 {
            24 + lg_table[((n >> 24) & 0xff) as usize]
        } else {
            16 + lg_table[((n >> 16) & 0xff) as usize]
        }
    } else if (n & 0x0000ff00) != 0 {
        8 + lg_table[((n >> 8) & 0xff) as usize]
    } else {
        lg_table[((n >> 0) & 0xff) as usize]
    }
}

/// Port of `tr_insertionsort`. Simple insertionsort for small size groups.
///
/// # Safety
///
/// `ISAd` must point into the ISA region of `SA` such that every
/// `ISAd[SA[i]]` read for `i` in `first..last` is in bounds; every
/// `first..last` element range must lie inside the `SA` allocation.
/// Pointer steps use `wrapping_offset`, so only dereferenced
/// positions need to be in bounds; libdivsufsort keeps them in
/// bounds for every input (module-level note).
unsafe fn tr_insertionsort(ISAd: *const i32, first: *mut i32, last: *mut i32) {
    let mut a: *mut i32;
    let mut b: *mut i32;
    let mut t: i32;
    let mut r: i32;

    a = first.wrapping_offset(1);
    while a < last {
        t = *a;
        b = a.wrapping_offset(-1);
        loop {
            r = *ISAd.wrapping_offset(t as isize) - *ISAd.wrapping_offset(*b as isize);
            if !(0 > r) {
                break;
            }
            loop {
                *b.wrapping_offset(1) = *b;
                b = b.wrapping_offset(-1);
                if !((first <= b) && (*b < 0)) {
                    break;
                }
            }
            if b < first {
                break;
            }
        }
        if r == 0 {
            *b = !*b;
        }
        *b.wrapping_offset(1) = t;
        a = a.wrapping_offset(1);
    }
}

/* ------------------------------------------------------------------------ */

/// Port of `tr_fixdown`.
#[inline(always)]
///
/// # Safety
///
/// `ISAd` must point into the ISA region of `SA` such that every
/// `ISAd[SA[i]]` read for `i` in `first..last` is in bounds; every
/// `first..last` element range must lie inside the `SA` allocation.
/// Pointer steps use `wrapping_offset`, so only dereferenced
/// positions need to be in bounds; libdivsufsort keeps them in
/// bounds for every input (module-level note).
unsafe fn tr_fixdown(ISAd: *const i32, SA: *mut i32, mut i: i32, size: i32) {
    let mut j: i32;
    let mut k: i32;
    let v: i32;
    let c: i32;
    let mut d: i32;

    v = *SA.wrapping_offset(i as isize);
    c = *ISAd.wrapping_offset(v as isize);
    loop {
        j = 2 * i + 1;
        if !(j < size) {
            break;
        }
        k = j;
        j += 1;
        d = *ISAd.wrapping_offset(*SA.wrapping_offset(k as isize) as isize);
        let e = *ISAd.wrapping_offset(*SA.wrapping_offset(j as isize) as isize);
        if d < e {
            k = j;
            d = e;
        }
        if d <= c {
            break;
        }
        *SA.wrapping_offset(i as isize) = *SA.wrapping_offset(k as isize);
        i = k;
    }
    *SA.wrapping_offset(i as isize) = v;
}

/// Port of `tr_heapsort`. Simple top-down heapsort.
///
/// # Safety
///
/// `ISAd` must point into the ISA region of `SA` such that every
/// `ISAd[SA[i]]` read for `i` in `first..last` is in bounds; every
/// `first..last` element range must lie inside the `SA` allocation.
/// Pointer steps use `wrapping_offset`, so only dereferenced
/// positions need to be in bounds; libdivsufsort keeps them in
/// bounds for every input (module-level note).
unsafe fn tr_heapsort(ISAd: *const i32, SA: *mut i32, size: i32) {
    let mut i: i32;
    let mut m: i32;
    let mut t: i32;

    m = size;
    if (size % 2) == 0 {
        m -= 1;
        if (*ISAd.wrapping_offset(*SA.wrapping_offset((m / 2) as isize) as isize))
            < (*ISAd.wrapping_offset(*SA.wrapping_offset(m as isize) as isize))
        {
            t = *SA.wrapping_offset(m as isize);
            *SA.wrapping_offset(m as isize) = *SA.wrapping_offset((m / 2) as isize);
            *SA.wrapping_offset((m / 2) as isize) = t;
        }
    }

    i = m / 2 - 1;
    while 0 <= i {
        tr_fixdown(ISAd, SA, i, m);
        i -= 1;
    }
    if (size % 2) == 0 {
        t = *SA.wrapping_offset(0);
        *SA.wrapping_offset(0) = *SA.wrapping_offset(m as isize);
        *SA.wrapping_offset(m as isize) = t;
        tr_fixdown(ISAd, SA, 0, m);
    }
    i = m - 1;
    while 0 < i {
        t = *SA.wrapping_offset(0);
        *SA.wrapping_offset(0) = *SA.wrapping_offset(i as isize);
        tr_fixdown(ISAd, SA, 0, i);
        *SA.wrapping_offset(i as isize) = t;
        i -= 1;
    }
}

/* ------------------------------------------------------------------------ */

/// Port of `tr_median3`.
#[inline(always)]
///
/// # Safety
///
/// `ISAd` must point into the ISA region of `SA` such that every
/// `ISAd[SA[i]]` read for `i` in `first..last` is in bounds; every
/// `first..last` element range must lie inside the `SA` allocation.
/// Pointer steps use `wrapping_offset`, so only dereferenced
/// positions need to be in bounds; libdivsufsort keeps them in
/// bounds for every input (module-level note).
unsafe fn tr_median3(
    ISAd: *const i32,
    mut v1: *mut i32,
    mut v2: *mut i32,
    v3: *mut i32,
) -> *mut i32 {
    if *ISAd.wrapping_offset(*v1 as isize) > *ISAd.wrapping_offset(*v2 as isize) {
        core::mem::swap(&mut v1, &mut v2);
    }
    if *ISAd.wrapping_offset(*v2 as isize) > *ISAd.wrapping_offset(*v3 as isize) {
        if *ISAd.wrapping_offset(*v1 as isize) > *ISAd.wrapping_offset(*v3 as isize) {
            return v1;
        } else {
            return v3;
        }
    }
    v2
}

/// Port of `tr_median5`.
#[inline(always)]
///
/// # Safety
///
/// `ISAd` must point into the ISA region of `SA` such that every
/// `ISAd[SA[i]]` read for `i` in `first..last` is in bounds; every
/// `first..last` element range must lie inside the `SA` allocation.
/// Pointer steps use `wrapping_offset`, so only dereferenced
/// positions need to be in bounds; libdivsufsort keeps them in
/// bounds for every input (module-level note).
unsafe fn tr_median5(
    ISAd: *const i32,
    mut v1: *mut i32,
    mut v2: *mut i32,
    mut v3: *mut i32,
    mut v4: *mut i32,
    mut v5: *mut i32,
) -> *mut i32 {
    if *ISAd.wrapping_offset(*v2 as isize) > *ISAd.wrapping_offset(*v3 as isize) {
        core::mem::swap(&mut v2, &mut v3);
    }
    if *ISAd.wrapping_offset(*v4 as isize) > *ISAd.wrapping_offset(*v5 as isize) {
        core::mem::swap(&mut v4, &mut v5);
    }
    if *ISAd.wrapping_offset(*v2 as isize) > *ISAd.wrapping_offset(*v4 as isize) {
        core::mem::swap(&mut v2, &mut v4);
        core::mem::swap(&mut v3, &mut v5);
    }
    if *ISAd.wrapping_offset(*v1 as isize) > *ISAd.wrapping_offset(*v3 as isize) {
        core::mem::swap(&mut v1, &mut v3);
    }
    if *ISAd.wrapping_offset(*v1 as isize) > *ISAd.wrapping_offset(*v4 as isize) {
        core::mem::swap(&mut v1, &mut v4);
        core::mem::swap(&mut v3, &mut v5);
    }
    if *ISAd.wrapping_offset(*v3 as isize) > *ISAd.wrapping_offset(*v4 as isize) {
        return v4;
    }
    v3
}

/// Port of `tr_pivot`.
#[inline(always)]
///
/// # Safety
///
/// `ISAd` must point into the ISA region of `SA` such that every
/// `ISAd[SA[i]]` read for `i` in `first..last` is in bounds; every
/// `first..last` element range must lie inside the `SA` allocation.
/// Pointer steps use `wrapping_offset`, so only dereferenced
/// positions need to be in bounds; libdivsufsort keeps them in
/// bounds for every input (module-level note).
unsafe fn tr_pivot(ISAd: *const i32, mut first: *mut i32, mut last: *mut i32) -> *mut i32 {
    let mut middle: *mut i32;
    let mut t: i32;

    t = pdiff(last, first) as i32;
    middle = first.wrapping_offset((t / 2) as isize);

    if t <= 512 {
        if t <= 32 {
            return tr_median3(ISAd, first, middle, last.wrapping_offset(-1));
        } else {
            t >>= 2;
            return tr_median5(
                ISAd,
                first,
                first.wrapping_offset(t as isize),
                middle,
                last.wrapping_offset(-1 - t as isize),
                last.wrapping_offset(-1),
            );
        }
    }
    t >>= 3;
    first = tr_median3(
        ISAd,
        first,
        first.wrapping_offset(t as isize),
        first.wrapping_offset((t << 1) as isize),
    );
    middle = tr_median3(
        ISAd,
        middle.wrapping_offset(-(t as isize)),
        middle,
        middle.wrapping_offset(t as isize),
    );
    last = tr_median3(
        ISAd,
        last.wrapping_offset(-1 - (t << 1) as isize),
        last.wrapping_offset(-1 - t as isize),
        last.wrapping_offset(-1),
    );
    tr_median3(ISAd, first, middle, last)
}

/* ------------------------------------------------------------------------ */

/// Port of `trbudget_t`.
struct TrBudget {
    chance: i32,
    remain: i32,
    incval: i32,
    count: i32,
}

/// Port of `trbudget_init`.
#[inline(always)]
fn trbudget_init(budget: &mut TrBudget, chance: i32, incval: i32) {
    budget.chance = chance;
    budget.incval = incval;
    budget.remain = incval;
}

/// Port of `trbudget_check`.
#[inline(always)]
fn trbudget_check(budget: &mut TrBudget, size: i32) -> i32 {
    if size <= budget.remain {
        budget.remain -= size;
        return 1;
    }
    if budget.chance == 0 {
        budget.count += size;
        return 0;
    }
    budget.remain += budget.incval - size;
    budget.chance -= 1;
    1
}

/* ------------------------------------------------------------------------ */

/// Port of `tr_partition`. Returns `(*pa, *pb)`.
#[inline(always)]
///
/// # Safety
///
/// `ISAd` must point into the ISA region of `SA` such that every
/// `ISAd[SA[i]]` read for `i` in `first..last` is in bounds; every
/// `first..last` element range must lie inside the `SA` allocation.
/// Pointer steps use `wrapping_offset`, so only dereferenced
/// positions need to be in bounds; libdivsufsort keeps them in
/// bounds for every input (module-level note).
unsafe fn tr_partition(
    ISAd: *const i32,
    mut first: *mut i32,
    middle: *mut i32,
    mut last: *mut i32,
    v: i32,
) -> (*mut i32, *mut i32) {
    let mut a: *mut i32;
    let mut b: *mut i32;
    let mut c: *mut i32;
    let mut d: *mut i32;
    let mut e: *mut i32;
    let mut f: *mut i32;
    let mut t: i32;
    let mut s: i32;
    let mut x: i32 = 0;

    b = middle.wrapping_offset(-1);
    loop {
        b = b.wrapping_offset(1);
        if !(b < last) {
            break;
        }
        x = *ISAd.wrapping_offset(*b as isize);
        if x != v {
            break;
        }
    }
    a = b;
    if (a < last) && (x < v) {
        loop {
            b = b.wrapping_offset(1);
            if !(b < last) {
                break;
            }
            x = *ISAd.wrapping_offset(*b as isize);
            if x > v {
                break;
            }
            if x == v {
                core::ptr::swap(b, a);
                a = a.wrapping_offset(1);
            }
        }
    }
    c = last;
    loop {
        c = c.wrapping_offset(-1);
        if !(b < c) {
            break;
        }
        x = *ISAd.wrapping_offset(*c as isize);
        if x != v {
            break;
        }
    }
    d = c;
    if (b < d) && (x > v) {
        loop {
            c = c.wrapping_offset(-1);
            if !(b < c) {
                break;
            }
            x = *ISAd.wrapping_offset(*c as isize);
            if x < v {
                break;
            }
            if x == v {
                core::ptr::swap(c, d);
                d = d.wrapping_offset(-1);
            }
        }
    }
    while b < c {
        core::ptr::swap(b, c);
        loop {
            b = b.wrapping_offset(1);
            if !(b < c) {
                break;
            }
            x = *ISAd.wrapping_offset(*b as isize);
            if x > v {
                break;
            }
            if x == v {
                core::ptr::swap(b, a);
                a = a.wrapping_offset(1);
            }
        }
        loop {
            c = c.wrapping_offset(-1);
            if !(b < c) {
                break;
            }
            x = *ISAd.wrapping_offset(*c as isize);
            if x < v {
                break;
            }
            if x == v {
                core::ptr::swap(c, d);
                d = d.wrapping_offset(-1);
            }
        }
    }

    if a <= d {
        c = b.wrapping_offset(-1);
        s = pdiff(a, first) as i32;
        t = pdiff(b, a) as i32;
        if s > t {
            s = t;
        }
        e = first;
        f = b.wrapping_offset(-(s as isize));
        while 0 < s {
            core::ptr::swap(e, f);
            s -= 1;
            e = e.wrapping_offset(1);
            f = f.wrapping_offset(1);
        }
        s = pdiff(d, c) as i32;
        t = (pdiff(last, d) - 1) as i32;
        if s > t {
            s = t;
        }
        e = b;
        f = last.wrapping_offset(-(s as isize));
        while 0 < s {
            core::ptr::swap(e, f);
            s -= 1;
            e = e.wrapping_offset(1);
            f = f.wrapping_offset(1);
        }
        first = first.wrapping_offset(pdiff(b, a));
        last = last.wrapping_offset(-(pdiff(d, c)));
    }
    (first, last)
}

/// Port of `tr_copy`.
///
/// # Safety
///
/// `ISAd` must point into the ISA region of `SA` such that every
/// `ISAd[SA[i]]` read for `i` in `first..last` is in bounds; every
/// `first..last` element range must lie inside the `SA` allocation.
/// Pointer steps use `wrapping_offset`, so only dereferenced
/// positions need to be in bounds; libdivsufsort keeps them in
/// bounds for every input (module-level note).
unsafe fn tr_copy(
    ISA: *mut i32,
    SA: *const i32,
    first: *mut i32,
    a: *mut i32,
    b: *mut i32,
    last: *mut i32,
    depth: i32,
) {
    let mut c: *mut i32;
    let mut d: *mut i32;
    let e: *mut i32;
    let mut s: i32;
    let v: i32;

    v = (pdiff(b, SA) - 1) as i32;
    c = first;
    d = a.wrapping_offset(-1);
    while c <= d {
        s = *c - depth;
        if (0 <= s) && (*ISA.wrapping_offset(s as isize) == v) {
            d = d.wrapping_offset(1);
            *d = s;
            *ISA.wrapping_offset(s as isize) = pdiff(d, SA) as i32;
        }
        c = c.wrapping_offset(1);
    }
    c = last.wrapping_offset(-1);
    e = d.wrapping_offset(1);
    d = b;
    while e < d {
        s = *c - depth;
        if (0 <= s) && (*ISA.wrapping_offset(s as isize) == v) {
            d = d.wrapping_offset(-1);
            *d = s;
            *ISA.wrapping_offset(s as isize) = pdiff(d, SA) as i32;
        }
        c = c.wrapping_offset(-1);
    }
}

/// Port of `tr_partialcopy`.
///
/// # Safety
///
/// `ISAd` must point into the ISA region of `SA` such that every
/// `ISAd[SA[i]]` read for `i` in `first..last` is in bounds; every
/// `first..last` element range must lie inside the `SA` allocation.
/// Pointer steps use `wrapping_offset`, so only dereferenced
/// positions need to be in bounds; libdivsufsort keeps them in
/// bounds for every input (module-level note).
unsafe fn tr_partialcopy(
    ISA: *mut i32,
    SA: *const i32,
    first: *mut i32,
    a: *mut i32,
    b: *mut i32,
    last: *mut i32,
    depth: i32,
) {
    let mut c: *mut i32;
    let mut d: *mut i32;
    let mut e: *mut i32;
    let mut s: i32;
    let v: i32;
    let mut rank: i32;
    let mut lastrank: i32;
    let mut newrank: i32 = -1;

    v = (pdiff(b, SA) - 1) as i32;
    lastrank = -1;
    c = first;
    d = a.wrapping_offset(-1);
    while c <= d {
        s = *c - depth;
        if (0 <= s) && (*ISA.wrapping_offset(s as isize) == v) {
            d = d.wrapping_offset(1);
            *d = s;
            rank = *ISA.wrapping_offset((s + depth) as isize);
            if lastrank != rank {
                lastrank = rank;
                newrank = pdiff(d, SA) as i32;
            }
            *ISA.wrapping_offset(s as isize) = newrank;
        }
        c = c.wrapping_offset(1);
    }

    lastrank = -1;
    e = d;
    while first <= e {
        rank = *ISA.wrapping_offset(*e as isize);
        if lastrank != rank {
            lastrank = rank;
            newrank = pdiff(e, SA) as i32;
        }
        if newrank != rank {
            *ISA.wrapping_offset(*e as isize) = newrank;
        }
        e = e.wrapping_offset(-1);
    }

    lastrank = -1;
    c = last.wrapping_offset(-1);
    e = d.wrapping_offset(1);
    d = b;
    while e < d {
        s = *c - depth;
        if (0 <= s) && (*ISA.wrapping_offset(s as isize) == v) {
            d = d.wrapping_offset(-1);
            *d = s;
            rank = *ISA.wrapping_offset((s + depth) as isize);
            if lastrank != rank {
                lastrank = rank;
                newrank = pdiff(d, SA) as i32;
            }
            *ISA.wrapping_offset(s as isize) = newrank;
        }
        c = c.wrapping_offset(-1);
    }
}

/// Port of `tr_introsort`.
///
/// # Safety
///
/// `ISAd` must point into the ISA region of `SA` such that every
/// `ISAd[SA[i]]` read for `i` in `first..last` is in bounds; every
/// `first..last` element range must lie inside the `SA` allocation.
/// Pointer steps use `wrapping_offset`, so only dereferenced
/// positions need to be in bounds; libdivsufsort keeps them in
/// bounds for every input (module-level note).
unsafe fn tr_introsort(
    ISA: *mut i32,
    mut ISAd: *const i32,
    SA: *mut i32,
    mut first: *mut i32,
    mut last: *mut i32,
    budget: &mut TrBudget,
) {
    #[derive(Clone, Copy)]
    struct StackEntry {
        a: *const i32,
        b: *mut i32,
        c: *mut i32,
        d: i32,
        e: i32,
    }
    let mut stack = [StackEntry {
        a: core::ptr::null(),
        b: core::ptr::null_mut(),
        c: core::ptr::null_mut(),
        d: 0,
        e: 0,
    }; TR_STACKSIZE];
    let mut ssize: usize = 0;

    let mut a: *mut i32;
    let mut b: *mut i32;
    let mut c: *mut i32;
    let mut v: i32;
    let mut x: i32;
    let incr: i32 = pdiff(ISAd, ISA as *const i32) as i32;
    let mut limit: i32;
    let mut next: i32;
    let mut trlink: i32 = -1;

    macro_rules! stack_push5 {
        ($a:expr, $b:expr, $c:expr, $d:expr, $e:expr) => {{
            stack[ssize] = StackEntry {
                a: $a,
                b: $b,
                c: $c,
                d: $d,
                e: $e,
            };
            ssize += 1;
        }};
    }
    macro_rules! stack_pop5 {
        ($a:ident, $b:ident, $c:ident, $d:ident, $e:ident) => {{
            if ssize == 0 {
                return;
            }
            ssize -= 1;
            $a = stack[ssize].a;
            $b = stack[ssize].b;
            $c = stack[ssize].c;
            $d = stack[ssize].d;
            $e = stack[ssize].e;
        }};
    }

    limit = tr_ilg(pdiff(last, first) as i32);
    loop {
        if limit < 0 {
            if limit == -1 {
                /* tandem repeat partition */
                let (na, nb) = tr_partition(
                    ISAd.wrapping_offset(-(incr as isize)),
                    first,
                    first,
                    last,
                    (pdiff(last, SA) - 1) as i32,
                );
                a = na;
                b = nb;

                /* update ranks */
                if a < last {
                    c = first;
                    v = (pdiff(a, SA) - 1) as i32;
                    while c < a {
                        *ISA.wrapping_offset(*c as isize) = v;
                        c = c.wrapping_offset(1);
                    }
                }
                if b < last {
                    c = a;
                    v = (pdiff(b, SA) - 1) as i32;
                    while c < b {
                        *ISA.wrapping_offset(*c as isize) = v;
                        c = c.wrapping_offset(1);
                    }
                }

                /* push */
                if 1 < pdiff(b, a) as i32 {
                    stack_push5!(core::ptr::null(), a, b, 0, 0);
                    stack_push5!(ISAd.wrapping_offset(-(incr as isize)), first, last, -2, trlink);
                    trlink = ssize as i32 - 2;
                }
                if (pdiff(a, first) as i32) <= (pdiff(last, b) as i32) {
                    if 1 < pdiff(a, first) as i32 {
                        stack_push5!(ISAd, b, last, tr_ilg(pdiff(last, b) as i32), trlink);
                        last = a;
                        limit = tr_ilg(pdiff(a, first) as i32);
                    } else if 1 < pdiff(last, b) as i32 {
                        first = b;
                        limit = tr_ilg(pdiff(last, b) as i32);
                    } else {
                        stack_pop5!(ISAd, first, last, limit, trlink);
                    }
                } else if 1 < pdiff(last, b) as i32 {
                    stack_push5!(ISAd, first, a, tr_ilg(pdiff(a, first) as i32), trlink);
                    first = b;
                    limit = tr_ilg(pdiff(last, b) as i32);
                } else if 1 < pdiff(a, first) as i32 {
                    last = a;
                    limit = tr_ilg(pdiff(a, first) as i32);
                } else {
                    stack_pop5!(ISAd, first, last, limit, trlink);
                }
            } else if limit == -2 {
                /* tandem repeat copy */
                ssize -= 1;
                a = stack[ssize].b;
                b = stack[ssize].c;
                if stack[ssize].d == 0 {
                    tr_copy(
                        ISA,
                        SA,
                        first,
                        a,
                        b,
                        last,
                        pdiff(ISAd, ISA as *const i32) as i32,
                    );
                } else {
                    if 0 <= trlink {
                        stack[trlink as usize].d = -1;
                    }
                    tr_partialcopy(
                        ISA,
                        SA,
                        first,
                        a,
                        b,
                        last,
                        pdiff(ISAd, ISA as *const i32) as i32,
                    );
                }
                stack_pop5!(ISAd, first, last, limit, trlink);
            } else {
                /* sorted partition */
                if 0 <= *first {
                    a = first;
                    loop {
                        *ISA.wrapping_offset(*a as isize) = pdiff(a, SA) as i32;
                        a = a.wrapping_offset(1);
                        if !((a < last) && (0 <= *a)) {
                            break;
                        }
                    }
                    first = a;
                }
                if first < last {
                    a = first;
                    loop {
                        *a = !*a;
                        a = a.wrapping_offset(1);
                        if !(*a < 0) {
                            break;
                        }
                    }
                    next = if *ISA.wrapping_offset(*a as isize) != *ISAd.wrapping_offset(*a as isize) {
                        tr_ilg((pdiff(a, first) + 1) as i32)
                    } else {
                        -1
                    };
                    a = a.wrapping_offset(1);
                    if a < last {
                        b = first;
                        v = (pdiff(a, SA) - 1) as i32;
                        while b < a {
                            *ISA.wrapping_offset(*b as isize) = v;
                            b = b.wrapping_offset(1);
                        }
                    }

                    /* push */
                    if trbudget_check(budget, pdiff(a, first) as i32) != 0 {
                        if (pdiff(a, first) as i32) <= (pdiff(last, a) as i32) {
                            stack_push5!(ISAd, a, last, -3, trlink);
                            ISAd = ISAd.wrapping_offset(incr as isize);
                            last = a;
                            limit = next;
                        } else if 1 < pdiff(last, a) as i32 {
                            stack_push5!(ISAd.wrapping_offset(incr as isize), first, a, next, trlink);
                            first = a;
                            limit = -3;
                        } else {
                            ISAd = ISAd.wrapping_offset(incr as isize);
                            last = a;
                            limit = next;
                        }
                    } else {
                        if 0 <= trlink {
                            stack[trlink as usize].d = -1;
                        }
                        if 1 < pdiff(last, a) as i32 {
                            first = a;
                            limit = -3;
                        } else {
                            stack_pop5!(ISAd, first, last, limit, trlink);
                        }
                    }
                } else {
                    stack_pop5!(ISAd, first, last, limit, trlink);
                }
            }
            continue;
        }

        if (pdiff(last, first) as i32) <= TR_INSERTIONSORT_THRESHOLD {
            tr_insertionsort(ISAd, first, last);
            limit = -3;
            continue;
        }

        let prev_limit = limit;
        limit -= 1;
        if prev_limit == 0 {
            tr_heapsort(ISAd, first, pdiff(last, first) as i32);
            a = last.wrapping_offset(-1);
            while first < a {
                x = *ISAd.wrapping_offset(*a as isize);
                b = a.wrapping_offset(-1);
                while (first <= b) && (*ISAd.wrapping_offset(*b as isize) == x) {
                    *b = !*b;
                    b = b.wrapping_offset(-1);
                }
                a = b;
            }
            limit = -3;
            continue;
        }

        /* choose pivot */
        a = tr_pivot(ISAd, first, last);
        core::ptr::swap(first, a);
        v = *ISAd.wrapping_offset(*first as isize);

        /* partition */
        let (na, nb) = tr_partition(ISAd, first, first.wrapping_offset(1), last, v);
        a = na;
        b = nb;
        if (pdiff(last, first) as i32) != (pdiff(b, a) as i32) {
            next = if *ISA.wrapping_offset(*a as isize) != v {
                tr_ilg(pdiff(b, a) as i32)
            } else {
                -1
            };

            /* update ranks */
            c = first;
            v = (pdiff(a, SA) - 1) as i32;
            while c < a {
                *ISA.wrapping_offset(*c as isize) = v;
                c = c.wrapping_offset(1);
            }
            if b < last {
                c = a;
                v = (pdiff(b, SA) - 1) as i32;
                while c < b {
                    *ISA.wrapping_offset(*c as isize) = v;
                    c = c.wrapping_offset(1);
                }
            }

            /* push */
            if (1 < pdiff(b, a) as i32)
                && (trbudget_check(budget, pdiff(b, a) as i32) != 0)
            {
                if (pdiff(a, first) as i32) <= (pdiff(last, b) as i32) {
                    if (pdiff(last, b) as i32) <= (pdiff(b, a) as i32) {
                        if 1 < pdiff(a, first) as i32 {
                            stack_push5!(ISAd.wrapping_offset(incr as isize), a, b, next, trlink);
                            stack_push5!(ISAd, b, last, limit, trlink);
                            last = a;
                        } else if 1 < pdiff(last, b) as i32 {
                            stack_push5!(ISAd.wrapping_offset(incr as isize), a, b, next, trlink);
                            first = b;
                        } else {
                            ISAd = ISAd.wrapping_offset(incr as isize);
                            first = a;
                            last = b;
                            limit = next;
                        }
                    } else if (pdiff(a, first) as i32) <= (pdiff(b, a) as i32) {
                        if 1 < pdiff(a, first) as i32 {
                            stack_push5!(ISAd, b, last, limit, trlink);
                            stack_push5!(ISAd.wrapping_offset(incr as isize), a, b, next, trlink);
                            last = a;
                        } else {
                            stack_push5!(ISAd, b, last, limit, trlink);
                            ISAd = ISAd.wrapping_offset(incr as isize);
                            first = a;
                            last = b;
                            limit = next;
                        }
                    } else {
                        stack_push5!(ISAd, b, last, limit, trlink);
                        stack_push5!(ISAd, first, a, limit, trlink);
                        ISAd = ISAd.wrapping_offset(incr as isize);
                        first = a;
                        last = b;
                        limit = next;
                    }
                } else if (pdiff(a, first) as i32) <= (pdiff(b, a) as i32) {
                    if 1 < pdiff(last, b) as i32 {
                        stack_push5!(ISAd.wrapping_offset(incr as isize), a, b, next, trlink);
                        stack_push5!(ISAd, first, a, limit, trlink);
                        first = b;
                    } else if 1 < pdiff(a, first) as i32 {
                        stack_push5!(ISAd.wrapping_offset(incr as isize), a, b, next, trlink);
                        last = a;
                    } else {
                        ISAd = ISAd.wrapping_offset(incr as isize);
                        first = a;
                        last = b;
                        limit = next;
                    }
                } else if (pdiff(last, b) as i32) <= (pdiff(b, a) as i32) {
                    if 1 < pdiff(last, b) as i32 {
                        stack_push5!(ISAd, first, a, limit, trlink);
                        stack_push5!(ISAd.wrapping_offset(incr as isize), a, b, next, trlink);
                        first = b;
                    } else {
                        stack_push5!(ISAd, first, a, limit, trlink);
                        ISAd = ISAd.wrapping_offset(incr as isize);
                        first = a;
                        last = b;
                        limit = next;
                    }
                } else {
                    stack_push5!(ISAd, first, a, limit, trlink);
                    stack_push5!(ISAd, b, last, limit, trlink);
                    ISAd = ISAd.wrapping_offset(incr as isize);
                    first = a;
                    last = b;
                    limit = next;
                }
            } else {
                if (1 < pdiff(b, a) as i32) && (0 <= trlink) {
                    stack[trlink as usize].d = -1;
                }
                if (pdiff(a, first) as i32) <= (pdiff(last, b) as i32) {
                    if 1 < pdiff(a, first) as i32 {
                        stack_push5!(ISAd, b, last, limit, trlink);
                        last = a;
                    } else if 1 < pdiff(last, b) as i32 {
                        first = b;
                    } else {
                        stack_pop5!(ISAd, first, last, limit, trlink);
                    }
                } else if 1 < pdiff(last, b) as i32 {
                    stack_push5!(ISAd, first, a, limit, trlink);
                    first = b;
                } else if 1 < pdiff(a, first) as i32 {
                    last = a;
                } else {
                    stack_pop5!(ISAd, first, last, limit, trlink);
                }
            }
        } else if trbudget_check(budget, pdiff(last, first) as i32) != 0 {
            limit = tr_ilg(pdiff(last, first) as i32);
            ISAd = ISAd.wrapping_offset(incr as isize);
        } else {
            if 0 <= trlink {
                stack[trlink as usize].d = -1;
            }
            stack_pop5!(ISAd, first, last, limit, trlink);
        }
    }
}

/* ------------------------------------------------------------------------ */

/// Port of `trsort`. Tandem repeat sort.
///
/// # Safety
///
/// `ISAd` must point into the ISA region of `SA` such that every
/// `ISAd[SA[i]]` read for `i` in `first..last` is in bounds; every
/// `first..last` element range must lie inside the `SA` allocation.
/// Pointer steps use `wrapping_offset`, so only dereferenced
/// positions need to be in bounds; libdivsufsort keeps them in
/// bounds for every input (module-level note).
unsafe fn trsort(ISA: *mut i32, SA: *mut i32, n: i32, depth: i32) {
    let mut ISAd: *mut i32;
    let mut first: *mut i32;
    let mut last: *mut i32;
    let mut budget = TrBudget {
        chance: 0,
        remain: 0,
        incval: 0,
        count: 0,
    };
    let mut t: i32;
    let mut skip: i32;
    let mut unsorted: i32;

    trbudget_init(&mut budget, tr_ilg(n) * 2 / 3, n);
    ISAd = ISA.wrapping_offset(depth as isize);
    // `*SA` is rewritten through raw pointers inside the loop; clippy
    // cannot see that.
    #[allow(clippy::while_immutable_condition)]
    while -n < *SA {
        first = SA;
        skip = 0;
        unsorted = 0;
        loop {
            t = *first;
            if t < 0 {
                first = first.wrapping_offset(-(t as isize));
                skip += t;
            } else {
                if skip != 0 {
                    *first.wrapping_offset(skip as isize) = skip;
                    skip = 0;
                }
                last = SA.wrapping_offset((*ISA.wrapping_offset(t as isize) + 1) as isize);
                if 1 < pdiff(last, first) as i32 {
                    budget.count = 0;
                    tr_introsort(ISA, ISAd as *const i32, SA, first, last, &mut budget);
                    if budget.count != 0 {
                        unsorted += budget.count;
                    } else {
                        skip = pdiff(first, last) as i32;
                    }
                } else if (pdiff(last, first) as i32) == 1 {
                    skip = -1;
                }
                first = last;
            }
            if !(first < SA.wrapping_offset(n as isize)) {
                break;
            }
        }
        if skip != 0 {
            *first.wrapping_offset(skip as isize) = skip;
        }
        if unsorted == 0 {
            break;
        }
        // ISAd += ISAd - ISA
        ISAd = ISAd.wrapping_offset(pdiff(ISAd, ISA as *const i32));
    }
}

/* ======================================================================== */
/* Construction                                                              */
/* ======================================================================== */

/// Port of `sort_typeBstar`. Sorts suffixes of type B*; returns `m`.
/// (`openMP` is dropped — `LIBBSC_OPENMP` is not defined in zstd.)
///
/// # Safety
///
/// `T` must be valid for `n` reads, `SA` for `n` reads and writes,
/// `bucket_A`/`bucket_B` for `BUCKET_A_SIZE`/`BUCKET_B_SIZE` reads and
/// writes, the allocations must not overlap, and `n >= 2`.
/// Pointer steps use `wrapping_offset`, so only dereferenced
/// positions need to be in bounds; libdivsufsort keeps them in
/// bounds for every input (module-level note).
unsafe fn sort_typeBstar(
    T: *const u8,
    SA: *mut i32,
    bucket_A: *mut i32,
    bucket_B: *mut i32,
    n: i32,
) -> i32 {
    let PAb: *mut i32;
    let ISAb: *mut i32;
    let buf: *mut i32;
    let mut i: i32;
    let mut j: i32;
    let mut k: i32;
    let mut t: i32;
    let mut m: i32;
    let bufsize: i32;
    let mut c0: i32;
    let mut c1: i32;

    // BUCKET_A(c0)        -> *bucket_A.wrapping_offset(c0)
    // BUCKET_B(c0, c1)    -> *bucket_B.wrapping_offset((c1 << 8) | c0)
    // BUCKET_BSTAR(c0,c1) -> *bucket_B.wrapping_offset((c0 << 8) | c1)
    macro_rules! BUCKET_A {
        ($c0:expr) => {
            *bucket_A.wrapping_offset(($c0) as isize)
        };
    }
    macro_rules! BUCKET_B {
        ($c0:expr, $c1:expr) => {
            *bucket_B.wrapping_offset(bucket_b_idx($c0, $c1) as isize)
        };
    }
    macro_rules! BUCKET_BSTAR {
        ($c0:expr, $c1:expr) => {
            *bucket_B.wrapping_offset(bucket_bstar_idx($c0, $c1) as isize)
        };
    }

    /* Initialize bucket arrays. */
    i = 0;
    while i < BUCKET_A_SIZE as i32 {
        *bucket_A.wrapping_offset(i as isize) = 0;
        i += 1;
    }
    i = 0;
    while i < BUCKET_B_SIZE as i32 {
        *bucket_B.wrapping_offset(i as isize) = 0;
        i += 1;
    }

    /* Count the number of occurrences of the first one or two characters of
    each type A, B and B* suffix. */
    i = n - 1;
    m = n;
    c0 = *T.wrapping_offset((n - 1) as isize) as i32;
    while 0 <= i {
        /* type A suffix. */
        loop {
            c1 = c0;
            BUCKET_A!(c1) += 1;
            i -= 1;
            if !((0 <= i) && {
                c0 = *T.wrapping_offset(i as isize) as i32;
                c0 >= c1
            }) {
                break;
            }
        }
        if 0 <= i {
            /* type B* suffix. */
            BUCKET_BSTAR!(c0, c1) += 1;
            m -= 1;
            *SA.wrapping_offset(m as isize) = i;
            /* type B suffix. */
            i -= 1;
            c1 = c0;
            while (0 <= i) && {
                c0 = *T.wrapping_offset(i as isize) as i32;
                c0 <= c1
            } {
                BUCKET_B!(c0, c1) += 1;
                i -= 1;
                c1 = c0;
            }
        }
    }
    m = n - m;

    /* Calculate the index of start/end point of each bucket. */
    c0 = 0;
    i = 0;
    j = 0;
    while c0 < ALPHABET_SIZE {
        t = i + BUCKET_A!(c0);
        BUCKET_A!(c0) = i + j; /* start point */
        i = t + BUCKET_B!(c0, c0);
        c1 = c0 + 1;
        while c1 < ALPHABET_SIZE {
            j += BUCKET_BSTAR!(c0, c1);
            BUCKET_BSTAR!(c0, c1) = j; /* end point */
            i += BUCKET_B!(c0, c1);
            c1 += 1;
        }
        c0 += 1;
    }

    if 0 < m {
        /* Sort the type B* suffixes by their first two characters. */
        PAb = SA.wrapping_offset((n - m) as isize);
        ISAb = SA.wrapping_offset(m as isize);
        i = m - 2;
        while 0 <= i {
            t = *PAb.wrapping_offset(i as isize);
            c0 = *T.wrapping_offset(t as isize) as i32;
            c1 = *T.wrapping_offset((t + 1) as isize) as i32;
            BUCKET_BSTAR!(c0, c1) -= 1;
            *SA.wrapping_offset(BUCKET_BSTAR!(c0, c1) as isize) = i;
            i -= 1;
        }
        t = *PAb.wrapping_offset((m - 1) as isize);
        c0 = *T.wrapping_offset(t as isize) as i32;
        c1 = *T.wrapping_offset((t + 1) as isize) as i32;
        BUCKET_BSTAR!(c0, c1) -= 1;
        *SA.wrapping_offset(BUCKET_BSTAR!(c0, c1) as isize) = m - 1;

        /* Sort the type B* substrings using sssort. */
        buf = SA.wrapping_offset(m as isize);
        bufsize = n - (2 * m);
        c0 = ALPHABET_SIZE - 2;
        j = m;
        while 0 < j {
            c1 = ALPHABET_SIZE - 1;
            while c0 < c1 {
                i = BUCKET_BSTAR!(c0, c1);
                if 1 < (j - i) {
                    sssort(
                        T,
                        PAb,
                        SA.wrapping_offset(i as isize),
                        SA.wrapping_offset(j as isize),
                        buf,
                        bufsize,
                        2,
                        n,
                        (*SA.wrapping_offset(i as isize) == (m - 1)) as i32,
                    );
                }
                j = i;
                c1 -= 1;
            }
            c0 -= 1;
        }

        /* Compute ranks of type B* substrings. */
        i = m - 1;
        while 0 <= i {
            if 0 <= *SA.wrapping_offset(i as isize) {
                j = i;
                loop {
                    *ISAb.wrapping_offset(*SA.wrapping_offset(i as isize) as isize) = i;
                    i -= 1;
                    if !((0 <= i) && (0 <= *SA.wrapping_offset(i as isize))) {
                        break;
                    }
                }
                *SA.wrapping_offset((i + 1) as isize) = i - j;
                if i <= 0 {
                    break;
                }
            }
            j = i;
            loop {
                *SA.wrapping_offset(i as isize) = !*SA.wrapping_offset(i as isize);
                *ISAb.wrapping_offset(*SA.wrapping_offset(i as isize) as isize) = j;
                i -= 1;
                if !(*SA.wrapping_offset(i as isize) < 0) {
                    break;
                }
            }
            *ISAb.wrapping_offset(*SA.wrapping_offset(i as isize) as isize) = j;
            i -= 1; /* the `--i` of upstream's for loop */
        }

        /* Construct the inverse suffix array of type B* suffixes using trsort. */
        trsort(ISAb, SA, m, 1);

        /* Set the sorted order of type B* suffixes. */
        i = n - 1;
        j = m;
        c0 = *T.wrapping_offset((n - 1) as isize) as i32;
        while 0 <= i {
            i -= 1;
            c1 = c0;
            while (0 <= i) && {
                c0 = *T.wrapping_offset(i as isize) as i32;
                c0 >= c1
            } {
                i -= 1;
                c1 = c0;
            }
            if 0 <= i {
                t = i;
                i -= 1;
                c1 = c0;
                while (0 <= i) && {
                    c0 = *T.wrapping_offset(i as isize) as i32;
                    c0 <= c1
                } {
                    i -= 1;
                    c1 = c0;
                }
                j -= 1;
                *SA.wrapping_offset(*ISAb.wrapping_offset(j as isize) as isize) =
                    if (t == 0) || (1 < (t - i)) { t } else { !t };
            }
        }

        /* Calculate the index of start/end point of each bucket. */
        BUCKET_B!(ALPHABET_SIZE - 1, ALPHABET_SIZE - 1) = n; /* end point */
        c0 = ALPHABET_SIZE - 2;
        k = m - 1;
        while 0 <= c0 {
            i = BUCKET_A!(c0 + 1) - 1;
            c1 = ALPHABET_SIZE - 1;
            while c0 < c1 {
                t = i - BUCKET_B!(c0, c1);
                BUCKET_B!(c0, c1) = i; /* end point */

                /* Move all type B* suffixes to the correct position. */
                i = t;
                j = BUCKET_BSTAR!(c0, c1);
                while j <= k {
                    *SA.wrapping_offset(i as isize) = *SA.wrapping_offset(k as isize);
                    i -= 1;
                    k -= 1;
                }
                c1 -= 1;
            }
            BUCKET_BSTAR!(c0, c0 + 1) = i - BUCKET_B!(c0, c0) + 1; /* start point */
            BUCKET_B!(c0, c0) = i; /* end point */
            c0 -= 1;
        }
    }

    m
}

/// Port of `construct_SA`. Constructs the suffix array using the sorted
/// order of type B* suffixes.
///
/// # Safety
///
/// `T` must be valid for `n` reads, `SA` for `n` reads and writes,
/// `bucket_A`/`bucket_B` for `BUCKET_A_SIZE`/`BUCKET_B_SIZE` reads and
/// writes, the allocations must not overlap, and `n >= 2`.
/// Pointer steps use `wrapping_offset`, so only dereferenced
/// positions need to be in bounds; libdivsufsort keeps them in
/// bounds for every input (module-level note).
unsafe fn construct_SA(
    T: *const u8,
    SA: *mut i32,
    bucket_A: *mut i32,
    bucket_B: *mut i32,
    n: i32,
    m: i32,
) {
    let mut i: *mut i32;
    let mut j: *mut i32;
    let mut k: *mut i32;
    let mut s: i32;
    let mut c0: i32;
    let mut c1: i32;
    let mut c2: i32;

    macro_rules! BUCKET_A {
        ($c0:expr) => {
            *bucket_A.wrapping_offset(($c0) as isize)
        };
    }
    macro_rules! BUCKET_B {
        ($c0:expr, $c1:expr) => {
            *bucket_B.wrapping_offset(bucket_b_idx($c0, $c1) as isize)
        };
    }
    macro_rules! BUCKET_BSTAR {
        ($c0:expr, $c1:expr) => {
            *bucket_B.wrapping_offset(bucket_bstar_idx($c0, $c1) as isize)
        };
    }

    if 0 < m {
        /* Construct the sorted order of type B suffixes. */
        c1 = ALPHABET_SIZE - 2;
        while 0 <= c1 {
            /* Scan the suffix array from right to left. */
            i = SA.wrapping_offset(BUCKET_BSTAR!(c1, c1 + 1) as isize);
            j = SA.wrapping_offset((BUCKET_A!(c1 + 1) - 1) as isize);
            k = core::ptr::null_mut();
            c2 = -1;
            while i <= j {
                s = *j;
                if 0 < s {
                    *j = !s;
                    s -= 1;
                    c0 = *T.wrapping_offset(s as isize) as i32;
                    if (0 < s) && ((*T.wrapping_offset((s - 1) as isize) as i32) > c0) {
                        s = !s;
                    }
                    if c0 != c2 {
                        if 0 <= c2 {
                            BUCKET_B!(c2, c1) = pdiff(k, SA) as i32;
                        }
                        c2 = c0;
                        k = SA.wrapping_offset(BUCKET_B!(c2, c1) as isize);
                    }
                    *k = s;
                    k = k.wrapping_offset(-1);
                } else {
                    *j = !s;
                }
                j = j.wrapping_offset(-1);
            }
            c1 -= 1;
        }
    }

    /* Construct the suffix array by using the sorted order of type B suffixes. */
    c2 = *T.wrapping_offset((n - 1) as isize) as i32;
    k = SA.wrapping_offset(BUCKET_A!(c2) as isize);
    *k = if (*T.wrapping_offset((n - 2) as isize) as i32) < c2 {
        !(n - 1)
    } else {
        n - 1
    };
    k = k.wrapping_offset(1);
    /* Scan the suffix array from left to right. */
    i = SA;
    j = SA.wrapping_offset(n as isize);
    while i < j {
        s = *i;
        if 0 < s {
            // c0 = T[--s];
            s -= 1;
            c0 = *T.wrapping_offset(s as isize) as i32;
            if (s == 0) || ((*T.wrapping_offset((s - 1) as isize) as i32) < c0) {
                s = !s;
            }
            if c0 != c2 {
                BUCKET_A!(c2) = pdiff(k, SA) as i32;
                c2 = c0;
                k = SA.wrapping_offset(BUCKET_A!(c2) as isize);
            }
            *k = s;
            k = k.wrapping_offset(1);
        } else {
            *i = !s;
        }
        i = i.wrapping_offset(1);
    }
}

/// Port of `construct_BWT`. Builds the BWT directly; returns the primary index.
///
/// # Safety
///
/// `T` must be valid for `n` reads, `SA` for `n` reads and writes,
/// `bucket_A`/`bucket_B` for `BUCKET_A_SIZE`/`BUCKET_B_SIZE` reads and
/// writes, the allocations must not overlap, and `n >= 2`.
/// Pointer steps use `wrapping_offset`, so only dereferenced
/// positions need to be in bounds; libdivsufsort keeps them in
/// bounds for every input (module-level note).
unsafe fn construct_BWT(
    T: *const u8,
    SA: *mut i32,
    bucket_A: *mut i32,
    bucket_B: *mut i32,
    n: i32,
    m: i32,
) -> i32 {
    let mut i: *mut i32;
    let mut j: *mut i32;
    let mut k: *mut i32;
    let mut orig: *mut i32;
    let mut s: i32;
    let mut c0: i32;
    let mut c1: i32;
    let mut c2: i32;

    macro_rules! BUCKET_A {
        ($c0:expr) => {
            *bucket_A.wrapping_offset(($c0) as isize)
        };
    }
    macro_rules! BUCKET_B {
        ($c0:expr, $c1:expr) => {
            *bucket_B.wrapping_offset(bucket_b_idx($c0, $c1) as isize)
        };
    }
    macro_rules! BUCKET_BSTAR {
        ($c0:expr, $c1:expr) => {
            *bucket_B.wrapping_offset(bucket_bstar_idx($c0, $c1) as isize)
        };
    }

    if 0 < m {
        c1 = ALPHABET_SIZE - 2;
        while 0 <= c1 {
            i = SA.wrapping_offset(BUCKET_BSTAR!(c1, c1 + 1) as isize);
            j = SA.wrapping_offset((BUCKET_A!(c1 + 1) - 1) as isize);
            k = core::ptr::null_mut();
            c2 = -1;
            while i <= j {
                s = *j;
                if 0 < s {
                    s -= 1;
                    c0 = *T.wrapping_offset(s as isize) as i32;
                    *j = !c0;
                    if (0 < s) && ((*T.wrapping_offset((s - 1) as isize) as i32) > c0) {
                        s = !s;
                    }
                    if c0 != c2 {
                        if 0 <= c2 {
                            BUCKET_B!(c2, c1) = pdiff(k, SA) as i32;
                        }
                        c2 = c0;
                        k = SA.wrapping_offset(BUCKET_B!(c2, c1) as isize);
                    }
                    *k = s;
                    k = k.wrapping_offset(-1);
                } else if s != 0 {
                    *j = !s;
                }
                j = j.wrapping_offset(-1);
            }
            c1 -= 1;
        }
    }

    c2 = *T.wrapping_offset((n - 1) as isize) as i32;
    k = SA.wrapping_offset(BUCKET_A!(c2) as isize);
    *k = if (*T.wrapping_offset((n - 2) as isize) as i32) < c2 {
        !(*T.wrapping_offset((n - 2) as isize) as i32)
    } else {
        n - 1
    };
    k = k.wrapping_offset(1);
    i = SA;
    j = SA.wrapping_offset(n as isize);
    orig = SA;
    while i < j {
        s = *i;
        if 0 < s {
            s -= 1;
            c0 = *T.wrapping_offset(s as isize) as i32;
            *i = c0;
            if (0 < s) && ((*T.wrapping_offset((s - 1) as isize) as i32) < c0) {
                s = !(*T.wrapping_offset((s - 1) as isize) as i32);
            }
            if c0 != c2 {
                BUCKET_A!(c2) = pdiff(k, SA) as i32;
                c2 = c0;
                k = SA.wrapping_offset(BUCKET_A!(c2) as isize);
            }
            *k = s;
            k = k.wrapping_offset(1);
        } else if s != 0 {
            *i = !s;
        } else {
            orig = i;
        }
        i = i.wrapping_offset(1);
    }

    pdiff(orig, SA) as i32
}

/// Port of `construct_BWT_indexes`.
#[allow(clippy::too_many_arguments)]
///
/// # Safety
///
/// `T` must be valid for `n` reads, `SA` for `n` reads and writes,
/// `bucket_A`/`bucket_B` for `BUCKET_A_SIZE`/`BUCKET_B_SIZE` reads and
/// writes, the allocations must not overlap, and `n >= 2`.
/// `num_indexes` must be valid for one write and `indexes` for the
/// `(n - 1) / (mod + 1)` entries it then reports (`mod` derived from `n`
/// as in the C code).
/// Pointer steps use `wrapping_offset`, so only dereferenced
/// positions need to be in bounds; libdivsufsort keeps them in
/// bounds for every input (module-level note).
unsafe fn construct_BWT_indexes(
    T: *const u8,
    SA: *mut i32,
    bucket_A: *mut i32,
    bucket_B: *mut i32,
    n: i32,
    m: i32,
    num_indexes: *mut u8,
    indexes: *mut i32,
) -> i32 {
    let mut i: *mut i32;
    let mut j: *mut i32;
    let mut k: *mut i32;
    let mut orig: *mut i32;
    let mut s: i32;
    let mut c0: i32;
    let mut c1: i32;
    let mut c2: i32;

    macro_rules! BUCKET_A {
        ($c0:expr) => {
            *bucket_A.wrapping_offset(($c0) as isize)
        };
    }
    macro_rules! BUCKET_B {
        ($c0:expr, $c1:expr) => {
            *bucket_B.wrapping_offset(bucket_b_idx($c0, $c1) as isize)
        };
    }
    macro_rules! BUCKET_BSTAR {
        ($c0:expr, $c1:expr) => {
            *bucket_B.wrapping_offset(bucket_bstar_idx($c0, $c1) as isize)
        };
    }

    let mut mod_: i32 = n / 8;
    {
        mod_ |= mod_ >> 1;
        mod_ |= mod_ >> 2;
        mod_ |= mod_ >> 4;
        mod_ |= mod_ >> 8;
        mod_ |= mod_ >> 16;
        mod_ >>= 1;
        *num_indexes = ((n - 1) / (mod_ + 1)) as u8;
    }

    if 0 < m {
        c1 = ALPHABET_SIZE - 2;
        while 0 <= c1 {
            i = SA.wrapping_offset(BUCKET_BSTAR!(c1, c1 + 1) as isize);
            j = SA.wrapping_offset((BUCKET_A!(c1 + 1) - 1) as isize);
            k = core::ptr::null_mut();
            c2 = -1;
            while i <= j {
                s = *j;
                if 0 < s {
                    if (s & mod_) == 0 {
                        *indexes.wrapping_offset((s / (mod_ + 1) - 1) as isize) = pdiff(j, SA) as i32;
                    }
                    s -= 1;
                    c0 = *T.wrapping_offset(s as isize) as i32;
                    *j = !c0;
                    if (0 < s) && ((*T.wrapping_offset((s - 1) as isize) as i32) > c0) {
                        s = !s;
                    }
                    if c0 != c2 {
                        if 0 <= c2 {
                            BUCKET_B!(c2, c1) = pdiff(k, SA) as i32;
                        }
                        c2 = c0;
                        k = SA.wrapping_offset(BUCKET_B!(c2, c1) as isize);
                    }
                    *k = s;
                    k = k.wrapping_offset(-1);
                } else if s != 0 {
                    *j = !s;
                }
                j = j.wrapping_offset(-1);
            }
            c1 -= 1;
        }
    }

    c2 = *T.wrapping_offset((n - 1) as isize) as i32;
    k = SA.wrapping_offset(BUCKET_A!(c2) as isize);
    if (*T.wrapping_offset((n - 2) as isize) as i32) < c2 {
        if ((n - 1) & mod_) == 0 {
            *indexes.wrapping_offset(((n - 1) / (mod_ + 1) - 1) as isize) = pdiff(k, SA) as i32;
        }
        *k = !(*T.wrapping_offset((n - 2) as isize) as i32);
        k = k.wrapping_offset(1);
    } else {
        *k = n - 1;
        k = k.wrapping_offset(1);
    }

    i = SA;
    j = SA.wrapping_offset(n as isize);
    orig = SA;
    while i < j {
        s = *i;
        if 0 < s {
            if (s & mod_) == 0 {
                *indexes.wrapping_offset((s / (mod_ + 1) - 1) as isize) = pdiff(i, SA) as i32;
            }
            s -= 1;
            c0 = *T.wrapping_offset(s as isize) as i32;
            *i = c0;
            if c0 != c2 {
                BUCKET_A!(c2) = pdiff(k, SA) as i32;
                c2 = c0;
                k = SA.wrapping_offset(BUCKET_A!(c2) as isize);
            }
            if (0 < s) && ((*T.wrapping_offset((s - 1) as isize) as i32) < c0) {
                if (s & mod_) == 0 {
                    *indexes.wrapping_offset((s / (mod_ + 1) - 1) as isize) = pdiff(k, SA) as i32;
                }
                *k = !(*T.wrapping_offset((s - 1) as isize) as i32);
                k = k.wrapping_offset(1);
            } else {
                *k = s;
                k = k.wrapping_offset(1);
            }
        } else if s != 0 {
            *i = !s;
        } else {
            orig = i;
        }
        i = i.wrapping_offset(1);
    }

    pdiff(orig, SA) as i32
}

/* ------------------------------------------------------------------------ */

/// Port of `divsufsort`. Constructs the suffix array of `T[0..n]` into
/// `SA[0..n]`. Returns 0 on success, -1 on bad arguments, -2 on allocation failure. (`openMP` is
/// dropped — not built in zstd.)
pub fn divsufsort(T: &[u8], SA: &mut [i32], n: i32) -> i32 {
    /* Check arguments. */
    // Rust: the unchecked accesses below need both slices to hold `n`
    // entries (upstream's NULL-pointer check becomes a length check).
    if n < 0 || T.len() < n as usize || SA.len() < n as usize {
        return -1;
    } else if n == 0 {
        return 0;
    } else if n == 1 {
        SA[0] = 0;
        return 0;
    } else if n == 2 {
        let m = (T[0] < T[1]) as usize;
        SA[m ^ 1] = 0;
        SA[m] = 1;
        return 0;
    }

    let mut bucket_A = Vec::new();
    let mut bucket_B = Vec::new();
    if bucket_A.try_reserve_exact(BUCKET_A_SIZE).is_err()
        || bucket_B.try_reserve_exact(BUCKET_B_SIZE).is_err()
    {
        return -2;
    }
    bucket_A.resize(BUCKET_A_SIZE, 0i32);
    bucket_B.resize(BUCKET_B_SIZE, 0i32);

    // SAFETY: `T` and `SA` hold at least `n >= 3` entries (checked above, so
    // this is not a caller contract); the bucket arrays are sized to the C
    // constants; the four allocations are distinct. Every dereference the
    // internal functions make stays within these allocations, as in the C
    // library (checked against a naive suffix sort for 20k inputs and under
    // Miri by `miri_small_inputs`).
    unsafe {
        let t = T.as_ptr();
        let sa = SA.as_mut_ptr();
        let ba = bucket_A.as_mut_ptr();
        let bb = bucket_B.as_mut_ptr();
        let m = sort_typeBstar(t, sa, ba, bb, n);
        construct_SA(t, sa, ba, bb, n, m);
    }
    0
}

/// Port of `divbwt`. Burrows-Wheeler transform. Raw-pointer signature
/// mirrors the C (NULL-able `A`/`num_indexes`/`indexes`). Returns the
/// primary index, or -1/-2 on error. Unused by zstd (kept as a 1:1 port).
///
/// # Safety
///
/// `T` must be valid for `n` reads and `U` for `n` writes (both may be
/// null, which returns -1). `A` must be null or valid for `n + 1` reads and
/// writes. `num_indexes`/`indexes` must both be null, or valid as in
/// `construct_BWT_indexes`. None of the buffers may overlap.
#[allow(clippy::too_many_arguments)]
pub unsafe fn divbwt(
    T: *const u8,
    U: *mut u8,
    A: *mut i32,
    n: i32,
    num_indexes: *mut u8,
    indexes: *mut i32,
) -> i32 {
    let mut pidx: i32;
    let mut i: i32;

    /* Check arguments. */
    if T.is_null() || U.is_null() || (n < 0) {
        return -1;
    } else if n <= 1 {
        if n == 1 {
            *U = *T;
        }
        return n;
    }

    // B = A, or allocate n+1 ints if A is null.
    let mut owned_B: Vec<i32>;
    let B: *mut i32 = if A.is_null() {
        owned_B = vec![0i32; (n + 1) as usize];
        owned_B.as_mut_ptr()
    } else {
        owned_B = Vec::new();
        A
    };
    let mut bucket_A = vec![0i32; BUCKET_A_SIZE];
    let mut bucket_B = vec![0i32; BUCKET_B_SIZE];

    /* Burrows-Wheeler Transform. */
    {
        let ba = bucket_A.as_mut_ptr();
        let bb = bucket_B.as_mut_ptr();
        let m = sort_typeBstar(T, B, ba, bb, n);

        if num_indexes.is_null() || indexes.is_null() {
            pidx = construct_BWT(T, B, ba, bb, n, m);
        } else {
            pidx = construct_BWT_indexes(T, B, ba, bb, n, m, num_indexes, indexes);
        }

        /* Copy to output string. */
        *U = *T.wrapping_offset((n - 1) as isize);
        i = 0;
        while i < pidx {
            *U.wrapping_offset((i + 1) as isize) = *B.wrapping_offset(i as isize) as u8;
            i += 1;
        }
        i += 1;
        while i < n {
            *U.wrapping_offset(i as isize) = *B.wrapping_offset(i as isize) as u8;
            i += 1;
        }
        pidx += 1;
    }

    let _ = &mut owned_B; // dropped here (frees B when A was null)
    pidx
}

#[cfg(test)]
mod tests {
    use super::divsufsort;

    fn naive(b: &[u8]) -> Vec<i32> {
        let mut sa: Vec<i32> = (0..b.len() as i32).collect();
        sa.sort_by(|&p, &q| b[p as usize..].cmp(&b[q as usize..]));
        sa
    }

    #[test]
    fn tandem_repeat_ranks() {
        // Smallest input that exposed a missing loop decrement in the
        // B* rank computation.
        let b = b"aababab";
        let mut sa = vec![0i32; b.len()];
        assert_eq!(divsufsort(b, &mut sa, b.len() as i32), 0);
        assert_eq!(sa, naive(b));
    }

    #[test]
    fn matches_naive_suffix_sort() {
        let mut x: u64 = 0x9E3779B97F4A7C15;
        for iter in 0..20_000usize {
            let n = 1 + iter % 200;
            let alpha = [2u64, 3, 4, 256][(iter / 200) % 4];
            let b: Vec<u8> = (0..n)
                .map(|_| {
                    x ^= x << 13;
                    x ^= x >> 7;
                    x ^= x << 17;
                    (x % alpha) as u8
                })
                .collect();
            let mut sa = vec![0i32; n];
            assert_eq!(divsufsort(&b, &mut sa, n as i32), 0);
            assert_eq!(sa, naive(&b), "input {b:?}");
        }
    }

    /// Small enough for Miri, large enough to reach the block merges
    /// (`n > SS_BLOCKSIZE`) and the tandem-repeat sort (periodic input),
    /// so every unchecked dereference in the sorter is exercised.
    #[test]
    fn miri_small_inputs() {
        let mut x: u64 = 0x2545F4914F6CDD1D;
        let mut rand = |alpha: u64, n: usize| -> Vec<u8> {
            (0..n)
                .map(|_| {
                    x ^= x << 13;
                    x ^= x >> 7;
                    x ^= x << 17;
                    (x % alpha) as u8
                })
                .collect()
        };
        let inputs: Vec<Vec<u8>> = vec![
            rand(256, 1500),
            rand(4, 2100),
            (0..2100).map(|i| b"abcabd"[i % 6]).collect(),
            vec![7u8; 1300],
            {
                let mut v = rand(2, 1200);
                v.extend_from_within(..1000);
                v
            },
        ];
        for b in inputs {
            let n = b.len();
            let mut sa = vec![0i32; n];
            assert_eq!(divsufsort(&b, &mut sa, n as i32), 0);
            let mut seen = vec![false; n];
            for &p in &sa {
                assert!(!core::mem::replace(&mut seen[p as usize], true));
            }
            for w in sa.windows(2) {
                assert!(b[w[0] as usize..] < b[w[1] as usize..]);
            }
        }
    }
}
