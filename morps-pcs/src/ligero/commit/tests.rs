const KAPPA: usize = morps_field::LOG_PACKING;

use super::super::layout::PAD_CELLS;
use super::*;

use morps_core::testing::SplitMix;

fn test_layout() -> Layout {
    // Ragged: 11 committed rows, ν = 4, support 10 > 8. The pad block
    // is `a = min(7, ⌊log₂ 10⌋) = 3`, so 8 rows by 16 columns, and 16
    // does not divide `wit_cols = 3`: the block starts at logical 16
    // and the 13 columns below it are **idle** — logical, uncommitted,
    // counted in the cube (34 = 16 + 16 + 2, ν_c = 6) and not in the
    // message. Live columns are 3 + 16 + 2 = 21, and the q-block's
    // core of 16 (`4 + 2·4` queries and row values) is rounded to 19 so
    // that `K = 21 + 19 = 40` fills five `UBar` messages; domain 64 ⇒
    // rate 40/64, and the padding at logical 34 … 52 fits the 64-column
    // cube. A tiny shape is the only kind that pays an idle column:
    // `wit_cols ≥ 2^{7−a}` holds at every `m ≥ 15`.
    let l = Layout::hiding(10, 3, 6, 4);
    assert_eq!((l.n_rows, l.q, l.q_len(), l.msg_len()), (11, 16, 19, 40));
    assert_eq!((l.pad_log_rows(), l.pad_cols(), l.pad_col0()), (3, 16, 16));
    assert_eq!((l.idle_cols(), l.live_cols(), l.cube_cols()), (13, 21, 34));
    l
}

/// The mask region empty: 10 rows, ν = 4, cube = K = 8 (a plain `K` fills
/// whole `UBar` messages), `phys` the identity.
fn plain_test_layout() -> Layout {
    let l = Layout::plain(10, 8, 6);
    assert_eq!((l.n_rows, l.q, l.msg_len()), (10, 0, 8));
    l
}

fn commit_layout(layout: &Layout, seed: u64) -> Committed {
    let mut rng = SplitMix(seed);
    let witness: Vec<F128> = (0..layout.support_rows() * layout.wit_cols).map(|i| F128::new(i as u64 + 1, 0)).collect();
    commit(layout, &witness, 4, &morps_hash::prg::ProverSeed::pinned(rng.word()))
}

fn commit_test(seed: u64) -> Committed {
    commit_layout(&test_layout(), seed)
}

/// The three mask constraints read off a commitment's cells: R2 and R3 over
/// the mask columns, R1′ over the pad block.
fn mask_constraints_hold_in(c: &Committed) {
    let l = &c.layout;
    let cell = |col: usize, r: usize| -> F128 { c.cells.get(r, l.phys(col)) };
    // R2: Σ_x Z₁(x) = 0 over the support.
    let s1 = (0..l.support_rows()).fold(F128::ZERO, |a, r| a + cell(l.z1_col(), r));
    assert_eq!(s1, F128::ZERO, "R2 violated");
    // R3: Σ_x g_x·Z₂(x) = 0.
    let s2 = (0..l.support_rows()).filter(|&r| row_parity(r)).fold(F128::ZERO, |a, r| a + cell(l.z2_col(), r));
    assert_eq!(s2, F128::ZERO, "R3 violated");
    // R1′: Σ_{j≥1} π_j^{2^{-j}} + ζ = 0, with the `π_j` uniform. The pad
    // is read whole now — no trace, no bits — and `orbit_check` is
    // the same inverse-Frobenius sum the verifier's derivation runs
    // (`docs/packing-field.md` §3.1).
    let mut pad = vec![F128::ZERO; l.pad_cells_count()];
    for (j, pj) in pad.iter_mut().enumerate() {
        let (r, col) = l.pad_cell(j + 1);
        *pj = c.cells.get(r, l.phys(col));
    }
    let (zr, zc) = l.zeta_cell();
    assert_eq!(c.cells.get(zr, l.phys(zc)), orbit_check(&morps_cart::affine::Native, &pad), "R1′ violated");
    assert!(pad.iter().all(|z| !z.is_zero()), "the pad is uniform, so no cell is zero (probability 2^-121 otherwise)");
    assert!(zc < l.cube_cols(), "ζ must be inside the cube");
    assert!(l.is_live(zc), "ζ's column is committed");
}

#[test]
fn mask_constraints_hold() {
    let c = commit_test(1);
    let l = &c.layout;
    mask_constraints_hold_in(&c);
    // The block is an aligned 2^a × 2^{7−a} sub-grid of the pad
    // columns, and ζ holds its position 0.
    let a = l.pad_log_rows();
    for j in 0..=PAD_CELLS {
        assert_eq!(l.pad_cell(j), (j & ((1 << a) - 1), l.pad_col0() + (j >> a)));
    }
    assert_eq!(l.zeta_cell(), (0, l.pad_col0()));
    // Random row carries no constraint weight: its Z/pad-column cells
    // are part of the random row region (uniform), not the constraints.
    assert_eq!(l.random_row(), Some(10));
}

#[test]
fn open_verify_and_tamper() {
    let c = commit_test(2);
    let l = &c.layout;
    let positions = [0usize, 7, 33, 63];
    let (cols, paths) = c.open_columns(&positions);
    let cap = c.cap.clone();
    let leaf_hashes = |cols: &[ColumnData]| -> Vec<Hash> { cols.iter().map(|cd| column_leaf_hash(l, &cd.salt, &cd.symbols)).collect() };
    assert!(mkl::verify_cap_paths(l.codeword_len(), c.cap_depth, &cap, &positions, &leaf_hashes(&cols), &paths,), "honest cap opening rejected");
    // Tampered symbol, salt, cap entry, and path hash all reject.
    let mut bad = cols.clone();
    bad[1].symbols[3] += F128::ONE;
    assert!(!mkl::verify_cap_paths(l.codeword_len(), c.cap_depth, &cap, &positions, &leaf_hashes(&bad), &paths));
    let mut bad = cols.clone();
    bad[2].salt[0] ^= 1;
    assert!(!mkl::verify_cap_paths(l.codeword_len(), c.cap_depth, &cap, &positions, &leaf_hashes(&bad), &paths));
    let mut bad_cap = cap.clone();
    bad_cap[0][0] ^= 1;
    assert!(!mkl::verify_cap_paths(l.codeword_len(), c.cap_depth, &bad_cap, &positions, &leaf_hashes(&cols), &paths));
    let mut bad_paths = paths.clone();
    bad_paths[0][0] ^= 1;
    assert!(!mkl::verify_cap_paths(l.codeword_len(), c.cap_depth, &cap, &positions, &leaf_hashes(&cols), &bad_paths));
}

#[test]
fn salts_hide_identical_witnesses() {
    let a = commit_test(3);
    let b = commit_test(4);
    assert_ne!(a.cap, b.cap, "same witness must not produce same cap");
}

#[test]
fn codewords_are_coset_encodings() {
    // `test_layout`'s `K` is 32 now that the q-block rounds it to a
    // multiple of eight; the deployed-offset layout's is 40.
    let c = commit_layout(&Layout::hiding(10, 16, 7, 4), 5);
    let l = &c.layout;
    assert!(!l.msg_len().is_power_of_two(), "this test should exercise a non-power-of-two message length");
    let ntt = AdditiveNtt::standard_coset(l.log_domain);
    // Inverse-transform a codeword row: low coefficients = message,
    // high coefficients = 0 (degree bound at the ragged K).
    let cw_len = l.codeword_len();
    let m = l.msg_len();
    let columns = c.columns(&(0..cw_len).collect::<Vec<_>>());
    for r in [0usize, 1, l.random_row().expect("hiding layout")] {
        let mut buf: Vec<F128> = columns.iter().map(|col| col[r]).collect();
        ntt.inverse_transform(&mut buf);
        assert_eq!(buf[..m], *c.cells.row(r), "row {r} message");
        assert!(buf[m..].iter().all(|&x| x == F128::ZERO), "row {r} exceeds degree bound");
    }
}

/// The leaves the commit absorbed a tile at a time are those of the columns
/// the opening re-encodes, each hashed at once, over several [`TILE_ROWS`]
/// tiles and a remainder; and every row of those columns is its own
/// [`encode_row`] codeword (`docs/pcs-interface.md` §7).
#[test]
fn the_tiles_hash_the_whole_columns() {
    let c = commit_layout(&Layout::hiding(2 * TILE_ROWS + 5, 64, 8, 4), 9);
    let l = &c.layout;
    assert!(c.tiles.len() > 2 && c.tiles.iter().any(|t| t.1 < TILE_ROWS), "full tiles and a remainder: {:?}", c.tiles);
    let cw_len = l.codeword_len();
    let columns = c.columns(&(0..cw_len).collect::<Vec<_>>());
    let leaves: Vec<Hash> = columns.iter().zip(&c.salts_at(&(0..cw_len).collect::<Vec<_>>())).map(|(col, salt)| column_leaf_hash(l, salt, col)).collect();
    let tree = mkl::tree_from_leaf_hashes(&leaves);
    assert_eq!(mkl::merkle_cap(&tree, cw_len, c.cap_depth), c.cap, "the cap");
    let ntt = AdditiveNtt::standard_coset(l.log_domain);
    for r in 0..l.n_rows {
        let mut want = vec![F128::ZERO; cw_len];
        encode_row(&ntt, c.cells.row(r), &mut want);
        let got: Vec<F128> = columns.iter().map(|col| col[r]).collect();
        assert_eq!(got, want, "row {r}");
    }
}

/// **A remainder under a tile joins the last group** ([`tile_groups`]): the
/// rows past a full group make a group of their own only from a whole
/// tile on, so no group of a tile or two is transformed alone.
#[test]
fn a_remainder_under_a_tile_joins_the_last_group() {
    let rows = |tiles: &[(usize, usize)], g: &std::ops::Range<usize>| tiles[g.clone()].iter().map(|t| t.1).sum::<usize>();
    for (n, want) in [
        (64, vec![64]),
        (73, vec![73]),
        (GROUP_ROWS + TILE_ROWS - 1, vec![GROUP_ROWS + TILE_ROWS - 1]),
        (GROUP_ROWS + TILE_ROWS, vec![GROUP_ROWS, TILE_ROWS]),
        (2 * GROUP_ROWS + 3, vec![GROUP_ROWS, GROUP_ROWS + 3]),
        (9, vec![9]),
    ] {
        let tiles = row_tiles(n);
        let groups = tile_groups(&tiles);
        assert_eq!(groups.iter().map(|g| rows(&tiles, g)).collect::<Vec<_>>(), want, "{n} rows");
        assert_eq!(groups.iter().map(|g| g.len()).sum::<usize>(), tiles.len(), "every tile in one group");
    }
}

/// **The chunked commit is the whole-codeword commitment**
/// (`docs/pcs-interface.md` §7): the tree a commit builds a chunk of coset
/// blocks at a time ([`Chunks`]) is, digest for digest, the tree of the
/// whole codeword — every row its own [`encode_row`] codeword, every column
/// hashed at once — and the opening's columns ([`Committed::columns`]) are
/// that codeword's. Over row counts that are not a multiple of
/// [`TILE_ROWS`], one coset block a chunk (`layer = s`), several a chunk
/// (`layer < s`, the chunk floor) and no replication (`s = 0`), plain and
/// hiding.
#[test]
fn the_chunked_commit_is_the_whole_codeword_commitment() {
    // (layout, s, chunk layer)
    let cases: Vec<(Layout, usize, usize)> = vec![
        (Layout::hiding(2 * TILE_ROWS + 5, 2900, 15, 4), 3, 3),
        (Layout::plain(21, 3000, 14), 2, 2),
        (Layout::plain(17, 20_000, 16), 1, 1),
        (Layout::plain(23, 1000, 14), 4, 2),
        // Past one group: 64 + 9 rows (the remainder joins the group) and
        // 64 + 17 (a group of its own).
        (Layout::plain(GROUP_ROWS + 9, 3000, 14), 2, 2),
        (Layout::plain(GROUP_ROWS + TILE_ROWS + 1, 3000, 14), 2, 2),
        (Layout::plain(19, 9000, 14), 0, 0),
    ];
    for (i, (l, s, layer)) in cases.into_iter().enumerate() {
        l.validate();
        let ch = Chunks::of(&l);
        assert_eq!((ch.skip, ch.layer), (s, layer), "case {i}: the cut");
        let mut rng = SplitMix(0xC05E7 + i as u64);
        let witness: Vec<F128> = (0..l.support_rows() * l.wit_cols).map(|_| rng.f128()).collect();
        let c = commit(&l, &witness, 4, &morps_hash::prg::ProverSeed::pinned(rng.word()));
        assert!(c.tiles.iter().any(|t| t.1 < TILE_ROWS), "case {i}: a remainder tile");

        // The reference: the whole codeword, row by row, hashed whole.
        let cw_len = l.codeword_len();
        let ntt = AdditiveNtt::standard_coset(l.log_domain);
        let mut columns = vec![vec![F128::ZERO; l.n_rows]; cw_len];
        let mut row = vec![F128::ZERO; cw_len];
        for r in 0..l.n_rows {
            encode_row(&ntt, c.cells.row(r), &mut row);
            for (col, &v) in columns.iter_mut().zip(&row) {
                col[r] = v;
            }
        }
        let salts = c.salts_at(&(0..cw_len).collect::<Vec<_>>());
        let leaves: Vec<Hash> = columns.iter().zip(&salts).map(|(col, salt)| column_leaf_hash(&l, salt, col)).collect();
        let tree = mkl::tree_from_leaf_hashes(&leaves);
        assert!(c.tree[..] == tree[2 * cw_len - 2 * (cw_len >> c.held())..], "case {i}: the tree from depth held");
        assert_eq!(c.cap, mkl::merkle_cap(&tree, cw_len, c.cap_depth), "case {i}: the cap");

        // The opening's columns, across every chunk and at both ends.
        let mut ps: Vec<usize> = (0..cw_len).step_by(97).chain([1, cw_len - 1]).collect();
        ps.sort_unstable();
        ps.dedup();
        for (p, got) in ps.iter().zip(c.columns(&ps)) {
            assert_eq!(got, columns[*p], "case {i}: column {p}");
        }
        let (opened, paths) = c.open_columns(&ps);
        assert!(opened.iter().zip(&ps).all(|(o, &p)| o.symbols == columns[p] && o.salt == salts[p]), "case {i}: opened");
        assert_eq!(paths, mkl::merkle_cap_paths(&tree, cw_len, c.cap_depth, &ps), "case {i}: the whole tree's paths");
    }
}

/// The leading-layer skip equals the plain zero-padded transform,
/// across skip depths 0..=3 (ragged K in domains 1x..8x larger).
#[test]
fn encode_row_matches_plain_transform() {
    let mut rng = SplitMix(0xE0C0);
    let k_len = 24usize; // ragged
    let msg: Vec<F128> = (0..k_len).map(|_| rng.f128()).collect();
    for log_n in [5usize, 6, 7, 8] {
        let n = 1usize << log_n;
        let ntt = AdditiveNtt::standard_coset(log_n);
        let mut plain = vec![F128::ZERO; n];
        plain[..k_len].copy_from_slice(&msg);
        ntt.forward_transform(&mut plain);
        let mut fast = vec![F128::new(0xDEAD, 0xBEEF); n]; // dirty buffer
        encode_row(&ntt, &msg, &mut fast);
        assert_eq!(fast, plain, "skip mismatch at domain 2^{log_n}");
    }
}

#[test]
#[should_panic(expected = "half-cube")]
fn rejects_support_at_half_cube() {
    // n_rows = 9 ⇒ ν = 4, support 8 = 2^3: not strictly above.
    // (Hand-built: `Layout::hiding` cannot produce it — the search
    // in `committed_rows` is what avoids exactly this.)
    let layout = Layout { p_rows: 9, n_rows: 9, wit_cols: 1, q: 2, log_domain: 8, salt_bytes: SALT_BYTES };
    let mut rng = SplitMix(9);
    let witness = vec![F128::ZERO; 8];
    commit(&layout, &witness, 2, &morps_hash::prg::ProverSeed::pinned(rng.word()));
}

/// `ν = 2` under a mask region is refused (`MIN_MASK_NU`,
/// `docs/zk-lincheck.md` §4.4): three witness rows commit four, a support of
/// three rows over a 4-row cube, which the half-cube condition alone admits.
#[test]
#[should_panic(expected = "a mask region needs ν ≥ 3")]
fn rejects_a_mask_region_over_a_four_row_cube() {
    let l = Layout::hiding(3, 64, 16, 4);
    assert_eq!((l.n_rows, l.nu()), (4, 2));
    l.validate();
}

#[test]
#[should_panic(expected = "positive rate margin")]
fn rejects_domain_at_or_below_message() {
    // cube = 1 + 2 + 13 = 16, q = 4 ⇒ K = 20 > 16 = 2^4.
    Layout::hiding(10, 1, 4, 4).validate();
}

/// `committed_rows` is the identity for a plain layout (no random row, no
/// boundary pad, ν never rounding up).
#[test]
fn the_plain_layout_commits_the_witness_rows_and_nothing_else() {
    for rows in [4usize, 5, 8, 9, 16, 17] {
        let plain = Layout::plain(rows, 8, 8);
        assert_eq!(plain.n_rows, rows, "no extra row at {rows}");
        assert_eq!(plain.support_rows(), rows, "every row is support");
        assert_eq!(plain.random_row(), None);
        assert_eq!(plain.pad_cols(), 0);
        assert_eq!(plain.cube_cols(), 8, "cube is the witness width");
        assert_eq!(plain.msg_len(), 8, "K = wit_cols");
        plain.validate();
        // `phys` is the identity: the q-block sits past the cube, so
        // the same expression that skips it skips nothing.
        assert_eq!(plain.q_block_start(), plain.cube_cols());
        for c in 0..plain.cube_cols() {
            assert_eq!(plain.phys(c), c);
        }
        // The hiding layout at the same witness grid pays for the
        // region: an extra row where `rows + 1` is a power of two,
        // the two mask columns, the pad block, and the q-block.
        let hiding = Layout::hiding(rows, 8, 8, 4);
        assert!(hiding.n_rows > plain.n_rows);
        assert!(hiding.msg_len() > plain.msg_len());
    }
    // **A plain width that does not fill whole `UBar` messages is
    // refused**, not padded on the wire: there is no q-block to round.
    let bad = std::panic::catch_unwind(|| Layout::plain(10, 3, 8).validate());
    assert!(bad.is_err(), "a plain K = 3 is refused");
}

/// A plain commitment draws no randomness and no salts, so it is a function
/// of the witness (the commit half of `plain_is_not_hiding`).
#[test]
fn a_plain_commitment_is_a_function_of_the_witness() {
    let l = plain_test_layout();
    let (a, b) = (commit_layout(&l, 11), commit_layout(&l, 22));
    assert_eq!(a.cap, b.cap, "different rngs must give the same cap");
    assert_eq!(a.cells, b.cells, "no randomness in the grid");
    let all: Vec<usize> = (0..l.codeword_len()).collect();
    assert!(a.salts_at(&all).iter().all(|s| s == &[0u8; SALT_BYTES]), "no salts");

    let h = test_layout();
    let (a, b) = (commit_layout(&h, 11), commit_layout(&h, 22));
    assert_ne!(a.cap, b.cap, "the hiding layout must still hide");
}

/// A plain opening's Merkle leaves are the bare columns.
#[test]
fn a_plain_leaf_preimage_carries_no_salt() {
    let c = commit_layout(&plain_test_layout(), 7);
    let l = &c.layout;
    let positions = [0usize, 5, 31, 63];
    let (cols, paths) = c.open_columns(&positions);
    let cap = c.cap.clone();
    let hashes: Vec<Hash> = cols.iter().map(|cd| column_leaf_hash(l, &cd.salt, &cd.symbols)).collect();
    assert!(mkl::verify_cap_paths(l.codeword_len(), c.cap_depth, &cap, &positions, &hashes, &paths));
    // The salt slot is ignored, not merely zero: a nonzero one
    // hashes to the same leaf.
    let mut noisy = cols[1].salt;
    noisy[0] ^= 0xFF;
    assert_eq!(column_leaf_hash(l, &noisy, &cols[1].symbols), hashes[1], "salt_bytes = 0 means the salt is not in the preimage");
}

/// A mask region without salts is refused: an unqueried leaf's hash is
/// hiding because of the salt.
#[test]
#[should_panic(expected = "must carry leaf salts")]
fn validate_refuses_an_unsalted_mask_region() {
    Layout { salt_bytes: 0, ..test_layout() }.validate();
}

#[test]
fn the_padding_block_sits_after_the_witness() {
    // (1) The deployed shape: `wit_cols` a multiple of `q`, so the
    // block starts exactly where the witness ends, and a multiple of
    // the pad block's width, so the pad starts there too and no
    // logical column is idle. `phys` is the identity on the witness
    // and `+q` above it.
    let l = Layout::hiding(10, 16, 7, 4);
    assert_eq!((l.n_rows, l.wit_cols, l.q), (11, 16, 16));
    assert_eq!((l.pad_log_rows(), l.pad_cols(), l.pad_col0()), (3, 16, 16));
    assert_eq!(l.idle_cols(), 0, "16 is a multiple of 16: no alignment slack");
    assert_eq!(l.cube_cols(), 34, "16 witness + 16 pad + Z₁ + Z₂");
    assert_eq!(l.live_cols(), 34, "every cube column is live here");
    assert_eq!((l.q_len(), l.msg_len()), (22, 56), "34 + 16 rounded to 56");
    assert_eq!(l.q_block_start(), 16, "the block starts at wit_cols");
    for c in 0..l.wit_cols {
        assert_eq!(l.phys(c), c, "the witness is the identity");
    }
    for c in l.wit_cols..l.cube_cols() {
        assert_eq!(l.phys(c), c + l.q_len(), "the pad and mask columns shift by the block");
    }
    assert_eq!(l.phys(l.pad_col0()), 38, "the pad block leads the mask columns");
    assert_eq!(l.phys(l.z1_col()), 54);
    assert_eq!(l.phys(l.z2_col()), 55);
    assert_eq!(l.phys(l.cube_cols() - 1), l.msg_len() - 1, "Z₂ is last");
    l.validate();

    // (2) The fallback, twice over: `wit_cols = 3` divides neither
    // `q = 16` nor the pad block's 16 columns, so the q-block keeps
    // the `⌊live_cols/q⌋·q` offset and the pad block starts at the
    // next multiple of 16, leaving 13 **idle** logical columns. Both
    // offsets are aligned, which is all D1 and §3.1 ask. Tiny shapes
    // only.
    let f = test_layout();
    assert_eq!((f.wit_cols, f.q, f.cube_cols(), f.live_cols()), (3, 16, 34, 21));
    assert_eq!(f.q_block_start(), 16, "⌊21/16⌋·16");
    for c in 0..f.wit_cols {
        assert_eq!(f.phys(c), c, "the witness is below the block");
    }
    for c in f.wit_cols..f.pad_col0() {
        assert!(!f.is_live(c), "logical column {c} is the pad's alignment slack");
    }
    // Live index 3..18 are the pad columns, 19 is Z₁ and 20 is Z₂;
    // 16 … 20 are at or above the q-block offset.
    for (k, c) in (f.pad_col0()..f.cube_cols()).enumerate() {
        assert!(f.is_live(c));
        let i = 3 + k;
        assert_eq!(f.live_index(c), Some(i));
        assert_eq!(f.phys(c), if i < 16 { i } else { i + f.q_len() });
    }
    assert_eq!(f.phys(f.z2_col()), f.msg_len() - 1);
    f.validate();

    // (3) Plain: no block, no pad, so `phys` is the identity
    // everywhere and every column is live.
    let p = plain_test_layout();
    assert_eq!(p.q_block_start(), p.cube_cols());
    assert_eq!((p.idle_cols(), p.live_cols()), (0, p.cube_cols()));
    for c in 0..p.cube_cols() {
        assert_eq!(p.phys(c), c);
        assert!(p.is_live(c));
    }
}

/// The pad block at every row count (`docs/packing-field.md` §3.1): an
/// aligned `2^a × 2^{7−a}` sub-grid, `a = min(7, ⌊log₂ n_s⌋)`, `ζ` in the
/// free cell below it, all 128 cells inside the support; two columns at
/// `ν = 7`, one at `ν ≥ 8`.
#[test]
fn the_pad_block_is_an_aligned_sub_grid_at_every_row_count() {
    for rows in [4usize, 5, 10, 30, 62, 126, 254, 510, 1022] {
        let l = Layout::hiding(rows, 64, 16, 4);
        l.validate();
        let (a, p, c0) = (l.pad_log_rows(), l.pad_cols(), l.pad_col0());
        assert_eq!(a, KAPPA.min(l.support_rows().ilog2() as usize));
        assert_eq!((1usize << a) * p, PAD_CELLS + 1, "the block holds ζ and the pad exactly");
        assert_eq!(c0 % p, 0, "column-aligned in the logical cube");
        assert_eq!(c0, 64, "wit_cols ≥ pad_cols, so no idle column");
        assert_eq!(l.idle_cols(), 0);
        // Every cell in the support, no two the same, ζ at position 0.
        let mut seen = std::collections::BTreeSet::new();
        for j in 0..=PAD_CELLS {
            let (r, c) = l.pad_cell(j);
            assert!(r < 1usize << a && r < l.support_rows());
            assert!((c0..c0 + p).contains(&c));
            assert!(seen.insert((r, c)), "pad cell {j} collides");
        }
        let z = l.zeta_cell();
        assert!(z.0 < l.support_rows(), "ζ is on the support");
        assert_eq!(z, (0, c0));
    }
    // The deployed widths, named.
    assert_eq!(Layout::hiding(126, 64, 16, 4).pad_cols(), 2, "ν = 7");
    assert_eq!(Layout::hiding(254, 64, 16, 4).pad_cols(), 1, "ν = 8");
    assert_eq!(Layout::hiding(4094, 64, 16, 4).pad_cols(), 1, "ν = 12");
}

/// Rank of a `t × q` matrix over F128 by Gauss–Jordan.
fn f128_rank(rows: &[Vec<F128>]) -> usize {
    let mut m: Vec<Vec<F128>> = rows.to_vec();
    let (nr, nc) = (m.len(), m.first().map_or(0, |r| r.len()));
    let mut rank = 0usize;
    for col in 0..nc {
        let Some(piv) = (rank..nr).find(|&r| m[r][col] != F128::ZERO) else {
            continue;
        };
        m.swap(rank, piv);
        let inv = m[rank][col].invert().expect("a nonzero pivot inverts");
        for r in 0..nr {
            if r != rank && m[r][col] != F128::ZERO {
                let f = m[r][col] * inv;
                #[allow(clippy::needless_range_loop, reason = "row r is written while the pivot row is read")]
                for c in col..nc {
                    let d = m[rank][c];
                    m[r][c] += f * d;
                }
            }
        }
        rank += 1;
        if rank == nr {
            break;
        }
    }
    rank
}

/// The `t × q` matrix of padding-coefficient contributions at
/// `positions`: row `k`, column `i` is the codeword symbol at
/// `positions[k]` of the message that is `1` at padding slot
/// `q_block_start() + i` and zero everywhere else.
fn padding_contributions(layout: &Layout, ntt: &AdditiveNtt, positions: &[usize]) -> Vec<Vec<F128>> {
    let (m, n) = (layout.msg_len(), layout.codeword_len());
    let qb = layout.q_block_start();
    let cols: Vec<Vec<F128>> = (0..layout.q)
        .map(|i| {
            let mut msg = vec![F128::ZERO; m];
            msg[qb + i] = F128::ONE;
            let mut buf = vec![F128::ZERO; n];
            encode_row(ntt, &msg, &mut buf);
            buf
        })
        .collect();
    positions.iter().map(|&p| cols.iter().map(|cw| cw[p]).collect()).collect()
}

/// Query hiding at the block offset (`docs/zk-lincheck.md` §4.3, D1/D2):
/// the masking subcode is `{M(x)·g(x) : deg g < q}`, on the coset a unit
/// multiple of RS, so any `t ≤ q` distinct opened positions see a full-rank
/// `t × q` map from the padding coefficients against the real encoder. On
/// the principal subspace the same matrix is rank-deficient (a block at a
/// nonzero aligned offset `2^a·k` carries a factor `Ŵ_i`, `i ≥ a`, that
/// vanishes on `V_i ⊇ V_a`), which is why the coset (D2) is needed.
#[test]
fn the_padding_subcode_hides_the_queries_at_the_new_offset() {
    let l = Layout::hiding(10, 16, 7, 4);
    l.validate();
    assert_eq!(l.q_block_start(), l.wit_cols, "the offset under test");
    let t = l.q;

    // Coset (D2): full rank at every position set, worst case
    // included, four queries and a whole core's worth.
    let coset = AdditiveNtt::standard_coset(l.log_domain);
    let core: Vec<usize> = (100..100 + t).collect();
    for positions in [vec![0usize, 1, 2, 3], vec![0, 7, 33, 63], vec![4, 5, 6, 7], vec![124, 125, 126, 127], core] {
        let mat = padding_contributions(&l, &coset, &positions);
        assert_eq!(f128_rank(&mat), positions.len(), "the padding subcode must be full rank at {positions:?}");
    }

    // Subspace (no D2): rank-deficient inside V_a. `q_block_start`
    // is 16 = 2^4, so `M = Ŵ₄` and the whole of `V₄` — the first 16
    // positions — is blind to the padding, `V₂` among it.
    let subspace = AdditiveNtt::standard(l.log_domain);
    let inside: Vec<usize> = (0..t).collect();
    let mat = padding_contributions(&l, &subspace, &inside);
    assert!(f128_rank(&mat) < t, "without the coset the padding must NOT hide positions in V_a");
    assert!(mat.iter().all(|r| r.iter().all(|&x| x == F128::ZERO)), "and inside V₄ the padding contributes nothing at all");
}

/// Zero-padding a message does not change its codeword, against the real
/// encoder (`encode_row`'s layer skip takes a different path for the two
/// lengths).
#[test]
fn padding_the_message_keeps_the_codeword() {
    use morps_core::cs::Grid;
    use morps_ntt::AdditiveNttF128 as AdditiveNtt;
    let mut rng = SplitMix(99);
    for (name, msg_len, n_e) in [
        ("hiding", crate::ZkPcs::layout(&crate::testing::pcs(Grid::new(4, 6), 8, 4).expect("shape")).msg_len(), 8usize),
        ("plain", crate::PlainPcs::layout(&crate::testing::pcs(Grid::new(4, 4), 6, 4).expect("shape")).msg_len(), 6),
        ("ragged", 21usize, 6),
    ] {
        let padded_len = msg_len.next_power_of_two();
        assert!(padded_len < 1usize << n_e, "{name}: the row fits the codeword");
        let msg: Vec<F128> = (0..msg_len).map(|_| rng.f128()).collect();
        let mut padded = vec![F128::ZERO; padded_len];
        padded[..msg_len].copy_from_slice(&msg);

        let ntt = AdditiveNtt::standard_coset(n_e);
        let (mut a, mut b) = (vec![F128::ZERO; 1 << n_e], vec![F128::ZERO; 1 << n_e]);
        encode_row(&ntt, &msg, &mut a);
        encode_row(&ntt, &padded, &mut b);
        assert_eq!(a, b, "{name}: padding changed the codeword");

        // And the statement's own evaluator agrees with the encoder.
        let mut c = vec![F128::ZERO; 1 << n_e];
        c[..padded_len].copy_from_slice(&padded);
        ntt.forward_transform(&mut c);
        assert_eq!(a, c, "{name}: the statement's transform is the encoder's");
    }
}
