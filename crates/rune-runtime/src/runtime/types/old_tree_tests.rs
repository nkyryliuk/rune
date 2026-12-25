use std::time::Instant;

use super::*;

fn node(id: u64) -> Node {
    let mut n = Node::tombstone();
    n.id = NodeId(id);
    n
}

/// xorshift64, so a failing commit repeats on every run.
struct Rng(u64);

impl Rng {
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % n as u64) as usize
    }
}

/// The lookup as a scan of the whole undo journal: what `old_slot_by_id` must keep returning.
fn by_looking_through_all(
    view: &OldTreeView<'_>,
    id: NodeId,
    cur_hint: Option<NodeSlot>,
) -> Option<NodeSlot> {
    let undo = view.undo();
    if let Some(s) = cur_hint
        && view.old_node(s).is_some_and(|n| n.id == id)
    {
        return Some(s);
    }
    for (s, _, _, _, _) in &undo.removed {
        if view.old_node(*s).is_some_and(|n| n.id == id) {
            return Some(*s);
        }
    }
    for (s, _) in &undo.updated_nodes {
        if view.old_node(*s).is_some_and(|n| n.id == id) {
            return Some(*s);
        }
    }
    for &s in &undo.parked_staged {
        if view.old_node(s).is_some_and(|n| n.id == id) {
            return Some(s);
        }
    }
    None
}

#[test]
fn an_id_is_found_as_by_looking_through_all() {
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    // One scratch for every commit, so anything `reset` leaves behind shows in a later one.
    let mut scratch = OldTreeScratch::default();
    for commit in 0..300 {
        let len = 1 + rng.below(120);
        // Fewer ids than slots, so that several slots share one and the order matters.
        let ids = 2 + rng.below(len);
        let cur_nodes: Vec<Node> = (0..len).map(|_| node(rng.below(ids) as u64)).collect();
        let cur_topo = vec![SlotTopo::EMPTY; len];
        let cur_origins = vec![[0.0, 0.0]; len];
        let cur_overrides = HashMap::default();
        let alive: Vec<u64> = (0..len.div_ceil(64))
            .map(|_| (0..64).fold(0, |bits, b| bits | (u64::from(rng.below(4) != 0) << b)))
            .collect();

        let mut undo = CommitUndo::default();
        if rng.below(8) != 0 {
            undo.save_scalars(1 + rng.below(len + 8), Some(0), 0, len, len);
        }
        let mut inserted = Vec::new();
        // Both sides of the size at which an index replaces the scan.
        let changes = if commit % 2 == 0 {
            rng.below(24)
        } else {
            rng.below(200)
        };
        for _ in 0..changes {
            let s = rng.below(len);
            match rng.below(7) {
                0 | 1 => undo.record_updated_node(s, node(rng.below(ids) as u64)),
                2 | 3 => {
                    let prev = node(rng.below(ids) as u64);
                    undo.record_removed(s, prev, SlotTopo::EMPTY, [0.0, 0.0], false);
                }
                4 => {
                    // Updated, then removed.
                    undo.record_updated_node(s, node(rng.below(ids) as u64));
                    let prev = node(rng.below(ids) as u64);
                    undo.record_removed(s, prev, SlotTopo::EMPTY, [0.0, 0.0], false);
                }
                5 => undo.record_parked_staged(s),
                // Used again for a new node.
                _ if rng.below(2) == 0 => inserted.push(s),
                _ => {}
            }
        }

        scratch.populate(len, &undo, &inserted);
        let alive_bits = (rng.below(4) != 0).then_some(alive.as_slice());
        let view = scratch.view(
            &cur_nodes,
            &cur_topo,
            &cur_origins,
            &cur_overrides,
            alive_bits,
            &undo,
        );
        for id in (0..ids as u64 + 2).map(NodeId) {
            let found = by_looking_through_all(&view, id, None);
            assert_eq!(
                view.old_slot_by_id(id, None),
                found,
                "commit {commit}, {id:?}"
            );
            for hint in [Some(rng.below(len + 2)), found] {
                assert_eq!(
                    view.old_slot_by_id(id, hint),
                    by_looking_through_all(&view, id, hint),
                    "commit {commit}, {id:?}, hint {hint:?}",
                );
            }
        }
        scratch.reset(&undo);
    }
}

#[test]
fn many_new_ids_are_quick() {
    const N: usize = 20_000;
    // `N` nodes removed and `N` new ones appended: no new id is anywhere in the old tree.
    let mut cur_nodes = vec![Node::tombstone(); N];
    cur_nodes.extend((N..2 * N).map(|i| node(i as u64 + 1)));
    let cur_topo = vec![SlotTopo::EMPTY; 2 * N];
    let cur_origins = vec![[0.0, 0.0]; 2 * N];
    let cur_overrides = HashMap::default();
    let mut undo = CommitUndo::default();
    undo.save_scalars(N, Some(0), 0, N, N);
    for s in 0..N {
        undo.record_removed(s, node(s as u64 + 1), SlotTopo::EMPTY, [0.0, 0.0], false);
    }
    let inserted: Vec<NodeSlot> = (N..2 * N).collect();

    let mut scratch = OldTreeScratch::default();
    scratch.populate(cur_nodes.len(), &undo, &inserted);
    let tables = scratch.heap_bytes();
    let view = scratch.view(
        &cur_nodes,
        &cur_topo,
        &cur_origins,
        &cur_overrides,
        None,
        &undo,
    );

    // Against the scan of the whole journal, timed here for one id in a hundred, so that a slow or
    // busy machine slows both.
    let start = Instant::now();
    for s in (N..2 * N).step_by(100) {
        assert_eq!(by_looking_through_all(&view, cur_nodes[s].id, Some(s)), None);
    }
    let scanning = start.elapsed() * 100;
    let start = Instant::now();
    for s in N..2 * N {
        assert_eq!(view.old_slot_by_id(cur_nodes[s].id, Some(s)), None);
    }
    let took = start.elapsed();

    assert!(took * 20 < scanning, "{N} lookups took {took:?}, scanning for them {scanning:?}");
    assert!(scratch.heap_bytes() > tables, "the id index is counted");
    scratch.reset(&undo);
    assert_eq!(
        scratch.heap_bytes(),
        tables,
        "the id index does not outlive its commit"
    );
}
