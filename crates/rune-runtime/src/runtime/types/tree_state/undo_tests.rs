use super::super::{CommitDelta, NodeId};
use super::*;

/// A tree whose list of parked slots is one word long, with slot 40 in it, while its slots take
/// two: it was parked when there were fewer of them.
fn parked_before_it_grew() -> (TreeState, CommitUndo) {
    let mut tree = TreeState::new();
    let push = |tree: &mut TreeState, ids: std::ops::Range<u64>| {
        for id in ids {
            let mut node = Node::tombstone();
            node.id = NodeId(id);
            tree.push_node_for_test(node);
        }
    };
    push(&mut tree, 1..61);
    let mut undo = CommitUndo::default();
    tree.stage_park_subtree(&[40], &[40], &mut undo, &mut CommitDelta::default());
    undo.clear();
    push(&mut tree, 61..81);
    tree.sync_topo();
    assert!(tree.is_parked(40));
    (tree, undo)
}

#[test]
fn a_rollback_keeps_what_was_parked_before_the_tree_grew() {
    let (mut tree, mut undo) = parked_before_it_grew();
    // A commit that changes nothing, measured and then thrown away.
    undo.save_scalars(80, Some(0), 0, 79, 79);
    tree.rollback_undo(&mut undo);
    assert!(tree.is_parked(40));
    assert_eq!(tree.parked_count(), 1);
}

#[test]
fn truncating_keeps_what_was_parked_before_the_tree_grew() {
    let (mut tree, _) = parked_before_it_grew();
    tree.truncate_slots_for_test(70);
    assert!(tree.is_parked(40));
    assert_eq!(tree.parked_count(), 1);
}
