//! Collapse a promoted memory and its source into one search hit: the port of
//! `skmemory/promoted_pairs.py` (`collapse_promoted_pairs`) and of the lineage
//! resolver `parent_relation_of` in `skmemory/models.py`.
//!
//! Promotion is a copy, not a move: the original stays in its layer and the
//! copy, whose `parent_id` points at it, lands one layer up. Both match the same
//! query, so without this a page shows every promoted memory twice. Storage keeps
//! both; only the page collapses each chain to its highest open copy, at the best
//! rank any member had. A source whose copy is not on the page is kept, and a copy
//! whose validity is closed never stands in for an open source.
//!
//! Python runs this in `finish_page`, right before the tier cap, so the cap sees
//! one slot per chain. [`crate::search::search`] does the same, which is what lets
//! a caller ask the engine for the page it wants instead of an over-fetched pool.

use crate::search::Candidate;
use serde_json::{Map, Value};
use std::collections::{HashMap, HashSet};

/// The metadata key that names how a memory relates to its `parent_id`.
pub const PARENT_RELATION_KEY: &str = "parent_relation";
pub const RELATION_PROMOTED_FROM: &str = "promoted_from";
pub const RELATION_CHUNK_OF: &str = "chunk_of";
pub const RELATION_SUPERSEDES: &str = "supersedes";
pub const RELATION_EXTENDS: &str = "extends";
/// Every relation an explicit `metadata.parent_relation` may name.
pub const PARENT_RELATIONS: [&str; 4] = [
    RELATION_PROMOTED_FROM,
    RELATION_CHUNK_OF,
    RELATION_SUPERSEDES,
    RELATION_EXTENDS,
];

/// `parent_relation_of`: how a memory relates to its `parent_id`, or `None`
/// without one. An explicit `metadata.parent_relation` wins. A bare `parent_id`
/// from before that key existed is a chunk when `metadata.decomposition.parent_id`
/// names the same parent, and a promotion copy otherwise (the only two writers of
/// one). Never `supersedes` by inference.
pub fn parent_relation_of(
    parent_id: Option<&str>,
    metadata: &Map<String, Value>,
) -> Option<String> {
    let parent = parent_id.filter(|p| !p.is_empty())?;
    if let Some(explicit) = metadata.get(PARENT_RELATION_KEY).and_then(Value::as_str) {
        if PARENT_RELATIONS.contains(&explicit) {
            return Some(explicit.to_string());
        }
    }
    let chunk = metadata
        .get("decomposition")
        .and_then(Value::as_object)
        .and_then(|d| d.get("parent_id"))
        .and_then(Value::as_str)
        == Some(parent);
    Some(
        if chunk {
            RELATION_CHUNK_OF
        } else {
            RELATION_PROMOTED_FROM
        }
        .to_string(),
    )
}

fn layer_rank(c: Option<&Candidate>) -> i32 {
    match c.map(|c| c.layer.as_str()) {
        Some("short-term") => 0,
        Some("mid-term") => 1,
        Some("long-term") => 2,
        _ => -1,
    }
}

/// The parent a row is an open promotion copy of, or `None`.
fn open_copy_parent(c: &Candidate) -> Option<&str> {
    let parent = c.parent_id.as_deref().filter(|p| !p.is_empty())?;
    if c.valid_to.as_deref().is_some_and(|v| !v.is_empty()) {
        return None;
    }
    (c.parent_relation.as_deref() == Some(RELATION_PROMOTED_FROM)).then_some(parent)
}

/// `collapse_promoted_pairs`: the same ranking, with a source and its open
/// promoted copies (short to mid to long) sharing one slot: the highest copy on
/// the page, at the best rank any member of the chain had. Ids missing from
/// `found` are kept as they are.
pub fn collapse_promoted_pairs(ids: &[String], found: &HashMap<String, Candidate>) -> Vec<String> {
    let on_page: HashSet<&str> = ids.iter().map(String::as_str).collect();
    // The on-page memory `id` was promoted from. Promotion always lands in a higher
    // layer, so a child that did not move up is a chunk whose marker was lost (a
    // 2026-10 restore left ~11,000 with a bare `parent_id`): collapsing it would hide
    // its text behind the parent.
    let parent_of = |id: &str| {
        let parent = found
            .get(id)
            .and_then(open_copy_parent)
            .filter(|p| on_page.contains(p))?;
        let (child, src) = (layer_rank(found.get(id)), layer_rank(found.get(parent)));
        (child < 0 || child > src).then_some(parent)
    };
    let mut copies: HashMap<&str, Vec<&str>> = HashMap::new();
    for id in ids {
        if let Some(parent) = parent_of(id) {
            copies.entry(parent).or_default().push(id.as_str());
        }
    }
    if copies.is_empty() {
        return ids.to_vec();
    }

    // Walk up open copy links while the parent is on the page.
    let base = |id: &str| -> String {
        let mut cur = id.to_string();
        let mut seen: HashSet<String> = HashSet::from([cur.clone()]);
        while let Some(parent) = parent_of(&cur) {
            if seen.contains(parent) {
                break;
            }
            cur = parent.to_string();
            seen.insert(cur.clone());
        }
        cur
    };
    // The highest-layer member of the chain under `root`; first found wins a tie,
    // in the order Python's stack walk visits them.
    let top = |root: &str| -> String {
        let mut best = root.to_string();
        let mut frontier: Vec<String> = vec![root.to_string()];
        let mut seen: HashSet<String> = HashSet::from([root.to_string()]);
        while let Some(node) = frontier.pop() {
            for &c in copies.get(node.as_str()).map(Vec::as_slice).unwrap_or(&[]) {
                if !seen.insert(c.to_string()) {
                    continue;
                }
                frontier.push(c.to_string());
                if layer_rank(found.get(c)) > layer_rank(found.get(best.as_str())) {
                    best = c.to_string();
                }
            }
        }
        best
    };

    let mut out = Vec::new();
    let mut done: HashSet<String> = HashSet::new();
    for id in ids {
        let key = base(id);
        if done.insert(key.clone()) {
            out.push(top(&key));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn cand(id: &str, layer: &str, parent: Option<&str>) -> Candidate {
        Candidate {
            id: id.into(),
            title: id.into(),
            layer: layer.into(),
            schema_version: 2,
            parent_id: parent.map(str::to_string),
            parent_relation: parent.map(|_| RELATION_PROMOTED_FROM.to_string()),
            ..Candidate::default()
        }
    }

    fn found(cs: Vec<Candidate>) -> HashMap<String, Candidate> {
        cs.into_iter().map(|c| (c.id.clone(), c)).collect()
    }

    fn ids(xs: &[&str]) -> Vec<String> {
        xs.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn relation_resolver_matches_python() {
        let empty = Map::new();
        assert_eq!(parent_relation_of(None, &empty), None);
        assert_eq!(parent_relation_of(Some(""), &empty), None);
        assert_eq!(
            parent_relation_of(Some("p"), &empty).as_deref(),
            Some("promoted_from")
        );
        let chunk = json!({"decomposition": {"parent_id": "p"}});
        assert_eq!(
            parent_relation_of(Some("p"), chunk.as_object().unwrap()).as_deref(),
            Some("chunk_of")
        );
        let other = json!({"decomposition": {"parent_id": "q"}});
        assert_eq!(
            parent_relation_of(Some("p"), other.as_object().unwrap()).as_deref(),
            Some("promoted_from")
        );
        let explicit = json!({"parent_relation": "extends", "decomposition": {"parent_id": "p"}});
        assert_eq!(
            parent_relation_of(Some("p"), explicit.as_object().unwrap()).as_deref(),
            Some("extends")
        );
        let bogus = json!({"parent_relation": "child"});
        assert_eq!(
            parent_relation_of(Some("p"), bogus.as_object().unwrap()).as_deref(),
            Some("promoted_from")
        );
    }

    #[test]
    fn pair_takes_one_slot_at_the_best_rank_as_the_higher_copy() {
        let f = found(vec![
            cand("src", "short-term", None),
            cand("x", "short-term", None),
            cand("copy", "mid-term", Some("src")),
        ]);
        assert_eq!(
            collapse_promoted_pairs(&ids(&["src", "x", "copy"]), &f),
            ["copy", "x"]
        );
        assert_eq!(
            collapse_promoted_pairs(&ids(&["x", "copy", "src"]), &f),
            ["x", "copy"]
        );
    }

    #[test]
    fn three_layer_chain_collapses_to_long_term() {
        let f = found(vec![
            cand("s", "short-term", None),
            cand("m", "mid-term", Some("s")),
            cand("l", "long-term", Some("m")),
        ]);
        assert_eq!(collapse_promoted_pairs(&ids(&["m", "s", "l"]), &f), ["l"]);
    }

    #[test]
    fn an_unlabeled_chunk_in_its_parents_layer_keeps_its_slot() {
        let f = found(vec![
            cand("p", "short-term", None),
            cand("c", "short-term", Some("p")),
            cand("m", "mid-term", Some("p")),
        ]);
        assert_eq!(collapse_promoted_pairs(&ids(&["c", "p"]), &f), ["c", "p"]);
        assert_eq!(
            collapse_promoted_pairs(&ids(&["p", "c", "m"]), &f),
            ["m", "c"]
        );
    }

    #[test]
    fn closed_copy_chunk_and_absent_source_are_left_alone() {
        let mut closed = cand("closed", "mid-term", Some("src"));
        closed.valid_to = Some("2026-12-01T00:00:00+00:00".into());
        let mut chunk = cand("chunk", "mid-term", Some("src"));
        chunk.parent_relation = Some(RELATION_CHUNK_OF.into());
        let f = found(vec![
            cand("src", "short-term", None),
            closed,
            chunk,
            cand("orphan", "mid-term", Some("gone")),
        ]);
        let page = ids(&["src", "closed", "chunk", "orphan"]);
        assert_eq!(collapse_promoted_pairs(&page, &f), page);
    }

    #[test]
    fn unknown_ids_pass_through() {
        let f = found(vec![
            cand("src", "short-term", None),
            cand("copy", "mid-term", Some("src")),
        ]);
        assert_eq!(
            collapse_promoted_pairs(&ids(&["ghost", "src", "copy"]), &f),
            ["ghost", "copy"]
        );
    }
}
