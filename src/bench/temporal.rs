//! The calendar half of Python `fusion.parse_time_window(strict=True)`.
//!
//! Every function here is a hand port of one regex (or one helper) in `skmemory/fusion.py`, run
//! over the query as Unicode code points so indices mean what Python's `str` indices mean. Pure
//! existence tests (`if REGEX.search(text)`) are run as a position-set simulation, which is exact
//! for patterns without atomic groups: Python's backtracking finds a match iff some path matches.
//! Where Python reads a capture group, the port follows Python's backtracking order instead.
//!
//! `\d` is Python's: any Unicode decimal digit (category Nd), read by `int()` at its value. Literal
//! digits in a pattern (the `20` of `20\d{2}`) stay ASCII, as in Python.

use crate::env::is_py_space;
use crate::util::is_py_word_char;

/// The keys of Python's `_MONTHS` (full names and abbreviations) and their month numbers.
const MONTHS: [(&str, i64); 24] = [
    ("january", 1),
    ("february", 2),
    ("march", 3),
    ("april", 4),
    ("may", 5),
    ("june", 6),
    ("july", 7),
    ("august", 8),
    ("september", 9),
    ("october", 10),
    ("november", 11),
    ("december", 12),
    ("jan", 1),
    ("feb", 2),
    ("mar", 3),
    ("apr", 4),
    ("jun", 6),
    ("jul", 7),
    ("aug", 8),
    ("sep", 9),
    ("sept", 9),
    ("oct", 10),
    ("nov", 11),
    ("dec", 12),
];

/// `_CAP_MONTH_RE`: the capitalized, unambiguous names (matched case-sensitively on the query).
const CAP_MONTHS: [&str; 21] = [
    "January",
    "February",
    "April",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
    "Jan",
    "Feb",
    "Apr",
    "Jun",
    "Jul",
    "Aug",
    "Sept",
    "Sep",
    "Oct",
    "Nov",
    "Dec",
];

const CUE_WORDS: [&str; 18] = [
    "in",
    "during",
    "since",
    "until",
    "till",
    "before",
    "after",
    "from",
    "on",
    "by",
    "around",
    "throughout",
    "between",
    "as of",
    "back in",
    "early",
    "late",
    "mid",
];
const QUESTION_WORDS: [&str; 19] = [
    "what", "when", "which", "who", "how", "why", "did", "do", "does", "was", "were", "is", "are",
    "show", "list", "find", "recall", "remind", "tell",
];
const MONTH_PREPS: [&str; 6] = ["in", "during", "since", "until", "from", "of"];
const ORDINALS: [&str; 4] = ["st", "nd", "rd", "th"];
const MARCH_EVENT_NOUNS: [&str; 8] = [
    "outage", "incident", "review", "report", "deploy", "meeting", "notes", "update",
];
const MODAL_SUBJECTS: [&str; 9] = ["i", "we", "you", "they", "it", "he", "she", "people", "who"];
const MODAL_FOLLOWERS: [&str; 14] = [
    "times", "time", "miles", "mile", "minutes", "minute", "hours", "hour", "days", "day", "weeks",
    "week", "go", "be",
];
/// `0[1-9]|1[0-2]`.
const MM: [&str; 12] = [
    "01", "02", "03", "04", "05", "06", "07", "08", "09", "10", "11", "12",
];

/// Python's `str.casefold`, exactly: the generated table, identity elsewhere.
pub(super) fn py_casefold(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match crate::temporal_tables::PY_CASEFOLD.binary_search_by_key(&(c as u32), |(cp, _)| *cp) {
            Ok(i) => out.push_str(crate::temporal_tables::PY_CASEFOLD[i].1),
            Err(_) => out.push(c),
        }
    }
    out
}

pub(super) fn month_num(name: &str) -> Option<i64> {
    MONTHS.iter().find(|(k, _)| *k == name).map(|(_, m)| *m)
}

fn month_names() -> impl Iterator<Item = &'static str> + Clone {
    MONTHS.iter().map(|(k, _)| *k)
}

fn is_word(t: &[char], i: usize) -> bool {
    t.get(i).is_some_and(|c| is_py_word_char(*c))
}

/// Python's `\b` at position `i` (Unicode word characters).
fn boundary(t: &[char], i: usize) -> bool {
    (i > 0 && is_word(t, i - 1)) != is_word(t, i)
}

fn sp_or_hyphen(c: char) -> bool {
    is_py_space(c) || c == '-'
}

/// Python's `\d` (category Nd, any script) and the value `int()` gives it.
pub(super) fn py_decimal(c: char) -> Option<i64> {
    let cp = c as u32;
    let ranges = &crate::temporal_tables::PY_DECIMAL_RANGES;
    let i = ranges.partition_point(|(lo, _)| *lo <= cp).checked_sub(1)?;
    let (lo, hi) = ranges[i];
    (cp <= hi).then(|| i64::from((cp - lo) % 10))
}

fn digit(c: char) -> bool {
    py_decimal(c).is_some()
}

/// `int()` of the `n` digits at `s`, if they are all `\d`.
fn digits(t: &[char], s: usize, n: usize) -> Option<i64> {
    t.get(s..s + n)?
        .iter()
        .try_fold(0, |acc, c| Some(acc * 10 + py_decimal(*c)?))
}

fn has_lit(t: &[char], s: usize, lit: &str) -> bool {
    (s..).zip(lit.chars()).all(|(i, c)| t.get(i) == Some(&c))
}

/// A set of positions one regex path can have reached (the NFA state).
type Ps = Vec<usize>;

fn norm(mut v: Ps) -> Ps {
    v.sort_unstable();
    v.dedup();
    v
}

fn union(a: &[usize], b: Ps) -> Ps {
    let mut v = a.to_vec();
    v.extend(b);
    norm(v)
}

/// Position-set combinators over one text.
struct Re<'a>(&'a [char]);

impl Re<'_> {
    fn every(&self) -> Ps {
        (0..=self.0.len()).collect()
    }

    /// Any of `words`, literally.
    fn lits<'w>(&self, ps: &[usize], words: impl IntoIterator<Item = &'w str> + Clone) -> Ps {
        let mut out = Vec::new();
        for &p in ps {
            for w in words.clone() {
                if has_lit(self.0, p, w) {
                    out.push(p + w.chars().count());
                }
            }
        }
        norm(out)
    }

    fn lit(&self, ps: &[usize], w: &str) -> Ps {
        self.lits(ps, [w])
    }

    /// `[class]{min,max}`.
    fn rep(&self, ps: &[usize], f: impl Fn(char) -> bool, min: usize, max: usize) -> Ps {
        let mut out = Vec::new();
        for &p in ps {
            let mut q = p;
            let mut n = 0;
            loop {
                if n >= min {
                    out.push(q);
                }
                if n == max || q >= self.0.len() || !f(self.0[q]) {
                    break;
                }
                q += 1;
                n += 1;
            }
        }
        norm(out)
    }

    fn plus(&self, ps: &[usize], f: impl Fn(char) -> bool) -> Ps {
        self.rep(ps, f, 1, usize::MAX)
    }

    fn star(&self, ps: &[usize], f: impl Fn(char) -> bool) -> Ps {
        self.rep(ps, f, 0, usize::MAX)
    }

    fn bnd(&self, ps: &[usize]) -> Ps {
        ps.iter()
            .copied()
            .filter(|&p| boundary(self.0, p))
            .collect()
    }

    /// `(?:st|nd|rd|th)?`.
    fn ordinal_opt(&self, ps: &[usize]) -> Ps {
        union(ps, self.lits(ps, ORDINALS))
    }
}

/// `20\d{2}-(?:0[1-9]|1[0-2])(?:-(?:0[1-9]|[12]\d|3[01]))?|20\d{2}|<month>` then `\b`.
fn date_expr(r: &Re<'_>, ps: &[usize]) -> Ps {
    let year = r.rep(&r.lit(ps, "20"), digit, 2, 2);
    let iso = r.lits(&r.lit(&year, "-"), MM);
    let iso = union(&iso, dd(r, &r.lit(&iso, "-")));
    let all = union(&union(&iso, year), r.lits(ps, month_names()));
    r.bnd(&all)
}

/// `0[1-9]|[12]\d|3[01]`: ASCII literals except the one `\d`.
fn dd(r: &Re<'_>, ps: &[usize]) -> Ps {
    let low = r.rep(&r.lit(ps, "0"), |c| ('1'..='9').contains(&c), 1, 1);
    let mid = r.rep(&r.lits(ps, ["1", "2"]), digit, 1, 1);
    union(&union(&low, mid), r.lits(ps, ["30", "31"]))
}

/// `_DATE_CUE_RE.search(text)`.
fn date_cue(t: &[char]) -> bool {
    let r = Re(t);
    let p = r.lits(&r.bnd(&r.every()), CUE_WORDS);
    let p = r.plus(&p, sp_or_hyphen);
    let p = union(&p, r.plus(&r.lit(&p, "the"), is_py_space));
    let mo = r.plus(&r.lits(&p, ["month", "year"]), is_py_space);
    let p = union(&p, r.plus(&r.lit(&mo, "of"), is_py_space));
    let p = union(
        &p,
        r.plus(&r.lits(&p, ["early", "late", "mid"]), sp_or_hyphen),
    );
    !date_expr(&r, &p).is_empty()
}

/// `_MONTH_YEAR_RE.search(text)`: `\b<month>\s+20\d{2}\b`.
fn month_year(t: &[char]) -> bool {
    let r = Re(t);
    let p = r.plus(&r.lits(&r.bnd(&r.every()), month_names()), is_py_space);
    !r.bnd(&r.rep(&r.lit(&p, "20"), digit, 2, 2)).is_empty()
}

/// `_OF_MONTH_RE.search(text)`: `\bof\s+(?:the\s+)?<month>\b`.
fn of_month(t: &[char]) -> bool {
    let r = Re(t);
    let p = r.plus(&r.lit(&r.bnd(&r.every()), "of"), is_py_space);
    let p = union(&p, r.plus(&r.lit(&p, "the"), is_py_space));
    !r.bnd(&r.lits(&p, month_names())).is_empty()
}

/// `_QUESTION_RE.search(text) and _MONTH_DAY_RE.search(text)`.
fn question_month_day(t: &[char]) -> bool {
    let r = Re(t);
    let start = r.bnd(&r.every());
    if r.bnd(&r.lits(&start, QUESTION_WORDS)).is_empty() {
        return false;
    }
    let a = r.plus(&r.lits(&start, month_names()), is_py_space);
    let a = r.ordinal_opt(&r.rep(&a, digit, 1, 2));
    let b = r.ordinal_opt(&r.rep(&start, digit, 1, 2));
    let b = r.lits(&r.plus(&b, is_py_space), month_names());
    !r.bnd(&union(&a, b)).is_empty()
}

/// `_CAP_MONTH_RE.search(query.strip())`, case-sensitive on the original query.
fn cap_month(q: &[char]) -> bool {
    let s = q.iter().position(|c| !is_py_space(*c)).unwrap_or(q.len());
    let e = q
        .iter()
        .rposition(|c| !is_py_space(*c))
        .map_or(s, |i| i + 1);
    let t = &q[s..e];
    let r = Re(t);
    // `(?<!^)(?<![.!?]\s)`
    let starts: Ps = (1..=t.len())
        .filter(|&i| !(i >= 2 && matches!(t[i - 2], '.' | '!' | '?') && is_py_space(t[i - 1])))
        .collect();
    let p = r.lits(&r.bnd(&starts), CAP_MONTHS);
    !r.bnd(&p).is_empty()
}

/// `_has_date_cue(query, text)`: `q` is the query, `t` its casefold, both as code points.
pub(super) fn has_date_cue(q: &[char], t: &[char]) -> bool {
    date_cue(t) || month_year(t) || of_month(t) || question_month_day(t) || cap_month(q)
}

/// `20\d{2}` with `\b` before: the year starting at `p`.
fn year_at(t: &[char], p: usize) -> Option<i64> {
    if !boundary(t, p) || !has_lit(t, p, "20") {
        return None;
    }
    digits(t, p, 4)
}

/// `0[1-9]|1[0-2]` at `p`: ASCII only (no `\d` in it).
fn mm_at(t: &[char], p: usize) -> Option<i64> {
    let ok = match (t.get(p), t.get(p + 1)) {
        (Some('0'), Some(c)) => ('1'..='9').contains(c),
        (Some('1'), Some(c)) => ('0'..='2').contains(c),
        _ => false,
    };
    ok.then(|| digits(t, p, 2)).flatten()
}

/// `0[1-9]|[12]\d|3[01]` at `p`: the second character is Python's `\d` only after `1` or `2`.
fn dd_at(t: &[char], p: usize) -> Option<i64> {
    let (a, b) = (*t.get(p)?, *t.get(p + 1)?);
    let ok = match a {
        '0' => ('1'..='9').contains(&b),
        '1' | '2' => digit(b),
        '3' => b == '0' || b == '1',
        _ => false,
    };
    ok.then(|| digits(t, p, 2)).flatten()
}

/// `_ISO_DATE_RE.search(text)`: the leftmost `\b20YY-MM-DD\b`.
pub(super) fn iso_day(t: &[char]) -> Option<(i64, i64, i64)> {
    (0..t.len()).find_map(|p| {
        let (y, m) = year_month_at(t, p)?;
        if t.get(p + 7) != Some(&'-') {
            return None;
        }
        let d = dd_at(t, p + 8)?;
        boundary(t, p + 10).then_some((y, m, d))
    })
}

/// `\b20YY-MM` (`MM` in `0[1-9]|1[0-2]`) starting at `p`.
fn year_month_at(t: &[char], p: usize) -> Option<(i64, i64)> {
    let y = year_at(t, p)?;
    if t.get(p + 4) != Some(&'-') {
        return None;
    }
    Some((y, mm_at(t, p + 5)?))
}

/// `_ISO_MONTH_RE.search(text)`: the leftmost `\b20YY-MM\b`.
pub(super) fn iso_month(t: &[char]) -> Option<(i64, i64)> {
    (0..t.len()).find_map(|p| year_month_at(t, p).filter(|_| boundary(t, p + 7)))
}

/// `_YEAR_RE.search(text)`: the leftmost `\b20YY\b`.
pub(super) fn year_search(t: &[char]) -> Option<i64> {
    (0..t.len()).find_map(|p| year_at(t, p).filter(|_| boundary(t, p + 4)))
}

/// The one position where `\s*,?\s*` from `b` can be followed by a non-space, non-comma.
fn after_sep(t: &[char], b: usize) -> usize {
    let mut k = b;
    while k < t.len() && is_py_space(t[k]) {
        k += 1;
    }
    if t.get(k) == Some(&',') {
        k += 1;
    }
    while k < t.len() && is_py_space(t[k]) {
        k += 1;
    }
    k
}

/// `re.match(r"\s*,?\s*(20\d{2})\b", text[b:])`.
fn year_after(t: &[char], b: usize) -> Option<i64> {
    let k = after_sep(t, b);
    if !has_lit(t, k, "20") || !boundary(t, k + 4) {
        return None;
    }
    digits(t, k, 4)
}

/// `re.match(rf"\s*,?\s*{_DAY}\b(?!\s*:)", text[b:])`: `(day, match end)`, in backtracking order.
fn day_after(t: &[char], b: usize) -> Option<(i64, usize)> {
    let k = after_sep(t, b);
    for len in [2, 1] {
        let Some(day) = digits(t, k, len) else {
            continue;
        };
        let e0 = k + len;
        let with_suffix = ORDINALS.iter().find(|o| has_lit(t, e0, o)).map(|_| e0 + 2);
        for e in with_suffix.into_iter().chain([e0]) {
            if !boundary(t, e) {
                continue;
            }
            let mut j = e;
            while j < t.len() && is_py_space(t[j]) {
                j += 1;
            }
            if t.get(j) == Some(&':') {
                continue;
            }
            return Some((day, e));
        }
    }
    None
}

/// `re.search(rf"{_DAY}\s+(?:of\s+)?$", text[:a])`: the leftmost day, in backtracking order.
fn day_before(t: &[char], a: usize) -> Option<i64> {
    let r = Re(t);
    for p in 0..a {
        for len in [2, 1] {
            if p + len > a {
                continue;
            }
            let Some(day) = digits(t, p, len) else {
                continue;
            };
            if ends_with_of_tail(&r, &r.ordinal_opt(&[p + len]), a) {
                return Some(day);
            }
        }
    }
    None
}

/// From `ps`, `\s+(?:of\s+)?` can end exactly at `a` (the `$` of `text[:a]`).
fn ends_with_of_tail(r: &Re<'_>, ps: &[usize], a: usize) -> bool {
    let p = r.plus(ps, is_py_space);
    let p = union(&p, r.plus(&r.lit(&p, "of"), is_py_space));
    p.contains(&a)
}

/// `re.search(r"\d(?:st|nd|rd|th)\s+(?:of\s+)?$", text[:a])`.
fn ordinal_before(t: &[char], a: usize) -> bool {
    let r = Re(t);
    let p = r.lits(&r.rep(&r.every(), digit, 1, 1), ORDINALS);
    ends_with_of_tail(&r, &p, a)
}

/// `re.fullmatch(r"[\s.,!?]*\d{1,2}\s+[a-z]+[\s.,!?]*", text)`.
fn date_only(t: &[char]) -> bool {
    let r = Re(t);
    let pun = |c: char| is_py_space(c) || matches!(c, '.' | ',' | '!' | '?');
    let p = r.rep(&r.star(&[0], pun), digit, 1, 2);
    let p = r.plus(&r.plus(&p, is_py_space), |c| c.is_ascii_lowercase());
    r.star(&p, pun).contains(&t.len())
}

/// `re.search(r"(\w+)\s+$", text[:a]).group(1)`: the word run before the trailing whitespace.
fn prev_word(t: &[char], a: usize) -> Option<String> {
    let mut j = a;
    while j > 0 && is_py_space(t[j - 1]) {
        j -= 1;
    }
    let mut k = j;
    while k > 0 && is_py_word_char(t[k - 1]) {
        k -= 1;
    }
    (j < a && k < j).then(|| t[k..j].iter().collect())
}

/// `[a-z]+` starting exactly at `p` (greedy).
fn letters_at(t: &[char], p: usize) -> Option<String> {
    let n = t[p.min(t.len())..]
        .iter()
        .take_while(|c| c.is_ascii_lowercase())
        .count();
    (n > 0).then(|| t[p..p + n].iter().collect())
}

/// `re.match(r"\s*([a-z]+)", text[e:])`.
fn next_letters(t: &[char], e: usize) -> Option<String> {
    let mut j = e;
    while j < t.len() && is_py_space(t[j]) {
        j += 1;
    }
    letters_at(t, j)
}

/// `re.search(rf"\b{_MONTH_PREPS}\s+$", text[:a])`.
fn prep_before(t: &[char], a: usize) -> bool {
    let r = Re(t);
    let p = r.lits(&r.bnd(&r.every()), MONTH_PREPS);
    r.plus(&p, is_py_space).contains(&a)
}

/// A month reference: `(month, day, year)` as Python's `_month_match` returns it.
pub(super) type MonthHit = (i64, Option<i64>, Option<i64>);

/// `_month_match(query, text)`. `Err(())` means "abstain": the `may`/`march` capital test reads
/// `query[a].isupper()` and that character is not ASCII.
pub(super) fn month_match(q: &[char], t: &[char]) -> Result<Option<MonthHit>, ()> {
    let mut i = 0;
    while i < t.len() {
        if !t[i].is_ascii_lowercase() {
            i += 1;
            continue;
        }
        let a = i;
        while i < t.len() && t[i].is_ascii_lowercase() {
            i += 1;
        }
        let b = i;
        let name: String = t[a..b].iter().collect();
        let Some(month) = month_num(&name) else {
            continue;
        };
        let ambiguous = name == "may" || name == "march";
        let mut day = None;
        match day_after(t, b).filter(|_| year_after(t, b).is_none()) {
            Some((d, end)) => {
                if ambiguous {
                    let modal_prev = prev_word(t, a).is_some_and(|w| MODAL_SUBJECTS.contains(&&*w));
                    let modal_next =
                        next_letters(t, end).is_some_and(|w| MODAL_FOLLOWERS.contains(&&*w));
                    if modal_prev || modal_next {
                        continue;
                    }
                }
                day = Some(d);
            }
            None => {
                if let Some(d2) = day_before(t, a) {
                    if !ambiguous
                        || date_only(t)
                        || year_after(t, b).is_some()
                        || ordinal_before(t, a)
                    {
                        day = Some(d2);
                    }
                }
            }
        }
        let year = year_after(t, b);
        if ambiguous && day.is_none() && year.is_none() {
            // Python reads `query[:a]` and `query[a]` with `a` an offset into the casefold, so
            // they line up only while every earlier character folded to one. Mirror that
            // exactly; abstain only when `query[a]` is a non-ASCII character, whose
            // `str.isupper` this port does not reproduce.
            let at_start = q.iter().take(a).all(|c| is_py_space(*c));
            let upper = match q.get(a) {
                Some(c) if !c.is_ascii() => return Err(()),
                Some(c) => c.is_ascii_uppercase(),
                None => false,
            };
            let mut capitalized = upper && !at_start;
            if name == "march" && at_start && upper {
                let nxt = if t.get(b) == Some(&' ') {
                    letters_at(t, b + 1)
                } else {
                    None
                };
                capitalized =
                    nxt.is_some_and(|w| MARCH_EVENT_NOUNS.contains(&w.trim_end_matches('s')));
            }
            if !(capitalized || prep_before(t, a)) {
                continue;
            }
        }
        return Ok(Some((month, day, year)));
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cue(q: &str) -> bool {
        let qc: Vec<char> = q.chars().collect();
        let tc: Vec<char> = crate::env::casefold(q).chars().collect();
        has_date_cue(&qc, &tc)
    }

    #[test]
    fn date_cues_follow_python() {
        for q in [
            "in june",
            "since 2026-10",
            "in-june",
            "back in 2025",
            "as of june",
            "in the month of june",
            "in early june",
            "mid-june",
            "October 2025",
            "end of the june",
            "what did we decide june 5",
            "when was 5th june",
            "the June outage",
            "x. y June",
        ] {
            assert!(cue(q), "{q:?} should be a date cue");
        }
        for q in [
            "June release",
            "  June release",
            "june 5 notes",
            "Postmortem 2026-10-16 sqlite",
            "Q3 2026",
            "within june",
            "in junes",
            "top 10 of 2026",
            "x. June",
            "notes. June",
        ] {
            assert!(!cue(q), "{q:?} should not be a date cue");
        }
    }

    #[test]
    fn iso_regexes() {
        let c = |s: &str| s.chars().collect::<Vec<_>>();
        assert_eq!(iso_day(&c("on 2026-10-16")), Some((2026, 10, 16)));
        assert_eq!(iso_day(&c("2026-10-161")), None);
        assert_eq!(iso_day(&c("x2026-10-16")), None);
        assert_eq!(iso_day(&c("2026-13-01")), None);
        assert_eq!(iso_day(&c("2026-02-30")), Some((2026, 2, 30)));
        assert_eq!(iso_month(&c("2026-10-16")), Some((2026, 10)));
        assert_eq!(iso_month(&c("2026-100")), None);
        assert_eq!(iso_month(&c("1999-10 2026-01")), Some((2026, 1)));
        assert_eq!(year_search(&c("2026-13-01")), Some(2026));
        assert_eq!(year_search(&c("_2026 20261 2030")), Some(2030));
        // Python's `\d` is any Nd digit, but the month and day classes are ASCII literals
        // except the `\d` after `1` or `2`.
        assert_eq!(
            iso_day(&c("20\u{666}\u{665}-05-1\u{669}")),
            Some((2065, 5, 19))
        );
        assert_eq!(iso_day(&c("2026-05-\u{662}5")), None);
        assert_eq!(iso_month(&c("2026-05-\u{662}5")), Some((2026, 5)));
        assert_eq!(iso_month(&c("2026-\u{660}5")), None);
        assert_eq!(year_search(&c("\u{662}026 2\u{660}26")), None);
    }

    #[test]
    fn day_capture_follows_backtracking() {
        let c = |s: &str| s.chars().collect::<Vec<_>>();
        // "june 12:30" is a time, not a day; "june 5th" takes the suffix.
        assert_eq!(day_after(&c("june 12:30"), 4), None);
        assert_eq!(day_after(&c("june , 5th x"), 4), Some((5, 10)));
        assert_eq!(day_after(&c("june 123"), 4), None);
        assert_eq!(day_after(&c("june 5stx"), 4), None);
        // No `\b` before the day: "123 june" reads day 23.
        assert_eq!(day_before(&c("123 june"), 4), Some(23));
        assert_eq!(day_before(&c("5th of june"), 7), Some(5));
        assert_eq!(day_before(&c("on 3 5 june"), 7), Some(5));
        assert_eq!(prev_word(&c("x we may"), 5), Some("we".into()));
        assert_eq!(prev_word(&c("we, may"), 4), None);
    }

    // ------------------------------------------------------------------ time_window, by family
    // Every expectation below is what Python `parse_time_window(q, now=NOW, strict=True)`
    // returned (skmemory main, 2026-11-01T12:00:00Z), including the Nones.

    const NOW: i64 = 1_793_534_400;

    /// `(first day 00:00, last day 23:59:59.999999)` as Python prints them.
    fn w(first: &str, last: &str) -> Option<(String, String)> {
        Some((
            format!("{first}T00:00:00Z"),
            format!("{last}T23:59:59.999999Z"),
        ))
    }

    fn check(cases: &[(&str, Option<(String, String)>)]) {
        for (q, want) in cases {
            assert_eq!(&super::super::time_window(q, NOW), want, "{q:?}");
        }
    }

    #[test]
    fn iso_dates_and_months() {
        check(&[
            ("on 2026-10-16", w("2026-10-16", "2026-10-16")),
            ("since 2026-10", w("2026-10-01", "2026-10-31")),
            // A title, not a question: no cue, so no window.
            ("Postmortem 2026-10-16 sqlite orphans", None),
            // An impossible day is a ValueError in Python, which returns None.
            ("in 2026-02-30", None),
            // No ISO day or month matches, the bare year does.
            ("in 2026-13-01", w("2026-01-01", "2026-12-31")),
            // Without a cue the ISO date is skipped and the relative phrase answers.
            ("2026-05-25 yesterday", w("2026-10-31", "2026-10-31")),
            // With a cue anywhere, the ISO date wins wherever it is.
            ("since june, see 2026-05-25", w("2026-05-25", "2026-05-25")),
            ("in 2026-10-161", w("2026-10-01", "2026-10-31")),
            ("on x2026-10-16", None),
            ("notes 2026-05 last week", w("2026-10-19", "2026-10-25")),
        ]);
    }

    #[test]
    fn month_with_day_year_and_cue_forms() {
        check(&[
            ("in june 2025", w("2025-06-01", "2025-06-30")),
            ("October 2025", w("2025-10-01", "2025-10-31")),
            ("end of june", w("2026-06-01", "2026-06-30")),
            ("on june 5", w("2026-06-05", "2026-06-05")),
            ("5th of june", w("2026-06-05", "2026-06-05")),
            ("what did we decide june 5", w("2026-06-05", "2026-06-05")),
            ("the June outage", w("2026-06-01", "2026-06-30")),
            ("since june, 2025", w("2025-06-01", "2025-06-30")),
            ("in sept", w("2026-09-01", "2026-09-30")),
            // June 31 does not exist: the month.
            ("in june 31", w("2026-06-01", "2026-06-30")),
            // `12:30` is a time, `123` too long: the month.
            ("in june 12:30", w("2026-06-01", "2026-06-30")),
            ("in june 123", w("2026-06-01", "2026-06-30")),
            // Python's day-before regex has no `\b`: "123 june" reads day 23.
            ("123 june in june", w("2026-06-23", "2026-06-23")),
            ("June 5 notes", None),
            ("June release", None),
            ("notes. June outage", None),
            ("in junes", None),
        ]);
    }

    #[test]
    fn bare_years() {
        check(&[
            ("in 2025", w("2025-01-01", "2025-12-31")),
            ("back in 2024", w("2024-01-01", "2024-12-31")),
            ("since 2026 and 2027", w("2026-01-01", "2026-12-31")),
            ("Q3 2026", None),
            ("top 10 of 2026", None),
            ("in 20255", None),
            ("in x2026", None),
        ]);
    }

    #[test]
    fn may_and_march() {
        check(&[
            ("in may", w("2026-05-01", "2026-05-31")),
            ("In May we", w("2026-05-01", "2026-05-31")),
            ("may 2026", w("2026-05-01", "2026-05-31")),
            ("in march 2026", w("2026-03-01", "2026-03-31")),
            ("on May 5", w("2026-05-05", "2026-05-05")),
            ("5th of may", w("2026-05-05", "2026-05-05")),
            ("march 4 of june", w("2026-03-04", "2026-03-04")),
            // A capital March at the start counts before an event noun; `rstrip("s")`
            // turns "notes" into "note", which is not one.
            ("March outage of june", w("2026-03-01", "2026-03-31")),
            ("March outages of june", w("2026-03-01", "2026-03-31")),
            ("March notes of june", w("2026-06-01", "2026-06-30")),
            ("Hi March, of june", w("2026-03-01", "2026-03-31")),
            ("hi march of june", w("2026-06-01", "2026-06-30")),
            // Ordinary English: skipped, the next month answers.
            ("step 3 may fail in june", w("2026-06-01", "2026-06-30")),
            ("5 may in june", w("2026-06-01", "2026-06-30")),
            ("we may 3 times in june", w("2026-06-01", "2026-06-30")),
            (
                "people march 4 hours of june",
                w("2026-06-01", "2026-06-30"),
            ),
            ("May we of june", w("2026-06-01", "2026-06-30")),
            ("the rollout may halt", None),
            ("May 5", None),
            ("5 may", None),
            ("March outage", None),
            ("march", None),
        ]);
    }

    #[test]
    fn unicode_follows_python_casefold_and_digits() {
        check(&[
            // U+0390 folds to iota plus two combining marks (not `\w`), so "yesterday" starts a
            // word in Python's text; U+0345 folds to a letter, so it no longer does.
            ("\u{390}yesterday today", w("2026-10-31", "2026-10-31")),
            ("\u{345}yesterday today", w("2026-11-01", "2026-11-01")),
            // Python's `\d` is any Nd digit, read by `int()`.
            ("\u{665} days ago", w("2026-10-27", "2026-10-27")),
            ("in 20\u{662}\u{666}", w("2026-01-01", "2026-12-31")),
            // ... but `0[1-9]` is ASCII, so this is no ISO day and the ISO month answers.
            ("on 2026-05-\u{662}5", w("2026-05-01", "2026-05-31")),
            // `query[a]` with `a` an offset into the casefold: after one `ß` it is the `a` of
            // "May" (no capital, so June), or the `A` of "mAy" (a capital, so May).
            ("Hi May of june", w("2026-05-01", "2026-05-31")),
            ("\u{df} Hi May of june", w("2026-06-01", "2026-06-30")),
            ("\u{df} hi mAy of june", w("2026-05-01", "2026-05-31")),
            // There it lands on a non-ASCII capital: Python says May, the port abstains.
            ("\u{df}\u{df}\u{df} may\u{c9} of june", None),
        ]);
    }
}
